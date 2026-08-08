"""RED tests for the 2026-08-08 forced-commit-window repair.

Spec source: hermes_ops HEMP 2026-08-05_compression_cost_quota_gate /
``results/DIAG_20260808_forced_commit_window_blocker.md`` §5-§7.

Incident being prevented: two sessions hard-reset at 461k/463k tokens
("Context length exceeded ... Cannot compress further") after ~18h of
``commit_fence_cancelled`` churn — cancelled zombie workers kept burning
provider quota and executor slots while no commit could ever land.
"""

from __future__ import annotations

import contextlib
import json
import logging
import threading
import time
from types import SimpleNamespace

import pytest


# ── T1 — cancelled waiter leaves the gate with zero provider work ──────────

def test_gate_cancel_check_exits_wait_and_ticks_progress():
    """A gate waiter whose fence got cancelled must exit the wait promptly
    (no 180s fail-open ride) and must tick ``progress_cb`` while waiting so
    hygiene's idle budget does not misread a gate queue as a hung worker."""
    from agent import compression_gate as cg

    with contextlib.ExitStack() as stack:
        stack.enter_context(cg.compression_slot(0))
        stack.enter_context(cg.compression_slot(0))  # both slots busy

        cancelled = {"v": False}
        ticks: list[int] = []

        def flip() -> None:
            time.sleep(0.4)
            cancelled["v"] = True

        threading.Thread(target=flip, daemon=True).start()
        started = time.monotonic()
        with pytest.raises(cg.CompressionSlotCancelled):
            with cg.compression_slot(
                0,
                cancel_check=lambda: cancelled["v"],
                progress_cb=lambda: ticks.append(1),
            ):
                pytest.fail("cancelled waiter must never receive a slot")
        waited = time.monotonic() - started
        assert waited < 30.0, f"cancel took {waited:.1f}s — waiter rode the timeout"
        assert ticks, "gate wait must tick progress_cb (hygiene idle budget)"


def test_gate_normal_timeout_defers_instead_of_fail_open():
    """A normal (non-forced) attempt that cannot get a slot must DEFER —
    raise instead of proceeding gateless into the provider (the fail-open
    turned the quota-protection gate into a concurrency amplifier once the
    pool was saturated)."""
    from agent import compression_gate as cg

    with contextlib.ExitStack() as stack:
        stack.enter_context(cg.compression_slot(0))
        stack.enter_context(cg.compression_slot(0))
        with pytest.raises(cg.CompressionSlotDeferred):
            with cg.compression_slot(0, timeout_s=0.3):
                pytest.fail("deferred waiter must not enter the slot body")


# ── T2 — threshold×1.5 forced attempt bypasses saturation no-ops ───────────

def test_forced_attempt_bypasses_pool_saturation_and_completes(monkeypatch):
    """At the emergency threshold the forced attempt must not be refused by
    executor-pool saturation (the 12:04 session died exactly there: every
    preflight was ``pool_saturated`` → zero compression → hard reset)."""
    from agent import conversation_compression as ccz

    monkeypatch.setattr(ccz, "_try_admit_compression_job", lambda: False)

    compacted = ([{"role": "user", "content": "compacted"}], "sys-after")

    def worker(fence):
        return compacted

    out = ccz.run_compress_context_with_progress_timeout(
        worker=worker,
        messages=[{"role": "user", "content": "original"}],
        system_prompt_fallback="sys-fallback",
        idle_timeout_seconds=5.0,
        total_ceiling_seconds=10.0,
        forced=True,
        session_id="forced-window-session",
    )
    assert out == compacted


# ── T3 — CAS: prefix-validated commit preserves the live suffix ────────────

def _seed(db, sid: str, n: int, tag: str) -> None:
    for i in range(n):
        db.append_message(sid, role="user" if i % 2 == 0 else "assistant",
                          content=f"{tag}-{i}")


def test_archive_and_compact_cas_preserves_suffix(tmp_path):
    from hermes_state import SessionDB

    db = SessionDB(tmp_path / "state.db")
    sid = "cas-session"
    db.create_session(sid, source="cli")
    _seed(db, sid, 4, "prefix")

    snapshot = db.capture_compaction_snapshot(sid)

    # Live suffix lands while the summary is being generated.
    db.append_message(sid, role="user", content="suffix-question")
    db.append_message(sid, role="assistant", content="suffix-answer")

    summary = [{"role": "user", "content": "[summary of prefix]"}]
    db.archive_and_compact_cas(sid, summary, snapshot=snapshot)

    live = db.get_messages_as_conversation(sid)
    contents = [m.get("content") for m in live]
    assert contents == ["[summary of prefix]", "suffix-question", "suffix-answer"], (
        "compacted prefix must come first and the post-snapshot suffix must "
        f"survive byte-identical — got {contents}"
    )


def test_archive_and_compact_cas_rejects_prefix_drift(tmp_path):
    from hermes_state import SessionDB

    db = SessionDB(tmp_path / "state.db")
    sid = "cas-drift"
    db.create_session(sid, source="cli")
    _seed(db, sid, 4, "prefix")
    snapshot = db.capture_compaction_snapshot(sid)

    # Another compaction rewrites the prefix while our worker was summarizing.
    db.archive_and_compact(sid, [{"role": "user", "content": "someone-else-won"}])

    with pytest.raises(Exception) as excinfo:
        db.archive_and_compact_cas(
            sid, [{"role": "user", "content": "stale-summary"}], snapshot=snapshot
        )
    assert "snapshot" in str(excinfo.value).lower()
    live = db.get_messages_as_conversation(sid)
    assert [m.get("content") for m in live] == ["someone-else-won"], (
        "a refused CAS commit must leave the winning transcript untouched"
    )


# ── T4 — same-session singleflight ─────────────────────────────────────────

def test_same_session_second_attempt_noops_while_first_running():
    """Two detached auto-workers for one session must never run concurrently
    (observed live 8/7: 18:06-18:29 and 18:14-18:21 attempts overlapped on
    one session — double quota burn for a commit that could not land)."""
    from agent import conversation_compression as ccz

    started = threading.Event()
    release = threading.Event()
    msgs = [{"role": "user", "content": "orig"}]

    def slow_worker(fence):
        started.set()
        release.wait(10)
        return ([{"role": "user", "content": "compacted"}], "sys")

    result: dict = {}

    def first():
        result["first"] = ccz.run_compress_context_with_progress_timeout(
            worker=slow_worker,
            messages=msgs,
            system_prompt_fallback="sys",
            idle_timeout_seconds=8.0,
            total_ceiling_seconds=15.0,
            session_id="singleflight-session",
        )

    t = threading.Thread(target=first, daemon=True)
    t.start()
    assert started.wait(5), "first worker never started"

    t0 = time.monotonic()
    second = ccz.run_compress_context_with_progress_timeout(
        worker=slow_worker,
        messages=msgs,
        system_prompt_fallback="sys",
        idle_timeout_seconds=8.0,
        total_ceiling_seconds=15.0,
        session_id="singleflight-session",
    )
    elapsed = time.monotonic() - t0
    release.set()
    t.join(10)

    assert second == (msgs, "sys"), "duplicate attempt must no-op, not compress"
    assert elapsed < 2.0, f"duplicate attempt blocked {elapsed:.1f}s instead of no-oping"
    assert result["first"] == ([{"role": "user", "content": "compacted"}], "sys")


# ── T5 — telemetry: fresh preflight ids + terminal exactly-once ────────────

def _telemetry_payloads(caplog) -> list[dict]:
    out = []
    for record in caplog.records:
        message = record.getMessage()
        if "compression attempt telemetry" in message:
            out.append(json.loads(message.split("telemetry: ", 1)[1]))
    return out


def test_preflight_telemetry_mints_fresh_ids(caplog):
    """``pool_saturated`` preflights must not resurrect the previous attempt's
    id/aux payload (observed live: one attempt id re-emitted 3× with an
    identical stale duration)."""
    from agent import conversation_compression as ccz

    compressor = SimpleNamespace(
        _last_compression_telemetry={
            "attempt_id": "stale-123",
            "aux_call_duration_ms": 752385,
        },
    )
    agent = SimpleNamespace(
        context_compressor=compressor,
        _compression_attempt_id="stale-123",
        session_id="telemetry-session",
    )
    with caplog.at_level(logging.INFO, logger="agent.conversation_compression"):
        for _ in range(2):
            ccz._emit_compression_attempt_telemetry(
                agent,
                started_at=time.monotonic(),
                commit_status="aborted",
                split_status="aborted",
                failure_class="pool_saturated",
            )
    payloads = _telemetry_payloads(caplog)
    assert len(payloads) == 2
    ids = {p["attempt_id"] for p in payloads}
    assert "stale-123" not in ids, "preflight reused the previous attempt id"
    assert len(ids) == 2, "each preflight must mint its own attempt id"
    assert all("aux_call_duration_ms" not in p for p in payloads), (
        "stale aux payload copied into a preflight that made no aux call"
    )


def test_terminal_telemetry_emits_exactly_once_per_attempt(caplog):
    from agent import conversation_compression as ccz

    compressor = SimpleNamespace(_last_compression_telemetry={})
    agent = SimpleNamespace(
        context_compressor=compressor,
        _compression_attempt_id="attempt-once-1",
        session_id="telemetry-session",
    )
    with caplog.at_level(logging.INFO, logger="agent.conversation_compression"):
        for _ in range(2):
            ccz._emit_compression_attempt_telemetry(
                agent,
                started_at=time.monotonic(),
                commit_status="committed",
                split_status="in_place_committed",
            )
    payloads = _telemetry_payloads(caplog)
    assert len(payloads) == 1, (
        "the same terminal attempt id must never be emitted twice — got "
        f"{len(payloads)} lines"
    )
