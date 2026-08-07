# [2026-08-07] Chunked rolling summarization — 8/5 HEMP "미구현 적발" 항목의 구현 검증.
# 설계: 압축 윈도우를 토큰 예산 조각으로 나눠 _generate_summary를 순차 호출하면, 그 함수의
# iterative-update 기계(_previous_summary 갱신)가 자동으로 rolling refine이 된다.
# 실패 시 레거시 단일샷(bound) 폴백 — 기존 동작보다 나빠지지 않는 것이 계약.
import pytest

from agent.context_compressor import ContextCompressor


def _compressor() -> ContextCompressor:
    return ContextCompressor(
        model="test-model",
        threshold_percent=0.75,
        protect_first_n=2,
        protect_last_n=3,
        quiet_mode=True,
        config_context_length=40960,
    )


def _msg(role: str, chars: int, tag: str) -> dict:
    return {"role": role, "content": f"[{tag}] " + ("x" * chars)}


def test_split_respects_budget_and_preserves_order(monkeypatch):
    cc = _compressor()
    monkeypatch.setattr(
        ContextCompressor, "_chunked_summary_settings", staticmethod(lambda: (True, 500))
    )
    turns = [_msg("user" if i % 2 == 0 else "assistant", 800, f"t{i}") for i in range(10)]
    groups = cc._split_turns_for_chunked_summary(turns)
    assert len(groups) > 1                                   # 분할됨
    flat = [m for g in groups for m in g]
    assert flat == turns                                     # 순서·전량 보존 (누락/중복 없음)
    for g in groups:
        assert g                                             # 빈 그룹 없음


def test_split_single_group_when_small(monkeypatch):
    cc = _compressor()
    monkeypatch.setattr(
        ContextCompressor, "_chunked_summary_settings", staticmethod(lambda: (True, 100_000))
    )
    turns = [_msg("user", 100, "a"), _msg("assistant", 100, "b")]
    assert cc._split_turns_for_chunked_summary(turns) == [turns]


def test_split_disabled_returns_single_group(monkeypatch):
    cc = _compressor()
    monkeypatch.setattr(
        ContextCompressor, "_chunked_summary_settings", staticmethod(lambda: (False, 0))
    )
    turns = [_msg("user", 5000, f"t{i}") for i in range(20)]
    assert cc._split_turns_for_chunked_summary(turns) == [turns]


def test_oversized_single_message_gets_own_group(monkeypatch):
    cc = _compressor()
    monkeypatch.setattr(
        ContextCompressor, "_chunked_summary_settings", staticmethod(lambda: (True, 500))
    )
    turns = [_msg("user", 200, "small"), _msg("assistant", 9000, "huge"), _msg("user", 200, "tail")]
    groups = cc._split_turns_for_chunked_summary(turns)
    flat = [m for g in groups for m in g]
    assert flat == turns
    assert any(len(g) == 1 and "huge" in g[0]["content"] for g in groups)   # 초대형은 단독 그룹


def test_settings_fail_open_to_defaults(monkeypatch):
    # load_config가 터져도 압축이 죽으면 안 됨 — 기본값(enabled, 20k)으로 fail-open
    import hermes_cli.config as cfg_mod

    def _boom():
        raise RuntimeError("config unavailable")

    monkeypatch.setattr(cfg_mod, "load_config", _boom)
    enabled, tokens = ContextCompressor._chunked_summary_settings()
    assert enabled is True
    assert tokens == ContextCompressor._CHUNK_INPUT_TOKENS_DEFAULT


class _RollRecorder:
    """_generate_summary 대역 — 호출 그룹 기록 + 롤링 반환. n번째 호출부터 실패 주입 가능."""

    def __init__(self, fail_at: int = 0):
        self.calls = []
        self.fail_at = fail_at

    def __call__(self, turns, focus_topic=None, memory_context=""):
        self.calls.append(list(turns))
        n = len(self.calls)
        if self.fail_at and n >= self.fail_at:
            return None
        return f"S{n}"


def test_rolling_loop_calls_per_group_and_keeps_last_summary(monkeypatch):
    """compress() 통합: 그룹별 순차 호출 + 최종 요약 = 마지막 롤링 결과 + telemetry 마킹.

    메시지를 ~3k 토큰씩 크게 만들어 tail 토큰 예산(~20k)이 마지막 몇 개만 보호하게 함 —
    중간 윈도우가 실제로 여러 조각으로 나뉘는 현실적 형상.
    """
    cc = _compressor()
    turns = [_msg("user" if i % 2 == 0 else "assistant", 12_000, f"t{i}") for i in range(30)]
    monkeypatch.setattr(
        ContextCompressor, "_chunked_summary_settings", staticmethod(lambda: (True, 6000))
    )
    rec = _RollRecorder()
    monkeypatch.setattr(cc, "_generate_summary", rec)
    compressed = cc.compress(list(turns), current_tokens=999_999, force=True)
    assert len(rec.calls) >= 2                               # 조각별 다중 호출
    flat = [m for g in rec.calls for m in g]
    joined = "".join(m["content"] for m in flat)
    for i in range(4, 16):                                   # 확실히 중간에 속하는 턴들 — 누락 없음
        assert f"[t{i}]" in joined
    final = "".join(str(m.get("content", "")) for m in compressed)
    assert f"S{len(rec.calls)}" in final                     # 마지막 롤링 요약이 삽입됨
    tele = getattr(cc, "_active_compression_telemetry", None) or {}
    assert tele.get("chunking") is True
    assert tele.get("chunk_count") == len(rec.calls)
    # 내구 속성 — telemetry dict가 세션 회전으로 유실돼도 방출부가 회수하는 경로 (8/7 16:22 실측 버그)
    assert cc._last_chunking is True
    assert cc._last_chunk_count == len(rec.calls)


def test_chunk_failure_falls_back_to_single_shot(monkeypatch):
    cc = _compressor()
    turns = [_msg("user" if i % 2 == 0 else "assistant", 1200, f"t{i}") for i in range(30)]
    monkeypatch.setattr(
        ContextCompressor, "_chunked_summary_settings", staticmethod(lambda: (True, 800))
    )
    rec = _RollRecorder(fail_at=2)                           # 2번째 조각에서 실패
    monkeypatch.setattr(cc, "_generate_summary", rec)
    cc.compress(list(turns), current_tokens=999_999, force=True)
    # 실패 후 폴백 = 전체 윈도우 단일샷 1회가 마지막 호출로 추가됨
    assert len(rec.calls) >= 3
    last = rec.calls[-1]
    flat_before = {id(m) for g in rec.calls[:-1] for m in g}
    assert len(last) > max(len(g) for g in rec.calls[:-1])   # 마지막 호출은 전체 윈도우(조각보다 큼)
