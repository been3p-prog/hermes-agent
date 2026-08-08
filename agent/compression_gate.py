"""Cross-session compression concurrency gate.

[2026-08-06] HEMP compression_cost_quota_gate P1 — 왜 존재하나:
per-session durable lock은 한 세션의 이중 압축만 막고 세션 *간* 동시성은
무제한이었다 (2026-08-04 12:50 실측: 8개 세션이 1초 안에 동시 압축 →
무료 티어 일일 쿼터가 남아도 분당 한도(RPM) burst 429). 이 게이트는
전 세션 압축 요약 LLM 호출을 최대 ``_MAX_CONCURRENT``개로 제한하고,
대기열을 우선순위 순서로 깨운다: 빈님이 지금 기다리는 대화 세션(0)이
cron/스케줄드 세션(1)보다 먼저 슬롯을 잡는다.

[2026-08-08] forced-commit-window 수리 (DIAG_20260808 §3.2·§6):
- **fail-open 폐지 → defer**: 180초 후 게이트 없이 진행하던 설계는 포화
  상황에서 동시성을 다시 늘리는 역설을 만들었다 (8/7 실측: active=2인데
  180s 후 추가 호출 시작 → RPM burst 재발). 일반 시도는 이제 타임아웃 시
  :class:`CompressionSlotDeferred`를 던지고 provider 호출 없이 물러난다.
- **cancel_check**: fence-cancel된 좀비 워커가 게이트 대기/슬롯 점유를
  계속하며 쿼터를 태우던 경로 차단 — 대기 슬라이스마다 확인하고
  :class:`CompressionSlotCancelled`로 즉시 탈출한다 (LLM 호출 0회 보장의
  1차 관문; 컴프레서는 provider 호출 직전에도 재확인한다).
- **progress_cb**: 게이트 대기(100~180s 실측)가 hygiene의 30s idle 예산에
  "무진전"으로 읽혀 fence가 취소되던 근본 불일치 수리 — 대기 중에도
  fence progress를 틱한다.
- **forced 모드**: 임계 1.5배 강제 커밋 창의 emergency owner 전용.
  큐 최앞(priority −1) + 연장된 유한 대기(fail-open 없음). 동시성 캡은
  그대로 지킨다.
"""

from __future__ import annotations

import contextlib
import itertools
import logging
import random
import threading
import time
from typing import Callable, Iterator, Optional

logger = logging.getLogger(__name__)

_MAX_CONCURRENT = 2
# 압축 1회 실측 8.5~64s(flash-lite) — 3분이면 큐 2바퀴 이상.
_ACQUIRE_TIMEOUT_S = 180.0
# emergency(임계 1.5배) 소유자는 fail-open 없이 유한하게 더 기다린다.
_FORCED_ACQUIRE_TIMEOUT_S = 900.0
# 대기 슬라이스 — cancel_check/progress_cb 폴링 주기이자 취소 지연 상한.
_WAIT_SLICE_S = 1.0
# RPM burst 완화용 지터. 압축 소요(수십 초) 대비 무시 가능한 크기.
_JITTER_RANGE_S = (0.2, 1.5)

_lock = threading.Lock()
_cond = threading.Condition(_lock)
_active = 0
_counter = itertools.count()
# (priority, seq) 튜플의 정렬이 곧 깨우는 순서: 낮은 priority 먼저, 같은
# priority면 먼저 온 순서(seq).
_waiters: list[tuple[int, int]] = []


class CompressionSlotCancelled(RuntimeError):
    """게이트 대기 중 fence 취소 감지 — 워커는 LLM 호출 없이 종료해야 한다."""


class CompressionSlotDeferred(RuntimeError):
    """슬롯 획득 실패(타임아웃) — provider 호출 없이 이번 사이클을 미룬다.

    구 fail-open의 대체: 게이트는 여전히 단일 실패점이 아니지만, 실패의
    방향이 "무게이트 진행"이 아니라 "무호출 연기"로 바뀌었다.
    """


def priority_for_session(session_id: str | None) -> int:
    """대화 세션=0(우선), cron/스케줄드=1. 불명은 0 (사용자 불이익 금지)."""
    sid = (session_id or "").strip().lower()
    if sid.startswith("cron"):
        return 1
    return 0


@contextlib.contextmanager
def compression_slot(
    priority: int = 0,
    *,
    cancel_check: Optional[Callable[[], bool]] = None,
    progress_cb: Optional[Callable[[], None]] = None,
    timeout_s: Optional[float] = None,
    forced: bool = False,
) -> Iterator[float]:
    """압축 요약 LLM 호출 1회를 감싸는 슬롯. yield 값 = 대기한 초.

    - ``cancel_check()``가 참이 되면 즉시 :class:`CompressionSlotCancelled`.
    - 타임아웃이면 :class:`CompressionSlotDeferred` (fail-open 없음).
    - ``forced=True``는 emergency 커밋 창 소유자: 큐 최앞 + 유한 연장 대기.
    - ``progress_cb``는 대기 슬라이스마다 호출 — fence progress 틱용.
    """
    global _active
    effective_priority = -1 if forced else priority
    deadline_s = timeout_s if timeout_s is not None else (
        _FORCED_ACQUIRE_TIMEOUT_S if forced else _ACQUIRE_TIMEOUT_S
    )
    ticket = (effective_priority, next(_counter))
    started = time.monotonic()
    acquired = False

    def _tick() -> None:
        if progress_cb is not None:
            try:
                progress_cb()
            except Exception:  # progress 틱 실패가 게이트를 죽이면 안 된다
                logger.debug("compression_gate: progress_cb raised", exc_info=True)

    def _cancelled() -> bool:
        if cancel_check is None:
            return False
        try:
            return bool(cancel_check())
        except Exception:
            logger.debug("compression_gate: cancel_check raised", exc_info=True)
            return False

    with _cond:
        _waiters.append(ticket)
        _waiters.sort()
        try:
            while True:
                if _cancelled():
                    _waiters.remove(ticket)
                    _cond.notify_all()
                    raise CompressionSlotCancelled(
                        "compression fence cancelled while waiting for a gate slot"
                    )
                if _active < _MAX_CONCURRENT and _waiters and _waiters[0] == ticket:
                    _waiters.remove(ticket)
                    _active += 1
                    acquired = True
                    break
                remaining = deadline_s - (time.monotonic() - started)
                if remaining <= 0:
                    _waiters.remove(ticket)
                    break
                _tick()
                _cond.wait(timeout=min(remaining, _WAIT_SLICE_S))
        except CompressionSlotCancelled:
            raise
        except BaseException:
            # 대기 중 인터럽트 — 티켓 회수 후 전파 (유령 티켓이 큐를 막지 않게)
            if ticket in _waiters:
                _waiters.remove(ticket)
            _cond.notify_all()
            raise
    waited = time.monotonic() - started
    if not acquired:
        logger.warning(
            "compression_gate: %.0fs 대기 후 defer (priority=%d, forced=%s, "
            "active=%d) — provider 호출 없이 이번 사이클을 미룬다",
            waited, effective_priority, forced, _active,
        )
        raise CompressionSlotDeferred(
            f"no compression slot within {deadline_s:.0f}s "
            f"(priority={effective_priority}, forced={forced})"
        )
    # 슬롯 획득 직후에도 취소를 한 번 더 확인 — 취소된 소유자가 지터/호출로
    # 넘어가기 전에 슬롯을 되돌려준다.
    if _cancelled():
        with _cond:
            _active -= 1
            _cond.notify_all()
        raise CompressionSlotCancelled(
            "compression fence cancelled right after slot acquisition"
        )
    if waited > 1.0:
        logger.info(
            "compression_gate: 슬롯 획득까지 %.1fs 대기 (priority=%d, forced=%s)",
            waited, effective_priority, forced,
        )
    # 동시 획득 직후 burst 완화용 지터 (RPM 스파이크 평탄화).
    # emergency 소유자는 이미 절벽 위라 지연 없이 바로 간다 (리뷰 L1).
    if not forced:
        time.sleep(random.uniform(*_JITTER_RANGE_S))
    try:
        yield waited
    finally:
        with _cond:
            _active -= 1
            _cond.notify_all()
