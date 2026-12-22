#!/usr/bin/env python3
"""
Tetris + Symbioid with a **secret byte control map**.

The agent may emit any byte 0..255 each tick. Only a few secret bytes actually
map to left / right / rotate / hard — the rest are dead. The coach never sees
the cipher table; it must discover which bytes do what by watching the world.

Drop quality is also learned from **real locks only** (no simulate_placement
oracle for scoring). Highscores track (game #, score) across top-outs.

Console: quiet by default; pass ``--verbose`` for six-set / event dumps.
On-screen: live Thought count always shown.

Quit: Esc.  R restarts after top-out (also auto-restarts).

Agent memory (Thoughts + Mind + Action command keys only — not board/score/cipher)
is loaded from / saved to ~/.local/share/symbioid/tetris_memory.json by default.
  --no-memory  --reset-memory  --memory PATH

  PYTHONPATH=. .venv/bin/python tetris_demo.py
  PYTHONPATH=. .venv/bin/python tetris_demo.py --verbose
  PYTHONPATH=. .venv/bin/python tetris_demo.py --spectral
  PYTHONPATH=. .venv/bin/python tetris_demo.py --spectral-primary
  PYTHONPATH=. .venv/bin/python tetris_demo.py --headless --games 3 --no-memory
"""

from __future__ import annotations

import argparse
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generator, Iterable

try:
    import pygame
except ImportError:
    print("pygame required:  .venv/bin/pip install pygame", file=sys.stderr)
    sys.exit(1)

from symbioid import (
    Sensor,
    Symbioid,
    default_memory_path,
    format_six_set_line,
    save_memory,
    set_console_emit,
    try_load_into,
)
from symbioid.world.tetris import (
    VALID_ACTIONS,
    ActionCipher,
    PIECE_COLORS,
    PIECE_NAMES,
    TetrisWorld,
    piece_cells,
)
from symbioid.world.tetris_learn import (
    TetrisCoach,
    lock_pose_key,
    lock_pose_rc_key,
    pose_hole_features,
)

# Stable host id so Thought/Action content keys match across runs
HOST_ID = "sym-tetris-byte-learner"
DEFAULT_MEMORY = default_memory_path("tetris_memory.json")


CELL = 28
COLS, ROWS = 10, 20
BOARD_W, BOARD_H = COLS * CELL, ROWS * CELL
SIDE = 280
# Plots under the board: Active / Inactive / Mint rate / Live residual (v0.0.62)
# Cumulative admits_mint is NOT plotted (monotonic event counter — not GC'd).
PLOT_H = 72  # height per plot panel (4 panels; was 88×3)
PLOT_GAP = 5
PLOT_MARGIN = 10
PLOT_HISTORY = 1024  # game turns (piece locks) on the x-axis window
N_PLOTS = 4
MARGIN_X = 20
MARGIN_Y = 20
FOOTER_H = 28
W = BOARD_W + SIDE + MARGIN_X * 2 + 24
# Board + under-board plots; right panel stays gameplay-only
H = (
    MARGIN_Y
    + BOARD_H
    + PLOT_MARGIN
    + N_PLOTS * PLOT_H
    + (N_PLOTS - 1) * PLOT_GAP
    + FOOTER_H
    + MARGIN_Y
)
FPS = 24  # slightly lower draw rate (v0.0.67) — free CPU for placement reasoning
# v0.0.67: slower pieces + process-level ≤50% CPU + more placement rescores when cool.
CMD_EVERY = 1
SAMPLE_EVERY = 2
PULSE_EVERY = 3
PULSES_PRE_CMD = 0
PULSES_ON_LOCK = 1
PLACE_EVERY = 1
# More placement reasoning when under CPU cap (shedder still skips when hot)
TARGET_RESCORE_EVERY = 6  # was 10 — re-score more often; gravity is slower so cost ok
TARGET_RESCORE_EVERY_HOT = 14  # when over CPU cap / frame budget
MID_GAME_GC_EVERY = 90
MID_GAME_HARD_CAP = 12000
END_GAME_HARD_CAP = 14000
MID_GAME_INACTIVE_TRIGGER = 5000
CREDIT_PROTECT_LOCKS = 24
CREDIT_PROTECT_MIN_VALENCE = 0.25
GRAVITY_INTERVAL = 120  # ~5.0 s/row @ 24 FPS — trade play speed for reasoning time
GRAPH_PLACEMENT_WEIGHT = 0.75  # lean more on network packing heat
DEFAULT_ELIGIBILITY_WINDOW = 36
RESTART_DELAY_FRAMES = max(12, FPS // 2)
FACE_TICK_INTERVAL = 0.15  # ~6.7 Hz faces (was 0.1)
FRAME_BUDGET_MS = 20.0  # tighter per-frame busy target (~ half of 1/24 s)
# Network + process CPU caps (v0.0.66/67)
NETWORK_CPU_FRACTION = 0.50
NETWORK_CPU_WINDOW_S = 0.50
NETWORK_CPU_MAX_SLEEP_S = 0.12  # allow catching up to 50% (was 0.05)
# Whole-process busy fraction (draw+coach+network): sleep so busy/wall ≤ this
PROCESS_CPU_FRACTION = 0.50
PERF_LOG_EVERY = 30


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Symbioid Tetris learning demo")
    p.add_argument(
        "--verbose",
        "-v",
        action="store_true",
        default=False,
        help="Enable console dumps (six-sets, map events, coach logs). Default: off.",
    )
    p.add_argument(
        "--memory",
        type=Path,
        default=DEFAULT_MEMORY,
        help=f"Agent memory JSON path (Thoughts+Mind only). Default: {DEFAULT_MEMORY}",
    )
    p.add_argument(
        "--no-memory",
        action="store_true",
        help="Do not load or save agent memory.",
    )
    p.add_argument(
        "--reset-memory",
        action="store_true",
        help="Delete memory file before start (fresh Mind; still saves on exit unless --no-memory).",
    )
    p.add_argument(
        "--spectral",
        action="store_true",
        help="Hybrid residual FFT mix + holonomic + phase Hebb (Links still spread).",
    )
    p.add_argument(
        "--spectral-primary",
        action="store_true",
        help="Mode B: FFT mix only (no Link spread/Hebb); implies spectral substrate.",
    )
    p.add_argument(
        "--no-spectral",
        action="store_true",
        help="Force spectral substrate off (graph dynamics only).",
    )
    p.add_argument(
        "--headless",
        action="store_true",
        help="No GUI; run multi-game placement metric and exit.",
    )
    p.add_argument(
        "--games",
        type=int,
        default=3,
        help="With --headless: number of games to play (default 3).",
    )
    p.add_argument(
        "--max-frames",
        type=int,
        default=12000,
        help="With --headless: max frames per game before force end (default 12000).",
    )
    p.add_argument(
        "--seed",
        type=int,
        default=1,
        help="With --headless: RNG seed for world+coach (default 1).",
    )
    p.add_argument(
        "--eligibility-window",
        type=int,
        default=DEFAULT_ELIGIBILITY_WINDOW,
        help=(
            "Cmd-tick eligibility depth for lock credit "
            f"(default {DEFAULT_ELIGIBILITY_WINDOW}). 0 disables."
        ),
    )
    p.add_argument(
        "--no-eligibility",
        action="store_true",
        help="Disable trajectory eligibility credit (landing-cell only, v0.0.33).",
    )
    p.add_argument(
        "--c-streak-bonus",
        type=float,
        default=0.0,
        help="Phase 2: soft board valence bonus while on C-streak (default 0=off).",
    )
    p.add_argument(
        "--no-warm-start",
        action="store_true",
        help="Disable positive prior on newly minted Action poles (TFT nice).",
    )
    p.add_argument(
        "--graph-weight",
        type=float,
        default=GRAPH_PLACEMENT_WEIGHT,
        help=(
            "Network vs coach blend in choose_target "
            f"(default {GRAPH_PLACEMENT_WEIGHT}; higher = more graph heat)."
        ),
    )
    return p.parse_args(argv)


def thought_count(s: Symbioid) -> int:
    return len(s.thoughts)


def live_observation_registry_count(mind) -> int:
    """
    Live residual: Observation content keys still registered on Mind.

    Falls when ``purge_ephemeral_registry`` / eviction unregisters poles
    (mid-game GC). Not the same as ``admits_mint`` (lifetime mint events).
    """
    obs = getattr(mind, "_observations", None)
    if obs is None:
        return 0
    lock = getattr(mind, "_lock", None)
    if lock is not None:
        with lock:
            return len(obs)
    return len(obs)


def mint_rate_delta(admits_now: int, admits_prev: int | None) -> int:
    """
    Mint events since last sample (Δ ``admits_mint``).

    Never decrements ``admits_mint`` — rate is a derived series only.
    First sample returns 0 (no prior baseline).
    """
    if admits_prev is None:
        return 0
    return max(0, int(admits_now) - int(admits_prev))


def thought_counts_active_inactive(s: Symbioid) -> tuple[int, int]:
    """
    Active = Thoughts currently in an Innerface *active* six-set.
    Inactive = other Thoughts still on the host graph (seeds, laws, awareness,
    superseded scaffolding not yet pruned, etc.).

    Snapshots under locks so concurrent face threads cannot mutate during count.
    """
    active_tids: set[str] = set()
    inner = s.innerface
    with inner._local_lock:
        active_ids = list(inner.active_ids.keys())
        for sid in active_ids:
            store = (
                inner.completed_formations.get(sid)
                or inner.completed_syncs.get(sid)
                or inner.completed_integrates.get(sid)
            )
            if store:
                active_tids.update(list(store.keys()))
    with s.graph_lock:
        host_ids = set(s.thoughts.keys())
    n_active = len(active_tids & host_ids)
    n_inactive = max(0, len(host_ids) - n_active)
    return n_active, n_inactive


def _geo_intent_for_target(world: TetrisWorld, coach: TetrisCoach) -> str | None:
    """Cheap micro-intent from current piece vs coach._target (no scoring)."""
    if world.active is None or coach._target is None:
        return None
    tgt_rot, tgt_col = coach._target
    cur = world.active
    if cur.rotation % 4 != int(tgt_rot) % 4:
        return "rotate"
    if cur.col < int(tgt_col):
        return "right"
    if cur.col > int(tgt_col):
        return "left"
    return "hard"


def frame_over_budget(last_frame_ms: float, *, budget_ms: float = FRAME_BUDGET_MS) -> bool:
    """True when the previous frame exceeded the soft wall-clock budget."""
    return float(last_frame_ms) > float(budget_ms) > 0.0


@dataclass
class NetworkCpuGovernor:
    """
    Cap Symbioid *network* work to a fraction of wall-clock CPU (default 50%).

    Charges time spent in sample / pulse / placement / GC. When charged network
    time exceeds ``fraction * wall``, sleeps until the ratio is restored (bounded
    sleep). ``over_cap()`` drives shedder + face throttle.
    """

    fraction: float = NETWORK_CPU_FRACTION
    window_s: float = NETWORK_CPU_WINDOW_S
    max_sleep_s: float = NETWORK_CPU_MAX_SLEEP_S
    network_s: float = 0.0
    wall_start: float = field(default_factory=time.perf_counter)
    sleep_s_total: float = 0.0
    charge_count: int = 0

    def reset(self) -> None:
        self.network_s = 0.0
        self.wall_start = time.perf_counter()
        self.sleep_s_total = 0.0
        self.charge_count = 0

    def wall_s(self) -> float:
        return max(1e-9, time.perf_counter() - self.wall_start)

    def ratio(self) -> float:
        return self.network_s / self.wall_s()

    def over_cap(self) -> bool:
        # Need a little wall time before judging
        if self.wall_s() < 0.02:
            return False
        return self.network_s > float(self.fraction) * self.wall_s()

    def charge(self, dt_s: float) -> float:
        """Account network work ``dt_s`` seconds; sleep if over cap. Returns sleep s."""
        if dt_s <= 0:
            return 0.0
        self.network_s += float(dt_s)
        self.charge_count += 1
        return self.yield_if_needed()

    def yield_if_needed(self) -> float:
        """Sleep so network_s <= fraction * wall. Returns seconds slept."""
        wall = self.wall_s()
        frac = max(0.05, min(0.95, float(self.fraction)))
        if self.network_s <= frac * wall:
            self._maybe_slide_window(wall)
            return 0.0
        # network <= frac * (wall + sleep)  =>  sleep >= network/frac - wall
        need = self.network_s / frac - wall
        if need <= 0:
            return 0.0
        # Loop sleeps until under cap (bounded per iteration)
        slept_total = 0.0
        for _ in range(8):
            chunk = min(float(self.max_sleep_s), need - slept_total)
            if chunk <= 0.0005:
                break
            time.sleep(chunk)
            slept_total += chunk
            wall = self.wall_s()
            if self.network_s <= frac * wall:
                break
        self.sleep_s_total += slept_total
        self._maybe_slide_window(self.wall_s())
        return slept_total

    def _maybe_slide_window(self, wall: float) -> None:
        win = max(0.1, float(self.window_s))
        if wall <= win:
            return
        # Keep half of history so ratio tracks recent load
        scale = 0.5
        self.network_s *= scale
        self.wall_start = time.perf_counter() - wall * scale

    @contextmanager
    def work(self) -> Generator[None, None, None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            self.charge(time.perf_counter() - t0)


def process_cpu_yield(
    busy_s: float,
    *,
    fraction: float = PROCESS_CPU_FRACTION,
    min_period_s: float | None = None,
) -> float:
    """
    Sleep so busy/(busy+idle) ≤ fraction (process-level ~%CPU on one core).

    ``busy_s`` should exclude prior sleep in this frame. Returns seconds slept.
    """
    frac = max(0.05, min(0.95, float(fraction)))
    busy = max(0.0, float(busy_s))
    if busy <= 0:
        return 0.0
    # busy <= frac * period  =>  period >= busy/frac  =>  sleep >= busy*(1/frac - 1)
    need = busy * (1.0 / frac - 1.0)
    if min_period_s is not None:
        # Also honor min frame period (e.g. 1/FPS) if longer than 50% yield
        need = max(need, float(min_period_s) - busy)
    if need <= 0.0005:
        return 0.0
    # Cap single sleep so we can still process events (~200ms max)
    sleep_s = min(0.20, need)
    time.sleep(sleep_s)
    return sleep_s


def apply_face_cpu_throttle(s: Symbioid, *, over_cap: bool) -> None:
    """
    When over CPU cap: slow faces a lot; if still hot, disable face workers
    until under cap again (main loop still runs placement).
    """
    base = float(FACE_TICK_INTERVAL)
    slow = base * 6.0  # ~1 Hz when base is 0.15
    for face in (s.interface, s.innerface, s.outerface):
        if face is None:
            continue
        if over_cap:
            face.tick_interval = slow
            face.enabled = False  # v0.0.67: hard pause faces under CPU pressure
        else:
            face.tick_interval = base
            face.enabled = True


def cached_graph_intent(
    s: Symbioid,
    world: TetrisWorld,
    coach: TetrisCoach,
    frame: int,
    *,
    place_every: int = PLACE_EVERY,
    force_geo_only: bool = False,
    rescore_every: int | None = None,
) -> tuple[str | None, float, list, str]:
    """
    Placement control (v0.0.58): **always** refresh left/right/hard from current
    col vs target (fixes overshoot from caching "right" for N frames).

    Expensive ``choose_target`` only on new piece, stuck lateral, or
    ``rescore_every`` / ``TARGET_RESCORE_EVERY`` interval — not every frame.

    ``force_geo_only`` (v0.0.65): skip expensive rescore when frame-budget shedder
    trips — keep existing target / geo walk only (new piece still scores once).
    """
    _ = place_every  # kept for API compatibility; geo is always fresh
    net = bool(getattr(coach, "network_primary", True))
    play = coach.play_ready() or coach.map_complete()
    poles = policy_state_poles(s, world)

    # New piece (after a prior piece) → force re-score; first touch only stamps key
    piece_key = None
    if world.active is not None:
        a = world.active
        piece_key = (a.kind, world.pieces_placed, a.rotation % 4)
    last_piece = getattr(coach, "_intent_piece_key", None)
    if piece_key is not None and last_piece is None:
        coach._intent_piece_key = piece_key  # type: ignore[attr-defined]
        new_piece = False
    elif piece_key is not None and piece_key != last_piece:
        coach._intent_piece_key = piece_key  # type: ignore[attr-defined]
        coach._target = None  # force re-score for new piece
        coach._target_score_frame = -999  # type: ignore[attr-defined]
        new_piece = True
    else:
        new_piece = False

    stuck = int(getattr(coach, "_stuck_lateral", 0) or 0) >= 2
    last_score_f = int(getattr(coach, "_target_score_frame", -999) or -999)
    rescore_iv = int(
        TARGET_RESCORE_EVERY if rescore_every is None else rescore_every
    )
    need_rescore = (
        coach._target is None
        or new_piece
        or stuck
        or (rescore_iv > 0 and (frame - last_score_f) >= rescore_iv)
    )
    # Shedder: drop interval rescores (keep new-piece / missing-target / stuck)
    if force_geo_only and not new_piece and coach._target is not None and not stuck:
        need_rescore = False

    if need_rescore and world.active is not None and (
        play or (net and coach.graph_placement_bonus is not None)
    ):
        # Full path: choose_target + mind + bias
        preferred, g_bias, poles, hint = graph_preferred_intent(s, world, coach)
        coach._target_score_frame = frame  # type: ignore[attr-defined]
        return preferred, float(g_bias), poles, str(hint or "")

    # Fast path: target already set — only update geo from *current* col/rot
    geo = _geo_intent_for_target(world, coach)
    preferred = geo
    hint = f"geo:{geo}" if geo else ""
    if coach.wants_hard_now(world):
        preferred = "hard"
        hint = "hard@stuck" if stuck else "hard@align"
    # Soft Mind peek only when rescoring is rare (optional, cheapish)
    if preferred is not None and play:
        g_bias = 0.98 if preferred == "hard" else 0.93
    elif preferred is not None:
        g_bias = 0.50
    else:
        g_bias = 0.0
    if preferred is not None:
        th = s.mind.ensure_action_thought("tetris", preferred, host_id=s.id)
        s.add_thought(th)
        s.stimulate(th, 1.35 if net else 0.9)
    return preferred, float(g_bias), poles, str(hint or "")


def _trim_inactive_archives(inner, *, max_inactive_sets: int = 64) -> int:
    """
    Drop oldest *inactive* completed six-set archive entries past ``max_inactive_sets``.

    Host Thoughts are not removed here — call ``prune_inactive_thoughts`` first so
    poles that only lived in those sets can leave the graph. Archives are metadata
    for inactive sets; unbounded growth keeps pointing at long-dead structure.
    Returns number of set archives removed.
    """
    dropped = 0
    with inner._local_lock:
        active = set(inner.active_ids.keys())
        for store_map in (
            inner.completed_formations,
            inner.completed_syncs,
            inner.completed_integrates,
        ):
            inactive_sids = [sid for sid in list(store_map.keys()) if sid not in active]
            # Preserve insertion order: drop oldest excess
            excess = len(inactive_sids) - int(max_inactive_sets)
            if excess <= 0:
                continue
            for sid in inactive_sids[:excess]:
                store_map.pop(sid, None)
                dropped += 1
            # Keep _active_order clean if it tracks completed ids
            order = getattr(inner, "_active_order", None)
            if isinstance(order, list):
                kill = set(inactive_sids[:excess])
                inner._active_order = [x for x in order if x not in kill]
    return dropped


# Content-key fragments that carry packing / placement credit (keep mid-game).
_POLICY_PACKING_FRAGMENTS = (
    ":place",
    "holes_",
    "well_",
    "pred_",
    "holes_freed",
    "holes_fill",
    "last_d_holes",
)


def _ensure_credit_protect(s: Symbioid) -> dict[str, int]:
    """content_key → locks remaining before GC may treat as unprotected."""
    m = getattr(s, "_credit_protect_ttl", None)
    if not isinstance(m, dict):
        m = {}
        s._credit_protect_ttl = m  # type: ignore[attr-defined]
    return m


def note_credit_protect(
    s: Symbioid,
    keys: Iterable[str],
    *,
    locks: int = CREDIT_PROTECT_LOCKS,
) -> int:
    """
    Protect landing / eligibility content keys for ``locks`` subsequent locks.

    Does not change ``admits_mint``. Used so mid-game hard-cap / forget skip
    recently credited poles (v0.0.63).
    """
    if locks <= 0:
        return 0
    ttl = _ensure_credit_protect(s)
    n = 0
    for ck in keys:
        cks = str(ck).strip()
        if not cks:
            continue
        prev = int(ttl.get(cks, 0) or 0)
        ttl[cks] = max(prev, int(locks))
        n += 1
    return n


def tick_credit_protect(s: Symbioid) -> int:
    """Age credit TTL by one lock. Returns keys expired this tick."""
    ttl = getattr(s, "_credit_protect_ttl", None)
    if not isinstance(ttl, dict) or not ttl:
        return 0
    expired = 0
    dead: list[str] = []
    for ck, left in list(ttl.items()):
        n = int(left) - 1
        if n <= 0:
            dead.append(ck)
            expired += 1
        else:
            ttl[ck] = n
    for ck in dead:
        ttl.pop(ck, None)
    return expired


def policy_packing_protect_ids(
    s: Symbioid,
    *,
    min_valence: float = CREDIT_PROTECT_MIN_VALENCE,
) -> set[str]:
    """
    Thought ids to keep during soft/hard GC: credit TTL + act: + high-valence
    packing/place poles still on Mind registries.
    """
    protect: set[str] = set()
    mind = s.mind
    ttl = getattr(s, "_credit_protect_ttl", None) or {}
    with mind._lock:
        for ck, left in list(ttl.items()):
            if int(left) <= 0:
                continue
            obs = mind._observations.get(ck)
            if obs is None:
                obs = mind._actions.get(ck)
            if obs is not None:
                protect.add(obs.id)
        for ck, th in mind._actions.items():
            if th is not None:
                protect.add(th.id)
        for ck, th in mind._observations.items():
            if th is None:
                continue
            cks = str(ck)
            if cks.startswith("act:"):
                protect.add(th.id)
                continue
            v = float(mind._valence.get(ck, 0.0) or 0.0)
            if v < float(min_valence):
                continue
            if any(f in cks for f in _POLICY_PACKING_FRAGMENTS):
                protect.add(th.id)
    return protect


def game_boundary_gc(
    s: Symbioid,
    *,
    tier: str = "full",
    max_forget_passes: int = 16,
    hard_cap: int = END_GAME_HARD_CAP,
    max_inactive_archives: int = 64,
) -> dict[str, int]:
    """
    Multi-game survival GC (v0.0.57+; two-tier v0.0.63; caps v0.0.64).

    **tier=\"full\"** (game boundary / top-out / R restart):
      purge_ephemeral cell+packing registry, prune, cold-forget, hard-cap.

    **tier=\"light\"** (mid-game only):
      prune scaffolds + cold junk + hard-cap **without** full purge_ephemeral,
      so act: / high-valence packing / :place registry keys stay for credit.
      Hard-cap also skips credit-TTL + policy packing poles.

    Pulse/placement throttles stay in module constants (skill/CPU: loosen GC first).
    """
    use_full = str(tier).lower() != "light"
    with s.graph_lock:
        before = len(s.thoughts)
    mind = s.mind
    old_need = int(getattr(mind, "forget_cold_cycles", 64) or 64)
    old_max = int(getattr(mind, "forget_max_per_pass", 64) or 64)
    # Light: milder forget so recently hot packing poles are less likely culled
    mind.forget_cold_cycles = 4 if use_full else 12
    mind.forget_max_per_pass = max(old_max, 4096 if use_full else 1024)
    purged = 0
    pruned = 0
    forgotten = 0
    hard = 0
    archives = 0
    extra_ids = policy_packing_protect_ids(s)
    old_extra = getattr(s, "_gc_extra_protect_ids", None)
    s._gc_extra_protect_ids = extra_ids  # type: ignore[attr-defined]
    # Pause face workers during GC (v0.0.65) — reduces lock thrash / soft-hang
    faces = (getattr(s, "interface", None), getattr(s, "innerface", None), getattr(s, "outerface", None))
    face_was: list[tuple[Any, bool]] = []
    for face in faces:
        if face is None:
            continue
        face_was.append((face, bool(getattr(face, "enabled", True))))
        face.enabled = False
    try:
        if use_full and hasattr(mind, "purge_ephemeral_registry"):
            protect_ck = set(_ensure_credit_protect(s).keys())
            # Boundary only: full cell+packing purge (honor credit-TTL keys)
            purged = int(
                mind.purge_ephemeral_registry(protect_keys=protect_ck) or 0
            )
        # Light mid-game (v0.0.65 anti-remint): NO registry purge — cell_r purge
        # + SAMPLE_EVERY caused remint thrash that hung the machine at low scores.
        if hasattr(s.innerface, "prune_inactive_thoughts"):
            pruned = int(s.innerface.prune_inactive_thoughts() or 0)
        for _ in range(max(1, int(max_forget_passes))):
            n = int(s.innerface.forget_cold_thoughts() or 0)
            forgotten += n
            if n == 0:
                break
        if hasattr(s.innerface, "prune_inactive_thoughts"):
            pruned += int(s.innerface.prune_inactive_thoughts() or 0)
        archives = int(_trim_inactive_archives(
            s.innerface, max_inactive_sets=int(max_inactive_archives)
        ) or 0)
        with s.graph_lock:
            n_now = len(s.thoughts)
        if n_now > int(hard_cap):
            protected = s.innerface._protected_thought_ids()
            protected |= extra_ids
            with mind._lock:
                for t in mind._actions.values():
                    if t is not None:
                        protected.add(t.id)
            victims: list[tuple[int, str]] = []
            with s.graph_lock:
                for tid, th in list(s.thoughts.items()):
                    if tid in protected:
                        continue
                    last = int(getattr(th, "last_hot_cycle", -1) or -1)
                    victims.append((last, tid))
                victims.sort(key=lambda x: x[0])
                need = n_now - int(hard_cap)
                for _, tid in victims[: max(0, need)]:
                    if s._remove_thought_unlocked(tid) is not None:
                        hard += 1
    finally:
        mind.forget_cold_cycles = old_need
        mind.forget_max_per_pass = old_max
        if old_extra is None:
            try:
                delattr(s, "_gc_extra_protect_ids")
            except AttributeError:
                s._gc_extra_protect_ids = None  # type: ignore[attr-defined]
        else:
            s._gc_extra_protect_ids = old_extra  # type: ignore[attr-defined]
        for face, was in face_was:
            face.enabled = was
    with s.graph_lock:
        after = len(s.thoughts)
    return {
        "thoughts_before": before,
        "thoughts_after": after,
        "pruned": pruned,
        "forgotten": forgotten,
        "purged_registry": purged,
        "archives_trimmed": archives,
        "hard_cap": hard,
        "removed": max(0, before - after),
        "tier": 1 if use_full else 0,
        "tier_name": "full" if use_full else "light",
    }


def maybe_mid_game_gc(
    s: Symbioid,
    frame: int,
    *,
    inactive_count: int | None = None,
    force: bool = False,
) -> dict[str, int] | None:
    """
    Mid-game **light** GC (v0.0.63+): prune + forget + hard-cap; no registry purge
    (v0.0.65 anti-remint). Full purge only at game boundary.
    """
    if not force:
        if MID_GAME_GC_EVERY <= 0 or frame <= 0 or frame % MID_GAME_GC_EVERY != 0:
            return None
    if inactive_count is not None and not force:
        if inactive_count < (MID_GAME_INACTIVE_TRIGGER // 2) and thought_count(s) < (
            MID_GAME_HARD_CAP // 2
        ):
            return None
    return game_boundary_gc(
        s,
        tier="light",
        max_forget_passes=3,
        hard_cap=MID_GAME_HARD_CAP,
        max_inactive_archives=48,
    )


def maybe_mid_game_gc_budgeted(
    s: Symbioid,
    frame: int,
    *,
    last_frame_ms: float = 0.0,
    inactive_count: int | None = None,
    force: bool = False,
) -> dict[str, int] | None:
    """Like maybe_mid_game_gc but skips when previous frame was over budget."""
    if frame_over_budget(last_frame_ms) and not force:
        return None
    # force + over budget: still allow only if inactive is extreme
    if force and frame_over_budget(last_frame_ms):
        if inactive_count is None or int(inactive_count) < MID_GAME_INACTIVE_TRIGGER * 2:
            return None
    return maybe_mid_game_gc(
        s, frame, inactive_count=inactive_count, force=force
    )


def build_symbioid(
    world: TetrisWorld,
    *,
    spectral: bool = False,
    spectral_primary: bool = False,
) -> Symbioid:
    """
    Sensors: full 10×20 cell map (block / hole / open) + meta
    (piece_id, next_id, lines, last_byte, holes_n, last_d_holes).

    Cell sensors use awareness=False (terminator only) to avoid 200 full
    awareness six-sets. Sampling is change-only (see sample_into_symbioid).
    Packing meta (holes_n / last_d_holes) gives the Thought graph explicit
    insight into sealed-hole count and last lock's hole delta.

    spectral / spectral_primary: Mind FFT substrate (hybrid residual or Mode B).
    Default (neither): graph-only dynamics for stable baseline play.
    """
    s = Symbioid(id=HOST_ID, label="tetris-byte-learner")
    s.interface.continuous_inputs = False
    s.outerface.wait_for_feedback = False

    if spectral_primary or spectral:
        s.mind.enable_spectral_demo(
            phase_hebb=True, primary=bool(spectral_primary)
        )
    else:
        s.mind.set_dynamics_mode("graph")
        s.mind.spectral_mix_enabled = False
        s.mind.holonomic_store_enabled = False
        s.mind.hebb_phase_enabled = False

    # Face workers: formation drain only; main loop owns full-graph pulse
    s.interface.tick_interval = float(FACE_TICK_INTERVAL)
    s.innerface.tick_interval = float(FACE_TICK_INTERVAL)
    s.outerface.tick_interval = float(FACE_TICK_INTERVAL)
    s.interface.skip_global_pulse = True  # type: ignore[attr-defined]
    # Memory-first (v0.0.64): colder poles linger longer before forget_cold
    s.mind.forget_cold_cycles = 40  # was 24
    s.mind.forget_max_per_pass = 256
    # Learning structure (P0): avoid cell co-fire storms / zombie syncs.
    # Band B+: slightly larger WM for packing credit under slower gravity.
    s.innerface.cofire_meta_only = True
    s.innerface.allow_cross_channel_follows = False
    s.innerface.max_active_syncs = 128  # was 112
    s.innerface.max_active_senses = 256  # was 224
    s.innerface.max_active_integrates = 128  # was 112
    s.innerface.max_active_integrates_per_channel = 10  # was 8
    # Packing meta participates in co-fire / policy poles
    s.innerface.cofire_meta_labels = tuple(
        dict.fromkeys(
            list(s.innerface.cofire_meta_labels)
            + [
                "holes_n",
                "last_d_holes",
                "well_n",
                "max_well_n",
                "pred_d_holes",
                "holes_freed",
                "holes_fill_n",
            ]
        )
    )
    s.mind.max_follows_registry = 4096
    s.mind.max_integrates_registry = 4096
    s.mind.policy_registry_priority = True
    # Held packing readings for sensor.transfer (updated on sample / lock / target)
    s._pack_holes = 0.0  # type: ignore[attr-defined]
    s._last_d_holes = 0.0  # type: ignore[attr-defined]
    s._pack_well = 0.0  # type: ignore[attr-defined]
    s._pack_max_well = 0.0  # type: ignore[attr-defined]
    # Foresight for current placement target (how many holes this drop frees/creates)
    s._pred_d_holes = 0.0  # type: ignore[attr-defined]
    s._holes_freed = 0.0  # type: ignore[attr-defined]  # max(0, -pred_d_holes)
    s._holes_fill_n = 0.0  # type: ignore[attr-defined]  # landing cells that are holes

    # Last cell readings for change-only formation (sensor_id → float)
    s._cell_last_reading: dict[str, float] = {}  # type: ignore[attr-defined]
    s._cell_rc: dict[str, tuple[int, int]] = {}  # type: ignore[attr-defined]
    # Reverse index for ROI / dirty-rect sampling (avoid walking all 200 sensors)
    s._cell_by_rc: dict[tuple[int, int], object] = {}  # type: ignore[attr-defined]
    s._cell_prev_active: set[tuple[int, int]] = set()  # type: ignore[attr-defined]
    s._cell_last_lines: int = 0  # type: ignore[attr-defined]

    # Full playfield map: one sensor per cell (stable ids; no full awareness)
    for r in range(world.rows):
        for c in range(world.cols):
            label = f"cell_r{r:02d}_c{c:02d}"

            def _cell_xfer(
                _w: dict,
                wo: TetrisWorld = world,
                row: int = r,
                col: int = c,
            ) -> float:
                return wo.cell_reading(row, col, with_active=True)

            sen = s.add_sensor(
                Sensor(id=f"{HOST_ID}:sen:{label}", label=label),
                awareness=False,
            )
            sen.transfer = _cell_xfer
            s._cell_rc[sen.id] = (r, c)  # type: ignore[attr-defined]
            s._cell_by_rc[(r, c)] = sen  # type: ignore[attr-defined]

    def piece_id_n(_w: dict, wo: TetrisWorld = world) -> float:
        if wo.active is None:
            return 0.0
        return PIECE_NAMES.index(wo.active.kind) / 6.0

    def next_id_n(_w: dict, wo: TetrisWorld = world) -> float:
        kind = getattr(wo, "next_kind", None)
        if kind is None or kind not in PIECE_NAMES:
            return 0.0
        return PIECE_NAMES.index(kind) / 6.0

    def holes_n(_w: dict, _s: Symbioid = s) -> float:
        # Absolute sealed-hole count, scaled (~0..1 for typical boards)
        return min(1.0, max(0.0, float(getattr(_s, "_pack_holes", 0.0)) / 40.0))

    def last_d_holes_n(_w: dict, _s: Symbioid = s) -> float:
        # Last lock Δholes, compressed to [-1, 1] (÷8 holes ≈ full-scale)
        return max(-1.0, min(1.0, float(getattr(_s, "_last_d_holes", 0.0)) / 8.0))

    def well_n(_w: dict, _s: Symbioid = s) -> float:
        return min(1.0, max(0.0, float(getattr(_s, "_pack_well", 0.0)) / 40.0))

    def max_well_n(_w: dict, _s: Symbioid = s) -> float:
        return min(1.0, max(0.0, float(getattr(_s, "_pack_max_well", 0.0)) / 20.0))

    def pred_d_holes_n(_w: dict, _s: Symbioid = s) -> float:
        # Predicted net Δholes for current target pose (negative = frees holes)
        return max(-1.0, min(1.0, float(getattr(_s, "_pred_d_holes", 0.0)) / 8.0))

    def holes_freed_n(_w: dict, _s: Symbioid = s) -> float:
        # How many holes this target placement is predicted to free (net)
        return min(1.0, max(0.0, float(getattr(_s, "_holes_freed", 0.0)) / 8.0))

    def holes_fill_n(_w: dict, _s: Symbioid = s) -> float:
        # Existing hole cells covered by target landing footprint
        return min(1.0, max(0.0, float(getattr(_s, "_holes_fill_n", 0.0)) / 4.0))

    for label, transfer in (
        ("piece_id", piece_id_n),
        ("next_id", next_id_n),
        ("lines", lambda w, wo=world: min(1.0, wo.lines / 50.0)),
        ("last_byte", lambda w, wo=world: wo.last_byte / 255.0),
        ("holes_n", holes_n),
        ("last_d_holes", last_d_holes_n),
        ("well_n", well_n),
        ("max_well_n", max_well_n),
        ("pred_d_holes", pred_d_holes_n),
        ("holes_freed", holes_freed_n),
        ("holes_fill_n", holes_fill_n),
    ):
        sen = s.add_sensor(Sensor(id=f"{HOST_ID}:sen:{label}", label=label))
        sen.transfer = transfer

    from symbioid import Actuator

    out = s.add_actuator(Actuator(id=f"{HOST_ID}:act:byte", label="byte"))
    out.output = 0.0
    out.output_step = 1.0 / 255.0

    # Phase B: seed Action poles so recommend_action can hit left/right/rotate/hard
    for tok in VALID_ACTIONS:
        th = s.mind.ensure_action_thought("tetris", tok, host_id=s.id, with_labels=True)
        s.add_thought(th)
    return s


# Meta sensor labels used as stable policy state (always sampled)
_POLICY_META_LABELS = frozenset(
    {
        "piece_id",
        "next_id",
        "lines",
        "last_byte",
        "holes_n",
        "last_d_holes",
        "well_n",
        "max_well_n",
        "pred_d_holes",
        "holes_freed",
        "holes_fill_n",
    }
)
_PACKING_META_LABELS = frozenset(
    {
        "holes_n",
        "last_d_holes",
        "well_n",
        "max_well_n",
        "pred_d_holes",
        "holes_freed",
        "holes_fill_n",
    }
)
_FORESIGHT_META_LABELS = frozenset(
    {"pred_d_holes", "holes_freed", "holes_fill_n"}
)


def policy_state_poles(s: Symbioid, world: TetrisWorld) -> list:
    """
    Phase B state for Mind.recommend_action — not the full 200-cell dump.

    Includes:
      - last Observations for meta sensors (piece/next/lines/byte)
      - registered Mind Observations for those channels
      - Observations for cells currently occupied by the active piece (if known)
    """
    poles: list = []
    seen: set[str] = set()

    def _add(t) -> None:
        if t is None or t.id in seen:
            return
        seen.add(t.id)
        poles.append(t)

    # Last obs by sensor id (innerface map)
    with s.innerface._local_lock:
        last_by = dict(s.innerface._last_obs_by_sensor)
    label_by_sid = {sen.id: (sen.label or "") for sen in s.sensors}
    for sid, obs in last_by.items():
        lab = label_by_sid.get(sid, "")
        if lab in _POLICY_META_LABELS or lab.startswith("cell_"):
            # Prefer meta always; cells only if active-occupied (filtered below)
            if lab in _POLICY_META_LABELS:
                _add(obs)

    # Mind registry: meta content keys + any key matching meta labels
    with s.mind._lock:
        for ck, th in s.mind._observations.items():
            if any(m in ck for m in _POLICY_META_LABELS):
                _add(th)

    # Active piece cells → include matching last-obs / registry poles
    active_rc: set[tuple[int, int]] = set()
    if world.active is not None:
        for r, c in world.active.cells():
            if 0 <= r < world.rows and 0 <= c < world.cols:
                active_rc.add((r, c))
    cell_rc = getattr(s, "_cell_rc", {}) or {}
    for sid, (r, c) in cell_rc.items():
        if (r, c) not in active_rc:
            continue
        obs = last_by.get(sid)
        if obs is not None:
            _add(obs)
        # registry by sensor id fragment
        with s.mind._lock:
            for ck, th in s.mind._observations.items():
                if sid in ck or f"cell_r{r:02d}_c{c:02d}" in ck:
                    _add(th)

    # Fallback: any last obs if still empty (early game)
    if not poles:
        for obs in last_by.values():
            _add(obs)
    return poles


def _cell_obs_index(s: Symbioid) -> dict[str, list[tuple[str, object]]]:
    """
    Map ``cell_rXX_cYY`` label → [(content_key, observation Thought), ...].

    Rebuilt when Mind observation count changes (O(|obs|) once per generation).
    """
    import re

    n = 0
    with s.mind._lock:
        n = len(s.mind._observations)
        if (
            getattr(s, "_cell_obs_gen", None) == n
            and getattr(s, "_cell_obs_index", None) is not None
        ):
            return s._cell_obs_index  # type: ignore[return-value]
        idx: dict[str, list[tuple[str, object]]] = {}
        pat = re.compile(r"cell_r\d{2}_c\d{2}")
        for ck, oth in s.mind._observations.items():
            m = pat.search(str(ck))
            if m:
                idx.setdefault(m.group(0), []).append((str(ck), oth))
    s._cell_obs_index = idx  # type: ignore[attr-defined]
    s._cell_obs_gen = n  # type: ignore[attr-defined]
    return idx


# Credit hygiene (research 2026-07-31 score regression):
# board_quality_reward is usually negative → sticky valence_floor kills :place map.
CREDIT_SCALE = 50.0
CREDIT_NEG_SCALE = 0.35  # multiply |delta| when reward < 0
CREDIT_SKIP_PLACE_ON_TOPOUT = True
PLACE_VALENCE_LEAK = 0.06  # each lock: place_v *= (1 - leak) → pull toward 0
# Phase 2: optional soft reward for cooperative streak (default off)
C_STREAK_BONUS = 0.0


def credit_delta(
    reward: float,
    *,
    scale: float = CREDIT_SCALE,
    neg_scale: float = CREDIT_NEG_SCALE,
) -> float:
    """
    Scale coach reward into valence delta with **asymmetric** negatives.

    Positive rewards use full scale; negatives are attenuated so place heat
    does not floor permanently under height/hole-shaped rewards.
    """
    raw = float(reward) / float(scale)
    if raw < 0.0:
        raw *= float(neg_scale)
    return max(-2.0, min(2.0, raw))


def leak_place_valence(s: Symbioid, *, rate: float = PLACE_VALENCE_LEAK) -> int:
    """
    Soft mean-reversion for ``*:place`` keys toward 0.

    Returns number of keys adjusted. Rate 0 disables.
    """
    r = float(rate)
    if r <= 0.0:
        return 0
    r = min(1.0, r)
    touched = 0
    with s.mind._lock:
        keys = [k for k in s.mind._valence if str(k).endswith(":place") or ":place" in str(k)]
        for ck in keys:
            v = float(s.mind._valence.get(ck, 0.0))
            if abs(v) < 1e-12:
                continue
            nv = v * (1.0 - r)
            if abs(nv) < 1e-6:
                nv = 0.0
            s.mind._valence[ck] = max(
                s.mind.valence_floor, min(s.mind.valence_ceil, nv)
            )
            touched += 1
    return touched


def apply_lock_valence_to_landing_cells(
    s: Symbioid,
    cells: list[tuple[int, int]],
    reward: float,
    *,
    scale: float = CREDIT_SCALE,
    neg_scale: float = CREDIT_NEG_SCALE,
    apply_place_keys: bool = True,
) -> int:
    """
    Closed-loop placement credit: fan coach board reward onto Observation
    valence for cells occupied by the piece at lock.

    Credit hygiene: asymmetric negatives; optional skip of synthetic ``:place``
    keys (e.g. on top-out). Returns number of content keys touched.
    """
    if not cells:
        return 0
    delta = credit_delta(reward, scale=scale, neg_scale=neg_scale)
    if abs(delta) < 1e-12:
        return 0
    lab_index = _cell_obs_index(s)
    rc_to_sid = {rc: sid for sid, rc in (getattr(s, "_cell_rc", {}) or {}).items()}
    with s.innerface._local_lock:
        last_by = dict(s.innerface._last_obs_by_sensor)
    touched = 0
    seen_ck: set[str] = set()
    for r, c in cells:
        lab = f"cell_r{int(r):02d}_c{int(c):02d}"
        for ck, _oth in lab_index.get(lab, ()):
            if ck in seen_ck:
                continue
            seen_ck.add(ck)
            s.mind.note_valence(content_key=str(ck), delta=delta)
            touched += 1
        sid = rc_to_sid.get((int(r), int(c)))
        th = last_by.get(sid) if sid else None
        if th is not None:
            with s.mind._lock:
                ck = s.mind._thought_to_key.get(th.id)
            if ck and ck not in seen_ck:
                seen_ck.add(ck)
                s.mind.note_valence(content_key=str(ck), delta=delta)
                touched += 1
            elif not ck:
                # Direct thought_id path if registry key missing
                s.mind.note_valence(thought_id=th.id, delta=delta)
                touched += 1
        # Stable synthetic key so cold cells still accumulate placement signal
        if apply_place_keys:
            synth = f"{lab}:place"
            if synth not in seen_ck:
                seen_ck.add(synth)
                s.mind.note_valence(content_key=synth, delta=delta * 0.5)
                touched += 1
    return touched


def apply_lock_valence_to_pose(
    s: Symbioid,
    pose: tuple | None,
    reward: float,
    *,
    scale: float = CREDIT_SCALE,
    neg_scale: float = CREDIT_NEG_SCALE,
    strength: float = 0.85,
    apply_place_keys: bool = True,
) -> int:
    """
    Credit the locked (kind, rot, col) pose — not landing cells (those are
    ``apply_lock_valence_to_landing_cells``).

    Writes ``pose:{kind}:r{rot}:c{col}`` and ``pose:r{rot}:c{col}``.
    """
    if not pose or len(pose) < 3:
        return 0
    if not apply_place_keys:
        return 0
    kind, rot, col = pose[0], pose[1], pose[2]
    delta = credit_delta(reward, scale=scale, neg_scale=neg_scale) * float(strength)
    if abs(delta) < 1e-12:
        return 0
    keys = (lock_pose_key(str(kind), int(rot), int(col)), lock_pose_rc_key(int(rot), int(col)))
    touched = 0
    seen: set[str] = set()
    for i, ck in enumerate(keys):
        if ck in seen:
            continue
        seen.add(ck)
        # Kind-agnostic key is a weaker generalisation of the same pose.
        d = delta if i == 0 else delta * 0.5
        s.mind.note_valence(content_key=ck, delta=d)
        touched += 1
    return touched


@dataclass
class EligibilityWindow:
    """
    Trajectory eligibility for placement credit (P1).

    Each command tick pushes content keys of state poles that influenced
    placement/policy. On lock, reward fans onto those keys with **linear
    recency weights** (newest ≈ 1.0, oldest ≈ 1/N) in addition to landing-cell
    valence (v0.0.33).
    """

    max_ticks: int = 24
    frames: list[set[str]] = field(default_factory=list)

    def push(self, keys: Iterable[str]) -> None:
        if self.max_ticks <= 0:
            return
        batch = {str(k) for k in keys if k}
        if not batch:
            return
        self.frames.append(batch)
        overflow = len(self.frames) - int(self.max_ticks)
        if overflow > 0:
            del self.frames[:overflow]

    def clear(self) -> None:
        self.frames.clear()

    def credited_keys(self) -> dict[str, float]:
        """Map content_key → recency weight in (0, 1]."""
        n = len(self.frames)
        if n == 0:
            return {}
        acc: dict[str, float] = {}
        for i, keys in enumerate(self.frames):
            w = (i + 1) / float(n)
            for k in keys:
                prev = acc.get(k, 0.0)
                if w > prev:
                    acc[k] = w
        return acc

    def __len__(self) -> int:
        return len(self.frames)


def poles_to_content_keys(s: Symbioid, poles: list) -> set[str]:
    """Map Thought poles → Mind content keys (skip unregistered)."""
    keys: set[str] = set()
    with s.mind._lock:
        t2k = dict(s.mind._thought_to_key)
        recent = list(s.mind._recent_keys[-24:])
    for th in poles:
        if th is None:
            continue
        ck = t2k.get(getattr(th, "id", None))
        if ck:
            keys.add(str(ck))
    # Recent packing-meta keys (holes_n, pred_d_holes, …) if freshly sampled
    for ck in recent:
        cks = str(ck)
        if any(m in cks for m in _PACKING_META_LABELS):
            keys.add(cks)
    return keys


def apply_eligibility_valence(
    s: Symbioid,
    window: EligibilityWindow,
    reward: float,
    *,
    scale: float = CREDIT_SCALE,
    strength: float = 0.55,
    neg_scale: float = CREDIT_NEG_SCALE,
) -> int:
    """
    Fan lock reward onto eligibility-window keys with recency decay.

    Uses the same asymmetric ``credit_delta`` as landing-cell credit.
    ``strength`` scales relative to full landing-cell credit (1.0). Returns
    number of distinct content keys touched.
    """
    if window.max_ticks <= 0 or not window.frames:
        return 0
    delta = credit_delta(reward, scale=scale, neg_scale=neg_scale)
    if abs(delta) < 1e-12:
        return 0
    credited = window.credited_keys()
    if not credited:
        return 0
    touched = 0
    for ck, w in credited.items():
        s.mind.note_valence(
            content_key=str(ck),
            delta=float(delta) * float(strength) * float(w),
        )
        touched += 1
    return touched


def apply_lock_credit(
    s: Symbioid,
    coach: TetrisCoach,
    window: EligibilityWindow,
    *,
    poles: list | None = None,
    push_poles: bool = False,
    skip_place_on_topout: bool = CREDIT_SKIP_PLACE_ON_TOPOUT,
    place_leak: float = PLACE_VALENCE_LEAK,
    neg_scale: float = CREDIT_NEG_SCALE,
    c_streak_bonus: float | None = None,
) -> dict[str, int]:
    """
    Full P1 lock credit + P0 hygiene: asymmetric negatives, optional skip of
    ``:place`` keys on top-out, and soft ``:place`` valence leak toward 0.

    Callers that already ``window.push`` each cmd tick should leave
    ``push_poles=False`` (default) to avoid duplicate last-frame entries.
    Clears the window after apply so the next piece starts fresh.

    v0.0.63: ages credit-protect TTL then re-protects landing/eligibility keys
    for ``CREDIT_PROTECT_LOCKS`` locks so light mid-game GC does not wipe them.
    """
    stats: dict[str, Any] = {
        "landing": 0,
        "pose": 0,
        "eligibility": 0,
        "pushed": 0,
        "place_leak": 0,
        "skipped_place": 0,
        "topped_out": 0,
        "grudge_keys": [],
        "forgiven": 0,
        "round": "",
        "credit_protect": 0,
        "credit_protect_expired": 0,
    }
    # Age previous lock's protect set before applying this lock's credit
    stats["credit_protect_expired"] = tick_credit_protect(s)
    reward = float(getattr(coach, "last_reward", 0.0) or 0.0)
    topped = bool(getattr(coach, "last_topped_out", False))
    if topped:
        stats["topped_out"] = 1
    apply_place = not (skip_place_on_topout and topped)
    if not apply_place:
        stats["skipped_place"] = 1
    if push_poles and poles:
        keys = poles_to_content_keys(s, poles)
        before = len(window)
        window.push(keys)
        stats["pushed"] = 1 if len(window) > before else 0
    lock_cells = list(getattr(coach, "last_lock_cells", None) or [])
    lock_pose = getattr(coach, "last_lock_pose", None)
    # Candidate grudge keys (place synth + pose + eligibility) before window clear
    grudge: set[str] = set()
    for r, c in lock_cells:
        grudge.add(f"cell_r{int(r):02d}_c{int(c):02d}:place")
    if lock_pose and len(lock_pose) >= 3:
        grudge.add(lock_pose_key(str(lock_pose[0]), int(lock_pose[1]), int(lock_pose[2])))
        grudge.add(lock_pose_rc_key(int(lock_pose[1]), int(lock_pose[2])))
    grudge.update(window.credited_keys().keys())
    if lock_cells:
        stats["landing"] = apply_lock_valence_to_landing_cells(
            s,
            lock_cells,
            reward,
            neg_scale=neg_scale,
            apply_place_keys=apply_place,
        )
    stats["pose"] = apply_lock_valence_to_pose(
        s,
        lock_pose,
        reward,
        neg_scale=neg_scale,
        apply_place_keys=apply_place,
    )
    # Eligibility: on top-out skip entirely (same death-spiral as place keys)
    if not topped:
        stats["eligibility"] = apply_eligibility_valence(
            s, window, reward, neg_scale=neg_scale
        )
    else:
        stats["eligibility"] = 0
    stats["place_leak"] = leak_place_valence(s, rate=place_leak)
    # Protect just-credited keys for N locks (before window clear)
    protect_keys: set[str] = set(grudge)
    protect_keys.update(window.credited_keys().keys())
    if not topped and protect_keys:
        stats["credit_protect"] = note_credit_protect(
            s, protect_keys, locks=CREDIT_PROTECT_LOCKS
        )
    window.clear()
    # v0.0.53 iterated twin: C/D round labels + forgiveness
    if topped:
        stats["round"] = "D_env"
        stats["grudge_keys"] = sorted(grudge)
        # Physics end-of-game; System also participated via last place (grudge keys).
        s.mind.note_round(
            "D_env",
            source="self",
            channel="tetris",
            keys=grudge,
        )
    else:
        stats["round"] = "C"
        s.mind.note_round("C", source="env", channel="tetris")
        # Optional soft shaping: tiny positive board valence while on a C-streak
        bonus = float(
            C_STREAK_BONUS if c_streak_bonus is None else c_streak_bonus
        )
        if bonus > 0.0:
            streak = int(getattr(s.mind.tft, "c_streak", 0) or 0)
            if streak >= 2:
                s.mind.note_valence(
                    channel="board",
                    delta=bonus * min(1.0, streak / 10.0),
                    recent=6,
                )
        fg = s.mind.maybe_forgive()
        stats["forgiven"] = int(fg.get("forgiven", 0) or 0)
    return stats


@dataclass
class GameMetric:
    """Per-game packing metric snapshot (multi-game harness)."""

    game: int
    score: int
    lines: int
    pieces: int
    holes: int
    max_height: int
    aggregate_height: int
    frames: int
    top_out: bool
    n_C: int = 0
    n_D: int = 0
    n_U: int = 0
    tft_state: str = "open"
    forgives: int = 0

    def as_dict(self) -> dict:
        return {
            "game": self.game,
            "score": self.score,
            "lines": self.lines,
            "pieces": self.pieces,
            "holes": self.holes,
            "max_height": self.max_height,
            "aggregate_height": self.aggregate_height,
            "frames": self.frames,
            "top_out": self.top_out,
            "n_C": self.n_C,
            "n_D": self.n_D,
            "n_U": self.n_U,
            "tft_state": self.tft_state,
            "forgives": self.forgives,
        }


def summarize_game_metrics(rows: list[GameMetric]) -> dict[str, float]:
    """Means across games for headless reporting / tests."""
    if not rows:
        return {
            "n": 0.0,
            "mean_score": 0.0,
            "mean_lines": 0.0,
            "mean_holes": 0.0,
            "mean_max_height": 0.0,
            "mean_pieces": 0.0,
            "mean_frames": 0.0,
            "mean_C": 0.0,
            "mean_D": 0.0,
            "c_rate": 0.0,
            "top_out_rate": 0.0,
        }
    n = float(len(rows))
    sum_c = sum(r.n_C for r in rows)
    sum_d = sum(r.n_D for r in rows)
    rounds = float(sum_c + sum_d) or 1.0
    top_outs = sum(1 for r in rows if r.top_out)
    return {
        "n": n,
        "mean_score": sum(r.score for r in rows) / n,
        "mean_lines": sum(r.lines for r in rows) / n,
        "mean_holes": sum(r.holes for r in rows) / n,
        "mean_max_height": sum(r.max_height for r in rows) / n,
        "mean_pieces": sum(r.pieces for r in rows) / n,
        "mean_frames": sum(r.frames for r in rows) / n,
        "mean_C": sum_c / n,
        "mean_D": sum_d / n,
        "c_rate": sum_c / rounds,
        "top_out_rate": top_outs / n,
    }


def run_multi_game_metric(
    *,
    games: int = 3,
    max_frames: int = 12000,
    seed: int = 1,
    eligibility_window: int = DEFAULT_ELIGIBILITY_WINDOW,
    use_eligibility: bool = True,
    spectral: bool = False,
    spectral_primary: bool = False,
    map_threshold: int = 1,
    verbose: bool = False,
    mind_setup: Any = None,
    graph_weight: float | None = None,
    c_streak_bonus: float = 0.0,
    warm_start: bool = True,
) -> tuple[list[GameMetric], dict[str, float]]:
    """
    Headless multi-game placement metric (no pygame display).

    Plays ``games`` full top-outs (or max_frames each), applying lock credit
    with optional eligibility. Returns (per-game rows, summary means).

    ``mind_setup`` optional callable(s) after ``build_symbioid`` (Phase 4 A/B).
    """
    import random as _random

    # Headless must stay quiet — six-set console dumps destroy FPS
    set_console_emit(False)
    log = print if verbose else (lambda *a, **k: None)
    rng = _random.Random(int(seed))
    cipher = ActionCipher.random(rng)
    world = TetrisWorld(
        cols=COLS,
        rows=ROWS,
        gravity_interval=GRAVITY_INTERVAL,
        cipher=cipher,
        rng=_random.Random(int(seed) + 17),
    )
    coach = TetrisCoach(
        network_primary=True,
        map_threshold=int(map_threshold),
        rng=_random.Random(int(seed) + 31),
    )
    s = build_symbioid(
        world, spectral=bool(spectral), spectral_primary=bool(spectral_primary)
    )
    gw = GRAPH_PLACEMENT_WEIGHT if graph_weight is None else float(graph_weight)
    coach.graph_placement_weight = gw
    coach.graph_placement_bonus = CachedGraphPlacementBonus(s)
    s.mind.warm_start_actions = bool(warm_start)
    headless_c_streak = float(c_streak_bonus or 0.0)
    # mind_setup last so A/B harnesses can override TFT / warm-start
    if callable(mind_setup):
        mind_setup(s)
    win_n = int(eligibility_window) if use_eligibility else 0
    elig = EligibilityWindow(max_ticks=win_n)
    s.start_processes()
    rows: list[GameMetric] = []
    net_gov = NetworkCpuGovernor(fraction=float(NETWORK_CPU_FRACTION))
    try:
        for g in range(1, int(games) + 1):
            frame = 0
            last_cmd_poles: list = []
            elig.clear()
            s.mind.tft.reset_episode(clear_counts=True)
            while not world.game_over and frame < int(max_frames):
                shed = net_gov.over_cap()
                apply_face_cpu_throttle(s, over_cap=shed)
                if frame % SAMPLE_EVERY == 0:
                    with net_gov.work():
                        sample_into_symbioid(s, world, tick=frame)
                if (
                    not shed
                    and s.mind.dynamics_enabled
                    and frame % PULSE_EVERY == 0
                ):
                    with net_gov.work():
                        s.pulse_tick()
                if (
                    not shed
                    and s.mind.dynamics_enabled
                    and PULSES_PRE_CMD > 0
                ):
                    for _ in range(int(PULSES_PRE_CMD)):
                        with net_gov.work():
                            s.pulse_tick()
                if not shed:
                    with net_gov.work():
                        maybe_mid_game_gc(s, frame)
                prev_pieces = world.pieces_placed
                with net_gov.work():
                    preferred, g_bias, poles, _hint = cached_graph_intent(
                        s,
                        world,
                        coach,
                        frame,
                        place_every=PLACE_EVERY,
                        force_geo_only=shed,
                    )
                update_pred_pack_for_target(s, world, coach)
                sample_packing_meta_into_symbioid(
                    s,
                    world,
                    tick=frame,
                    coach=coach,
                    labels=_FORESIGHT_META_LABELS,
                )
                last_cmd_poles = poles
                if win_n > 0:
                    elig.push(poles_to_content_keys(s, poles))
                coach.tick(
                    world,
                    preferred_intent=preferred,
                    graph_bias=g_bias,
                )
                if world.pieces_placed > prev_pieces:
                    coach.last_lock_frame = frame  # type: ignore[attr-defined]
                    lock_eff = getattr(coach, "last_lock_effect", "") or ""
                    intent = (
                        lock_eff
                        if lock_eff in VALID_ACTIONS
                        else (
                            coach.last_intent
                            if coach.last_intent in VALID_ACTIONS
                            else None
                        )
                    )
                    if intent is not None:
                        s.mind.record_outcome(
                            last_cmd_poles,
                            intent,
                            domain="tetris",
                            host_id=s.id,
                            reward=float(coach.last_reward),
                            host=s,
                        )
                    s.mind.note_valence(
                        channel="board",
                        delta=max(
                            -2.0, min(2.0, float(coach.last_reward) / 50.0)
                        ),
                    )
                    apply_lock_credit(
                        s,
                        coach,
                        elig,
                        poles=last_cmd_poles,
                        c_streak_bonus=headless_c_streak,
                    )
                    s._last_d_holes = float(  # type: ignore[attr-defined]
                        getattr(coach, "last_d_holes", 0.0) or 0.0
                    )
                    sample_packing_meta_into_symbioid(
                        s, world, tick=frame, coach=coach
                    )
                    if s.mind.dynamics_enabled and PULSES_ON_LOCK > 0:
                        for _ in range(int(PULSES_ON_LOCK)):
                            s.pulse_tick()
                frame += 1
            # End-of-game packing snapshot (board at top-out or frame cap)
            snap = s.mind.tft_snapshot()
            cnt = snap.get("counts") or {}
            with s.graph_lock:
                n_th = len(s.thoughts)
            rows.append(
                GameMetric(
                    game=g,
                    score=int(world.score),
                    lines=int(world.lines),
                    pieces=int(world.pieces_placed),
                    holes=int(world.hole_count()),
                    max_height=int(world.max_height()),
                    aggregate_height=int(world.aggregate_height()),
                    frames=frame,
                    top_out=bool(world.game_over),
                    n_C=int(cnt.get("C", 0) or 0),
                    n_D=int(cnt.get("D", 0) or 0),
                    n_U=int(cnt.get("U", 0) or 0),
                    tft_state=str(snap.get("tft_state", "open")),
                    forgives=int(snap.get("forgives", 0) or 0),
                )
            )
            log(
                f"[metric] g={g} score={world.score} lines={world.lines} "
                f"holes={world.hole_count()} maxH={world.max_height()} "
                f"pieces={world.pieces_placed} frames={frame} "
                f"th={n_th} "
                f"C={cnt.get('C', 0)} D={cnt.get('D', 0)} "
                f"tft={snap.get('tft_state')} forgives={snap.get('forgives', 0)}",
                flush=True,
            )
            # Multi-game survival: GC before next game
            gc_stats = game_boundary_gc(s)
            log(
                f"[gc] g={g} th={gc_stats.get('thoughts_before')}→"
                f"{gc_stats.get('thoughts_after')} "
                f"rm={gc_stats.get('removed')} prune={gc_stats.get('pruned')} "
                f"forget={gc_stats.get('forgotten')}",
                flush=True,
            )
            if g < int(games):
                coach.on_new_game(world, record=True)
    finally:
        s.stop_processes()
    summary = summarize_game_metrics(rows)
    log(
        f"[summary] n={summary.get('n')} mean_score={summary.get('mean_score'):.1f} "
        f"mean_frames={summary.get('mean_frames', 0):.0f} "
        f"top_out_rate={summary.get('top_out_rate', 0):.2f} "
        f"mean_C={summary.get('mean_C', 0):.1f} mean_D={summary.get('mean_D', 0):.1f} "
        f"c_rate={summary.get('c_rate', 0):.3f}",
        flush=True,
    )
    return rows, summary


@dataclass
class PlacementScoreContext:
    """Shared board/Mind lookups for scoring many poses (Phase 3)."""

    s: Symbioid
    world: TetrisWorld
    field: list
    valence: dict
    t2k: dict
    last_by: dict
    lab_index: dict
    rc_to_sid: dict
    pre_holes: float
    pre_wm: dict


def build_placement_score_context(s: Symbioid, world: TetrisWorld) -> PlacementScoreContext:
    """One-shot locks + board features for a choose_target batch."""
    from symbioid.world.tetris import well_metrics

    field = world.cell_field_state(with_active=False)
    rc_to_sid = {rc: sid for sid, rc in (getattr(s, "_cell_rc", {}) or {}).items()}
    with s.innerface._local_lock:
        last_by = dict(s.innerface._last_obs_by_sensor)
    with s.mind._lock:
        valence = dict(s.mind._valence)
        t2k = dict(s.mind._thought_to_key)
    lab_index = _cell_obs_index(s)
    pre_holes = float(world.hole_count())
    pre_wm = well_metrics(world.column_heights())
    return PlacementScoreContext(
        s=s,
        world=world,
        field=field,
        valence=valence,
        t2k=t2k,
        last_by=last_by,
        lab_index=lab_index,
        rc_to_sid=rc_to_sid,
        pre_holes=pre_holes,
        pre_wm=pre_wm,
    )


def score_pose_with_context(
    ctx: PlacementScoreContext,
    rot: int,
    col: int,
    *,
    cells: list[tuple[int, int]] | None = None,
    sim: dict | None = None,
) -> float:
    """
    Phase C score for one landing using a shared context.

    Prefers filling holes (0.5), lower d_holes, deeper rows, high Mind valence.
    Illegal landings return a large penalty.

    Phase 3B: pass ``cells`` + ``sim`` from one hard-drop to avoid double drop.
    """
    world = ctx.world
    if cells is None or sim is None:
        cells2, sim2 = world.landing_cells_and_features(rot, col)
        if cells is None:
            cells = cells2
        if sim is None:
            sim = sim2
    if not cells:
        return -8.0
    field = ctx.field
    score = 0.0
    hf = pose_hole_features(
        world,
        rot,
        col,
        pre_holes=ctx.pre_holes,
        pre_wm=ctx.pre_wm,
        field=field,
        cells=cells,
        sim=sim,
    )
    if float(hf.get("ok", 0.0)) >= 0.5:
        d_h = float(hf.get("d_holes", 0.0))
        d_w = float(hf.get("d_well", 0.0))
        d_mw = float(hf.get("d_max_well", 0.0))
        score -= 3.0 * max(0.0, d_h)
        score += 1.5 * max(0.0, -d_h)
        score -= 2.5 * max(0.0, d_w)
        score += 1.8 * max(0.0, -d_w)
        score -= 2.0 * max(0.0, d_mw)
        score += 1.2 * max(0.0, -d_mw)
        score -= 0.8 * float(hf.get("post_max_well", 0.0))
        score += 0.8 * float(hf.get("holes_filled", 0.0))
    else:
        score -= 4.0

    valence = ctx.valence
    t2k = ctx.t2k
    last_by = ctx.last_by
    lab_index = ctx.lab_index
    rc_to_sid = ctx.rc_to_sid

    for r, c in cells:
        if not (0 <= r < world.rows and 0 <= c < world.cols):
            score -= 3.0
            continue
        reading = float(field[r][c])
        if reading >= 0.99:
            score -= 2.5
            continue
        if abs(reading - 0.5) < 0.05:
            score += 1.6
        else:
            score += 0.12
        score += 0.035 * float(r)

        sid = rc_to_sid.get((r, c))
        th = last_by.get(sid) if sid else None
        if th is not None:
            score += 0.28 * float(getattr(th, "activation", 0.0) or 0.0)
            ck = t2k.get(th.id)
            if ck is not None:
                score += 0.18 * float(valence.get(ck, 0.0))
        lab = f"cell_r{r:02d}_c{c:02d}"
        for ck, oth in lab_index.get(lab, ()):
            score += 0.12 * float(getattr(oth, "activation", 0.0) or 0.0)
            score += 0.12 * float(valence.get(ck, 0.0))
            break
        synth = f"{lab}:place"
        score += 0.22 * float(valence.get(synth, 0.0))
    return score


def cell_thought_placement_score(
    s: Symbioid,
    world: TetrisWorld,
    rot: int,
    col: int,
) -> float:
    """
    Phase C: score a landing pose (single-pose API).

    Builds a one-shot context; for many poses prefer
    ``batch_cell_thought_placement_scores`` or ``CachedGraphPlacementBonus``.
    """
    ctx = build_placement_score_context(s, world)
    return score_pose_with_context(ctx, rot, col)


def batch_cell_thought_placement_scores(
    s: Symbioid,
    world: TetrisWorld,
    poses: list[tuple[int, int]],
) -> list[float]:
    """
    Score many (rot, col) landings with one Mind/field snapshot.

    Phase 3B: one hard-drop per pose (shared board template) — no second
    landing_cells + simulate_placement pair.
    """
    if not poses:
        return []
    ctx = build_placement_score_context(s, world)
    landings = world.batch_landing_cells_and_features(list(poses))
    out: list[float] = []
    for (rot, col), (cells, sim) in zip(poses, landings):
        out.append(
            score_pose_with_context(
                ctx, int(rot), int(col), cells=cells, sim=sim
            )
        )
    return out


class CachedGraphPlacementBonus:
    """
    Phase 3/3B graph bonus: prepare then O(1) lookups.

    ``prepare_landings`` reuses choose_target's hard-drop batch (no second sim).
    """

    def __init__(self, s: Symbioid) -> None:
        self.s = s
        self._scores: dict[tuple[int, int], float] = {}

    def prepare(self, world: TetrisWorld, options: list[tuple[int, int]]) -> None:
        scores = batch_cell_thought_placement_scores(self.s, world, list(options))
        self._scores = {
            (int(rot), int(col)): float(sc) for (rot, col), sc in zip(options, scores)
        }

    def prepare_landings(
        self,
        world: TetrisWorld,
        options: list[tuple[int, int]],
        landings: list,
    ) -> None:
        """Score from precomputed (cells, sim) pairs — one drop shared with coach."""
        ctx = build_placement_score_context(self.s, world)
        self._scores = {}
        for (rot, col), (cells, sim) in zip(options, landings):
            sc = score_pose_with_context(
                ctx, int(rot), int(col), cells=cells, sim=sim
            )
            self._scores[(int(rot), int(col))] = float(sc)

    def __call__(self, world: TetrisWorld, rot: int, col: int) -> float:
        key = (int(rot) % 4, int(col))
        if key in self._scores:
            return self._scores[key]
        k2 = (int(rot), int(col))
        if k2 in self._scores:
            return self._scores[k2]
        return float(cell_thought_placement_score(self.s, world, rot, col))


def graph_preferred_intent(
    s: Symbioid,
    world: TetrisWorld,
    coach: TetrisCoach,
) -> tuple[str | None, float, list, str | None]:
    """
    Symbioid → coach control hand-off.

    **Network-primary (default):**
    - **Strategy / placement:** ``choose_target`` with cell-map Thought heat
      yields a geometric micro-intent (rotate/left/right/hard toward target).
    - **Policy:** Mind ``recommend_action`` soft-biases; only overrides geo when
      score is strong or when no target exists yet.
    - **Bias:** high ``graph_bias`` so ``tick`` usually emits the network intent.

    Coach remains: cipher map, residual board value, gravity separation,
    stuck/force-hard survival, cold explore fallback.

    Returns (preferred_intent, graph_bias, poles, hint).
    """
    poles = policy_state_poles(s, world)
    net = bool(getattr(coach, "network_primary", True))
    # Heat Action poles so activation weight can contribute to recommend
    for tok in VALID_ACTIONS:
        th = s.mind.ensure_action_thought("tetris", tok, host_id=s.id)
        s.add_thought(th)

    rec = s.mind.recommend_action(poles, domain="tetris", min_score=0.05)
    # Phase 3: optional TFT retaliate gate (default off; set block_tokens to enable)
    if (
        rec is not None
        and hasattr(s.mind, "should_block_token")
        and s.mind.should_block_token(rec.token)
    ):
        rec = None
    mind_tok: str | None = None
    mind_score = 0.0
    if rec is not None and rec.token in VALID_ACTIONS:
        mind_tok = rec.token
        mind_score = float(getattr(rec, "score", 0.0) or 0.0)

    play = coach.play_ready() or coach.map_complete()

    # --- Geometric intent from network-scored placement target ---
    geo_intent: str | None = None
    if world.active is not None and (play or (net and coach.graph_placement_bonus is not None)):
        if coach._target is None:
            try:
                # Only structured aim once we can hard-drop (or full map)
                if play:
                    coach._target = coach.choose_target(world)
            except Exception:
                pass
        if coach._target is not None:
            tgt_rot, tgt_col = coach._target
            cur = world.active
            if cur.rotation % 4 != tgt_rot % 4:
                geo_intent = "rotate"
            elif cur.col < tgt_col:
                geo_intent = "right"
            elif cur.col > tgt_col:
                geo_intent = "left"
            else:
                geo_intent = "hard"

    # Network-primary strategy: geo from placement owns the path;
    # Mind overrides only when strong or when geo is missing.
    preferred: str | None = None
    hint: str | None = None
    if net:
        if geo_intent is not None:
            preferred = geo_intent
            hint = f"geo:{geo_intent}"
            # Strong Mind signal may override (learned policy over pure geometry)
            if mind_tok is not None and mind_tok != geo_intent and mind_score >= 0.55:
                preferred = mind_tok
                hint = f"{mind_tok}@{mind_score:.2f}>geo"
            elif mind_tok is not None and mind_tok == geo_intent:
                hint = f"geo+mind:{geo_intent}"
        elif mind_tok is not None:
            preferred = mind_tok
            hint = f"{mind_tok}@{mind_score:.2f}"
    else:
        # Legacy coach-primary: Mind first, geo as soft fill
        if mind_tok is not None:
            preferred = mind_tok
            hint = f"{mind_tok}@{mind_score:.2f}"
        elif geo_intent is not None:
            preferred = geo_intent
            hint = f"geo:{geo_intent}"

    want_hard = coach.wants_hard_now(world)
    if want_hard:
        hard_th = s.mind.ensure_action_thought("tetris", "hard", host_id=s.id)
        s.add_thought(hard_th)
        s.stimulate(hard_th, 1.8)
        if hasattr(s.outerface, "add_member"):
            s.outerface.add_member(hard_th.id)
        preferred = "hard"
        hint = "hard@stuck" if coach._stuck_lateral >= 2 else "hard@align"
    elif preferred is not None:
        th = s.mind.ensure_action_thought("tetris", preferred, host_id=s.id)
        s.add_thought(th)
        s.stimulate(th, 1.35 if net else 0.9)
        if hasattr(s.outerface, "add_member"):
            s.outerface.add_member(th.id)

    # Bias: network-primary runs the command path; coach-primary is soft
    if not play:
        # While mapping: still let network try known intents (discover via outcomes)
        if preferred and coach.byte_for_effect(preferred) is not None:
            graph_bias = 0.50 if net else 0.0
        else:
            graph_bias = 0.0
        return preferred, graph_bias, poles, hint

    if net:
        if preferred == "hard":
            graph_bias = 0.98 if coach._stuck_lateral >= 2 else 0.95
        elif preferred is not None:
            graph_bias = 0.93
        else:
            graph_bias = 0.90  # coach fallback rare
    else:
        # Legacy coach-primary soft bias
        if preferred == "hard":
            graph_bias = 0.72
        elif preferred is not None:
            graph_bias = 0.55
        else:
            graph_bias = 0.50

    return preferred, graph_bias, poles, hint


def _update_pack_readings(s: Symbioid, world: TetrisWorld, coach: object | None = None) -> None:
    """Refresh host-held packing readings for meta sensor.transfer callables."""
    try:
        from symbioid.world.tetris_learn import observe_board

        obs = observe_board(world)
        s._pack_holes = float(obs.get("holes", world.hole_count()))  # type: ignore[attr-defined]
        s._pack_well = float(obs.get("well", 0.0))  # type: ignore[attr-defined]
        s._pack_max_well = float(obs.get("max_well", 0.0))  # type: ignore[attr-defined]
    except Exception:
        s._pack_holes = float(world.hole_count())  # type: ignore[attr-defined]
    if coach is not None:
        s._last_d_holes = float(getattr(coach, "last_d_holes", 0.0) or 0.0)  # type: ignore[attr-defined]


def update_pred_pack_for_target(
    s: Symbioid, world: TetrisWorld, coach: object
) -> dict[str, float]:
    """
    Foresight: how many holes the **current placement target** would free/create.

    Uses ``pose_hole_features`` on ``coach._target`` (same sim as placement score).
    Writes host fields read by ``pred_d_holes`` / ``holes_freed`` / ``holes_fill_n``.
    """
    empty = {
        "pred_d_holes": 0.0,
        "holes_freed": 0.0,
        "holes_fill_n": 0.0,
        "ok": 0.0,
    }
    tgt = getattr(coach, "_target", None)
    if world.active is None or world.game_over or tgt is None:
        s._pred_d_holes = 0.0  # type: ignore[attr-defined]
        s._holes_freed = 0.0  # type: ignore[attr-defined]
        s._holes_fill_n = 0.0  # type: ignore[attr-defined]
        return empty
    try:
        rot, col = int(tgt[0]), int(tgt[1])
    except (TypeError, ValueError, IndexError):
        s._pred_d_holes = 0.0  # type: ignore[attr-defined]
        s._holes_freed = 0.0  # type: ignore[attr-defined]
        s._holes_fill_n = 0.0  # type: ignore[attr-defined]
        return empty
    hf = pose_hole_features(world, rot, col)
    if float(hf.get("ok", 0.0)) < 0.5:
        s._pred_d_holes = 0.0  # type: ignore[attr-defined]
        s._holes_freed = 0.0  # type: ignore[attr-defined]
        s._holes_fill_n = 0.0  # type: ignore[attr-defined]
        return empty
    d_h = float(hf.get("d_holes", 0.0))
    filled = float(hf.get("holes_filled", 0.0))
    freed = max(0.0, -d_h)
    s._pred_d_holes = d_h  # type: ignore[attr-defined]
    s._holes_freed = freed  # type: ignore[attr-defined]
    s._holes_fill_n = filled  # type: ignore[attr-defined]
    return {
        "pred_d_holes": d_h,
        "holes_freed": freed,
        "holes_fill_n": filled,
        "ok": 1.0,
    }


def sample_packing_meta_into_symbioid(
    s: Symbioid,
    world: TetrisWorld,
    tick: int,
    *,
    coach: object | None = None,
    labels: frozenset[str] | None = None,
) -> None:
    """Force-sample packing meta sensors so hole insights become Observations."""
    _update_pack_readings(s, world, coach)
    if coach is not None:
        update_pred_pack_for_target(s, world, coach)
    want = labels if labels is not None else _PACKING_META_LABELS
    w = world.sensor_world()
    handoffs = []
    for sen in s.sensors:
        lab = sen.label or ""
        if lab not in want:
            continue
        sense = sen.sample(tick=tick, world=w)
        if sense is None:
            continue
        h = s.interface.start_formation_for_sensor(sen, force=True, sense=sense)
        if h is not None:
            handoffs.append(h)
    if not handoffs:
        return
    if len(handoffs) > 1:
        s.innerface.post(
            {"kind": "formation_batch", "handoffs": handoffs, "tick": tick}
        )
    else:
        s.innerface.post(handoffs[0])


def sample_into_symbioid(s: Symbioid, world: TetrisWorld, tick: int) -> None:
    """
    Sample meta sensors every call; cell map is **change-only** + **ROI**:

    - Build the field once per sample (not per cell).
    - Skip formation when reading unchanged.
    - Skip initial open (0.0) cells until they first become block/hole.
    - **S0.2** empty top rows above :meth:`TetrisWorld.sky_row`.
    - **S0.1** solid full-width floor at bottom (:meth:`TetrisWorld.solid_floor_start_row`).
    - **S1.1** dirty-rect = previous ∪ current active cells (always considered).
    - **S1.4** sticky locked=1.0 (skip re-form until line clear / resync).
    - **S1.9** invalidate cell last-readings on line clear (or rising ``lines``).
    - Iterate only candidate cells (not all 200 sensors).
    """
    _update_pack_readings(s, world, coach=None)
    w = world.sensor_world()
    w["byte"] = float(s.actuators[0].output)
    handoffs = []
    last: dict[str, float] = getattr(s, "_cell_last_reading", None) or {}
    cell_by_rc: dict[tuple[int, int], object] = getattr(s, "_cell_by_rc", None) or {}
    prev_active: set[tuple[int, int]] = set(getattr(s, "_cell_prev_active", None) or set())
    last_lines = int(getattr(s, "_cell_last_lines", 0) or 0)

    # Line-clear invalidation: forget cell last-readings so ROI resyncs
    force_resync = False
    if world.last_event == "line_clear" or int(world.lines) > last_lines:
        force_resync = True
        last = {}
    s._cell_last_lines = int(world.lines)  # type: ignore[attr-defined]

    cur_active = world.active_cells_set()
    dirty = prev_active | cur_active
    r_lo, r_hi = world.cell_sample_roi(with_active=True)

    # Candidate (r,c): ROI band + dirty (active may sit in former sky)
    candidates: set[tuple[int, int]] = set(dirty)
    if cell_by_rc and r_lo < r_hi:
        for r in range(r_lo, r_hi):
            for c in range(world.cols):
                candidates.add((r, c))
    elif cell_by_rc and force_resync:
        # Empty ROI but resync requested — touch all cells once
        for r in range(world.rows):
            for c in range(world.cols):
                candidates.add((r, c))

    field = (
        world.cell_field_state(with_active=True)
        if candidates and cell_by_rc
        else None
    )

    for r, c in candidates:
        sen = cell_by_rc.get((r, c))
        if sen is None or field is None:
            continue
        # Outside ROI and not dirty → skip (solid floor / pure sky)
        in_roi = r_lo <= r < r_hi
        is_dirty = (r, c) in dirty
        if not in_roi and not is_dirty and not force_resync:
            continue

        reading = float(field[r][c])
        sid = sen.id
        prev = last.get(sid)

        # Sticky locked block: no re-form until resync / dirty paint edge
        if (
            not force_resync
            and not is_dirty
            and prev is not None
            and abs(prev - 1.0) < 1e-9
            and abs(reading - 1.0) < 1e-9
            and bool(world.board[r][c])
        ):
            continue

        # First sight of open sky: remember only, no Rodin storm
        if prev is None and reading == 0.0:
            last[sid] = reading
            continue
        if prev is not None and abs(prev - reading) < 1e-9:
            continue
        last[sid] = reading
        sense = {
            "sensor_id": sid,
            "label": sen.label,
            "reading": reading,
            "tick": tick,
            "kind": "input",
        }
        h = s.interface.start_formation_for_sensor(sen, force=True, sense=sense)
        if h is not None:
            handoffs.append(h)

    # Meta sensors (piece, next, lines, byte) — not cell map
    for sen in s.sensors:
        if getattr(s, "_cell_rc", None) and sen.id in s._cell_rc:  # type: ignore[attr-defined]
            continue
        sense = sen.sample(tick=tick, world=w)
        if sense is None:
            continue
        h = s.interface.start_formation_for_sensor(sen, force=True, sense=sense)
        if h is not None:
            handoffs.append(h)

    s._cell_last_reading = last  # type: ignore[attr-defined]
    s._cell_prev_active = cur_active  # type: ignore[attr-defined]

    if not handoffs:
        return
    if len(handoffs) > 1:
        s.innerface.post({"kind": "formation_batch", "handoffs": handoffs, "tick": tick})
    else:
        s.innerface.post(handoffs[0])


def draw_thought_plot(
    screen: pygame.Surface,
    history: list[int],
    font_sm: pygame.font.Font,
    *,
    ox: int,
    oy: int,
    width: int,
    height: int,
    title: str,
    line_color: tuple[int, int, int],
    marker_color: tuple[int, int, int],
    show_x_labels: bool = True,
) -> None:
    """One line plot of a Thought-count series over the last PLOT_HISTORY turns."""
    pygame.draw.rect(
        screen, (20, 24, 40), (ox - 2, oy - 2, width + 4, height + 4), border_radius=4
    )
    pygame.draw.rect(screen, (8, 10, 18), (ox, oy, width, height))

    pad_l, pad_r, pad_t, pad_b = 36, 8, 14, 20 if show_x_labels else 8
    plot_x = ox + pad_l
    plot_y = oy + pad_t
    plot_w = max(1, width - pad_l - pad_r)
    plot_h = max(1, height - pad_t - pad_b)

    pygame.draw.rect(screen, (40, 48, 70), (plot_x, plot_y, plot_w, plot_h), width=1)

    # Title + live value
    cur = history[-1] if history else 0
    screen.blit(
        font_sm.render(f"{title}: {cur} ", True, line_color),
        (ox + 80, oy + 1),
    )

    if len(history) < 2:
        screen.blit(
            font_sm.render("waiting for turns…", True, (100, 110, 130)),
            (plot_x + 8, plot_y + max(0, plot_h // 2 - 6)),
        )
        return

    data = history[-PLOT_HISTORY:]
    n = len(data)
    y_min = min(data)
    y_max = max(data)
    if y_max <= y_min:
        y_max = y_min + 1
    span = y_max - y_min
    y_min = max(0, y_min - max(1, span // 10))
    y_max = y_max + max(1, span // 10)

    def sx(i: int) -> int:
        return plot_x + int(i * (plot_w - 1) / max(1, PLOT_HISTORY - 1))

    def sy(v: int) -> int:
        t = (v - y_min) / (y_max - y_min)
        return plot_y + plot_h - 1 - int(t * (plot_h - 1))

    for tick in (0, 256, 512, 768, 1024):
        tx = plot_x + int(tick * (plot_w - 1) / max(1, PLOT_HISTORY - 1))
        pygame.draw.line(
            screen, (30, 36, 55), (tx, plot_y), (tx, plot_y + plot_h - 1), 1
        )
        if show_x_labels:
            label = font_sm.render(str(tick), True, (90, 100, 120))
            screen.blit(label, (tx - label.get_width() // 2, plot_y + plot_h + 2))

    for v, label_s in ((y_min, str(y_min)), (y_max, str(y_max))):
        ly = sy(v)
        lab = font_sm.render(label_s, True, (90, 100, 120))
        screen.blit(lab, (ox + 2, ly - lab.get_height() // 2))

    offset = PLOT_HISTORY - n
    points = [(sx(offset + i), sy(v)) for i, v in enumerate(data)]
    if len(points) >= 2:
        pygame.draw.lines(screen, line_color, False, points, 2)
    pygame.draw.circle(screen, marker_color, points[-1], 3)


def draw(
    screen: pygame.Surface,
    world: TetrisWorld,
    coach: TetrisCoach,
    active_history: list[int],
    inactive_history: list[int],
    mint_rate_history: list[int],
    live_residual_history: list[int],
    font: pygame.font.Font,
    font_sm: pygame.font.Font,
    *,
    pause_seconds_left: float | None = None,
) -> None:
    screen.fill((12, 14, 28))
    ox, oy = MARGIN_X, MARGIN_Y

    pygame.draw.rect(
        screen, (20, 24, 40), (ox - 2, oy - 2, BOARD_W + 4, BOARD_H + 4), border_radius=4
    )
    pygame.draw.rect(screen, (8, 10, 18), (ox, oy, BOARD_W, BOARD_H))

    for r in range(ROWS + 1):
        pygame.draw.line(
            screen, (25, 30, 48), (ox, oy + r * CELL), (ox + BOARD_W, oy + r * CELL), 1
        )
    for c in range(COLS + 1):
        pygame.draw.line(
            screen, (25, 30, 48), (ox + c * CELL, oy), (ox + c * CELL, oy + BOARD_H), 1
        )

    for r in range(world.rows):
        for c in range(world.cols):
            kind = world.board[r][c]
            if not kind:
                continue
            color = PIECE_COLORS.get(kind, (180, 180, 180))
            pygame.draw.rect(
                screen,
                color,
                (ox + c * CELL + 1, oy + r * CELL + 1, CELL - 2, CELL - 2),
                border_radius=3,
            )

    if world.active is not None:
        ghost_r = world.ghost_row()
        if ghost_r is not None:
            gr_off = ghost_r - world.active.row
            for r, c in world.active.cells():
                rr = r + gr_off
                if 0 <= rr < world.rows and 0 <= c < world.cols:
                    pygame.draw.rect(
                        screen,
                        (50, 55, 70),
                        (ox + c * CELL + 1, oy + rr * CELL + 1, CELL - 2, CELL - 2),
                        width=1,
                        border_radius=3,
                    )
        color = PIECE_COLORS.get(world.active.kind, (220, 220, 220))
        for r, c in world.active.cells():
            if 0 <= r < world.rows and 0 <= c < world.cols:
                pygame.draw.rect(
                    screen,
                    color,
                    (ox + c * CELL + 1, oy + r * CELL + 1, CELL - 2, CELL - 2),
                    border_radius=3,
                )

    # Right panel: gameplay only — game, score, lines, pieces, next, highscores
    sx = ox + BOARD_W + 24
    y = oy
    for line, color in (
        (f"game  #{coach.game_number}", (180, 190, 210)),
        (f"score  {world.score}", (180, 190, 210)),
        (f"lines  {world.lines}", (180, 190, 210)),
        (f"pieces {world.pieces_placed}", (180, 190, 210)),
    ):
        screen.blit(font_sm.render(line, True, color), (sx, y))
        y += 20

    y += 12
    screen.blit(font_sm.render("next", True, (140, 150, 170)), (sx, y))
    y += 20
    nc = PIECE_COLORS.get(world.next_kind, (180, 180, 180))
    for dr, dc in piece_cells(world.next_kind, 0):
        pygame.draw.rect(
            screen,
            nc,
            (sx + dc * 18, y + dr * 18, 16, 16),
            border_radius=2,
        )
    y += 80

    screen.blit(
        font_sm.render("highscores  best first", True, (200, 190, 120)), (sx, y)
    )
    y += 18
    if not coach.highscores:
        screen.blit(font_sm.render("(finish a game…)", True, (100, 110, 130)), (sx, y))
    else:
        for i, line in enumerate(coach.highscore_lines(limit=10)):
            color = (240, 210, 100) if i == 0 else (160, 170, 190)
            screen.blit(font_sm.render(line, True, color), (sx, y))
            y += 15

    if world.game_over and pause_seconds_left is not None and pause_seconds_left > 0:
        screen.blit(
            font_sm.render(
                f"top out — {pause_seconds_left:.0f}s",
                True,
                (240, 140, 120),
            ),
            (sx, oy + BOARD_H - 24),
        )

    # Plots: Active / Inactive / Mint rate (Δ) / Live obs residual (v0.0.62)
    # Cumulative admits_mint is a monotonic audit counter — not plotted as "GC-able".
    plot_oy = oy + BOARD_H + PLOT_MARGIN
    step = PLOT_H + PLOT_GAP
    draw_thought_plot(
        screen,
        active_history,
        font_sm,
        ox=ox,
        oy=plot_oy,
        width=BOARD_W,
        height=PLOT_H,
        title="Active Thoughts",
        line_color=(100, 220, 140),
        marker_color=(180, 255, 160),
        show_x_labels=False,
    )
    draw_thought_plot(
        screen,
        inactive_history,
        font_sm,
        ox=ox,
        oy=plot_oy + step,
        width=BOARD_W,
        height=PLOT_H,
        title="Inactive Thoughts",
        line_color=(120, 170, 255),
        marker_color=(180, 210, 255),
        show_x_labels=False,
    )
    draw_thought_plot(
        screen,
        mint_rate_history,
        font_sm,
        ox=ox,
        oy=plot_oy + 2 * step,
        width=BOARD_W,
        height=PLOT_H,
        title="Mint rate (Δ/turn)",
        line_color=(240, 180, 80),
        marker_color=(255, 210, 120),
        show_x_labels=False,
    )
    draw_thought_plot(
        screen,
        live_residual_history,
        font_sm,
        ox=ox,
        oy=plot_oy + 3 * step,
        width=BOARD_W,
        height=PLOT_H,
        title="Live obs registry",
        line_color=(220, 140, 200),
        marker_color=(255, 180, 230),
        show_x_labels=True,
    )

    screen.blit(
        font_sm.render("Esc quit · R restart after top-out", True, (120, 130, 160)),
        (MARGIN_X, H - FOOTER_H + 4),
    )


def _wrap(text: str, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur: list[str] = []
    for w in words:
        trial = (" ".join(cur + [w])).strip()
        if len(trial) > width and cur:
            lines.append(" ".join(cur))
            cur = [w]
        else:
            cur.append(w)
    if cur:
        lines.append(" ".join(cur))
    return lines or [text]


def main(argv: list[str] | None = None) -> None:
    global C_STREAK_BONUS
    args = parse_args(argv)
    set_console_emit(args.verbose)
    log = print if args.verbose else (lambda *a, **k: None)
    C_STREAK_BONUS = float(getattr(args, "c_streak_bonus", 0.0) or 0.0)

    want_primary = bool(args.spectral_primary) and not bool(args.no_spectral)
    want_spectral = (bool(args.spectral) or want_primary) and not bool(
        args.no_spectral
    )

    # --- Headless multi-game placement metric (no GUI) ---
    if bool(getattr(args, "headless", False)):
        use_elig = not bool(getattr(args, "no_eligibility", False))
        win = int(getattr(args, "eligibility_window", 24) or 0)
        gw = float(getattr(args, "graph_weight", GRAPH_PLACEMENT_WEIGHT))
        rows, summary = run_multi_game_metric(
            games=int(args.games),
            max_frames=int(args.max_frames),
            seed=int(args.seed),
            eligibility_window=win,
            use_eligibility=use_elig,
            spectral=want_spectral,
            spectral_primary=want_primary,
            verbose=True,  # always print metric lines in headless
            graph_weight=gw,
            c_streak_bonus=float(getattr(args, "c_streak_bonus", 0.0) or 0.0),
            warm_start=not bool(getattr(args, "no_warm_start", False)),
        )
        print(
            f"\n=== multi-game metric (n={int(summary['n'])}) "
            f"eligibility={'on' if use_elig and win > 0 else 'off'} "
            f"window={win} seed={args.seed} graph_weight={gw} ===",
            flush=True,
        )
        for r in rows:
            print(
                f"  g{r.game}: score={r.score} lines={r.lines} "
                f"holes={r.holes} maxH={r.max_height} "
                f"aggH={r.aggregate_height} pieces={r.pieces} "
                f"frames={r.frames} top_out={r.top_out} "
                f"C={r.n_C} D={r.n_D} tft={r.tft_state}",
                flush=True,
            )
        print(
            f"  means: score={summary['mean_score']:.1f} "
            f"lines={summary['mean_lines']:.2f} "
            f"holes={summary['mean_holes']:.2f} "
            f"maxH={summary['mean_max_height']:.2f} "
            f"pieces={summary['mean_pieces']:.1f} "
            f"frames={summary.get('mean_frames', 0):.0f} "
            f"top_out_rate={summary.get('top_out_rate', 0):.2f} "
            f"c_rate={summary.get('c_rate', 0):.3f}",
            flush=True,
        )
        return

    # Fresh secret cipher each run (4 live bytes among 256)
    rng_world = __import__("random").Random()
    cipher = ActionCipher.random(rng_world)
    world = TetrisWorld(
        cols=COLS,
        rows=ROWS,
        gravity_interval=GRAVITY_INTERVAL,
        cipher=cipher,
        rng=rng_world,
    )
    coach = TetrisCoach(network_primary=True)
    s = build_symbioid(
        world, spectral=want_spectral, spectral_primary=want_primary
    )
    if bool(getattr(args, "no_warm_start", False)):
        s.mind.warm_start_actions = False
    # Co-lead blend: network heat + coach residual (research 2026-07-26).
    # Floor clamp in choose_target is 0.35 so 0.60 is honored.
    # Phase 3: batch Mind/field locks once per choose_target via prepare().
    coach.graph_placement_weight = float(
        getattr(args, "graph_weight", GRAPH_PLACEMENT_WEIGHT)
    )
    coach.graph_placement_bonus = CachedGraphPlacementBonus(s)

    mem_path = Path(args.memory)
    use_memory = not args.no_memory
    if use_memory and args.reset_memory and mem_path.is_file():
        mem_path.unlink()
        log(f"[memory] reset {mem_path}", flush=True)
    if use_memory and mem_path.is_file():
        if try_load_into(s, mem_path):
            log(
                f"[memory] loaded {mem_path} "
                f"Thoughts={thought_count(s)} actions={len(s.mind._actions)}",
                flush=True,
            )
        else:
            log(f"[memory] failed to load {mem_path}; starting fresh", flush=True)

    twin = s.twin_seed_thoughts()
    if twin:
        log(format_six_set_line("twin", twin, index=0), flush=True)
    log(
        "Tetris + Symbioid: SECRET byte map "
        f"({len(cipher)} live / 256). Agent must discover it.",
        flush=True,
    )
    log("(Cipher hidden from learner; not printed here.)", flush=True)
    if use_memory:
        log(f"(Agent memory: {mem_path})", flush=True)
    dyn = getattr(s.mind, "dynamics_mode", "hybrid")
    log(
        f"(Spectral: mode={dyn} mix={s.mind.spectral_mix_enabled} "
        f"holonomic={s.mind.holonomic_store_enabled} "
        f"primary={want_primary})",
        flush=True,
    )

    s.start_processes()
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    caption = "Symbioid Tetris — secret byte controls"
    if want_primary:
        caption += " [spectral-primary]"
    elif want_spectral:
        caption += " [spectral]"
    pygame.display.set_caption(caption)
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("DejaVu Sans", 20)
    font_sm = pygame.font.SysFont("DejaVu Sans", 14)
    frame = 0
    sample_every = SAMPLE_EVERY
    log_every = 90
    game_over_at: int | None = None
    was_mapped = False
    # Thought metrics once per game turn (piece lock) — under-board plots
    active_history: list[int] = []
    inactive_history: list[int] = []
    mint_rate_history: list[int] = []
    live_residual_history: list[int] = []
    _prev_admits_mint: int | None = None  # for Δ mint rate (never mutates admits_mint)
    # State poles at last command (for outcome write on lock)
    last_cmd_poles: list = []
    last_cmd_intent: str = "explore"
    use_elig = not bool(getattr(args, "no_eligibility", False))
    elig_n = int(
        getattr(args, "eligibility_window", DEFAULT_ELIGIBILITY_WINDOW) or 0
    )
    if not use_elig:
        elig_n = 0
    eligibility = EligibilityWindow(max_ticks=elig_n)
    log(
        f"(Lock credit: landing-cell + eligibility window={elig_n})",
        flush=True,
    )

    def _record_thought_sample() -> None:
        nonlocal _prev_admits_mint
        a, i = thought_counts_active_inactive(s)
        admits = int(s.mind.admits_mint)
        rate = mint_rate_delta(admits, _prev_admits_mint)
        residual = live_observation_registry_count(s.mind)
        _prev_admits_mint = admits  # baseline only — never write back to Mind
        active_history.append(a)
        inactive_history.append(i)
        mint_rate_history.append(rate)
        live_residual_history.append(residual)
        for hist in (
            active_history,
            inactive_history,
            mint_rate_history,
            live_residual_history,
        ):
            if len(hist) > PLOT_HISTORY:
                del hist[: len(hist) - PLOT_HISTORY]

    last_frame_ms = 0.0
    shed_count = 0
    net_gov = NetworkCpuGovernor(
        fraction=float(NETWORK_CPU_FRACTION),
        window_s=float(NETWORK_CPU_WINDOW_S),
        max_sleep_s=float(NETWORK_CPU_MAX_SLEEP_S),
    )
    log(
        f"(CPU caps: process≤{PROCESS_CPU_FRACTION * 100:.0f}% · "
        f"network≤{NETWORK_CPU_FRACTION * 100:.0f}% · "
        f"gravity={GRAVITY_INTERVAL}f · rescore={TARGET_RESCORE_EVERY}/{TARGET_RESCORE_EVERY_HOT})",
        flush=True,
    )
    process_sleep_s_total = 0.0
    try:
        running = True
        while running:
            frame_t0 = time.perf_counter()
            # Shed when last frame was slow OR network CPU ratio over cap
            shed = frame_over_budget(last_frame_ms) or net_gov.over_cap()
            if shed:
                shed_count += 1
            apply_face_cpu_throttle(s, over_cap=shed or net_gov.over_cap())

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_r and world.game_over:
                        with net_gov.work():
                            gc_stats = game_boundary_gc(s)
                        entry = coach.on_new_game(world, record=True)
                        game_over_at = None
                        log(
                            f"[restart] {entry} | map {coach.map_progress()} "
                            f"| gc th→{gc_stats.get('thoughts_after')} "
                            f"rm={gc_stats.get('removed')}",
                            flush=True,
                        )

            # --- Network / game clocks (sense ≥ cmd; pulse settles before decide) ---
            is_cmd = (not world.game_over) and (frame % CMD_EVERY == 0)
            is_sample = frame % sample_every == 0
            # When overloaded, sample half as often (anti-remint / anti-thrash)
            if shed and is_sample and (frame // max(1, sample_every)) % 2 == 1:
                is_sample = False

            # 1) Sense: refresh cell map + meta before any command on this frame
            if is_sample:
                with net_gov.work():
                    sample_into_symbioid(s, world, tick=frame)

            # 2) Baseline dynamics (skip entire pulse when shedding)
            if (
                not shed
                and s.mind.dynamics_enabled
                and frame % PULSE_EVERY == 0
            ):
                with net_gov.work():
                    s.pulse_tick()

            # 2b) Mid-game GC — skipped when previous frame over budget / CPU cap
            if not world.game_over:
                with net_gov.work():
                    gc_stats = maybe_mid_game_gc_budgeted(
                        s, frame, last_frame_ms=last_frame_ms
                    )
                if gc_stats and int(gc_stats.get("removed", 0) or 0) > 50:
                    log(
                        f"[mid-gc] t={frame} th={gc_stats.get('thoughts_before')}→"
                        f"{gc_stats.get('thoughts_after')} "
                        f"rm={gc_stats.get('removed')} "
                        f"prune={gc_stats.get('pruned')}",
                        flush=True,
                    )

            # 3) Command: extra settle pulses, then intent + byte
            if is_cmd:
                if (
                    not shed
                    and s.mind.dynamics_enabled
                    and PULSES_PRE_CMD > 0
                ):
                    for _ in range(int(PULSES_PRE_CMD)):
                        with net_gov.work():
                            s.pulse_tick()
                prev_event = world.last_event
                prev_pieces = world.pieces_placed
                # More placement reasoning when cool; fewer rescores when hot
                rescore_iv = (
                    TARGET_RESCORE_EVERY_HOT if shed else TARGET_RESCORE_EVERY
                )
                with net_gov.work():
                    preferred, g_bias, poles, _g_hint = cached_graph_intent(
                        s,
                        world,
                        coach,
                        frame,
                        place_every=PLACE_EVERY,
                        force_geo_only=shed,
                        rescore_every=rescore_iv,
                    )
                # Foresight / packing meta: skip when shedding (geo still works)
                if not shed:
                    with net_gov.work():
                        update_pred_pack_for_target(s, world, coach)
                        sample_packing_meta_into_symbioid(
                            s,
                            world,
                            tick=frame,
                            coach=coach,
                            labels=_FORESIGHT_META_LABELS,
                        )
                last_cmd_poles = poles
                code = coach.tick(
                    world,
                    preferred_intent=preferred,
                    graph_bias=g_bias,
                )
                last_cmd_intent = coach.last_intent
                # Trajectory eligibility: poles that steered this cmd tick
                if eligibility.max_ticks > 0:
                    eligibility.push(poles_to_content_keys(s, poles))
                s.actuators[0].output = code / 255.0
                # One sample per game turn (piece lock)
                if world.pieces_placed > prev_pieces:
                    coach.last_lock_frame = frame  # type: ignore[attr-defined]
                    lock_eff = getattr(coach, "last_lock_effect", "") or ""
                    intent = (
                        lock_eff
                        if lock_eff in VALID_ACTIONS
                        else last_cmd_intent
                        if last_cmd_intent in VALID_ACTIONS
                        else None
                    )
                    if intent is not None:
                        with net_gov.work():
                            s.mind.record_outcome(
                                last_cmd_poles,
                                intent,
                                domain="tetris",
                                host_id=s.id,
                                reward=float(coach.last_reward),
                                host=s,
                            )
                    with net_gov.work():
                        s.mind.note_valence(
                            channel="board",
                            delta=max(
                                -2.0, min(2.0, float(coach.last_reward) / 50.0)
                            ),
                        )
                        apply_lock_credit(
                            s, coach, eligibility, poles=last_cmd_poles
                        )
                    s._last_d_holes = float(  # type: ignore[attr-defined]
                        getattr(coach, "last_d_holes", 0.0) or 0.0
                    )
                    if not shed:
                        with net_gov.work():
                            sample_packing_meta_into_symbioid(
                                s, world, tick=frame, coach=coach
                            )
                    # Lock pulse only when not shedding
                    if (
                        not shed
                        and s.mind.dynamics_enabled
                        and PULSES_ON_LOCK > 0
                    ):
                        for _ in range(int(PULSES_ON_LOCK)):
                            with net_gov.work():
                                s.pulse_tick()
                    _record_thought_sample()
                    if (
                        inactive_history
                        and inactive_history[-1] >= MID_GAME_INACTIVE_TRIGGER
                    ):
                        with net_gov.work():
                            gc_stats = maybe_mid_game_gc_budgeted(
                                s,
                                frame,
                                last_frame_ms=last_frame_ms,
                                inactive_count=inactive_history[-1],
                                force=True,
                            )
                        if gc_stats and int(gc_stats.get("removed", 0) or 0) > 0:
                            log(
                                f"[mid-gc/lock] th={gc_stats.get('thoughts_before')}→"
                                f"{gc_stats.get('thoughts_after')} "
                                f"rm={gc_stats.get('removed')} "
                                f"prune={gc_stats.get('pruned')} "
                                f"forget={gc_stats.get('forgotten')}",
                                flush=True,
                            )
                            _record_thought_sample()
                if coach.map_complete() and not was_mapped:
                    was_mapped = True
                    log(
                        f"[map complete] {coach.map_progress()} "
                        f"after {len(coach.bytes_tried)} bytes tried",
                        flush=True,
                    )
                if world.last_event != prev_event and world.last_event in (
                    "line_clear",
                    "top_out",
                    "lock",
                ):
                    log(
                        f"[{world.last_event}] g#{coach.game_number} "
                        f"score={world.score} byte=0x{code:02X} "
                        f"seen={coach.last_effect} | {coach.map_progress()}",
                        flush=True,
                    )

            pause_left = None
            if world.game_over:
                if game_over_at is None:
                    game_over_at = frame
                    _record_thought_sample()
                    log(
                        f"[top_out] game #{coach.game_number} "
                        f"final_score={world.score} "
                        f"tried={len(coach.bytes_tried)}/256 "
                        f"— pausing {RESTART_DELAY_FRAMES / FPS:.0f}s for Innerface",
                        flush=True,
                    )
                elapsed = frame - game_over_at
                pause_left = max(0.0, (RESTART_DELAY_FRAMES - elapsed) / FPS)
                if elapsed >= RESTART_DELAY_FRAMES:
                    with net_gov.work():
                        gc_stats = game_boundary_gc(s)
                    entry = coach.on_new_game(world, record=True)
                    game_over_at = None
                    log(
                        f"[auto-restart] {entry} best={coach.best_score()} "
                        f"highscores={coach.highscores[-6:]} "
                        f"| gc th→{gc_stats.get('thoughts_after')} "
                        f"rm={gc_stats.get('removed')}",
                        flush=True,
                    )

            if frame > 0 and frame % log_every == 0 and not world.game_over:
                log(
                    f"t={frame} g#{coach.game_number} score={world.score} "
                    f"Thoughts={thought_count(s)} "
                    f"0x{coach.last_byte:02X}→{coach.last_effect} "
                    f"intent={coach.last_intent} tried={len(coach.bytes_tried)} "
                    f"| {coach.map_progress()}",
                    flush=True,
                )
            if (
                frame > 0
                and PERF_LOG_EVERY > 0
                and frame % PERF_LOG_EVERY == 0
                and not world.game_over
            ):
                log(
                    f"[perf] t={frame} ms_frame={last_frame_ms:.1f} "
                    f"shed={int(shed)} shed_n={shed_count} "
                    f"net_cpu={net_gov.ratio() * 100:.0f}% "
                    f"net_sleep_ms={net_gov.sleep_s_total * 1000:.0f} "
                    f"proc_sleep_ms={process_sleep_s_total * 1000:.0f} "
                    f"th={thought_count(s)} score={world.score}",
                    flush=True,
                )

            draw(
                screen,
                world,
                coach,
                active_history,
                inactive_history,
                mint_rate_history,
                live_residual_history,
                font,
                font_sm,
                pause_seconds_left=pause_left,
            )
            pygame.display.flip()
            # Busy time this frame (before process-level idle sleep)
            busy_s = time.perf_counter() - frame_t0
            # Network yield (may already have slept during work())
            net_gov.yield_if_needed()
            # Process-level ≤50% CPU: sleep so busy/wall ≤ PROCESS_CPU_FRACTION
            # (includes coach + draw; this is what `top` mostly sees)
            ps = process_cpu_yield(
                busy_s,
                fraction=float(PROCESS_CPU_FRACTION),
                min_period_s=1.0 / max(1, int(FPS)),
            )
            process_sleep_s_total += ps
            # clock.tick only if we still need a floor for snappy input
            clock.tick(FPS)
            last_frame_ms = busy_s * 1000.0
            frame += 1
    finally:
        s.stop_processes()
        if use_memory:
            try:
                save_memory(s, mem_path)
                log(
                    f"[memory] saved {mem_path} "
                    f"Thoughts={thought_count(s)} actions={len(s.mind._actions)}",
                    flush=True,
                )
            except OSError as exc:
                log(f"[memory] save failed: {exc}", flush=True)
        pygame.quit()
        if not world.game_over and world.pieces_placed > 0:
            coach.record_game_score(world)
        log(
            f"\nstopped: game=#{coach.game_number} score={world.score}\n"
            f"  {coach.summary()}\n"
            f"  highscores: {coach.highscores}\n"
            f"  Thoughts={thought_count(s)} "
            f"formations={len(s.innerface.completed_formations)} "
            f"beliefs={len(s.outerface.active_belief_ids)}",
            flush=True,
        )


if __name__ == "__main__":
    main()
