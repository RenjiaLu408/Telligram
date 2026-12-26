from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence


@dataclass
class SemSpacingConfig:
    eps_target: float = 0.002
    max_outer_rounds: int = 12
    pair_passes_per_round: int = 1
    step_px_init: float = 0.5
    step_px_min: float = 0.05
    step_decay: float = 0.5
    max_shift_abs_px: float = 3.0
    anchor_mode: str = "center"  # reserved
    early_stop_patience: int = 1


@dataclass
class SemSpacingResult:
    found: int
    loss_init: float
    loss_final: float
    n_evals: int
    rounds_used: int
    step_final_px: float
    shifts_px: List[float]
    history: List[Dict[str, float]]


def _clip(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def optimize_letter_spacing_for_sem_connectivity(
    models: Sequence[Any],
    *,
    evaluate_fn: Callable[[Sequence[Any]], float],
    apply_shift_fn: Callable[[Any, float, float], None],
    config: Optional[SemSpacingConfig] = None,
) -> SemSpacingResult:
    """
    Fixed-morphology spacing micro-adjust in semantic view.

    Strategy:
    - In each round, every letter tries to move toward center in x direction.
    - Per-letter commit rule: accept if loss decreases OR stays flat.
    - This avoids whole-word rollback when one letter is blocked by overlap.
    """
    cfg = config if config is not None else SemSpacingConfig()
    n = int(len(models))
    shifts = [0.0 for _ in range(n)]
    history: List[Dict[str, float]] = []
    n_eval = 0

    loss_cur = float(evaluate_fn(models))
    n_eval += 1
    history.append({"round": -1.0, "step_px": float(cfg.step_px_init), "loss": float(loss_cur)})

    if loss_cur <= float(cfg.eps_target):
        return SemSpacingResult(
            found=1,
            loss_init=loss_cur,
            loss_final=loss_cur,
            n_evals=n_eval,
            rounds_used=0,
            step_final_px=float(cfg.step_px_init),
            shifts_px=[float(v) for v in shifts],
            history=history,
        )

    step = float(max(cfg.step_px_min, cfg.step_px_init))
    no_accept_rounds = 0
    rounds_used = 0
    center = 0.5 * float(max(0, n - 1))

    for rd in range(int(max(1, cfg.max_outer_rounds))):
        rounds_used = rd + 1
        accepted_in_round = 0

        for i in range(n):
            rel = center - float(i)
            if abs(rel) <= 1e-12:
                continue

            sign = 1.0 if rel > 0.0 else -1.0
            target = _clip(shifts[i] + sign * step, -cfg.max_shift_abs_px, cfg.max_shift_abs_px)
            dx = float(target - shifts[i])
            if abs(dx) <= 1e-12:
                continue

            apply_shift_fn(models[i], dx, 0.0)
            trial = float(evaluate_fn(models))
            n_eval += 1

            if trial <= loss_cur + 1e-12:
                shifts[i] += dx
                loss_cur = trial
                accepted_in_round += 1
            else:
                apply_shift_fn(models[i], -dx, 0.0)

        history.append({"round": float(rd), "step_px": float(step), "loss": float(loss_cur)})

        if loss_cur <= float(cfg.eps_target):
            return SemSpacingResult(
                found=1,
                loss_init=float(history[0]["loss"]),
                loss_final=float(loss_cur),
                n_evals=n_eval,
                rounds_used=rounds_used,
                step_final_px=float(step),
                shifts_px=[float(v) for v in shifts],
                history=history,
            )

        if accepted_in_round <= 0:
            no_accept_rounds += 1
            step = max(float(cfg.step_px_min), float(step * cfg.step_decay))
        else:
            no_accept_rounds = 0

        if no_accept_rounds >= int(max(1, cfg.early_stop_patience)) and step <= float(cfg.step_px_min) + 1e-12:
            break

    return SemSpacingResult(
        found=int(loss_cur <= float(cfg.eps_target)),
        loss_init=float(history[0]["loss"]),
        loss_final=float(loss_cur),
        n_evals=n_eval,
        rounds_used=rounds_used,
        step_final_px=float(step),
        shifts_px=[float(v) for v in shifts],
        history=history,
    )
