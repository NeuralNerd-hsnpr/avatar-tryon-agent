"""Repair policy: explicit rules from QA results to the next action. The LLM never makes these decisions.

Each repair targets one defect class and is used at most once per job:
  colour_correct  colour drift only        -> Lab colour transfer inside the garment (no new generation)
  fix_category    hem too high, category was inferred and is not "dresses" -> regenerate as a dress
  raise_detail    pattern / print lost     -> regenerate with more steps and higher guidance
  new_seeds       artefact or other single failure -> regenerate with fresh seeds
Anything else, or when the generation budget is spent, goes to human review.
"""

from __future__ import annotations

from typing import Any

from ..preprocess import ProductProfile
from ..types import LENGTH_TARGETS, Attempt, Decision


def score(a: Attempt) -> tuple[int, float]:
    c = a.checks
    return len(c.failing), (c.colour_de or 0.0) + 10 * (c.texture_chi2 or 0.0)


def decide(cands: list[Attempt], prod: ProductProfile, category: str, used: list[str], calls: int,
           cfg: dict[str, Any]) -> Decision:
    if not cands or any(a.checks is None for a in cands):
        raise ValueError("all candidates must be checked before a decision")
    budget_left = calls < cfg["policy"]["max_calls"]
    allowed = set(cfg["policy"]["repairs"]) - set(used)

    ok = [i for i, a in enumerate(cands) if a.checks.all_pass]
    if ok:
        return Decision("accept", "all_checks_pass", chosen=min(ok, key=lambda i: score(cands[i])))

    best = min(range(len(cands)), key=lambda i: score(cands[i]))
    c = cands[best].checks
    f = set(c.failing)

    if f & {"preservation", "bleed"}:
        if "new_seeds" in allowed and budget_left:
            return Decision("new_seeds", "artefact_on_model", chosen=best)
        return Decision("review", "model_altered", chosen=best)

    if "length" in f:
        too_short = c.hem_pos is not None and c.hem_pos < LENGTH_TARGETS[prod.length_class]
        if (too_short and category != "dresses" and prod.category_source == "inferred"
                and "fix_category" in allowed and budget_left):
            return Decision("fix_category", "hem_too_high_category_inferred", chosen=best)
        return Decision("review", "length_mismatch", chosen=best)

    if f == {"colour"} and "colour_correct" in allowed:
        return Decision("colour_correct", "colour_drift_only", chosen=best)
    if "pattern" in f and "raise_detail" in allowed and budget_left:
        return Decision("raise_detail", "pattern_or_print_lost", chosen=best)
    if "colour" in f and "colour_correct" in allowed:
        return Decision("colour_correct", "colour_drift", chosen=best)
    if "new_seeds" in allowed and budget_left:
        return Decision("new_seeds", "retry_fresh_seeds", chosen=best)
    return Decision("review", "repairs_exhausted", chosen=best)
