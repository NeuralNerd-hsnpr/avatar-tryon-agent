"""Compare pipeline variants on the same catalog with the same seeds (paired by SKU).

single_shot  one generation, shipped without checks (what many try-on demos do)
qa_gate      same generation, QA decides accept or review, no repairs
agentic      QA + targeted repairs (this repo)

Metrics per variant: accepted, defects shipped (accepted images that fail a check), human-review rate,
generation calls per accepted image. Differences come with 95% bootstrap CIs over SKUs.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .agent.graph import TryOnAgent
from .generators import TryOn
from .preprocess import profile_model, profile_product
from .qa.checks import run_checks
from .segment import Segmenter
from .types import Job


def run_variants(jobs: list[Job], cfg: dict[str, Any], tryon: TryOn, seg: Segmenter) -> pd.DataFrame:
    rows = []
    agentic, gate = TryOnAgent(cfg, tryon, seg, repairs=True), TryOnAgent(cfg, tryon, seg, repairs=False)
    g = cfg["generation"]
    for job in jobs:
        prod, model = profile_product(job.product), profile_model(job.model, seg)
        img = tryon.tryon(job.model, job.product, prod.category, g["seeds"][0], g["steps"], g["guidance"])
        c = run_checks(img, job.model.image, prod, model, seg, cfg)
        rows.append(dict(sku=job.product.sku, variant="single_shot", shipped=True, defect_shipped=not c.all_pass,
                         review=False, calls=1, failing=",".join(c.failing)))
        for name, agent in (("qa_gate", gate), ("agentic", agentic)):
            r = agent.run(job)
            acc = r.decision.action == "accept"
            rows.append(dict(sku=job.product.sku, variant=name, shipped=acc, defect_shipped=False, review=not acc,
                             calls=r.calls, failing="" if acc else r.decision.reason, repairs=",".join(r.used)))
    return pd.DataFrame(rows)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for v in ("single_shot", "qa_gate", "agentic"):
        d = df[df.variant == v]
        acc = d.shipped & ~d.defect_shipped
        out.append(dict(variant=v, jobs=len(d), good_images_shipped=acc.mean(), defects_shipped=d.defect_shipped.mean(),
                        to_human_review=d.review.mean(),
                        calls_per_good_image=d.calls.sum() / max(acc.sum(), 1)))
    return pd.DataFrame(out)


def paired_diff(df: pd.DataFrame, a: str, b: str, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Difference in share of good images shipped (a - b), bootstrap over SKUs."""
    good = lambda v: (df[df.variant == v].set_index("sku").eval("shipped & ~defect_shipped")).astype(float)  # noqa: E731
    d = (good(a) - good(b)).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    boots = [rng.choice(d, len(d)).mean() for _ in range(n_boot)]
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi)
