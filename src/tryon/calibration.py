"""Calibrate a QA threshold against human (merchandiser) labels.

For a check where lower is better (e.g. colour ΔE), pick the largest threshold whose false-accept rate
(defective images that would pass) has a 95% upper confidence bound under the target. Point estimates
are not enough: with 0 false accepts in 60 defects the 95% upper bound is still ~6%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import beta


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    if n == 0:
        return 1.0
    return 1.0 if k >= n else float(beta.ppf(1 - alpha / 2, k + 1, n - k))


def threshold_table(score: np.ndarray, defect: np.ndarray, thresholds: np.ndarray) -> pd.DataFrame:
    """score: lower is better. defect: human label (True = reviewer rejected the image)."""
    score, defect = np.asarray(score, float), np.asarray(defect, bool)
    rows = []
    for t in thresholds:
        passed = score <= t
        fa, n_def = int((passed & defect).sum()), int(defect.sum())
        fr, n_ok = int((~passed & ~defect).sum()), int((~defect).sum())
        rows.append(dict(threshold=float(t), false_accept=fa / max(n_def, 1),
                         false_accept_upper95=clopper_pearson_upper(fa, n_def),
                         false_reject=fr / max(n_ok, 1), n_defect=n_def, n_ok=n_ok))
    return pd.DataFrame(rows)


def pick_threshold(table: pd.DataFrame, max_false_accept_upper: float = 0.05) -> float | None:
    ok = table[table.false_accept_upper95 <= max_false_accept_upper]
    return float(ok.threshold.max()) if len(ok) else None


def by_stratum(df: pd.DataFrame, score: str, label: str, stratum: str, threshold: float) -> pd.DataFrame:
    """Error rates per group (e.g. fabric type, model, garment category) at one threshold."""
    rows = []
    for g, d in df.groupby(stratum):
        passed = d[score] <= threshold
        dfc = d[label].astype(bool)
        fa = int((passed & dfc).sum())
        rows.append(dict(stratum=g, n=len(d), false_accept=fa / max(dfc.sum(), 1),
                         false_accept_upper95=clopper_pearson_upper(fa, int(dfc.sum())),
                         false_reject=float((~passed & ~dfc).sum() / max((~dfc).sum(), 1))))
    return pd.DataFrame(rows)
