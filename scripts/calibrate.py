"""Calibrate the colour check against reviewer labels and report false-accept bounds per garment category.

Real use:  python scripts/calibrate.py --labels data/labels.csv     (columns: colour_de, defect, category)
Demo:      python scripts/calibrate.py --demo                        (simulated reviewer labels, see below)

Demo labels: the simulator records the perceptual colour change it caused (CIEDE2000 of the garment's mean
colour before vs after its drift). A simulated reviewer rejects the image when that change is visible
(> 3, a common apparel tolerance) and flips 8% of answers at random to mimic disagreement between people.
The check never sees this ground truth: it measures the product photo against the worn garment, so pattern
cropping and blur add measurement noise, as with real images. Real thresholds come from real labels.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tryon.calibration import by_stratum, pick_threshold, threshold_table  # noqa: E402


def demo_labels(n_skus: int = 40, seeds: int = 8) -> pd.DataFrame:
    from tryon.config import load_config
    from tryon.generators import SimulatedTryOn
    from tryon.preprocess import profile_model, profile_product
    from tryon.qa.checks import run_checks
    from tryon.segment import SimSegmenter
    from tryon.synth import synthetic_catalog, synthetic_model

    cfg, seg, gen = load_config("demo.yaml"), SimSegmenter(), SimulatedTryOn()
    model = synthetic_model("M1")
    mp = profile_model(model, seg)
    rng = np.random.default_rng(7)
    rows = []
    for p in synthetic_catalog(n_skus, seed=3):
        pr = profile_product(p)
        cat = p.meta.get("true_category", pr.category)
        for sd in range(seeds):
            img = gen.tryon(model, p, cat, 1000 + sd, 30, 2.5)
            c = run_checks(img, model.image, pr, mp, seg, cfg)
            visible = gen.last["colour_de_true"] > 3.0
            rows.append(dict(sku=p.sku, category=cat, colour_de=c.colour_de,
                             defect=bool(visible ^ (rng.random() < 0.08))))
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default=None)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--target", type=float, default=0.20, help="max 95%% upper bound on false accepts")
    args = ap.parse_args()
    if not args.demo and not args.labels:
        sys.exit("give --labels file.csv or --demo")
    df = demo_labels() if args.demo else pd.read_csv(args.labels)

    table = threshold_table(df.colour_de, df.defect, np.round(np.arange(1.0, 8.01, 0.5), 2))
    t = pick_threshold(table, args.target)
    print(f"{len(df)} labelled images, {int(df.defect.sum())} rejected by reviewers")
    print(table.round(3).to_string(index=False))
    if t is None:
        print(f"\nNo threshold keeps the false-accept upper bound under {args.target:.0%}: collect more labels.")
        return
    print(f"\nchosen colour_de_max = {t} (largest threshold with false-accept upper95 <= {args.target:.0%})")
    print(by_stratum(df, "colour_de", "defect", "category", t).round(3).to_string(index=False))
    row = table[table.threshold == t].iloc[0]
    print(f"\nreading: at {t}, {row.false_reject:.0%} of good images are rejected. In the agent, most of those are "
          "fixed by the cheap colour_correct repair, not regenerated. Groups with a high upper bound need more labels.")


if __name__ == "__main__":
    main()
