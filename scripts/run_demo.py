"""End-to-end demo on CPU: a 12-SKU synthetic catalog through the try-on agent, plus a variant comparison.

    python scripts/run_demo.py            # -> reports/demo_report.html, docs/img/catalog_demo.png
"""

from __future__ import annotations

import argparse
import collections
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image  # noqa: E402

from tryon.agent.graph import TryOnAgent, job_key, save_result  # noqa: E402
from tryon.config import load_config  # noqa: E402
from tryon.evaluate import paired_diff, run_variants, summarise  # noqa: E402
from tryon.generators import SimScene, SimulatedTryOn  # noqa: E402
from tryon.manifest import build_manifest, write_manifest  # noqa: E402
from tryon.preprocess import profile_product  # noqa: E402
from tryon.report import Panel, Row, build_report, write  # noqa: E402
from tryon.segment import SimSegmenter  # noqa: E402
from tryon.synth import synthetic_catalog, synthetic_model  # noqa: E402
from tryon.types import Job  # noqa: E402

SCENES = {"SKU-101": "sunlit stone terrace, warm late light", "SKU-105": "pale linen studio backdrop, soft light"}


def describe(prof, job: Job) -> str:
    parts = [f"{prof.category} ({prof.category_source})", prof.length_class]
    if prof.has_print:
        parts.append("print")
    if job.scene_prompt:
        parts.append(f"scene: {job.scene_prompt}")
    return " · ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skus", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "reports" / "demo_report.html"))
    args = ap.parse_args()

    cfg = load_config("demo.yaml")
    seg, gen = SimSegmenter(), SimulatedTryOn()
    agent = TryOnAgent(cfg, gen, seg, SimScene())
    model = synthetic_model("M1")
    run_dir = ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    products = synthetic_catalog(args.skus)

    rows, decisions, repairs = [], [], collections.Counter()
    g = cfg["generation"]
    for p in products:
        job = Job(p, model, SCENES.get(p.sku))
        prof = profile_product(p)
        first = gen.tryon(model, p, prof.category, g["seeds"][0], g["steps"], g["guidance"])
        res = agent.run(job)
        save_result(res, run_dir, job_key(job, cfg, gen.name))
        decisions.append(res.decision.action)
        repairs.update(res.used)
        first_attempt = res.attempts[0]
        shown = res.final if res.final is not None else (res.chosen.image if res.chosen else first)
        rows.append(Row(job.job_id, p.image, model.image, [
            Panel("first try", first_attempt.image, first_attempt.checks),
            Panel("final" if res.decision.action == "accept" else "best (to review)", shown,
                  res.chosen.checks if res.chosen else None,
                  f"{res.decision.action}: {res.decision.reason}" + (f" · repairs: {', '.join(res.used)}"
                                                                     if res.used else "")),
        ], meta=describe(prof, job)))

    jobs = [Job(p, model) for p in products]
    df = run_variants(jobs, cfg, gen, seg)
    df.to_csv(run_dir / "variants.csv", index=False)
    summ = summarise(df)
    d, lo, hi = paired_diff(df, "agentic", "single_shot")
    rep = pd.DataFrame([{"repair": k, "jobs": v} for k, v in repairs.most_common()])

    manifest = build_manifest(cfg, gen.name, {"profile": "demo", "skus": len(products)})
    write_manifest(manifest, run_dir)
    notes = [f"Good images shipped, agentic minus single-shot: {d:+.2f} (95% CI {lo:+.2f} to {hi:+.2f}, "
             f"bootstrap over {len(products)} SKUs, same seeds). "
             "A defect shipped is an accepted image that fails a check."]
    html = build_report("Catalog try-on: agent run", rows, manifest,
                        {"Pipeline variants (same SKUs, same seeds)": summ, "Repairs used": rep}, notes, demo=True)
    out = write(html, args.out)

    strip = []
    for r in rows[:4]:
        tiles = [r.product, r.model, r.panels[0].image, r.panels[1].image]
        strip.append(np.concatenate([np.pad(t, ((4, 4), (4, 4), (0, 0)), constant_values=255) for t in tiles], 1))
    (ROOT / "docs" / "img").mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(strip, 0)).save(ROOT / "docs" / "img" / "catalog_demo.png")

    print(summ.to_string(index=False))
    print(rep.to_string(index=False))
    print(f"decisions: {collections.Counter(decisions)}")
    print(notes[0])
    print(f"report: {out}\nrun dir: {run_dir}")


if __name__ == "__main__":
    main()
