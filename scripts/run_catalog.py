"""Run a real catalog on a GPU with free models (Leffa try-on, SegFormer QA, optional SDXL scenes).

    python scripts/run_catalog.py --catalog data/catalog.csv --models data/models.csv --model-id M1 \
        --scene "pale linen studio backdrop, soft light"

Writes every attempt, QA result and trace to runs/<time>/ and an HTML report to reports/catalog_report.html.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tryon.agent.graph import TryOnAgent, job_key, save_result  # noqa: E402
from tryon.config import load_config  # noqa: E402
from tryon.io import load_catalog, load_models  # noqa: E402
from tryon.manifest import build_manifest, write_manifest  # noqa: E402
from tryon.report import Panel, Row, build_report, write  # noqa: E402
from tryon.types import Job  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--scene", default=None)
    ap.add_argument("--config", default="default.yaml")
    ap.add_argument("--leffa-dir", default="Leffa")
    args = ap.parse_args()

    from tryon.generators import LeffaTryOn, SDXLScene
    from tryon.segment import SegFormerSegmenter

    cfg = load_config(args.config)
    models = {m.model_id: m for m in load_models(args.models)}
    model = models[args.model_id]
    gen = LeffaTryOn(leffa_dir=args.leffa_dir)
    seg = SegFormerSegmenter(cfg["models"]["garment_segmenter"])
    agent = TryOnAgent(cfg, gen, seg, SDXLScene(cfg) if args.scene else None)

    run_dir = ROOT / "runs" / time.strftime("%Y%m%d-%H%M%S")
    rows = []
    for p in load_catalog(args.catalog):
        job = Job(p, model, args.scene)
        res = agent.run(job)
        save_result(res, run_dir, job_key(job, cfg, gen.name))
        best = res.final if res.final is not None else (res.chosen.image if res.chosen else res.attempts[0].image)
        rows.append(Row(job.job_id, p.image, model.image, [
            Panel("first try", res.attempts[0].image, res.attempts[0].checks),
            Panel("final" if res.decision.action == "accept" else "to review", best,
                  res.chosen.checks if res.chosen else None,
                  f"{res.decision.action}: {res.decision.reason} · repairs: {', '.join(res.used) or 'none'}")]))
        print(job.job_id, res.decision.action, res.decision.reason, res.used)

    manifest = build_manifest(cfg, gen.name, {"catalog": args.catalog, "model_id": args.model_id})
    write_manifest(manifest, run_dir)
    out = write(build_report("Catalog try-on run", rows, manifest), ROOT / "reports" / "catalog_report.html")
    print(f"report: {out}\nrun dir: {run_dir}")


if __name__ == "__main__":
    main()
