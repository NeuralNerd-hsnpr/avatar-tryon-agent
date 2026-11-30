"""LangChain tools over a Session. They return compact JSON, so the LLM can only repeat real numbers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from langchain_core.tools import tool

from ..preprocess import profile_product
from ..types import Job
from .graph import JobResult, TryOnAgent, job_key, save_result
from .session import Session


def _r(x: Any) -> Any:
    return round(float(x), 3) if isinstance(x, (int, float)) and not isinstance(x, bool) else x


def _summary(res: JobResult) -> dict[str, Any]:
    ch = res.chosen.checks if res.chosen and res.chosen.checks else None
    return {"job_id": res.job_id, "decision": res.decision.action, "reason": res.decision.reason,
            "repairs_applied": res.used, "generation_calls": res.calls,
            "checks": None if ch is None else {
                "passes": ch.passes, "colour_deltaE": _r(ch.colour_de), "pattern_chi2": _r(ch.texture_chi2),
                "print_match": _r(ch.print_match), "hem_error": _r(ch.length_err), "face_ssim": _r(ch.face_ssim),
                "bleed": _r(ch.bleed)}}


def make_tools(s: Session) -> list:
    def _run(sku: str, model_id: str, scene: str | None) -> JobResult:
        job = Job(s.products[sku], s.models[model_id], scene or None)
        agent = TryOnAgent(s.cfg, s.tryon(), s.seg(), s.scene())
        res = agent.run(job)
        s.results[res.job_id] = res
        save_result(res, s.run_dir, job_key(job, s.cfg, s.tryon().name))
        return res

    @tool
    def list_catalog() -> str:
        """List products (SKU, category and where it came from, length, print) and the available models."""
        items = []
        for sku, p in s.products.items():
            pr = profile_product(p)
            items.append({"sku": sku, "category": pr.category, "category_source": pr.category_source,
                          "length": pr.length_class, "has_print": pr.has_print})
        return json.dumps({"products": items, "models": sorted(s.models), "done": sorted(s.results)})

    @tool
    def run_job(sku: str, model_id: str = "M1", scene: str = "") -> str:
        """Dress one product on one model, run garment QA and any repairs. `scene` is an optional background
        description (e.g. "sunlit stone terrace"). Returns the decision, repairs applied and the QA scores."""
        if sku not in s.products or model_id not in s.models:
            return json.dumps({"error": "unknown sku or model", "skus": sorted(s.products), "models": sorted(s.models)})
        return json.dumps(_summary(_run(sku, model_id, scene)))

    @tool
    def run_batch(model_id: str = "M1", skus: str = "all") -> str:
        """Run many products on one model. skus: "all" or a comma-separated list. Returns counts and per-SKU results."""
        ids = sorted(s.products) if skus.strip() == "all" else [x.strip() for x in skus.split(",") if x.strip()]
        unknown = [x for x in ids if x not in s.products]
        if unknown or model_id not in s.models:
            return json.dumps({"error": "unknown sku or model", "unknown": unknown})
        res = [_run(x, model_id, None) for x in ids]
        counts: dict[str, int] = {}
        for r in res:
            counts[r.decision.action] = counts.get(r.decision.action, 0) + 1
        return json.dumps({"counts": counts, "jobs": [{"job_id": r.job_id, "decision": r.decision.action,
                                                       "reason": r.decision.reason, "repairs": r.used} for r in res]})

    @tool
    def explain_job(job_id: str) -> str:
        """Step-by-step trace for a finished job (job_id looks like SKU-101@M1): what each step found and did."""
        r = s.results.get(job_id)
        if r is None:
            return json.dumps({"error": f"no result for {job_id}", "done": sorted(s.results)})
        return json.dumps({**_summary(r), "trace": r.trace, "thresholds": s.cfg["thresholds"]}, default=str)

    @tool
    def review_queue() -> str:
        """Jobs the agent sent to human review, with the reason and any verdict already recorded."""
        q = [{"job_id": k, "reason": r.decision.reason, "verdict": s.reviews.get(k)}
             for k, r in s.results.items() if r.decision.action == "review"]
        return json.dumps({"queue": q})

    @tool
    def submit_review(job_id: str, verdict: str, note: str = "") -> str:
        """Record a merchandiser's verdict on a job in the review queue. verdict: "approve" or "reject"."""
        if verdict not in ("approve", "reject"):
            return json.dumps({"error": "verdict must be approve or reject"})
        r = s.results.get(job_id)
        if r is None or r.decision.action != "review":
            return json.dumps({"error": f"{job_id} is not in the review queue"})
        s.reviews[job_id] = {"verdict": verdict, "note": note}
        return json.dumps({"job_id": job_id, "recorded": s.reviews[job_id]})

    @tool
    def compare_variants(n_skus: int = 8, confirm: bool = False) -> str:
        """Compare single-shot vs QA-gate vs agentic on the first n_skus products (same seeds). Call first with
        confirm=False to get the number of generations, ask the user, then call with confirm=True."""
        if not confirm:
            return json.dumps({"needs_confirmation": True, "approx_generations": n_skus * 5})
        from ..evaluate import paired_diff, run_variants, summarise

        jobs = [Job(s.products[k], s.models[sorted(s.models)[0]]) for k in sorted(s.products)[:n_skus]]
        df = run_variants(jobs, s.cfg, s.tryon(), s.seg())
        d, lo, hi = paired_diff(df, "agentic", "single_shot")
        return json.dumps({"summary": summarise(df).round(3).to_dict(orient="records"),
                           "agentic_minus_single_shot_good_images": [round(d, 3), round(lo, 3), round(hi, 3)]})

    @tool
    def export_approved(folder: str = "exports") -> str:
        """Write final images of accepted jobs and human-approved review jobs to a folder."""
        from PIL import Image

        out = Path(folder)
        out.mkdir(parents=True, exist_ok=True)
        written = []
        for k, r in s.results.items():
            approved = s.reviews.get(k, {}).get("verdict") == "approve"
            img = r.final if r.final is not None else (r.chosen.image if approved and r.chosen else None)
            if img is not None and (r.decision.action == "accept" or approved):
                p = out / f"{k.replace('@', '_')}.png"
                Image.fromarray(img).save(p)
                written.append(str(p))
        return json.dumps({"exported": written})

    return [list_catalog, run_job, run_batch, explain_job, review_queue, submit_review, compare_variants,
            export_approved]
