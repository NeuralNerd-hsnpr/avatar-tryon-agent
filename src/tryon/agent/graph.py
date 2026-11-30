"""The per-job agent as an explicit LangGraph state machine.

preprocess -> generate -> qa -> decide --accept--> [scene] -> END
                ^                 |  \\--review--> END
                |                 +--colour_correct --> qa (no new generation)
                +-- fix_category / raise_detail / new_seeds <--+

Every node appends to a trace; every attempt (image, params, checks, repairs) is kept.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
from langgraph.graph import END, StateGraph
from PIL import Image

from ..config import config_hash
from ..generators import SceneGen, TryOn
from ..preprocess import ModelProfile, ProductProfile, profile_model, profile_product
from ..qa.checks import run_checks
from ..qa.repairs import colour_correct
from ..segment import Segmenter
from ..types import Attempt, Decision, Job
from .policy import decide


class JobState(TypedDict, total=False):
    job: Job
    prod: ProductProfile
    model: ModelProfile
    params: dict[str, Any]
    seed_cursor: int
    calls: int
    round: int
    attempts: list[Attempt]
    used: list[str]
    decision: Decision
    final: np.ndarray
    trace: list[dict[str, Any]]


@dataclass
class JobResult:
    job_id: str
    decision: Decision
    attempts: list[Attempt]
    used: list[str]
    calls: int
    final: np.ndarray | None
    trace: list[dict[str, Any]] = field(default_factory=list)

    @property
    def chosen(self) -> Attempt | None:
        if self.decision.chosen is None:
            return None
        last = [a for a in self.attempts if a.round == max(x.round for x in self.attempts)]
        return last[self.decision.chosen] if self.decision.chosen < len(last) else None


class TryOnAgent:
    def __init__(self, cfg: dict[str, Any], tryon: TryOn, seg: Segmenter, scene: SceneGen | None = None,
                 repairs: bool = True):
        self.cfg, self.gen, self.seg, self.scene, self.repairs = cfg, tryon, seg, scene, repairs
        self.graph = self._build()

    # ---- helpers -------------------------------------------------------------------------------
    def _log(self, s: JobState, step: str, **kw: Any) -> list[dict[str, Any]]:
        return [*s.get("trace", []), {"step": step, "t": round(time.time(), 3), **kw}]

    def _current(self, s: JobState) -> list[Attempt]:
        return [a for a in s["attempts"] if a.round == s["round"]]

    # ---- nodes ---------------------------------------------------------------------------------
    def preprocess(self, s: JobState) -> JobState:
        job = s["job"]
        if not job.model.consent:
            raise PermissionError(f"model {job.model.model_id} has no consent on file")
        prod = profile_product(job.product)
        g = self.cfg["generation"]
        return {"prod": prod, "model": profile_model(job.model, self.seg), "seed_cursor": 0, "calls": 0,
                "round": -1, "attempts": [], "used": [],
                "params": {"category": prod.category, "steps": g["steps"], "guidance": g["guidance"]},
                "trace": self._log(s, "preprocess", category=prod.category, source=prod.category_source,
                                   length=prod.length_class, has_print=prod.has_print)}

    def generate(self, s: JobState) -> JobState:
        g, p = self.cfg["generation"], s["params"]
        seeds = g["seeds"][s["seed_cursor"]: s["seed_cursor"] + g["candidates"]]
        rnd = s["round"] + 1
        actions = list(s["used"])
        new = [Attempt(self.gen.tryon(s["job"].model, s["job"].product, p["category"], sd, p["steps"], p["guidance"]),
                       sd, rnd, dict(p), actions) for sd in seeds]
        return {"attempts": [*s["attempts"], *new], "round": rnd, "calls": s["calls"] + 1,
                "seed_cursor": s["seed_cursor"] + len(seeds),
                "trace": self._log(s, "generate", round=rnd, seeds=seeds, **p)}

    def qa(self, s: JobState) -> JobState:
        for a in self._current(s):
            if a.checks is None:
                a.checks = run_checks(a.image, s["job"].model.image, s["prod"], s["model"], self.seg, self.cfg)
        cur = self._current(s)
        return {"attempts": s["attempts"],
                "trace": self._log(s, "qa", round=s["round"], failing=[a.checks.failing for a in cur])}

    def decide(self, s: JobState) -> JobState:
        cur = self._current(s)
        if not self.repairs:   # QA gate only: accept or review, no repairs
            ok = [i for i, a in enumerate(cur) if a.checks.all_pass]
            d = Decision("accept", "all_checks_pass", ok[0]) if ok else Decision("review", "qa_failed", 0)
        else:
            d = decide(cur, s["prod"], s["params"]["category"], s["used"], s["calls"], self.cfg)
        return {"decision": d, "trace": self._log(s, "decide", action=d.action, reason=d.reason, chosen=d.chosen)}

    def colour_correct(self, s: JobState) -> JobState:
        src = self._current(s)[s["decision"].chosen]
        img = colour_correct(src.image, self.seg.garment(src.image), s["job"].product.image, s["prod"].mask)
        rnd = s["round"] + 1
        used = [*s["used"], "colour_correct"]
        a = Attempt(img, src.seed, rnd, dict(src.params), used)
        return {"attempts": [*s["attempts"], a], "round": rnd, "used": used,
                "trace": self._log(s, "colour_correct", from_seed=src.seed)}

    def fix_category(self, s: JobState) -> JobState:
        return {"params": {**s["params"], "category": "dresses"}, "used": [*s["used"], "fix_category"],
                "trace": self._log(s, "fix_category", old=s["params"]["category"], new="dresses")}

    def raise_detail(self, s: JobState) -> JobState:
        g = self.cfg["generation"]
        return {"params": {**s["params"], "steps": g["detail_steps"], "guidance": g["detail_guidance"]},
                "used": [*s["used"], "raise_detail"],
                "trace": self._log(s, "raise_detail", steps=g["detail_steps"], guidance=g["detail_guidance"])}

    def new_seeds(self, s: JobState) -> JobState:
        return {"used": [*s["used"], "new_seeds"], "trace": self._log(s, "new_seeds")}

    def finish(self, s: JobState) -> JobState:
        d = s["decision"]
        if d.action != "accept":
            return {"trace": self._log(s, "to_review", reason=d.reason)}
        img = self._current(s)[d.chosen].image
        job = s["job"]
        if job.scene_prompt and self.scene is not None:
            person = self.seg.person(img)
            scened = self.scene.background(img, person, job.scene_prompt, self.cfg["generation"]["seeds"][0])
            kept = float((np.abs(scened.astype(int) - img.astype(int)).sum(-1)[person] < 12).mean())
            if kept > 0.98:            # the person and garment must survive the background change
                return {"final": scened, "trace": self._log(s, "scene", person_kept=round(kept, 3))}
            return {"final": img, "trace": self._log(s, "scene_rejected", person_kept=round(kept, 3))}
        return {"final": img, "trace": self._log(s, "accepted")}

    # ---- graph ---------------------------------------------------------------------------------
    def _build(self):
        g = StateGraph(JobState)
        for n in ("preprocess", "generate", "qa", "decide", "colour_correct", "fix_category", "raise_detail",
                  "new_seeds", "finish"):
            g.add_node(n, getattr(self, n))
        g.set_entry_point("preprocess")
        g.add_edge("preprocess", "generate")
        g.add_edge("generate", "qa")
        g.add_edge("qa", "decide")
        route = {"accept": "finish", "review": "finish", "colour_correct": "colour_correct",
                 "fix_category": "fix_category", "raise_detail": "raise_detail", "new_seeds": "new_seeds"}
        g.add_conditional_edges("decide", lambda s: route[s["decision"].action])
        g.add_edge("colour_correct", "qa")
        for n in ("fix_category", "raise_detail", "new_seeds"):
            g.add_edge(n, "generate")
        g.add_edge("finish", END)
        return g.compile()

    def run(self, job: Job) -> JobResult:
        out = self.graph.invoke({"job": job, "trace": []}, config={"recursion_limit": 60})
        return JobResult(job.job_id, out["decision"], out["attempts"], out["used"], out["calls"],
                         out.get("final"), out["trace"])


# ---- persistence --------------------------------------------------------------------------------


def job_key(job: Job, cfg: dict[str, Any], generator: str) -> str:
    h = hashlib.sha256(np.ascontiguousarray(job.product.image).tobytes())
    h.update(np.ascontiguousarray(job.model.image).tobytes())
    h.update(f"{config_hash(cfg)}|{generator}|{job.scene_prompt}".encode())
    return h.hexdigest()[:16]


def save_result(res: JobResult, out_dir: str | Path, key: str) -> Path:
    d = Path(out_dir) / f"{res.job_id.replace('@', '_')}_{key}"
    d.mkdir(parents=True, exist_ok=True)
    rows = []
    for a in res.attempts:
        name = f"r{a.round}_s{a.seed}.png"
        Image.fromarray(a.image).save(d / name)
        rows.append({"file": name, "round": a.round, "seed": a.seed, "params": a.params, "actions": a.actions,
                     "checks": _js(asdict(a.checks)) if a.checks else None})
    if res.final is not None:
        Image.fromarray(res.final).save(d / "final.png")
    (d / "result.json").write_text(json.dumps({
        "job_id": res.job_id, "key": key, "decision": asdict(res.decision), "repairs": res.used,
        "generation_calls": res.calls, "attempts": rows, "trace": _js(res.trace)}, indent=2))
    return d


def _js(o: Any) -> Any:
    if isinstance(o, dict):
        return {k: _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_js(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, float) and (o != o or o in (float("inf"), float("-inf"))):
        return None
    return o
