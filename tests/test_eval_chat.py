import json
from typing import Any

import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from tryon.agent.chat import brief_to_scene, build_agent, chat
from tryon.agent.session import Session
from tryon.agent.tools import make_tools
from tryon.calibration import clopper_pearson_upper, pick_threshold, threshold_table
from tryon.evaluate import paired_diff, run_variants, summarise
from tryon.types import Job


def test_agentic_beats_single_shot_and_ships_no_defects(cfg, gen, seg, model, catalog):
    jobs = [Job(p, model) for p in list(catalog.values())[:8]]
    df = run_variants(jobs, cfg, gen, seg)
    s = summarise(df).set_index("variant")
    assert s.loc["agentic", "defects_shipped"] == 0
    assert s.loc["agentic", "good_images_shipped"] > s.loc["single_shot", "good_images_shipped"]
    d, lo, hi = paired_diff(df, "agentic", "single_shot", n_boot=500)
    assert d > 0 and lo <= d <= hi


def test_clopper_pearson_and_threshold_choice():
    assert abs(clopper_pearson_upper(0, 60) - 0.0596) < 0.001          # zero failures still means ~6%
    rng = np.random.default_rng(0)
    defect = rng.random(400) < 0.3
    score = np.where(defect, rng.normal(6, 1, 400), rng.normal(2, 1, 400))
    t = threshold_table(score, defect, np.arange(1, 8, 0.5))
    chosen = pick_threshold(t, 0.05)
    assert chosen is not None and 2.5 <= chosen <= 5


class ScriptedModel(BaseChatModel):
    script: list[AIMessage]
    i: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def bind_tools(self, tools: Any, **kw: Any) -> "ScriptedModel":
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kw) -> ChatResult:
        msg = self.script[min(self.i, len(self.script) - 1)]
        self.i += 1
        return ChatResult(generations=[ChatGeneration(message=msg)])


def test_tools(tmp_path):
    s = Session(profile="demo", run_dir=tmp_path)
    t = {x.name: x for x in make_tools(s)}
    assert any(p["category_source"] == "inferred" for p in json.loads(t["list_catalog"].invoke({}))["products"])
    out = json.loads(t["run_job"].invoke({"sku": "SKU-102", "model_id": "M1"}))
    assert out["decision"] == "accept" and "fix_category" in out["repairs_applied"]
    assert json.loads(t["run_job"].invoke({"sku": "SKU-105"}))["reason"] == "length_mismatch"
    q = json.loads(t["review_queue"].invoke({}))["queue"]
    assert q and q[0]["job_id"] == "SKU-105@M1"
    assert json.loads(t["submit_review"].invoke({"job_id": "SKU-105@M1", "verdict": "reject"}))["recorded"]
    assert json.loads(t["compare_variants"].invoke({}))["needs_confirmation"]
    exp = json.loads(t["export_approved"].invoke({"folder": str(tmp_path / "exp")}))["exported"]
    assert len(exp) == 1                                             # the accepted job only; the rejected one is not


def test_agent_uses_tools_via_langchain(tmp_path):
    script = [AIMessage(content="", tool_calls=[{"name": "run_job", "args": {"sku": "SKU-100"}, "id": "c1"}]),
              AIMessage(content="SKU-100 was accepted by the QA policy.")]
    agent = build_agent(Session(profile="demo", run_dir=tmp_path), ScriptedModel(script=script))
    assert "accepted" in chat(agent, "run SKU-100", thread_id="t")
    msgs = agent.get_state({"configurable": {"thread_id": "t"}}).values["messages"]
    tool_out = [m for m in msgs if m.type == "tool"]
    assert json.loads(tool_out[0].content)["job_id"] == "SKU-100@M1"


def test_scene_prompt_is_validated():
    good = ScriptedModel(script=[AIMessage(content='{"scene": "sunlit stone terrace, warm late light"}')])
    assert brief_to_scene(good, "summer linen")["source"] == "llm"
    people = ScriptedModel(script=[AIMessage(content='{"scene": "a woman walking on a beach"}')])
    assert brief_to_scene(people, "beach")["source"] == "fallback"
    broken = ScriptedModel(script=[AIMessage(content="no json here")])
    assert brief_to_scene(broken, "x")["source"] == "fallback"
