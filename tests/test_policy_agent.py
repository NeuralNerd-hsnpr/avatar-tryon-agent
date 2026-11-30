import json

import numpy as np
import pytest

from tryon.agent.graph import TryOnAgent, job_key, save_result
from tryon.agent.policy import decide
from tryon.generators import SimScene
from tryon.preprocess import profile_product
from tryon.types import Attempt, Checks, Job, ModelPhoto

ALL = {"colour": True, "pattern": True, "length": True, "preservation": True, "bleed": True}


def att(passes, colour=1.0, hem=0.7):
    return Attempt(np.zeros((2, 2, 3), np.uint8), 1, 0, {}, [],
                   Checks(colour_de=colour, texture_chi2=0.1, hem_pos=hem, passes=dict(passes)))


@pytest.fixture
def prof(catalog):
    return profile_product(catalog["SKU-102"])          # inferred category, knee length


def test_accepts_best_passing(cfg, prof):
    d = decide([att(ALL, 2.0), att(ALL, 0.5)], prof, "upper_body", [], 1, cfg)
    assert d.action == "accept" and d.chosen == 1


def test_each_defect_routes_to_its_repair(cfg, prof):
    assert decide([att({**ALL, "colour": False})], prof, "dresses", [], 1, cfg).action == "colour_correct"
    assert decide([att({**ALL, "pattern": False})], prof, "dresses", [], 1, cfg).action == "raise_detail"
    assert decide([att({**ALL, "length": False}, hem=0.5)], prof, "upper_body", [], 1, cfg).action == "fix_category"
    assert decide([att({**ALL, "bleed": False})], prof, "dresses", [], 1, cfg).action == "new_seeds"


def test_repairs_are_used_once_and_budget_is_respected(cfg, prof):
    used = ["colour_correct", "raise_detail", "new_seeds", "fix_category"]
    assert decide([att({**ALL, "pattern": False})], prof, "dresses", used, 1, cfg).action == "review"
    assert decide([att({**ALL, "pattern": False})], prof, "dresses", [], 3, cfg).action == "review"


def test_catalog_length_error_goes_to_a_human(cfg, catalog):
    p = catalog["SKU-105"]                                 # a dress listed as a top in the feed
    pr = profile_product(p)
    assert pr.category_source == "catalog"
    d = decide([att({**ALL, "length": False}, hem=0.5)], pr, "upper_body", [], 1, cfg)
    assert (d.action, d.reason) == ("review", "length_mismatch")


def test_agent_repairs_missing_category_end_to_end(cfg, gen, seg, model, catalog, tmp_path):
    agent = TryOnAgent(cfg, gen, seg, SimScene())
    res = agent.run(Job(catalog["SKU-102"], model, "pale linen backdrop"))
    assert res.decision.action == "accept"
    assert "fix_category" in res.used and res.calls >= 2
    steps = [t["step"] for t in res.trace]
    assert steps[:4] == ["preprocess", "generate", "qa", "decide"] and "fix_category" in steps
    assert res.final is not None
    d = save_result(res, tmp_path, job_key(Job(catalog["SKU-102"], model), cfg, gen.name))
    rec = json.loads((d / "result.json").read_text())
    assert rec["decision"]["action"] == "accept" and (d / "final.png").exists()


def test_feed_error_is_escalated_not_hidden(cfg, gen, seg, model, catalog):
    res = TryOnAgent(cfg, gen, seg).run(Job(catalog["SKU-105"], model))
    assert (res.decision.action, res.decision.reason) == ("review", "length_mismatch")


def test_model_without_consent_is_refused(cfg, gen, seg, model, catalog):
    nope = ModelPhoto("MX", model.image, consent=False)
    with pytest.raises(PermissionError):
        TryOnAgent(cfg, gen, seg).run(Job(catalog["SKU-100"], nope))
