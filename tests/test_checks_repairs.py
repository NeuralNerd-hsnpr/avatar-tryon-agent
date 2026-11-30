"""Every check must catch the defect it is named after, and stay quiet on clean images.

The simulator records which defects it injected (`gen.last`), so each check is tested against ground truth.
"""

from tryon.preprocess import profile_model, profile_product
from tryon.qa.checks import run_checks
from tryon.qa.repairs import colour_correct


def _runs(gen, model, prods, seg, cfg, seeds=range(1, 25), steps=30):
    mp = profile_model(model, seg)
    for p in prods:
        pr = profile_product(p)
        cat = p.meta["true_category"]
        for sd in seeds:
            img = gen.tryon(model, p, cat, sd, steps, 2.5)
            yield p, pr, img, dict(gen.last), run_checks(img, model.image, pr, mp, seg, cfg)


def test_bleed_and_face_artefacts_are_caught(gen, model, catalog, seg, cfg):
    hits = {"bleed": [0, 0], "face": [0, 0]}
    for _, _, _, last, c in _runs(gen, model, list(catalog.values())[:6], seg, cfg):
        if last["bleed"]:
            hits["bleed"][0] += 1
            hits["bleed"][1] += not c.passes["bleed"]
        else:
            assert c.passes["bleed"], "false bleed on a clean image"
        if last["face_artefact"]:
            hits["face"][0] += 1
            hits["face"][1] += not c.passes["preservation"]
    assert hits["bleed"][0] and hits["bleed"][1] == hits["bleed"][0]
    assert hits["face"][1] == hits["face"][0]


def test_lost_print_is_caught_and_sharp_print_passes(gen, model, catalog, seg, cfg):
    printed = [p for p in catalog.values() if p.has_print and p.meta["true_category"] != "lower_body"]
    blurred, sharp = [], []
    for _, _, _, last, c in _runs(gen, model, printed, seg, cfg, seeds=range(1, 13)):
        (blurred if last["blur_sigma"] > 2 else sharp).append(c.print_match)
    assert blurred and sharp
    assert max(blurred) < min(sharp)


def test_wrong_category_cuts_the_hem(gen, model, catalog, seg, cfg):
    p = catalog["SKU-102"]                     # knee dress, inferred as a top
    pr = profile_product(p)
    mp = profile_model(model, seg)
    as_top = run_checks(gen.tryon(model, p, "upper_body", 1, 30, 2.5), model.image, pr, mp, seg, cfg)
    as_dress = run_checks(gen.tryon(model, p, "dresses", 1, 30, 2.5), model.image, pr, mp, seg, cfg)
    assert not as_top.passes["length"] and as_top.hem_pos < 0.6
    assert as_dress.passes["length"]


def test_colour_correct_removes_drift(gen, model, catalog, seg, cfg):
    mp = profile_model(model, seg)
    fixed = 0
    for p, pr, img, _last, c in _runs(gen, model, list(catalog.values())[:8], seg, cfg, seeds=range(1, 9)):
        if not c.passes["colour"]:
            out = colour_correct(img, seg.garment(img), p.image, pr.mask)
            c2 = run_checks(out, model.image, pr, mp, seg, cfg)
            assert c2.colour_de < c.colour_de
            fixed += c2.passes["colour"]
    assert fixed > 0
