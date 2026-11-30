import numpy as np

from tryon.preprocess import infer_category, infer_length, product_mask, profile_product
from tryon.synth import synthetic_product


def test_product_mask_separates_garment_from_background():
    p = synthetic_product("T1", "dresses", "midi", False)
    m = product_mask(p.image)
    assert 0.1 < m.mean() < 0.6
    assert not m[:5].any() and not m[-5:].any()      # border is background


def test_flat_lay_proportions_give_length_classes():
    """Aspect bands measured on the shapes: top ~0.68, knee dress ~1.24, midi ~1.54, maxi ~1.91."""
    for cat, length in [("upper_body", "hip"), ("dresses", "knee"), ("dresses", "midi"), ("dresses", "maxi")]:
        a = [profile_product(synthetic_product(f"A{cat}{length}{i}", cat, length, False)).aspect for i in range(10)]
        assert all(infer_length(None, x) == length for x in a), (cat, length, a)


def test_knee_dress_without_category_is_mistaken_for_a_top_but_length_is_right(catalog):
    p = catalog["SKU-102"]                       # feed row without category
    prof = profile_product(p)
    assert p.category is None and prof.category_source == "inferred"
    assert prof.category == "upper_body"          # the weak guess the agent must repair
    assert prof.length_class == "knee"            # read from the silhouette, not from the guess
    assert infer_category(2.0) == "dresses"


def test_catalog_values_win_over_inference(catalog):
    prof = profile_product(catalog["SKU-101"])
    assert prof.category_source == "catalog" and prof.category == "dresses"


def test_print_artwork_is_cropped_from_catalog_bbox(catalog):
    printed = [p for p in catalog.values() if p.has_print]
    assert printed
    prof = profile_product(printed[0])
    assert prof.has_print and prof.print_patch is not None and prof.print_patch.shape[0] > 10
    assert np.isfinite(prof.mean_lab).all()
