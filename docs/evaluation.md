# Evaluation

Three questions, three tools.

## 1. Does each check catch its defect, and stay quiet otherwise?

The simulator records the defects it injects (`SimulatedTryOn.last`). `tests/test_checks_repairs.py` asserts against that ground truth:

| Check | Test |
|---|---|
| bleed | every injected bleed fails the check; no clean image fails it |
| preservation | every injected face artefact fails it |
| print | every blurred print scores below every sharp print, across different artworks |
| length | a knee dress run as a top fails; the same dress run as a dress passes |
| colour | after `colour_correct`, ΔE always drops and failing images can pass |

Two lessons that shaped the checks:

- **Absolute print correlation is not comparable across artworks.** The check locates the print with multi-scale NCC, then scores the *detail kept* (Laplacian variance ratio against the artwork at the same scale). That separates blurred from sharp across products; raw NCC did not.
- **Colour must be measured where colour is.** Mean Lab over the garment tracked perceived drift best (correlation 0.75 vs 0.39 for a nearest-palette median). Pattern cropping still adds about 2 ΔE of measurement noise, which is why calibration matters.

## 2. Is the agent better than the alternatives?

`evaluate.run_variants` runs the same SKUs with the same seeds through three variants: single shot, QA gate without repairs, and the full agent. The metrics are the ones a merchandising lead cares about: good images shipped, defects shipped, review rate and generation calls per good image. `paired_diff` gives the paired difference per SKU with a bootstrap CI over SKUs, because images of the same SKU are not independent.

## 3. Where should each threshold be?

`calibration.threshold_table` takes check scores and reviewer verdicts and reports, per candidate threshold, the false-accept rate with its **Clopper–Pearson 95% upper bound** and the false-reject rate. `pick_threshold` takes the largest threshold whose upper bound is under the target. `by_stratum` repeats this per garment category (or fabric, or model), because one global threshold can hide a bad group.

Rules for real labels:

- Reviewers see the product photo next to the try-on image and answer one question per check ("Is the colour the same?").
- Two reviewers per image on a 10% overlap sample, to measure agreement; disagreements are settled by a lead.
- Calibration and test sets are split **by SKU and by model**, so no garment or person is in both.
- With 0 false accepts in 60 defects, the 95% upper bound is still ~6%. Small groups need more labels before their bound means anything.
