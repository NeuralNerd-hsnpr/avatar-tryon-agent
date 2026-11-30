# Data strategy and fine-tuning

## Catalog data

The input is a product feed (`data/catalog.csv`) and a model roster (`data/models.csv`); see `data/README.md`. Real feeds are messy, and the agent is built for that:

| Feed problem | How it is handled |
|---|---|
| category missing | inferred from the flat-lay silhouette; if the guess is wrong, the length check fails and `fix_category` repairs it |
| length missing | read from the silhouette proportions, independently of the category guess, so a wrong guess can be detected |
| category wrong in the feed | **not** overruled: the length check fails and the job goes to a merchandiser |
| print not flagged | no print check (a print bounding box is needed to know what must survive) |
| model without consent | the job is refused before any generation |

## Datasets we keep

| Set | Content | Use |
|---|---|---|
| QA labels | try-on images + reviewer verdict per check | calibrate thresholds (`scripts/calibrate.py`) |
| Gold pairs | product flat-lay + real studio photo of the same SKU on a model | measure fidelity against ground truth; candidate training data |
| Studio plates | the brand's empty backgrounds, no people | scene LoRA |

Rules for all three:

- **Provenance:** source, licence, consent and date per image; dataset version = hash of the file list.
- **Splits by SKU and by model**, never by image, so no garment or person is in both train and test.
- **Leakage checks:** perceptual-hash near-duplicate search across splits (the same SKU often comes back in new colourways).
- **Coverage matrix:** category × fabric (solid, stripe, check, print, sheen) × colour family × model. Gaps are listed, not hidden.
- **Label guidelines:** one question per check, with example images at the threshold.

## Fine-tuning: when and how

Fine-tune only after the checks show a systematic gap that conditioning and repairs can't close.

- **Scene look → SDXL LoRA** (cheap, safe): 30–80 of the brand's studio plates, rank 16, ~1,500 steps. `scripts/train_scene_lora.sh` uses the official diffusers example. Judged by preservation (the model must come back unchanged) and reviewer preference.
- **Garment fidelity → try-on fine-tune** (expensive): if a fabric family keeps failing pattern or colour checks, fine-tune Leffa on gold pairs from that family. Hold out SKUs and models, and accept the new checkpoint only if the failing family improves and no other family gets worse on the same checks.
