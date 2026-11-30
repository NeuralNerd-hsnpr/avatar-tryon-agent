# avatar-tryon-agent

**Catalog try-on with a QA agent.** Upload flat-lay product photos and the agent dresses them onto your consented in-house models. Every garment is checked for colour, pattern and print, length, bleed and changes to the model. It fixes what it can and sends the rest to a merchandiser, so no image reaches the shop unchecked.

![catalog demo](docs/img/catalog_demo.png)
*Columns: product flat-lay · model · first try · final. Demo profile (synthetic catalog, CPU simulator); see [Profiles](#profiles).*

---

## Why this exists

On-model photos sell better than flat-lays, but a studio shoot per SKU is slow and expensive. Virtual try-on models (here, [Leffa](https://github.com/franciszzj/Leffa)) can dress a model in a product photo in seconds. In practice, though, a share of their outputs have defects a shopper would notice:

| Defect | What it looks like | Why it matters |
|---|---|---|
| Colour drift | the navy dress comes out royal blue | returns ("not as pictured") |
| Lost pattern or print | stripes blur, a logo turns to mush | the product looks cheap or wrong |
| Wrong length | a knee dress stops at the hip | wrong garment shown |
| Bleed | fabric painted onto the background | obvious artefact |
| Model altered | the model's face or skin changes | consent and brand risk |

Shipping single shots means shipping those defects. Checking every image by hand doesn't scale. This repo puts an agent in between: **measure each defect type on its own, apply the repair that fits it, and escalate what can't be fixed.**

I built the first version of this on client work in 2025: on-model imagery for a European fashion e-commerce client, starting from a Leffa try-on prototype. That code and the GPU machines it ran on belong to the client. **This repository is a clean, public re-implementation** with free open models only, a CPU profile so anyone can run it, and the lessons from production built in.

---

## How it works

```mermaid
flowchart LR
  subgraph Agent["Per job (product × model): LangGraph state machine"]
    P[Preprocess<br/>garment mask · category & length<br/>colour · texture · print crop] --> G[Generate<br/>Leffa try-on · N seeds]
    G --> Q[Garment QA<br/>colour · pattern/print · length<br/>preservation · bleed]
    Q --> D{Repair policy<br/>explicit rules}
    D -- all checks pass --> S[Optional scene<br/>SDXL inpaint background<br/>model composited back] --> OK[Accept + full trace]
    D -- colour drift only --> CC[colour_correct<br/>Lab transfer, no regen] --> Q
    D -- hem too high, category guessed --> FC[fix_category<br/>re-run as dress] --> G
    D -- pattern / print lost --> RD[raise_detail<br/>more steps, guidance] --> G
    D -- artefact on model --> NS[new_seeds] --> G
    D -- feed error · budget spent --> HR[Human review queue]
  end
  CHAT[LangChain catalog assistant<br/>prompts/ · tools · memory] -. run / explain / review / export .-> Agent
```

- **Every check measures one defect**, so a failure says which repair to try. No whole-image "looks good" score decides anything.
- **Repairs are targeted and cheap first.** Colour drift is fixed by a Lab colour transfer inside the garment, with no new generation. Only pattern loss, a wrong category or an artefact cost another call. Each repair is used at most once, and there are at most 3 generation calls per job.
- **Feed errors are escalated, not hidden.** When the catalog *says* "top" but the hem lands too high for the garment's proportions, the agent doesn't overrule the catalog. A merchandiser gets it.
- **The LLM never decides quality.** The chat assistant runs jobs, explains traces, manages the review queue and writes scene prompts. Acceptance comes from the rules engine and the checks.

| Module | What it does |
|---|---|
| [`preprocess.py`](src/tryon/preprocess.py) | Flat-lay garment mask, category and length from silhouette proportions when the feed is missing them, mean Lab colour, LBP texture, print crop; cached per image |
| [`qa/checks.py`](src/tryon/qa/checks.py) | CIEDE2000 colour; LBP pattern; print located by multi-scale NCC and scored by detail kept; hem position vs length class; face SSIM and change outside the body; bleed beyond a drape-aware body envelope |
| [`qa/repairs.py`](src/tryon/qa/repairs.py) | Reinhard colour transfer in Lab, garment-only, feathered |
| [`agent/policy.py`](src/tryon/agent/policy.py) · [`agent/graph.py`](src/tryon/agent/graph.py) | Repair rules; the LangGraph state machine, trace per step, persistence with idempotent job keys |
| [`agent/chat.py`](src/tryon/agent/chat.py) · [`agent/tools.py`](src/tryon/agent/tools.py) · [`prompts/`](prompts) | LangChain catalog assistant (free HF or Ollama LLM) with 8 tools, memory, scene-prompt helper with validation |
| [`generators.py`](src/tryon/generators.py) | Leffa try-on (DressCode checkpoint), SDXL scene inpainting with compositing, and the CPU simulator |
| [`evaluate.py`](src/tryon/evaluate.py) · [`calibration.py`](src/tryon/calibration.py) | Variant comparison paired by SKU with bootstrap CIs; threshold calibration against reviewer labels with Clopper–Pearson bounds, per group |

---

## Results (demo profile, 12 SKUs, same seeds for every variant)

`python scripts/run_demo.py`

| Variant | Good images shipped | Defects shipped | To human review | Generation calls per good image |
|---|---|---|---|---|
| Single shot (no checks) | 25% | **75%** | 0% | 4.0 |
| QA gate (2 seeds, no repairs) | 50% | 0% | 50% | 2.0 |
| **Agent (QA + repairs)** | **92%** | **0%** | **8%** | **1.27** |

Agent minus single shot, good images shipped: **+0.67** (95% CI +0.42 to +0.92, bootstrap over SKUs). Repairs used: `colour_correct` ×4, `fix_category` ×2. The one job sent to review is a catalog feed error: a dress listed as a top.

**Calibrating the colour check** (`python scripts/calibrate.py --demo`, 320 labelled images): at ΔE 2.5 the false-accept rate has a 95% upper bound under 20%, but 35% of good images are rejected. In the agent, most of those false rejects cost only a `colour_correct`, not a new generation. Small groups (64 tops) have wide bounds and need more labels. This is the trade-off a merchandising lead signs off on.

> Demo numbers come from a synthetic catalog and a try-on simulator that produces the same defect types as real models. They show the agent, checks and statistics working end to end; they are not claims about Leffa's quality. Real runs: [`notebooks/colab_tryon.ipynb`](notebooks/colab_tryon.ipynb).

---

## Quick start

```bash
pip install -e ".[dev]"
pytest -q                          # 21 tests, CPU, no downloads, ~20 s
python scripts/run_demo.py         # -> reports/demo_report.html
python scripts/calibrate.py --demo
```

**Real models on a free GPU:** open [`notebooks/colab_tryon.ipynb`](notebooks/colab_tryon.ipynb) in Colab (T4). It uses the example images that ship with the Leffa checkpoints.

**Your own catalog** (GPU): see [`data/README.md`](data/README.md) for the CSV format, then

```bash
python scripts/run_catalog.py --catalog data/catalog.csv --models data/models.csv --model-id M1 \
    --scene "pale linen studio backdrop, soft light"
```

**Talk to it** (free Hugging Face token, or a local Ollama model):

```bash
export HF_TOKEN=hf_...                       # huggingface.co/settings/tokens
python scripts/chat.py
# you> what's in the catalog?
# you> run SKU-102 on M1            -> accepted after fix_category + colour_correct
# you> why did it need two calls?
# you> run everything on M2, then show the review queue
```

### Profiles

| | `demo` | `real` |
|---|---|---|
| Try-on | `SimulatedTryOn` (CPU) | Leffa DressCode (GPU, ~10 GB) |
| Segmentation | `SimSegmenter` | SegFormer clothes (CPU or GPU) |
| Scene | `SimScene` | SDXL inpainting |
| Catalog | synthetic, with realistic feed gaps and errors | `data/catalog.csv` |
| Config | `configs/demo.yaml` (calibrated on the demo) | `configs/default.yaml` (calibrate before production) |

### Free models only

| Role | Model | Licence |
|---|---|---|
| Try-on | `franciszzj/Leffa` (DressCode) | see the Leffa repository; research use |
| Scene | `diffusers/stable-diffusion-xl-1.0-inpainting-0.1` | CreativeML OpenRAIL++-M |
| Segmentation | `mattmdjaga/segformer_b2_clothes` | MIT |
| Chat LLM | `Qwen/Qwen2.5-7B-Instruct` (HF Inference) or any Ollama model | Apache-2.0 |
| Scene LoRA (optional) | trained on SDXL base, [`scripts/train_scene_lora.sh`](scripts/train_scene_lora.sh) | |

---

## Skills this project exercises

| Area | Where |
|---|---|
| Diffusion models for synthesis and editing | Leffa try-on, SDXL inpainting for scenes, compositing that keeps model pixels untouched ([`generators.py`](src/tryon/generators.py)) |
| Photorealistic avatars and garment fidelity | Garment QA for colour, pattern, print, length and bleed; preservation checks on the model ([`qa/checks.py`](src/tryon/qa/checks.py)) |
| Computer vision and graphics: geometry, colour science, light | CIEDE2000 and Lab colour transfer; LBP texture; anisotropic multi-scale NCC; Laplacian detail ratio; hem position in body-height units; drape-aware convex-hull envelope |
| Agentic systems: tools, state, feedback loops, human oversight | LangGraph state machine with repair loops; LangChain assistant with tools and memory; review queue and verdicts; consent check before any job |
| Conditioning, adaptation, fine-tuning | Category-conditioned try-on masks, steps and guidance as repair levers; SDXL LoRA recipe for a brand studio look ([`docs/data.md`](docs/data.md)) |
| Image-data strategy | Catalog schema, feed gaps, consent, splits by SKU and model, leakage checks, label guidelines ([`docs/data.md`](docs/data.md)) |
| Evaluation frameworks | Paired variant comparison with bootstrap CIs; threshold calibration with Clopper–Pearson bounds per group; checks tested against injected defects ([`docs/evaluation.md`](docs/evaluation.md)) |
| Software and ML engineering | Typed modules, 21 tests, CI, run manifests with config hash and git SHA, idempotent job keys, per-image caches |
| Quality, latency and cost judgement | Cheapest repair first; calls per good image as a first-class metric; scale and cost notes in [`docs/architecture.md`](docs/architecture.md) |

## Known limitations

- Default thresholds in `configs/default.yaml` are starting points. Run `scripts/calibrate.py` on merchandiser labels before production.
- Length uses hem position relative to body height, which assumes a front-facing, full-body model photo.
- Category inference from the silhouette can't separate skirts from dresses; those need the catalog field.
- The Leffa wrapper follows the current Leffa repository; if its API changes, `LeffaTryOn` is the one place to update.

MIT licence · Johanna Randvere
