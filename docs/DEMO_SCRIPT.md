# Demo script (for Johanna; about 8 minutes)

Simple sentences. Pause after each section. Show, then explain.

---

## 0. Before the call (5 min)

- `pytest -q` is green; `python scripts/run_demo.py` has run; `reports/demo_report.html` is open in a browser tab.
- The Colab notebook is open, with cells already run on a T4 (outputs visible).
- Optional: `HF_TOKEN` set and `python scripts/chat.py` ready in a terminal.
- Have the README open on GitHub.

## 1. The story (1 min)

> "This is a catalog try-on service. A fashion e-commerce client had thousands of new SKUs each season, and only flat-lay photos for most of them. On-model photos convert better, but a studio shoot per SKU is slow and expensive.
>
> I built the first version on client work in 2025, starting from a Leffa try-on prototype. That code and the GPU machines belong to the client, so I can't show them. This repository is a clean re-implementation with free open models only, and it includes what we learned in production."

## 2. The problem (1 min). Show the README defect table.

> "Try-on models work most of the time. But some outputs have defects a shopper notices: the colour drifts, a print turns to mush, a knee dress stops at the hip, fabric bleeds into the background, or the model's face changes.
>
> Shipping single shots ships those defects. Checking every image by hand doesn't scale. So I put an agent in between."

## 3. How it works (2 min). Show the mermaid diagram.

> "For each product and model, the agent profiles the garment, generates two candidates, and runs five checks. Each check measures one defect, so a failure tells us which repair to try.
>
> - Colour drift only: a Lab colour transfer inside the garment. No new generation, so it's almost free.
> - Hem too high and the category was guessed: re-run as a dress.
> - Pattern lost: more steps and guidance.
> - Artefact on the model: new seeds.
> - Everything else, or the budget is spent: a merchandiser decides.
>
> Two design choices I'd defend. First, the LLM never decides quality; rules and measurements do, so I can test and audit them. Second, the agent doesn't overrule the catalog. If the feed says 'top' and the garment is clearly a dress, a human fixes the feed."

## 4. Results (1.5 min). Open `reports/demo_report.html`.

> "Same 12 SKUs, same seeds, three variants. Single shot ships 75% defects. A QA gate stops the defects but sends half the catalog to review. The agent ships 92% good images, no defects, sends one job to review, and needs 1.27 generation calls per good image, cheaper than single shot per good image.
>
> The one review case is a feed error: a dress listed as a top. That's the right outcome."

Point at one row: product, model, first try with colour drift, final after `colour_correct`.

> "Honest note: this is the demo profile. A synthetic catalog and a simulator that produces the same defect types as real models. It proves the logic and the statistics. The real model runs in the Colab notebook."

## 5. Real models (1 min). Switch to Colab.

> "Same agent, real Leffa on a free T4, with Leffa's own example images. Here is the trace: generated, checks, decision. And here is the optional scene step: SDXL inpaints a studio background, then the model is composited back so the person can't change."

## 6. Calibration (0.5 min)

> "Thresholds aren't guesses. `calibrate.py` takes reviewer labels and picks the threshold whose false-accept rate stays under a target, with a Clopper–Pearson upper bound, per category. In the demo, ΔE 2.5 keeps false accepts under 20% at 95% confidence, but rejects 35% of good images. That's a business trade-off, and the agent makes it cheaper, because most false rejects only cost a colour correction."

## 7. Chat (optional, 1 min)

```
you> run SKU-102 on M1
you> why did it need two calls?
you> show the review queue
```

> "The assistant runs on a free Qwen model through Hugging Face, or a local Ollama model. It has eight tools, memory, and prompts in the `prompts/` folder. It explains traces and manages the review queue, but it can't accept an image by itself."

## 8. Close (15 s)

> "So: measure each defect on its own, fix the cheap ones automatically, and send the rest to a human, with a trace for every decision. Happy to go deeper on any part."

---

## Likely questions, short answers

**Why Leffa?**
Open weights, a DressCode checkpoint that covers upper, lower and dresses, and good garment detail. The generator sits behind one interface, so swapping it (CatVTON, IDM-VTON, FLUX Fill) is one class.

**Why not let the LLM judge images?**
VLM judges aren't calibrated per defect and they drift between versions. A wrong accept ships a bad product page. Measurements I can test, calibrate and explain. An LLM is fine for language: briefs, explanations, review summaries.

**How do you know the checks work?**
The simulator records every defect it injects. Tests assert that each check catches its defect and stays quiet on clean images. On real data I calibrate against merchandiser labels.

**What about colour on screens versus real fabric?**
The checks compare the try-on against the product photo, so both go through the same camera and colour pipeline. For true fabric colour you need a colour-checker in the flat-lay shoot and a profiled workflow; I'd add that before trusting absolute ΔE.

**Latency and cost?**
Profiles are cached. QA runs on CPU. The metric I watch is generation calls per good image (1.27 in the demo). At 10,000 jobs a week that's about 30 GPU-hours on A10G before batching.

**Why not fine-tune?**
Only when the checks show a systematic gap that conditioning and repairs can't close, for example one fabric family that keeps failing pattern checks. Then I fine-tune on gold pairs from that family, split by SKU and model, and accept the checkpoint only if no other family gets worse. A scene LoRA for the studio look is the cheap first step.

**Consent and privacy?**
Jobs without a consent flag on the model photo are refused before any generation. The scene step composites the original person back, so the model's body and face never come from the generator.

**What breaks it?**
Non-frontal or cropped model photos (length uses body height), skirts versus dresses without a catalog field, and very fine prints at low resolution. All are listed in the README.

**Why can't you run the real thing here?**
The production GPU machines belong to the client and are confidential. The notebook runs the same code on a free Colab GPU.
