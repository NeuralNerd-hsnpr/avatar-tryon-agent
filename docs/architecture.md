# Architecture

## Job lifecycle

A **job** is one product on one model, with an optional scene. One generation call produces `candidates` images (one per seed). A job gets at most `max_calls` calls (3 by default).

| Node | Does | Cost |
|---|---|---|
| `preprocess` | refuses models without consent; profiles the product (mask, category, length, colour, texture, print crop) and the model (person, face, body extent); both cached by image hash | CPU, once per image |
| `generate` | Leffa try-on with the current category, steps and guidance, N seeds | GPU, one call |
| `qa` | the five checks on each new candidate | CPU or GPU segmentation |
| `decide` | rules in `agent/policy.py`; picks the best candidate and the next action | none |
| `colour_correct` | Lab colour transfer on the best candidate, then back to `qa` | CPU, no generation |
| `fix_category` · `raise_detail` · `new_seeds` | change the parameters, then back to `generate` | one call each |
| `finish` | optional scene (SDXL inpaint, model composited back, rejected if the person changed), or hand-off to review | GPU if there is a scene |

Each node appends to a trace. `save_result` writes every attempt (PNG, parameters, repairs so far, check scores), the final image, the decision and the trace under an **idempotent job key**: a hash of the product image, the model image, the config hash, the generator and the scene. A retried job after a timeout lands on the same key.

## Why rules, not an LLM, decide

The repair a defect needs is known in advance, and a wrong accept ships a bad product page. Rules are cheap, testable (`tests/test_policy_agent.py`) and auditable from the trace. The LLM adds value where language is the interface: talking to merchandisers, explaining a trace, turning a campaign brief into a scene prompt (validated: short, no people, safe fallback).

## Service shape for production

```
upload / feed sync ─► job queue (idempotency key) ─► GPU workers: Leffa (+ SDXL scenes)
                                                   └► QA workers: segmentation + checks (CPU / small GPU)
policy engine ─► accepted: PIM / DAM upload with trace     review: merchandiser queue (approve / reject)
cross-cutting: run manifests · model and config versions · cost per good image · drift alarms on check scores
```

- **Fail closed:** if segmentation or a check errors out, the job goes to review, never to accept.
- **Drift alarms:** weekly distributions of colour ΔE, pattern χ² and review rate per category; a jump means the model, the feed or the lighting changed.
- **Recalibration:** every 4–6 weeks, or after a model change, on a fresh sample of merchandiser verdicts (`scripts/calibrate.py`).

## Scale and cost

At 5,000 SKUs a week on 2 models: 10,000 jobs. With 2 candidates per call and the demo's 1.27 calls per good image, about 2.5 generations per good image, so ~25,000 Leffa generations a week. At 30 steps that's about 4–5 s on an A10G, roughly 30 GPU-hours a week before batching. The levers, in order: cache the profiles (done), drop to 1 candidate for categories with a high first-pass yield, use fewer steps on the first call, and run QA on CPU workers so the GPU only generates.
