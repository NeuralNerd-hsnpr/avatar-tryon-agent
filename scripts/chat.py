"""Talk to the catalog agent.

    export HF_TOKEN=hf_...          # free token: huggingface.co/settings/tokens
    python scripts/chat.py                       # demo profile, CPU
    python scripts/chat.py --provider ollama     # local model, no token

Try:  "what's in the catalog?"  ->  "run SKU-102 on M1"  ->  "why did it need two calls?"
      "run everything on M2"  ->  "show the review queue"  ->  "approve SKU-105@M2, the hem is fine"
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
warnings.filterwarnings("ignore", category=UserWarning)

from tryon.agent.chat import build_agent, chat, get_chat_model  # noqa: E402
from tryon.agent.session import Session  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=["demo", "real"], default="demo")
    ap.add_argument("--provider", choices=["hf", "ollama"], default="hf")
    ap.add_argument("--model", default=None)
    ap.add_argument("--catalog", default=None)
    ap.add_argument("--models", default=None)
    a = ap.parse_args()
    s = Session(profile=a.profile, catalog_csv=a.catalog, models_csv=a.models)
    agent = build_agent(s, get_chat_model(a.provider, a.model))
    print(f"{len(s.products)} products, models {sorted(s.models)}. Empty line to quit.")
    while (msg := input("you> ").strip()):
        print("agent>", chat(agent, msg))


if __name__ == "__main__":
    main()
