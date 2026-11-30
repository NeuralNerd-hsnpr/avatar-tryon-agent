"""Operator chat: a LangChain tool-calling agent with memory, plus two small LLM helpers.

Free LLMs only:
  provider="hf"      Hugging Face Inference Providers, free token (default Qwen2.5-7B-Instruct)
  provider="ollama"  a local model (pip install langchain-ollama; ollama pull qwen2.5:7b)
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

from .session import Session
from .tools import make_tools

PROMPTS = Path(__file__).resolve().parents[3] / "prompts"


def load_prompt(name: str) -> str:
    return (PROMPTS / name).read_text(encoding="utf-8")


def get_chat_model(provider: str = "hf", model: str | None = None, temperature: float = 0.1):
    if provider == "hf":
        from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint

        llm = HuggingFaceEndpoint(repo_id=model or "Qwen/Qwen2.5-7B-Instruct", task="text-generation",
                                  max_new_tokens=700, temperature=temperature,
                                  huggingfacehub_api_token=os.environ.get("HF_TOKEN"))
        return ChatHuggingFace(llm=llm)
    if provider == "ollama":
        from langchain.chat_models import init_chat_model

        return init_chat_model(f"ollama:{model or 'qwen2.5:7b'}", temperature=temperature)
    raise ValueError(f"unknown provider {provider!r}")


def build_agent(session: Session, llm):
    return create_agent(llm, make_tools(session), system_prompt=load_prompt("system.md"), checkpointer=InMemorySaver())


def chat(agent, message: str, thread_id: str = "ops") -> str:
    out = agent.invoke({"messages": [{"role": "user", "content": message}]},
                       config={"configurable": {"thread_id": thread_id}})
    return out["messages"][-1].content


BANNED = re.compile(r"\b(person|woman|man|girl|boy|model|people|face|celebrity)\b", re.I)


DEFAULT_SCENE = "clean light-grey studio backdrop, soft even light"


def brief_to_scene(llm, brief: str, default: str = DEFAULT_SCENE) -> dict[str, str]:
    """Campaign brief -> background prompt for scene inpainting. Validated: short, and it must not ask for people
    (the model and garment pixels are composited back unchanged; a scene prompt only describes the place)."""
    try:
        text = llm.invoke(load_prompt("scene_brief.md").format(brief=brief)).content
        m = re.search(r"\{.*\}", text, re.S)
        scene = str(json.loads(m.group(0)).get("scene", "")).strip() if m else ""
        if not scene or len(scene.split()) > 30 or BANNED.search(scene):
            return {"scene": default, "source": "fallback"}
        return {"scene": scene, "source": "llm"}
    except Exception:          # network, rate limit, bad JSON: never block a job on the LLM
        return {"scene": default, "source": "fallback"}


def review_summary(llm, job_json: dict[str, Any], thresholds: dict[str, Any]) -> str:
    return llm.invoke(load_prompt("review_summary.md").format(
        job_json=json.dumps(job_json, default=str)[:6000], thresholds_json=json.dumps(thresholds))).content
