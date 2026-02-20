"""
llm.py — LLM Interface Module
Handles all direct calls to the LLM (GPT-4.1 via TCS GenAI Lab)
"""

import os
import json
import httpx
import strings
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()


def _get_llm() -> ChatOpenAI:
    """Initialize and return the LLM client."""
    base_url = os.getenv("API_ENDPOINT")
    api_key  = os.getenv("API_KEY")
    model    = os.getenv("LLM_MODEL")

    http_client = httpx.Client(verify=False)

    return ChatOpenAI(
        base_url=base_url,
        model=model,
        api_key=api_key,
        http_client=http_client,
        temperature=0.2
    )


def llm_call(user_prompt: str, system_prompt: str = None) -> str:
    """
    Make a single LLM call with optional custom system prompt.
    Falls back to the default analyst system prompt.
    """
    llm = _get_llm()
    sys_content = system_prompt if system_prompt else strings.LLM_SYSTEM_PROMPT
    messages = [
        SystemMessage(content=sys_content),
        HumanMessage(content=user_prompt)
    ]
    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as e:
        print(f"[LLM ERROR] {e}")
        return f"LLM call failed: {e}"


def llm_call_json(user_prompt: str, system_prompt: str = None) -> dict:
    """
    Make an LLM call and parse response as JSON.
    Returns a dict or raises ValueError on parse failure.
    """
    raw = llm_call(user_prompt, system_prompt)
    # Strip markdown code fences if present
    clean = raw.strip()
    if clean.startswith("```"):
        clean = clean.split("```")[1]
        if clean.startswith("json"):
            clean = clean[4:]
    clean = clean.strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError as e:
        raise ValueError(f"Failed to parse LLM JSON response: {e}\nRaw: {raw}")


# ── Standalone test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    sample_review = "This product is absolutely amazing! The battery life is great but the charging cable broke after 2 weeks."
    prompt = strings.SENTIMENT_ANALYSIS_PROMPT.format(review=sample_review)
    result = llm_call_json(prompt)
    print(json.dumps(result, indent=2))
