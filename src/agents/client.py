"""
Shared Gemini JSON client for Market Insight v3.0 multi-agent committee.
Ported from CourtVision's battle-tested GEMINI_MODEL_CHAIN with retry backoff,
explicit stderr error logging (never silent fallback), and strict JSON parsing.
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parents[2] / ".env")
except Exception:
    pass

REPO_ENV = Path(__file__).resolve().parents[2] / ".env"

GEMINI_MODEL_CHAIN = [
    {"model": "gemini-3.5-flash-lite", "timeout_ms": 15000, "attempts": 3, "initial_delay": 1.0, "thinking_level": None},
    {"model": "gemini-3.1-flash-lite", "timeout_ms": 15000, "attempts": 2, "initial_delay": 1.0, "thinking_level": None},
    {"model": "gemini-3.8-flash", "timeout_ms": 20000, "attempts": 1, "initial_delay": None, "thinking_level": "LOW"},
]


def _get_api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return key
    # Respect explicit empty override (e.g., GEMINI_API_KEY="" in tests)
    if "GEMINI_API_KEY" in os.environ:
        return ""
    if REPO_ENV.exists():
        for line in REPO_ENV.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line.startswith("GEMINI_API_KEY="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    return ""


def _parse_json_response(raw_text: str) -> Any:
    text = (raw_text or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)


def call_gemini_json(
    prompt: str,
    max_output_tokens: int = 512,
    temperature: float = 0.15,
    role: str = "agent",
    response_schema: Any = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Calls GEMINI_MODEL_CHAIN expecting a strict JSON object response.
    Returns (parsed_dict_or_None, meta_dict). Logs every failure explicitly to stderr.
    """
    api_key = _get_api_key()
    meta: Dict[str, Any] = {
        "role": role,
        "model_used": "deterministic_fallback",
        "latency_ms": 0,
        "prompt_tokens": 0,
        "output_tokens": 0,
        "errors": [],
    }

    if not api_key:
        msg = f"[Agent:{role}] GEMINI_API_KEY not set — using deterministic fallback."
        meta["errors"].append("GEMINI_API_KEY not set")
        print(msg, file=sys.stderr)
        return None, meta

    try:
        from google import genai
        from google.genai import types
    except Exception as exc:
        err = f"google-genai import error: {type(exc).__name__}: {exc}"
        meta["errors"].append(err)
        print(f"[Agent:{role}] {err}", file=sys.stderr)
        return None, meta

    for entry in GEMINI_MODEL_CHAIN:
        model_name = entry["model"]
        t0 = time.time()
        try:
            retry_kwargs: Dict[str, Any] = {"attempts": entry["attempts"]}
            if entry.get("initial_delay") is not None:
                retry_kwargs["initial_delay"] = entry["initial_delay"]

            http_options = types.HttpOptions(
                timeout=entry["timeout_ms"],
                retry_options=types.HttpRetryOptions(**retry_kwargs),
            )
            client = genai.Client(api_key=api_key, http_options=http_options)

            cfg_kwargs: Dict[str, Any] = {
                "response_mime_type": "application/json",
                "temperature": temperature,
                "max_output_tokens": max_output_tokens,
            }
            if response_schema is not None:
                cfg_kwargs["response_schema"] = response_schema
            if entry.get("thinking_level"):
                cfg_kwargs["thinking_config"] = types.ThinkingConfig(
                    thinking_level=entry["thinking_level"]
                )

            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=types.GenerateContentConfig(**cfg_kwargs),
            )

            parsed = _parse_json_response(response.text)
            if not isinstance(parsed, dict):
                raise ValueError(f"Expected JSON object, got {type(parsed).__name__}")

            usage = getattr(response, "usage_metadata", None)
            meta["model_used"] = model_name
            meta["latency_ms"] = int(round((time.time() - t0) * 1000))
            meta["prompt_tokens"] = int(getattr(usage, "prompt_token_count", 0) or 0)
            meta["output_tokens"] = int(getattr(usage, "candidates_token_count", 0) or 0)
            return parsed, meta
        except Exception as exc:
            elapsed = int(round((time.time() - t0) * 1000))
            err_msg = f"{model_name} ({elapsed}ms): {type(exc).__name__}: {exc}"
            meta["errors"].append(err_msg)
            print(f"[Agent:{role}] Model failed — {err_msg}", file=sys.stderr)

    print(f"[Agent:{role}] All models failed — falling back to deterministic logic.", file=sys.stderr)
    return None, meta
