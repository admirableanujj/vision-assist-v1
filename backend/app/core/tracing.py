"""LangSmith tracing helpers. No-op unless LANGSMITH_TRACING=true."""
from langsmith import traceable

_SKIP = {"self", "db", "audio_buffer"}


def _clean_inputs(inputs: dict) -> dict:
    out = {k: v for k, v in inputs.items() if k not in _SKIP}
    if "audio_buffer" in inputs:
        buf = inputs["audio_buffer"]
        out["audio_bytes"] = len(buf) if buf is not None else 0
    return out


def trace(name: str, run_type: str = "chain"):
    """@trace("step_name", "llm"|"tool"|"chain") on any function or method."""
    return traceable(name=name, run_type=run_type, process_inputs=_clean_inputs)