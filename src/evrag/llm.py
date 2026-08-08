"""The single place the LLM provider is named.

Query expansion, answer generation, and the Layer 2/3 judges all reach the
Gemini API through this module. Concentrating the SDK here is deliberate: the
provider's client construction, request shape, and response parsing were
previously spread across five files, which made changing it a grep rather than
an edit.

Two entry points:

* :func:`generate_text` — free-form prose, used for answer generation.
* :func:`generate_json` — a parsed ``dict``, used for query expansion and for
  every judge prompt in the evaluation layers.
"""

from __future__ import annotations

import json
import re

# "-latest" tracks Google's current Flash release. Pinned model ids are
# quota-allocated per model, and a project can hold zero quota for a given
# pin while the alias resolves to one it can call.
DEFAULT_MODEL = "gemini-flash-lite-latest"

# Some models still wrap JSON in a markdown fence even when asked not to.
_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)


def schema_rule(schema: dict) -> str:
    """Prompt fragment pinning the response shape.

    The JSON response type guarantees the output *parses*, not that it has the
    fields the caller reads. Stating the schema in the prompt keeps one
    definition of the shape per call site rather than a prose description that
    drifts from the dict the code actually indexes.
    """
    return "\n\nRespond with JSON matching this schema:\n" + json.dumps(schema, indent=2)


class LLMError(RuntimeError):
    """Raised when the provider returns nothing usable.

    Callers decide whether that is fatal or whether they fall back to an
    offline path; the pipeline is designed to stay runnable without an LLM.
    """


def _model(api_key: str, model: str, system: str | None):
    import google.generativeai as genai

    genai.configure(api_key=api_key)
    return genai.GenerativeModel(model, system_instruction=system)


def _usage(response, model: str) -> dict:
    """Best-effort token accounting; the metadata is absent on some responses."""
    meta = getattr(response, "usage_metadata", None)
    return {
        "model": model,
        "input_tokens": getattr(meta, "prompt_token_count", None),
        "output_tokens": getattr(meta, "candidates_token_count", None),
    }


def _finish_reason(response) -> str:
    candidates = getattr(response, "candidates", None) or []
    if not candidates:
        return ""
    reason = getattr(candidates[0], "finish_reason", None)
    # The SDK returns an enum; its name is the stable part.
    return getattr(reason, "name", str(reason or ""))


def _text_of(response) -> str:
    """Extract text, turning a non-answer into an explicit, named error.

    ``response.text`` raises when the candidate was blocked or came back with
    no parts, and the message does not say which. Unpacking it here means
    callers see one exception type carrying a usable reason.

    Truncation gets its own branch because it is the failure that lies. A
    response cut off at the token ceiling is still *syntactically* the start of
    a JSON object, so it surfaces downstream as "response was not JSON" and
    reads like a model that cannot follow instructions. It is really a budget
    that was too small.
    """
    if _finish_reason(response) == "MAX_TOKENS":
        raise LLMError(
            "response hit max_tokens and was truncated. Reasoning models spend "
            "part of this budget on thinking tokens before emitting any text, "
            "so raise max_tokens rather than shortening the prompt."
        )
    try:
        return response.text
    except Exception as exc:  # noqa: BLE001 - the SDK raises a bare ValueError
        feedback = getattr(response, "prompt_feedback", None)
        reason = getattr(feedback, "block_reason", None)
        raise LLMError(
            f"no text in response ({'blocked: ' + str(reason) if reason else exc})"
        ) from exc


def generate_text(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    system: str | None = None,
    max_tokens: int = 4000,
    temperature: float = 0.7,
) -> tuple[str, dict]:
    """Return ``(text, usage)`` for a single-turn prompt."""
    import google.generativeai as genai

    response = _model(api_key, model, system).generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
        ),
    )
    return _text_of(response), _usage(response, model)


def generate_json(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_MODEL,
    system: str | None = None,
    max_tokens: int = 4000,
    temperature: float = 0.0,
) -> tuple[dict, dict]:
    """Return ``(parsed_json, usage)``.

    Gemini's JSON response type does the real work; the fence strip is a cheap
    guard for models that ignore it. Temperature defaults to 0 because every
    caller wants a parseable structure, not variety.

    Raises :class:`LLMError` when nothing parseable comes back, so a judge that
    returned no verdicts cannot be silently read as a score of zero.
    """
    import google.generativeai as genai

    response = _model(api_key, model, system).generate_content(
        prompt,
        generation_config=genai.types.GenerationConfig(
            max_output_tokens=max_tokens,
            temperature=temperature,
            response_mime_type="application/json",
        ),
    )
    text = _text_of(response)
    usage = _usage(response, model)

    try:
        return json.loads(text), usage
    except json.JSONDecodeError:
        pass

    fenced = _FENCE.search(text)
    if fenced:
        try:
            return json.loads(fenced.group(1)), usage
        except json.JSONDecodeError:
            pass

    raise LLMError(f"response was not JSON: {text[:200]!r}")
