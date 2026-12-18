"""Model-facing JSON Schemas for structured (guided) decoding, keyed by response schema name.

``schemas/v1/map-v1.json`` documents the submission file, including optional legacy fields.
The CLI binds a lease separately and mints the evidence references after validation.
:data:`MAP_V1_RESPONSE` describes the JSON template the
map prompt spells out, using only guided-decoding friendly keywords (no ``$ref``,
``if``/``then`` or ``pattern``) and leaving extra keys open, so a backend that enforces it
can never turn a valid answer into a decoding failure.
"""

from __future__ import annotations

import json
from typing import Any

_STR: dict[str, Any] = {"type": "string"}
_STATE = ["MAPPED_SIGNAL", "MAPPED_NO_SIGNAL"]
_KINDS = ["knowledge_doc", "skill", "workflow", "hook", "rule", "preference",
          "prompt_template", "memory_map", "config_patch"]
_OUTCOMES = ["resolved", "partial", "abandoned", "unknown"]
_CORRECTIONS = ["FALSE_DONE", "WRONG_ENV_ASSUMPTION", "MISREAD_INTENT", "SCOPE_CREEP",
                "STYLE_VIOLATION", "RULE_VIOLATION", "TOOL_MISUSE", "HALLUCINATED_API"]

MAP_V1_RESPONSE: dict[str, Any] = {
    "type": "object",
    "required": ["schema", "dispositions"],
    "properties": {
        "schema": {"type": "string", "enum": ["map.v1"]},
        "dispositions": {
            "type": "array",
            "items": {
                "type": "object",
                "required": ["unit", "state", "knowledge_verdict", "tail_receipt", "episodes"],
                "properties": {
                    "unit": _STR,
                    "state": {"type": "string", "enum": _STATE},
                    "knowledge_verdict": {"type": "string", "enum": ["SIGNAL", "NO_SIGNAL"]},
                    "tail_receipt": {
                        "type": "object",
                        "required": ["turn", "first_words"],
                        "properties": {"turn": {"type": "integer"}, "first_words": _STR},
                    },
                    "gist_terms": {"type": "array", "items": _STR},
                    "candidates": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["kind", "claim", "quote", "anchors"],
                            "properties": {
                                "kind": {"type": "string", "enum": _KINDS},
                                "claim": _STR, "rationale": _STR, "quote": _STR,
                                "quote_turn": {"type": "integer"},
                                "anchors": {"type": "array", "items": _STR},
                                "task_class": _STR,
                                "recommended_lane": {
                                    "type": "string", "enum": ["cloud", "local_only", "private"]},
                                "bucket": _STR,
                                "correction": {"type": "string", "enum": _CORRECTIONS},
                            },
                        },
                    },
                    "episodes": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "required": ["turn_start", "turn_end", "intent", "outcome"],
                            "properties": {
                                "turn_start": {"type": "integer"},
                                "turn_end": {"type": "integer"},
                                "intent": _STR, "gist": _STR, "bucket": _STR,
                                "outcome": {"type": "string", "enum": _OUTCOMES},
                                "task_class": _STR,
                                "corrections": {"type": "array", "items": _STR},
                            },
                        },
                    },
                },
            },
        },
    },
}

RESPONSE_SCHEMAS: dict[str, dict[str, Any]] = {"map.v1": MAP_V1_RESPONSE}


def response_schema_for(response_schema: str) -> dict[str, Any] | None:
    """A JSON Schema object for ``response_schema``: a registered name or inline JSON."""
    named = RESPONSE_SCHEMAS.get(str(response_schema or "").strip())
    if named is not None:
        return json.loads(json.dumps(named))  # defensive copy
    try:
        value = json.loads(response_schema)
    except (TypeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


__all__ = ["MAP_V1_RESPONSE", "RESPONSE_SCHEMAS", "response_schema_for"]
