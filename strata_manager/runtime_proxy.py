"""OpenAI-compatible request model ID translation."""
from __future__ import annotations

import json
from typing import Callable

GENERATION_PATHS = {
    "/v1/chat/completions", "/v1/completions", "/v1/responses",
    "/chat/completions", "/completion",
}


def rewrite_request_model_for_backend(
    path_only: str,
    req_body: bytes | None,
    *,
    get_served_model_id: Callable[[], str | None],
    active_model_id: str | None,
    logger,
) -> bytes | None:
    """Translate external aliases without overriding the explicitly selected catalog model.

    Strata may continue advertising the previous model ID briefly during a model
    switch. In that case its /v1/models response is stale and must not overwrite
    the manager's currently selected model ID.
    """
    if path_only not in GENERATION_PATHS or not req_body:
        return req_body
    try:
        payload = json.loads(req_body.decode("utf-8"))
        if not isinstance(payload, dict) or not payload.get("model"):
            return req_body
        requested_model_id = str(payload.get("model") or "").strip()
        if active_model_id and requested_model_id == active_model_id:
            return req_body
        served_model_id = get_served_model_id()
        if not served_model_id or requested_model_id == served_model_id:
            return req_body
        logger.info(
            "Преобразуем внешний model ID для Strata: %s -> %s",
            requested_model_id, served_model_id,
        )
        payload["model"] = served_model_id
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
        return req_body
