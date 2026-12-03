from __future__ import annotations

import json
import logging

logger = logging.getLogger("strata-manager")


# --------------------------------------------------------
# System prompt injection
# --------------------------------------------------------

def inject_system_prompt(
    path: str,
    body: bytes | None,
    system_prompt: str,
    system_prompt_mode: str,
) -> bytes | None:

    if not system_prompt or not body:
        return body

    path_only = path.split("?", 1)[0]

    # Chat Completions API.
    if path_only in {
        "/v1/chat/completions",
        "/chat/completions",
    }:

        try:
            payload = json.loads(body)

        except (json.JSONDecodeError, UnicodeDecodeError):
            logger.warning(
                "Не удалось разобрать JSON Chat Completions."
            )
            return body

        if not isinstance(payload, dict):
            return body

        messages = payload.get("messages", [])

        if not isinstance(messages, list):
            logger.warning(
                "Поле messages имеет неподдерживаемый формат."
            )
            return body

        system_message = {
            "role": "system",
            "content": system_prompt,
        }

        if system_prompt_mode == "replace":

            messages = [
                message
                for message in messages
                if not (
                    isinstance(message, dict)
                    and message.get("role") == "system"
                )
            ]

            messages.insert(0, system_message)

        elif system_prompt_mode == "prepend":

            messages.insert(0, system_message)

        payload["messages"] = messages

        logger.debug(
            "Системный промпт добавлен: %s",
            path_only,
        )

        return json.dumps(
            payload,
            ensure_ascii=False,
        ).encode("utf-8")

    # Responses API.
    if path_only == "/v1/responses":

        try:
            payload = json.loads(body)

        except (json.JSONDecodeError, UnicodeDecodeError):
            logger.warning(
                "Не удалось разобрать JSON Responses API."
            )
            return body

        if not isinstance(payload, dict):
            return body

        existing = payload.get("instructions")

        if system_prompt_mode == "replace":

            payload["instructions"] = system_prompt

        elif system_prompt_mode == "prepend":

            if isinstance(existing, str) and existing.strip():
                payload["instructions"] = (
                    system_prompt
                    + "\n\n"
                    + existing
                )
            else:
                payload["instructions"] = system_prompt

        return json.dumps(
            payload,
            ensure_ascii=False,
        ).encode("utf-8")

    return body
