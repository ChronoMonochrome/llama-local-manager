from __future__ import annotations

import logging
from typing import Any

from .config import _parse_bool

logger = logging.getLogger("strata-manager")

# ============================================================
# ngrok
# ============================================================

try:
    from pyngrok import ngrok  # type: ignore
except ImportError:
    ngrok = None  # type: ignore
else:
    # pyngrok may be installed while its local agent is unavailable or stale.
    # Cleanup is best-effort and must not abort importing the Manager.
    try:
        ngrok.kill()
    except Exception:
        logger.warning(
            "Не удалось предварительно остановить старый ngrok agent; "
            "Manager продолжит запуск.",
            exc_info=True,
        )

# ============================================================
# ngrok helpers
# ============================================================

def start_ngrok_tunnel(
    port: int,
    env_map: dict[str, str] | None = None,
) -> str | None:

    src = env_map if env_map is not None else {}

    raw_switch = (
        src.get("ENABLE_NGROK")
        or src.get("NGROK_ENABLED")
        or src.get("USE_NGROK")
    )

    if not _parse_bool(raw_switch, default=True):
        logger.info("ngrok отключён настройкой.")
        return None

    token = (src.get("NGROK_TOKEN") or "").strip()

    static_domain = (
        src.get("NGROK_STATIC_DOMAIN")
        or src.get("STATIC_URL")
        or ""
    ).strip()

    if not token or token == "...":
        logger.info("NGROK_TOKEN не задан.")
        return None

    if ngrok is None:
        logger.warning("pyngrok не установлен.")
        return None

    try:
        ngrok.set_auth_token(token)
    except Exception as exc:
        logger.warning(
            "Не удалось установить NGROK_TOKEN: %s",
            exc,
        )

    try:
        connect_kwargs: dict[str, Any] = {}

        if static_domain:
            connect_kwargs["url"] = static_domain

        tunnel = ngrok.connect(
            int(port),
            **connect_kwargs,
        )

        public_url = (
            getattr(tunnel, "public_url", None)
            or str(tunnel)
        )

        logger.info(
            "ngrok: %s -> 127.0.0.1:%s",
            public_url,
            port,
        )

        return public_url

    except Exception:
        logger.exception("Ошибка запуска ngrok.")
        return None


def stop_ngrok_tunnel(
    public_url: str | None = None,
) -> None:

    if ngrok is None:
        return

    try:
        if public_url:
            ngrok.disconnect(public_url)
        else:
            ngrok.kill()

        logger.info("ngrok остановлен.")

    except Exception:
        logger.exception("Ошибка остановки ngrok.")
