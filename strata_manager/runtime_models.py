"""Model-specific Strata preset selection helpers."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .config import get_strata_settings


def _model_scoped_strata_settings(
    env_map: dict[str, str],
    model: dict[str, str],
    configured_preset: str,
) -> dict[str, Any]:
    """Avoid reusing a Strata preset that is bound to a different model file."""
    settings = get_strata_settings(env_map)
    preset_file = settings["preset_file"]
    selected_path = Path(model["path"]).expanduser().resolve()

    if preset_file.is_file():
        try:
            saved = json.loads(preset_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            saved = {}

        saved_model_path = saved.get("model_path") if isinstance(saved, dict) else None
        if saved_model_path:
            try:
                saved_path = Path(str(saved_model_path)).expanduser().resolve()
            except (OSError, ValueError):
                saved_path = None

            if saved_path is not None and saved_path != selected_path:
                base = configured_preset or settings["preset"]
                model_key = model.get("id") or selected_path.stem
                suffix = re.sub(r"[^a-zA-Z0-9._-]+", "-", str(model_key)).strip("-._").lower()
                scoped_preset = f"{base}-{suffix}" if suffix else base
                env_map["STRATA_PRESET"] = scoped_preset
                settings = get_strata_settings(env_map)

                # Guard against an old scoped preset that was itself rebound.
                scoped_file = settings["preset_file"]
                if scoped_file.is_file():
                    try:
                        scoped_saved = json.loads(scoped_file.read_text(encoding="utf-8"))
                    except (OSError, json.JSONDecodeError):
                        scoped_saved = {}
                    scoped_path_value = scoped_saved.get("model_path") if isinstance(scoped_saved, dict) else None
                    if scoped_path_value:
                        try:
                            scoped_path = Path(str(scoped_path_value)).expanduser().resolve()
                        except (OSError, ValueError):
                            scoped_path = None
                        if scoped_path is not None and scoped_path != selected_path:
                            digest = hashlib.sha1(str(selected_path).encode("utf-8")).hexdigest()[:8]
                            env_map["STRATA_PRESET"] = f"{scoped_preset}-{digest}"
                            settings = get_strata_settings(env_map)

                logger.warning(
                    "Пресет %s привязан к другой модели (%s). Для %s выбран отдельный пресет %s.",
                    preset_file.name,
                    saved_model_path,
                    selected_path,
                    settings["preset"],
                )

    return settings

