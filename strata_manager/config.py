from __future__ import annotations

import json
import logging
import os
import re
import shutil
from pathlib import Path
from typing import Any

logger = logging.getLogger("strata-manager")

# Project root is the directory containing the application entry point.
APP_DIR = Path(__file__).resolve().parent.parent


# ============================================================
# ============================================================
# Environment
# ============================================================

def _parse_bool(
    val: str | bool | None,
    default: bool = True,
) -> bool:
    if isinstance(val, bool):
        return val

    if val is None:
        return default

    s = str(val).strip().lower()

    if s in {"1", "true", "yes", "on", "y", "да"}:
        return True

    if s in {"0", "false", "no", "off", "n", "нет"}:
        return False

    return default


def _parse_int(
    env_map: dict[str, str],
    key: str,
    default: int,
) -> int:
    raw = (env_map.get(key) or "").strip()

    if not raw:
        return default

    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Некорректное значение %s=%r, используем %s",
            key,
            raw,
            default,
        )
        return default


def load_env_map() -> dict[str, str]:
    env_map: dict[str, str] = {}

    env_path = APP_DIR / ".env"

    if env_path.is_file():
        logger.info("Загружаем переменные из %s", env_path)

        for raw_line in env_path.read_text(
            encoding="utf-8"
        ).splitlines():

            line = raw_line.strip()

            if not line or line.startswith("#"):
                continue

            if line.startswith("export "):
                line = line[len("export "):].strip()

            if "=" not in line:
                continue

            key, val = line.split("=", 1)

            key = key.strip()
            val = val.strip()

            if (
                len(val) >= 2
                and val[0] == val[-1]
                and val[0] in {"'", '"'}
            ):
                val = val[1:-1]

            env_map[key] = val

    # Переменные окружения имеют приоритет над .env.
    env_map.update(os.environ)

    return env_map


# ============================================================
# Strata configuration
# ============================================================

def get_strata_settings(
    env_map: dict[str, str],
) -> dict[str, Any]:

    base_dir = Path(
        (env_map.get("BASE_DIR") or str(APP_DIR)).strip()
    ).expanduser()

    model_path = Path(
        (env_map.get("STRATA_MODEL_PATH") or str(base_dir / "models")).strip()
    ).expanduser()

    preset = (env_map.get("STRATA_PRESET") or "default").strip()

    strata_bin = (
        env_map.get("STRATA_BIN")
        or "strata"
    ).strip()

    if "/" in strata_bin:
        binary_path = Path(strata_bin).expanduser()

        if not binary_path.is_file():
            raise FileNotFoundError(
                f"Не найден Strata CLI: {binary_path}"
            )

        strata_bin = str(binary_path.resolve())

    else:
        resolved = shutil.which(strata_bin)

        if resolved is None:
            raise FileNotFoundError(
                f"Не найден Strata CLI в PATH: {strata_bin}"
            )

        strata_bin = resolved

    if not model_path.exists():
        raise FileNotFoundError(
            f"Не найдена директория модели: {model_path}"
        )

    if not model_path.is_dir() and model_path.suffix.lower() not in {
        ".gguf",
        ".strata",
    }:
        raise ValueError(
            f"Некорректный STRATA_MODEL_PATH: {model_path}"
        )

    base_preset = (env_map.get("STRATA_BASE_PRESET") or "").strip()
    model_name = (env_map.get("STRATA_MODEL") or "").strip()

    config_home = Path(
        (env_map.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")).strip()
    ).expanduser()
    strata_config_dir = Path(
        (env_map.get("STRATA_CONFIG_DIR") or str(config_home / "strata")).strip()
    ).expanduser()

    # Strata stores named presets as lowercase JSON files in launch-presets.
    preset_filename = re.sub(r"[^a-z0-9._-]+", "-", preset.lower()).strip("-")
    preset_file = strata_config_dir / "launch-presets" / f"{preset_filename}.json"

    return {
        "base_dir": base_dir,
        "model_path": model_path.resolve(),
        "preset": preset,
        "base_preset": base_preset,
        "model_name": model_name,
        "preset_file": preset_file,
        "binary": strata_bin,
        "port": _parse_int(env_map, "STRATA_PORT", 18081),
        "context_size": _parse_int(env_map, "STRATA_CONTEXT_SIZE", 32768),
        "kv_cache": (env_map.get("STRATA_KV_CACHE") or "int8").strip(),
    }


# ============================================================
# System prompt configuration
# ============================================================

def get_system_prompt_settings(
    env_map: dict[str, str],
) -> dict[str, str]:

    mode = (
        env_map.get("SYSTEM_PROMPT_MODE")
        or "prepend"
    ).strip().lower()

    if mode not in {
        "prepend",
        "replace",
        "off",
    }:
        logger.warning(
            "Неизвестный SYSTEM_PROMPT_MODE=%r. "
            "Используем prepend.",
            mode,
        )
        mode = "prepend"

    prompt = ""

    prompt_file = (
        env_map.get("SYSTEM_PROMPT_FILE") or ""
    ).strip()

    if prompt_file:
        prompt_path = Path(
            prompt_file
        ).expanduser()

        if not prompt_path.is_absolute():
            prompt_path = Path.cwd() / prompt_path

        if prompt_path.is_file():
            try:
                prompt = prompt_path.read_text(
                    encoding="utf-8"
                ).strip()

                logger.info(
                    "Системный промпт загружен из %s",
                    prompt_path,
                )

            except OSError:
                logger.exception(
                    "Не удалось прочитать системный промпт: %s",
                    prompt_path,
                )

        else:
            logger.warning(
                "Файл системного промпта не найден: %s",
                prompt_path,
            )

    if not prompt:
        prompt = (
            env_map.get("SYSTEM_PROMPT") or ""
        ).replace("\\n", "\n").strip()

    if mode == "off":
        prompt = ""

    if prompt:
        logger.info(
            "Системный промпт активен: mode=%s, chars=%s",
            mode,
            len(prompt),
        )
    else:
        logger.info(
            "Системный промпт не задан."
        )

    return {
        "mode": mode,
        "prompt": prompt,
    }

def write_strata_defaults(env_map: dict[str, str]) -> Path:
    """Create/update Strata's run-defaults.json from environment settings."""
    config_home = Path(
        (env_map.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")).strip()
    ).expanduser()
    config_dir = Path(
        (env_map.get("STRATA_CONFIG_DIR") or str(config_home / "strata")).strip()
    ).expanduser()
    config_dir.mkdir(parents=True, exist_ok=True)

    defaults_path = config_dir / "run-defaults.json"
    # Preserve unrelated Strata defaults already maintained by the user.
    payload: dict[str, Any] = {}
    if defaults_path.is_file():
        try:
            existing = json.loads(defaults_path.read_text(encoding="utf-8"))
            if isinstance(existing, dict):
                payload.update(existing)
        except (OSError, json.JSONDecodeError):
            logger.warning("Не удалось прочитать %s; создаём новые defaults", defaults_path)

    payload["reasoning_budget_tokens"] = _parse_int(
        env_map, "REASONING_BUDGET_TOKENS", 8192
    )

    # Atomic replacement avoids leaving a partially written config.
    temporary_path = defaults_path.with_suffix(".json.tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary_path.replace(defaults_path)
    logger.info("Настройки Strata записаны в %s", defaults_path)
    return defaults_path
