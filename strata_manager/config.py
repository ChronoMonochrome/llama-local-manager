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

    requested_preset = (env_map.get("STRATA_PRESET") or "").strip()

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
    model_family = (env_map.get("STRATA_FAMILY") or "").strip()
    vision = (env_map.get("STRATA_VISION") or "").strip()
    tune = (env_map.get("STRATA_TUNE") or "").strip()

    # Detect the official local Qwen4 Balanced package without requiring
    # changes to the user's existing .env. Older Qwen presets continue to
    # follow the legacy STRATA_BASE_PRESET path.
    model_root = model_path if model_path.is_dir() else model_path.parent
    qwen4_balanced = model_root / "Qwen4-35B-A3B-Balanced.strata"
    is_qwen4 = (
        model_family.lower() == "qwen4-35b-a3b"
        or qwen4_balanced.is_file()
        or model_path.name.lower() == "qwen4-35b-a3b-balanced.strata"
    )

    ple_mode = ""
    mtp_mode = ""
    drafting_mode = "off"
    if is_qwen4:
        # Do not inherit the Qwen3.8 base preset. Qwen4 has its own engine,
        # model package, PLE sidecar and tokenizer layout.
        model_path = qwen4_balanced if qwen4_balanced.is_file() else model_path
        model_name = "balanced"
        model_family = "qwen4-35b-a3b"
        preset = requested_preset or "Qwen4-Manager-Balanced"
        base_preset = ""
        vision = vision or "off"
        tune = tune or "skip"
        ple_mode = "q4"
        mtp_mode = "off"
    else:
        preset = requested_preset or "default"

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
        "model_family": model_family,
        "vision": vision,
        "tune": tune,
        "is_qwen4": is_qwen4,
        "ple": ple_mode,
        "mtp": mtp_mode,
        "drafting": drafting_mode,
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


# ============================================================
# Optional refusal-direction projection (Strata engine args)
# ============================================================

REFUSAL_VECTOR_FILENAME = "Huihui-Qwen3.8-Flash-Next-refusal-direction-r.gguf"


def _engine_config_candidates(env_map: dict[str, str]) -> list[Path]:
    """Find Strata's strata-<model>.json engine config."""
    explicit = (env_map.get("STRATA_ENGINE_CONFIG") or "").strip()
    if explicit:
        return [Path(explicit).expanduser()]

    roots_raw = (env_map.get("STRATA_ENGINE_CONFIG_DIRS") or "").strip()
    if roots_raw:
        roots = [Path(p.strip()).expanduser() for p in roots_raw.split(os.pathsep) if p.strip()]
    else:
        roots = [
            Path("/opt/strata"),
            Path("/data/install"),
            Path("/data"),
            Path("/data/config/strata"),
        ]

    found: list[Path] = []
    seen: set[str] = set()
    for root in roots:
        if not root.exists():
            continue
        try:
            candidates = root.rglob("strata-*.json")
            for candidate in candidates:
                # Do not accidentally edit backups or preset files.
                if candidate.name.endswith(".bak") or "launch-presets" in candidate.parts:
                    continue
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                if isinstance(data, dict) and isinstance(data.get("args"), list):
                    resolved = str(candidate.resolve())
                    if resolved not in seen:
                        seen.add(resolved)
                        found.append(candidate)
        except OSError:
            continue
    return found


def _remove_control_vector_args(
    args: list[Any],
    vector_filename: str,
    *,
    remove_all: bool = False,
) -> list[Any]:
    """Remove configured projection flags while preserving unrelated engine args."""
    has_our_vector = any(
        str(args[i]) == "--control-vector-scaled"
        and i + 1 < len(args)
        and vector_filename.lower() in str(args[i + 1]).lower()
        for i in range(len(args))
    )
    if not remove_all and not has_our_vector:
        return list(args)

    result: list[Any] = []
    i = 0
    while i < len(args):
        item = str(args[i])
        if item == "--control-vector-scaled" and i + 1 < len(args):
            i += 2
            continue
        if item == "--control-vector-layer-range":
            i += 3
            continue
        if item in {"--cvec-mode", "--cvec-dir"}:
            i += 2
            continue
        result.append(args[i])
        i += 1
    return result


def configure_refusal_projection(
    env_map: dict[str, str],
    model_path: Path,
) -> Path | None:
    """
    Enable/disable the refusal-direction projection in Strata's engine
    config. Engine flags belong in strata-<model>.json -> args, not in
    `strata launch` arguments.
    """
    enabled = _parse_bool(env_map.get("STRATA_REFUSAL_PROJECTION"), default=False)
    if not enabled:
        # Do not edit an explicitly configured engine JSON when projection is off.
        # This is important when switching model families: a stale Qwen3 config
        # must never be rewritten during a Qwen4 startup.
        return None

    vector_raw = (
        env_map.get("STRATA_REFUSAL_VECTOR_PATH")
        or f"/models/{REFUSAL_VECTOR_FILENAME}"
    ).strip()
    vector_path = Path(vector_raw).expanduser()
    if not vector_path.is_absolute():
        vector_path = model_path / vector_path

    candidates = _engine_config_candidates(env_map)
    if not candidates:
        if enabled:
            explicit = (env_map.get("STRATA_ENGINE_CONFIG") or "").strip()
            raise FileNotFoundError(
                "Включена STRATA_REFUSAL_PROJECTION, но не найден "
                "strata-<model>.json с массивом args. Укажите точный путь "
                "через STRATA_ENGINE_CONFIG или каталог через "
                "STRATA_ENGINE_CONFIG_DIRS."
            )
        return None

    explicit = (env_map.get("STRATA_ENGINE_CONFIG") or "").strip()
    model_root = model_path if model_path.is_dir() else model_path.parent
    is_qwen4 = (
        (env_map.get("STRATA_FAMILY") or "").strip().lower() == "qwen4-35b-a3b"
        or model_path.name.lower() == "qwen4-35b-a3b-balanced.strata"
        or (model_root / "Qwen4-35B-A3B-Balanced.strata").is_file()
    )

    if not explicit and is_qwen4:
        # Never let a Qwen4 refusal vector modify an old Qwen3 engine config.
        # Select only a config whose filename or serialized args identify Qwen4.
        qwen4_candidates: list[Path] = []
        for candidate in candidates:
            try:
                candidate_data = json.loads(candidate.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            searchable = candidate.name.lower() + " " + json.dumps(
                candidate_data, ensure_ascii=False
            ).lower()
            if "qwen4" in searchable or "qwen4-35b-a3b" in searchable:
                qwen4_candidates.append(candidate)

        if len(qwen4_candidates) == 1:
            candidates = qwen4_candidates
        elif len(qwen4_candidates) > 1:
            balanced_candidates = [
                p for p in qwen4_candidates
                if "balanced" in p.name.lower()
                or "balanced" in p.read_text(encoding="utf-8", errors="ignore").lower()
            ]
            if len(balanced_candidates) == 1:
                candidates = balanced_candidates
            else:
                raise RuntimeError(
                    "Найдено несколько engine-конфигов Qwen4: "
                    + ", ".join(str(p) for p in qwen4_candidates)
                    + ". Укажите точный STRATA_ENGINE_CONFIG."
                )
        else:
            raise RuntimeError(
                "Включена STRATA_REFUSAL_PROJECTION для Qwen4, но не найден "
                "engine-конфиг, однозначно относящийся к Qwen4. Старые Qwen3 "
                "конфиги намеренно не используются. Найденные кандидаты: "
                + (", ".join(str(p) for p in candidates) if candidates else "нет")
                + ". Запустите Qwen4 один раз без проекции, затем укажите точный "
                "файл через STRATA_ENGINE_CONFIG, если автопоиск снова не сработает."
            )

    elif not explicit and len(candidates) > 1:
        model_hint = (env_map.get("STRATA_MODEL") or "").strip().lower()
        if model_hint:
            normalized_hint = re.sub(r"[^a-z0-9]+", "", model_hint)
            matching = []
            for candidate in candidates:
                try:
                    candidate_data = json.loads(candidate.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                searchable = candidate.name.lower()
                searchable += " " + " ".join(
                    str(item).lower() for item in candidate_data.get("args", [])
                )
                normalized_searchable = re.sub(r"[^a-z0-9]+", "", searchable)
                if normalized_hint in normalized_searchable:
                    matching.append(candidate)
            if len(matching) == 1:
                candidates = matching

        if len(candidates) > 1:
            raise RuntimeError(
                "Найдено несколько конфигов Strata: "
                + ", ".join(str(p) for p in candidates)
                + ". Укажите нужный файл через STRATA_ENGINE_CONFIG."
            )

    config_file = candidates[0]
    if not config_file.is_file():
        if enabled:
            raise FileNotFoundError(f"Не найден конфиг Strata: {config_file}")
        return None

    payload = json.loads(config_file.read_text(encoding="utf-8"))
    args = payload.get("args")
    if not isinstance(args, list):
        if enabled:
            raise ValueError(f"В {config_file} нет массива args")
        return None

    args = _remove_control_vector_args(
        args, vector_path.name, remove_all=enabled
    )
    # Strata stores user-supplied engine flags in `user_args`. Keeping the
    # same multi-value control-vector flags in both `args` and `user_args`
    # can leave the second layer value as a stray argv token on startup.
    user_args = payload.get("user_args", [])
    if not isinstance(user_args, list):
        user_args = []
    user_args = _remove_control_vector_args(
        user_args, vector_path.name, remove_all=enabled
    )
    args_written = payload.get("args_written")
    if isinstance(args_written, list):
        args_written = _remove_control_vector_args(
            args_written, vector_path.name, remove_all=enabled
        )

    if enabled:
        if not vector_path.is_file():
            raise FileNotFoundError(
                f"Включена проекция, но файл вектора не найден: {vector_path}. "
                "Скачайте его в каталог модели или исправьте STRATA_REFUSAL_VECTOR_PATH."
            )

        strength = (env_map.get("STRATA_REFUSAL_VECTOR_STRENGTH") or "1.0").strip()
        layer_start = _parse_int(env_map, "STRATA_REFUSAL_LAYER_START", 4)
        layer_end = _parse_int(env_map, "STRATA_REFUSAL_LAYER_END", 44)
        if layer_start < 0 or layer_end < layer_start:
            raise ValueError("Некорректный диапазон STRATA_REFUSAL_LAYER_START/END")

        user_args.extend([
            "--control-vector-scaled",
            f"{vector_path.resolve()}:{strength}",
            "--control-vector-layer-range",
            str(layer_start),
            str(layer_end),
            "--cvec-mode",
            "project",
            "--cvec-dir",
            "per-layer",
        ])

    payload["args"] = args
    payload["user_args"] = user_args
    if isinstance(args_written, list):
        payload["args_written"] = args_written

    # Keep one original copy for rollback; subsequent toggles remain idempotent.
    backup = config_file.with_suffix(config_file.suffix + ".refusal-vector.bak")
    if not backup.exists():
        shutil.copy2(config_file, backup)

    temporary = config_file.with_suffix(config_file.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(config_file)

    logger.info(
        "Refusal-direction projection %s в %s",
        "ВКЛЮЧЕНА" if enabled else "выключена",
        config_file,
    )
    if enabled:
        logger.info(
            "Control vector: %s, layers %s-%s, strength %s",
            vector_path,
            layer_start,
            layer_end,
            strength,
        )
    return config_file
