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
    custom_model_file = (env_map.get("STRATA_MODEL_FILE") or "").strip()
    custom_model_name = Path(custom_model_file).name.lower() if custom_model_file else ""
    is_qwen4 = (
        model_family.lower() == "qwen4-35b-a3b"
        or "qwen4-35b-a3b" in custom_model_name
        or qwen4_balanced.is_file()
        or "qwen4-35b-a3b" in model_path.name.lower()
    )

    ple_mode = ""
    mtp_mode = ""
    drafting_mode = "off"
    if is_qwen4:
        # Do not inherit the Qwen3.8 base preset. Qwen4 has its own engine,
        # model package, PLE sidecar and tokenizer layout.
        # An explicitly selected STRATA_MODEL_FILE must win over the official
        # Balanced file. Custom .strata builds (for example Unbound Balanced)
        # intentionally have a different SHA-256 and are identified by their
        # custom_id/custom_label in the Strata launch preset.
        if custom_model_file:
            selected_file = Path(custom_model_file).expanduser()
            if not selected_file.is_absolute():
                selected_file = model_root / selected_file
            model_path = selected_file
        else:
            model_path = qwen4_balanced if qwen4_balanced.is_file() else model_path
        inferred_variant = "compact" if "compact" in custom_model_name else "balanced"
        model_name = inferred_variant
        model_family = "qwen4-35b-a3b"
        preset = requested_preset or f"Qwen4-Manager-{inferred_variant.title()}"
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

    data_dir = Path(
        (env_map.get("STRATA_DATA_DIR") or "/data").strip()
    ).expanduser()
    if not data_dir.is_absolute():
        data_dir = (base_dir / data_dir).resolve()

    return {
        "base_dir": base_dir,
        "model_path": model_path.resolve(),
        "data_dir": data_dir.resolve(),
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
        ).replace("\n", "\n").strip()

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

REFUSAL_VECTOR_FILENAME = "Qwen3.8-Flash-Next-refusal-projection.gguf"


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




def _select_engine_config(
    candidates: list[Path],
    model_path: Path,
    *,
    explicit: bool = False,
) -> tuple[Path | None, list[Path]]:
    """Choose the engine config most specifically associated with a model.

    Custom GGUF imports can leave both a generic quantization config and a
    custom-import config referencing the same shard. Prefer explicit
    custom_source metadata, then --native, --model and --ple-gguf matches.
    Remaining ties are resolved by sorted path, never by filesystem traversal
    order, and are logged instead of blocking the user.
    """
    model_path = Path(model_path).expanduser().resolve()
    scored: list[tuple[int, str, Path]] = []

    for candidate in candidates:
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(payload, dict):
            continue

        score = 0
        custom_source = payload.get("custom_source")
        if custom_source:
            source = Path(str(custom_source))
            if source.name == model_path.name:
                # The custom-import record is the most precise identity.
                score = max(score, 100)

        args = payload.get("args")
        if isinstance(args, list):
            for index, value in enumerate(args[:-1]):
                flag = str(value)
                if flag not in {"--native", "--model", "--ple-gguf"}:
                    continue
                referenced = Path(str(args[index + 1]))
                if referenced.name != model_path.name:
                    continue
                flag_score = {
                    "--native": 90,
                    "--model": 80,
                    "--ple-gguf": 60,
                }[flag]
                score = max(score, flag_score)

            # Last-resort basename match for older Strata config formats.
            if score == 0 and any(
                Path(str(value)).name == model_path.name for value in args
            ):
                score = 10

        if score:
            scored.append((score, str(candidate.resolve()), candidate))

    if not scored:
        return None, []

    highest = max(item[0] for item in scored)
    best = sorted(
        (item for item in scored if item[0] == highest),
        key=lambda item: item[1],
    )
    selected = best[0][2]
    all_matches = [item[2] for item in sorted(scored, key=lambda item: (-item[0], item[1]))]

    if len(all_matches) > 1:
        logger.warning(
            "Для модели %s найдено несколько engine-конфигов: %s. "
            "Выбран наиболее специфичный: %s (score=%s).",
            model_path.name,
            ", ".join(str(path) for path in all_matches),
            selected,
            highest,
        )
    else:
        logger.info("Выбран engine-конфиг для %s: %s", model_path.name, selected)

    return selected, all_matches


def configure_engine_data_paths(
    env_map: dict[str, str],
    model_path: Path,
) -> list[Path]:
    """Resolve engine pack/tokenizer paths against mounted and persistent pack roots."""
    model_path = Path(model_path).expanduser().resolve()
    data_dir = Path((env_map.get("STRATA_DATA_DIR") or "/data").strip()).expanduser().resolve()
    packs_roots = [
        Path("/packs"),
        data_dir / "Strata-data" / "packs",
        data_dir / "packs",
    ]
    candidates = _engine_config_candidates(env_map)

    config_file, matched = _select_engine_config(
        candidates,
        model_path,
        explicit=bool((env_map.get("STRATA_ENGINE_CONFIG") or "").strip()),
    )
    if config_file is None:
        logger.info(
            "Engine config для %s пока не создан; пути паков перенастроим после подготовки.",
            model_path.name,
        )
        return []

    payload = json.loads(config_file.read_text(encoding="utf-8"))
    changed = False
    base_model = str(payload.get("base_model") or "").strip().lower()

    def find_pack(pack_name: str) -> Path | None:
        # Keep an exact prepared-pack name when it exists. Some Strata custom
        # imports generate a synthetic name although the prepared pack is the
        # standard quantization pack (for example IQ2_XS).
        names = [pack_name]
        if base_model and base_model not in names:
            names.append(base_model)
        for name in names:
            for root in packs_roots:
                candidate = root / name
                if candidate.is_dir():
                    return candidate
        return None

    def rebase_pack_path(raw: Any) -> Any:
        nonlocal changed
        path = Path(str(raw))
        parts = path.parts
        if "packs" not in parts:
            return raw
        index = parts.index("packs")
        if index + 1 >= len(parts):
            return raw

        pack_name = parts[index + 1]
        target = find_pack(pack_name)
        if target is None:
            logger.warning(
                "Pack %s (base_model=%s) не найден в каталогах: %s; исходный путь оставлен: %s",
                pack_name, base_model or "не указан",
                ", ".join(str(root) for root in packs_roots), raw,
            )
            return raw

        suffix = parts[index + 2:]
        rebased = target.joinpath(*suffix) if suffix else target
        if not rebased.exists():
            logger.warning("Путь внутри подготовленного pack не существует: %s", rebased)
            return raw
        if str(rebased) != str(raw):
            changed = True
            logger.info("Pack path: %s -> %s", raw, rebased)
            return str(rebased)
        return raw

    args = payload.get("args")
    if isinstance(args, list):
        rewritten = list(args)
        for i, value in enumerate(rewritten[:-1]):
            if str(value) == "--pack":
                rewritten[i + 1] = rebase_pack_path(rewritten[i + 1])
        payload["args"] = rewritten
        if isinstance(payload.get("args_written"), list):
            written = list(payload["args_written"])
            for i, value in enumerate(written[:-1]):
                if str(value) == "--pack":
                    written[i + 1] = rebase_pack_path(written[i + 1])
            payload["args_written"] = written

    tokenizer = payload.get("tokenizer")
    if tokenizer:
        payload["tokenizer"] = rebase_pack_path(tokenizer)

    if changed:
        temporary = config_file.with_suffix(config_file.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(config_file)
        logger.info("Engine pack/tokenizer paths обновлены в %s", config_file)
    else:
        logger.info("Engine pack/tokenizer paths не требуют изменений: %s", config_file)
    return [config_file]


def configure_refusal_projection(
    env_map: dict[str, str],
    model_path: Path,
) -> Path | None:
    """Apply the refusal vector to the engine config belonging to this model.

    Strata's engine reads command-line engine options from ``args``.  ``user_args``
    is metadata used by some Manager versions and is deliberately kept free of
    duplicate multi-value flags.
    """
    enabled = _parse_bool(env_map.get("STRATA_REFUSAL_PROJECTION"), default=False)
    if not enabled:
        return None

    model_path = Path(model_path).expanduser().resolve()
    vector_raw = (
        env_map.get("STRATA_REFUSAL_VECTOR_PATH")
        or f"/models/{REFUSAL_VECTOR_FILENAME}"
    ).strip()
    vector_path = Path(vector_raw).expanduser()
    if not vector_path.is_absolute():
        vector_path = model_path.parent / vector_path
    vector_path = vector_path.resolve()

    if not vector_path.is_file():
        raise FileNotFoundError(
            f"Включена проекция, но файл вектора не найден: {vector_path}"
        )

    explicit = (env_map.get("STRATA_ENGINE_CONFIG") or "").strip()
    if explicit:
        candidates = [Path(explicit).expanduser()]
    else:
        candidates = _engine_config_candidates(env_map)

    # Resolve duplicate generic/custom configs consistently with pack rebasing.
    config_file, matched = _select_engine_config(
        candidates,
        model_path,
        explicit=bool(explicit),
    )
    if config_file is None:
        raise RuntimeError(
            "Не удалось определить engine-конфигурацию для модели "
            f"{model_path}. Ни один конфиг не ссылается на выбранный файл."
        )
    payload = json.loads(config_file.read_text(encoding="utf-8"))
    args = payload.get("args")
    if not isinstance(args, list):
        raise ValueError(f"В {config_file} нет массива args")

    def rebase_model_sidecars(values: list[Any]) -> list[Any]:
        rebased: list[Any] = []
        for value in values:
            token = str(value)
            candidate_path = model_path.parent / Path(token).name
            if token.startswith("/") and candidate_path.is_file():
                rebased.append(str(candidate_path.resolve()))
            else:
                rebased.append(value)
        return rebased

    # If the shared model directory was mounted at a different location,
    # keep the native model and adjacent split shard paths aligned with the
    # selected file rather than retaining stale /models/<basename> paths.
    args = rebase_model_sidecars(args)
    args = _remove_control_vector_args(args, vector_path.name, remove_all=True)
    user_args = payload.get("user_args", [])
    if not isinstance(user_args, list):
        user_args = []
    user_args = _remove_control_vector_args(user_args, vector_path.name, remove_all=True)

    strength = (env_map.get("STRATA_REFUSAL_VECTOR_STRENGTH") or "1.0").strip()
    layer_start = _parse_int(env_map, "STRATA_REFUSAL_LAYER_START", 4)
    layer_end = _parse_int(env_map, "STRATA_REFUSAL_LAYER_END", 44)
    if layer_start < 0 or layer_end < layer_start:
        raise ValueError("Некорректный диапазон STRATA_REFUSAL_LAYER_START/END")

    projection_args = [
        "--control-vector-scaled", f"{vector_path}:{strength}",
        "--control-vector-layer-range", str(layer_start), str(layer_end),
        "--cvec-mode", "project",
        "--cvec-dir", "per-layer",
    ]
    args.extend(projection_args)
    payload["args"] = args
    if isinstance(payload.get("vision"), dict):
        vision_model = payload["vision"].get("model")
        if vision_model:
            adjacent = model_path.parent / Path(str(vision_model)).name
            if adjacent.is_file():
                payload["vision"]["model"] = str(adjacent.resolve())
    # Keep launcher's user_args clear: projection is already in engine args.
    payload["user_args"] = user_args
    if isinstance(payload.get("args_written"), list):
        payload["args_written"] = _remove_control_vector_args(
            rebase_model_sidecars(payload["args_written"]), vector_path.name, remove_all=True
        ) + projection_args

    backup = config_file.with_suffix(config_file.suffix + ".refusal-vector.bak")
    if not backup.exists():
        shutil.copy2(config_file, backup)
    temporary = config_file.with_suffix(config_file.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(config_file)

    logger.info(
        "Refusal-direction projection включена: config=%s vector=%s layers=%s-%s strength=%s",
        config_file, vector_path, layer_start, layer_end, strength,
    )
    return config_file
