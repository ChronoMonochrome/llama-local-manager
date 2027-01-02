from __future__ import annotations

import http.server
import hashlib
import json
import logging
import os
import re
import signal
import socketserver
import subprocess
import threading
import time
from typing import Any
from pathlib import Path
import urllib.error
import urllib.request

from .config import (
    load_env_map,
    _parse_int,
    get_strata_settings,
    get_system_prompt_settings,
    write_strata_defaults,
    configure_refusal_projection,
    configure_engine_data_paths,
)
from .ngrok_manager import start_ngrok_tunnel, stop_ngrok_tunnel
from .system_prompt import inject_system_prompt
from .model_registry import discover_models, read_state, write_state
from .llama_backend import LlamAmpereBackend

logger = logging.getLogger("strata-manager")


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



def main() -> None:

    env_map = load_env_map()

    # Prevent Strata CLI from checking/downloading engine updates on each launch.
    # Keep an explicit value from the Manager .env file if the user supplied one.
    env_map.setdefault("STRATA_NO_AUTO_UPDATE", "1")
    logger.info(
        "Strata automatic engine updates: %s",
        "disabled" if env_map.get("STRATA_NO_AUTO_UPDATE", "").strip().lower() in ("1", "true", "yes", "on") else "enabled",
    )

    configured_strata_preset = (env_map.get("STRATA_PRESET") or "").strip()
    write_strata_defaults(env_map)

    # --------------------------------------------------------
    # Network
    # --------------------------------------------------------

    listen_host = (
        env_map.get("LISTEN_HOST")
        or "127.0.0.1"
    ).strip()

    listen_port = _parse_int(
        env_map,
        "LISTEN_PORT",
        8080,
    )

    backend_host = (
        env_map.get("BACKEND_HOST")
        or "127.0.0.1"
    ).strip()

    strata_settings = get_strata_settings(env_map)

    backend_port = strata_settings["port"]

    backend_urls = {
        "strata": f"http://{backend_host}:{backend_port}",
        "llamampere": f"http://{(env_map.get('LLAMA_HOST') or 'llama-engine').strip()}:{_parse_int(env_map, 'LLAMA_CONTAINER_PORT', 8081)}",
    }
    backend_url = backend_urls["strata"]

    # --------------------------------------------------------
    # Timeouts
    # --------------------------------------------------------

    idle_seconds = _parse_int(
        env_map,
        "IDLE_SECONDS",
        900,
    )

    idle_check_interval = _parse_int(
        env_map,
        "IDLE_CHECK_INTERVAL",
        15,
    )

    health_timeout_seconds = _parse_int(
        env_map,
        "HEALTH_TIMEOUT_SECONDS",
        300,
    )

    stop_timeout_seconds = _parse_int(
        env_map,
        "STOP_TIMEOUT_SECONDS",
        30,
    )

    proxy_timeout_seconds = _parse_int(
        env_map,
        "PROXY_TIMEOUT_SECONDS",
        600,
    )

    default_model_id = (
        env_map.get("DEFAULT_MODEL_ID")
        or "qwen3.8-flash"
    ).strip()

    model_root = Path(strata_settings["model_path"])
    if not model_root.is_dir():
        model_root = model_root.parent
    model_catalog = discover_models(model_root)
    state_root = Path(env_map.get("XDG_STATE_HOME") or "/data/state").expanduser()
    manager_state_file = state_root / "strata-manager" / "state.json"
    persisted_state = read_state(manager_state_file)
    # Every Manager start returns to the model/engine selection screen.
    # Persisted engine choice is intentionally not restored: in particular,
    # llamAmpere must never start merely because it was selected last time.
    selected_engine = "strata"
    backend_url = backend_urls[selected_engine]
    llama_backend = LlamAmpereBackend(env_map, model_root)
    configured_model_file = (env_map.get("STRATA_MODEL_FILE") or "").strip()
    selected_model = next(
        (item for item in model_catalog if configured_model_file and
         Path(item["path"]).resolve() == (model_root / configured_model_file).resolve()
         or configured_model_file and Path(item["path"]).resolve() == Path(configured_model_file).resolve()),
        None,
    )
    if selected_model is None and persisted_state.get("last_model_id"):
        selected_model = next((m for m in model_catalog if m["id"] == persisted_state["last_model_id"]), None)
    if selected_model is None and model_catalog:
        selected_model = model_catalog[0]
    active_model_id = selected_model["id"] if selected_model else default_model_id
    if selected_model:
        default_model_id = selected_model["id"]
        env_map["STRATA_MODEL_FILE"] = selected_model["path"]
        env_map["STRATA_CUSTOM_LABEL"] = selected_model["name"]
        selected_name_lower = selected_model["name"].lower()
        if "qwen4-35b-a3b" in selected_name_lower:
            env_map["STRATA_FAMILY"] = "qwen4-35b-a3b"
            env_map["STRATA_MODEL"] = "Compact" if "compact" in selected_name_lower else "Balanced"
            if not (env_map.get("STRATA_PRESET") or "").strip() or "qwen38" in env_map.get("STRATA_PRESET", "").lower():
                variant = env_map["STRATA_MODEL"]
                env_map["STRATA_PRESET"] = f"Qwen4-Manager-{variant}-abliterated" if "abliterated" in selected_name_lower else f"Qwen4-Manager-{variant}"
            strata_settings = get_strata_settings(env_map)
        else:
            env_map["STRATA_MODEL"] = selected_model["name"]
            env_map["STRATA_PRESET"] = configured_strata_preset
            strata_settings = _model_scoped_strata_settings(
                env_map, selected_model, configured_strata_preset
            )

    def persist_selected_model() -> None:
        write_state(manager_state_file, {"last_model_id": active_model_id, "engine": selected_engine})

    def set_engine(engine: str, model_id: str | None = None) -> None:
        nonlocal selected_engine, backend_url, backend_started, engine_switching
        engine = (engine or "").strip().lower()
        if engine not in {"strata", "llamampere"}:
            raise ValueError("Неизвестный backend. Допустимы strata и llamampere.")

        # Validate the target model before mutating runtime state. The model
        # dropdown is shared, but llamAmpere accepts only GGUF files.
        target_model = None
        if model_id:
            target_model = next((m for m in model_catalog if m["id"] == model_id), None)
            if target_model is None:
                raise ValueError(f"Модель {model_id!r} отсутствует в каталоге.")
            if engine == "llamampere" and Path(target_model["path"]).suffix.lower() != ".gguf":
                raise RuntimeError("Для llamAmpere выберите GGUF-модель.")

        if target_model is not None and target_model["id"] != active_model_id:
            select_model(target_model["id"])

        with state_lock:
            if engine == selected_engine:
                # Persist even when the requested engine is already active;
                # this makes the UI's explicit selection survive restarts.
                persist_selected_model()
                return
            if engine_switching:
                raise RuntimeError("Переключение backend уже выполняется.")
            engine_switching = True
        try:
            deadline = time.monotonic() + stop_timeout_seconds
            while True:
                with state_lock:
                    current_requests = active_requests
                if current_requests == 0:
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError(
                        f"Таймаут ожидания активных запросов: осталось {current_requests}."
                    )
                time.sleep(0.1)
            if engine == "llamampere":
                if selected_model is None or Path(selected_model["path"]).suffix.lower() != ".gguf":
                    raise RuntimeError("Для llamAmpere сначала выберите GGUF-модель.")
                # Validate model/mmproj paths and prepare Docker before stopping Strata.
                llama_backend.command(selected_model)
                llama_backend.prepare()
            # llamAmpere is a detached container and may still be loading after
            # a Manager restart even when /health is not ready yet. Always ask
            # Docker to stop/remove that managed container before switching away.
            if selected_engine == "llamampere":
                if not stop_backend(manual=False):
                    raise RuntimeError("Не удалось остановить контейнер llamAmpere перед переключением.")
            else:
                # Always serialize a switch-away from Strata through stop_backend.
                # ensure_backend() holds backend_lock for the entire asynchronous
                # CLI launch. Calling stop_backend(force=True) therefore waits for
                # an in-flight launch to finish, then kills the engine process by
                # its dedicated backend port even if backend_started/health had
                # not yet become true when the UI request arrived.
                if not stop_backend(manual=False, force=True):
                    raise RuntimeError("Не удалось остановить текущий backend перед переключением.")
            selected_engine = engine
            backend_url = backend_urls[engine]
            backend_started = False
            persist_selected_model()
            logger.info("Выбран backend: %s", selected_engine)
        finally:
            with state_lock:
                engine_switching = False

    if selected_model:
        persist_selected_model()
        logger.info("Начальная модель менеджера: id=%s path=%s", selected_model["id"], selected_model["path"])
    else:
        logger.warning("Каталог моделей %s пуст: менеджер не нашёл GGUF/STRATA файлов.", model_root)

    # --------------------------------------------------------
    # System prompt
    # --------------------------------------------------------

    system_prompt_settings = get_system_prompt_settings(
        env_map
    )

    system_prompt = system_prompt_settings["prompt"]
    system_prompt_mode = system_prompt_settings["mode"]

    # --------------------------------------------------------
    # State
    # --------------------------------------------------------

    state_lock = threading.RLock()
    backend_lock = threading.Lock()
    shutdown_event = threading.Event()

    backend_started = False
    unloaded_manually = False
    unload_in_progress = False

    active_requests = 0
    engine_switching = False

    last_activity = time.monotonic()

    public_url: str | None = None

    # --------------------------------------------------------
    # Activity
    # --------------------------------------------------------

    def touch() -> None:
        nonlocal last_activity

        with state_lock:
            last_activity = time.monotonic()

    def request_enter() -> bool:
        nonlocal active_requests

        with state_lock:
            if engine_switching:
                return False
            active_requests += 1
            last_activity = time.monotonic()
            return True

    def request_leave() -> None:
        nonlocal active_requests

        with state_lock:
            active_requests = max(
                0,
                active_requests - 1,
            )

            last_activity = time.monotonic()

    # Strata CLI
    # --------------------------------------------------------

    def run_strata_command(
        args: list[str],
        timeout: int = 60,
    ) -> subprocess.CompletedProcess[str]:

        cmd = [
            strata_settings["binary"],
            *args,
        ]

        logger.info(
            "Strata CLI: %s",
            " ".join(cmd),
        )

        # Run CLI and engine descendants in one process group. If CLI hangs,
        # terminate the whole group so no orphan engine keeps VRAM allocated.
        proc = subprocess.Popen(
            cmd,
            cwd=str(strata_settings["base_dir"]),
            env={**os.environ, **env_map},
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            logger.error(
                "Таймаут Strata CLI (%s сек.), завершаем группу процессов.",
                timeout,
            )
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                stdout, stderr = proc.communicate(timeout=5)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                stdout, stderr = proc.communicate()
            raise subprocess.TimeoutExpired(
                cmd, timeout, output=stdout, stderr=stderr
            ) from exc

        return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)

    # --------------------------------------------------------
    # Health
    # --------------------------------------------------------

    def is_healthy() -> bool:
        try:
            request = urllib.request.Request(
                f"{backend_url}/health",
                method="GET",
            )

            with urllib.request.urlopen(
                request,
                timeout=2.0,
            ) as response:

                return response.status == 200

        except Exception:
            return False

    def get_backend_served_model_id() -> str | None:
        """Return the model ID accepted by the currently running inference backend."""
        try:
            request = urllib.request.Request(
                f"{backend_url}/v1/models",
                method="GET",
            )
            with urllib.request.urlopen(request, timeout=5.0) as response:
                payload = json.loads(response.read().decode("utf-8"))
            models = payload.get("data", []) if isinstance(payload, dict) else []
            if not isinstance(models, list):
                return None
            for model in models:
                if not isinstance(model, dict):
                    continue
                status = model.get("status")
                status_value = status.get("value") if isinstance(status, dict) else status
                model_id = str(model.get("id") or "").strip()
                if model_id and str(status_value or "").lower() == "loaded":
                    return model_id
            # Some Strata builds omit per-model status. Only use the sole entry
            # in that case; never guess when the backend reports several models.
            if len(models) == 1 and isinstance(models[0], dict):
                model_id = str(models[0].get("id") or "").strip()
                return model_id or None
        except Exception as exc:
            logger.debug("Не удалось определить ID модели backend: %s", exc)
        return None

    def rewrite_request_model_for_backend(path_only: str, req_body: bytes | None) -> bytes | None:
        """Translate Manager catalog IDs to the ID advertised by the active backend."""
        generation_paths = {
            "/v1/chat/completions", "/v1/completions", "/v1/responses",
            "/chat/completions", "/completion",
        }
        if path_only not in generation_paths or not req_body:
            return req_body
        try:
            payload = json.loads(req_body.decode("utf-8"))
            if not isinstance(payload, dict) or not payload.get("model"):
                return req_body
            served_model_id = get_backend_served_model_id()
            if not served_model_id:
                return req_body
            requested_model_id = str(payload.get("model") or "")
            if requested_model_id != served_model_id:
                logger.info(
                    "Преобразуем model ID для backend: %s -> %s",
                    requested_model_id,
                    served_model_id,
                )
                payload["model"] = served_model_id
                return json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError):
            return req_body
        return req_body

    # --------------------------------------------------------
    # Running state
    # --------------------------------------------------------

    def is_running() -> bool:
        with state_lock:
            return backend_started

    # --------------------------------------------------------
    # Stop Strata
    # --------------------------------------------------------

    def stop_backend(
        manual: bool = False,
        force: bool = False,
    ) -> bool:

        nonlocal backend_started
        nonlocal unloaded_manually

        if selected_engine == "llamampere":
            with backend_lock:
                with state_lock:
                    if active_requests > 0 and not force:
                        logger.warning("Нельзя остановить llamAmpere: %s активных запросов.", active_requests)
                        return False
                    if manual:
                        unloaded_manually = True
                ok = llama_backend.stop(stop_timeout_seconds)
                with state_lock:
                    backend_started = False if ok else backend_started
                return ok

        def force_kill_strata_engine() -> int:
            """
            Last-resort cleanup for the engine process, which is not necessarily
            a child of the CLI process used by `strata launch --stop`.
            Only target processes whose command line explicitly binds the
            configured backend port. Never match this Manager process.
            """
            from urllib.parse import urlparse

            port = urlparse(backend_url).port
            if not port:
                logger.error("Не удалось определить порт Strata для SIGKILL.")
                return 0

            port_pattern = re.compile(
                rf"(?:^|\s)--port(?:=|\s+){re.escape(str(port))}(?:\s|$)"
            )
            own_pid = os.getpid()
            matches: list[int] = []

            try:
                proc_entries = os.listdir("/proc")
            except OSError:
                logger.exception("Не удалось прочитать /proc для поиска Strata.")
                return 0

            for entry in proc_entries:
                if not entry.isdigit():
                    continue
                pid = int(entry)
                if pid == own_pid:
                    continue
                try:
                    raw = Path(f"/proc/{pid}/cmdline").read_bytes()
                    if not raw:
                        continue
                    cmdline = raw.replace(b"\x00", b" ").decode(
                        "utf-8", errors="replace"
                    ).strip()
                    # The backend's listening port is the identity key. This
                    # avoids killing unrelated Python/CLI processes.
                    if port_pattern.search(cmdline):
                        matches.append(pid)
                except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
                    continue

            killed = 0
            for pid in matches:
                try:
                    os.kill(pid, signal.SIGKILL)
                    killed += 1
                    logger.warning(
                        "Отправлен SIGKILL процессу Strata: pid=%s port=%s",
                        pid, port,
                    )
                except ProcessLookupError:
                    pass
                except PermissionError:
                    logger.exception(
                        "Нет прав для SIGKILL процесса Strata pid=%s", pid
                    )
                except OSError:
                    logger.exception(
                        "Не удалось отправить SIGKILL процессу Strata pid=%s", pid
                    )
            return killed

        with backend_lock:
            with state_lock:
                if active_requests > 0 and not force:
                    logger.warning(
                        "Нельзя выгрузить Strata: %s активных запросов.",
                        active_requests,
                    )
                    return False
                if active_requests > 0 and force:
                    logger.warning(
                        "Остановка контейнера при %s активных запросах: "
                        "принудительно завершаем Strata.",
                        active_requests,
                    )
                if manual:
                    unloaded_manually = True
                was_started = backend_started

            healthy = is_healthy()
            if force:
                killed = force_kill_strata_engine()
                with state_lock:
                    backend_started = False
                logger.warning(
                    "Завершение Strata при остановке Manager: SIGKILL, процессов: %s.",
                    killed,
                )
                return killed > 0 or not healthy

            if not was_started and not healthy:
                logger.info("Strata уже остановлена.")
                return False

            logger.info(
                "Останавливаем Strata, preset=%s...",
                strata_settings["preset"],
            )

            graceful_error = None
            try:
                result = run_strata_command(
                    [
                        "launch",
                        "--stop",
                        "--preset",
                        strata_settings["preset"],
                    ],
                    timeout=stop_timeout_seconds + 15,
                )
                if result.stdout.strip():
                    logger.info("[Strata stop] %s", result.stdout.strip())
                if result.stderr.strip():
                    logger.info("[Strata stop stderr] %s", result.stderr.strip())
                if result.returncode != 0:
                    graceful_error = (
                        f"Strata stop завершился с кодом {result.returncode}"
                    )
                    logger.error(graceful_error)
            except subprocess.TimeoutExpired:
                graceful_error = "Таймаут команды остановки Strata."
                logger.error(graceful_error)
            except Exception as exc:
                graceful_error = f"Ошибка команды остановки Strata: {exc!r}"
                logger.exception("Ошибка остановки Strata.")

            # Give the normal stop command a short opportunity to finish.
            deadline = time.monotonic() + min(stop_timeout_seconds, 8)
            while time.monotonic() < deadline:
                if not is_healthy():
                    with state_lock:
                        backend_started = False
                    logger.info("Strata остановлена штатно.")
                    return True
                time.sleep(0.5)

            logger.error(
                "Strata всё ещё отвечает после штатной остановки; "
                "ищем процесс движка по backend-порту и отправляем SIGKILL."
            )
            killed = force_kill_strata_engine()

            # SIGKILL is asynchronous; wait briefly for process exit and port release.
            deadline = time.monotonic() + 5
            while time.monotonic() < deadline:
                if not is_healthy():
                    with state_lock:
                        backend_started = False
                    logger.warning(
                        "Strata принудительно остановлена (SIGKILL, процессов: %s).",
                        killed,
                    )
                    return True
                time.sleep(0.25)

            logger.error(
                "После SIGKILL backend всё ещё отвечает. "
                "Возможно, процесс не совпал по аргументу --port %s.",
                __import__("urllib.parse", fromlist=["urlparse"]).urlparse(
                    backend_url
                ).port,
            )
            if graceful_error:
                logger.error("Причина штатной остановки: %s", graceful_error)
            return False

    def select_model(model_id: str | None = None) -> dict[str, str] | None:
        """Select a catalog model, stopping the previous backend if necessary."""
        nonlocal active_model_id, selected_model, strata_settings
        requested = (model_id or "").strip()
        target = next((m for m in model_catalog if m["id"] == requested), None) if requested else None
        if target is None:
            # Empty or unknown IDs intentionally fall back to the last selection.
            target = next((m for m in model_catalog if m["id"] == active_model_id), None)
        if target is None:
            target = selected_model or (model_catalog[0] if model_catalog else None)
        if target is None:
            return None

        if selected_model and target["id"] == active_model_id:
            persist_selected_model()
            return target

        if selected_engine == "llamampere" or is_running() or is_healthy():
            if not stop_backend(manual=False):
                raise RuntimeError("Не удалось остановить текущую модель перед переключением.")

        selected_model = target
        active_model_id = target["id"]
        env_map["STRATA_MODEL_FILE"] = target["path"]
        env_map["STRATA_CUSTOM_LABEL"] = target["name"]
        # Infer the custom model family/variant from its actual file name.
        lname = target["name"].lower()
        if "qwen4-35b-a3b" in lname:
            env_map["STRATA_FAMILY"] = "qwen4-35b-a3b"
            env_map["STRATA_MODEL"] = "Compact" if "compact" in lname else "Balanced"
            if not (env_map.get("STRATA_PRESET") or "").strip() or "qwen38" in env_map.get("STRATA_PRESET", "").lower():
                env_map["STRATA_PRESET"] = f"Qwen4-Manager-{env_map['STRATA_MODEL']}-abliterated" if "abliterated" in lname else f"Qwen4-Manager-{env_map['STRATA_MODEL']}"
        else:
            env_map.pop("STRATA_FAMILY", None)
            env_map["STRATA_MODEL"] = target["name"]
            env_map["STRATA_PRESET"] = configured_strata_preset
            strata_settings = _model_scoped_strata_settings(
                env_map, target, configured_strata_preset
            )
        if "qwen4-35b-a3b" in lname:
            strata_settings = get_strata_settings(env_map)
        persist_selected_model()
        logger.info("Выбрана модель %s (%s)", target["id"], target["path"])
        return target

    # --------------------------------------------------------
    # Start Strata
    # --------------------------------------------------------
    def ensure_backend(
        allow_manual_wake: bool = False,
    ) -> bool:

        from pathlib import Path
        import json
        import os

        nonlocal backend_started
        nonlocal unloaded_manually

        with backend_lock:

            with state_lock:

                # Если модель была выгружена вручную,
                # обычный запрос не имеет права её запускать.
                if unloaded_manually and not allow_manual_wake:
                    return False

                if allow_manual_wake:
                    unloaded_manually = False

            if selected_engine == "llamampere":
                if is_healthy():
                    with state_lock:
                        backend_started = True
                    touch()
                    return True
                if selected_model is None:
                    raise RuntimeError("Не выбрана модель для llamAmpere.")
                if Path(selected_model["path"]).suffix.lower() != ".gguf":
                    raise RuntimeError("llamAmpere поддерживает только GGUF-модели.")
                logger.info("Запускаем llamAmpere для модели %s...", selected_model["id"])
                llama_backend.start(selected_model)
                if not llama_backend.wait_healthy(health_timeout_seconds):
                    logs = llama_backend.logs()
                    llama_backend.stop(stop_timeout_seconds)
                    raise RuntimeError("llamAmpere не прошёл health check за отведённое время.\n" + logs[-12000:])
                with state_lock:
                    backend_started = True
                touch()
                logger.info("llamAmpere готов: %s", backend_url)
                return True

            if is_healthy():
                with state_lock:
                    backend_started = True
                touch()
                return True

            # Fail closed: no Strata CLI command may run unless Strata is the
            # selected backend. This protects the launch path from stale or
            # concurrently changed engine state.
            if selected_engine != "strata":
                raise RuntimeError(
                    "Отказ от запуска Strata: выбран другой backend "
                    f"({selected_engine!r})."
                )

            logger.info("Запускаем Strata...")

            # -------------------------------------------------
            # Выбор файла модели и пользовательского label
            # -------------------------------------------------

            model_path = Path(
                str(strata_settings["model_path"])
            ).expanduser()

            custom_model_file = (
                env_map.get("STRATA_MODEL_FILE") or ""
            ).strip()

            custom_label = (
                env_map.get("STRATA_CUSTOM_LABEL") or ""
            ).strip()

            if custom_model_file:

                candidate = Path(custom_model_file).expanduser()
                if not candidate.is_absolute():
                    model_root = model_path if model_path.is_dir() else model_path.parent
                    candidate = model_root / candidate

                if not candidate.is_file():
                    raise FileNotFoundError(
                        "Файл модели не найден: " f"{candidate}"
                    )

                model_path = candidate
                model_root_for_packs = Path(strata_settings["model_path"])
                if not model_root_for_packs.is_dir():
                    model_root_for_packs = model_root_for_packs.parent
                packs_dir = Path(strata_settings["data_dir"]) / "Strata-data" / "packs"
                if not packs_dir.is_dir():
                    legacy_packs_dir = Path(strata_settings["data_dir"]) / "packs"
                    if legacy_packs_dir.is_dir():
                        packs_dir = legacy_packs_dir
                normalized_stem = re.sub(r"(?i)-00001-of-\d+$", "", model_path.stem).lower()
                has_matching_pack = packs_dir.is_dir() and any(
                    normalized_stem in pack.name.lower()
                    or pack.name.lower() in normalized_stem
                    for pack in packs_dir.iterdir()
                    if pack.is_dir()
                )
                is_custom_model = (
                    model_path.suffix.lower() == ".strata"
                    or bool(custom_label)
                    or "gsq-rco" in model_path.name.lower()
                    or "custom" in model_path.name.lower()
                    or has_matching_pack
                )
                custom_label = custom_label or (model_path.stem if is_custom_model else "")

                logger.info("Используется модель: %s", model_path)
                if custom_label:
                    logger.info("Custom label определён автоматически: %s", custom_label)

            # -------------------------------------------------
            # Определение семейства после выбора модели
            # -------------------------------------------------

            model_name_lower = model_path.name.lower()

            is_qwen4 = bool(
                strata_settings.get("is_qwen4")
                or "qwen4-35b-a3b" in model_name_lower
            )

            if is_qwen4:

                if "compact" in model_name_lower:
                    qwen4_model = "compact"

                elif "balanced" in model_name_lower:
                    qwen4_model = "balanced"

                else:
                    qwen4_model = (
                        strata_settings.get("model_name")
                        or "balanced"
                    ).lower()

                logger.info(
                    "Обнаружен Qwen4: model=%s, family=qwen4-35b-a3b",
                    qwen4_model,
                )

            logger.info("Модель: %s", model_path)
            logger.info("Preset: %s", strata_settings["preset"])

            # -------------------------------------------------
            # Чтение переключателей из .env
            # -------------------------------------------------

            def env_value(name, default="off"):
                return (
                    env_map.get(name) or default
                ).strip().lower()

            # Vision
            vision = env_value(
                "STRATA_VISION",
                strata_settings.get("vision") or "off",
            )

            if vision in ("true", "yes", "1", "enabled"):
                vision = "on"

            elif vision in ("false", "no", "0", "disabled", ""):
                vision = "off"

            if vision not in ("on", "off", "auto"):
                logger.warning(
                    "Неизвестное значение STRATA_VISION=%s. Используем off.",
                    vision,
                )
                vision = "off"

            # -------------------------------------------------
            # MTP: on / off / auto
            # -------------------------------------------------

            mtp = env_value(
                "STRATA_MTP",
                strata_settings.get("mtp") or "off",
            )

            if mtp in ("true", "yes", "1", "enabled"):
                mtp = "on"

            elif mtp in ("false", "no", "0", "disabled", ""):
                mtp = "off"

            if mtp not in ("on", "off", "auto"):
                logger.warning(
                    "Неизвестное значение STRATA_MTP=%s. Используем auto.",
                    mtp,
                )
                mtp = "auto"

            # -------------------------------------------------
            # Drafting должен соответствовать режиму MTP
            # -------------------------------------------------

            if mtp == "on":
                drafting = "mtp"

            elif mtp == "off":
                drafting = "off"

            else:
                drafting = "auto"

            logger.info("MTP: %s", mtp)
            logger.info("Drafting: %s", drafting)

            # -------------------------------------------------
            # Loop
            # -------------------------------------------------

            loop = env_value(
                "STRATA_LOOP",
                env_map.get("LOOP") or "off",
            )

            if loop in ("true", "yes", "1", "enabled", "on"):
                loop = "on"
            else:
                loop = "off"

            # Передача LOOP дочернему процессу Strata.
            os.environ["LOOP"] = loop

            logger.info("Vision: %s", vision)
            logger.info("Loop: %s", loop)

            # -------------------------------------------------
            # Qwen4 sampling
            # -------------------------------------------------

            qwen4_sampling = None

            if is_qwen4:

                def qwen4_float_env(name, default, min_value, max_value):

                    raw = (
                        env_map.get(name) or ""
                    ).strip()

                    if not raw:
                        return float(default)

                    try:
                        value = float(raw)
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"Некорректное значение {name}={raw!r}. "
                            "Ожидается число."
                        )

                    if not min_value <= value <= max_value:
                        raise ValueError(
                            f"{name}={value} вне допустимого диапазона "
                            f"{min_value}..{max_value}"
                        )

                    return value

                def qwen4_int_env(name, default, min_value, max_value):

                    raw = (
                        env_map.get(name) or ""
                    ).strip()

                    if not raw:
                        return int(default)

                    try:
                        value = int(raw)
                    except (TypeError, ValueError):
                        raise ValueError(
                            f"Некорректное значение {name}={raw!r}. "
                            "Ожидается целое число."
                        )

                    if not min_value <= value <= max_value:
                        raise ValueError(
                            f"{name}={value} вне допустимого диапазона "
                            f"{min_value}..{max_value}"
                        )

                    return value

                # Alibaba Qwen4 recommendations:
                # temperature = 1.0
                # top_k = 20
                # top_p = 0.95

                qwen4_sampling = {
                    "temperature": qwen4_float_env(
                        "STRATA_QWEN4_TEMPERATURE",
                        1.0,
                        0.0,
                        2.0,
                    ),

                    "top_k": qwen4_int_env(
                        "STRATA_QWEN4_TOP_K",
                        20,
                        1,
                        1000,
                    ),

                    "top_p": qwen4_float_env(
                        "STRATA_QWEN4_TOP_P",
                        0.95,
                        0.0,
                        1.0,
                    ),
                }

                logger.info(
                    "Qwen4 sampling: temperature=%s, top_k=%s, top_p=%s",
                    qwen4_sampling["temperature"],
                    qwen4_sampling["top_k"],
                    qwen4_sampling["top_p"],
                )

            if is_qwen4:
                logger.info(
                    "Qwen4 configuration: model=%s, PLE=q4, "
                    "MTP=%s, Drafting=%s, Vision=%s, Loop=%s",
                    qwen4_model,
                    mtp,
                    drafting,
                    vision,
                    loop,
                )

            logger.info("Backend: %s", backend_url)

            # -------------------------------------------------
            # Выбор пресета
            # -------------------------------------------------

            target_preset_file = strata_settings["preset_file"]
            base_preset = strata_settings.get("base_preset")
            target_preset = strata_settings["preset"]

            target_exists = target_preset_file.is_file()

            preset_to_load = None
            preset_to_save = None
            create_from_family = False

            if target_exists:

                logger.info(
                    "Найден сохранённый пресет %s: %s",
                    target_preset,
                    target_preset_file,
                )

                preset_to_load = target_preset

            elif base_preset and base_preset != target_preset:

                preset_to_load = base_preset
                preset_to_save = target_preset

                logger.info(
                    "Пресет %s ещё не существует. Создаём его "
                    "на основе %s средствами Strata.",
                    preset_to_save,
                    preset_to_load,
                )

            else:

                create_from_family = True
                preset_to_save = target_preset

                logger.info(
                    "Пресет %s ещё не существует. Создаём новый "
                    "пресет из STRATA_FAMILY/STRATA_MODEL.",
                    target_preset,
                )

            # -------------------------------------------------
            # Перенос путей подготовленных паков в общий каталог данных.
            # Выполняем независимо от включения refusal projection.
            configure_engine_data_paths(env_map, model_path)

            # Настройка refusal projection
            # -------------------------------------------------

            # Qwen4 Q4 Lite 0.1.74 не поддерживает refusal projection.
            # Используем исходный путь каталога моделей для helper.
            if is_qwen4:
                logger.info("Refusal projection пропущена: текущая сборка Qwen4 Q4 Lite её не поддерживает.")
            else:
                configure_refusal_projection(
                    env_map,
                    model_path,
                )

            # -------------------------------------------------
            # Сборка команды
            # -------------------------------------------------

            # Keep VRAM available for other GPU workloads (for example SD 1.5).
            # Apply the engine setting only when STRATA_VRAM_RESERVE_MIB is explicitly set.
            reserve_raw = (env_map.get("STRATA_VRAM_RESERVE_MIB") or "").strip()
            cmd = [
                "launch",
                "--model-path",
                str(model_path),
                "--data-dir",
                str(strata_settings["data_dir"]),
                "--drafting",
                drafting,
                "--context",
                str(strata_settings["context_size"]),
                "--kv",
                strata_settings["kv_cache"],
            ]

            # Optional request concurrency. STRATA_WORKERS maps to Strata's
            # --parallel setting; when unset, Strata keeps its automatic fit.
            workers_raw = (
                env_map.get("STRATA_WORKERS")
                or env_map.get("WORKERS")
                or ""
            ).strip()
            if workers_raw:
                try:
                    workers = int(workers_raw)
                except ValueError as exc:
                    raise ValueError(
                        f"Некорректное STRATA_WORKERS={workers_raw!r}; "
                        "укажите целое число от 1 до 32."
                    ) from exc

                if not 1 <= workers <= 32:
                    raise ValueError(
                        "STRATA_WORKERS должно быть в диапазоне 1..32."
                    )

                cmd.extend(["--parallel", str(workers)])
                logger.info(
                    "Параллельная обработка Strata: workers=%s (--parallel %s).",
                    workers,
                    workers,
                )
            else:
                logger.info(
                    "STRATA_WORKERS не задан: Strata выберет параллелизм автоматически."
                )

            if reserve_raw:
                try:
                    vram_reserve_mib = int(reserve_raw)
                except ValueError:
                    raise ValueError(
                        "Некорректное STRATA_VRAM_RESERVE_MIB="
                        f"{reserve_raw!r}; укажите целое число MiB, например 3072."
                    )

                if not 0 <= vram_reserve_mib <= 65536:
                    raise ValueError(
                        "STRATA_VRAM_RESERVE_MIB должно быть в диапазоне 0..65536 MiB."
                    )

                cmd.extend([
                    "--set",
                    f"vram-reserve-mib={vram_reserve_mib}",
                ])


            # Пользовательская сборка Strata.
            if custom_label:
                cmd.extend([
                    "--custom-label",
                    custom_label,
                ])

            # Загрузка существующего или базового пресета.
            if preset_to_load:
                cmd.extend([
                    "--preset",
                    preset_to_load,
                ])

            # -------------------------------------------------
            # Qwen4: явное указание family, model и PLE
            # -------------------------------------------------

            if is_qwen4:

                cmd.extend([
                    #"--model",
                    #qwen4_model,
                    "--family",
                    "qwen4-35b-a3b",
                    #"--ple",
                    #"q4",
                    "--mtp",
                    mtp,
                ])

            elif create_from_family:

                model_family = strata_settings.get("model_family")

                if not model_family:
                    raise RuntimeError(
                        "Целевой пресет отсутствует, "
                        "STRATA_BASE_PRESET пуст и не задан "
                        "STRATA_FAMILY. Укажите семейство модели "
                        "или существующий базовый пресет."
                    )

                cmd.extend([
                    "--family",
                    model_family,
                ])

            # -------------------------------------------------
            # Сохранение отдельного пресета
            # -------------------------------------------------

            if preset_to_save:

                model_name = strata_settings.get("model_name")

                if model_name and not is_qwen4 and not custom_label:
                    cmd.extend([
                        "--model",
                        model_name,
                    ])

                cmd.extend([
                    "--save-preset",
                    preset_to_save,
                ])

            # -------------------------------------------------
            # Vision
            # -------------------------------------------------

            cmd.extend([
                "--vision",
                vision,
            ])

            # -------------------------------------------------
            # Tune
            # -------------------------------------------------

            tune = strata_settings.get("tune")

            if tune:
                cmd.extend([
                    "--tune",
                    tune,
                ])

            # -------------------------------------------------
            # Сетевые параметры
            # -------------------------------------------------

            cmd.extend([
                "--port",
                str(backend_port),
                "--access",
                "local",
                "--no-api-key",
                "--yes",
                "--no-tui",
            ])

            logger.info("Команда запуска Strata подготовлена.")

            logger.info(
                "Запускаем: %s",
                " ".join(str(arg) for arg in cmd),
            )

            # -------------------------------------------------
            # Временная установка Qwen4 sampling defaults
            # -------------------------------------------------

            sampling_config_path = None
            original_sampling_config = None
            sampling_config_existed = False

            if is_qwen4 and qwen4_sampling is not None:

                xdg_config_home = Path(
                    os.environ.get(
                        "XDG_CONFIG_HOME",
                        str(Path.home() / ".config"),
                    )
                ).expanduser()

                strata_config_dir = xdg_config_home / "strata"

                strata_config_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                sampling_config_path = (
                    strata_config_dir / "run-defaults.json"
                )

                sampling_config_existed = (
                    sampling_config_path.is_file()
                )

                if sampling_config_existed:

                    original_sampling_config = (
                        sampling_config_path.read_text(
                            encoding="utf-8"
                        )
                    )

                    try:
                        defaults_config = json.loads(
                            original_sampling_config
                        )
                    except json.JSONDecodeError as exc:
                        raise RuntimeError(
                            "Не удалось прочитать Strata "
                            f"run-defaults.json: {exc}"
                        )

                    if not isinstance(defaults_config, dict):
                        raise RuntimeError(
                            "Strata run-defaults.json должен "
                            "содержать JSON-объект."
                        )

                else:
                    defaults_config = {}

                # Сохраняем все существующие настройки.
                # Меняем только sampling.
                defaults_config["sampling"] = qwen4_sampling

                sampling_config_path.write_text(
                    json.dumps(
                        defaults_config,
                        ensure_ascii=False,
                        indent=2,
                    ) + "\n",
                    encoding="utf-8",
                )

                logger.info(
                    "Временно установлены Qwen4 sampling defaults: %s",
                    sampling_config_path,
                )

            # -------------------------------------------------
            # Восстановление run-defaults.json
            # -------------------------------------------------

            def restore_sampling_config():

                if not is_qwen4 or sampling_config_path is None:
                    return

                try:

                    if sampling_config_existed:

                        sampling_config_path.write_text(
                            original_sampling_config,
                            encoding="utf-8",
                        )

                    elif sampling_config_path.exists():

                        sampling_config_path.unlink()

                    logger.info(
                        "Исходный run-defaults.json восстановлен."
                    )

                except Exception:
                    logger.exception(
                        "Не удалось восстановить run-defaults.json."
                    )

            # -------------------------------------------------
            # Запуск Strata
            # -------------------------------------------------

            try:

                # Pass parallel directly to `strata launch` via --parallel.
                # Do not mutate Strata profiles here: `profile set` only works
                # for profiles that have already been created and was causing
                # every launch (including previously working Qwen4 models) to
                # fail before the actual launch command was executed.
                logger.info(
                    "Параллельность Strata передаётся непосредственно в launch: parallel=%s.",
                    workers if workers_raw else "значение CLI по умолчанию",
                )

                try:

                    result = run_strata_command(
                        cmd,
                        timeout=health_timeout_seconds,
                    )

                finally:

                    # Strata уже прочитала defaults при запуске.
                    # Возвращаем глобальные настройки в исходное состояние.
                    restore_sampling_config()

                if result.stdout.strip():
                    for line in result.stdout.splitlines():
                        logger.info("[Strata] %s", line)

                if result.stderr.strip():
                    for line in result.stderr.splitlines():
                        logger.info(
                            "[Strata stderr] %s",
                            line,
                        )

                if result.returncode != 0:
                    raise RuntimeError(
                        "strata launch завершился "
                        f"с кодом {result.returncode}"
                    )

                with state_lock:
                    backend_started = True

                deadline = (
                    time.monotonic()
                    + health_timeout_seconds
                )

                while time.monotonic() < deadline:

                    if is_healthy():

                        with state_lock:
                            backend_started = True

                        touch()

                        logger.info(
                            "Strata готова к работе: %s",
                            backend_url,
                        )

                        return True

                    if shutdown_event.is_set():
                        raise RuntimeError(
                            "Запуск Strata прерван завершением менеджера."
                        )

                    time.sleep(1)

                raise RuntimeError(
                    "Strata не стала доступна "
                    "через /health за отведённое время."
                )

            except subprocess.TimeoutExpired:

                logger.error("Таймаут запуска Strata.")

                # На случай ошибки до штатного восстановления.
                restore_sampling_config()

                with state_lock:
                    backend_started = False

                raise RuntimeError(
                    "Таймаут запуска Strata."
                )

            except Exception:

                logger.exception("Ошибка запуска Strata.")

                restore_sampling_config()

                try:

                    cleanup = run_strata_command(
                        [
                            "launch",
                            "--stop",
                            "--preset",
                            strata_settings["preset"],
                        ],
                        timeout=stop_timeout_seconds + 15,
                    )

                    logger.info(
                        "Cleanup Strata: exit=%s",
                        cleanup.returncode,
                    )

                except Exception:
                    logger.exception(
                        "Не удалось выполнить cleanup Strata."
                    )

                with state_lock:
                    backend_started = False

                raise

    # ========================================================
    # Idle watcher
    # ========================================================

    def idle_watcher() -> None:

        while not shutdown_event.wait(
            max(1, idle_check_interval)
        ):

            with state_lock:

                active = backend_started

                elapsed = (
                    time.monotonic()
                    - last_activity
                )

                requests = active_requests

            if not active:
                continue

            if requests > 0:
                continue

            if elapsed >= idle_seconds:

                logger.info(
                    "Простой %.0f сек >= %s сек. "
                    "Автовыгрузка Strata.",
                    elapsed,
                    idle_seconds,
                )

                stop_backend(manual=False)

    # ========================================================
    # HTTP server
    # ========================================================

    class ThreadingHTTPServer(
        socketserver.ThreadingMixIn,
        http.server.HTTPServer,
    ):

        daemon_threads = True
        allow_reuse_address = True

    # ========================================================
    # HTTP handler
    # ========================================================

    class Handler(
        http.server.BaseHTTPRequestHandler
    ):

        protocol_version = "HTTP/1.1"

        HOP_BY_HOP_HEADERS = {
            "connection",
            "keep-alive",
            "proxy-authenticate",
            "proxy-authorization",
            "te",
            "trailer",
            "transfer-encoding",
            "upgrade",
        }

        # ----------------------------------------------------
        # JSON response
        # ----------------------------------------------------

        def _send_json(
            self,
            status_code: int,
            payload: dict[str, Any],
        ) -> None:

            body = json.dumps(
                payload,
                ensure_ascii=False,
            ).encode("utf-8")

            self.send_response(status_code)

            self.send_header(
                "Content-Type",
                "application/json; charset=utf-8",
            )

            self.send_header(
                "Content-Length",
                str(len(body)),
            )

            self.end_headers()

            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_html(self, status_code: int, html: str) -> None:
            body = html.encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        # ----------------------------------------------------
        # Upstream response
        # ----------------------------------------------------

        def _send_upstream_response(
            self,
            resp: Any,
        ) -> None:

            content_length = (
                resp.headers.get("Content-Length")
            )

            no_body_status = (
                100 <= resp.status < 200
                or resp.status in (204, 304)
            )

            self.send_response(resp.status)

            for key, value in resp.getheaders():

                key_lower = key.lower()

                if key_lower in self.HOP_BY_HOP_HEADERS:
                    continue

                if key_lower == "content-length":
                    continue

                self.send_header(key, value)

            if content_length is not None:

                self.send_header(
                    "Content-Length",
                    content_length,
                )

            elif not no_body_status:

                self.send_header(
                    "Connection",
                    "close",
                )

                self.close_connection = True

            self.end_headers()

            if self.command == "HEAD" or no_body_status:
                return

            while True:

                chunk = resp.read(64 * 1024)

                if not chunk:
                    break

                self.wfile.write(chunk)
                self.wfile.flush()

                touch()

        # ----------------------------------------------------
        # HTTP errors
        # ----------------------------------------------------

        def _send_http_error(
            self,
            err: urllib.error.HTTPError,
        ) -> None:

            data = err.read()

            self.send_response(err.code)

            for key, value in err.headers.items():

                key_lower = key.lower()

                if key_lower in self.HOP_BY_HOP_HEADERS:
                    continue

                if key_lower == "content-length":
                    continue

                self.send_header(key, value)

            self.send_header(
                "Content-Length",
                str(len(data)),
            )

            self.end_headers()

            if self.command != "HEAD" and data:
                self.wfile.write(data)

        # ----------------------------------------------------
        # Request handler
        # ----------------------------------------------------

        def _handle(self) -> None:
            nonlocal unload_in_progress, unloaded_manually

            path_only = self.path.split("?", 1)[0]

            # ------------------------------------------------
            # Read request body BEFORE any early return
            # ------------------------------------------------

            transfer_encoding = (
                self.headers.get(
                    "Transfer-Encoding",
                    "",
                ).lower()
            )

            if (
                transfer_encoding
                and transfer_encoding != "identity"
            ):

                self._send_json(
                    501,
                    {
                        "error": (
                            "Chunked request bodies "
                            "are not supported."
                        )
                    },
                )

                self.close_connection = True
                return

            try:

                length = int(
                    self.headers.get(
                        "Content-Length",
                        "0",
                    ) or "0"
                )

            except ValueError:

                self._send_json(
                    400,
                    {
                        "error": "Invalid Content-Length"
                    },
                )

                self.close_connection = True
                return

            if length < 0:

                self._send_json(
                    400,
                    {
                        "error": "Invalid Content-Length"
                    },
                )

                self.close_connection = True
                return

            req_body = (
                self.rfile.read(length)
                if length > 0
                else None
            )

            if (
                length > 0
                and (
                    req_body is None
                    or len(req_body) != length
                )
            ):

                self.close_connection = True
                return

            # ------------------------------------------------
            # Shutdown protection
            # ------------------------------------------------

            if shutdown_event.is_set():

                self._send_json(
                    503,
                    {
                        "error": "Server is shutting down."
                    },
                )

                return

            # Snapshot manual-unload state before routing decisions.
            # The same value is used later by manual-unload protection.
            with state_lock:
                manual_hold = unloaded_manually

            # ------------------------------------------------
            # Manager UI and model-management endpoints
            # ------------------------------------------------
            # Keep the selector available at /manager, but when Strata is
            # already healthy make the public root serve Strata's own WebUI.
            # This avoids trapping the user on the Manager selection page after
            # a successful model load or a browser refresh.
            manager_page_requested = path_only == "/manager"
            strata_webui_ready = (
                path_only in ("/", "/index.html")
                and selected_engine == "strata"
                and not manual_hold
                and is_healthy()
            )
            if manager_page_requested or (
                path_only in ("/", "/index.html") and not strata_webui_ready
            ):
                from html import escape
                model_options = "".join(
                    f'<option value="{escape(m["id"], quote=True)}" {"selected" if m["id"] == active_model_id else ""}>{escape(m["name"])}</option>'
                    for m in model_catalog
                )
                html = """<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Strata Manager</title>
<style>body{font:16px system-ui;background:#111827;color:#e5e7eb;display:grid;place-items:center;min-height:100vh;margin:0}
main{width:min(560px,90vw);background:#1f2937;padding:28px;border-radius:16px}select,button{font:inherit;padding:12px;border-radius:8px;border:0;width:100%;margin-top:12px}
button{background:#60a5fa;color:#111827;font-weight:700;cursor:pointer}small{color:#9ca3af}#status{margin-top:16px}</style></head>
<body><main><h1>Strata Manager</h1><p>Выберите движок и модель.</p>
<select id="engine"><option value="strata">Strata</option><option value="llamampere">llamAmpere</option></select>
<form id="load"><select id="model">""" + model_options + """</select>
<button id="submit" type="submit">Загрузить модель</button></form>
<p id="status"><small>Загрузка состояния…</small></p><p><a href="http://localhost:8081/" target="_blank" rel="noopener">WebUI llamAmpere (порт 8081)</a></p>
<script>Promise.all([fetch('/engine').then(r=>r.json()),fetch('/status').then(r=>r.json())]).then(([e,j])=>{document.getElementById('engine').value=e.engine||'strata';document.getElementById('status').textContent='Backend: '+(j.engine||e.engine)+' · '+j.status+' · model: '+(j.active_model||'—')});document.getElementById('load').addEventListener('submit',async e=>{e.preventDefault();
const b=document.getElementById('submit'),s=document.getElementById('status');b.disabled=true;s.textContent='Переключение движка и запуск…';
try{const er=await fetch('/engine',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({engine:document.getElementById('engine').value,model:document.getElementById('model').value})});const ej=await er.json();if(!er.ok)throw new Error(ej.error||'Ошибка переключения движка');const r=await fetch('/load',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({model:document.getElementById('model').value})});
const j=await r.json();if(!r.ok)throw new Error(j.error||'Ошибка загрузки');s.textContent='Backend '+ej.engine+' запущен; модель '+j.model+'. Manager: /manager. WebUI llamAmpere: localhost:8081.';}
catch(x){s.textContent=x.message;b.disabled=false;}});</script></main></body></html>"""
                self._send_html(200, html)
                return

            if path_only == "/engine":
                if self.command == "GET":
                    self._send_json(200, {"engine": selected_engine, "available": ["strata", "llamampere"]})
                    return
                if self.command == "POST":
                    try:
                        payload = json.loads(req_body.decode("utf-8")) if req_body else {}
                        requested_engine = str(payload.get("engine") or "strata").strip().lower()
                        requested_model = str(payload.get("model") or payload.get("model_id") or "").strip() or None
                        logger.info(
                            "Запрос переключения backend из WebUI: engine=%s model=%s",
                            requested_engine,
                            requested_model or active_model_id,
                        )
                        set_engine(requested_engine, requested_model)
                        self._send_json(200, {"status": "selected", "engine": selected_engine})
                    except Exception as exc:
                        self._send_json(409, {"status": "error", "error": str(exc), "engine": selected_engine})
                    return

            if path_only == "/status":
                with state_lock:
                    switching_now = engine_switching
                    unloaded_now = unloaded_manually
                healthy_now = is_healthy()
                with state_lock:
                    starting_now = backend_started and not healthy_now
                self._send_json(200, {
                    "status": "switching" if switching_now else ("unloading" if unload_in_progress else ("running" if healthy_now else ("starting" if starting_now else ("unloaded" if unloaded_now else "stopped")))),
                    "active_model": active_model_id,
                    "last_model": active_model_id,
                    "engine": selected_engine,
                    "backend_url": backend_url,
                })
                return

            if path_only in ("/models", "/v1/models"):
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": m["id"], "object": "model", "owned_by": "strata-manager"} for m in model_catalog],
                })
                return

            if path_only == "/load":
                with state_lock:
                    switching_now = engine_switching
                if switching_now:
                    self._send_json(503, {"status": "switching_backend", "error": "Backend is switching."})
                    return
                requested_id = ""
                if self.command == "GET":
                    from urllib.parse import parse_qs, urlsplit
                    requested_id = (parse_qs(urlsplit(self.path).query).get("id") or [""])[0]
                elif req_body:
                    try:
                        load_payload = json.loads(req_body.decode("utf-8"))
                        if isinstance(load_payload, dict):
                            requested_id = str(load_payload.get("id") or load_payload.get("model") or "")
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        self._send_json(400, {"error": "Invalid JSON body"})
                        return
                try:
                    target = select_model(requested_id or None)
                    if target is None:
                        raise RuntimeError("В каталоге не найдено ни одной модели.")
                    if not ensure_backend(allow_manual_wake=True):
                        raise RuntimeError(f"Не удалось запустить backend {selected_engine}.")
                    self._send_json(200, {"status": "loaded", "model": target["id"], "redirect": "/"})
                except Exception as exc:
                    logger.exception("Ошибка ручной загрузки модели")
                    self._send_json(503, {"status": "error", "error": str(exc)})
                return

            # Resolve OpenAI-compatible model selection before waking the backend.
            generation_paths = {
                "/v1/chat/completions", "/v1/completions", "/v1/responses",
                "/chat/completions", "/completion",
            }
            if self.command == "POST" and path_only in generation_paths:
                request_model = ""
                if req_body:
                    try:
                        request_json = json.loads(req_body.decode("utf-8"))
                        if isinstance(request_json, dict):
                            request_model = str(request_json.get("model") or "").strip()
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        request_json = None
                else:
                    request_json = None
                valid_ids = {m["id"] for m in model_catalog}
                if request_model not in valid_ids:
                    target = select_model(None)
                    if request_json is not None and target is not None:
                        request_json["model"] = target["id"]
                        req_body = json.dumps(request_json, ensure_ascii=False).encode("utf-8")
                elif request_model != active_model_id:
                    target = select_model(request_model)
                    if request_json is not None and target is not None:
                        request_json["model"] = target["id"]
                        req_body = json.dumps(request_json, ensure_ascii=False).encode("utf-8")

            # ------------------------------------------------
            # Manual unload is asynchronous so API clients with short
            # request timeouts receive an immediate acknowledgement.
            if path_only in ("/unload", "/admin/unload"):
                with state_lock:
                    active = active_requests
                    already_unloading = unload_in_progress
                    if active == 0 and not already_unloading:
                        unloaded_manually = True
                        unload_in_progress = True

                if active > 0:
                    self._send_json(409, {
                        "status": "busy",
                        "error": "Cannot unload while requests are active.",
                        "active_requests": active,
                    })
                    return

                if already_unloading:
                    self._send_json(202, {
                        "status": "unloading",
                        "unloaded": False,
                    })
                    return

                def unload_worker() -> None:
                    nonlocal unload_in_progress
                    try:
                        stopped = stop_backend(manual=True)
                        logger.info(
                            "Асинхронная выгрузка Strata завершена: stopped=%s",
                            stopped,
                        )
                    except Exception:
                        logger.exception("Ошибка асинхронной выгрузки Strata.")
                    finally:
                        with state_lock:
                            unload_in_progress = False

                threading.Thread(
                    target=unload_worker,
                    daemon=True,
                    name="strata-manual-unload",
                ).start()
                self._send_json(202, {
                    "status": "unloading",
                    "unloaded": False,
                    "message": "Unload accepted; poll /status until unloaded.",
                })
                return

            # ------------------------------------------------
            # Manual unload protection
            # ------------------------------------------------

            wake_paths = {
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/responses",
                "/chat/completions",
                "/completion",
            }

            # Only actual generation requests can wake the model.
            is_wake_request = (
                self.command == "POST"
                and path_only in wake_paths
            )

            if manual_hold and not is_wake_request:

                if path_only == "/v1/models":

                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [
                                {"id": m["id"], "object": "model", "owned_by": "strata-manager"}
                                for m in model_catalog
                            ],
                        },
                    )

                else:

                    self._send_json(
                        503,
                        {
                            "status": "unloaded",
                            "error": "Model is unloaded",
                        },
                    )

                return

            # ------------------------------------------------
            # Protect against idle unload during requests
            # ------------------------------------------------

            if not request_enter():
                self._send_json(503, {
                    "status": "switching_backend",
                    "error": "Backend is switching; retry the request shortly.",
                })
                return

            try:

                try:

                    backend_ready = ensure_backend(
                        allow_manual_wake=is_wake_request,
                    )

                    if not backend_ready:

                        if path_only == "/v1/models":

                            self._send_json(
                                200,
                                {
                                    "object": "list",
                                    "data": [
                                        {
                                            "id": default_model_id,
                                            "object": "model",
                                        }
                                    ],
                                },
                            )

                        else:

                            self._send_json(
                                503,
                                {
                                    "status": "unloaded",
                                    "error": (
                                        "Model is manually unloaded"
                                    ),
                                },
                            )

                        return

                except Exception as exc:

                    logger.exception(
                        "Не удалось запустить Strata."
                    )

                    try:

                        self._send_json(
                            503,
                            {
                                "error": str(exc),
                            },
                        )

                    except (
                        BrokenPipeError,
                        ConnectionResetError,
                    ):
                        pass

                    return

                # --------------------------------------------
                # Translate Manager model ID to active backend's served model ID
                # --------------------------------------------

                req_body = rewrite_request_model_for_backend(
                    path_only,
                    req_body,
                )

                # --------------------------------------------
                # System prompt injection
                # --------------------------------------------

                req_body = inject_system_prompt(
                    path_only,
                    req_body,
                    system_prompt,
                    system_prompt_mode,
                )

                # --------------------------------------------
                # Forward headers
                # --------------------------------------------

                headers = {
                    key: value
                    for key, value in self.headers.items()
                    if key.lower()
                    not in self.HOP_BY_HOP_HEADERS
                    and key.lower()
                    not in {
                        "host",
                        "content-length",
                        "transfer-encoding",
                    }
                }

                if req_body is not None:

                    headers["Content-Length"] = str(
                        len(req_body)
                    )

                # --------------------------------------------
                # Proxy request
                # --------------------------------------------

                url = (
                    f"{backend_url}{self.path}"
                )

                req = urllib.request.Request(
                    url,
                    data=req_body,
                    headers=headers,
                    method=self.command,
                )

                try:

                    with urllib.request.urlopen(
                        req,
                        timeout=float(
                            proxy_timeout_seconds
                        ),
                    ) as resp:

                        touch()

                        self._send_upstream_response(
                            resp
                        )

                except urllib.error.HTTPError as err:

                    try:
                        self._send_http_error(err)
                    finally:
                        err.close()

                except (
                    BrokenPipeError,
                    ConnectionResetError,
                    ConnectionAbortedError,
                ):

                    logger.debug(
                        "Клиент отключился: %s",
                        self.path,
                    )

                    self.close_connection = True

                except (
                    TimeoutError,
                    urllib.error.URLError,
                ) as exc:

                    logger.warning(
                        "Proxy error %s: %s",
                        self.path,
                        exc,
                    )

                    try:

                        self._send_json(
                            502,
                            {
                                "error": f"Proxy error: {exc}"
                            },
                        )

                    except Exception:
                        self.close_connection = True

                except OSError as exc:

                    if isinstance(
                        exc,
                        (
                            BrokenPipeError,
                            ConnectionResetError,
                        ),
                    ):

                        self.close_connection = True
                        return

                    logger.exception("Ошибка прокси.")
                    self.close_connection = True

                except Exception:

                    logger.exception(
                        "Непредвиденная ошибка прокси."
                    )

                    self.close_connection = True

            finally:

                request_leave()

        # ----------------------------------------------------
        # HTTP methods
        # ----------------------------------------------------

        def do_GET(self) -> None:
            self._handle()

        def do_POST(self) -> None:
            self._handle()

        def do_PUT(self) -> None:
            self._handle()

        def do_PATCH(self) -> None:
            self._handle()

        def do_DELETE(self) -> None:
            self._handle()

        def do_OPTIONS(self) -> None:
            self._handle()

        def do_HEAD(self) -> None:
            self._handle()

        def log_message(
            self,
            fmt: str,
            *args: Any,
        ) -> None:
            return

    # ========================================================
    # Startup
    # ========================================================

    logger.info(
        "Выбранный backend при старте Manager: %s (state=%s, DEFAULT_ENGINE=%s).",
        selected_engine,
        manager_state_file,
        "strata (fixed startup default)",
    )

    # Do not auto-attach to or launch an inference backend on Manager startup.
    # The browser selection page is the explicit entry point. Stop a leftover
    # managed llamAmpere container so a previous session cannot keep occupying
    # VRAM while the user is choosing a backend/model.
    backend_started = False
    try:
        if not llama_backend.stop(stop_timeout_seconds):
            logger.warning("Не удалось остановить оставшийся контейнер llamAmpere при старте Manager.")
        else:
            logger.info("Автозапуск backend отключён; ожидаем выбор модели в браузере.")
    except Exception:
        logger.exception("Не удалось проверить/остановить оставшийся контейнер llamAmpere.")

    threading.Thread(
        target=idle_watcher,
        daemon=True,
        name="strata-idle-watcher",
    ).start()

    httpd = ThreadingHTTPServer(
        (
            listen_host,
            listen_port,
        ),
        Handler,
    )

    def handle_sigterm(
        signum: int,
        frame: Any,
    ) -> None:

        logger.info(
            "Получен сигнал SIGTERM (%s).",
            signum,
        )

        shutdown_event.set()

        threading.Thread(
            target=httpd.shutdown,
            daemon=True,
        ).start()

    signal.signal(
        signal.SIGTERM,
        handle_sigterm,
    )

    try:

        try:
            public_url = start_ngrok_tunnel(
                listen_port,
                env_map=env_map,
            )
        except Exception:
            # Public tunnelling is optional: a failed ngrok connection must
            # never prevent the local Manager/API from starting.
            public_url = None
            logger.exception(
                "Не удалось запустить ngrok. Strata Manager продолжит работу "
                "без публичного туннеля."
            )

        logger.info("=" * 60)
        logger.info("Strata Manager запущен.")

        logger.info(
            "Proxy: http://%s:%s",
            listen_host,
            listen_port,
        )

        logger.info(
            "Backend: %s",
            backend_url,
        )

        logger.info(
            "Model: %s",
            strata_settings["model_path"],
        )

        logger.info(
            "Preset: %s",
            strata_settings["preset"],
        )

        logger.info("Drafting: OFF")

        logger.info(
            "Auto-unload: %s sec",
            idle_seconds,
        )

        logger.info(
            "System prompt mode: %s",
            system_prompt_mode,
        )

        logger.info(
            "System prompt: %s chars",
            len(system_prompt),
        )

        if public_url:
            logger.info(
                "Public URL: %s",
                public_url,
            )

        logger.info("=" * 60)

        httpd.serve_forever()

    finally:

        shutdown_event.set()

        logger.info(
            "Завершение Strata Manager..."
        )

        httpd.server_close()

        try:
            stop_ngrok_tunnel(public_url)
        except Exception:
            logger.exception(
                "Ошибка остановки ngrok; продолжаем штатное завершение Manager."
            )

        # Дожидаемся завершения активных запросов.
        deadline = (
            time.monotonic()
            + stop_timeout_seconds
        )

        while time.monotonic() < deadline:

            with state_lock:
                active = active_requests

            if active == 0:
                break

            logger.info(
                "Ожидаем завершения запросов: %s",
                active,
            )

            time.sleep(1)

        with state_lock:
            active = active_requests

        # Container shutdown is a hard boundary: do not leave the detached
        # Strata engine alive when Docker is stopping this container.
        stop_backend(manual=False, force=True)
