from __future__ import annotations

import http.server
import json
import logging
import os
import signal
import socketserver
import subprocess
import threading
import time
from typing import Any
import urllib.error
import urllib.request

from .config import (
    load_env_map,
    _parse_int,
    get_strata_settings,
    get_system_prompt_settings,
    write_strata_defaults,
    configure_refusal_projection,
)
from .ngrok_manager import start_ngrok_tunnel, stop_ngrok_tunnel
from .system_prompt import inject_system_prompt

logger = logging.getLogger("strata-manager")


def main() -> None:

    env_map = load_env_map()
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

    backend_url = (
        f"http://{backend_host}:{backend_port}"
    )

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

    active_requests = 0

    last_activity = time.monotonic()

    public_url: str | None = None

    # --------------------------------------------------------
    # Activity
    # --------------------------------------------------------

    def touch() -> None:
        nonlocal last_activity

        with state_lock:
            last_activity = time.monotonic()

    def request_enter() -> None:
        nonlocal active_requests

        with state_lock:
            active_requests += 1
            last_activity = time.monotonic()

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

        return subprocess.run(
            cmd,
            cwd=str(strata_settings["base_dir"]),
            env={
                **os.environ,
                **env_map,
            },
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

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
    ) -> bool:

        nonlocal backend_started
        nonlocal unloaded_manually

        with backend_lock:

            with state_lock:

                if active_requests > 0:
                    logger.warning(
                        "Нельзя выгрузить Strata: "
                        "%s активных запросов.",
                        active_requests,
                    )
                    return False

                if manual:
                    unloaded_manually = True

                was_started = backend_started

            healthy = is_healthy()

            if not was_started and not healthy:
                logger.info("Strata уже остановлена.")
                return False

            logger.info(
                "Останавливаем Strata, preset=%s...",
                strata_settings["preset"],
            )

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
                    logger.info(
                        "[Strata stop] %s",
                        result.stdout.strip(),
                    )

                if result.stderr.strip():
                    logger.info(
                        "[Strata stop stderr] %s",
                        result.stderr.strip(),
                    )

                if result.returncode != 0:
                    logger.error(
                        "Strata stop завершился с кодом %s",
                        result.returncode,
                    )
                    return False

                deadline = (
                    time.monotonic()
                    + stop_timeout_seconds
                )

                while time.monotonic() < deadline:

                    if not is_healthy():

                        with state_lock:
                            backend_started = False

                        logger.info("Strata остановлена.")
                        return True

                    time.sleep(0.5)

                logger.error(
                    "Strata не перестала отвечать "
                    "после команды остановки."
                )

                return False

            except subprocess.TimeoutExpired:
                logger.error(
                    "Таймаут команды остановки Strata."
                )
                return False

            except Exception:
                logger.exception(
                    "Ошибка остановки Strata."
                )
                return False

    # --------------------------------------------------------
    # Start Strata
    # --------------------------------------------------------
    def ensure_backend(
        allow_manual_wake: bool = False,
    ) -> bool:

        from pathlib import Path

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

            if is_healthy():

                with state_lock:
                    backend_started = True

                touch()
                return True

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

                candidate = Path(
                    custom_model_file
                ).expanduser()

                if not candidate.is_absolute():

                    model_root = (
                        model_path
                        if model_path.is_dir()
                        else model_path.parent
                    )

                    candidate = model_root / candidate

                if not candidate.is_file():
                    raise FileNotFoundError(
                        "Файл пользовательской модели не найден: "
                        f"{candidate}"
                    )

                model_path = candidate

                if not custom_label:
                    custom_label = model_path.stem

                logger.info(
                    "Используется пользовательская модель: %s",
                    model_path,
                )

                logger.info(
                    "Custom label: %s",
                    custom_label,
                )

            # -------------------------------------------------
            # Определение семейства ПОСЛЕ выбора файла модели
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

            logger.info(
                "MTP: %s",
                mtp,
            )

            logger.info(
                "Drafting: %s",
                drafting,
            )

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
            # Настройка refusal projection
            # -------------------------------------------------

            # Qwen4 Q4 Lite 0.1.74 не поддерживает refusal projection.
            # Используем исходный путь каталога моделей для helper.
            configure_refusal_projection(
                env_map,
                str(strata_settings["model_path"]),
            )

            # -------------------------------------------------
            # Сборка команды
            # -------------------------------------------------

            cmd = [
                "launch",
                "--model-path",
                str(model_path),
                "--drafting",
                drafting,
                "--context",
                str(strata_settings["context_size"]),
                "--kv",
                strata_settings["kv_cache"],
            ]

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
                    "--model",
                    qwen4_model,
                    "--family",
                    "qwen4-35b-a3b",
                    "--ple",
                    "q4",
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

                if model_name and not is_qwen4:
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

            logger.info(
                "Команда запуска Strata подготовлена."
            )

            logger.info(
                "Запускаем: %s",
                " ".join(str(arg) for arg in cmd),
            )

            # -------------------------------------------------
            # Запуск Strata
            # -------------------------------------------------

            try:

                result = run_strata_command(
                    cmd,
                    timeout=health_timeout_seconds,
                )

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

                with state_lock:
                    backend_started = False

                raise RuntimeError(
                    "Таймаут запуска Strata."
                )

            except Exception:

                logger.exception("Ошибка запуска Strata.")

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

            # ------------------------------------------------
            # Manual unload
            # ------------------------------------------------

            if path_only in (
                "/unload",
                "/admin/unload",
            ):

                stopped = stop_backend(manual=True)

                if not stopped:

                    with state_lock:
                        active = active_requests

                    if active > 0:

                        self._send_json(
                            409,
                            {
                                "status": "busy",
                                "error": (
                                    "Cannot unload while "
                                    "requests are active."
                                ),
                                "active_requests": active,
                            },
                        )

                        return

                self._send_json(
                    200,
                    {
                        "status": (
                            "unloaded"
                            if stopped
                            else "already_unloaded"
                        ),
                        "unloaded": stopped,
                    },
                )

                return

            # ------------------------------------------------
            # Manual unload protection
            # ------------------------------------------------

            with state_lock:
                manual_hold = unloaded_manually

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
                            "error": "Model is unloaded",
                        },
                    )

                return

            # ------------------------------------------------
            # Protect against idle unload during requests
            # ------------------------------------------------

            request_enter()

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

        public_url = start_ngrok_tunnel(
            listen_port,
            env_map=env_map,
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

        stop_ngrok_tunnel(public_url)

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

        if active == 0:
            stop_backend(manual=False)
        else:
            logger.warning(
                "Остались активные запросы (%s). "
                "Не останавливаем Strata принудительно.",
                active,
            )
