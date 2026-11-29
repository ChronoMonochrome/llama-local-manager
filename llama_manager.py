#!/usr/bin/env python3
from __future__ import annotations

import http.server
import json
import logging
import os
from pathlib import Path
import shlex
import socketserver
import subprocess
import threading
import time
from typing import Any
import urllib.error
import urllib.request

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("llama-manager")

try:
    from pyngrok import ngrok  # type: ignore
    ngrok.kill()
except ImportError:  # pragma: no cover
    ngrok = None  # type: ignore


DEFAULT_BASE_DIR = Path("/media/chrono/a2234bb0-fba0-4d65-a4a9-edb7e4f20491/AI")


def _parse_bool(val: str | bool | None, default: bool = True) -> bool:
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


def _parse_int(env_map: dict[str, str], key: str, default: int) -> int:
    raw = (env_map.get(key) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Некорректное целое значение %s=%r, используем %s",
            key, raw, default,
        )
        return default


def load_env_map() -> dict[str, str]:
    env_map: dict[str, str] = {}
    env_path = Path.cwd() / ".env"

    if env_path.is_file():
        logger.info("Загружаем переменные из %s", env_path)
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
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

            if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
                val = val[1:-1]

            # Последнее значение в .env имеет приоритет.
            env_map[key] = val

    # Явно переданные переменные окружения имеют приоритет над .env.
    env_map.update(os.environ)
    return env_map


def find_first(root: Path, pattern: str) -> Path | None:
    if not root.is_dir():
        return None
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            if Path(fn).match(pattern):
                return Path(dirpath) / fn
    return None


def build_llama_command(
    env_map: dict[str, str],
    backend_host: str,
    backend_port: int,
) -> tuple[list[str], Path]:
    base_dir = Path(
        (env_map.get("BASE_DIR") or str(DEFAULT_BASE_DIR)).strip()
    ).expanduser()
    model_dir_name = (
        env_map.get("MODEL_DIR_NAME") or "Qwen-3.8-Flash-UC-Orca"
    ).strip()
    llama_server_rel = Path(
        (env_map.get("LLAMA_SERVER_REL") or
         "llama.cpp/build/bin/llama-server").strip()
    )
    model_pattern = (
        env_map.get("MODEL_PATTERN") or "*00001-of-00002.gguf"
    ).strip()
    mmproj_pattern = (
        env_map.get("MMPROJ_PATTERN") or
        "mmproj-Qwen3.8-Flash-Next-BF16.gguf"
    ).strip()

    model_dir = base_dir / model_dir_name
    server_bin = (
        llama_server_rel
        if llama_server_rel.is_absolute()
        else base_dir / llama_server_rel
    )

    if not server_bin.is_file():
        raise FileNotFoundError(f"Не найден бинарник llama-server: {server_bin}")

    model_path = find_first(model_dir, model_pattern)
    if model_path is None:
        raise FileNotFoundError(
            f"Не найден основной GGUF-файл модели по маске {model_pattern}"
        )

    mmproj_path = find_first(model_dir, mmproj_pattern)
    if mmproj_path is None:
        raise FileNotFoundError(
            f"Не найден файл mmproj по маске {mmproj_pattern}"
        )

    ngl = _parse_int(env_map, "NGL", 99)
    cmoe = _parse_bool(env_map.get("CMOE"), default=True)
    moe_cache_mib = _parse_int(env_map, "MOE_CACHE_MIB", 5056)
    moe_cache_cpu_share = _parse_int(env_map, "MOE_CACHE_CPU_SHARE", 0)
    flash_attn = (env_map.get("FLASH_ATTN") or "on").strip()
    cache_type_k = (env_map.get("CACHE_TYPE_K") or "q4_0").strip()
    cache_type_v = (env_map.get("CACHE_TYPE_V") or "q4_0").strip()
    ctx_size = _parse_int(env_map, "CTX_SIZE", 65536)
    batch_size = _parse_int(env_map, "BATCH_SIZE", 512)
    ubatch_size = _parse_int(env_map, "UBATCH_SIZE", 512)
    threads = _parse_int(env_map, "THREADS", 6)
    threads_batch = _parse_int(env_map, "THREADS_BATCH", 6)
    parallel = _parse_int(env_map, "PARALLEL", 1)
    no_reasoning_preserve = _parse_bool(
        env_map.get("NO_REASONING_PRESERVE"), default=True
    )
    reasoning_budget = _parse_int(env_map, "REASONING_BUDGET", 2048)
    load_mode = (env_map.get("LOAD_MODE") or "mmap").strip()
    lazy_mode = (env_map.get("LAZY_MODE") or "on").strip()
    image_min_tokens = _parse_int(env_map, "IMAGE_MIN_TOKENS", 1024)
    llama_api_key = (env_map.get("LLAMA_API_KEY") or "").strip()
    extra_args_raw = (env_map.get("LLAMA_EXTRA_ARGS") or "").strip()

    prompt_cache_dir = Path(
        (env_map.get("PROMPT_CACHE_DIR") or "").strip()
        or str(base_dir / ".cache" / "llamampere" / "prompt-cache")
    ).expanduser()

    if not prompt_cache_dir.is_absolute():
        prompt_cache_dir = base_dir / prompt_cache_dir

    prompt_cache_dir.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [
        str(server_bin),
        "-m", str(model_path),
        "--mmproj", str(mmproj_path),
        "--image-min-tokens", str(image_min_tokens),
        "-ngl", str(ngl),
    ]

    if cmoe:
        cmd.append("-cmoe")

    cmd.extend([
        "--moe-cache-mib", str(moe_cache_mib),
        "--moe-cache-cpu-share", str(moe_cache_cpu_share),
        "--cache-disk-path", str(prompt_cache_dir),
        "-fa", flash_attn,
        "-ctk", cache_type_k,
        "-ctv", cache_type_v,
        "-c", str(ctx_size),
        "-b", str(batch_size),
        "-ub", str(ubatch_size),
        "-t", str(threads),
        "-tb", str(threads_batch),
        "--parallel", str(parallel),
    ])

    if no_reasoning_preserve:
        cmd.append("--no-reasoning-preserve")

    cmd.extend([
        "--reasoning-budget", str(reasoning_budget),
        "-lm", load_mode,
        "--lazy-mode", lazy_mode,
        "--host", backend_host,
        "--port", str(backend_port),
    ])

    if llama_api_key:
        cmd.extend(["--api-key", llama_api_key])

    if extra_args_raw:
        cmd.extend(shlex.split(extra_args_raw))

    return cmd, base_dir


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
        logger.info("ngrok туннель отключён настройкой.")
        return None

    token = (src.get("NGROK_TOKEN") or "").strip()
    static_domain = (
        src.get("NGROK_STATIC_DOMAIN") or src.get("STATIC_URL") or ""
    ).strip()

    if not token:
        logger.info("NGROK_TOKEN не задан — запуск туннеля пропущен.")
        return None

    if ngrok is None:
        logger.warning("Пакет pyngrok не установлен — запуск туннеля пропущен.")
        return None

    try:
        ngrok.set_auth_token(token)
    except Exception as exc:
        # Уже сохранённый authtoken не мешает запуску туннеля.
        logger.warning("Не удалось установить NGROK_TOKEN: %s", exc)

    try:
        connect_kwargs: dict[str, Any] = {}
        if static_domain:
            connect_kwargs["url"] = static_domain

        tunnel = ngrok.connect(int(port), **connect_kwargs)
        public_url = getattr(tunnel, "public_url", None) or str(tunnel)
        logger.info(
            "ngrok туннель активен: %s -> 127.0.0.1:%s",
            public_url, port,
        )
        return public_url
    except Exception as exc:
        logger.error("Ошибка запуска ngrok туннеля: %s", exc)
        return None


def stop_ngrok_tunnel(public_url: str | None = None) -> None:
    if ngrok is None:
        return
    try:
        if public_url:
            ngrok.disconnect(public_url)
        else:
            ngrok.kill()
        logger.info("ngrok туннель остановлен.")
    except Exception:
        pass


def main() -> None:
    env_map = load_env_map()

    listen_host = (env_map.get("LISTEN_HOST") or "127.0.0.1").strip()
    listen_port = _parse_int(env_map, "LISTEN_PORT", 8080)
    backend_host = (env_map.get("BACKEND_HOST") or "127.0.0.1").strip()
    backend_port = _parse_int(env_map, "BACKEND_PORT", 18080)
    idle_seconds = _parse_int(env_map, "IDLE_SECONDS", 900)
    idle_check_interval = _parse_int(env_map, "IDLE_CHECK_INTERVAL", 15)
    health_timeout_seconds = _parse_int(
        env_map, "HEALTH_TIMEOUT_SECONDS", 300
    )
    stop_timeout_seconds = _parse_int(
        env_map, "STOP_TIMEOUT_SECONDS", 15
    )
    proxy_timeout_seconds = _parse_int(
        env_map, "PROXY_TIMEOUT_SECONDS", 600
    )
    default_model_id = (
        env_map.get("DEFAULT_MODEL_ID") or "qwen3.8-flash"
    ).strip()

    backend_url = f"http://{backend_host}:{backend_port}"

    lock = threading.Lock()
    proc: subprocess.Popen[bytes] | None = None
    last_activity = time.monotonic()
    unloaded_manually = False

    def touch() -> None:
        nonlocal last_activity
        with lock:
            last_activity = time.monotonic()

    def is_running() -> bool:
        return proc is not None and proc.poll() is None

    def is_healthy() -> bool:
        try:
            with urllib.request.urlopen(
                f"{backend_url}/health", timeout=1.0
            ) as resp:
                return resp.status == 200
        except Exception:
            return False

    def stop_backend(manual: bool = False) -> bool:
        nonlocal proc, unloaded_manually
        with lock:
            if manual:
                unloaded_manually = True

            if proc is not None and proc.poll() is None:
                logger.info("Выгружаем llama-server (PID %s)...", proc.pid)
                proc.terminate()
                try:
                    proc.wait(timeout=stop_timeout_seconds)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                proc = None
                return True

            proc = None
            return False

    def ensure_backend() -> None:
        nonlocal proc, unloaded_manually

        with lock:
            unloaded_manually = False
            if not is_running():
                cmd, cwd_path = build_llama_command(
                    env_map, backend_host, backend_port
                )

                logger.info(
                    "Запускаем llama-server на %s:%s...",
                    backend_host, backend_port,
                )

                child_env = os.environ.copy()
                logger.info(f"os.environ = {str(child_env)}")
                child_env.update(env_map)

                proc = subprocess.Popen(
                    cmd,
                    cwd=str(cwd_path),
                    env=child_env,
                )

        deadline = time.monotonic() + float(health_timeout_seconds)
        while time.monotonic() < deadline:
            touch()
            if is_healthy():
                touch()
                return
            time.sleep(0.5)

        raise RuntimeError("llama-server did not become healthy in time")

    def idle_watcher() -> None:
        while True:
            time.sleep(max(1, idle_check_interval))
            with lock:
                active = is_running()
                elapsed = time.monotonic() - last_activity

            if active and elapsed >= idle_seconds:
                logger.info(
                    "Простой %.0f сек >= %s сек — автовыгрузка.",
                    elapsed, idle_seconds,
                )
                stop_backend(manual=False)

    class ThreadingHTTPServer(
        socketserver.ThreadingMixIn,
        http.server.HTTPServer,
    ):
        daemon_threads = True
        allow_reuse_address = True

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        # Заголовки, которые нельзя бездумно пересылать между HTTP-соединениями.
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

        def _is_local_request(self) -> bool:
            ip = (self.client_address[0] or "").strip()
            return ip in {
                "127.0.0.1",
                "::1",
                "::ffff:127.0.0.1",
            }

        def _send_json(
            self,
            status_code: int,
            payload: dict[str, Any],
        ) -> None:
            body = json.dumps(
                payload, ensure_ascii=False
            ).encode("utf-8")

            self.send_response(status_code)
            self.send_header(
                "Content-Type", "application/json; charset=utf-8"
            )
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()

            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_upstream_response(self, resp: Any) -> None:
            """
            Пересылает ответ backend, сохраняя HTTP-фрейминг.

            Если backend прислал Content-Length, сохраняем его.
            Если длина неизвестна (например, SSE/streaming), используем
            close-delimited response: Connection: close.
            urllib сам снимает chunked-фрейминг upstream, поэтому
            Transfer-Encoding от backend пересылать нельзя.
            """
            content_length = resp.headers.get("Content-Length")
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
                self.send_header("Content-Length", content_length)
            elif not no_body_status:
                # Ответ без длины завершится закрытием downstream-соединения.
                self.send_header("Connection", "close")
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

        def _send_http_error(self, err: urllib.error.HTTPError) -> None:
            data = err.read()
            self.send_response(err.code)

            for key, value in err.headers.items():
                key_lower = key.lower()
                if key_lower in self.HOP_BY_HOP_HEADERS:
                    continue
                if key_lower == "content-length":
                    continue
                self.send_header(key, value)

            self.send_header("Content-Length", str(len(data)))
            self.end_headers()

            if self.command != "HEAD" and data:
                self.wfile.write(data)

        def _handle(self) -> None:
            nonlocal unloaded_manually

            path_only = self.path.split("?", 1)[0]

            wake_paths = {
                "/",
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/responses",
                "/chat/completions",
                "/completion",
            }

            if path_only in ("/unload", "/admin/unload"):
                #if not self._is_local_request():
                #    self._send_json(
                #        403,
                #        {"error": "Unload is allowed only from localhost"},
                #    )
                #    return

                stopped = stop_backend(manual=True)
                self._send_json(200, {
                    "status": (
                        "unloaded" if stopped else "already_unloaded"
                    ),
                    "unloaded": stopped,
                })
                return

            with lock:
                is_manual_hold = unloaded_manually and not is_running()

            is_wake_request = (
                (
                    path_only == "/"
                    and self.command in ("GET", "HEAD")
                )
                or path_only in wake_paths
                or (
                    self.command == "POST"
                    and path_only.startswith("/v1/")
                )
            )

            if not is_wake_request and is_manual_hold:
                if path_only == "/v1/models":
                    self._send_json(200, {
                        "object": "list",
                        "data": [{
                            "id": default_model_id,
                            "object": "model",
                        }],
                    })
                else:
                    self._send_json(503, {
                        "status": "unloaded",
                        "error": "Model is unloaded",
                    })
                return

            try:
                ensure_backend()
            except Exception as exc:
                logger.exception("Не удалось запустить backend")
                try:
                    self._send_json(503, {"error": str(exc)})
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            # BaseHTTPRequestHandler не декодирует входящий chunked request.
            # Для обычных браузерных/API-запросов используется Content-Length.
            transfer_encoding = (
                self.headers.get("Transfer-Encoding", "").lower()
            )
            if transfer_encoding and transfer_encoding != "identity":
                self._send_json(
                    501,
                    {"error": "Chunked request bodies are not supported"},
                )
                return

            try:
                length = int(self.headers.get("Content-Length", "0") or "0")
            except ValueError:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return

            if length < 0:
                self._send_json(400, {"error": "Invalid Content-Length"})
                return

            req_body = self.rfile.read(length) if length > 0 else None
            if length > 0 and req_body is not None and len(req_body) != length:
                self._send_json(400, {"error": "Incomplete request body"})
                return

            headers = {
                key: value
                for key, value in self.headers.items()
                if key.lower() not in self.HOP_BY_HOP_HEADERS
                and key.lower() not in {
                    "host",
                    "content-length",
                }
            }

            if req_body is not None:
                headers["Content-Length"] = str(len(req_body))

            url = f"{backend_url}{self.path}"
            req = urllib.request.Request(
                url,
                data=req_body,
                headers=headers,
                method=self.command,
            )

            try:
                with urllib.request.urlopen(
                    req,
                    timeout=float(proxy_timeout_seconds),
                ) as resp:
                    touch()
                    self._send_upstream_response(resp)

            except urllib.error.HTTPError as err:
                try:
                    self._send_http_error(err)
                finally:
                    err.close()

            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                # Клиент закрыл вкладку/соединение во время ответа.
                # Не пытаемся отправить ему второй ответ с кодом 502.
                logger.debug(
                    "Клиент отключился во время передачи %s",
                    self.path,
                )
                self.close_connection = True
                return

            except (TimeoutError, urllib.error.URLError) as exc:
                logger.warning(
                    "Ошибка обращения к backend для %s: %s",
                    self.path, exc,
                )
                # Ошибка могла возникнуть до отправки заголовков или уже
                # во время передачи тела. Второй HTTP-ответ отправлять нельзя.
                if not getattr(self, "_headers_buffer", None):
                    try:
                        self._send_json(
                            502,
                            {"error": f"Proxy error: {exc}"},
                        )
                    except (BrokenPipeError, ConnectionResetError):
                        pass
                else:
                    self.close_connection = True

            except OSError as exc:
                if isinstance(
                    exc,
                    (BrokenPipeError, ConnectionResetError),
                ):
                    self.close_connection = True
                    return

                logger.exception("Ошибка прокси для %s", self.path)
                self.close_connection = True

            except Exception as exc:
                logger.exception("Непредвиденная ошибка прокси для %s", self.path)
                # Если заголовки уже отправлены, ответ 502 поверх них
                # сформировать нельзя.
                self.close_connection = True

            finally:
                touch()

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

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    threading.Thread(
        target=idle_watcher,
        daemon=True,
        name="backend-idle-watcher",
    ).start()

    httpd = ThreadingHTTPServer((listen_host, listen_port), Handler)
    public_url: str | None = None

    try:
        public_url = start_ngrok_tunnel(listen_port, env_map=env_map)
        logger.info(
            "Сервер запущен: http://%s:%s (WebUI на /, API на /v1/...)",
            listen_host, listen_port,
        )
        httpd.serve_forever()
    finally:
        httpd.server_close()
        stop_ngrok_tunnel(public_url)
        stop_backend(manual=False)


if __name__ == "__main__":
    main()
