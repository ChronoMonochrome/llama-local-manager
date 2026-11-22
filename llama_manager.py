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
except ImportError:  # pragma: no cover
    ngrok = None  # type: ignore


DEFAULT_BASE_DIR = Path("/media/chrono/a2234bb0-fba0-4d65-a4a9-edb7e4f20491/AI")


WEBUI_HTML = """<!doctype html>
<html lang="ru">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Qwen Local WebUI</title>
  <style>
    :root {
      --bg: #0f1117;
      --panel: #171a24;
      --panel-2: #1e2330;
      --text: #e6e9f0;
      --muted: #9aa3b8;
      --accent: #4f7cff;
      --border: #2a3042;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: system-ui, -apple-system, sans-serif;
      background: var(--bg);
      color: var(--text);
      display: flex;
      height: 100vh;
      overflow: hidden;
    }
    aside {
      width: 270px;
      background: var(--panel);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      padding: 12px;
      gap: 10px;
    }
    button {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 12px;
      cursor: pointer;
      font-size: 13px;
    }
    button.primary {
      background: var(--accent);
      border-color: var(--accent);
      color: #fff;
      font-weight: 600;
    }
    button:hover { filter: brightness(1.08); }
    .sessions {
      flex: 1;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 6px;
    }
    .session-item {
      display: flex;
      align-items: center;
      justify-content: space-between;
      gap: 6px;
      padding: 8px 10px;
      border-radius: 8px;
      background: transparent;
      border: 1px solid transparent;
      cursor: pointer;
      font-size: 13px;
    }
    .session-item.active {
      background: var(--panel-2);
      border-color: var(--border);
    }
    .session-title {
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
      flex: 1;
    }
    .del-btn {
      padding: 2px 6px;
      font-size: 11px;
      opacity: 0.75;
    }
    main {
      flex: 1;
      display: flex;
      flex-direction: column;
      min-width: 0;
    }
    header {
      padding: 10px 16px;
      border-bottom: 1px solid var(--border);
      background: var(--panel);
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      align-items: center;
      font-size: 12px;
    }
    header label {
      display: flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
    }
    input, select {
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 5px 8px;
      font-size: 12px;
    }
    .messages {
      flex: 1;
      overflow-y: auto;
      padding: 20px;
      display: flex;
      flex-direction: column;
      gap: 14px;
    }
    .msg {
      max-width: 900px;
      width: 100%;
      margin: 0 auto;
      padding: 12px 16px;
      border-radius: 10px;
      line-height: 1.5;
      white-space: pre-wrap;
      word-break: break-word;
      font-size: 14px;
    }
    .msg.user {
      background: #222b45;
      border: 1px solid #33426b;
    }
    .msg.assistant {
      background: var(--panel);
      border: 1px solid var(--border);
    }
    .msg-role {
      font-size: 11px;
      color: var(--muted);
      margin-bottom: 6px;
      text-transform: uppercase;
      letter-spacing: 0.04em;
    }
    .msg img {
      max-width: 280px;
      max-height: 220px;
      border-radius: 8px;
      display: block;
      margin-bottom: 8px;
    }
    .composer-wrap {
      border-top: 1px solid var(--border);
      background: var(--panel);
      padding: 12px 16px;
    }
    .composer {
      max-width: 900px;
      margin: 0 auto;
      display: flex;
      flex-direction: column;
      gap: 8px;
    }
    .row {
      display: flex;
      gap: 8px;
      align-items: flex-end;
    }
    textarea {
      flex: 1;
      resize: vertical;
      min-height: 54px;
      max-height: 220px;
      background: var(--panel-2);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 10px;
      font-family: inherit;
      font-size: 14px;
    }
    .preview {
      display: flex;
      align-items: center;
      gap: 8px;
      font-size: 12px;
      color: var(--muted);
    }
    .preview img {
      height: 44px;
      border-radius: 6px;
    }
  </style>
</head>
<body>
  <aside>
    <button class="primary" id="newChatBtn">+ Новый чат</button>
    <div class="sessions" id="sessionsList"></div>
  </aside>
  <main>
    <header>
      <label>Модель: <select id="modelSelect"></select></label>
      <label>Max tokens: <input id="maxTokensInput" type="number" value="2048" min="64" max="32768" style="width:84px" /></label>
      <label><input id="thinkingToggle" type="checkbox" checked /> Thinking</label>
      <label>System: <input id="systemInput" type="text" placeholder="Опционально..." style="width:220px" /></label>
    </header>
    <div class="messages" id="messagesBox"></div>
    <div class="composer-wrap">
      <div class="composer">
        <div class="preview" id="imgPreviewWrap" style="display:none">
          <img id="imgPreview" alt="preview" />
          <span id="imgName"></span>
          <button type="button" id="clearImgBtn">Убрать</button>
        </div>
        <div class="row">
          <input type="file" id="fileInput" accept="image/*" style="display:none" />
          <button type="button" id="attachBtn" title="Прикрепить изображение">Img</button>
          <textarea id="promptInput" placeholder="Введите сообщение (Enter — отправить, Shift+Enter — новая строка)..."></textarea>
          <button class="primary" id="sendBtn">Отправить</button>
        </div>
      </div>
    </div>
  </main>

  <script>
    const STORAGE_KEY = "qwen_webui_sessions_v1";
    let sessions = JSON.parse(localStorage.getItem(STORAGE_KEY) || "[]");
    let activeId = sessions[0]?.id || null;
    let attachedImageDataUrl = null;
    let attachedImageName = "";
    let busy = false;

    const sessionsList = document.getElementById("sessionsList");
    const messagesBox = document.getElementById("messagesBox");
    const promptInput = document.getElementById("promptInput");
    const sendBtn = document.getElementById("sendBtn");
    const modelSelect = document.getElementById("modelSelect");
    const maxTokensInput = document.getElementById("maxTokensInput");
    const thinkingToggle = document.getElementById("thinkingToggle");
    const systemInput = document.getElementById("systemInput");
    const fileInput = document.getElementById("fileInput");
    const attachBtn = document.getElementById("attachBtn");
    const imgPreviewWrap = document.getElementById("imgPreviewWrap");
    const imgPreview = document.getElementById("imgPreview");
    const imgName = document.getElementById("imgName");
    const clearImgBtn = document.getElementById("clearImgBtn");

    function saveSessions() {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(sessions));
    }

    function getActiveSession() {
      return sessions.find(s => s.id === activeId) || null;
    }

    function ensureSession() {
      if (!getActiveSession()) {
        const id = "chat_" + Date.now();
        const s = { id, title: "Новый чат", messages: [] };
        sessions.unshift(s);
        activeId = id;
        saveSessions();
      }
      return getActiveSession();
    }

    function renderSessions() {
      sessionsList.innerHTML = "";
      for (const s of sessions) {
        const el = document.createElement("div");
        el.className = "session-item" + (s.id === activeId ? " active" : "");
        const title = document.createElement("span");
        title.className = "session-title";
        title.textContent = s.title || "Чат";
        title.onclick = () => { activeId = s.id; renderAll(); };

        const del = document.createElement("button");
        del.className = "del-btn";
        del.textContent = "x";
        del.onclick = (e) => {
          e.stopPropagation();
          sessions = sessions.filter(x => x.id !== s.id);
          if (activeId === s.id) activeId = sessions[0]?.id || null;
          saveSessions();
          renderAll();
        };

        el.appendChild(title);
        el.appendChild(del);
        sessionsList.appendChild(el);
      }
    }

    function renderMessages() {
      messagesBox.innerHTML = "";
      const s = getActiveSession();
      if (!s) return;
      for (const m of s.messages) {
        const box = document.createElement("div");
        box.className = "msg " + m.role;
        const role = document.createElement("div");
        role.className = "msg-role";
        role.textContent = m.role === "user" ? "Вы" : "Модель";
        box.appendChild(role);

        if (m.image) {
          const img = document.createElement("img");
          img.src = m.image;
          box.appendChild(img);
        }
        const textNode = document.createElement("div");
        textNode.textContent = m.content || "";
        box.appendChild(textNode);
        messagesBox.appendChild(box);
      }
      messagesBox.scrollTop = messagesBox.scrollHeight;
    }

    function renderAll() {
      renderSessions();
      renderMessages();
    }

    async function loadModels() {
      try {
        const res = await fetch("/v1/models");
        if (!res.ok) throw new Error("models failed");
        const data = await res.json();
        const ids = (data.data || []).map(x => x.id).filter(Boolean);
        modelSelect.innerHTML = "";
        for (const id of (ids.length ? ids : ["qwen3.8-flash"])) {
          const opt = document.createElement("option");
          opt.value = id;
          opt.textContent = id;
          modelSelect.appendChild(opt);
        }
      } catch (_) {
        modelSelect.innerHTML = '<option value="qwen3.8-flash">qwen3.8-flash</option>';
      }
    }

    function buildApiMessages(s) {
      const out = [];
      const sys = systemInput.value.trim();
      if (sys) out.push({ role: "system", content: sys });
      for (const m of s.messages) {
        if (m.role === "user" && m.image) {
          out.push({
            role: "user",
            content: [
              ...(m.content ? [{ type: "text", text: m.content }] : []),
              { type: "image_url", image_url: { url: m.image } }
            ]
          });
        } else {
          out.push({ role: m.role, content: m.content || "" });
        }
      }
      return out;
    }

    async function sendMessage() {
      if (busy) return;
      const text = promptInput.value.trim();
      if (!text && !attachedImageDataUrl) return;

      const s = ensureSession();
      const userMsg = { role: "user", content: text, image: attachedImageDataUrl || null };
      s.messages.push(userMsg);
      if (s.title === "Новый чат" && text) {
        s.title = text.slice(0, 40);
      }

      const assistantMsg = { role: "assistant", content: "" };
      s.messages.push(assistantMsg);
      saveSessions();

      promptInput.value = "";
      attachedImageDataUrl = null;
      attachedImageName = "";
      fileInput.value = "";
      imgPreviewWrap.style.display = "none";

      busy = true;
      sendBtn.disabled = true;
      renderAll();

      try {
        const payload = {
          model: modelSelect.value || "qwen3.8-flash",
          messages: buildApiMessages(s),
          max_tokens: parseInt(maxTokensInput.value, 10) || 2048,
          stream: true,
          chat_template_kwargs: { enable_thinking: Boolean(thinkingToggle.checked) }
        };

        const resp = await fetch("/v1/chat/completions", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload)
        });

        if (!resp.ok || !resp.body) {
          const errTxt = await resp.text();
          assistantMsg.content = "Ошибка API (" + resp.status + "): " + errTxt;
          saveSessions();
          renderMessages();
          return;
        }

        const reader = resp.body.getReader();
        const decoder = new TextDecoder();
        let buf = "";

        while (true) {
          const { value, done } = await reader.read();
          if (done) break;
          buf += decoder.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop() || "";

          for (const raw of lines) {
            const line = raw.trim();
            if (!line.startsWith("data:")) continue;
            const dataStr = line.slice(5).trim();
            if (dataStr === "[DONE]") continue;
            try {
              const parsed = JSON.parse(dataStr);
              const delta = parsed.choices?.[0]?.delta || {};
              const piece = (delta.content || "") + (delta.reasoning_content || "");
              if (piece) {
                assistantMsg.content += piece;
                saveSessions();
                renderMessages();
              }
            } catch (_) {}
          }
        }
      } catch (err) {
        assistantMsg.content = "Ошибка сети: " + err;
        saveSessions();
        renderMessages();
      } finally {
        busy = false;
        sendBtn.disabled = false;
      }
    }

    document.getElementById("newChatBtn").onclick = () => {
      const id = "chat_" + Date.now();
      sessions.unshift({ id, title: "Новый чат", messages: [] });
      activeId = id;
      saveSessions();
      renderAll();
    };

    attachBtn.onclick = () => fileInput.click();
    fileInput.onchange = () => {
      const f = fileInput.files?.[0];
      if (!f) return;
      const reader = new FileReader();
      reader.onload = () => {
        attachedImageDataUrl = String(reader.result || "");
        attachedImageName = f.name;
        imgPreview.src = attachedImageDataUrl;
        imgName.textContent = f.name;
        imgPreviewWrap.style.display = "flex";
      };
      reader.readAsDataURL(f);
    };
    clearImgBtn.onclick = () => {
      attachedImageDataUrl = null;
      attachedImageName = "";
      fileInput.value = "";
      imgPreviewWrap.style.display = "none";
    };

    sendBtn.onclick = sendMessage;
    promptInput.addEventListener("keydown", (e) => {
      if (e.key === "Enter" && !e.shiftKey) {
        e.preventDefault();
        sendMessage();
      }
    });

    ensureSession();
    renderAll();
    loadModels();
  </script>
</body>
</html>
"""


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
        logger.warning("Некорректное целое значение %s=%r, используем %s", key, raw, default)
        return default


def load_env_map() -> dict[str, str]:
    env_map: dict[str, str] = {}
    candidates = [
        Path.cwd() / ".env",
        DEFAULT_BASE_DIR / ".env",
    ]
    env_path = next((p for p in candidates if p.is_file()), None)
    if env_path is not None:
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
            env_map[key] = val
    for k, v in os.environ.items():
        if k not in env_map:
            env_map[k] = v
    return env_map


def find_first(root: Path, pattern: str) -> Path | None:
    if not root.is_dir():
        return None
    for dirpath, _, filenames in os.walk(root):
        for fn in sorted(filenames):
            if Path(fn).match(pattern):
                return Path(dirpath) / fn
    return None


def build_llama_command(env_map: dict[str, str], backend_host: str, backend_port: int) -> tuple[list[str], Path]:
    base_dir = Path((env_map.get("BASE_DIR") or str(DEFAULT_BASE_DIR)).strip())
    model_dir_name = (env_map.get("MODEL_DIR_NAME") or "Qwen-3.8-Flash-UC-Orca").strip()
    llama_server_rel = Path((env_map.get("LLAMA_SERVER_REL") or "llama.cpp/build/bin/llama-server").strip())
    model_pattern = (env_map.get("MODEL_PATTERN") or "*00001-of-00002.gguf").strip()
    mmproj_pattern = (env_map.get("MMPROJ_PATTERN") or "mmproj-Qwen3.8-Flash-Next-BF16.gguf").strip()

    model_dir = base_dir / model_dir_name
    server_bin = llama_server_rel if llama_server_rel.is_absolute() else (base_dir / llama_server_rel)
    if not server_bin.is_file():
        raise FileNotFoundError(f"Не найден бинарник llama-server: {server_bin}")

    model_path = find_first(model_dir, model_pattern)
    if model_path is None:
        raise FileNotFoundError(f"Не найден основной GGUF-файл модели по маске {model_pattern}")

    mmproj_path = find_first(model_dir, mmproj_pattern)
    if mmproj_path is None:
        raise FileNotFoundError(f"Не найден файл mmproj по маске {mmproj_pattern}")

    ngl = _parse_int(env_map, "NGL", 99)
    cmoe = _parse_bool(env_map.get("CMOE"), default=True)
    moe_cache_mib = _parse_int(env_map, "MOE_CACHE_MIB", 3328)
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
    no_reasoning_preserve = _parse_bool(env_map.get("NO_REASONING_PRESERVE"), default=True)
    reasoning_budget = _parse_int(env_map, "REASONING_BUDGET", 2048)
    load_mode = (env_map.get("LOAD_MODE") or "mmap").strip()
    lazy_mode = (env_map.get("LAZY_MODE") or "on").strip()
    image_min_tokens = _parse_int(env_map, "IMAGE_MIN_TOKENS", 1024)
    llama_api_key = (env_map.get("LLAMA_API_KEY") or "").strip()
    extra_args_raw = (env_map.get("LLAMA_EXTRA_ARGS") or "").strip()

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


def start_ngrok_tunnel(port: int, env_map: dict[str, str] | None = None) -> str | None:
    src = env_map if env_map is not None else {}
    raw_switch = src.get("ENABLE_NGROK") or src.get("NGROK_ENABLED") or src.get("USE_NGROK")
    if not _parse_bool(raw_switch, default=True):
        logger.info("ngrok туннель отключён настройкой.")
        return None

    token = (src.get("NGROK_TOKEN") or "").strip()
    static_domain = (
        src.get("NGROK_STATIC_DOMAIN")
        or src.get("STATIC_URL")
        or ""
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
        logger.warning("Не удалось установить NGROK_TOKEN: %s", exc)

    try:
        connect_kwargs: dict[str, Any] = {}
        if static_domain:
            connect_kwargs["url"] = static_domain
        tunnel = ngrok.connect(int(port), **connect_kwargs)
        public_url = getattr(tunnel, "public_url", None) or str(tunnel)
        logger.info("ngrok туннель активен: %s -> 127.0.0.1:%s", public_url, port)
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
    health_timeout_seconds = _parse_int(env_map, "HEALTH_TIMEOUT_SECONDS", 300)
    stop_timeout_seconds = _parse_int(env_map, "STOP_TIMEOUT_SECONDS", 15)
    proxy_timeout_seconds = _parse_int(env_map, "PROXY_TIMEOUT_SECONDS", 600)
    default_model_id = (env_map.get("DEFAULT_MODEL_ID") or "qwen3.8-flash").strip()

    backend_url = f"http://{backend_host}:{backend_port}"

    lock = threading.Lock()
    proc: subprocess.Popen[bytes] | None = None
    last_activity = 0.0
    unloaded_manually = False

    def touch() -> None:
        nonlocal last_activity
        with lock:
            last_activity = time.monotonic()

    def is_running() -> bool:
        return proc is not None and proc.poll() is None

    def is_healthy() -> bool:
        try:
            with urllib.request.urlopen(f"{backend_url}/health", timeout=1.0) as resp:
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
            last_activity = time.monotonic()
            if not is_running():
                cmd, cwd_path = build_llama_command(env_map, backend_host, backend_port)
                logger.info("Запускаем llama-server на %s:%s...", backend_host, backend_port)
                proc = subprocess.Popen(cmd, cwd=str(cwd_path))
        deadline = time.monotonic() + float(health_timeout_seconds)
        while time.monotonic() < deadline:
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
                logger.info("Простой %.0f сек >= %s сек — автовыгрузка.", elapsed, idle_seconds)
                stop_backend(manual=False)

    class ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def _is_local_request(self) -> bool:
            ip = (self.client_address[0] or "").strip()
            return ip in {"127.0.0.1", "::1", "::ffff:127.0.0.1"}

        def _send_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _send_webui(self) -> None:
            body = WEBUI_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _handle(self) -> None:
            nonlocal unloaded_manually
            path_only = self.path.split("?", 1)[0]

            wake_paths = {
                "/v1/chat/completions",
                "/v1/completions",
                "/v1/responses",
                "/chat/completions",
                "/completion",
            }

            if path_only == "/" and self.command in ("GET", "HEAD"):
                try:
                    ensure_backend()
                except Exception as exc:
                    self._send_json(503, {"error": str(exc)})
                    return
                self._send_webui()
                return

            if path_only in ("/unload", "/admin/unload"):
                if not self._is_local_request():
                    self._send_json(403, {"error": "Unload is allowed only from localhost"})
                    return
                stopped = stop_backend(manual=True)
                self._send_json(200, {
                    "status": "unloaded" if stopped else "already_unloaded",
                    "unloaded": stopped,
                })
                return

            with lock:
                is_manual_hold = unloaded_manually and not is_running()

            is_inference_request = (
                path_only in wake_paths
                or (self.command == "POST" and path_only.startswith("/v1/"))
            )

            if not is_inference_request and is_manual_hold:
                if path_only == "/v1/models":
                    self._send_json(200, {
                        "object": "list",
                        "data": [{"id": default_model_id, "object": "model"}],
                    })
                else:
                    self._send_json(503, {"status": "unloaded", "error": "Model is unloaded"})
                return

            try:
                ensure_backend()
            except Exception as exc:
                self._send_json(503, {"error": str(exc)})
                return

            length = int(self.headers.get("Content-Length", "0") or "0")
            req_body = self.rfile.read(length) if length > 0 else None

            headers = {
                k: v for k, v in self.headers.items()
                if k.lower() not in ("host", "connection", "transfer-encoding", "content-length")
            }
            if req_body is not None:
                headers["Content-Length"] = str(len(req_body))

            url = f"{backend_url}{self.path}"
            req = urllib.request.Request(url, data=req_body, headers=headers, method=self.command)

            try:
                with urllib.request.urlopen(req, timeout=float(proxy_timeout_seconds)) as resp:
                    touch()
                    self.send_response(resp.status)
                    for k, v in resp.getheaders():
                        if k.lower() in ("transfer-encoding", "connection", "content-length"):
                            continue
                        self.send_header(k, v)
                    self.end_headers()
                    if self.command == "HEAD":
                        return
                    while True:
                        chunk = resp.read(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        touch()
            except urllib.error.HTTPError as err:
                data = err.read()
                self.send_response(err.code)
                for k, v in err.headers.items():
                    if k.lower() in ("transfer-encoding", "connection", "content-length"):
                        continue
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                if self.command != "HEAD":
                    self.wfile.write(data)
            except Exception as exc:
                self._send_json(502, {"error": f"Proxy error: {exc}"})
            finally:
                touch()

        def do_GET(self): self._handle()
        def do_POST(self): self._handle()
        def do_PUT(self): self._handle()
        def do_DELETE(self): self._handle()
        def do_OPTIONS(self): self._handle()
        def do_HEAD(self): self._handle()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    threading.Thread(target=idle_watcher, daemon=True).start()
    httpd = ThreadingHTTPServer((listen_host, listen_port), Handler)
    public_url: str | None = None
    try:
        public_url = start_ngrok_tunnel(listen_port, env_map=env_map)
        logger.info("Сервер запущен: http://%s:%s (WebUI на /, API на /v1/...)", listen_host, listen_port)
        httpd.serve_forever()
    finally:
        stop_ngrok_tunnel(public_url)
        stop_backend(manual=False)


if __name__ == "__main__":
    main()
