
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

logger = logging.getLogger("moe-cache-tune")

# Тестируем только вариант 4:
# большой MoE cache + CPU share = 0.
CPU_SHARE = 0.0

N_PREDICT = 1024
PROMPT = (
    "The lighthouse keeper had kept a logbook for thirty-one years, "
    "and in all that time he had never once written down a lie. "
    "So when the ship appeared on the horizon on the first calm morning "
    "of October, with no flag, no lights and no one on deck, "
    "he sat at his small wooden table for a long while before he picked up "
    "the pen. Below him the sea was flat and grey, and the gulls had gone "
    "quiet. He wrote the date, the hour and the direction of the wind, "
    "and then he stopped, because the next line would have to say what "
    "he had seen, and he was no longer sure that he had seen it at all. "
    "This is what he finally wrote:"
)


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

def load_env_map(env_path: str) -> dict[str, str]:
    env_map: dict[str, str] = {}
    path = Path(env_path).expanduser()

    if path.is_file():
        logger.info("Loading configuration from %s", path)

        for raw_line in path.read_text(encoding="utf-8").splitlines():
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

    # Environment variables override .env.
    env_map.update(os.environ)

    return env_map


def parse_bool(value: str | None, default: bool = True) -> bool:
    if value is None:
        return default

    value = value.strip().lower()

    if value in {"1", "true", "yes", "on", "y", "да"}:
        return True

    if value in {"0", "false", "no", "off", "n", "нет"}:
        return False

    return default


def parse_int(
    env: dict[str, str],
    key: str,
    default: int,
) -> int:
    raw = (env.get(key) or "").strip()

    if not raw:
        return default

    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "Invalid integer %s=%r, using %s",
            key, raw, default,
        )
        return default


def find_first(root: Path, pattern: str) -> Path:
    if not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    for dirpath, _, filenames in os.walk(root):
        for filename in sorted(filenames):
            if Path(filename).match(pattern):
                return Path(dirpath) / filename

    raise FileNotFoundError(
        f"Cannot find {pattern} in {root}"
    )


def build_command_from_env(
    env: dict[str, str],
) -> tuple[list[str], Path, int]:
    base_dir = Path(
        env.get("BASE_DIR", str(Path.cwd()))
    ).expanduser()

    model_dir_name = (
        env.get("MODEL_DIR_NAME")
        or "Qwen-3.8-Flash-UC-Orca"
    ).strip()

    server_rel = Path(
        env.get(
            "LLAMA_SERVER_REL",
            "llama.cpp/build/bin/llama-server",
        ).strip()
    )

    server = (
        server_rel
        if server_rel.is_absolute()
        else base_dir / server_rel
    )

    if not server.is_file():
        raise FileNotFoundError(
            f"llama-server not found: {server}"
        )

    model_dir = base_dir / model_dir_name

    model = find_first(
        model_dir,
        env.get(
            "MODEL_PATTERN",
            "*00001-of-00002.gguf",
        ).strip(),
    )

    mmproj = find_first(
        model_dir,
        env.get(
            "MMPROJ_PATTERN",
            "mmproj-Qwen3.8-Flash-Next-BF16.gguf",
        ).strip(),
    )

    prompt_cache_dir = Path(
        env.get(
            "PROMPT_CACHE_DIR",
            str(base_dir / ".cache" / "llamampere" / "prompt-cache"),
        ).strip()
    ).expanduser()

    if not prompt_cache_dir.is_absolute():
        prompt_cache_dir = base_dir / prompt_cache_dir

    prompt_cache_dir.mkdir(parents=True, exist_ok=True)

    # Вариант 4 использует MOE_CACHE_MIB из .env.
    # CPU share принудительно устанавливается в 0.
    moe_cache_mib = parse_int(
        env,
        "MOE_CACHE_MIB",
        5056,
    )

    if moe_cache_mib <= 0:
        raise ValueError("MOE_CACHE_MIB must be greater than zero")

    ngl = parse_int(env, "NGL", 99)

    cmoe = parse_bool(
        env.get("CMOE"),
        default=True,
    )

    flash_attn = (
        env.get("FLASH_ATTN") or "on"
    ).strip()

    cache_type_k = (
        env.get("CACHE_TYPE_K") or "q4_0"
    ).strip()

    cache_type_v = (
        env.get("CACHE_TYPE_V") or "q4_0"
    ).strip()

    ctx_size = parse_int(env, "CTX_SIZE", 65536)
    batch_size = parse_int(env, "BATCH_SIZE", 512)
    ubatch_size = parse_int(env, "UBATCH_SIZE", 512)

    threads = parse_int(env, "THREADS", 6)
    threads_batch = parse_int(env, "THREADS_BATCH", 6)
    parallel = parse_int(env, "PARALLEL", 1)

    image_min_tokens = parse_int(
        env,
        "IMAGE_MIN_TOKENS",
        1024,
    )

    no_reasoning_preserve = parse_bool(
        env.get("NO_REASONING_PRESERVE"),
        default=True,
    )

    reasoning_budget = parse_int(
        env,
        "REASONING_BUDGET",
        2048,
    )

    load_mode = (
        env.get("LOAD_MODE") or "mmap"
    ).strip()

    lazy_mode = (
        env.get("LAZY_MODE") or "on"
    ).strip()

    llama_api_key = (
        env.get("LLAMA_API_KEY") or ""
    ).strip()

    extra_args_raw = (
        env.get("LLAMA_EXTRA_ARGS") or ""
    ).strip()

    cmd = [
        str(server),

        "-m", str(model),
        "-ngl", str(ngl),
    ]

    if cmoe:
        cmd.append("-cmoe")

    cmd.extend([
        "--moe-cache-mib", str(moe_cache_mib),
        "--moe-cache-cpu-share", str(CPU_SHARE),

        #"--cache-disk-path", str(prompt_cache_dir),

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
    ])

    if llama_api_key:
        cmd.extend([
            "--api-key", llama_api_key,
        ])

    if extra_args_raw:
        cmd.extend(shlex.split(extra_args_raw))

    return cmd, model, moe_cache_mib


# ---------------------------------------------------------------------
# HTTP
# ---------------------------------------------------------------------

def http(
    port: int,
    endpoint: str,
    body: dict | None = None,
    timeout: int = 3600,
) -> dict:
    data = (
        json.dumps(body).encode()
        if body is not None
        else None
    )

    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{endpoint}",
        data=data,
        headers={
            "Content-Type": "application/json",
        },
    )

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read())


# ---------------------------------------------------------------------
# Cache statistics
# ---------------------------------------------------------------------

def cache_stats(log: str) -> dict:
    result = {
        "hits": 0,
        "misses": 0,
        "cpu": 0,
        "up_mib": 0.0,
    }

    pattern = (
        r"llama_moe_cache: ubatch .. 8: "
        r"hits = (\d+), "
        r"misses = (\d+)"
        r"(?: \((\d+) on the CPU\))?, "
        r"hit rate = [0-9.]+%, "
        r"uploaded = ([0-9.]+) MiB"
    )

    for match in re.finditer(pattern, log):
        result["hits"] += int(match.group(1))
        result["misses"] += int(match.group(2))
        result["cpu"] += int(match.group(3) or 0)
        result["up_mib"] += float(match.group(4))

    total = result["hits"] + result["misses"]

    result["hit_rate"] = (
        100.0 * result["hits"] / total
        if total
        else 0.0
    )

    return result


# ---------------------------------------------------------------------
# Server execution
# ---------------------------------------------------------------------

def run_server(
    cmd: list[str],
    out: str,
    mib: int,
    n_predict: int,
    seed: int,
    server_env: dict[str, str],
) -> dict:
    os.makedirs(out, exist_ok=True)

    base = os.path.join(
        out,
        f"run-{mib}-{CPU_SHARE:g}",
    )

    json_path = base + ".json"
    log_path = base + ".log"

    # Reuse completed run.
    if os.path.isfile(json_path):
        with open(json_path, encoding="utf-8") as f:
            result = json.load(f)

        logger.info("Reusing previous run: %s", json_path)
        return result

    # Select an available local port.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    args = cmd + [
        "--host", "127.0.0.1",
        "--port", str(port),
        "-lv", "4",
    ]

    logger.info("Starting llama-server...")
    logger.info("Cache: %s MiB", mib)
    logger.info("CPU share: %s", CPU_SHARE)
    logger.info("Port: %s", port)

    timings = []

    for attempt in range(2):
        with open(log_path, "w", encoding="utf-8") as log:
            logger.info(
                "MTP_UPDATE_KV_ONLY=%r",
                server_env.get("LLAMA_MTP_UPDATE_KV_ONLY"),
            )
            proc = subprocess.Popen(
                args,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=server_env,
            )

        try:
            # Wait for server readiness.
            deadline = time.monotonic() + 1800

            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    sys.exit(
                        f"llama-server exited ({proc.returncode}), "
                        f"see {log_path}"
                    )

                try:
                    health = http(
                        port,
                        "/health",
                        timeout=5,
                    )

                    if health.get("status") == "ok":
                        break

                except Exception:
                    pass

                time.sleep(1)

            else:
                raise TimeoutError(
                    "llama-server did not become healthy in time"
                )

            props = http(port, "/props")

            n_ctx = props[
                "default_generation_settings"
            ]["n_ctx"]

            n = min(
                n_predict,
                n_ctx - 256,
            )

            if n <= 0:
                raise RuntimeError(
                    f"Invalid context size: {n_ctx}"
                )

            logger.info(
                "Generating %s tokens per request...",
                n,
            )

            timings = []

            for k in range(2):
                response = http(
                    port,
                    "/completion",
                    {
                        "prompt": PROMPT,
                        "n_predict": n,
                        "ignore_eos": True,
                        "cache_prompt": False,
                        "temperature": 0.8,
                        "top_p": 0.95,
                        "seed": seed + k,
                    },
                )

                timings.append(response["timings"])

                tps = timings[-1]["predicted_per_second"]

                logger.info(
                    "Generation %s/2: %.2f t/s",
                    k + 1,
                    tps,
                )

        finally:
            if proc.poll() is None:
                logger.info("Stopping llama-server...")

                proc.send_signal(signal.SIGINT)

                try:
                    proc.wait(timeout=120)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()

        # Retry if the second generation was much slower.
        if (
            timings[1]["predicted_per_second"]
            > timings[0]["predicted_per_second"] / 1.5
            or attempt == 1
        ):
            break

        logger.warning(
            "Second generation was significantly slower. "
            "Retrying because the machine may be busy."
        )

    with open(log_path, encoding="utf-8", errors="replace") as f:
        log_text = f.read()

    result = cache_stats(log_text)

    result.update({
        "mib": mib,
        "share": CPU_SHARE,
        "ms": sum(
            t["predicted_ms"]
            for t in timings
        ),
        "tokens": sum(
            t["predicted_n"]
            for t in timings
        ),
        "generation_1_tps": timings[0]["predicted_per_second"],
        "generation_2_tps": timings[1]["predicted_per_second"],
    })

    result["tps"] = (
        1000.0 * result["tokens"] / result["ms"]
        if result["ms"] > 0
        else 0.0
    )

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False,
        )

    return result


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Tests only MoE cache variant 4: "
            "configured cache size, CPU share 0."
        )
    )

    parser.add_argument(
        "--env",
        default=".env",
        help="Path to .env (default: .env)",
    )

    parser.add_argument(
        "--out",
        default="moe-cache-variant4",
        help="Output directory",
    )

    parser.add_argument(
        "--markdown",
        action="store_true",
        help="Print results in Markdown format",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    env = load_env_map(args.env)

    cmd, model, cache_mib = build_command_from_env(env)

    logger.info("")
    logger.info("=" * 65)
    logger.info("MoE CACHE TEST: VARIANT 4")
    logger.info("=" * 65)
    logger.info("Model: %s", model.name)
    logger.info("Cache: %s MiB", cache_mib)
    logger.info("CPU share: %s", CPU_SHARE)
    logger.info("Output: %s", args.out)
    logger.info("")
    logger.info("Server command:")
    logger.info("%s", shlex.join(cmd))
    logger.info("")

    result = run_server(
        cmd=cmd,
        out=args.out,
        mib=cache_mib,
        n_predict=N_PREDICT,
        seed=1,
        server_env=env
    )

    print()
    print("=" * 65)
    print("RESULT: VARIANT 4")
    print("=" * 65)

    print(f"Model:          {model.name}")
    print(f"Cache:          {result['mib']} MiB")
    print(f"CPU share:      {result['share']}")
    print()

    print(
        f"Generation 1:  "
        f"{result['generation_1_tps']:.2f} t/s"
    )

    print(
        f"Generation 2:  "
        f"{result['generation_2_tps']:.2f} t/s"
    )

    print(
        f"Average:       "
        f"{result['tps']:.2f} t/s"
    )

    print()
    print(f"Cache hits:     {result['hits']}")
    print(f"Cache misses:   {result['misses']}")
    print(f"Hit rate:       {result['hit_rate']:.1f}%")
    print(f"CPU experts:    {result['cpu']}")
    print(f"Uploaded:       {result['up_mib']:.1f} MiB")
    print()
    print(f"Results saved:  {args.out}/run-{cache_mib}-0.json")
    print("=" * 65)


if __name__ == "__main__":
    main()
