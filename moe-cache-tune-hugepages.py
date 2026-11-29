
#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import re
import shlex
import shutil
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

N_PREDICT = 2048
WARMUP_TOKENS = 128

#THP_MODES = ("madvise", "always", "never")
THP_MODES = ("never", "madvise", "always")
THP_ENABLED = Path(
    "/sys/kernel/mm/transparent_hugepage/enabled"
)
THP_DEFRAG = Path(
    "/sys/kernel/mm/transparent_hugepage/defrag"
)

PERF_EVENTS = (
    "cycles,instructions,dTLB-loads,dTLB-load-misses"
)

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

        for raw_line in path.read_text(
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

    env_map.update(os.environ)
    return env_map


def parse_bool(
    value: str | None,
    default: bool = True,
) -> bool:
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
        raise FileNotFoundError(
            f"Directory not found: {root}"
        )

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

    prompt_cache_dir = Path(
        env.get(
            "PROMPT_CACHE_DIR",
            str(
                base_dir
                / ".cache"
                / "llamampere"
                / "prompt-cache"
            ),
        ).strip()
    ).expanduser()

    if not prompt_cache_dir.is_absolute():
        prompt_cache_dir = base_dir / prompt_cache_dir

    prompt_cache_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    moe_cache_mib = parse_int(
        env,
        "MOE_CACHE_MIB",
        5056,
    )

    if moe_cache_mib <= 0:
        raise ValueError(
            "MOE_CACHE_MIB must be greater than zero"
        )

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
    ])

    if llama_api_key:
        cmd.extend(["--api-key", llama_api_key])

    if extra_args_raw:
        cmd.extend(shlex.split(extra_args_raw))

    return cmd, model, moe_cache_mib

# ---------------------------------------------------------------------
# Transparent Huge Pages
# ---------------------------------------------------------------------

def read_active_mode(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(
            f"THP sysfs file not found: {path}"
        )

    content = path.read_text().strip()
    match = re.search(r"\[([^\]]+)\]", content)

    if not match:
        raise RuntimeError(
            f"Cannot detect active mode in {path}: {content}"
        )

    return match.group(1)


def write_sysfs(path: Path, value: str) -> None:
    """
    Writes a sysfs setting directly.
    The script must be executed as root.
    """

    if os.geteuid() != 0:
        raise PermissionError(
            f"Cannot write {path}: root permissions required. "
            "Run the script using sudo."
        )

    if not path.is_file():
        raise FileNotFoundError(
            f"THP sysfs file not found: {path}"
        )

    try:
        path.write_text(
            value + "\n",
            encoding="ascii",
        )
    except OSError as exc:
        raise RuntimeError(
            f"Cannot set {path}={value}: {exc}"
        ) from exc


def prepare_thp_permissions() -> None:
    if os.geteuid() != 0:
        raise PermissionError(
            "Changing THP requires root permissions. "
            "Run the benchmark using sudo."
        )

    logger.info(
        "Running with root privileges. "
        "THP configuration is accessible."
    )


def set_thp_mode(mode: str) -> None:
    if mode not in THP_MODES:
        raise ValueError(
            f"Unsupported THP mode: {mode}"
        )

    logger.info("Setting THP mode: %s", mode)
    write_sysfs(THP_ENABLED, mode)

    actual = read_active_mode(THP_ENABLED)

    if actual != mode:
        raise RuntimeError(
            f"THP mode mismatch: requested {mode}, got {actual}"
        )


def get_thp_state() -> dict:
    return {
        "enabled": read_active_mode(THP_ENABLED),
        "defrag": read_active_mode(THP_DEFRAG),
    }


# ---------------------------------------------------------------------
# Process memory statistics
# ---------------------------------------------------------------------

def read_smaps_stats(pid: int) -> dict:
    """
    Aggregates huge-page-related fields from /proc/PID/smaps.
    Values are returned in MiB.
    """

    result_kb = {
        "AnonHugePages": 0,
        "FilePmdMapped": 0,
        "ShmemPmdMapped": 0,
        "Private_Hugetlb": 0,
        "Shared_Hugetlb": 0,
        "Rss": 0,
        "Pss": 0,
    }

    path = Path(f"/proc/{pid}/smaps")

    try:
        with path.open(
            "r",
            encoding="utf-8",
            errors="replace",
        ) as f:
            for line in f:
                for key in result_kb:
                    if line.startswith(key + ":"):
                        parts = line.split()

                        if len(parts) >= 2:
                            try:
                                result_kb[key] += int(parts[1])
                            except ValueError:
                                pass
                        break

    except (FileNotFoundError, PermissionError) as exc:
        logger.warning(
            "Cannot read smaps for PID %s: %s",
            pid, exc,
        )

    result = {
        key: round(value / 1024, 2)
        for key, value in result_kb.items()
    }

    return result

def read_perf_result(out: str) -> dict[str, Any]:
    import re

    perf_output = Path(out + ".perf.txt")
    perf_error = Path(out + ".perf-error.txt")

    result: dict[str, Any] = {
        "available": False,
        "raw": "",
        "error": "",
        "events": {},
    }

    if perf_error.exists():
        result["error"] = perf_error.read_text(
            encoding="utf-8",
            errors="replace",
        ).strip()

    if not perf_output.exists():
        if not result["error"]:
            result["error"] = "perf output file does not exist"
        return result

    raw = perf_output.read_text(
        encoding="utf-8",
        errors="replace",
    ).strip()

    result["raw"] = raw

    if not raw:
        if not result["error"]:
            result["error"] = "perf output file is empty"
        return result

    events: dict[str, int | float] = {}

    for line in raw.splitlines():

        # perf может использовать:
        # обычные пробелы, NBSP и узкие NBSP
        line = (
            line.replace("\u202f", "")
                .replace("\u00a0", "")
        )

        match = re.match(
            r"^\s*([\d,]+(?:\.\d+)?)\s+([A-Za-z][A-Za-z0-9_.-]*)",
            line,
        )

        if not match:
            continue

        value_text = match.group(1)
        event = match.group(2)

        if event == "seconds":
            value = float(value_text.replace(",", "."))
        else:
            value = int(value_text.replace(",", ""))

        events[event] = value

    result["events"] = events
    result["available"] = any(
        key != "seconds" for key in events
    )

    if not result["available"] and not result["error"]:
        result["error"] = "No valid performance counters found"

    return result


# ---------------------------------------------------------------------
# Perf statistics
# ---------------------------------------------------------------------




def start_perf(
    pid: int,
    out: str,
) -> subprocess.Popen | None:

    perf = shutil.which("perf")

    if not perf:
        logger.warning(
            "perf not found. TLB statistics will be skipped."
        )
        return None

    if os.geteuid() != 0:
        logger.error(
            "perf must be started as root. "
            "Run the benchmark using sudo."
        )
        return None

    perf_output = out + ".perf.txt"
    perf_error = out + ".perf-error.txt"

    command = [
        perf,
        "stat",
        "-p", str(pid),
        "-e", PERF_EVENTS,
        "-o", perf_output,
    ]

    logger.info(
        "Starting perf: %s",
        shlex.join(command),
    )

    with open(
        perf_error,
        "w",
        encoding="utf-8",
    ) as error_file:

        proc = subprocess.Popen(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=error_file,
            start_new_session=False,
        )

    time.sleep(2)

    if proc.poll() is not None:
        logger.warning(
            "perf exited immediately. Check %s",
            perf_error,
        )
        return None

    logger.info(
        "perf stat started for PID %s (perf PID %s)",
        pid,
        proc.pid,
    )

    return proc




def stop_perf(
    proc: subprocess.Popen | None,
) -> None:

    if proc is None or proc.poll() is not None:
        return

    try:
        # SIGINT отправляется непосредственно perf,
        # а не всей группе процессов терминала.
        proc.send_signal(signal.SIGINT)

        proc.wait(timeout=20)

        logger.info(
            "perf stopped successfully. Exit code: %s",
            proc.returncode,
        )

    except subprocess.TimeoutExpired:
        logger.warning(
            "perf did not stop after SIGINT. Sending SIGTERM."
        )

        proc.terminate()

        try:
            proc.wait(timeout=5)

        except subprocess.TimeoutExpired:
            logger.warning(
                "perf did not stop after SIGTERM. Sending SIGKILL."
            )

            proc.kill()
            proc.wait()

    except ProcessLookupError:
        pass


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

    with urllib.request.urlopen(
        req,
        timeout=timeout,
    ) as resp:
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
    thp_mode: str,
    force: bool = False,
) -> dict:

    os.makedirs(
        os.path.dirname(out) or ".",
        exist_ok=True,
    )

    json_path = out + ".json"
    log_path = out + ".log"

    if os.path.isfile(json_path) and not force:
        with open(
            json_path,
            encoding="utf-8",
        ) as f:
            result = json.load(f)

        logger.info(
            "Reusing previous run: %s",
            json_path,
        )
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

    logger.info("")
    logger.info("=" * 65)
    logger.info("THP MODE: %s", thp_mode)
    logger.info("Cache: %s MiB", mib)
    logger.info("CPU share: %s", CPU_SHARE)
    logger.info("Port: %s", port)
    logger.info("=" * 65)

    timings = []
    perf_proc = None
    perf_result = {}
    memory_before = {}
    memory_after = {}
    proc = None

    with open(
        log_path,
        "w",
        encoding="utf-8",
    ) as log:

        proc = subprocess.Popen(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=os.environ.copy(),
        )

    try:
        # Wait for server readiness.
        deadline = time.monotonic() + 1800

        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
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
            "Server ready. Context: %s, prediction: %s",
            n_ctx, n,
        )

        memory_before = read_smaps_stats(proc.pid)

        # Warm-up generation.
        logger.info(
            "Warm-up generation: %s tokens...",
            WARMUP_TOKENS,
        )

        http(
            port,
            "/completion",
            {
                "prompt": PROMPT,
                "n_predict": WARMUP_TOKENS,
                "ignore_eos": True,
                "cache_prompt": False,
                "temperature": 0.8,
                "top_p": 0.95,
                "seed": seed,
            },
        )

        # Start perf after warm-up, before measured generations.
        perf_proc = start_perf(
            proc.pid,
            out,
        )

        timings = []

        for k in range(2):
            logger.info(
                "Generation %s/2: requesting %s tokens...",
                k + 1,
                n,
            )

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
                    "seed": seed + k + 1,
                },
            )

            timing = response["timings"]
            timings.append(timing)

            logger.info(
                "Generation %s/2: %.2f t/s, %s tokens",
                k + 1,
                timing["predicted_per_second"],
                timing["predicted_n"],
            )

        stop_perf(perf_proc)
        perf_proc = None

        perf_result = read_perf_result(out)

        if perf_result["available"]:
            logger.info(
                "perf statistics collected successfully."
            )
        else:
            logger.warning(
                "perf statistics are unavailable. "
                "Check %s and %s",
                out + ".perf.txt",
                out + ".perf-error.txt",
            )
        memory_after = read_smaps_stats(proc.pid)

    finally:
        stop_perf(perf_proc)

        if proc is not None and proc.poll() is None:
            logger.info("Stopping llama-server...")

            proc.send_signal(signal.SIGINT)

            try:
                proc.wait(timeout=120)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    with open(
        log_path,
        encoding="utf-8",
        errors="replace",
    ) as f:
        log_text = f.read()

    result = cache_stats(log_text)

    result.update({
        "thp_mode": thp_mode,
        "mib": mib,
        "share": CPU_SHARE,
        "n_predict": n,
        "warmup_tokens": WARMUP_TOKENS,
        "generation_1_tps": timings[0]["predicted_per_second"],
        "generation_2_tps": timings[1]["predicted_per_second"],
        "generation_1_tokens": timings[0]["predicted_n"],
        "generation_2_tokens": timings[1]["predicted_n"],
        "ms": sum(
            t["predicted_ms"]
            for t in timings
        ),
        "tokens": sum(
            t["predicted_n"]
            for t in timings
        ),
        "memory_before": memory_before,
        "memory_after": memory_after,
        "perf": perf_result,
        "log": log_path,
    })

    result["tps"] = (
        1000.0 * result["tokens"] / result["ms"]
        if result["ms"] > 0
        else 0.0
    )

    with open(
        json_path,
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            result,
            f,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(
        "THP %s completed: %.2f t/s",
        thp_mode,
        result["tps"],
    )

    return result


# ---------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------

def print_results(
    model: Path,
    results: list[dict],
    original_thp: dict,
    out: str,
) -> None:

    print()
    print("=" * 90)
    print("MOE CACHE + TRANSPARENT HUGE PAGES")
    print("=" * 90)
    print(f"Model:          {model.name}")
    print(f"MoE cache:      {results[0]['mib']} MiB")
    print(f"CPU share:      {CPU_SHARE}")
    print(f"Original THP:   {original_thp['enabled']}")
    print(f"Original defrag:{original_thp['defrag']}")
    print()

    print(
        f"{'THP mode':<12}"
        f"{'Gen 1':>12}"
        f"{'Gen 2':>12}"
        f"{'Average':>12}"
        f"{'FilePmd':>12}"
        f"{'AnonHuge':>12}"
    )

    print("-" * 90)

    for result in results:
        memory = result.get("memory_after", {})

        print(
            f"{result['thp_mode']:<12}"
            f"{result['generation_1_tps']:>11.2f} "
            f"{result['generation_2_tps']:>11.2f} "
            f"{result['tps']:>11.2f} "
            f"{memory.get('FilePmdMapped', 0):>11.2f} "
            f"{memory.get('AnonHugePages', 0):>11.2f}"
        )

    print("-" * 90)
    print("Speeds are tokens/s. Memory values are MiB.")
    print()

    fastest = max(
        results,
        key=lambda item: item["tps"],
    )

    baseline = next(
        (
            item for item in results
            if item["thp_mode"] == original_thp["enabled"]
        ),
        None,
    )

    print(
        f"Fastest mode: {fastest['thp_mode']} "
        f"({fastest['tps']:.2f} t/s)"
    )

    if baseline and baseline["tps"] > 0:
        for result in results:
            delta = (
                100.0
                * (result["tps"] - baseline["tps"])
                / baseline["tps"]
            )

            print(
                f"{result['thp_mode']:<12}: "
                f"{delta:+.2f}% vs {baseline['thp_mode']}"
            )

    print()
    print(f"Results directory: {out}")
    print("=" * 90)


def save_summary(
    out: str,
    results: list[dict],
    original_thp: dict,
) -> None:

    summary = {
        "original_thp": original_thp,
        "results": results,
    }

    path = Path(out) / "summary.json"

    with path.open(
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            summary,
            f,
            indent=2,
            ensure_ascii=False,
        )

    logger.info(
        "Summary saved: %s",
        path,
    )


def require_root() -> None:
    if os.geteuid() != 0:
        raise PermissionError(
            "This benchmark must be run as root.\n"
            "Run it with:\n"
            "sudo python moe-cache-tune-hugepages.py "
            "--out moe-cache-variant4-llamampere2 --force"
        )


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    require_root()
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark MoE cache variant 4 with "
            "Transparent Huge Pages modes."
        )
    )

    parser.add_argument(
        "--env",
        default=".env",
        help="Path to .env (default: .env)",
    )

    parser.add_argument(
        "--out",
        default="moe-cache-thp-test",
        help="Output directory",
    )

    parser.add_argument(
        "--thp-modes",
        default="never,madvise,always",
        help=(
            "Comma-separated THP modes. "
            "Default: never,madvise,always"
        ),
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help="Ignore existing JSON results and rerun tests",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    modes = [
        item.strip()
        for item in args.thp_modes.split(",")
        if item.strip()
    ]

    if not modes:
        raise ValueError("No THP modes specified")

    invalid = [
        mode for mode in modes
        if mode not in THP_MODES
    ]

    if invalid:
        raise ValueError(
            f"Invalid THP modes: {invalid}. "
            f"Allowed: {', '.join(THP_MODES)}"
        )

    if len(set(modes)) != len(modes):
        raise ValueError(
            "Duplicate THP modes specified"
        )

    env = load_env_map(args.env)

    cmd, model, cache_mib = build_command_from_env(env)

    original_thp = get_thp_state()

    logger.info("")
    logger.info("=" * 65)
    logger.info("MOE CACHE + THP BENCHMARK")
    logger.info("=" * 65)
    logger.info("Model: %s", model.name)
    logger.info("Cache: %s MiB", cache_mib)
    logger.info("CPU share: %s", CPU_SHARE)
    logger.info("THP modes: %s", ", ".join(modes))
    logger.info("Original THP: %s", original_thp["enabled"])
    logger.info("Original defrag: %s", original_thp["defrag"])
    logger.info("Output: %s", args.out)
    logger.info("")
    logger.info("Server command:")
    logger.info("%s", shlex.join(cmd))
    logger.info("")

    Path(args.out).mkdir(
        parents=True,
        exist_ok=True,
    )

    prepare_thp_permissions()

    results = []

    try:
        for index, mode in enumerate(modes, start=1):
            logger.info("")
            logger.info(
                "Starting test %s/%s: THP=%s",
                index,
                len(modes),
                mode,
            )

            set_thp_mode(mode)

            result_path = str(
                Path(args.out)
                / f"run-{cache_mib}-{CPU_SHARE:g}-thp-{mode}"
            )

            result = run_server(
                cmd=cmd,
                out=result_path,
                mib=cache_mib,
                n_predict=N_PREDICT,
                seed=1,
                thp_mode=mode,
                force=args.force,
            )

            results.append(result)

    finally:
        logger.info("")
        logger.info(
            "Restoring original THP mode: %s",
            original_thp["enabled"],
        )

        write_sysfs(
            THP_ENABLED,
            original_thp["enabled"],
        )

        restored = read_active_mode(THP_ENABLED)

        logger.info(
            "THP mode restored: %s",
            restored,
        )

        if restored != original_thp["enabled"]:
            logger.error(
                "Failed to restore original THP mode!"
            )

    if not results:
        raise RuntimeError(
            "No benchmark results were produced"
        )

    save_summary(
        args.out,
        results,
        original_thp,
    )

    print_results(
        model,
        results,
        original_thp,
        args.out,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print(
            "\nInterrupted. THP restoration is handled by finally.",
            file=sys.stderr,
        )
        sys.exit(130)
