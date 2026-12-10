# Strata Manager

## Modules

- `strata_manager.py` — application entry point.
- `strata_manager/config.py` — environment loading, Strata settings and generated defaults.
- `strata_manager/system_prompt.py` — system-prompt injection for Chat Completions and Responses APIs.
- `strata_manager/ngrok_manager.py` — ngrok lifecycle.
- `strata_manager/runtime.py` — backend lifecycle, idle watcher and HTTP reverse proxy.

## Configuration

Copy `.env.example` to `.env` and set at least:

- `MODEL_HOST_PATH` — host directory containing model files (Docker bind mount source).
- `STRATA_PRESET` — preset name.
- `STRATA_CONTEXT_SIZE` — context window size.
- `STRATA_KV_CACHE` — KV cache type.
- `REASONING_BUDGET_TOKENS` — reasoning budget written to `run-defaults.json`.

`STRATA_MODEL_PATH` inside the container normally remains `/models`.

The project root is derived from the location of `strata_manager/config.py`; no host-specific
absolute path is embedded in the Python code. The `.env` file is loaded from that project root.

At startup the manager generates `run-defaults.json` in
`$STRATA_CONFIG_DIR`, or `$XDG_CONFIG_HOME/strata` when `STRATA_CONFIG_DIR` is unset.
With the supplied Compose configuration this is `/data/config/strata/run-defaults.json`,
which is persisted by `./strata-config`.

Changing `MODEL_HOST_PATH` and `STRATA_PRESET` in `.env` selects a different mounted model
and preset on the next container start. When a preset is already bound to another model
path, the manager derives a model-scoped preset rather than overwriting the existing one.
Custom GGUF launches use `--model-path` and `--custom-label`; the model size is inherited
from the selected/base preset instead of incorrectly passing the custom display label as
`--model`. Stop operations use the supported `--stop --preset NAME` form.

Prepared engine packs are resolved from `/packs`, `/data/Strata-data/packs`, or
`/data/packs`. If a custom-import engine config names a synthetic pack directory, the
manager can fall back to its `base_model` quantization pack (for example `IQ2_XS`).
The engine config's `--pack` and tokenizer paths are rewritten together.

Rebuild after changing source files:

```bash
docker compose up -d --build
```
