# Qwen Local Inference Manager & WebUI

Single-file Python manager (`llama_manager.py`) for running **Qwen3.8-Flash-Next** (`llama-server` with 65,536 context, `q4_0` KV cache, vision `mmproj`, on-demand startup, idle auto-unload, localhost `/unload`, optional `pyngrok` tunnel, and a built-in WebUI on `/`).

## Quick Start

1. Copy `.env_example` to `.env` and adjust settings as needed.
2. Run the manager:

```bash
python3 llama_manager.py

```

3. Open `http://127.0.0.1:8080/` for the WebUI, use `http://127.0.0.1:8080/v1` for OpenAI-compatible clients, or call `POST http://127.0.0.1:8080/unload` locally to unload the model.

## Configuration

All paths, ports, timeouts, `llama-server` flags, and `pyngrok` options are configured via environment variables in `.env`. See `.env_example` for the full list of parameters and defaults.
