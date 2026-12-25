# agy-acp-gateway

Lightweight **Rust** HTTP/SSE gateway wrapping a persistent `agy acp` (Antigravity CLI) subprocess over JSON-RPC stdio.

## Features
- **Tiny footprint**: ~1.9 MB Rust binary (`axum` + `tokio`), no Node.js runtime required.
- **Persistent ACP subprocess**: pre-warmed on startup with automatic cleanup and restart on exit.
- **HTTP & SSE API**:
  - `GET /health` — liveness & ACP readiness (public)
  - `GET /options` — list available models, thought levels, and modes (Bearer auth)
  - `POST /ask` — run a prompt (non-streaming JSON or `stream: true` SSE with disconnect cancellation)
  - `POST /sessions/{id}/cancel` — cancel an active turn
  - `DELETE /sessions/{id}` — close a session
- **Security**: constant-time Bearer token check, workspace `cwd` canonicalization against path traversal, configurable permission policy (`reject` / `allow`), 5 MiB request body limit.
- **Built-in healthcheck**: `/usr/local/bin/agy-acp-gateway --healthcheck`.

## Quick Start

```bash
cp .env.example .env
cp docker-compose.example.yml docker-compose.yml
# Edit .env and set a strong API_TOKEN, adjust volume mounts if needed
docker compose up -d --build
```

## Environment Variables
| Variable | Default | Description |
| --- | --- | --- |
| `API_TOKEN` | *(required)* | Bearer token for all routes except `/health` |
| `PORT` | `8787` | Listen port |
| `HOST` | `0.0.0.0` | Listen address |
| `WORKSPACE_ROOT` | `/srv/agy-api-workspace` | Allowed root directory for `cwd` |
| `TIMEOUT_MS` | `300000` | Per-turn timeout in milliseconds |
| `PERMISSION_POLICY` | `reject` | Auto-handle `session/request_permission` (`reject` or `allow`) |
| `AGY_ACP_EXTRA_ARGS` | `""` | Extra CLI arguments passed to `agy acp` |
| `AGY_BIN` | `agy` | Path to the `agy` binary |
