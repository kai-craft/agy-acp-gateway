# agy-acp-gateway

Lightweight **Rust** HTTP/SSE gateway wrapping a persistent `agy acp` (Antigravity CLI) subprocess over JSON-RPC stdio.

## Features
- **Tiny footprint**: ~1.9 MB Rust binary (`axum` + `tokio`), no Node.js runtime required.
- **Persistent ACP subprocess**: pre-warmed on startup with automatic cleanup and restart on exit.
- **HTTP & SSE API**:
  - `GET /health` — liveness & ACP readiness (public)
  - `GET /profiles` — list pool profiles and online status (Bearer auth)
  - `POST /profiles/reload` — hot-reload profiles and newer token files from `PROFILES_DIR` (Bearer auth)
  - `GET /options?profile=<name>` — list available models, thought levels, and modes (Bearer auth)
  - `POST /ask` — run a prompt (optional `profile`, non-streaming JSON or `stream: true` SSE with disconnect cancellation)
  - `POST /sessions/{id}/cancel` — cancel an active turn
  - `DELETE /sessions/{id}` — close a session
- **Standard OpenAI-compatible API** (`Authorization: Bearer <API_TOKEN>` or `x-api-key`):
  - `GET /v1/models` & `GET /v1/models/{id}` — dynamically list models from all currently online profiles as `<profile>-<model>` (cached per profile; pass `?refresh=1` to force re-probe)
  - `POST /v1/chat/completions` — standard chat completions (non-streaming JSON & `stream: true` SSE, `reasoning_effort`, `response_format`, base64 image/audio parts, `usage.prompt_tokens_details.cached_tokens` & `completion_tokens_details.reasoning_tokens`)
  - Pass optional `X-Session-Key: <conv-id>` header for **delta-only sticky ACP session reuse** (achieves 80%–95% prompt cache hits on multi-turn chats with automatic idle TTL reaping)
- **Standard Gemini-compatible API** (`x-goog-api-key`, `?key=<API_TOKEN>`, or `Authorization: Bearer <API_TOKEN>`):
  - `GET /v1beta/models` & `GET /v1beta/models/{model}` — list online `<profile>-<model>` models
  - `POST /v1beta/models/{model}:generateContent` — non-streaming generation (with `usageMetadata.cachedContentTokenCount` & `thoughtsTokenCount`)
  - `POST /v1beta/models/{model}:streamGenerateContent` — streaming (`?alt=sse` SSE or JSON array stream)
  - `POST /v1beta/models/{model}:countTokens` — token count estimation
  - Also accepts `/v1/models/{model}:<action>`, optional `X-Session-Key`, and `<profile>/<model>` or bare `<model>` (falls back to default profile)
- **Multi-profile shared-session pool (optional)**:
  - Set `PROFILES_DIR` to keep multiple Google/AGY accounts online simultaneously with isolated per-profile tokens and `conversation_summaries.db`, while sharing `conversations/`, `brain/`, `annotations/`, `settings.json`, `scratch/`, and `GEMINI.md` via symlinks.
  - A global per-`sessionId` mutex serializes cross-account access and enables `agy acp --process-per-session` by default in shared-session pool mode (`PROCESS_PER_SESSION=true`), so closing a session on handoff tears down only that session's isolated worker process. You can relay the same `sessionId` across profiles (e.g. `A -> B -> A`) with fresh disk state and without restarting the profile subprocess or disturbing other concurrent sessions on the same profile. (Close idle sessions via `DELETE /sessions/{id}` to release their worker processes.)
  - No automatic account switching — explicitly pick `"profile": "<name>"` or omit it to use the default profile (`.current`).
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
| `PROFILES_DIR` | `""` | Enable pool mode by pointing to a directory of profile snapshots (with optional `.current`) |
| `POOL_ROOT` | `/home/node/.agy-pool` | Runtime per-profile `HOME` directory |
| `SHARED_GEMINI_DIR` | `/home/node/.gemini` | Shared `.gemini` directory symlinked into every profile |
| `DEFAULT_PROFILE` | `.current` | Default profile name when `profile` is omitted |
| `PREWARM_ALL` | `true` | Pre-warm all pool profiles with valid tokens on startup |
| `SHARED_SESSIONS` | `true` | Share `conversations/`/`brain/`/`annotations/`/`scratch/` across profiles (`false` for isolated per-profile sessions, returning HTTP 409 on cross-profile reuse) |
| `PROCESS_PER_SESSION` | `true` in shared-session pool mode | Pass `--process-per-session` to `agy acp` so each session runs in an isolated worker process; prevents stale cache on `A -> B -> A` handoff without restarting the profile subprocess |
| `GATEWAY_MINIMAL_CONFIG` | `false` (`true` recommended) | Isolate each pool profile from host interactive `config/` (MCP servers, skills, swarm plugin) and `GEMINI.md` to shrink base prompt tokens and stabilize prefix caching |
| `STICKY_SESSION_TTL_SECS` | `300` | Idle timeout in seconds before reaping `X-Session-Key` sticky sessions |
| `STICKY_SESSION_MAX` | `16` | Maximum concurrent sticky sessions (LRU evicted when exceeded) |
