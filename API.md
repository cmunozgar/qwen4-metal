# HTTP API & Configuration Reference

`qwen4 serve` runs a zero-dependency multithreaded POSIX HTTP/1.1 server on `127.0.0.1:8080` by default.

---

## Endpoints

### Control Plane (Non-Blocking During Generation)

These routes do not wait for the GPU inference lock and typically respond in `0.3–0.8 ms` even while a stream is active:

| Method & Path | Description |
|---|---|
| `GET /health` | Returns server status (`"ok"` or `"busy"` during active generation). |
| `GET /v1/models`, `GET /models` | Lists available models and registered LoRA routing variants. |
| `GET /v1/models/<id>` | Returns metadata for a single model ID. |
| `POST /tokenize` | Encodes text (`{"content": "..."}`) into Qwen4 token IDs. |
| `POST /detokenize` | Decodes token IDs (`{"tokens": [...]}`) back to UTF-8 text. |
| `POST /v1/messages/count_tokens` | Exact token count for Anthropic Messages payloads. |

### Inference & Cache Warming

| Method & Path | Protocol | Notes |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat Completions | Full streaming SSE, `stream_options.include_usage`, `tools` / `tool_choice` (XML→JSON live tool streaming), `reasoning_content`, `reasoning_effort`, `prediction`, `response_format` (`json_object` / `json_schema`), `stop`, `developer` role, multi-part content, `Transfer-Encoding: chunked`. |
| `POST /v1/responses` | OpenAI Responses API | Flat `tools`, `reasoning.effort`, `previous_response_id` chaining (32-entry history ring), live `function_call_arguments.delta` SSE events. |
| `POST /v1/messages` | Anthropic Messages API | Native `thinking` + `text` + `tool_use` content blocks, `input_json_delta` live tool streaming, `cache_control` breakpoints (up to 4 pinned prefixes), `thinking.budget_tokens`, `output_config.effort`, non-overlapping `input_tokens` / `cache_creation_input_tokens` / `cache_read_input_tokens`. |
| `POST /v1/warm` | Cache warm-up | Pre-fills `{"prompt": "..."}`, `{"text": "..."}`, or `{"messages": [...], "partial": true}` into the server KV/stitch cache without generating output. Used by `qwen4 warm <files...>`. |

---

## Dynamic Per-Request LoRA Routing

Append `+<spec>` to the `model` field in any inference request to override the server's active LoRA adapter(s) for that request only:

- `qwen4-35b-a3b+opencode` — Load and enable the registered `opencode` PEFT LoRA on demand.
- `qwen4-35b-a3b+bugfix:0.6,multilingual` — Stack multiple adapters with custom scale multipliers.
- `qwen4-35b-a3b+none` — Mute all adapters for this request (base weights only).

Adapters are `mmap`ed on demand and deduplicated. Live QSA KV caches and prefix checkpoints track the active `lora_sig`, so mixing base and `+lora` requests on one server causes zero cross-LoRA KV bleed.

---

## Request Parameters & Extensions

### Reasoning & Thinking Controls

| Field | API | Behavior |
|---|---|---|
| `reasoning_effort` | OpenAI Chat / Responses | `"off"` disables `<think>`; `"low"` caps `<think>` at `2,048` tokens; `"medium"` caps at `4,096` tokens; `"high"` / `"xhigh"` run uncapped (bounded by server guards). |
| `enable_thinking` / `chat_template_kwargs.enable_thinking` | OpenAI Chat | Boolean toggle for `<think>` blocks. |
| `thinking: {"type": "enabled", "budget_tokens": N}` | Anthropic Messages | Enables thinking with an exact token cutoff before forcing `</think>`. |
| `output_config.effort` | Anthropic Messages | Maps effort levels (`off`, `low`, `medium`, `high`, `xhigh`). |

### Sampling Extensions

In addition to standard `temperature`, `top_p`, `top_k`, `max_tokens`, and `stop`, inference endpoints accept:

- `min_p` (`0..1`): Keeps tokens with probability `>= min_p * p_top1`.
- `think_temperature`: Overrides sampling temperature only inside `<think>`.
- `han_damp` (`< 1.0`): Scales CJK/Han logits when the user prompt contains no Han characters.
- `presence_penalty`, `frequency_penalty` (`[-2, 2]`): Standard repetition penalties.

### Structured Output & Predicted Outputs

- **Constrained JSON (`response_format`):** Pass `{"type": "json_object"}` or `{"type": "json_schema", "json_schema": {"schema": {"properties": {...}}}}` to enforce RFC-8259 JSON object syntax (and top-level property names when provided) with DDTree branch pruning.
- **Predicted Outputs (`prediction`):** Pass `{"prediction": {"type": "content", "content": "<existing file>"}}` on `/v1/chat/completions` to seed `SAM-Decoding` lookup for fast whole-file rewrites.

---

## Server Reliability & Security

- **Localhost by default:** Binds to `127.0.0.1:8080` and validates the HTTP `Host` header. There is no authentication layer; do not expose the port to untrusted networks without a reverse proxy.
- **Stall & disconnect handling:** Drops idle client reads after `30 seconds` and checks for client disconnects during prefill (emitting SSE keepalive comments `: prefill`) and every 8 generated tokens, including buffered tool calls.
- **Checkpoint privacy:** Disk checkpoints (`--checkpoint-dir`) store prompt states on disk. Use a private directory. NVMe spill files (`--ckpt-spill-dir`, default `~/.cache/qwen4/spill`) are unlinked immediately upon creation so they vanish when the process exits.

---

## Environment Variables

| Variable | Purpose |
|---|---|
| `QWEN4_MODEL` | Default model `.gguf` path |
| `QWEN4_LORA` | Default LoRA spec (alias, path, or comma-separated `name:scale` list) |
| `QWEN4_HOST`, `QWEN4_PORT` | Default bind address and TCP port (`127.0.0.1`, `8080`) |
| `QWEN4_MAX_SEQ` / `QWEN4_CONTEXT` | Default context window (`32k`..`1m`) |
| `QWEN4_KV_CACHE` | Default KV cache format (`f16`, `q8`, `k8v4`, `q4`, `nvfp4`, `q3`, `k3v2`, `q2`) |
| `QWEN4_ECO` | Default eco mode (`auto`, `on`, `off`) |
| `QWEN4_MTP` | Default MTP draft steps (`0..5`) |
| `QWEN4_THINKING` | Default thinking toggle (`1`/`0`, `on`/`off`) |
| `QWEN4_DFLASH` | Default DFlash2 safetensors directory |
| `QWEN4_CHECKPOINT_DIR` | Persistent `.q4ck` disk checkpoint directory |
| `QWEN4_CKPT_SPILL_DIR` | NVMe spill directory for evicted QSA KV snapshots (`none` disables) |
| `QWEN4_CKPT_KV_MB` | GPU RAM cap in MB for per-checkpoint QSA KV snapshots (default `1536`) |
| `QWEN4_IDLE_EXIT` | Idle timeout in minutes before clean server exit |
| `QWEN4_KEEP_RESIDENT` | Set `1` on macOS 15+ to keep mapped weights resident for 2 min between turns |
| `QWEN4_METAL4` | Set `0` to force Metal 3 fallback on macOS 26+ |
| `QWEN4_DRIFT_MAX` | Max relative L2 state drift allowed by `--stitch-cache` DriftGuard (default `0.35`) |
| `QWEN4_CONFIG_DIR` | Override config directory (default `$XDG_CONFIG_HOME/qwen4` or `~/.config/qwen4`) |
| `QWEN4_CPU` | Override `-mcpu=native` during `just` builds |
| `NO_COLOR` / `QWEN4_NO_COLOR=1` | Disable ANSI colors in CLI output |

---

## macOS `launchd` Socket-Activated Daemon

Run `qwen4 serve` on demand and automatically release GPU memory when idle:

```bash
qwen4 daemon install --idle-exit 15   # Installs LaunchAgent with socket activation
qwen4 daemon status                   # Shows plist state and live /health status
qwen4 daemon plist                    # Prints generated launchd plist without installing
qwen4 daemon uninstall                # Stops and removes LaunchAgent
```
