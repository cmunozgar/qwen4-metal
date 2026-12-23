# qwen4-metal

Run [`Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) locally on Apple Silicon in pure C++ and Metal — zero external dependencies, linking only Apple's Metal and Foundation frameworks.

[Website](https://magarcia.github.io/qwen4-metal/) · [Architecture](ARCHITECTURE.md) · [API](API.md) · [Engineering Log](ENGINEERING_LOG.md)

| Metric (M3 Max, 64 GB) | Result |
|---|---:|
| Fresh coding / Python file edits | **145.2** / **531.4 tok/s** |
| Prompt prefill (512 / 28.6K tok) | **1,016.7** / **753.2 tok/s** |
| Live process RSS (zero-copy weights) | **1.46 GB** (up to 1M context) |
| Battery eco mode (`--eco=low`) | **28.8 W** (~6.7 h coding) |
| Live OpenCode eval (4 repos, 4 languages) | **8/8 passed** ([report](LIVE_EVAL_REPORT.md)) |
| Local APIs | OpenAI Chat, Responses, Anthropic Messages |

---

## Quick Start

Requires an Apple Silicon Mac, Xcode Command Line Tools (`clang++`), and [`just`](https://github.com/casey/just) (`brew install just`).

```bash
git clone https://github.com/magarcia/qwen4-metal.git && cd qwen4-metal
just setup      # Builds binary, installs `qwen4`, downloads UD-Q4_K_XL (36.24 GB)
qwen4 serve     # Starts local API server on http://127.0.0.1:8080
```

On a **24 GB Mac**, use the smaller `UD-IQ4_XS` quantization (`32.04 GB`):

```bash
just setup iq4_xs
qwen4 serve -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
```

Check exact greedy parity (stop the server first):

```bash
just verify           # UD-Q4_K_XL -> expects "Paris" logit 17.0957
just verify iq4_xs    # UD-IQ4_XS  -> expects "Paris" logit 17.1052
```

### Models, Drafter & LoRAs

Weights stay out of Git and download on demand via resumable `curl`:

| Asset | Purpose | Command | Source |
|---|---|---|---|
| `UD-Q4_K_XL` (default, 32 GB+) | 24.72 GB core + 11.52 GB streamed Engram | `just download-model q4_k_xl` | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-Q4_K_XL) |
| `UD-IQ4_XS` (lighter, 24 GB+) | 20.52 GB core + shared Engram | `just download-model iq4_xs` | [Unsloth](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ4_XS) |
| `DFlash2-Agent` (optional) | Speculative drafter (+30–55% agent speed) | `just download-dflash` | [dari-ai](https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent) |
| `opencode` LoRA (optional) | PEFT adapter for OpenCode (`r=32`) | `just download-lora opencode` | [harness-hub](https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted) |
| `bugfix` LoRA (optional) | GGUF agent harness adapter (`Q8_0`) | `just download-lora bugfix` | [krisclarkdev](https://huggingface.co/krisclarkdev/qwen4-35b-a3b-harness-lora) |
| `multilingual` LoRA (optional) | Cleaner non-English output | `just download-lora multilingual` | [LPFchan](https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA) |
| `cyber` LoRA (optional) | Security research adapter (opt-in) | `just download-lora cyber` | [sergiogmn](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) |

Enable `DFlash2-Agent` permanently with `qwen4 config set dflash models/Qwen4-35B-A3B-DFlash2-Agent`. Download all optional LoRAs with `just download-lora all`.

---

## Benchmarks (Apple M3 Max, 40-core GPU, 64 GB)

Measured serially on an idle M3 Max with `UD-Q4_K_XL`, `--kv-cache k8v4`, and `--no-eco` unless noted. Full history lives in [ENGINEERING_LOG.md](ENGINEERING_LOG.md).

### Runner Comparison

| Runner | Fresh Coding | File Edits | 28.6K Prefill | Live RSS |
|---|---:|---:|---:|---:|
| **`qwen4-metal`** | **145.2 tok/s** | **531.4 tok/s** | **753.2 tok/s** | **1.46 GB** |
| `OXIL v0.1.10` | 126.3 tok/s | 387.3 tok/s | 429.9 tok/s | 34.82 GB |
| `llama.cpp` (8K) | 60.7 tok/s (raw) | — | — | 21.11 GB |
| `Ollama` (reported) | 54.2 tok/s (raw) | — | — | — |

### Speed, Caching & Power

| Workload | Result | Notes |
|---|---:|---|
| Repeated code `bench` (`MTP=3` / raw `MTP=0`) | **492.2** / **76.2 tok/s** | `--vocab-prune`, BaseRT/Pulsar kernels |
| Warm prefill (`pp512` / `pp2048`) | **1,016.7** / **998.3 tok/s** | 504 ms / 2.05 s (Layer-39 tail pruning) |
| Cached 28.6K follow-up / cold `.q4ck` restore | **124 ms** / **70 ms** | 98.8% reuse / 131 MB direct-to-GPU Metal I/O |
| 4-session NVMe QSA spill (`4 × 8.7K` tok) | **1.32 s** | 39.7× faster than unspilled (99.7% hit) |
| Parallel 2× OpenCode agents on one server | **2/2 passed** | 92.2% aggregate cache hit ([eval](LIVE_EVAL_REPORT.md)) |
| Whole-laptop power (`off` / `on` / `low` eco) | **67–72** / **42.3** / **28.8 W** | 60.9 / 21.1 / 16.3 tok/s continuous |

---

## Hardware Compatibility

| Chip | Minimum Unified Memory | Status |
|---|---|---|
| **M3 Max** | 32 GB+ (`UD-Q4_K_XL`) / 24 GB+ (`UD-IQ4_XS`) | **Built and tested** (Metal 4 & Metal 3 exact parity) |
| **M1 Pro / Max / Ultra** | 24–32 GB+ (base 16 GB too small) | CPU build verified; shaders compile at runtime |
| **M2 / M2 Pro / Max / Ultra** | 24 GB+ (`UD-IQ4_XS`) | CPU build verified; shaders compile at runtime |
| **M4 / M4 Pro / Max** | 24–32 GB+ | CPU build verified (Apple9 GPU family) |
| **M5** | 24–32 GB+ | Untested (uses standard Metal matrix ops) |

---

## Usage (`qwen4` CLI)

`just install` symlinks `~/.local/bin/qwen4 -> ./qwen4-metal`. Defaults live in `~/.config/qwen4/config.json`.

```bash
# Serve & run
qwen4 serve                                 # Start server with saved defaults
qwen4 serve --kv-cache k8v4 --context 1m    # 1M context limit, grows on demand from 8K
qwen4 serve --lora bugfix:0.6,multilingual  # Stack GGUF or PEFT LoRAs with scale multipliers
qwen4 serve --eco=low                       # Ultra-quiet 25% GPU duty (~28.8 W)
qwen4 warm src/engine.mm src/server.cpp     # Pre-warm files into running server cache
qwen4 run "Explain mutexes in C++"          # One-shot terminal prompt
qwen4 run --json-mode "Return {name, age}"  # Constrained RFC-8259 JSON output

# Manage defaults & launchd daemon
qwen4 lora list                             # Inspect installed LoRAs
qwen4 lora use opencode                     # Set default LoRA (or "none")
qwen4 context 256k                          # Set context window and sync Pi & OpenCode
qwen4 config set kv-cache k8v4              # Persist any default setting
qwen4 daemon install --idle-exit 15         # Socket-activated LaunchAgent (frees RAM when idle)
qwen4 status                                # Show active defaults and live server health
```

### KV Cache Formats

Buffers start at 8K tokens and grow on demand up to `--context`:

| `--kv-cache` | Bytes / tok | 256K RAM | 1M RAM | Best For |
|---|---:|---:|---:|---|
| `f16` (default) | 21,280 B | 5.58 GB | 22.31 GB | Exact parity reference |
| `q8` | 11,680 B | 3.06 GB | 12.25 GB | High-precision compressed KV |
| **`k8v4`** | **9,440 B** | **2.47 GB** | **9.90 GB** | **Daily coding (best balance)** |
| `q4` / `nvfp4` | 7,200 B | 1.89 GB | 7.55 GB | Compact 4-bit KV (`nvfp4` is QAT-native) |
| `q3` | 5,280 B | 1.38 GB | 5.54 GB | Long context on tighter RAM |
| `k3v2` | 4,640 B | 1.22 GB | 4.87 GB | 3-bit K / 2-bit V, exact `f16` verify |
| `q2` | 4,000 B | 1.05 GB | 4.19 GB | Extreme-memory opt-in |

**Notable defaults & opt-ins:** `qwen4 serve` enables think loop guards (`--think-loop-guard`, `--think-budget-reserve 2048`) and automatic unlinked-fd NVMe QSA cache spill (`~/.cache/qwen4/spill`) by default. Opt-in flags include `--vocab-prune` (faster Latin/code LM head), `--stitch-cache` (edited-file KV/GDN reuse), `--ia-deltanet` (high-interference recall), `--checkpoint-dir` (cross-restart disk checkpoints), and `QWEN4_KEEP_RESIDENT=1` (keeps weights resident between turns on macOS 15+). See [API.md](API.md) for all flags and env vars.

---

## Client Setup

One server speaks OpenAI Chat, OpenAI Responses, and Anthropic Messages simultaneously. Append `+<lora>[:scale]` to any `model` name to hot-swap adapters per request without restarting (for example `qwen4-35b-a3b+opencode`).

### Claude Code

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 ANTHROPIC_AUTH_TOKEN=local claude --model qwen4-35b-a3b
```

### Codex CLI

Point Codex CLI at `http://127.0.0.1:8080/v1` using the Responses API (`model = "qwen4-35b-a3b"`).

### OpenCode (`~/.config/opencode/opencode.json`)

```json
{
  "$schema": "https://opencode.ai/config.json",
  "model": "qwen4-metal/qwen4-35b-a3b",
  "provider": {
    "qwen4-metal": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "Qwen4 Metal (Local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "local" },
      "models": {
        "qwen4-35b-a3b": { "name": "Qwen4 35B-A3B", "limit": { "context": 262144, "output": 8192 } },
        "qwen4-35b-a3b+opencode": { "name": "Qwen4 35B-A3B (OpenCode LoRA)", "limit": { "context": 262144, "output": 8192 } }
      }
    }
  }
}
```

### Pi (`~/.pi/agent/models.json`)

```json
{
  "providers": {
    "qwen4-metal": {
      "baseUrl": "http://127.0.0.1:8080/v1",
      "api": "openai-completions",
      "apiKey": "local",
      "models": [
        {
          "id": "qwen4-35b-a3b",
          "name": "Qwen4 35B-A3B (qwen4-metal)",
          "reasoning": true,
          "thinkingLevelMap": { "off": "off", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh" },
          "input": ["text"],
          "contextWindow": 262144,
          "maxTokens": 8192,
          "compat": { "supportsReasoningEffort": true, "maxTokensField": "max_tokens" }
        }
      ]
    }
  }
}
```

---

## Verification & Benchmarking

Run GPU tests serially on an idle Mac with `--no-eco`:

```bash
just verify           # 24/24 greedy parity on UD-Q4_K_XL (17.0957)
just verify iq4_xs    # 24/24 greedy parity on UD-IQ4_XS  (17.1052)
just test-cache       # Prefix checkpoint parity (must print EXACT MATCH)
just bench            # Warm pp512 + tg128 throughput (MTP=0/2/3)
just profile          # Per-stage Metal GPU timing breakdown
```

---

## Documentation

| Document | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | Model topology, zero-copy weights, Metal 4/3 kernels, speculation, caching, source map |
| [API.md](API.md) | HTTP endpoints, `+lora` routing, sampling/JSON options, env vars, `launchd` daemon |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Zero-dep invariants, build loop, mandatory parity/determinism gates, hardware reports |
| [ENGINEERING_LOG.md](ENGINEERING_LOG.md) | Chronological Phase 0 → Phase 61 record of optimizations, fixes, and reverted tests |
| [LIVE_EVAL_REPORT.md](LIVE_EVAL_REPORT.md) | End-to-end 4-repo OpenCode eval (quality, speed, parallel agents, energy, LoRA A/B) |
| [docs/](docs/) | Static GitHub Pages site |
| [LICENSE](LICENSE) | MIT License |
