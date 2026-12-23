# Architecture

`qwen4-metal` is a single-model inference engine built specifically for [`Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) on Apple Silicon. Specialization lets the engine keep the entire stack — GGUF loading, tokenization, Metal compute graph, speculative decoding, prefix caching, and HTTP serving — in ~23.7K lines of C++17 / Objective-C++ and MSL with zero external dependencies.

---

## 1. Model Topology (`Qwen4-35B-A3B`)

- **40 trunk layers** using 4-stream **Hyper-Connections (HC)** residual mixing (`hidden = 2048`):
  - **30 Gated DeltaNet (GDN) layers:** Linear-time recurrent attention with causal conv1d + L2-normalized Q/K + per-head FP32 recurrent state (`32 × 128 × 128` per layer).
  - **10 Sparse Query-Selected Attention (QSA) layers:** Grouped-query attention (`16` Q heads, `2` KV heads, `head_dim = 256`) with a learned block-level top-k indexer selecting up to `2,048` active tokens per step.
- **Mixture of Experts (MoE) on every layer:** `256` routed experts (`top-8` active per token) plus `1` always-active `SharedExp` MLP (~3B active parameters per token).
- **Layer 40 (`blk.40`) Multi-Token Predictor (MTP):** Built-in next-token drafter bundled inside the core GGUF split.
- **Engram table (`-00002-of-00002.gguf`, 11.52 GB):** Per-layer n-gram token embedding table (`IQ4_NL`) injected into early layers.

---

## 2. Zero-Copy Memory & Weight Loading

Weight files are never copied into private process memory:

1. **Core GGUF split (`src/gguf.cpp`):** Opened with `mmap(..., MAP_SHARED, ...)` and wrapped in Metal buffers via `newBufferWithBytesNoCopy:` so the GPU reads directly from unified memory.
2. **Async pre-faulting:** Background threads touch weight pages in parallel during initialization to cut cold-start latency.
3. **Metal 4 residency:** On macOS 15+, optional `QWEN4_KEEP_RESIDENT=1` renews Metal residency every 500 ms for up to 2 minutes after generation to prevent macOS from paging out mapped weights between turns.
4. **NVMe-streamed Engram (`src/engram.cpp`):** Opens `-00002-of-00002.gguf` with `F_NOCACHE` so reading the 11.52 GB table never pollutes the macOS unified buffer cache. Hot `IQ4_NL` rows live in a bounded 8-way exact-LRU RAM cache (default `32 MB`), decoded on Apple Silicon E-cores (`QOS_CLASS_UTILITY`) using native ARM64 `__fp16`, and prefetched asynchronously on GCD (`buf_ple_emb[2]`) overlapped with Layer 0 GPU compute.
5. **Zero-copy LoRAs (`src/gguf.cpp`, `src/engine.mm`):** Both GGUF (`Q8_0`, `F16`, `F32`, 3D MoE `F16`) and Hugging Face PEFT `.safetensors` (`F32`, `F16`, `BF16`) adapters are `MAP_SHARED` mmapped directly into Metal and stacked with per-adapter scale multipliers.

---

## 3. Metal Compute Backend & Kernel Families

- **Metal 4 + Metal 3 fallback (`src/engine.mm`):** On macOS 26+, the engine runs on native Metal 4 (`MTL4ComputeCommandEncoder` + argument tables + intra-pass barriers), eliminating ~40 encoder splits per forward pass. It falls back automatically to Metal 3 (or when `QWEN4_METAL4=0`).
- **Runtime shader compilation (`src/kernels.metal`):** Compiled at startup with `newLibraryWithSource:` and `MTLMathModeSafe` so floating-point reductions remain deterministic without needing `xcrun metal`.

### Key Kernel Paths

| Stage | Design |
|---|---|
| **Quantized GEMMs (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`)** | `B=1` 2-row/SIMD matvecs; `B=4` `BT=4` kernels; `B=7..16` `simdgroup_half8x8` `gemm_sg8` (including fused 4-stream HC-up and fused SwiGLU); `B>=16` `BK=64/128` `half4` `sg_gemm`. Vectorized `char2`/`uchar4`/`short4` loads. |
| **Routed MoE + SharedExp** | GPU-indirect grouped & `BK=64` `half4` CSR MoE (`moe_k_csr`) with single-load `MoEKVector::weights_pair_h`, overlapped with `SharedExp`. Short tails (`1..4` tokens on multi-tile experts) preserve deterministic input-order assignment across runs. |
| **Gated DeltaNet (GDN)** | 256-TG register-tiled recurrence. On `B <= 8` speculative verification, a ping-pong **deferred FP32 state tape** (`11.6 MB`) replaces eager `210 MB` FP16 state snapshots; winning paths replay lazily in pure FP32 on the next step (`gdn_tape_fold` commits at turn end). Optional `--ia-deltanet` runs a separate zero-overhead kernel with diagonal past-key covariance preconditioning. |
| **Sparse QSA** | Per-SIMD-group INT8 block indexer (`136 B/pool`). Decode uses 4-key **block-softmax** (`qsa_attend_block4`, `-75%` rescales, `8 → 5` `exp()` per block) and **2-head shared-KV `split-8`** (`8 × 8 = 64` TGs) across all 8 KV formats, halving KV DRAM traffic at long context. |
| **Layer-39 Prefill Tail Pruning** | On intermediate prefill chunks, Layer 39 runs `kv_only` (projects and stores `K`, `V`, `idx_pool`, skips Q/Attn/O/MoE/HC completely, 0-ULP exact). Final chunks run post-KV compute only on the trailing needed rows (`1` token for normal prefill). |
| **Target LM Head** | Optional `--vocab-prune` runs row-indexed `Q6_K` kernels over the `141,615 / 248,320` (`57.0%`) Latin/code vocabulary rows (`-42% to -46%` latency) with automatic `<1 µs` fallback to full vocabulary on any non-Latin prompt token. |

---

## 4. Speculative Decoding Stack

1. **Built-in MTP (`--mtp 1..5`, default `3`):** Runs `blk.40` inside a single concurrent command buffer with FR-Spec active-vocab pruning on the draft LM head.
2. **Optional `DFlash2` / `DFlash2-Agent` (`--dflash <DIR>`):** Zero-copy `mmap` block-diffusion drafter (auto-packed `Q4_K` or `Q8_0` in memory) generating multi-token blocks in one pass.
3. **Adaptive `BASTION DDTree`:** Builds a multi-branch draft tree and scales draft depth dynamically based on recent acceptance rate (keeping verify batches on fast `B=4` or `B=7..8` paths).
4. **Exact Joint Block Verification (`arXiv:2403.10444`):** Preserves the exact target distribution for `temp > 0` without greedy distortion. Optional `--adaptive-temp` (default on) snaps very low-entropy syntax tokens toward greedy.
5. **`SAM-Decoding` + Prompt Lookup:** Online `O(1)` suffix automaton with direct `W=19/31/63/127` jumps and forward-cursor resync. When editing files or using OpenAI `prediction`, matches existing input spans to verify whole lines at once (`531.4 tok/s` on Python edits).
6. **RFC-8259 JSON Grammar (`src/grammar.h`):** Constrains decoding to valid JSON objects (and optional `json_schema` top-level keys) while pruning invalid branches inside `DDTree`.

---

## 5. KV Cache, Checkpoints & Multi-Session State

- **Grow-on-demand KV buffers:** Allocate `8,192` tokens at startup and grow dynamically up to `--context` (up to `1M` tokens). Eight storage formats trade memory vs precision: `f16`, `q8`, `k8v4`, `q4`, `nvfp4`, `q3`, `k3v2`, and `q2` (WHT32 rotated Lloyd-Max for 2-bit/3-bit formats).
- **Prefix checkpoints (`PrefixCheckpoint`):** Up to `--prefix-cache-slots` (default `6`) checkpoints store GDN recurrent state, PLE buffers, indexer tail, and **private per-checkpoint QSA KV + `idx_pool_k` GPU snapshots** (bounded by `QWEN4_CKPT_KV_MB`, default `1,536 MB`). Role-priority eviction protects `PostDecode` sessions from short side queries (like title generation).
- **NVMe QSA spill (`--ckpt-spill-dir`):** Default on in `qwen4 serve` (`~/.cache/qwen4/spill`). When GPU snapshot RAM is full, evicted checkpoints stream to an `F_NOCACHE` file that is immediately `unlink()`ed after `open()` so APFS reclaims disk blocks automatically even on `SIGKILL`.
- **Cross-restart `.q4ck` checkpoints (`--checkpoint-dir`):** Restored directly from NVMe into GPU buffers via `MTLIOCommandQueue` (`70 ms` cold for `131 MB` / `11K` tokens).
- **Edited-file `--stitch-cache`:** Composes GDN states across edited file spans via decay-sparse affine updates (`S_new = S_old + gamma * delta`) and Delta-RoPE QSA KV shifts, protected by a fail-closed L2 `DriftGuard` (`QWEN4_DRIFT_MAX`, default `0.35`) that falls back to exact prefill if drift exceeds the threshold.
- **Cross-LoRA isolation:** Live QSA KV and checkpoints tag their active `lora_sig` so mixing base and `+lora` requests on one server has zero KV bleed while keeping `>99%` cache reuse per adapter.

---

## 6. ThermalPacer & LoopGuard

- **`ThermalPacer` (`--eco=auto|on|low|off`):** Keeps burst work at full batch size (`B=128` prefill, active speculation) for low Joules/token, then inserts duty-cycle sleeps between steps when throttled (`--eco=on` targets `~42 W`; `--eco=low` runs `25%` duty at `~28.8 W`; `--eco=auto` reacts to macOS thermal state `Fair`/`Serious`/`Critical` and Low Power Mode).
- **`LoopGuard` (`--think-loop-guard`, `--think-budget-reserve`):** Default on in `qwen4 serve`. Watches a sliding window of `<think>` tokens for repeated 12-grams and reserves output tokens before `max_tokens` so the model closes `</think>` cleanly and emits its answer or tool call.

---

## 7. Source File Map

| File | LOC | Role |
|---|---:|---|
| `src/kernels.metal` | 8,672 | All Metal compute shaders (runtime-compiled) |
| `src/engine.mm` | 7,803 | Metal 4 / Metal 3 execution graph, speculation, caching, profiler |
| `src/server.cpp` | 2,267 | Multithreaded POSIX HTTP/1.1 server (OpenAI, Responses, Anthropic) |
| `src/main.mm` | 1,544 | CLI commands (`serve`, `run`, `warm`, `bench`, `verify`, `profile`, `test-cache`, `daemon`, ...) |
| `src/cli_config.cpp` | 685 | XDG config, env overrides, LoRA registry, KV format metadata |
| `src/tokenizer.cpp` | 661 | 7-branch Unicode pre-tokenizer, `O(N log N)` BPE heap, ChatML + XML tools |
| `src/gguf.cpp` | 436 | Zero-copy `MAP_SHARED` GGUF v3 parser, split discovery, LoRA reader |
| `src/engram.cpp` | 363 | `F_NOCACHE` NVMe Engram streamer, 8-way LRU cache, ARM64 `__fp16` decode |
| `src/grammar.h` | 321 | RFC-8259 JSON grammar state machine + DDTree mask pruning |
| `src/json.h` | 305 | Hand-rolled JSON parser and serializer |
| `src/*.h` (remaining) | 615 | Engine, server, tokenizer, GGUF, Engram, and CLI config headers |
