# qwen4-metal Engineering Log

Complete chronological record of building `qwen4-metal` from scratch on Apple Silicon — every optimization applied, every bug fixed, every experiment kept, and every idea tested and dropped.

**Hardware:** Apple M3 Max (40 GPU cores, 64 GB unified memory, ~400 GB/s bandwidth)  
**Model:** `Qwen4-35B-A3B-UD-IQ4_XS` (20.52 GB core + MTP GGUF, 11.52 GB NVMe Engram GGUF, 40 trunk layers + 1 MTP layer, 256 experts top-8, hybrid Gated DeltaNet + QSA sparse attention)  
**Codebase:** 23,672 lines of C++17 / Objective-C++ / Metal across `src/`, linking **Metal and Foundation only** (zero external dependencies)
**Verification gate:** `verify --kv-cache f16` must stay **24/24 exact** against `llama.cpp` greedy output (`Paris` logit `17.1052`), and `test-cache` must stay **EXACT MATCH**.

---

## 1. Headline Progression (Start to Now)

| Stage | 256K Bench `MTP=3` | `temp=0.6` Coding | `MTP=0` Raw | Warm `pp512` | 256K RSS (Startup → Peak) | Sustained Power |
|---|---:|---:|---:|---:|---:|---:|
| Ollama baseline | — | — | 54.2 tok/s | — | — | — |
| `llama-bench` v1.1.1 (8K) | — | — | 60.65 tok/s | 654.6 tok/s | 21,110 MB max RSS | — |
| LiteRT-LM Mac (Q2–Q3) | — | — | 43.7–60.3 tok/s | — | ~10–14 GiB GPU | — |
| **Phase 0: Initial `qwen4-metal`** | 89.1 tok/s | 57.6 tok/s | 60.9 tok/s | — | 7,135 → 7,308 MB | — |
| **Iter 1: Q8_0 KV cache** | 91.0 tok/s | 57.6 tok/s | 60.0 tok/s | — | 4,493 → 4,671 MB | — |
| **Iter 2: Ring indexer + `temp>0` MTP** | 95.7 tok/s | 76.3 tok/s | 60.0 tok/s | — | 3,790 → 3,968 MB | — |
| **Iter 3: FR-Spec + PLD + Private GPU** | 103.0 tok/s | 79.9 tok/s | 60.9 tok/s | — | 324 → 3,850 MB | — |
| **Iter 4: Concurrent + Fused Kernels** | **114.9 tok/s** | 81.6 tok/s | **64.0 tok/s** | **1,025.9 tok/s** | **321 → 3,821 MB** | 79.2 W |
| **Phase 5: Exact Qwen4 BPE + OpenCode** | 114.9 tok/s | Peak **123.0 tok/s** | 64.0 tok/s | 1,034.0 tok/s | 321 → 4,015 MB (31K ctx) | 72–84 W |
| **Phase 6: Dynamic Thermal Pacer** | 114.9 tok/s | Same cool | 64.0 tok/s | 1,034.0 tok/s | 321 → 3,821 MB | **42.2 W** (`--eco`) |
| **Phase 7: Entropy-Adaptive Temp** | 114.9 tok/s | **+21–23% faster** | 64.0 tok/s | 1,034.0 tok/s | 321 → 3,821 MB | **-20.5% J/task** |
| **Phase 8: Dynamic QSA Budget (`1024`)** | 114.9 tok/s | **+19–20% @ 16–27K** | 64.0 tok/s | 1,034.0 tok/s | 321 → 3,821 MB | Auto on `--eco`/Fair+ |
| **Phase 9: Yukon MLXFast Ports** | 154.8 tok/s (`bench`) | **81.4 tok/s (+14.6%)** | **67.1 tok/s** | 1,035.2 tok/s | **320.5 → 3,854 MB** | **1.20 J/tok** (`88.3 W`) · **45–50.8 W** (`--eco`) |
| **Phase 10: Wide PLD + Margin Sampling + MTP KV Fix** | **314.5 tok/s** (`316.8` MTP=2, `4.7×`) | **87.4–94.1 tok/s** (code-edit **183.9–193.1 tok/s**) | **67.1 tok/s** | 1,004.1 tok/s | **314.5 → 3,560 MB** (`-272 MB` GPU) | Same `ThermalPacer` |
| **Phase 11: WHT-Q4 KV + Anthropic API + NVMe Ckpts** | **314.5 tok/s** | **86.9–94.1 tok/s** (`185.3` edits, `669` 28K pp) | **67.1 tok/s** | 1,004.1 tok/s | **314.9 MB** (`2,642 MB` footprint, **`21.8 GB` GPU**) | Same `ThermalPacer` |
| **Phase 14: `k8v4` KV + Parallel Radix QSA + DF2 Extras + `W=64` PLD + `ThinkLoopGuard`** | **353.8 tok/s** (`353.9` MTP=2, **`5.19×`**) | **91.8–110.2 tok/s** (`286.5–289.3` edits, **`724.3`** 28K pp) | **68.1 tok/s** | **1,016.8 tok/s** | **315.8–317.3 MB** (`1,281 MB` footprint, **`20.06–20.93 GB` GPU**) | Same `ThermalPacer` |
| **Phase 15: `DFlash2 Q8_0` + GQA-2h QSA + `W=128` PLD + `phrase-close` + `min_p`/`think_temp`/`han_damp`** | **`347.7` MTP=2** (`5.27×`) | **97.6–108.6 tok/s** (`262.8` edits, `670.1` 28K pp) | `66.0–67.1` | `1,011.2 tok/s` | **318 MB** (`1,347 MB` footprint, **`20.75 GB` GPU**) | Same `ThermalPacer` |
| **Phase 16: Tuned `UD-Q4_K_XL` MoE + `NVFP4` KV + `vllm#75697/#75424` Smart Checkpoints + Penalties + `DF2` Adapt** | **`336.3` Q4KXL** (`347.7` IQ4) | **`105.9` IQ4 / `104.0` Q4KXL** (`t=0.6`), **`294.4`** edits, **`736.6`** 28K pp | **`69.4 tok/s`** (`Q4_K_XL` record!) | `922.4` Q4KXL / `1,011` IQ4 | **317 MB** (`1,395 MB` live, **`20.73 GB` GPU**) | **`50.4×`** sibling TTFT · **`6.7×`** tool-loop TTFT |

**Final Phase 17 → 18 rerun:** `UD-Q4_K_XL`, `k8v4`, 256K limit, `--no-eco`. Warm `pp512` 742.2 → 796.3 tok/s. MTP=3 281.6 → 314.3 tok/s. Raw decode 65.0 → 64.5 tok/s. See Phase 18 below.

**Net gains vs initial engine:**
- **Bench decode (`MTP=3`):** `89.1 → 154.8 tok/s` (`W=6`) → `314.5 tok/s` (`W=32`) → **`353.8 tok/s`** (`W=64`, **`5.19×` over `MTP=0`**, **6.53× Ollama**); `MTP=0` raw `60.9 → 68.1 tok/s` (**+11.8%**)
- **Real coding (`temp=0.0` / `0.6`):** `57.6 → 94.5 / 93.9 tok/s` (Phase 12) → **`110.2 tok/s`** (`k8v4+DF2` greedy) / **`94.2 tok/s`** (`q4+DF2` `temp=0.6`), code-edits **`285.7–289.3 tok/s`**, cold 28.6K prefill **`724.3 tok/s`** (`+68.5%` vs OXIL `429.9`)
- **256K / 1M memory:** startup RSS **`7,135 → 315.8–317.3 MB` (-95.6%)**, startup Metal VRAM **`20.06 GB` (`q4`) / `20.08 GB` (`k8v4`) / `20.10 GB` (`q8`) / `20.17 GB` (`f16`)**, live 28.6K `phys_footprint` **`1,213–1,352 MB`** (`q4`/`k8v4`/`q8`, `27×` smaller than OXIL `34.82 GB`)
- **Quiet sustained power (`--eco`):** **`79.2 W → 42.2 W` (-46.7%)**

---

## 2. Chronological Engineering Timeline

### Phase 0 — Zero-Dependency Engine from Scratch
Built a single-model C++/ObjC++/Metal engine targeting `Qwen4-35B-A3B` directly, with no third-party dependencies:
- **Zero-copy GGUF v3 `mmap` loader** ([src/gguf.cpp](src/gguf.cpp)): binds the 20.52 GB core GGUF directly into a single Metal `newBufferWithBytesNoCopy` buffer. Weight bytes never copy into private RAM.
- **NVMe-streamed Engram** ([src/engram.cpp](src/engram.cpp)): opens the 11.52 GB `per_layer_token_embd.weight` split with `F_NOCACHE` so the OS file cache does not bloat RAM, backed by a bounded raw quantized row cache.
- **Full Qwen4 trunk + MTP Metal kernels** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)): 30 Gated DeltaNet linear layers, 10 QSA sparse-attention layers with learned block indexer, 4-stream HyperConnections, 256-expert top-8 MoE + shared expert, and `blk.40` Multi-Token Prediction (MTP) draft head.
- **Multi-turn FP16 prefix checkpoints**: saves GDN + PLE state (~33 MB per slot, 4 slots) at ChatML `<|im_end|>` boundaries for instant multi-turn and branching reuse.
- **Zero-copy GGUF LoRAs + OpenAI HTTP/1.1 server + CLI** ([src/server.cpp](src/server.cpp), [src/cli_config.cpp](src/cli_config.cpp), [src/main.mm](src/main.mm)): ChatML + Qwen4 XML tool calling, SSE streaming, `reasoning_content` splitting, and zero-flag `qwen4` CLI.
- **Starting numbers:** `89.1 tok/s` (`MTP=3`, greedy only), `57.6 tok/s` (`temp=0.6`, MTP off), `60.9 tok/s` (`MTP=0`), `7,135 → 7,308 MB` RSS at 256K.

---

### Iteration 1 — INT8 (`Q8_0`) KV Cache
**Problem:** FP16 KV cache across 10 QSA layers consumed ~5.4 GB at 256K (`7,308 MB` total RSS).  
**Change:** Added `qsa_prep_kv_store_q8` and `qsa_attn_gated_q8` ([src/kernels.metal](src/kernels.metal)) using interleaved `272 B/head` slots (`256 B` int8 + `16 B` `half[8]`, one scale per 32-element SIMD group so RoPE dims `0..63` and non-RoPE dims `64..255` never share a scale block) and `char4` vector loads. Added `--kv-cache q8|f16`.  
**Result:**
- 256K RSS dropped **`7,308 → 4,671 MB` (-2,637 MB / -36.1%)**; 128K RSS dropped `4,056 → 2,736 MB`.
- Decode speed held steady / slightly rose (`89.1 → 91.0 tok/s`) due to smaller KV bandwidth.
- Exact needle retrieval verified at 128K context.

---

### Iteration 2 — Indexer Ring Buffer + Lossless `temp > 0` MTP + Stacked LoRAs
**Problems:**
1. `idx_raw_k` allocated O(`max_seq`) memory even though QSA block pooling only needed recent raw keys.
2. MTP speculative decoding was disabled whenever `temp > 0`, leaving real coding runs stuck at `57.6 tok/s`.
3. Only one LoRA could be loaded at a time.

**Changes:**
- Replaced full-length `idx_raw_k` with a fixed ring buffer (`512` → later `1024` rows) plus 11 KB checkpoint tails.
- Added exact speculative rejection sampling in [src/engine.mm](src/engine.mm): accept draft token `d` with probability `P(d)`, otherwise resample from normalized `P(x | x != d)` — mathematically identical to target `(temp, top_k, top_p)`.
- Added comma-separated stacked zero-copy GGUF LoRAs (e.g., `--lora bugfix,multilingual`) and 2-row MoE optimizations.

**Result:**
- 256K RSS dropped another **`-703 MB` (`4,671 → 3,968 MB`)**.
- Real `temp=0.6` coding jumped **`57.6 → 76.3 tok/s` (+32.5%)**.
- 256K `MTP=3` bench reached **`95.7 tok/s`**.

---

### Iteration 3 — FR-Spec Draft Pruning + O(1) Prompt Lookup Decoding + `StorageModePrivate` GPU Buffers
**Problems:**
1. `blk.40` MTP drafting spent `6.04 ms` per step mostly in the full 248,320-token LM head.
2. Shared GPU scratch/KV buffers faulted into RSS eagerly (`3,790 MB` startup RSS).
3. Rollback snapshots used FP32.

**Changes:**
- **FR-Spec draft shortlist**: pruned `blk.40`'s draft LM head (`matvec_q6_k_indexed`) to the top 65K common tokens plus an O(1) bitset-deduped dynamic set of special + prompt + generated tokens. Cut 3-step MTP draft time from **`6.04 → 2.43 ms`**.
- **O(1) Prompt Lookup Decoding (PLD)**: added full-context 6-gram / 4-gram hash tables (`PldIndex`) for 0-ms drafting when repeating identifiers, code, or paths.
- **`MTLResourceStorageModePrivate` GPU buffers + FP16 snapshots**: moved KV caches, GDN states, and rollback snapshots to demand-paged private GPU memory.

**Result:**
- Startup RSS collapsed **`3,790 → 324 MB` (-91.5%)**; peak bench RSS dropped to `3,850 MB`.
- `MTP=3` bench hit **`103.0 tok/s`**; `temp=0.6` coding hit **`79.9 tok/s`**.

---

### Iteration 4 — Concurrent Metal Dispatch, 2-Row/SIMD Kernels, Fusions & Async Engram (Waves 1–4)
Deep GPU profiling (`qwen4-metal profile`) showed `B=4` trunk + 3-step MTP taking `29.15 ms`. Four waves of kernel and scheduling work cut it to **`23.81 ms` (-18.3%)**:
- **Wave 1 (2-row/SIMD matvecs):** vectorized `Q8_0`, `Q5_K`, and `Q6_K` matmuls (LM head `-19.3%`: `2.02 → 1.63 ms`).
- **Wave 2 (`MTLDispatchTypeConcurrent`):** overlapped `SharedExp` with routed `MoE`, `wqkv_z` with `ssm_beta_alpha`, and QSA `Q/K/V/idx` projections (QSA `-50.6%`: `2.69 → 1.33 ms`).
- **Wave 3 (Kernel fusions + 256-TG GDN recurrence):** fused `hc_combine_rms` (78 fewer dispatches), `gdn_conv1d_silu_l2`, and `moe_reduce_8_shexp_f4`; switched `gdn_recurrent_prefill` to 256-TG register tiling for all `B >= 1` (GDN rec `-44.4%`: `1.78 → 0.99 ms`).
- **Wave 4 (Async double-buffered Engram + native `__fp16`):** deduplicated Engram misses per batch, prefetched the next prefill chunk asynchronously on GCD (`buf_ple_emb[2]`), and replaced software half-float conversion with native ARM64 `__fp16` in a 19.1 MB 4-way set-associative cache (`11.6 ms` total SSD time on bench).
- Made `MTP=3` the engine and server default.

**Result:**
- 256K bench: **`114.9 tok/s`** (`MTP=3`, `4.23 tok/step`), **`106.3 tok/s`** (`MTP=2`), **`64.0 tok/s`** (`MTP=0`).
- Warm `pp512`: **`1,025.9 tok/s`** (vs `654.6 tok/s` in `llama-bench`).
- Real `temp=0.6` coding: **`81.6 tok/s`** (`75.2 tok/s` with 2 stacked LoRAs).
- 256K RSS: **`321 MB` startup → `3,821 MB` peak** (`-47.7%` vs initial).

---

### Phase 5 — Real-World OpenCode Eval & The Hidden Tokenizer Bug
Ran OpenCode (`opencode v2.5.1`) live in a Rex vsplit against a real open-source repo (`jmespath/jmespath.py`, 3 tasks: variadic arg bug, `min_by`/`max_by` mixed key bug, new `unique(array)` built-in).

**What broke on run #1:**  
At ~30K context, the model found the exact bug in `jmespath/functions.py`, then looped on failing `Edit` tool calls because it output paths with spaces after punctuation: `/ private/ tmp/ qwen4- opencode- eval/ tests/ test_ functions. py`.

**Root causes found:**
1. **Broken pre-tokenizer ([src/tokenizer.cpp](src/tokenizer.cpp)):** `Qwen4` uses a 7-branch regex where `'/private'`, `'/tmp'`, `'_functions'`, `'.py'`, `' ('`, `' ->'`, `'\ta'` are single BPE tokens (`[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+` and ` ?[^\s\p{L}\p{M}\p{N}]+`). The old `pretokenize()` emitted standalone `"/"`, `"-"`, `"_"` tokens, teaching the model to predict spaces after them.
2. **Greedy default + fixed RNG seed:** [src/server.cpp](src/server.cpp) defaulted omitted `temperature` to `0.0`, and [src/engine.mm](src/engine.mm) hardcoded `std::mt19937 rng(42)`, causing retries to replay identical loops.

**Fixes:**
- Rewrote `pretokenize` in [src/tokenizer.cpp](src/tokenizer.cpp) with UTF-8 letter/mark/space classification matching the exact 7-branch `qwen4` regex. Verified **3,090 / 3,090 exact tokens** vs `llama-tokenize` on `jmespath/functions.py` and **123 / 123** on a Unicode/path/code stress corpus. OpenCode turn-1 prompt shrank **`18,567 → 17,094` tokens (-7.9%)**.
- Set omitted server temperature default to `0.6f` (official Qwen4 coding recommendation; honors explicit `0`) and seeded `mt19937` with `std::random_device` when `temp > 0`.

**Result on clean re-run (all 3 OpenCode tasks, `--lora bugfix`):**
- **3/3 tasks passed in 4m 34s** (`47` turns, `48/48` clean tool calls, zero path-spacing loops).
- **100/100 unit tests** passed (+28 tests written by OpenCode) + **9/9 adversarial edge cases** passed (including $O(N)$ `_unique_key` separating `bool` from `int` while equating `1 == 1.0` and order-independent nested dicts, plus unified `_create_key_func` refactor).
- **Prefix cache:** **96.6% hit rate** (`1,074,280 / 1,112,376` prompt tokens); Tasks 2 & 3 restored `16,967` cached tokens (~99.3% of OpenCode's prompt) directly from checkpoints on turn 1.
- **Speed & Memory:** `534.9 tok/s` avg new prefill, `74.5 tok/s` avg / **`123.0 tok/s` peak** decode, flat `3,976–4,015 MB` RSS up to 30.9K context.
- **Energy:** `12.9 W` idle → `72.1 W` avg (`84.2 W` peak), `~5.49 Wh` total (`~4.51 Wh` above idle = ~4.5% of a 100 Wh laptop battery for all 3 tasks).

---

### Phase 6 — Energy, Thermal & Fan Control (From Broken Caps to Closed-Loop GPU Pacing)
**Attempt #1 (failed A/B test — reverted):**  
First `--eco` mode pinned Engram to E-cores and capped prefill chunks to `B=64` (vs `256`) and `MTP <= 2` (vs `3`). An apples-to-apples OpenCode A/B test proved this **hurt** energy efficiency:
- Prefill dropped `-51.3%` (`664.9 → 324.1 tok/s`) because `B=64` read the 20 GB weights **4× more often per token**.
- Sustained power barely moved (`79.8 W → 74.1 W`, only `-5.7 W`), so prefill energy got **`+81%` worse** (`123 → 223 J/1K tok`) and decode energy got **`+10%` worse**.

**Attempt #2 & #3 (kept — dynamic closed-loop `ThermalPacer`):**  
- Kept E-core Engram pinning (`QOS_CLASS_UTILITY`) **always on** (free, keeps P-cores asleep).
- Removed `B=64` and `MTP<=2` caps completely so every active GPU burst runs at minimum Joules/token.
- Built `ThermalPacer` in [src/engine.mm](src/engine.mm) using `NSProcessInfo`:
  - **`--eco=auto` (default):** `0.0x` pacing on cool short bursts (`1,034 tok/s` `pp512`, `154.7 tok/s` `tg128` 32K bench); smooth virtual heatsink ramp (`45s` heat / `30s` cool) up to `~0.41x` (`72.5 W`) under long unbroken AC load; dynamic hardware steps on macOS `Fair` (`0.65x`) → `Serious` (`1.50x`) → `Critical` (`2.50x`), ramping back down when cool. Under macOS **Low Power Mode** while `Nominal`, software pacing stays `0.0x` so hardware voltage/clock scaling minimizes battery Joules.
  - **`--eco` (`on(quiet)`):** `1.80x` GPU duty-cycle pacing (`~36%` duty) right away, dropping 60s pure-active SMC hardware power from **`79.2 W → 42.2 W` (-37.0 W / -46.7%)** at `214–307 tok/s` prefill and `18.3–23.9 tok/s` decode.
- Also fixed a bug caught during testing where cold Metal shader compilation (~12s) initially credited `39%` fake GPU heat (`active_s` capped at `1.0s` per call).

---

### Phase 7 — Tier 1 Creative Experiments (Routing, Sampling & Activation Steering)
Built all 4 Tier 1 research ideas behind opt-in flags, ran a controlled 4-problem Python coding bake-off (`temp=0.6`, auto unit-tested, 2,800-token cap) plus alternating 4-shot A/B checks, and kept only the winners:

| Experiment | Measured Result | Verdict |
|---|---|---|
| **Baseline** (`temp=0.6`, `--lora none`) | `50.4 tok/s`, `10,817` tok, `216.3 s`, `11,360 J`, `1/4` pass (3/4 hit 2,800-tok `<think>` cap) | Reference |
| **1. Dynamic MoE Expert Skipping** (`w[k] < beta * w[0]`) | Only `+2.4–3.8%` raw speed (`MTP0 65.7→68.2`, `MTP3 153.5→158.6`); `Paris` logit dropped `-0.5` to `-1.3` | **Rolled back** |
| **2. Hesitation-Word Logit Bias** (`-2.5` on `"Wait"`, `"Actually"`, etc. inside `<think>`) | `51.3 tok/s`, `10,955` tok (`+1.3%`), `10,927 J`, `1/4` pass | **Rolled back** |
| **3. Entropy-Adaptive Temperature** (`H < 0.35` nats → greedy snap, ramp `0.35..1.20`) | **`61.9 tok/s` (`+22.8%`)**, `-20.5%` J (`9,029 J`); confirmed **`+20.8%`** (`52.6 → 63.6 tok/s`) in 4-shot alternating A/B; zero effect at `temp=0` | **Kept & enabled by default** |
| **4. 8 KB Activation Steering (`ASC`)** (`concise - verbose` unit vector at layers `18..26` inside `<think>`) | `alpha=0.8`: **`-30.7%` tokens** (`10,817 → 7,497`), **`2/4` pass** (zero truncation), **`2.87×` fewer Joules/pass** (`3,963 J`); `alpha=2.0`: `0/4` pass (too aggressive) | **Kept opt-in** ([loras/concise-think-steer.bin](loras/concise-think-steer.bin)) |

---

### Phase 8 — Tier 2 Experiments (Tree MTP & Dynamic QSA Sparse-Attention Budget)

- **Exp #5 — `B=4` 2-Branch Tree MTP (`[t0, a1, a2, b1]`):** Tested and **rolled back** (see Graveyard #9 below).
- **Exp #6 — Dynamic QSA Sparse-Attention Budget (`--qsa-budget`, `--qsa-think-budget`):** Qwen4's 10 QSA layers attend to the top `2,048` tokens (`512` pooled 4-token blocks) once context exceeds 2K. Tested halving/quartering that budget on a **27,287-token real Metal code haystack** with 3 buried needles (at 10%, 50%, 85% depth) plus a **16K `bench` sweep**:

| QSA Budget | 27.3K 3-Needle Recall | 27.3K Prefill | 27.3K Decode | 16K Bench `MTP=3` Prefill | 16K Bench `MTP=3` Decode |
|---|---:|---:|---:|---:|---:|
| `2048` (default, 512 blks) | 3/3 exact | 494.1 tok/s | 70.5 tok/s (`2.79 t/s`) | 510.4 tok/s | 72.0 tok/s |
| **`1024` (256 blks)** | **3/3 exact** | **539.2 tok/s (+9.1%)** | **84.8 tok/s (+20.3%)** | **605.2 tok/s (+18.6%)** | **85.7 tok/s (+19.0%)** |
| **`512` (128 blks)** | **3/3 exact** | **559.9 tok/s (+13.3%)** | **76.6 tok/s (+8.7%)** | **654.8 tok/s (+28.3%)** | **101.6 tok/s (+41.1%)** |
| `256` (64 blks) | 3/3 exact | 422.9 tok/s* | 49.3 tok/s* | 584.9 tok/s* | 63.6 tok/s* |

*\*Hit macOS thermal throttling after 4 consecutive 27K/16K `--no-eco` runs.*

**Kept:** Full `2048` stays default when cool for exact model-spec fidelity; `--eco` and thermal `Fair`–`Critical` states automatically scale QSA budget to **`1024`** (halving long-context QSA KV bandwidth while preserving 3/3 needle recall), and `--qsa-budget <N>` / `--qsa-think-budget <N>` are exposed for explicit long-context speedups (`+19%` to `+41%`).

---

### Phase 9 — Yukon MLXFast Kernel Ports & Confidence-Gated MTP Pruning
Audited the 58 promoted submissions in Eigen Labs' `Layr-Labs/mlxfast-qwen4-35b-a3b-engine` challenge (`405.1 tok/s` on M5 Max 128 GB with NAX + RAM-resident PLE). `qwen4-metal` already had dequantize-once `B=4` Q6_K LM head (`matmul_q6_k`), single-launch stacked `B=4` GDN verify (`1.00 ms`), GPU expert bucketing, and FR-Spec drafting. Ported the remaining lossless ideas to M3 Max and kept only the verified winners:

| Optimization | Measured Result (M3 Max) | Verdict |
|---|---|---|
| **Parallel 2-stage target `argmax_vocab_part/final`** (64 TGs/row vs 1 TG) | `MTP=0 tg128`: **`66.3 → 67.1 tok/s`** (`1932 → 1906 ms`, `+1.2%`) | **Kept** |
| **Fused `mtp_fuse_embed_norms`** (2 concurrent TGs replace 4 kernels + 3 barriers/step) | `-9` launches, `-6` barriers per verify round; deleted 3 unused `buf_mtp_*` buffers | **Kept** |
| **Parallel `argmax_draft_part/final` + `top1-top2` confidence-gated MTP pruning** | Warm greedy: **`77.5 → 82.7 tok/s`** (`+6.7%`, B+ tree `83.1 tok/s`); `temp=0.6` Python coding: **`71.0 → 81.4 tok/s`** (`+14.6%`, `56.6%` acc; B+ tree `81.3 tok/s`, `59.8%` acc) | **Kept** |
| **Warm-up fix in `profile`** for `MTP draft chain (3 steps)` | Removed cold `blk.40` page-fault skew (`8.28 ms` cold → `2.64 ms` warm) | **Kept** |
| **`49,152` FR-Spec shortlist** (vs `65,536`) | Overfit to Yukon's 3 judge prompts; dropped technical English MTP acceptance `2.21 → 1.92 tok/step` (`83.8 → 74.8 tok/s`) | **Rolled back** |
| **Fused 4-pair `matvec_q6_k_draft_argmax`** | 4× fewer TGs lowered occupancy (`+0.19 ms` slower than `matvec_q6_k` + 16-TG L2 `argmax_draft`) | **Rolled back** |
| **Serial 1-TG `moe_router_select_bucket`** | Serializing `B=4` top-k on 1 TG added `+0.83 ms` vs parallel 4-TG `moe_router_select` | **Rolled back** |
| **2-row `hc_down_inject` & 2-row grouped MoE down** | Register spills on M3 Max (`+0.28 ms` HC, `+0.51 ms` MoE) | **Rolled back** |
| **Fused `moe_reduce_hc_combine_rms`** | 4 HC streams re-read the 8-expert partial buffer 4× (`+40 MB` L2 traffic/step) | **Rolled back** |

Verified `24/24` exact `verify --kv-cache f16` parity (`Paris` logit `17.1052`), `test-cache --kv-cache q8` `EXACT MATCH`, and `320.5 MB` startup RSS (zero weight duplication).

**Hardware SMC power & energy (60s pure-active `temp=0.6` Python coding loop, 512 tok/req, whole-system `AppleSmartBattery` telemetry):**
- **`--no-eco`:** `73.7 tok/s` sustained (`8,704` tok across 17 reqs), **`88.3 W`**, **`1.198 J/tok`** (`1,198 J / 1K tok`).
- **`--eco` (quiet):** `25.0 tok/s` sustained (`2,560` tok across 5 reqs, up from `18.3–23.9 tok/s` in Phase 6), **`50.8 W` avg / `45.0–46.6 W` steady** (`-37.5 W` / `-42.5%` power), **`2.030 J/tok`** whole-system (reflects fixed ~15 W display/SoC baseline over 3× longer wall time).

---

### Phase 10 — Adaptive Wide Copy-Prefix PLD (`W = 6 → 20 → 32`), Lossless GPU-Margin Sampling & MTP Relative-KV Fix
Audited the remaining Yukon MLXFast commits (`151a816...main`) and ported the one zero-weight-RAM technique with broad real-world leverage (**Wide Copy-Prefix PLD verify windows**), plus fixed three bottlenecks uncovered while benchmarking:

1. **3-Stage Adaptive Wide PLD (`W = 6 → 20 → 32`) with 0 MB extra snapshot VRAM** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)):
   - Starts 6-gram PLD matches conservatively at `B <= 6` (`snap_stride = 1`, zero replay cost on coincidental short matches).
   - On a confirmed full `5/5` copy accept, ramps to `B = 20` (`snap_stride = 4`, using all 5 existing FP16 snapshot slots) hitting existing `simdgroup_matrix` (`BM = 32`) MMA GEMMs + CSR MoE (`use_csr`).
   - On a confirmed full `19/19` copy accept (24+ consecutive verbatim tokens), shifts to `B = 32` (`snap_stride = 8`, filling 100% of the `BM = 32` tile using 4 existing snapshot slots). On mid-span rejection, restores the nearest strided snapshot and replays only the `1..7` remainder tokens (`n_logits = 0`, preserving `buf_h_trunk[accepted]`).
   - Lazy shared allocation (`alloc_shared_lazy`) for `buf_logits` avoids startup `memset` (`-5.6 MB` startup RSS).
2. **Exact GPU-Margin Sampling Fast-Path + ARM NEON Top-K** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)):
   - Extended `argmax_vocab_part` / `argmax_vocab_final` to also emit the exact `top1 - top2` logit margin (`buf_vocab_margin`) at zero extra GPU latency.
   - Whenever `margin >= temp * log((k - 1) * top_p / (1 - top_p))` (e.g. `>= 3.535` at `temp=0.6, k=20, top_p=0.95`), `P(top1) >= top_p` is mathematically proven and sampling skips scanning all `248,320` floats on CPU (`~3.3 ms/tok → 0 ms`).
   - Vectorized the fallback `build_filtered_probs` scan with 16-wide `<arm_neon.h>` SIMD (`vmaxq_f32` / `vmaxvq_f32`) for uncertain tokens.
3. **MTP Relative-KV Fix (`blk.40`) & MoE Indirect-Dispatch Fence** ([src/engine.mm](src/engine.mm)):
   - `blk.40` (MTP) previously ran `enc_qsa_layer` at `pos0 = cur_pos_ + k` over unprefilled/uninitialized KV slots (`0..cur_pos_-1`) and allocated full `262,144`-token KV buffers. Switching MTP QSA to relative slots `0..k` (`kMaxDraft = 6`) removed uninitialized VRAM reads, freed **`288 MB` (`q8`) / `512 MB` (`f16`) Metal VRAM**, and made MTP attention O(1) at any context length.
   - Added a compute-encoder boundary after `p_moe_bucket` / `p_moe_bucket_csr` so the Metal Command Processor always sees freshly written `buf_indirect_gu` / `buf_indirect_dn` arguments (which `MTLBarrierScopeBuffers` does not fence).

| Benchmark (`--kv-cache q8 --no-eco`) | Phase 9 (`W=6`) | `W=16` | `W=20` | `W=6→20→32` | Notes |
|---|---:|---:|---:|---:|---|
| `bench [MTP=3] tg128` | `155.8 tok/s` (`6.00`) | `215.0 tok/s` (`14.11`, `3.25×`) | `250.7 tok/s` (`15.88`, `3.77×`) | **`314.5 tok/s`** (`316.8` MTP=2, **`4.69–4.73×`**) | Nominal AC (`MTP=0` `67.0 tok/s`, `pp512` `1,004 tok/s`) |
| Code-edit (`temp=0`, 340 tok) | — | `160.9 tok/s` (`2.45×`) | **`190.9 tok/s`** (`2.87×`) | **`183.5 tok/s`** (`2.76×`, `11.76 tok/step`) | **100% byte-exact** (`1,325` chars vs `MTP=0`) |
| Code-edit (`temp=0.6`, 340 tok) | — | `100.2 → 157.0 tok/s` (`+56.7%`) | **`193.1 tok/s`** (`12.63`) | **`183.9 tok/s`** (`2.76×`, `11.76 tok/step`) | GPU margin snap + NEON cut `1,228 ms` CPU scan |
| Non-repeating B+ tree (`temp=0`) | `83.1 tok/s` | `85.9 tok/s` | **`86.2 tok/s`** | `0%` regression | `W` stays at `6` when no long copy span exists |
| Non-repeating B+ tree (`temp=0.6`) | `81.3 tok/s` | **`94.1 tok/s`** (`+15.7%`) | `87.4 tok/s` (`+7.5%`) | — | Zero quality change |
| Startup RSS / Metal VRAM (`q8`) | `320.5 MB` / `23,191 MB` | `314.9 MB` / `22,903 MB` | `314.8 MB` / `22,907 MB` | **`315.0 MB` / `22,919 MB`** | **`-5.5 MB` RSS, `-272 MB` GPU (`-512 MB` `f16`)** |

Verified `24/24` exact `verify --kv-cache f16` (`Paris` logit `17.1052`), `test-cache --kv-cache q8` `EXACT MATCH` (`ckpt=yes`), and `100%` byte-exact `MTP=0 == MTP=3` parity on the 340-token Python code-edit refactor (exercising stride-4 and stride-8 mid-span remainder replays).

---

### Phase 11 — Walsh-Hadamard 4-Bit KV (`--kv-cache q4`), Anthropic `/v1/messages`, NVMe Checkpoints & OXIL Head-to-Head
Ported the 3 highest-ROI server/memory features inspired by OXIL while keeping zero external dependencies, then benchmarked `qwen4-metal` directly against `OXIL v0.1.10` (`Swift-Qwen4-35B-A3B-MLX-4bit` + `DFlash2`) on the same M3 Max (64 GB, `nominal` thermal):

- **Walsh-Hadamard rotated `Q4_1` KV cache (`--kv-cache q4`):** 160 B/head (`128 B` packed nibbles + `32 B` `half2(scale, min)[8]`) with an orthogonal 32-element SIMD `wht32` rotation on Q/K/V ([src/kernels.metal](src/kernels.metal)). Cut 256K Metal VRAM to **`21,799 MB`** (`-1.12 GB` vs `q8`, `-3.52 GB` vs `f16`), halved 4-bit `Paris` logit delta (`16.929 → 17.202` vs `17.105` FP16), passed `test-cache --kv-cache q4` `EXACT MATCH`, and passed 28.6K needle recall (`ORBITAL-7391`) at `668.9 tok/s` prefill.
- **Native Anthropic `/v1/messages` + `/v1/messages/count_tokens`:** Added full sync + SSE streaming (`message_start`, `content_block_*`, `thinking_delta`, `text_delta`, `input_json_delta`, `message_delta`, `message_stop`) with `tool_use`/`tool_result` mapping in [src/server.cpp](src/server.cpp) so Claude Code connects directly via `ANTHROPIC_BASE_URL`.
- **NVMe disk prefix checkpoints (`--checkpoint-dir <DIR>`):** Persists FP16 GDN/PLE state + QSA KV + indexer pool to `.q4ck` files with `F_NOCACHE` (zero OS page-cache bloat) and FNV-1a prefix matching. Saved `34.0 MB` in `44 ms`, restored cold after restart in `112 ms`, and matched fresh output **100% byte-exact** on `WHT-Q4` KV.

| Identical HTTP Prompt (M3 Max 64 GB, `nominal`) | `qwen4-metal` (`WHT-Q4`, GGUF, no DFlash2) | `OXIL v0.1.10` (`TQ4` + `DFlash2` + `MTP`, PLE RAM) | Winner |
|---|---:|---:|---|
| Fresh coding (`temp=0.0`, 256 tok) | `87.2 tok/s` (`116 ms` TTFT) | **`93.3 tok/s`** (`37.3 s` cold TTFT) | OXIL decode / `qwen4-metal` TTFT |
| Fresh coding (`temp=0.6`, 256 tok) | `86.9 tok/s` (`111 ms` TTFT) | **`126.3 tok/s`** (`33 ms` warm TTFT) | **OXIL (+45%)** |
| Real Python code-edit (`temp=0.0` / `0.6`, 340 tok) | `180.7` / `185.3 tok/s` | **`320.2` / `387.3 tok/s`** (`al=14.74`) | **OXIL (+77–109%)** |
| Cold 28.6K Needle prefill (`28,580 tok`) | **`668.9 tok/s`** (`42.7 s`, `PASS`) | `429.9 tok/s` (`66.5 s`, `PASS`) | **`qwen4-metal` (+56%)** |
| 28.6K Turn-2 cached TTFT | `362 ms` (throttled; `~150 ms` cool) | **`91 ms`** (`133.5 tok/s`) | **OXIL** |
| Process `phys_footprint` (live 28.6K) | **`2.64 GB`** (`315 MB` startup RSS) | `34.82 GB` (`36.1 GB` peak, PLE in RAM) | **`qwen4-metal` (-32 GB)** |
| Quiet `--eco` / LoRAs / zero deps | **`42–50 W` `--eco`, GGUF LoRAs, zero deps** | Unthrottled, Vision, 1M ctx, batching `B=1..16` | Depends on use case |

*Note: Phase 12 below closes the warm-decode gap directly inside `qwen4-metal` with native zero-copy `DFlash2` + `B=8..32` kernel tuning while keeping `2.78 GB` `phys_footprint` and `--eco`.*

---

### Phase 12 — `B=8..32` Verify Tuning (`gemm_sg16` + CSR `cnt==1`) & Native Zero-Copy `DFlash2` (`--dflash <DIR>`)
Closed the warm-decode gap against OXIL while keeping `qwen4-metal`'s zero external dependencies (`Metal` + `Foundation` only), zero-copy `mmap` weights, `2.78 GB` live `phys_footprint`, and `--eco` support:

1. **Medium-Batch `gemm_sg16` (`BM=16, BN=32, BK=32`) & Zero-Barrier CSR `cnt==1` MoE** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)):
   - Added `gemm_sg16_{q8_0, q4_k, q5_k, q6_k, bf16}` (`4` threads/row, `1–2` MMA accumulators/SG, `4.8 KB` TG mem, `2×` TGs vs `BM=32/BN=64`, vectorized `uint4` BF16 loads) for `B = 7..16`, plus kept fused `BT=4` `hc_down_inject` up to `B = 32` (fixing an `87.5%` GPU-idle `gemm_sg_q8_0_n16` cliff on `N = 260`). Cut `B = 8` verify `37.96 → 33.91 ms`, `B = 16` verify `58.82 → 48.18 ms` (`HC 19.37 → 8.57 ms`, `2.26×`), and `B = 32` wide PLD `66.84 → 60.42 ms`.
   - Added zero-barrier 2-row/SIMD `cnt == 1` scalar fast paths directly inside `moe_gate_up_csr_iq4xs` and `moe_down_csr_q4k` plus a 64-bit register bitmask in `moe_bucket_experts`, accelerating `B = 8..32` verify and pushing 28.6K cold prefill from `668.9 → 678.7 tok/s`.
2. **Native Zero-Copy `DFlash2` Block-Diffusion Drafter (`--dflash <DIR>`)** ([src/kernels.metal](src/kernels.metal), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/cli_config.h](src/cli_config.h), [src/cli_config.cpp](src/cli_config.cpp), [src/main.mm](src/main.mm)):
   - Hand-rolled safetensors parser + single `newBufferWithBytesNoCopy` `mmap` over `RadixArk/Qwen4-35B-A3B-Dflash2` (`753.7 MB` BF16, **`0 MB` weight copy into RSS**).
   - Captures `PostNextHcMix` target taps (`il ∈ {20, 24, 28, 32, 36}`) inside the trunk encoder, fuses context KV ring updates (`5 × 2 × 2040 × 128` FP16 = `10.4 MB`, saved/restored in RAM prefix checkpoints) into the same command buffer as the 5-layer `B = 8` causal grouped-conv + sliding-window GQA draft pass, reuses target `tok_embd` and `65,536 + 320` `output_w` (`4.99 ms` warm draft), and runs exact GPU Top-16 + low-rank bilinear `CandidateSelector` (`rank = 256`).
   - Exact lossless verification: greedy (`temp = 0`, `4.55 tok/step`) with MoE-aware dynamic depth `k*`, exact Leviathan rejection sampling (`min(1, p(d)/q(d))`, residual `max(0, p - q)`) at `temp > 0` (`5.10 tok/step`), `7` FP16 rollback snapshot slots (`snap_stride = 1` for `B <= 8`), and seamless fallback to `W = 6 → 20 → 32` wide PLD on copy spans.

| Identical HTTP Prompt (M3 Max 64 GB, `nominal`) | Phase 11 (`WHT-Q4`, no DFlash2) | Phase 12 (`WHT-Q4` + `DFlash2` + `SG16`) | `OXIL v0.1.10` (`TQ4` + `DFlash2`, PLE RAM) |
|---|---:|---:|---:|
| Fresh coding (`temp=0.0`, 256 tok) | `87.2 tok/s` (`116 ms`) | **`94.5 tok/s`** (`107.4` peak, `119 ms`) | `93.3 tok/s` (`37.3 s` cold) |
| Fresh coding (`temp=0.6`, 256 tok) | `86.9 tok/s` (`111 ms`) | **`93.9 tok/s`** (`100.0` CLI peak, `107 ms`) | **`126.3 tok/s`** (`33 ms` warm) |
| Real Python code-edit (`temp=0.0` / `0.6`, 340 tok) | `180.7` / `185.3 tok/s` | **`269.9` / `270.6 tok/s`** (`+47%`, `40 ms` TTFT) | **`320.2` / `387.3 tok/s`** |
| Cold 28.6K Needle prefill (`28,580 tok`) | `668.9 tok/s` (`42.7 s`) | **`678.7 tok/s`** (`42.1 s`, `PASS`) | `429.9 tok/s` (`66.5 s`, `PASS`) |
| 28.6K Turn-2 cached TTFT / decode | `362 ms` | **`145 ms` / `148.2 tok/s`** (`PASS`) | **`91 ms`** / `133.5 tok/s` |
| Process `phys_footprint` (live 28.6K) | `2.64 GB` (`315 MB` RSS) | **`2.78 GB`** (`317 MB` startup RSS, `0 MB` copy) | `34.82 GB` (`12.5×` more RAM) |
| Quiet `--eco` / LoRAs / zero deps | Yes | **Yes (`--eco` 100% byte-exact, 42–50 W)** | No `--eco`, no GGUF LoRAs |

*Why OXIL remains faster on `temp=0.6` (`126.3` vs `93.9 tok/s`) and peak code-edit (`387` vs `271 tok/s`): `qwen4-metal` keeps Unsloth `UD-IQ4_XS`'s higher-precision `Q8_0`/`Q5_K`/`Q6_K` dense layers + zero-copy `BF16` DFlash2 + NVMe Engram (`2.78 GB` footprint), whereas OXIL runs 4-bit affine everywhere + Q8 DFlash2 + RAM-resident PLE (`34.8 GB` footprint).*

Verified `verify --kv-cache f16` `24/24` exact (`Paris` logit `17.1052`), `test-cache --kv-cache q4 --dflash` `EXACT MATCH`, and `--eco` vs `--no-eco` `64/64` byte-exact parity.

---

### Phase 13 — Demand-Backed KV Growth, KV-Preserving Thinking Toggle & Split-KV `B=1` QSA Attention
Evaluated three high-level architectural concepts inspired by `llm.asm` on Apple M3 Max and kept all three after every experiment passed its parity and speed/memory gates:

1. **Demand-Backed / Grow-on-Use KV Cache & Indexer Pool** ([src/engine.mm](src/engine.mm)):
   - Starts the 10 trunk QSA layers (`kv_k`, `kv_v`, `idx_pool_k`, `buf_idx_scores`) at `min(max_seq, 8192)` tokens (`~35–145 MB`) instead of eagerly allocating full `max_seq` (`256K` / `1M`), then grows on demand in `8K`-aligned doubling steps (coalesced once upfront per prompt in `eval_tokens()` and on `restore_disk_checkpoint()`), preserving live + checkpoint KV via a single GPU blit and reusing grown buffers across `reset()`.
   - Startup Metal allocation (`256K`, no DFlash2): `f16` **`25,319 → 20,143 MB` (`-5.05 GB`)**, `q8` **`22,919 → 20,068 MB` (`-2.78 GB`)**, `q4` **`21,799 → 20,033 MB` (`-1.72 GB`)**. `--max-seq 1m` with `DFlash2` (`q4`) starts at **`20,878 MB`** (`316 MB` RSS — identical to `256K`!). Verified seamless `8192 → 16384` growth on a `15,363`-token prompt + NVMe `.q4ck` cold restore (`92 ms`, `APOLLO-8841` PASS).
2. **KV-Preserving Thinking Toggle** ([src/tokenizer.cpp](src/tokenizer.cpp)):
   - Keeps the system header stable (`"Reasoning effort is set to high."`) when toggling `thinking=off` while still emitting `<think></think>` at the assistant generation suffix.
   - Multi-turn `Turn 1 (ON, 1,971 tok) → Turn 2 (OFF, 1,993 tok) → Turn 3 (ON, 2,023 tok)`: Turn 2 hit **`cached=1966 ckpt` (`98.6%`)** in **`378 ms`** with `0` leaked reasoning chars (`FALCON-42`), and Turn 3 hit **`cached=2001` (`98.9%`)** in **`499 ms`** with reasoning resumed (previously `0%` cache hit on every toggle).
3. **2-Pass 4-Split QSA Attention for `B=1` Long-Context Decode** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)):
   - Splits each of the 16 Q heads across 4 threadgroups (`64` TGs total vs `16`, saturating all 40 M3 Max GPU cores) when `B == 1 && seq_len >= 512`, followed by a tiny `64 KB` L2 merge + gate kernel (`qsa_attn_split_{f16,q8,q4}` + `qsa_attn_split_merge`).
   - Unanimous 6/6 wins across `f16`, `q8`, `q4` (10 QSA layers total, including `Q/K/V/O` matvecs):

| `B=1` QSA Full Layers (10×) | `1-pass` (`16` TGs) | `split-4` (`64` TGs) | Speedup |
|---|---:|---:|---:|
| `f16` `pos=2048` / `8192` | `2.24` / `2.04 ms` | **`1.41`** / **`1.65 ms`** | **`1.59×`** / **`1.24×`** |
| `q8` `pos=2048` / `8192` | `3.97` / `2.13 ms` | **`1.62`** / **`1.65 ms`** | **`2.45×`** / **`1.29×`** |
| `q4` `pos=2048` / `8192` | `2.31` / `1.99 ms` | **`1.42`** / **`1.67 ms`** | **`1.63×`** / **`1.19×`** |

Verified `verify --kv-cache f16 -n 24` (`Paris` logit `17.1052`, 24/24 exact), `test-cache --kv-cache q4` (`EXACT MATCH`), and `B=1` `--mtp 0` 15.4K needle recall (`APOLLO-8841`).

---

### Phase 14 — Dec 2026 Optimizations: `k8v4` KV, Parallel Radix QSA Top-K, `DFlash2` Extras, `W=64` PLD, `M=1` HC & `ThinkLoopGuard`
Applied seven targeted findings from December 2026 Metal/Qwen4 repos (`filliptm`, `PolyStrata`, `oMLX`, `turboquant_plus`, `qwen4-m3pro-turbo`) plus two audit-caught correctness bugs (`moe_router_select` `sbuf[0]` race and `.q4ck` KV-mode filename collision):
- **Asymmetric `--kv-cache k8v4` KV** ([src/kernels.metal](src/kernels.metal), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/cli_config.cpp](src/cli_config.cpp), [src/main.mm](src/main.mm)): Separate K/V strides (`272 B/head` Q8_0 K without WHT + `160 B/head` WHT-Q4 V = `432 B` pair / `216 B` avg, **`-20.6%` vs `q8`**). `Paris` logit **`17.1353`** (closer to FP16's `17.1052` than `q8`'s `17.1391` or `q4`'s `17.202`). Version 2 `.q4ck` filenames now include KV mode so switching modes never collides.
- **Parallel 4-pass 8-bit radix QSA Top-K (`qsa_idx_select_top_blocks`)** ([src/kernels.metal](src/kernels.metal)): Replaced the 26-scan bisection (and an initial serial 11-bit histogram that regressed 8K to `735.6 µs`) with a 1 KB TG-memory parallel 8-SIMD 256-bin radix scan (`11+11+10` exact float-key resolution via 4 passes of 8 bits). Microbench vs old bisection (100% exact unique IDs across all 10 cases): `2K` `103.5 → 68.1 µs` (**`1.52×`**), `7K` `229.8 → 115.9 µs` (**`1.98×`**), `16K` `444.4 → 220.0 µs` (**`2.02×`**), `65K` `903.5 → 273.6 µs` (**`3.30×`**), `262K` (1M ctx) `3,534.4 → 1,152.0 µs` (**`3.07×`**, **`-23.8 ms/step`** across 10 layers).
- **Fixed `DFlash2` `df_vocab_subset` 248K cliff** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)): Replaced the sticky fallback with `matmul_q6_k_indexed` + shared `extra_buf` (`<= 4,096` unique tokens in `[65536, 248000)`, `112 KiB` slab). Rare identifiers / Spanish / Japanese prompts stay on the shortlist instead of tripping all 248,320 rows across 7 draft slots.
- **Wide PLD `W = 64` tier** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)): Generalized snapshot slot math to `t / snap_stride` (`W = 6/8 → 20 → 32 → 64`, `stride = 16`, 4 slots = **0 MB extra snapshot RAM**, `+31 MB` lazy logits).
- **Coalesced `M=1` HC + `moe_router_select` race fix** ([src/kernels.metal](src/kernels.metal)): Hoisted `lo` loads in `hc_up_gate_mean_q6k` (`11.48 → 11.02 µs` isolated, bit-exact) and added barriers before cross-SIMD `sbuf[0]` overwrites in `moe_router_select`.
- **Opt-in `ThinkLoopGuard`** ([src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/cli_config.cpp](src/cli_config.cpp), [src/main.mm](src/main.mm)): `--think-loop-guard`, `--think-budget-reserve <N>`, `--think-loop-min-tokens`, `--think-loop-repeat-12gram`, `--think-loop-window` (default OFF). Pre-commit-safe rollback before forcing `</think>` at `B=1`.

**Measured Results (`M3 Max`, `nominal` AC, vs Phase 10/12/13 & `OXIL v0.1.10`):**

| Benchmark | Phase 10 / 12 | Phase 14 (`k8v4` / `q4` / `q8`) | Delta |
|---|---:|---:|---:|
| `bench [MTP=0]` `tg128` (`q8`, `--no-dflash`) | `67.0 tok/s` | **`68.1 tok/s`** | **`+1.6%`** |
| `bench [MTP=2 / MTP=3]` `tg128` (`q8`, `--no-dflash`) | `316.8` / `314.5 tok/s` | **`353.9` / `353.8 tok/s`** (`5.19×` raw) | **`+12.5%`** (`6.53×` Ollama) |
| Fresh coding (`temp=0.0`, `DF2`, 256 tok) | `94.5 tok/s` (`q4`) | **`110.2` (`k8v4`) / `106.1` (`q4`) / `104.9` (`q8`)** | **`+16.6%`** (`+18.1%` vs OXIL) |
| Fresh coding (`temp=0.6`, `DF2`, 256 tok) | `93.9 tok/s` (`q4`) | `94.2` (`q4`) / `88.3` (`q8`) / `87.0` (`k8v4`) | `~flat` |
| Code-edit (`temp=0.0 / 0.6`, `DF2`, 340 tok) | `269.9` / `270.6 tok/s` | **`286.5 / 289.3 tok/s`** | **`+6.1–6.9%`** |
| Cold 28.6K Needle prefill (`DF2`) | `678.7 tok/s` (`42.1 s`) | **`724.3 tok/s`** (`39.5 s`, `k8v4`, `PASS`) | **`+6.7%`** (`+68.5%` vs OXIL) |
| 28.6K Turn-2 cached TTFT / decode | `145 ms` / `148.2 tok/s` | **`146 ms` / `154.4 tok/s`** (`k8v4`, `PASS`) | **`+4.2%`** |
| `B=1` QSA `pos=2048 / 8192` (`split-4`, 10L) | `1.42–1.62` / `1.65 ms` | **`1.38`** / **`1.65 ms`** (`k8v4`) | Fastest at `2K`, parity at `8K` |
| Startup RSS / live 28.6K `phys_footprint` | `315 MB` / `2,780 MB` | **`316–317 MB` / `1,213–1,352 MB`** | **`27×` smaller than OXIL** |

**`ThinkLoopGuard` 4-problem `temp=0.6` (`max_tokens=2800`) test:** Guard fired cleanly 3/3 times at `think_toks=2032 rem=768` (turning `apply_hunks` `EMPTY_CONTENT` into code), **but** aggressive `reserve=768` on a tight `2,800`-token budget cut off `interval_priority` mid-thought (`1/4` vs `2/4` baseline, plus thermal slowdown on the second leg). Keep `--think-loop-guard` / `--think-budget-reserve` strictly opt-in for large budgets (`8K–32K`, `reserve >= 1024`).

**Verification gates:** `make` (0 warnings), `verify --kv-cache f16 -n 24` (`24/24` exact, `Paris` `17.1052`), `verify --kv-cache k8v4` (`Paris` `17.1353`, identical top-10), `test-cache --kv-cache k8v4` (`EXACT MATCH`), `test-cache --kv-cache q4` (`EXACT MATCH`), zero leftover processes.

---

### Phase 15 — `DFlash2 Q8_0`, GQA-2h QSA, `W=128` PLD, 2-Stage `phrase-close` LoopGuard & KindlingAI Sampling
Executed all planned steps with interleaved A/B measurements (*note: concurrent background `fseventsd` + `chrome-headless-shell` load occupied ~12–31% RAM and ~100–145% CPU during live Phase 15 runs, so speedup ratios and interleaved A/B deltas are authoritative; re-run `bench` idle for peak absolute `tok/s`*):
- **Step 0 probes (data-driven pruning):**
  - `BF16` `DFlash2` vs `MTP=3` on LRU-TTL coding (`k8v4`, idle Mac): `MTP=3` beat `BF16` `DFlash2` (`think=1, t=0.6`: `70.6` vs `48.8 tok/s`; `think=0, t=0.6`: `82.0` vs `66.1 tok/s`) because reading `536 MB` of BF16 draft weights hurt low-acceptance steps.
  - Byte-entropy scan on `UD-IQ4_XS`: `IQ4_XS` `7.787/8` (`2.7%` redun), `Q4_K` `7.788/8` (`2.7%`), `Q5_K` `7.980/8` (`0.2%`), `Q6_K` `7.893/8` (`1.3%`). Skipped lossless entropy coding on `UD-IQ4_XS`. `DFlash2` BF16 showed `33.1%` redundancy (`10.70/16` bits), motivating `Q8_0` packing.
- **Step 1 — KindlingAI / Kataguru sampling & 2-stage `phrase-close` LoopGuard** ([src/tokenizer.h](src/tokenizer.h), [src/tokenizer.cpp](src/tokenizer.cpp), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/server.cpp](src/server.cpp), [src/main.mm](src/main.mm)):
  - Upgraded `ThinkLoopGuard` to 2-stage `phrase-close` (injects steering phrase inside `<think>` on first loop via `B=1` `forced_queue`; hard-closes `</think>` on a second loop inside `4,096` tokens or budget reserve; lazy prompt 12-gram exclusion). `--think-loop-hard-close` restores immediate close.
  - Added optional `min_p`, separate `think_temperature` (`think_temp`), and zero-training `han_damp` (`--damp-han 0.55`, with automatic prompt-Han bypass via `Tokenizer::is_han_token`) across CLI, OpenAI, and Anthropic routes.
- **Step 2 — GQA 2-head/TG QSA (`B>=8`) & `W=128` wide PLD** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)):
  - Added `qsa_attn_gated_g2{,_q8,_q4,_k8v4}` sharing K/V loads across 2 Q heads in one `8,256 B` TG buffer (**16/16 wins**: `f16` `1.22–1.43×` bit-exact `0` error; `q8` `1.30×` `≤2.0e-8`; `k8v4` `1.41–1.42×` `≤5.2e-8`; `q4` `1.40–1.41×` `≤5.2e-8`).
  - Raised `kMaxPldBatch` to `128` (`stride=32`, 4 slots = **0 MB extra snapshot RAM**, demand-paged `buf_logits`). `bench [MTP=3] / [MTP=0]` ratio climbed **`5.19× → 5.45×`** (`760/760` byte-exact vs `B=1`, `750/750` draft accepts, `84.33 tok/step`).
- **Step 3 — `DFlash2 Q8_0` companion auto-loader** ([src/engine.mm](src/engine.mm)):
  - Packed 47 linear `DFlash2` tensors (`535.8 MB` BF16 → **`284.7 MB` `Q8_0`, `-46.9%`**, `43.4 / 45.3 dB` min/avg SNR) into `model.q8_0.safetensors` in `1.09s`, reusing existing `gemm_sg16_q8_0` with zero Metal kernel changes (`QWEN4_DFLASH_BF16=1` toggles back).
  - **Interleaved A/B vs `BF16` `DFlash2` (same contended Mac):**
    - B+ tree greedy (`run`): `MTP3` `22.5` → `DF2-BF16` `28.2` (`60.3%` acc) → **`DF2-Q8_0` `39.4 tok/s`** (`60.2%` acc, **`+39.7%` vs BF16, `1.75×` vs MTP3**).
    - LRU-TTL `think=1`: `DF2-BF16` `25.0 / 23.1` → **`DF2-Q8_0` `31.9 / 30.6 tok/s`** (**`+27.6% / +32.5%`**, now matching/beating `MTP3`'s `31.2 / 30.5`).
    - `bench_vs_oxil.py` (`k8v4`): fresh greedy **`+9.8%`** (`52.2 → 57.3`), code-edit `t=0.0` **`+6.3%`** (`123.2 → 131.0`), `t=0.6` **`+24.7%`** (`114.0 → 142.2`), 28.6K prefill **`+14.4%`** (`380.6 → 435.3`, `PASS`), live footprint **`1,345 MB`**.
- **Step 4a vs 4b Evaluation (Header-Only Audit):**
  - Added safe MoE quant validation in `Qwen4Engine::init()` (fails loudly instead of silently decoding unknown types as `Q5_K`).
  - **`UD-Q4_K_XL` (4a, Recommended if upgrading weights):** `24.719 GB` shard 1 + identical `11.520 GB` `IQ4_NL` shard 2 (`KL 0.03150`, matching `EXLR8 k4`'s `0.03168`, `-26%` vs `UD-IQ4_XS`). Needs `IQ4_NL` `embed_lookup` + `Q4_K`/`Q5_K`/`Q6_K` MoE kernels (~350 LOC), keeping all GGUF LoRAs.
  - **`EXLR8 k4` (4b, skip):** same KL (`0.03168`), breaks GGUF LoRAs, needs safetensors + Viterbi trellis + `BF16` (`41 GB`) or `nf4_row` (`10.6 GB`) Engram rewrite; upstream Metal still lacks `k5/k6/bit555`.

**Verification gates:** `make` (0 warnings), `verify --kv-cache f16 -n 24` (`Paris` `17.1052`, 24-token exact match), `test-cache --kv-cache k8v4` (`EXACT MATCH`, `47 Q8_0`), `test-cache --kv-cache q8` (`EXACT MATCH`, `47 Q8_0`), `W=128` (`760/760` byte-exact vs `B=1`), `phrase-close` + budget guard (`DF2` on & off), `min_p`/`think_temp`/`damp-han 0.55` (`0` Han chars on Spanish/Finnish).

### Phase 15b — Clean Idle Benchmarks, Single-File `DFlash2 Q8_0` (`-754 MB` VRAM) & `UD-Q4_K_XL` Support
After killing a runaway `fseventsd` leak (`~32.4 GB` RAM / `100%` CPU):
- **Single-file `model.q8_0.safetensors` (`81/81` tensors = `539.2 MB`):** `load_dflash` now maps only one file instead of both, dropping startup Metal VRAM **`21,503.8 → 20,750.0 MB` (`-753.8 MB`)** on `UD-IQ4_XS` (`k8v4` + `DF2-Q8_0`).
- **Clean idle `UD-IQ4_XS` (`k8v4` + single-file `Q8_0` `DF2`, 256K):**
  - B+ tree greedy CLI (256 tok): `MTP=3` `87.3` → `DF2-BF16` `107.1` → **`DF2-Q8_0` `108.6 tok/s`** (`4.90 tok/step`).
  - `bench` (`q8`, `--no-dflash`): `MTP=0` `66.0`, **`MTP=2` `347.7 tok/s` (`5.27×`)**, `MTP=3` `338.2 tok/s` (`5.13×`), `pp512` `1,011.2 / 1,004.8 tok/s`.
  - `bench_vs_oxil.py`: fresh **`106.4`** (`t=0.0`, `+14.0%` vs OXIL) / **`97.6`** (`t=0.6`, new high), code-edit **`261.4 / 262.8`** (`38 ms` warm TTFT), 28.6K needle **`670.1` pp / `72.4–88.9` tg (`PASS`)**, Turn-2 **`137–182 ms` / `141.3–142.1 tok/s`**, live `phys_footprint` **`1,347 MB`**.
- **`UD-Q4_K_XL` (`24.719 GB` core + symlinked byte-identical `11.520 GB` `IQ4_NL` shard 2, `KL 0.03150`):**
  - Added `IQ4_NL` branches in `embed_tokens_hc` (`0` err) & `mtp_fuse_embed_norms` (`4.29e-6`), plus 10 `Q4_K`/`Q5_K`/`Q6_K` MoE kernels (`≤1.93e-4` err, 0 warnings).
  - Verified first try: `verify` `Paris 17.0957`, `test-cache --kv-cache k8v4` **`EXACT MATCH`**, 28.6K needle **`PASS` (`ORBITAL-7391`)**, `24,758 MB` Metal VRAM, `1,464 MB` live `phys_footprint`.
  - Head-to-head idle vs `UD-IQ4_XS`: `bench [MTP=0]` **`67.1` vs `66.0 tok/s`** (`+1.7%`), `MTP=3` `261.2` vs `338.2 tok/s`, `pp512` `723.5` vs `1,011.2 tok/s`, fresh `86.1 / 63.0` vs `106.4 / 97.6 tok/s`, code-edit `187.3 / 189.6` vs `261.4 / 262.8 tok/s`, 28.6K prefill `527.7` vs `670.1 tok/s`.
  - `profile` isolated the exact cause: dense layers are *faster* (`B=1 HC 2.16 vs 2.63 ms`, `GDN 3.36 vs 4.10 ms`), while the first-pass `Q4_K`/`Q5_K`/`Q6_K` grouped+CSR MoE kernels are **`1.8–2.1×` slower** (`B=4 MoE 23.32 vs 12.61 ms`, `B=128 MoE 146.11 vs 71.82 ms`) — prime target for register/unpack tuning to bring `UD-Q4_K_XL` near `UD-IQ4_XS` speed at `-26%` KL.

---

### Phase 16 — Tuned `UD-Q4_K_XL` MoE (`2–3.2×`), QAT-Native `NVFP4` KV, `vllm#75697/#75424` Smart Checkpoints, Penalties & `DFlash2` Adapt
Synthesized `vllm#75697`, `vllm#75424`, `LoyalAI/loyal-6gb`, and Genesis (`Papa-midnight-dev/genesis` + `sndr_core_engine`) into six verified upgrades:
- **Tuned 8 `Q4_K`/`Q5_K`/`Q6_K` grouped+CSR MoE kernels (`UD-Q4_K_XL` unlocked at full speed)** ([src/kernels.metal](src/kernels.metal)): vectorized packed loads, shared activation loads between gate/up, bypassed CSR barriers for `cnt <= 4`, and hoisted CSR scale decoding (max abs error also dropped `2.98e-3 → 1.81e-5`).
  - GPU `profile` (`UD-Q4_K_XL`): `B=4 MoE` **`23.32 → 8.86 ms` (`2.63×`)**, `B=8 MoE` **`49.75 → 15.34 ms` (`3.24×`)**, `B=64 MoE` **`88.75 → 39.99 ms` (`2.22×`)**, `B=128 MoE` **`146.11 → 68.87 ms` (`2.12×`)**.
  - End-to-end `UD-Q4_K_XL` (`-26%` KL vs `UD-IQ4_XS`): `bench [MTP=0]` **`69.4 tok/s`** (**new all-time raw record**), `MTP=3` **`261.2 → 336.3 tok/s` (`+28.8%`)**, `pp512` **`723.5 → 922.4 tok/s`**, fresh coding (`k8v4`+DF2) **`86.1/63.0 → 108.3/104.0 tok/s` (`+25.8% / +65.1%`)**, code-edit **`187.3/189.6 → 282.5/285.1 tok/s` (`+50.8%`)**, 28.6K prefill **`527.7 → 667.8 tok/s`**, Turn-2 **`162.5 tok/s`**.
- **QAT-native unrotated `NVFP4` KV cache (`--kv-cache nvfp4|fp4`, `160 B/head`)** ([src/kernels.metal](src/kernels.metal), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/cli_config.cpp](src/cli_config.cpp), [src/main.mm](src/main.mm)): E2M1 4-bit floats + FP16 per-16-elem scales (`4×` `simd_shuffle_xor`), zero WHT overhead (`do_wht = 0`). Beat `q4` and `k8v4` on `g2` (`0.0730 ms`) and `split-4` (`0.0176 ms`, `≤1.49e-8` parity). On `UD-IQ4_XS` (`nvfp4` + single-file `Q8_0` DF2), set **all-time highs**: fresh `t=0.6` **`105.9 tok/s`**, code-edit **`293.1 / 294.4 tok/s`** (`38 ms` TTFT), cold 28.6K prefill **`736.6 tok/s`** (`+71.3%` vs OXIL), Turn-2 **`126 ms / 155.4 tok/s`**, startup Metal VRAM **`20,732.5 MB`**.
- **Reasoning-aware checkpoint eviction + Chain-Base protection + true LRU `.q4ck` (`vllm#75697`)** ([src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/cli_config.h](src/cli_config.h)): replaced `bool pinned` with `CkptRole { Empty, PinnedHeader, ChainBase, TurnBoundary, CoarsePrefill, PostDecode }`, raised default slots `4 → 6`, preserved FP32 GDN RAM state, evicted dead KV-mismatched slots first → `PostDecode` → `CoarsePrefill` → `TurnBoundary` while protecting `ChainBase` & `PinnedHeader`, skipped `.q4ck` disk writes for `PostDecode`/`CoarsePrefill`, and fixed `.q4ck` FIFO pruning via `utimes()`. Verified: 5-turn tool loop → Turn 6 stripped-thinking resumed **`cached=2,381 / 2,410` (`98.8%` hit, `580 ms` vs `3,886 ms` = `6.7×` faster)**; `test-cache` `T4 new-chat-ckpt` jumped from `cached=0` to **`cached=96` (`89.7 ms`, `EXACT MATCH`)**.
- **Mid-prefill coarse block checkpoints (`vllm#75424`)** ([src/engine.mm](src/engine.mm)): inserts up to 2 RAM-only `2,048`-token-aligned `CoarsePrefill` targets inside the last long un-checkpointed span (`compute_logits=false`, zero extra LM-head/prefill compute). Verified on 27K shared-repo sibling prompts inside a single user message: Sibling B jumped from `cached=0` (`42,318 ms`) to **`cached=26,624 / 26,980` (`98.7%` hit, `760 ms` = `50.4×` faster**, exact `'ZENITH-9042'`).
- **`presence_penalty` & `frequency_penalty`** ([src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/server.cpp](src/server.cpp), [src/main.mm](src/main.mm)): OpenAI + Anthropic + CLI flags (`[-2, 2]`), per-request flat count vector, GPU snap bypass on seen tokens, consistent across speculative verify rows (`pp=1.5` verified functional, `58.7` vs `58.4 tok/s`).
- **Adaptive `temp > 0` `DFlash2` verify width + stricter 8-gram `W=64→128` ramp** ([src/engine.mm](src/engine.mm)): `QWEN4_DF2_ADAPT_TEMP=1` + requiring 2× `63/63` accepts and 8-gram match before `W=128` eliminated the Phase 15 code-edit dip (`262.8 → 289.1–294.4 tok/s`) and peaked `103.8–105.9 tok/s` fresh `t=0.6` (`112.0 tok/s` greedy).

**Verification gates:** `make` (0 warnings, `16,851` LOC), `verify --kv-cache f16 -n 24` (`24/24` exact, `Paris 17.1052`), `test-cache --kv-cache nvfp4` **`EXACT MATCH`** on both `UD-IQ4_XS` and `UD-Q4_K_XL` (`T4 cached=96 ckpt=yes`), zero leftover processes.

### Phase 16b — `NVlabs/nanolize` Simplification & Verification Pass + SMC Energy Check
Tested `NVlabs/nanolize` (`v1.0`: `count-tokens`, `baseline`, `verify`, and `nano-coding` skill) across the 5 largest files (`src/kernels.metal`, `src/engine.mm`, `src/main.mm`, `src/server.cpp`, `src/cli_config.cpp`):
- **Code reduction:** **`241,614 → 224,008` tokens (`-17,606` / `-7.3%`)** and **`16,851 → 16,127` lines (`-724` lines)** — led by [src/kernels.metal](src/kernels.metal) (**`-14,946` tokens / `-14.8%` / `-739` lines** via compile-time QSA & `gemm_sg*` templates).
- **Bug caught by `nanolize verify`:** Apple Clang ARC segfaulted on `id<MTLComputePipelineState> Owner::*` pointer-to-member writes in `engine.mm`; fixed with `PIPE_DESC` `__strong*` slot accessors (`MTL_DEBUG_LAYER=1` clean, **5/5 `nanolize verify` checks passed** with byte-exact `stdout` on `build_clean`, `verify_iq4xs_f16`, `verify_q4kxl_f16`, and `cache_q4kxl_k8v4`).
- **Speed, memory & hardware SMC energy (no regressions — new raw & bench highs):**
  - `UD-Q4_K_XL` `bench [MTP=0]`: `69.4 →` **`71.7 tok/s`** (**new all-time raw record**); `MTP=3` `335.4 tok/s`, `pp512` `923.1 tok/s`; `bench_vs_oxil` (`k8v4`): `103.9 / 90.9` fresh, `282.1 / 283.8` edit, `670.6` 28.6K pp, `133 ms` Turn-2.
  - `UD-IQ4_XS` `bench [MTP=2/3]`: **`355.6 / 355.4 tok/s`** (**new all-time bench record**), `pp512` **`1,033.6 tok/s`**; `bench_vs_oxil` (`nvfp4`): `111.9 / 93.5` fresh, `286.5 / 289.8` edit, `722.7` 28.6K pp, `130 ms` Turn-2.
  - **60s hardware SMC energy (`UD-Q4_K_XL` `k8v4` + `DF2-Q8`, `temp=0.6` Python coding):** `--no-eco` sustained **`96.2 tok/s`** at **`71.0 W`** avg (**`0.738 J/tok`**, **`-38.4%`** less energy/token than Phase 9's `1.198 J/tok` while running a `-26%` KL higher-fidelity quant!); `--eco` quiet mode ran **`34.8 tok/s`** (up from `25.0` in Phase 9, `+39%`) at **`50.2 W`** steady peak.

### Phase 17 — Stage 1 Kernel, Engram & Serve Polish (Strata v0.2.37, OXIL v0.2.2, `chonk.cpp`, Desert Ant CLI)
Audited `Niko1221/Strata v0.2.37` (+ `GSQ-RCO Q4_K_S` quant), `zach0028/oxil v0.2.2`, `V3sr/chonk.cpp v2.0.2`, and `Desert Ant CLI`, implemented the top M3 Max candidates, and kept only verified wins (rolled back 3 regressions):
- **Kept — `moe_k_csr` FP16 staging + `simdgroup_half8x8` MMA + `threadgroup union`** ([src/kernels.metal](src/kernels.metal)): cut CSR MoE threadgroup memory `14.9 → 6.5 KB` (`2.3×` smaller) and doubled MMA throughput on `UD-Q4_K_XL` (`Q4_K`/`Q5_K`/`Q6_K`). Idle `profile` MoE dropped **`-3.9% to -6.0%`** across `B=8..128` (`B=8 15.73→14.84 ms`, `B=32 27.01→25.51 ms`, `B=64 40.65→38.20 ms`, `B=128 69.19→65.08 ms`); idle `UD-Q4_K_XL` `bench` hit **`952.3 tok/s` `pp512` (`+3.2%`)** and **`343.5 tok/s` `MTP=3` (`+2.4%`)**.
- **Kept — Single-K-load `qsa_idx_score_blocks_mma` + `sg_gemm` 4-row M-band L2 swizzle** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)): loads `K[32×128]` once into TG memory and reuses it across all 4 QSA heads × 16 tokens (`64×` K reuse) for `B >= 8`, plus L2-swizzled `sg_gemm` (`B=128 HC 26.27→25.54 ms`). Back-to-back A/B against Phase 16b backup on 28.6K Needle prefill jumped **`+14.6%`** (`503.4 → 577.0 tok/s`, `-7.2 s`) with 28.6K Turn-2 cached TTFT **`226 → 139 ms`**.
- **Kept — 8-way exact packed-nibble LRU Engram cache** ([src/engram.h](src/engram.h), [src/engram.cpp](src/engram.cpp)): replaced 4-way round-robin with exact 8-way LRU (`0x76543210u`, `19.1 MB`, 0 extra RAM, `4.29 ms` warm 4,096-tok batch).
- **Kept — Serve & CLI ergonomics** ([src/server.cpp](src/server.cpp), [src/main.mm](src/main.mm)): added `POST /tokenize`, `POST /detokenize`, loopback `Host` header DNS-rebinding `403` guard, and machine-readable `qwen4 schema` JSON contract.
- **Verification gates:** `make` (`0` warnings, `16,360` LOC), `verify --kv-cache f16 -n 24` (`24/24` exact on both `UD-IQ4_XS` `17.1052` and `UD-Q4_K_XL` `17.0957`), `test-cache --kv-cache k8v4` (`EXACT MATCH`), `/tokenize`+`/detokenize` roundtrip, `Host: evil.attacker.com → 403`, and `qwen4 schema` JSON validated.

### Phase 17b — Language Migration Shootout (`rattle` vs `rust` vs `blood` vs `metal-lang`)
Evaluated rebuilding `qwen4-metal` across all four languages, then actually built and benchmarked a **zero-external-crate Rust 1.100.1 port** (`qwen4-rust`, `7,061` LOC across `gguf.rs`, `engram.rs`, `tokenizer.rs`, `metal.rs`, `engine.rs`, `main.rs`, linking only `Metal`, `Foundation`, `libobjc`, `libSystem`):
- **Impossible to build on macOS Apple Silicon today:**
  - **`rattle`** (`anthropics/rattle` / `openrattleorg/rattle` / `saadfikri/rattle-mac`): upstream is archived x86-64 Linux only; `openrattleorg` is `0/42` macOS ARM64 and `0/1` Metal; `rattle-mac` lacks `mmap` (fatal for zero-copy 24.7 GB GGUF), ObjC/Metal bridge, and `-O3` (`--baseline` only).
  - **`blood`** (`anomalyco/blood` / `jkindrix/blood`): `anomalyco/blood` compiler is unreleased; `jkindrix/blood` has `#[link(framework)]` unimplemented (`hir_lower_builtin.blood:870`), no ObjC/ARC/Metal bridge, no mutexes/atomics/NEON.
  - **`metal-lang`** (`ParkerrDev/metal-lang`): unrelated to Apple Metal; x86-64 Linux ELF/Wasm compiler only, no macOS host, no Mach-O, no floats/heap/recursion/FFI.
- **Built & benchmarked — Zero-dep `qwen4-rust` (`rustc 1.100.1`, `-C target-cpu=apple-m3`, `lto=thin`) vs `qwen4-metal` (C++17/ObjC++):**
  - **Exact parity on first run:** `verify --kv-cache f16 -n 24` matched **`17.1052 Paris`** (`UD-IQ4_XS`) and **`17.0957 Paris`** (`UD-Q4_K_XL`) to 4 decimals (`24/24` exact greedy tokens).
  - **Build & binary:** `697 KB` unstripped / **`546 KB` stripped** vs C++ `663 KB` / `577 KB` (4% smaller stripped, zero `libc++` link); clean build **`34.1s` wall (`9.3s` user)** vs C++ **`33.3s` wall (`17.0s` user)**.
  - **CPU host microbenchmarks:** Rust GGUF+248K vocab parse **`20.2 ms` min (`27.3 ms` avg) vs C++ `80.0 ms`** (**`3–4×` faster** in this probe); tokenizer init tied (`64.6` vs `61.1 ms`); BPE encode C++ led **`3,265` vs `2,716 Ktok/s`** (`+20%`, SipHash vs FNV); warm 8-way LRU Engram (4,096 tok) Rust **`3.75 ms` min vs C++ `4.29 ms`**; Rust Metal CPU encode-only **`245 µs` (`B=1`) / `392 µs` (`B=4`)** (<2% of GPU frame time).
  - **End-to-end GPU `bench` (interleaved, `UD-Q4_K_XL` `q8`):** Decode tied (`tg128` `MTP=2/3` Rust **`291.4 / 280.9`** vs C++ **`288.2 / 286.8 tok/s`**, identical `21.17 tok/step`; `MTP=0` `55.7–59.0` vs `51.1–55.5`); C++ led `pp512` (`843–877` vs `679–744 tok/s`, `+18–27%`) due to `max_batch=256` + async double-buffered Engram prefetch. Both load the exact same `src/kernels.metal` shaders (GPU-bound at 98% of step time).
- **Verdict:** **Stay on C++17 / ObjC++ + MSL** for `qwen4-metal` (already complete with DFlash2, HTTP OpenAI/Anthropic, LoRAs, `.q4ck` checkpoints, ThermalPacer; Rust matches GPU speed and shrinks stripped binary `-31 KB`, but gives zero GPU decode gain since `kernels.metal` does 98% of the work). The C++ reader already buffers 4 MiB per read. The parse-time difference remains unexplained.

---

### Phase 18 — Verification batches, prefill and server latency

**Three-round comparison (tok/s).** Each cell lists rounds 1 / 2 / 3, then the median in bold. Order rotated: P16b → P17 → P18, P17 → P18 → P16b, P18 → P16b → P17. Each executable used its own Metal source, `UD-Q4_K_XL`, `--kv-cache k8v4 --max-seq 256k --no-eco`. `bench` used `--no-dflash`. Each fresh HTTP server used Q8_0 DFlash2, an 8-token warm-up, a greedy Python edit and then sampled coding.

| Workload | P16b | P17 | P18 |
|---|---|---|---|
| MTP=3 tg128 | 242.7 / 236.2 / 180.9 → **236.2** | 335.4 / 334.3 / 161.5 → **334.3** | 343.4 / 296.2 / 203.0 → **296.2** |
| Edit, 340 tokens | 181.3 / 171.8 / 147.5 → **171.8** | 282.5 / 287.1 / 154.1 → **282.5** | 296.6 / 203.6 / 164.5 → **203.6** |
| Coding, 256 tokens, temperature 0.6 | 92.9 / 72.6 / 49.2 → **72.6** | 92.5 / 95.5 / 52.9 → **92.5** | 124.5 / 84.9 / 59.0 → **84.9** |
| MTP=0 tg128 | 48.2 / 52.3 / 42.7 → **48.2** | 68.4 / 66.2 / 38.3 → **66.2** | 67.3 / 61.5 / 41.3 → **61.5** |

Every build recorded its lowest rate for every workload in round three. P18 beat P17 on MTP=3, edits and sampled coding in rounds one and three. P17 had higher medians on all four workloads. The variation is too large to attribute the differences to code alone.

**Chart correction:** the previous chart copied P16 rates into P17, then mixed the P17 rerun with older records. P15 and P16b recorded IQ4_XS MTP=2 at 347.7 and 355.6 tok/s. Their MTP=3 rates were 338.2 and 355.4. The Q4_K_XL idle MTP=3 comparison was 335.4 → 343.5 tok/s from P16b to P17. The 69.4 raw result belongs to P16. The three-round comparison stays separate from those historical results.

**Final build:** paired measurements. Greedy coding 109.9 → 117.5 tok/s, sampled coding 78.4 → 93.9, edits 261.0 → 284.7, 28.6K prefill 707.3 → 692.9. Both retrieval checks passed. The follow-up took 140 → 145 ms. Sustained P18 generation averaged 66.0 tok/s over 62 seconds. The whole-system estimate was 79.2 W or 1.20 J/tok. Thermal history and background load differ across runs.

The first comparison below includes a candidate entropy adjustment for DFlash2. The final implementation keeps the original sampling rule and combines pending context work with the next verification pass.

| Metric | Phase 17 | Phase 18 |
|---|---:|---:|
| B=8 GDN projections / QSA / LM head (ms) | 9.06 / 2.65 / 2.91 | 5.15 / 1.68 / 1.48 |
| B=8 MoE (ms) | 15.80 | 14.35 |
| B=128 HC / GDN conv + recurrence (ms) | 27.12 / 8.21 | 19.69 / 5.65 |
| Warm pp512, MTP=3 (tok/s) | 846.1 | 977.6 |
| tg128, MTP=0 / 2 / 3 (tok/s) | 69.8 / 327.1 / 322.0 | 69.8 / 348.1 / 348.1 |
| Fresh coding, greedy / temperature 0.6 (tok/s) | 89.5 / 90.8 | 123.4 / 121.1 |
| Python edit, greedy / temperature 0.6 (tok/s) | 261.2 / 265.5 | 302.8 / 303.6 |
| Uncached 28,580-token prompt (tok/s) | 617.0 | 731.7 |
| Cached follow-up TTFT (ms) | 148 | 132 |
| Process footprint after follow-up (MB) | 1,884 | 1,882 |

Both `ORBITAL-7391` retrievals passed on each version. The code benchmark repeats a Fibonacci function, yielding 21.17 tokens per step on both versions. The first `pp512` pass includes loading the mapped weights and is excluded.

**Power and pacing:** after warm-up, repeated 512-token HTTP coding requests with `--no-eco` produced 3,584 tokens in 61.76 s on P17 and 2,560 in 64.26 s on P18. AppleSmartBattery accumulator deltas covered 60 and 59 samples. Whole-system power fell from 75.5 to 63.1 W, but throughput fell from 58.0 to 39.8 tok/s. Estimated energy rose from 1.30 to 1.58 J/tok. The intervals are approximate and the runs had different thermal histories. In a separate `--eco=auto` experiment, skipping the sustained-load ramp during prefill yielded 495.6 tok/s versus 543.5 on P17. Both reached macOS `Fair`. The original pacing policy stays enabled.

**Cache and server checks:** `k8v4` returned `EXACT MATCH` in memory, on a fresh disk cache, after reopening it and after truncating all nine test checkpoints to 128 KiB. A separate host probe checked UTF-8 boundaries and socket disconnect detection.

The comparison uses a saved Phase 17 executable **and its original Metal source**. GPU workloads run serially on the same M3 Max with `UD-Q4_K_XL`, `k8v4` and `--max-seq 256k`. `bench` and `profile` disable DFlash2. HTTP runs use the single-file Q8_0 DFlash2 model. Unless marked `auto`, the runs use `--no-eco`. Background load and thermal state vary. The sampled coding prompts also vary by seed.

- **Verification:** `gemm_sg8_q8_0` uses 64 K elements per tile. `gemm_sg8_q6_k` unpacks 128 at once. Both store complete unscaled 8-row tiles directly. A synthetic GPU probe compared every output byte with SG16 at `B=7,8`, `(N,K)=(260,8192),(4096,2048)`. All eight comparisons matched. At `B=8,N=4096`, median Q8_0 time fell from 63.7 to 35.5 µs and Q6_K from 72.7 to 36.7 µs (11 command buffers of 40 dispatches per kernel).
- **DFlash2:** each of five layers has its own K/V scratch range. The GPU projects all layers before one barrier, then writes their rings together. That uses 2 MiB of extra scratch at `max_batch=256`. Prompt lookup consumes the previous step's taps in its verification buffer. Rollback replay leaves those taps untouched. In five greedy edit requests per variant, the median rose from 219.3 to 227.8 tok/s. All ten output hashes matched.
- **Sampling:** four temperature-0.6 coding runs per variant gave a median 75.8 tok/s with the original drafter and 72.9 with entropy adjustment. The ranges overlapped. Reverted the adjustment.
- **Single-token decode:** the Q4_K, Q5_K and Q6_K expert down kernels add the gated shared expert before storing the result. This removes one dispatch per layer. The first run showed no raw throughput gain.
- **Prefill:** `gemm_hc_down_q8_0` fuses the 8192-to-260 projection, scaling, split and SiLU for `B>32`. GDN convolution reads three input rows before each 16-token tile. Only the first tile writes live history. The recurrent kernel reads Q/K/V directly and can initialize its registers from the selected FP16 snapshot. Independent checkpoint restores still use the full conversion.
- **Experts:** short CSR tiles with up to four entries can use separate vector pipelines at `B=8..64`. The encoder boundary still protects indirect arguments. In the first split experiment, MoE at `B=8` fell from 14.96 to 14.08 ms. At `B=128` it moved only from 64.65 to 64.33 ms, so larger batches keep the combined path.
- **Determinism:** for 64 input IDs `512 + 17i`, the unchanged Phase 17 binary produced three different first logits (`12.3322`, `12.1867`, `12.3318`) and two continuations. Atomic insertion order could put different tokens in an expert's short final tile, where the vector and matrix paths round differently. Experts with more than 16 entries and a 1–4 entry tail now fill their range in input order. Three fresh runs produced `12.1890` and the same continuation. The timing baseline keeps the original shaders. For long-prompt numerical comparisons only, the reference shader needs the same ordering rule.
- **Host:** the long-chunk BPE heap orders merges by rank and original position. All token IDs matched Phase 17 on 2,012 inputs. Runs of 8,000 `=`, `a` and space characters took 1.35, 1.69 and 1.88 ms versus 498, 539 and 523 ms. Engram reserves batch victims in LRU order and skips failed reads when publishing tags.
- **Idle latency:** `QWEN4_KEEP_RESIDENT=1` requests Metal residency every 500 ms for up to 120 seconds after generation. With 3, 10 and 30 seconds between requests, TTFT fell from 336/312/572 to 129/132/97 ms. Back-to-back requests took 68 ms in both runs. Ending residency before accepting the next request erased the benefit. The feature defaults off because it can keep about 25 GB resident. Initial page-in still dominates cold launch. The C++ GGUF reader already uses a 4 MiB buffer.
- **Server:** disk checkpoints compete with live and RAM prefixes by length. A failed transfer discards partially restored state. Disk saves remain synchronous. The server buffers incomplete UTF-8, checks the socket every eight generated tokens and sets a 30-second receive timeout. `verify -n` now controls the continuation length.
- **Rejected:** lowering matrix and CSR thresholds to five changed IQ4_XS `Paris` from 17.1052 to 17.0641 and changed the continuation. Four-head DFlash2 attention matched the original byte for byte but raised median GPU time from 14.1 to 24.4 µs at zero context and from 19.9 to 26.6 µs at 128. At 2,040 it saved only 3.1 µs. Both changes were reverted.

**Parity:** the ten printed logits and 24-token continuations matched across all nine cases: IQ4_XS at 5 and 113 tokens and Q4_K_XL at 5, 7, 8, 33, 64, 128 and 255. The five-token prompt was `The capital of France is`. Other inputs were `512 + 17i` for `0 ≤ i < B`. For `B>16`, the reference was Phase 17 with only the deterministic row assignment applied. The original IQ4_XS and Q4_K_XL checks still start with `Paris` at `17.1052` and `17.0957`.

**External comparison:** [Paolo Rosson](https://x.com/redp314/status/2135246887234286069) reported 113 → 249 tok/s and 21.6 → 9.4 s for one LFM3-1.7B Python rewrite on a Galaxy Z Fold 8. [Liquid AI](https://www.liquid.ai/blog/lfm3-dflash2) measured 214 greedy and 178 sampled tok/s on Galaxy S26 Ultra across five text sets. Its NPU verified 34 draft nodes. The Apple M5 Max used 15. The [Metal implementation](https://github.com/Liquid4All/lfm3-metal/blob/18ba8fc8eec73050854254702af37084de235d28/lfm.metal#L1603) builds a best-first tree from top-16 candidates and verifies multiple paths. Phase 17's rejected selector chose only one path. Qwen4 currently verifies one anchor and up to seven proposals. A tree would need ancestor-specific QSA, PLE n-grams, convolution and GDN state, plus a way to commit only the accepted path. The phone measurement is excluded from the engine charts.

**Clean quiet-GPU `bench` follow-up (`UD-Q4_K_XL`, `k8v4`, `--no-eco --no-dflash`):** P18 beat P17 cleanly on all three bench metrics — `MTP=0` **`70.5 tok/s`**, `MTP=2` **`352.0` vs `342.0 tok/s` (`+2.9%`)** (`pp512` `968.7` vs `943.9`), `MTP=3` **`351.2` vs `341.3 tok/s` (`+2.9%`)** (`pp512` **`971.2`** vs `947.4`). The earlier three-round `phases.py` medians were distorted by heavy background Playwright/Node contention hitting Round 3 (~40–50% collapse) and `p16-0`.

---

### Phase 19 — Fused HC-Up & SwiGLU SG8, Single-Load MoE and BK=64 CSR

Targeted the top measured Phase 18 bottlenecks (`B=8` DFlash2 verify HC `5.62 ms` + MoE `14.35 ms`, and `B=128` prefill MoE `66.42 ms`):
- **Fused 4-stream `gemm_sg8_hc_up_gm_{q6_k,q8_0}` (`B=7..16`)** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)): each TG covers 8 output channels across all 4 HC streams (`1` SG per stream) × 8 tokens via `simdgroup_half8x8` MMA, reading `W_up` and `lo` once and eliminating `buf_hc_gate` traffic. Cut `B=8` HC **`6.21 → 4.83 ms` (`-22.2%`)**.
- **`gemm_hc_down_q8_0` lowered to `B >= 32`** ([src/engine.mm](src/engine.mm)): cut `B=32` HC **`19.26 → 16.57 ms` (`-14.0%`)** and `B=64` HC **`19.53 → 17.81 ms` (`-8.8%`)**. Kept `BT=4` `hc_down_inj_q8_0` for `B < 32` after `BT=8` spilled registers at `B=20` (`12.07 → 19.69 ms`).
- **Fused `gemm_sg8_silu_mul_q8_0` (`B=7..8`)** ([src/kernels.metal](src/kernels.metal), [src/engine.mm](src/engine.mm)): single `simdgroup_half8x8` SwiGLU pass (`1×` `X` read, zero intermediate buffer) shared by trunk `SharedExp` (`40×`) and all 5 `DFlash2` MLP layers (`-10` dispatches, `-5` barriers, `-2 MB` traffic per draft).
- **Single-load `MoEKVector::weights_pair` + 16-lane half-SIMD `moe_k_gate_up_half_simd` (`cnt==1`) + `BK=64` `moe_k_csr`** ([src/kernels.metal](src/kernels.metal)): eliminated `2×` redundant packed `ql`/`qh` loads across `Q4_K`/`Q5_K`/`Q6_K`, doubled `GateUp cnt==1` parallelism, and halved `moe_k_csr` TG barriers (`128 → 64`). Cut MoE across every batch size: `B=8` **`-4.6%`** (`16.68 → 15.92 ms`), `B=20` **`-7.2%`** (`25.80 → 23.94 ms`), `B=32` **`-16.0%`** (`30.87 → 25.93 ms`), `B=64` **`-11.3%`** (`52.68 → 46.73 ms`), `B=128` **`-10.1%`** (`96.72 → 86.92 ms`).
- **DFlash2 `B=5..6` slow-zone guard** ([src/engine.mm](src/engine.mm)): keeps adaptive `dyn_k` strictly on fast `B=4` (`BT=4`) or `B=7..8` (`gemm_sg8`), never dropping into slow `2×`-read scalar `B=5..6`.
- **Verification & A/B (`UD-Q4_K_XL` `k8v4`, `17,250` LOC, 0 warnings):**
  - Direct GPU unit test (`15/15` cases): `8/12` MoE kernels `0.0000000` bit-exact vs Phase 18, remaining 4 within `1.5–5.4e-7` (1-ULP FP32), and standard FP16 MMA precision on fused `gemm_sg8` kernels.
  - Exact `24/24` parity on both `UD-IQ4_XS` (`Paris 17.1052`) and `UD-Q4_K_XL` (`Paris 17.0957`); `EXACT MATCH` on `test-cache --kv-cache k8v4`.
  - Clean idle benchmarks (`loadavg 1.08–2.90`, `--no-eco`):
    - **`UD-Q4_K_XL` (`k8v4`):** `bench` (`--no-dflash`) `MTP=0` `70.4`, `MTP=2` **`360.1`** (`pp512` **`1,007.8`**), `MTP=3` **`359.9`** (`pp512` **`1,008.9`**, `+3.9%` vs P18 `971.2`), startup RSS `319.0 MB`. HTTP (`Q8_0 DFlash2`): fresh greedy **`130.8 tok/s`** (`108 ms` TTFT), fresh `temp=0.6` **`129.8 tok/s`** (`102 ms` TTFT — beats OXIL `126.3`), Python edits **`316.8 / 316.6 tok/s`** (`42 ms` TTFT), 28.6K prefill **`753.2 tok/s`** (`37.94 s`, `ORBITAL-7391 PASS`), Turn-2 cached TTFT **`151 ms`** (`191.1 tok/s`), `phys_footprint` `1,883 MB`.
    - **`UD-IQ4_XS` (`nvfp4`):** `bench` (`--no-dflash`) `MTP=0` `67.4`, `MTP=2` `358.2` (`pp512` `1,052.1`), `MTP=3` **`360.0`** (`pp512` **`1,054.4`**), `20.19 GB` Metal allocated. HTTP (`Q8_0 DFlash2`): fresh `114.6 / 113.5 tok/s`, Python edits **`309.6 / 311.1 tok/s`** (`38 ms` TTFT), 28.6K prefill **`743.6 tok/s`** (`ORBITAL-7391 PASS`), Turn-2 cached TTFT **`124 ms`** (`174.2 tok/s`), `phys_footprint` `1,658 MB`.
    - **Idle GPU profile (`UD-Q4_K_XL` `k8v4`, 40 layers):** `B=1` `13.46 ms`, `B=4` `20.50 ms`, `B=8` **`28.58 ms`** (HC `4.54`, MoE `14.20`), `B=20` `52.82 ms`, `B=32` **`60.98 ms`** (HC `14.22`, MoE `23.33`), `B=64` **`86.34 ms`** (HC `16.00`, MoE `35.67`), `B=128` prefill **`125.42 ms`** (HC `19.30`, MoE `61.69`), `MTP` 3-step `2.63 ms`.

---

### Phase 20 — Exact Joint Block Verification for Sampled DFlash2 (`arXiv:2403.10444`)

Replaced token-by-token Leviathan rejection (`min(1, p_k/q_k)`) on `temp > 0` DFlash2 blocks with **Algorithm 2 Exact Joint Block Verification** (Sun et al., [arXiv:2403.10444](https://arxiv.org/abs/2403.10444)) in [src/engine.mm](src/engine.mm):
- Computes joint prefix ratio `p_i = min(p_{i-1} * M_b(X_i) / M_s(X_i), 1)` across the drafted block and evaluates exact block acceptance probabilities `h_i^{block} = S_i / (S_i + 1 - p_i)` without stopping on the first rejection, sampling the bonus token from `max(p_tau * M_b - M_s, 0)` (exact target distribution `p`, provably lossless).
- Treats adaptive-temp snapped slots cleanly as Dirac `{(1.0, best)}` inside the joint ratio so strong snapped suffixes rescue marginal early tokens.
- **Verification & A/B (`UD-Q4_K_XL` `k8v4` + `Q8_0 DFlash2`):**
  - 200K-trial Monte Carlo distribution proof: `TVD = 0.00699` (identical to TokenV `0.00562`) with `+6.38%` higher `E[tau]`.
  - Load-independent CLI `tok/step`: `temp=0.6` **`3.81 → 3.98 tok/step` (`+4.5%`)**, `temp=0.8` **`3.11 → 3.23 tok/step` (`+3.9%`)**. A-B-A HTTP `temp=0.6` gained `+9.7% to +13.5%` (`56.9 → 62.4 / 64.6 tok/s` under host load).
  - Parity: `24/24` exact on both `UD-IQ4_XS` (`17.1052`) and `UD-Q4_K_XL` (`17.0957`); `test-cache` `EXACT MATCH`.

---

### Phase 21 — `SAM-Decoding` Suffix Automaton, `SuffixDecoding` Width Jump & OpenAI `prediction`

Replaced fixed 4/6/8-gram single-slot hash tables (`PldIndex`) with an O(1) online **Suffix Automaton** (`SamAutomaton`, ACL 2025 [arXiv:2411.10666](https://arxiv.org/abs/2411.10666)) + **SuffixDecoding** match-length width jumping (NeurIPS 2025 [arXiv:2411.04975](https://arxiv.org/abs/2411.04975)) + **EfficientEdit** forward-cursor 3-token resync ([arXiv:2506.02780](https://arxiv.org/abs/2506.02780)) + OpenAI `prediction: {type: "content"}` ([src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/server.cpp](src/server.cpp)):
- Tracks unbounded longest suffix match length `L` and jumps straight to `W=19/31/63/127` instead of burning 4 warmup passes (`6→20→32→64→128`).
- Adds a persistent 64K-token cross-request suffix cache across HTTP turns and a local 256-token forward-cursor resync after edit hunks.
- **Verification & A/B (`UD-Q4_K_XL` `k8v4` + `Q8_0 DFlash2`, `loadavg ~9.5`):**
  - Python file edits: `P20 259.3 / 262.2` → **`P21 497.0 / 502.0 tok/s` (`+91.5%` A/B — beats OXIL `387.3 tok/s` by `+30%`!)**
  - `bench` (`MTP=3`): `P20 339.6 tok/s (21.17 tok/step)` → **`P21 396.4 tok/s (25.40 tok/step, 5.60×, +16.7% A/B)`**
  - Fresh coding (`temp=0.0`): **`130.9 tok/s`**; `24/24` exact parity on both `UD-IQ4_XS` (`17.1052`) and `UD-Q4_K_XL` (`17.0957`); `ORBITAL-7391 PASS`.

---

### Phase 22 — Anthropic Cache Telemetry Fix, `cache_control` Pinning & Live Tool-Call Streaming

Fixed two daily-driver pain points in [src/server.cpp](src/server.cpp), [src/engine.h](src/engine.h), and [src/engine.mm](src/engine.mm):
- **Non-overlapping Anthropic prompt-cache usage + `cache_control` pinning:** Added `estimate_cached_prefix()` (`<0.5 ms` read-only match across live history, RAM checkpoints, and disk checkpoints) so `message_start` and final responses emit exact non-overlapping `input_tokens`, `cache_creation_input_tokens`, and `cache_read_input_tokens` summing strictly to total prompt tokens (fixing Claude Code's context double-count bug). Parsed up to 4 client `cache_control: {"type": "ephemeral"}` breakpoints on `tools`, `system`, and `messages` into `CkptRole::ChainBase` targets.
- **Incremental XML→JSON tool streaming (`LiveToolState`):** Opens `tool_use` / `tool_calls` immediately when `<function=NAME>` closes, streams schema-typed string parameters live ahead of a 13-byte `</parameter>` tail guard as `input_json_delta` / OpenAI `arguments` chunks, and streams non-string parameters parameter-by-parameter as each `</parameter>` closes.
- **Verification:** Live Anthropic `/v1/messages` E2E test passed (`Turn 1`: `0 + 352 + 0 == 352`, **119 live `input_json_delta` chunks starting at 1 ms** vs 2,007 ms buffered freeze, valid JSON; `Turn 2`: `0 + 28 + 503 == 531`, 94.7% cache hit).

---

### Phase 23 — `MTLIOCommandQueue` Direct-to-GPU `.q4ck` Checkpoint Restore

Replaced the 92+ serial `read_all_fd()` → staging buffer → `[cb commit]; [cb waitUntilCompleted]` round-trips in `restore_disk_checkpoint()` ([src/engine.mm](src/engine.mm)) with Apple Metal 3 Fast Resource Loading (`MTLIOCommandQueue`, macOS 14+ `newIOFileHandleWithURL:error:`):
- Enqueues all QSA `kv_k`, `kv_v`, `idx_pool_k`, `idx_raw_k`, `ple_conv_state`, `buf_h_trunk`, `gdn_conv_states`, and a single 30 MB packed FP16 GDN buffer into **one concurrent `MTLIOCommandBuffer`** straight into `StorageModePrivate` GPU buffers, then unpacks all 30 FP16 GDN states in **one concurrent compute pass** (with zero `.q4ck` v2 format break and automatic POSIX fallback).
- **Verification & A/B (`11,091` tok / `131.3 MB` `.q4ck` file):** cold restore **`204 → 70 ms` (`2.9×` faster)**, warm restore **`92 → 64 ms` (`-30.4%`)**, `ORBITAL-7391` bit-exact parity `PASS`, 0 compiler warnings.

---

### Phase 24 — Zero-Barrier 4-SG K-Split HC Down & Fused `BM=32` HC Up-Gate-Mean

Eliminated HyperConnections bottlenecks across `B=8..128` in [src/kernels.metal](src/kernels.metal) and [src/engine.mm](src/engine.mm):
- **`gemm_sg8_hc_down_q8_0` (`B >= 7`):** 4-SG K-split (`2048` K/SG, `33` TGs per 8 tokens) with **zero `threadgroup_barrier`s** inside the entire 8192-K loop (only lockstep `simdgroup_barrier`s + 1 final reduction barrier), saturating M3 Max's 40 cores with 1× weight read.
- **`gemm_sg32_hc_up_gm_{q6_k,q8_0}` (`B >= 17`):** fused `BM=32` 4-stream up-projection + sigmoid gate + mean, eliminating `640–960 MB` of `buf_hc_gate` traffic and 80 dispatches/barriers per pass.
- **Verification & A/B (`UD-Q4_K_XL` `k8v4`, 40 layers):**
  - HC mix+combine: `B=8` **`4.55 → 3.73 ms` (`-18.0%`)**, `B=20` **`9.96 → 4.91 ms` (`-50.7%`)**, `B=32` **`14.29 → 5.66 ms` (`-60.4%`)**, `B=64` **`15.96 → 9.76 ms` (`-38.8%`)**, `B=128` **`19.73 → 17.21 ms` (`-12.8%`)**.
  - `bench` (`MTP=2/3`, `Q4_K_XL`): **`460.3 / 460.2 tok/s`** (`6.53×` over raw, `1,002.5` warm `pp512`).
  - Parity: `24/24` exact on both models (`17.1052` / `17.0957`), `B=64` deterministic, `test-cache` `EXACT MATCH`.

---

### Phase 25 — `BK=64/128` Single-Load `half4` Dense `sg_gemm`

Upgraded `gemm_sg_{q8_0,q4_k,q5_k}` and `gemm_sg_q6_k` in [src/kernels.metal](src/kernels.metal) from `BK=32` scalar byte-by-byte loads to `BK=64` (`Q8_0`/`Q4_K`/`Q5_K`) and `BK=128` (`Q6_K`) single-pass `uchar4` paired nibble unpacking with native `half4` FMA and `threadgroup union` storage (2×–4× fewer TG barriers):
- **A/B GPU profile (`UD-Q4_K_XL` `k8v4`, 40 layers):** GDN `qkvz+ba+out` dropped `B=20` **`12.79 → 11.28 ms` (`-11.8%`)**, `B=32` **`13.02 → 11.54 ms` (`-11.4%`)**, `B=64` **`17.71 → 16.97 ms` (`-4.2%`)**; QSA dropped `B=20` **`-10.5%`** (`3.99 → 3.57 ms`) and `B=32` **`-8.3%`** (`4.23 → 3.88 ms`); LM Head dropped `3.96 → 3.85 ms` at `B=32`.
- **Parity:** `24/24` exact on both `UD-IQ4_XS` (`17.1052`) and `UD-Q4_K_XL` (`17.0957`); `test-cache` `EXACT MATCH`.

---

### Phase 26 — Per-SIMD-Group INT8 QSA Block Indexer (`136 B/pool`) & Cumulative Clean Idle Benchmark

Quantized `idx_pool_k` across all 10 QSA layers from FP16 (`256 B/pool`) to aligned `char4` INT8 (`136 B/pool` = 128 B int8 + 4 `half` scales, keeping RoPE dims `0..63` and non-RoPE dims `64..127` in separate 32-element scale groups) in [src/kernels.metal](src/kernels.metal) and [src/engine.mm](src/engine.mm), and bumped `.q4ck` to `v3`:
- **Memory & bandwidth:** Cuts QSA block indexer RAM and read bandwidth **`1.88×` (`-46.9%`)** — `163.8 → 87.0 MB` at 256K, `655.4 → 348.2 MB` at 1M, `-21 MB` live `phys_footprint` at 28.6K (`1,883 → 1,862 MB`).
- **Rejected side-experiment:** Tested dual-row `N_R0=2` shared-`X` MoE vector kernels (`cnt=1..4`) + `split` at `B=128`; spilled registers on `GateUp` (`B=4 MoE` regressed `8.22 → 10.59 ms`, `+28.8%`) and was immediately reverted.
- **Cumulative Clean Idle Benchmark (`UD-Q4_K_XL` `k8v4` + `Q8_0 DFlash2`, `loadavg 2.9–3.1`):**
  - Fresh coding: **`135.6 tok/s`** greedy (`100 ms` TTFT) / **`145.2 tok/s`** `temp=0.6` (`93 ms` TTFT — **+15.0% faster than OXIL `126.3`**).
  - Python file edits: **`525.0 / 531.4 tok/s`** (`42 ms` TTFT — **+37.2% faster than OXIL `387.3`**).
  - 28.6K needle (`ORBITAL-7391 PASS`), Turn-2 cached TTFT **`144 ms`**, `1,862 MB` live footprint.
  - Parity: `24/24` exact on both `UD-IQ4_XS` (`17.1052`) and `UD-Q4_K_XL` (`17.0957`); `test-cache` `EXACT MATCH`.

---

### Phase 27 — OpenAI Responses API (`POST /v1/responses`), Anthropic `budget_tokens` / `output_config.effort` & Non-Blocking Control Plane

Added full Codex CLI compatibility, Anthropic thinking controls, and a lock-free HTTP control plane in [src/server.cpp](src/server.cpp), [src/engine.h](src/engine.h), and [src/engine.mm](src/engine.mm):
- **OpenAI Responses API (`POST /v1/responses`):** Parses `instructions`, string/array `input` (`message`, `function_call`, `function_call_output`, `reasoning`, `item_reference`), flat `tools` + `tool_choice`, `reasoning.effort`, `max_output_tokens`, `store`, and `previous_response_id` (bounded 32-entry ring map). Emits monotonic `sequence_number` SSE events (`response.created`, `response.in_progress`, `response.output_item.added`, `response.reasoning_text.delta`, `response.output_text.delta`, live XML→JSON `response.function_call_arguments.delta`, `response.output_item.done`, `response.completed`).
- **Anthropic `thinking.budget_tokens` & `output_config.effort`:** Wired `SamplingParams::think_budget_tokens` into the engine's `guard_next` + speculative `max_step_draft` clamp to force `</think>` at the exact token budget; parsed `output_config.effort` (`none|low|medium|high|xhigh|max`).
- **Non-blocking control plane:** Moved HTTP handlers to detached worker threads (capped at 64) with a single `std::mutex infer_mu` around GPU inference so `/health` (with `"busy": true|false`), `/v1/models`, `/tokenize`, `/detokenize`, and `/v1/messages/count_tokens` run lock-free in `<1 ms` concurrently during active streaming, with disconnect checks before and after lock acquisition.
- **Verification:** Live E2E test passed — concurrent control plane during active stream: `/health` **`0.78 ms`** (`busy:true`), `/v1/models` `0.33 ms`, `/tokenize` `0.51 ms`, `/detokenize` `0.28 ms`, `/v1/messages/count_tokens` **`0.57 ms`**; `/v1/responses` `previous_response_id` recalled `FALCON-9042` (`59/82` cached), streamed **57 `function_call_arguments.delta` chunks starting at `4.1 ms`**, and Anthropic `budget_tokens=20` stopped at exact `20` thinking tokens. `24/24` parity exact on both models (`17.1052` / `17.0957`) and `test-cache` `EXACT MATCH`.

---

### Phase 28 — `Q6_K` MoE GateUp (`UD-Q6_K_XL`), `--lora name:scale` & `launchd` Socket Activation

Completed the final polish tier in [src/kernels.metal](src/kernels.metal), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/cli_config.h](src/cli_config.h), [src/cli_config.cpp](src/cli_config.cpp), [src/server.h](src/server.h), [src/server.cpp](src/server.cpp), and [src/main.mm](src/main.mm):
- **`moe_gate_up_{silu,grouped,vec,csr}_q6k`:** Added all four `Q6_K` MoE GateUp kernels plus the `BlockBytes == 210u` sub-block pairing in `moe_k_gate_up_half_simd`, unlocking `UD-Q6_K_XL` GGUF quants on Apple Silicon.
- **Per-adapter `--lora name:scale`:** Extended `resolve_lora_specs()` and `EngineConfig::lora_scales` so individual stacked adapters accept a `[-4.0, 4.0]` multiplier (e.g., `--lora bugfix:0.6,multilingual:1.0`).
- **macOS `launchd` socket activation + `--idle-exit`:** Adopted `<launch.h>` `launch_activate_socket("Listeners", ...)` (zero extra deps), added `--idle-exit <minutes>` (and `QWEN4_IDLE_EXIT`) for clean idle exit to release unified memory, and added `qwen4 daemon status|install|uninstall|plist`.
- **Verification:** Dedicated CPU-vs-GPU unit test confirmed all four `Q6_K` MoE GateUp kernels across `cnt=1,2,3,4,6,12` within `3.6e-5–4.0e-5` relative error; `--lora bugfix:0.0` matched `--lora none` bit-exact (`17.1052`), `bugfix:0.5` (`17.1214`), `bugfix:1.0` (`17.0567`), invalid `bugfix:99` rejected; `qwen4 daemon plist` passed `plutil -lint`; `--idle-exit 0.05` exited cleanly after 3 s; final `UD-Q4_K_XL` `k8v4` `bench` hit **`469.8 tok/s`** (`MTP=2`, `6.54×`) and **`71.9 tok/s`** raw decode; `24/24` parity exact on both models (`17.1052` / `17.0957`) and `test-cache` `EXACT MATCH`.
- **`dari-ai/Qwen4-35B-A3B-DFlash2-Agent` A/B (`Q8_0`, 539.2 MB, same 81-tensor schema):**
  - 6-turn Claude-Code-style agent loop (`UD-Q4_K_XL` `k8v4`, server `tok/step` telemetry): 4-turn weighted avg **`4.99 → 5.54 tok/step` (`+11.1%`)** — `T2 edit_file fix` `5.98 → 6.93` (`+15.9%`), `T3 run_command` `6.36 → 7.78` (`+22.3%`), `T4 report` `3.39 → 3.54` (`+4.4%`), `T5 fresh thinking code t=0.6` `2.80 → 3.33` (`+18.9%`), `T6 SAM+DF2 edit` `9.52 → 10.00` (`+5.0%`), `T1 read_file` `2.75 → 2.73` (`-0.7%`).
  - Trade-off: on `--no-think` raw code generation, acceptance drops `-14.6%` to `-17.9%` (`3.47 → 2.85` greedy, `3.16 → 2.70` at `t=0.6`; confirmed identical in stock `BF16`, so `Q8_0` packing is lossless). Installed side-by-side at `~/models/Qwen4-35B-A3B-DFlash2-Agent`.

---

### Phase 29 — Mixed `Q4_K`/`Q8_0` `DFlash2-Agent` Packing + Dedicated `B=8` `gemm_sg8_q4_k` & Fused SwiGLU

Added `gemm_sg8_q4_k` and fused `gemm_sg8_silu_mul_q4_k` (`BM=8, BN=32, BK=64`) in [src/kernels.metal](src/kernels.metal), extended `load_dflash()` in [src/engine.mm](src/engine.mm) to auto-prefer `model.q4_k.safetensors` (`QWEN4_DFLASH_Q8=1` / `QWEN4_DFLASH_BF16=1` overrides kept), and packed the 26 large (`N >= 1024`) `DFlash2-Agent` linear weights to `Q4_K` while keeping 21 small matrices in `Q8_0` (`413.3 MB` vs `539.2 MB` `Q8_0`):
- **A/B (`UD-Q4_K_XL` `k8v4`, `DFlash2-Agent`):**
  - Isolated DFlash2 7-proposal draft GPU time: **`2.82 → 2.62 ms` (`-7.1%`)**.
  - Metal allocated VRAM: **`24,757.8 → 24,637.8 MB` (`-120 MB`)**.
  - Acceptance (`tok/step`): `think t=0.0` **`2.68 → 3.19 tok/step`** (`86.3 → 99.7 tok/s`), `no-think t=0.0` **`2.73 → 2.88 tok/step`** (`85.3 → 88.1 tok/s`), `think t=0.6` `2.75 → 2.73 tok/step`.

---

### Phase 30 — Inline Async NVMe Engram Fetch Overlapped with Layer 0 GPU Execution

Overlapped decode/verify `engram.lookup_batch()` with Layer 0 GPU execution and Layers 1–39 CPU encoding in `run_trunk_chunk()` ([src/engine.mm](src/engine.mm)):
- Launches `lookup_batch` on a dedicated `QOS_CLASS_USER_INITIATED` GCD queue (`engram_verify_q`), commits `cb0` (restore + embed + Layer 0) immediately, encodes Layers 1–39 + LM head into `cb1` on CPU in parallel, and joins `engram_verify_grp` strictly before committing `cb1` (100% bit-exact, zero extra RAM).
- **A/B (`UD-Q4_K_XL` `k8v4`, `QWEN4_ASYNC_ENGRAM_VERIFY=0` vs `1`):**
  - Clean `bench`: `MTP=0` **`72.2 → 73.8 tok/s` (`+2.2%`, new record)**, `MTP=2` **`471.1 → 477.5 tok/s`**, `MTP=3` **`472.3 → 477.8 tok/s`**.
  - Novel-token coding (`B=8` DFlash2): `71.9 → 77.3 tok/s` (`+7.5%`); under heavy host I/O contention, `bench` gained `+6.8% to +13.1%`.
  - Parity: `24/24` exact (`17.1052`).

---

### Phase 32 — Per-Request Zero-Copy LoRA Hot-Swapping (`model: "qwen4-35b-a3b+name:scale"`)

Added runtime dynamic LoRA loading and per-request adapter/scale routing across [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/server.h](src/server.h), [src/server.cpp](src/server.cpp), and [src/main.mm](src/main.mm):
- Added `Qwen4Engine::attach_lora()` (deduplicated zero-copy `mmap`), per-`LoRAPair` `adapter_idx` with zero GPU dispatch overhead when muted, and `lora_sig` tagging on `PrefixCheckpoint` slots (plus disk-checkpoint isolation when overridden).
- Parsed `+name[:scale]` and `+none` model suffixes across `/v1/chat/completions`, `/v1/responses`, and `/v1/messages`, and advertised `qwen4-35b-a3b+<name>` aliases in `GET /v1/models`. Also enabled `GGMLType::Q6_K` in `check_moe_type` for `ffn_gate_exps`/`ffn_up_exps`.
- **Verification:** Live E2E test passed `base -> bugfix:0.5 (dynamic mmap) -> base -> +none` with 100% bit-exact base parity (`f16`), distinct LoRA output, 400 rejection on unknown LoRA, and `24/24` parity exact (`17.1052`). (Phase 31 XML jump-forward tested and reverted; logged in Graveyard #19.)

---

### Phase 36 — Native Metal 4 Explicit Compute Backend (`MTL4ComputeCommandEncoder` + `MTL4ArgumentTable` + `MTLResidencySet`)

Implemented an explicit Metal 4 compute backend (`@available(macOS 26.0, *)`, automatic on macOS 26+ with Metal 3 fallback and `QWEN4_METAL4=0` toggle) across `run_trunk_chunk()`, `dflash_append_context_sync()`, and `run_dflash_propose_block()` in [src/engine.mm](src/engine.mm):
- Added a zero-overhead `ComputeEnc` abstraction backed by `MTL4CommandQueue`, dual `MTL4CommandAllocator`s (preserving Phase 30's async Layer-0 Engram overlap via `barrierAfterQueueStages:`), `MTL4ComputeCommandEncoder`, `MTL4ArgumentTable` (raw `gpuAddress` bindings + 1 MB shared uniform bump buffer), `MTLResidencySet` (automatic tracking of all static, mmap, KV-grow, DFlash, and dynamic LoRA buffers), and `MTLSharedEvent` synchronization.
- Eliminated **all 40 per-layer compute encoder splits** in `enc_moe_layer()` (`finish_bucket()` now fences GPU-written indirect dispatch args with a single intra-pass `barrierAfterEncoderStages:` instead of ending/recreating encoders) and unified snapshot-restore and `buf_h_trunk` blits inside the same compute encoder.
- **A/B (`UD-Q4_K_XL` `k8v4`, macOS 26.5.2 M3 Max, `QWEN4_METAL4=0` vs `1`):**
  - `bench` hit new all-time `Q4_K_XL` records: `pp512` **`1002.2 → 1010.9 tok/s` (`+0.9%`)**, `MTP=0` raw **`71.6 → 74.7 tok/s`**, `MTP=2` **`474.3 → 478.5 tok/s`**, `MTP=3` **`472.1 → 480.2 tok/s`**.
  - Interleaved 3-run `DFlash2-Agent` coding (`256 tok` greedy): median **`101.8 → 102.9 tok/s` (`+1.1%`, peak `103.8 tok/s`)**, 3/3 wins, exact `180/484 (3.40 tok/step)`.
  - Parity: `100%` bit-exact (`UD-IQ4_XS` `17.1052`, `UD-Q4_K_XL` `17.0957`, `64-tok` `12.1016`, `test-cache` `EXACT MATCH`).

---

### Phase 37 — Zero-Repack Aligned-Word `char4 -> half4` `Q8_0` MMA GEMMs (Replacing Offline Weight-Repack Cache)

Micro-benchmarked offline tile-repacked `Q8_0` / `Q4_K` weights (`[N/64][K/64]` coalesced `uint4` tiles) vs stock GGUF on Apple M3 Max (`8× 2048×12288` SLC-busted):
- Offline `Q4_K` repacking gained only `-1.3% to -1.8%` (`1.50 → 1.46 ms` at `B=32`, `5.34 → 5.26 ms` at `B=128`) while bloating weights `+11.1%`; offline `Q8_0` repacking gained only `~1%` (`0.05 ms`) over aligned-word stock GGUF — proving a multi-GB disk repack cache is not justified (logged in Graveyard #23).
- However, the benchmark exposed a `-6.5% to -37.3%` isolated win (`5.68 → 5.31 ms` at `B=128`, `2.49 → 1.56 ms` at `B=32`) by replacing `load_i8x4` (`ushort` → `float4` → `half4`) in `sg_gemm_bk64<8u>` and all `Q8_0` MMA kernels ([src/kernels.metal](src/kernels.metal)) with **4-byte-aligned `uint` loads (exploiting 68-byte pair alignment) and direct `char4 -> half4` (`load_i8x4_h`)** with zero repacking and zero extra memory.
- **A/B (`UD-Q4_K_XL` `k8v4`, Metal 4):** GDN `qkvz+ba+out` dropped across every `B>=20` batch (`B=20` `11.14 → 10.98 ms`, `B=32` `11.45 → 11.28 ms`, `B=64` `16.77 → 16.47 ms`, `B=128` `28.96 → 28.54 ms`); `bench` hit a new **`pp512` record of `1,013.0 tok/s` (`505 ms`)** and **`75.6 tok/s`** raw `MTP=0` decode. `100%` bit-exact parity (`17.1052` / `17.0957` / `12.1016`).

---

### Phase 39 — HYPIC Non-Prefix Edited-File QSA KV + GPU Delta-RoPE State Stitching (`--stitch-cache`)

Added opt-in non-prefix edited-file cache reuse (`--stitch-cache`, off by default for bit-exact prefix parity) in [src/kernels.metal](src/kernels.metal), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), and [src/main.mm](src/main.mm):
- Added three Metal Delta-RoPE shift kernels (`qsa_delta_rope_k_f16`, `qsa_delta_rope_k_q8`, `qsa_delta_rope_idx_pool`) that shift unchanged trailing QSA KV cache + 4-token indexer pool blocks on GPU and apply exact 2D rotation $R(\theta_i \cdot \Delta)$ on RoPE dims `0..63` while copying non-RoPE dims bit-exact (`0 B` persistent RAM overhead).
- Added 16-token anchor matching in `Qwen4Engine::generate()` that identifies the longest unchanged suffix `C` after a mid-prompt edit (`B -> B'`), reserves a `128`-token post-edit lead boundary refresh (`kLeadRefresh`) and `256`-token pre-query tail refresh (`kTailRefresh`) so all 30 GDN layers + `conv1d` + `idx_raw_k` stay locally fresh, and skips recomputing the unchanged interior of `C`.
- **Verification (13.2K–15.5K edited codebase prompts, `UD-Q4_K_XL` `k8v4`, 4 facts: edited string `OMEGA-9999`, 1-char `< -> <=` loop fix `sum_upto(5)=15`, tail helper `tail_offset(10)=37`, unchanged suffix `SIGMA-4444`):**
  - Baseline exact re-prefill: `18,298 ms` (`4/4` exact).
  - `--stitch-cache` `delta=0`: **`6,507 ms` (`2.81× faster`, `8,460/13,200` cached, `4/4` exact)**.
  - `--stitch-cache` `delta=+137` (insertion, non-multiple-of-4): **`10,531 ms` (`1.74× faster`, `6,056/13,337` cached, `4/4` exact)**.
  - `--stitch-cache` `delta=-83` (deletion, non-multiple-of-4): **`10,237 ms` (`1.79× faster`, `6,056/13,117` cached, `4/4` exact)**.
  - With prefix checkpoint hit on File A: **`12,465 → 3,557 ms` (`3.4× faster`)**.

---

### Phase 40 — `TreeWY` / Register-Tree GDN Verification + Bilinear `DDTree` (`B=4/8`, Default ON for `DFlash2`)

Added end-to-end speculative tree verification across all 40 layers + NVMe Engram + DFlash2 in [src/kernels.metal](src/kernels.metal), [src/engram.h](src/engram.h), [src/engram.cpp](src/engram.cpp), and [src/engine.mm](src/engine.mm) (default ON for `DFlash2` greedy & sampled; `QWEN4_DDTREE=0` override retained):
- **Packed 16-byte `TreeMeta` (zero extra buffers, zero overhead when linear):** Added 4-bit packed `tree_parents`/`tree_depths` and 8-bit packed `tree_anc` masks to `PLEParams`, `GDNParams`, and `QSAParams`.
- **Register-tree GDN & tree-PLE:** `gdn_recurrent_prefill` reloads `r0..r3` from hot L1/L2 `state_snaps[parent]` ONLY at branch points (`parent[t] != t - 1`, staying 100% FP32 in registers along linear segments); `gdn_conv1d_silu_l2`, `ple_dilated_conv_add`, and `EngramStore::lookup_batch()` follow `parent[]` chains; all 5 QSA KV/RoPE and dense/sparse attention kernels apply `pos0 + depth[b]` RoPE and `anc_mask[b]` visibility.
- **Zero-extra-CB Metal 4 deferred branch compaction:** When a side branch wins verification, winning `kv_k`, `kv_v`, `idx_raw_k`, and `df.buf_taps` rows compact in-place (overlap-safe increasing order) and newly crossed 4-token `idx_pool_k` blocks pool inside the next `run_dflash_propose_block()` Metal 4 encoder.
- **Best-first bilinear `DDTree` + exact multi-branch residual verification:** Builds an adaptive `B=4/8` tree over `DFlash2-Agent`'s `7×16×16` bilinear lattice (`unary + pair`) and verifies exact greedy paths (`temp=0`) and exact SpecInfer/EAGLE-2 multi-branch residual distributions (`temp > 0`).
- **A/B (`UD-Q4_K_XL` `k8v4`, `DFlash2-Agent`, Metal 4, `QWEN4_DDTREE=0` vs `1`):**
  - **Real `temp=0.6` thinking coding (3/3 wins, `+17.6%` avg `91.8 → 108.1 tok/s`):** C++ SPSC `86.8 → 99.0 tok/s` (`+14.1%`, `2.94 → 3.45 tok/step`), Python `eval_expr` `103.4 → 123.5 tok/s` (`+19.4%`, `3.57 → 3.93`), Rust LRU `85.2 → 101.7 tok/s` (`+19.4%`, `3.08 → 3.15`).
  - **Greedy `temp=0.0` coding:** C++ SPSC no-think `105.5 → 119.1 tok/s` (`+12.9%`, `3.41 → 3.96`, matched `MTP=0` `B=1` FP32 reference word-for-word!), Python `eval_expr` think `109.1 → 129.2 tok/s` (`+18.4%`, `3.62 → 4.12`), Rust LRU think `86.2 → 94.4 tok/s` (`+9.5%`, `2.63 → 2.90`).
  - **17,042-token 3-needle sparse-QSA test:** **`3/3` exact needles (`QUASAR-4812`, `HELIOS-9307`, `VORTEX-2654`) at `94.5 tok/s` (`4.40 tok/step`)**.
  - **Final gates:** `UD-IQ4_XS` `17.1052` (24/24 exact), `UD-Q4_K_XL` `17.0957` (24/24 exact), `64-tok` `12.1016` exact, `test-cache` `EXACT MATCH`.

---

### Phase 42 — `BASTION` Latency-Aware Adaptive `DDTree` Planner (`B=4/7/8`, Default ON)

Replaced the single-chain `greedy_cum`/`samp_cum` batch-length heuristic inside `run_dflash_propose_block()` ([src/engine.mm](src/engine.mm)) with an online-calibrated expected-throughput (`E[tokens] / T(B)`) tree planner (`QWEN4_BASTION=0` override retained):
- **Latency-aware budget selection:** Builds the full `B<=8` best-first bilinear `DDTree` (`0.95` per-hop discount) and evaluates `rate(B) = (1 + cal * sum_{v=1..B-1} p(v)) / T(B)` across M3 Max Metal 4's fast batch sizes `B in {4, 7, 8}` (`22.1 / 28.4 / 29.5 ms` including `2.64 ms` DFlash2 draft), skipping slow `B=5..6`.
- **Online EMA calibration:** Updates `df_hop_cal = clamp(ema_actual / ema_pred, 0.35, 1.15)` after every tree verification step so confident code stays at `B=8` while uncertain reasoning and prose automatically tighten to `B=4` without hurting exact `node_q` residual verification.
- **6-case interleaved A/B (`UD-Q4_K_XL` `k8v4`, `DFlash2-Agent`, `-n 384`, `--no-eco`, 6/6 wins, `+6.1%` avg `96.87 → 102.73 tok/s`):**
  - `cpp_greedy`: `117.9 → 118.3 tok/s` (`+0.3%`)
  - `cpp_t06`: `112.9 → 113.3 tok/s` (`+0.4%`)
  - `py_t06`: `98.6 → 112.2 tok/s` (**`+13.8%`**)
  - `rust_t06`: `83.9 → 88.5 tok/s` (**`+5.5%`**)
  - `prose_greedy`: `83.1 → 89.0 tok/s` (**`+7.1%`**)
  - `prose_t06`: `84.8 → 95.1 tok/s` (**`+12.1%`**)

---

### Phase 46 — `MAP_SHARED` Zero-Copy Weights + 8-Thread Async `MADV_WILLNEED` Pre-Faulting

Diagnosed why cold process startup spent `4.9–11.5 s` on its very first prefill (even when the 24 GB GGUF was warm in the macOS buffer cache): `MAP_PRIVATE` forced XNU/IOGPU to fault ~1.5M copy-on-write shadow page-table entries synchronously on first GPU access (`10,903 ms` in a 24 GB GPU touch micro-benchmark), while `MAP_PRIVATE + MADV_WILLNEED` triggered `23.75 GB` private RSS accounting bloat.
- Switched read-only (`PROT_READ`) model/LoRA weight mappings in [src/gguf.cpp](src/gguf.cpp) from `MAP_PRIVATE` → `MAP_SHARED` (zero private RSS bloat: `178.4 MB` vs `243.9 MB` baseline).
- Launched an 8-thread `QOS_CLASS_USER_INITIATED` `dispatch_group` running parallel `madvise(MADV_WILLNEED)` across core trunk weights (skipping `ple_embed_tokens.weight` if present) and `DFlash2` overlapped with Metal shader compilation (`newLibraryWithSource:`) in [src/engine.mm](src/engine.mm), waiting right before `newBufferWithBytesNoCopy:`.
- **A/B (`UD-Q4_K_XL` `k8v4` + `DFlash2-Agent`, `--no-eco`):**
  - First-prefill latency (`51` tok): `11,447 ms` (cold) / `4,862 ms` (warm) → **`409 ms` (`124.8 tok/s`, `11.9–28×` faster!)**.
  - End-to-end 64-tok CLI wall time: `7.02 s` → **`3.43 s` (`2.05×` faster)**.
  - Cold `bench [MTP=0] pp512`: `44.4 tok/s (11,541 ms)` → **`682.8 tok/s (750 ms)` (`15.4×` faster!)**, total `bench` wall time `4.65 s`.
  - Strict zero-copy RSS preserved: `332.4 MB` startup / `1,149 MB` post-decode (vs `321.2` / `1,138 MB` prior), `Paris` logit `17.0957` exact.

---

### Phase 47 — PolarQuant / TurboQuant 3-Bit KV Cache (`--kv-cache q3`, Opt-In)

Added a 3-bit orthogonal-rotated Gaussian Lloyd-Max KV format (`--kv-cache q3`, aliases `tq3` / `polar3`) across [src/kernels.metal](src/kernels.metal), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/cli_config.cpp](src/cli_config.cpp), and [src/main.mm](src/main.mm):
- **Layout (`112 B/head`):** Applies `wht32` per 32-element block, normalizes by `half` RMS scale `sigma` (`16 B`), and encodes to 8-level optimal `N(0,1)` Lloyd-Max centroids (`±0.2451, ±0.7560, ±1.3439, ±2.1519`) packed into `96 B` (`3 B` per 8 elements per lane). Total storage including 10-layer QSA indexer drops to **`5,280 B/tok`** (`-26.7%` vs `nvfp4`, `-44.1%` vs `k8v4`, `-75.2%` vs `f16` → `1.32 GB` at `256K`, `5.28 GB` at `1M`).
- **Verification (`UD-Q4_K_XL`):**
  - Short `verify`: `Paris` logit **`17.2531`** (closer to `f16` `17.0957` than `k8v4` `17.3766` and `nvfp4` `17.2800`) and matched `f16`'s exact 24/24 greedy continuation.
  - **15,589-token 3-needle sparse-QSA haystack:** **`3/3` exact needles (`QUASAR-4812`, `HELIOS-9307`, `VORTEX-2654`)** at `77.5 tok/s` (`3.40 tok/step`, `-65 MB` lower Metal KV at 16K vs `k8v4`).
  - **Long-context `B=1` QSA `profile` (`pos=8192`, split-4):** **`1.68 ms`** (faster than `k8v4` `1.72 ms` and `nvfp4` `1.80 ms`).

---

### Phase 48 — Multi-Span `--stitch-cache`, `POST /v1/warm`, and `qwen4 warm <files...>`

Upgraded HYPIC non-prefix state stitching for real multi-file agent sessions and added instant repository pre-warming across [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/server.cpp](src/server.cpp), and [src/main.mm](src/main.mm):
- **Multi-span HYPIC stitching:** Replaced the single-span `best_len` stitcher with a monotonic multi-span collector (`std::vector<StitchSpan>`) applying overlap-safe GPU Delta-RoPE shifts (right-shifting spans right-to-left, left-shifting spans left-to-right), allowing two or more simultaneous file edits in a single turn to reuse all unchanged spans between and after edits.
- **`POST /v1/warm` + `qwen4 warm <files...>`:** Added `Qwen4Engine::warm_tokens()` and a ChatML-conditioned `partial: true` warmup endpoint (trimming the final token so trailing newline BPE merges never break prefix reuse) plus a zero-dep POSIX CLI command `qwen4 warm <file1> [file2 ...]`.
- **Live HTTP E2E (`UD-Q4_K_XL` `k8v4`, `qwen4 serve --stitch-cache`, 4 repo files = `19,434` tok):**
  - Server cold startup warmup: **`0.5 s`** (down from `12+ s` via Phase 46).
  - Turn 1 after `qwen4 warm` (unedited): **`670 ms` E2E (`19,434 / 19,461` cached, `99.86%` hit)**, exact answer.
  - Turn 2 with **2 simultaneous edits** (File 1 `ORION-7711` + File 3 `LYRA-5522`, File 2 & File 4 unchanged): **`1,766 ms` E2E (`14.4×` faster than `25.4 s` cold; `2 spans`, `18,516 / 19,516` tok stitched, `1,000` prefilled)** with **`3/3` exact recall** (`ORION-7711`, `LYRA-5522`, `F_NOCACHE`).

---

### Phase 50 — Zero-Dep RFC-8259 Constrained JSON & Schema Grammar inside `DDTree`

Added a zero-dependency incremental RFC-8259 JSON pushdown automaton in [src/grammar.h](src/grammar.h) wired into [src/tokenizer.h](src/tokenizer.h), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/server.cpp](src/server.cpp), [src/main.mm](src/main.mm), and [justfile](justfile):
- **`DDTree` branch pruning + `O(log V)` target masking:** Tracks `JsonGrammarState` per tree node inside `run_dflash_propose_block()`, pruning illegal branches before softmax/expansion with zero precomputed vocab bitmasks. Target verification snaps unconstrained `argmax` in `<1 µs` when legal and falls back to `O(log V)` masked argmax (`~35 µs` worst case) only on violations.
- **Schema & thinking support:** Handles OpenAI `response_format: {"type": "json_object"}` and `json_schema` (enforcing unique top-level keys via `used_keys_mask` when `additionalProperties: false`), `/v1/responses` `text.format`, and CLI `--json-mode`. Stays paused inside `<think>...</think>` and activates immediately after `</think>`, forcing EOS right after closing the root `}`.
- **Verification (`UD-Q4_K_XL` `k8v4` + `DFlash2-Agent`, `--no-eco`):**
  - Fresh-process CLI A/B on 3-algorithm JSON task: unconstrained produced invalid markdown-fenced output (`378 tok @ 133.2 tok/s`, `2,838 ms`, `4.45 tok/step`) vs `--json-mode` **`100%` valid RFC-8259 JSON (`184 tok @ 140.5 tok/s`, `1,309 ms` = `2.17×` faster wall time, `6.81 tok/step`)**.
  - HTTP E2E passed adversarial markdown-fence prompts (`136.7 tok/s`, `fin=stop`), strict `additionalProperties: false` key whitelists (`['root_cause', 'severity', 'component']`, `fin=stop`), `temp=0.6` nested JSON (`156.8 tok/s`), escaped strings/floats/null/booleans (`115.3 tok/s`), and `<think>...</think>`-then-JSON (`107.7 tok/s`, `fin=stop`).

---

### Phase 51 — Multi-Session QSA KV Checkpoints, Default `serve` Think Guards & Direct PEFT `.safetensors` LoRA (`BUG-1..5`)

Fixed all five real-world engine bugs surfaced by the 4-project live OpenCode evaluation across [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/server.cpp](src/server.cpp), [src/cli_config.cpp](src/cli_config.cpp), and [src/main.mm](src/main.mm):
- **Per-checkpoint private QSA KV snapshots (`BUG-1`):** Added GPU-blitted QSA `kv_k`/`kv_v`/`idx_pool_k` snapshots to `PrefixCheckpoint` (`1.5 GB` private GPU cap, `QWEN4_CKPT_KV_MB` override) for `PostDecode`, `PinnedHeader`, and `warm_tokens()`, automatic preservation of outgoing `>=1024`-token live sessions before `reset()` or session switch, short side-query protection (OpenCode 508-tok title-gen calls can no longer overwrite `slot 0` or evict long sessions), and role-priority + same-session superseded eviction (`PostDecode` protected over `TurnBoundary`/`CoarsePrefill`).
- **Default `serve` think guards + `reasoning_effort` caps (`BUG-2` & `BUG-3`):** Enabled `think_loop_guard = true` and `think_budget_reserve = 2048` (clamped to `min(reserve, max_tokens/4)`) by default on `qwen4 serve` (opt-out via `--no-think-loop-guard` / `--think-budget-reserve 0`; CLI `run`/`verify`/`bench` unchanged). Mapped OpenAI `reasoning_effort: "low"` → `2048` tok and `"medium"` → `4096` tok `<think>` caps and added `--think-max-tokens <N>`.
- **Direct zero-copy PEFT `.safetensors` LoRA (`F32`/`F16`/`BF16`) + cross-LoRA KV isolation (`BUG-4` & `BUG-5`):** `resolve_lora_spec()` accepts `.safetensors` files and HF PEFT directories (`adapter_model.safetensors` + `adapter_config.json`), `attach_lora()` mmaps `F32`/`F16`/`BF16` (with new `lora_b_add_bf16` kernel in [src/kernels.metal](src/kernels.metal)) zero-copy into Metal (`MAP_SHARED` + `MADV_WILLNEED`), logs exact `rank=%u` (`on-demand` for hot-swap adapters), and registers `opencode` (`loras/opencode-adapted/`). Added `live_kv_lora_sig` tracking and pre-`reset()` outgoing session preservation so mixing base (`lora=none`) and `+opencode` clients on one server has `0%` cross-LoRA KV contamination and `99.5%` cache restore for both.
- **Verification:**
  - **Live 2-way parallel OpenCode (`tidwall/gjson` Go + `dtolnay/semver` Rust concurrently, default `serve` with zero manual flags):** Recovered from **`0.0%` cache / `0/2 FAIL`** → **`92.2%` aggregate cache hit (`558,608 / 605,716` tok; `93.2–100.0%` per alternating turn)** and **`2/2 PASS / PASS`**, generating **`20,320` tokens (`3.07×`)** across 23 turns at `3,614 MB` peak RSS and `7.13 Wh` (`1.26 J/tok`).
  - **Live OpenCode `+opencode` LoRA at `temp=1.0` with effort variants:** `1a_tomli_bug` (`#low`, `2048`-tok cap) solved in **`110.9 s` / `2.02 Wh` / `16` turns (`2.50×` faster than LoRA-high, `-17.2%` faster & `-29.8%` less energy than base, `86.1 tok/s`)**; `1b_tomli_feat` (`#medium`, `4096`-tok cap) flipped **FAIL → PASS / PASS**, bringing the 4-repo 8-task live OpenCode eval to **`8/8` (`100%`)**.
  - **Synthetic HTTP & LoRA isolation tests:** Multi-session A/Title/B/A2/B2 hit **`99.2%`** on both A2 & B2; cross-LoRA (`+opencode` vs base on identical 3.6K prompt) verified **`0%` bleed on switch** and **`99.5%`** restore for both; `max_tokens=256` reserve exited cleanly (`think_toks=192 rem=64`), `reasoning_effort="low"` capped at `2048` tok; `F32`, `BF16`, and `F16` GGUF LoRAs produced **token-for-token identical output**.
  - **Mandatory gates:** `UD-IQ4_XS` `17.1052` (24/24 exact), `UD-Q4_K_XL` `17.0957` (24/24 exact), 64-tok `--raw-ids` `12.1016` (0 diff across 2 fresh processes), `test-cache` `EXACT MATCH`, `bench` (`UD-Q4_K_XL` `k8v4`) `pp512: 1,012.2 tok/s`, `MTP=0: 73.8 tok/s`, `MTP=3: 478.1 tok/s`.

---

### Phase 52 — Active-Language Target LM-Head Vocab Pruning (`--vocab-prune`, `oMLX`-style)

Added opt-in Latin/code active-vocabulary pruning for the target `Q6_K` LM head across [src/kernels.metal](src/kernels.metal), [src/engine.h](src/engine.h), [src/grammar.h](src/grammar.h), [src/engine.mm](src/engine.mm), and [src/main.mm](src/main.mm):
- **Row-indexed `Q6_K` LM-head kernels:** Templated `matvec_q6_k`, `matmul_q6_k`, `gemm_sg8_q6_k`, and `gemm_sg_q6_k` into `*_rowidx` variants plus `argmax_vocab_final_mapped`, reading only the **`141,615 / 248,320` (`57.0%`)** Latin, ASCII, code, punctuation, and special-token rows (`+566 KB` shared row-index buffer; **`-179.4 MB`** fewer LM-head bytes read per step).
- **Automatic non-Latin fallback:** Scans each request's prompt tokens in `<1 µs` and transparently disables pruning on any non-Latin token or active `lora_output` adapter so multilingual prompts lose zero accuracy.
- **Measured (`UD-Q4_K_XL` `k8v4`, `--no-eco`):**
  - Isolated LM head (`profile`): `B=1` `1.18 → 0.66 ms` (**`-44.1%`**), `B=4` `1.75 → 0.94 ms` (**`-46.3%`**), `B=8` `1.47 → 0.85 ms` (**`-42.2%`**), `B=20` `3.73 → 2.17 ms`, `B=32` `3.81 → 2.21 ms`, `B=64` `7.54 → 4.39 ms` (**`-41.8%`**).
  - `bench`: `MTP=0` **`73.4 → 76.2 tok/s` (`+3.8%`)**, `MTP=2` **`475.1 → 488.5 tok/s` (`+2.8%`)**, `MTP=3` **`473.6 → 488.1 tok/s` (`+3.1%`)**.
  - `DFlash2-Agent` greedy C++ coding (`384` tok): `100.0 → 102.9 tok/s` (`+2.9%`), **word-for-word EXACT MATCH**; Chinese prompt auto-fallback **EXACT MATCH**.

---

### Phase 53 — BaseRT / Pulsar Metal Kernel Optimization Pass

Applied targeted Apple Silicon shader micro-optimizations across [src/kernels.metal](src/kernels.metal) (3 kept, 1 reverted after measurement):
- **Kept optimizations:** (1) Vectorized `gemm_sg8_q6_k_impl` with `uchar4` / `short4` / `half4` loads and unpacked `Q6_K` lane reads; (2) upgraded `load_i8x4` to direct `char2 → float2` unpacks across `Q8_0` paths; (3) added direct-`half4` `MoEKVector::weights_pair_h` inside `moe_k_csr` to eliminate redundant FP32-to-FP16 conversions before `simdgroup_half8x8` MMA.
- **Measured & reverted:** Switching `B > 64` HC down-projection to `BM=32` `gemm_hc_down_q8` regressed `B=128` HC mix+combine from `17.62 → 19.54 ms` (`+1.92 ms`); kept zero-barrier `BM=8` K-split (`p_hc_down_sg8_q8`), which stays resident in M3 Max's 48 MB SLC.
- **Measured (`UD-Q4_K_XL` `k8v4`, `--no-eco`):**
  - `B=8` LM Head `1.47 → 1.35 ms` (**`-8.2%`**, pruned `0.85 → 0.78 ms`), `B=1` GDN `3.47 → 3.35 ms` (**`-3.5%`**), `B=8` full trunk `27.94 → 27.07 ms` (**`-3.1%`**), `B=128` HC `17.62 → 17.39 ms`.
  - `bench --vocab-prune`: **`MTP=2: 491.5 tok/s`, `MTP=3: 492.2 tok/s` (`260 ms`, new all-time record)**, `pp512: 1,012.2 tok/s`. Parity exact (`17.1052` IQ4_XS, `17.0957` Q4_K_XL).

---

### Phase 54 — Decay-Sparse Affine GDN State Composition + Fail-Closed DriftGuard (`--stitch-cache`)

Eliminated recurrent GDN boundary staleness for edited-file `--stitch-cache` turns (`zach0028/oxil`-inspired) across [src/kernels.metal](src/kernels.metal) and [src/engine.mm](src/engine.mm):
- **Affine GDN composition + DriftGuard:** Added `gdn_accum_log_decay`, read-only `gdn_drift_probe` (zero extra temp buffer), and `gdn_affine_compose` (`S_new(a1) = S_old(a1) + gamma_h * (S_new(a0) - S_old(a0))` for long half-life heads with `gamma >= 1e-3`) backed by a lazily allocated 16-slot `GdnStitchAnchor` ring (`0 MB` when `--stitch-cache` is off) and a fail-closed L2 relative-drift guard (`QWEN4_DRIFT_MAX`, default `0.35`) that falls back to exact prefill whenever post-edit state drift exceeds the bound.
- **Measured (`bench_p54.py`, `11,975`-tok 3-file codebase with File B non-zero insertion edit):**
  - Cold Turn 1: `15.25 s` → Stitched Turn 2: **`4.22 s` (`3.61×` faster)**, composing `9,216` tokens across `339/960` active long half-life heads (`rel_drift = 0.0783 <= 0.35`) with **`4/4` EXACT RECALL**.
  - Fail-closed DriftGuard test (`QWEN4_DRIFT_MAX=0.0001`): cleanly logged `DriftGuard REJECTED (rel_drift=0.0790 > 0.00) -> exact prefill` and verified **`4/4` EXACT RECALL**.

---

### Phase 55 — Interference-Aware Gated DeltaNet (`--ia-deltanet`, `arXiv:2611.34985`)

Added opt-in Interference-Aware DeltaNet diagonal past-key preconditioning (`--ia-deltanet [lambda]`, default `16.0`) across [src/kernels.metal](src/kernels.metal), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), and [src/main.mm](src/main.mm):
- **Separate zero-overhead kernel:** Implemented `gdn_recurrent_prefill_ia` (leaves the default kernel untouched with `0%` overhead when off) maintaining a `480 KB` (`30 × 32 × 128` FP32) diagonal past-key covariance accumulator `gdn_ia_diag` and preconditioning the delta write direction via `k_write = (kv / (d_diag + lambda)) / dot(kv, wv)`.
- **Measured (`eval_p55.py`, `12,446`-tok 12-needle high-interference associative recall):**
  - Baseline (off): **`10/12`** (missed `SVC_NODE_11`/`SVC_NODE_12`, rambled `160` tok @ `60.0 tok/s`, `1.67 tok/step`).
  - `--ia-deltanet`: **`12/12` (`100%`) across all four lambdas (`1.0`, `4.0`, `16.0`, `64.0`)**, stopping crisply at `95` tokens (`lambda=16.0`: `68.1 tok/s`, `2.44 tok/step`; `lambda=64.0`: `Paris` logit `17.0875` vs `17.0957`, exact continuation).

---

### Phase 56 — Calibration-Free WHT32 2-Bit Lloyd-Max KV Cache (`--kv-cache k3v2` & `q2`, `arXiv:2611.29092`)

Added 2-bit Walsh-Hadamard rotated Gaussian Lloyd-Max KV formats (`--kv-cache k3v2` and `--kv-cache q2`) across [src/kernels.metal](src/kernels.metal), [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/cli_config.cpp](src/cli_config.cpp), and [src/main.mm](src/main.mm):
- **Layout (`80 B/head` 2-bit):** Uses `wht32` + `half` RMS scales (`16 B`) + 4-level optimal `N(0,1)` Lloyd-Max centroids (`Q2_LUT[4]`, `64 B` packed 2-bit codes) in `qsa_prep_kv_store_{k3v2,q2}` and `qsa_attn_{gated,split,gated_g2}_{k3v2,q2}`.
  - **`k3v2` (`112 B` 3-bit K + `80 B` 2-bit V = `4,640 B/tok`, `-50.8%` vs `k8v4`, `-12.1%` vs `q3`, `4.64 GB` at 1M):** `verify` `Paris` logit `16.8546` with **exact `f16` continuation**, 15.3K 3-needle **`3/3`**, `1,369 MB` RSS (`-144 MB` vs `k8v4`), `QSA 8K split-4` `1.74 ms`. Recommended quality/memory sweet spot below `q3`.
  - **`q2` (`80 B` K + `80 B` V = `4,000 B/tok`, `-57.6%` vs `k8v4`, `-24.2%` vs `q3`, `4.00 GB` at 1M):** 15.3K 3-needle **`3/3`**, `1,349 MB` RSS, `QSA 8K split-4` `1.74 ms`, but short greedy continuation drifted (`Lyon` vs `not London`); kept as extreme-memory opt-in.

---

### Phase 57 — NVMe-Spilled QSA KV Checkpoint Banks (`--ckpt-spill-dir`)

Added bounded-RAM NVMe spilling for evicted per-checkpoint QSA KV snapshots across [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), and [src/main.mm](src/main.mm):
- **Unlinked-on-open `F_NOCACHE` spill + batched GPU staging:** When GPU RAM checkpoint snapshots exceed `QWEN4_CKPT_KV_MB` (default `1,536 MB`), evicted slots spill their `qsa_kv_k`/`qsa_kv_v`/`qsa_idx_pool` via a `<=64 MB` shared staging buffer and `F_NOCACHE` fd (`open(O_CREAT|O_RDWR|O_TRUNC)` immediately followed by `unlink()` so APFS reclaims disk blocks automatically even on `SIGINT`/`SIGKILL`, leaving `0` orphan files). Evicted sessions restore directly from NVMe into live private GPU buffers on hit and fail closed to exact prefill on header mismatch.
- **Measured (`bench_p57.py`, 4 interleaved `~8.7K`-tok sessions under tight `QWEN4_CKPT_KV_MB=85` RAM cap):**
  - Baseline (no spill): Turn-2 total **`52.23 s`**, **`0.0%`** avg cache hit, `4/4` recall.
  - Phase 57 (`--ckpt-spill-dir`): spilled `~74 MB` (`8,641` tok) in **`15.9–21.5 ms`**, restored in **`28.6–32.6 ms`**, cutting Turn-2 total to **`1.32 s` (`39.7×` faster)** with **`99.7%`** avg cache hit, **`4/4` exact recall**, and **`0` leftover spill files**.

---

### Phase 58 — Ultra-Quiet `--eco=low` (`25%` Duty) & Evaluated Turn-Aware `--auto-effort`

Extended `ThermalPacer` in [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), and [src/main.mm](src/main.mm) and benchmarked per-turn thinking truncation (`--auto-effort`):
- **Kept — Ultra-Quiet `--eco=low` (`25%` GPU duty):** Added `EcoMode::Low` (`3.0×` sleep/work pacing + sparse `QSA` budget `1024`). On continuous `UD-Q4_K_XL` `k8v4` decode (`bench_p58.py`), steady-state SMC `AppleSmartBattery` `SystemLoad` dropped from `~67–72 W` (`--no-eco`, `60.9 tok/s`) and `42.3 W` (`--eco=on`, `21.1 tok/s`) down to **`28.8 W` (`-31.9%` vs `--eco=on`, under `30 W` total laptop draw)** at **`16.3 tok/s`** (`~3.47 h` continuous decode / `~6.7 h` interactive 20%-duty coding on a 100 Wh battery).
- **Reverted — Per-turn `--auto-effort` forced `</think>` truncation:** Verified all 4 request-classification tiers (`plan: 4096`, `tool-routine: 1536`, `tool-error: 3072`, explicit `xhigh` passthrough), but live OpenCode A/B on `1a_tomli_bug` (`qwen4-35b-a3b+opencode`) proved a regression: baseline passed **`PASS/PASS` in `252.7 s` (`4.71 Wh`, `27` turns)** while `--auto-effort` timed out **`FAIL/FAIL` at `360.0 s` (`6.47 Wh`)**. Root cause: Qwen4's chat template puts `Reasoning effort is set to <level>.` at token 1 of the system header (so native effort cannot toggle per turn without busting KV cache), and hard-cutting `</think>` at `1,536` tokens on `"high"` turns amputated code-reading diagnosis right after `read_file` tool results. Reverted cleanly; use session-level `#low` (`110.9 s`, `2.02 Wh`, `PASS/PASS`) or `#medium` OpenCode variants instead.
- **Final `AGENTS.md` verification gates (after Phase 58):** `UD-IQ4_XS` `f16` verify **`17.1052`** (24/24 exact), `UD-Q4_K_XL` `f16` verify **`17.0957`** (24/24 exact), 64-tok `--raw-ids` determinism **`0` diff** across 2 fresh processes, `test-cache` **`EXACT MATCH`**.

---

### Phase 59 — Layer-39 Prefill Tail Pruning (`Qwen4ExpPromptLastRow` / `Qwen4ExpLastLayerTail` port)

Ported Yukon MLXFast's final-layer prefill tail pruning to [src/engine.mm](src/engine.mm):
- **Mechanism:** Layer 39 (`blk.39`, QSA) must store `K`, `V`, and `idx_pool` for every prefill token into the KV cache, but no Layer 40 reads its post-attention or MoE outputs. On intermediate prefill chunks (`n_logits == 0 && !save_last_trunk`), `enc_qsa_layer(..., kv_only=true)` now runs only `idx_k_proj`/`wk`/`wv` + KV store/pooling and skips Q-proj, attention, O-proj, HC combine, Router, SharedExp, Routed MoE, and final HC completely (`0-ULP` bit-exact). On final chunks (`B >= 16`, `tail_need < B`), Q/Attn/O/MoE/HC execute only on the trailing `tail_need` rows (1 token for normal prefill).
- **Measured (`UD-Q4_K_XL` `k8v4`, `--no-eco --no-dflash`):**
  - Warm `pp2048`: `963.4 / 967.8 tok/s` (`2126 / 2116 ms`) → **`998.3 / 989.7 tok/s` (`2051 / 2069 ms`, `+2.3% to +3.6%` faster)**.
  - Warm `pp512`: `979.0 / 996.6 tok/s` (`523 / 514 ms`) → **`1,000.9 / 1,004.6 tok/s` (`512 / 510 ms`)** (and up to **`1,016.7 tok/s` (`504 ms`)** after Phases 60–61).
  - Parity: `UD-IQ4_XS` `17.1052`, `UD-Q4_K_XL` `17.0957`, 64-tok determinism `0` diff, `test-cache` `EXACT MATCH`.

---

### Phase 60 — Deferred GDN State Tape + Lazy FP32 Replay Fold (`Qwen4ExpGDNDeferred` port)

Replaced eager FP16 GDN SSM snapshot writes (`90–210 MB/step`) during `B <= 8` speculative verification with a compact ping-pong recurrence tape (`2 × 30 × 194 KB = 11.6 MB` vs `210 MB` FP16 snaps) across [src/kernels.metal](src/kernels.metal) and [src/engine.mm](src/engine.mm):
- **Mechanism:** On `B = 2..8` verify (`MTP=3`, `DFlash2`, `BASTION DDTree`), `gdn_recurrent_prefill` keeps `gdn_ssm_states` at committed FP32 `S_0`, writes only the tiny per-position `(kv, v, beta, decay)` tape (`24.25 KB/tok/layer`), handles `DDTree` branches by replaying short ancestor paths from read-only `conv_out`/`ba`, and lazily replays the winning path in pure FP32 inside the next step's kernel prologue (with `gdn_tape_fold` committing at turn end). `gdn_ssm_snaps` (`210 MB`) is now lazily allocated only if wide `SAM` (`B > 8`) or `--ia-deltanet` needs it.
- **Measured (`UD-Q4_K_XL` `k8v4`, `--no-eco`):**
  - `B=4` GDN conv+l2+rec (30×): `0.95 → 0.61 ms` (**`-35.8%`**).
  - `B=8` GDN conv+l2+rec (30×): `1.61 → 0.88 ms` (**`-45.3%`**).
  - Metal VRAM & live RSS: **`-197.8 MB`** (`24,217 → 24,019 MB` base, `24,639 → 24,441 MB` DFlash2, `1,112 → 915 MB` MTP RSS, `1,428 → 1,230 MB` `test-cache` RSS).
  - 384-tok C++ coding decode: `DFlash2-Agent` greedy **`101.3 → 104.9 tok/s` (`+3.6%`)**, `MTP=3` greedy **`82.8 → 86.4 tok/s` (`+4.3%`)**.
  - Pure FP32 rollback accuracy (eliminates prior FP16 snapshot truncation); `17.1052` / `17.0957` exact, `test-cache` `EXACT MATCH`.

---

### Phase 61 — Pipelined Block-Softmax & Shared-KV `split-8` Sparse-QSA Decode (`Qwen4ExpDecodePV`-inspired)

Upgraded sparse-QSA decode kernels across all 8 KV cache formats (`f16`, `q8`, `k8v4`, `q4`, `nvfp4`, `q3`, `k3v2`, `q2`) in [src/kernels.metal](src/kernels.metal) and [src/engine.mm](src/engine.mm):
- **Mechanism:** (1) Added `qsa_attend_block4` and `qsa_g2_attend_block4` to score all 4 keys of a sparse block back-to-back, perform one online-softmax rescale instead of four (`-75%` rescales, `8 → 5` `exp()` calls per block), and pipeline all 4 value loads; (2) upgraded `B=1` long-context (`pos >= 512`) `qsa_attn_split*` from 1-head `split-4` (`16 × 4 = 64` TGs) to 2-head shared-KV `split-8` (`8 × 8 = 64` TGs), halving KV DRAM bandwidth while keeping all 40 M3 Max cores saturated. (Tested and reverted lowering `use_g2` to `B >= 4` after `B=4` dropped from 64 to 32 TGs and regressed `1.27 → 1.36 ms`; kept `qB >= 8`.)
- **Measured (`UD-Q4_K_XL`, `--no-eco --no-dflash`):**
  - `k8v4` `B=1 QSA pos=2048` (`split-8 g2`): `1.49 → 1.39 ms` (**`-6.7%`**); `pos=8192`: `1.72 → 1.55–1.63 ms` (**`-5.2% to -9.9%`**); `B=64 QSA`: `5.60 → 5.29 ms` (**`-5.5%`**).
  - `nvfp4` `B=1 QSA pos=8192`: `1.80 → 1.56 ms` (**`-13.3%`**); `f16` `pos=8192`: `1.63 ms`.
  - **14,797-token 3-needle sparse-QSA recall (`k8v4`):** **`3/3` exact (`QUASAR-4812`, `HELIOS-9307`, `VORTEX-2654`)**.
  - **Final gates (after Phase 61):** `UD-IQ4_XS` `17.1052` (24/24 exact, `20,104 MB` Metal), `UD-Q4_K_XL` `17.0957` (24/24 exact, `24,112 MB` Metal), 64-tok `--raw-ids` `0` diff, `test-cache` `EXACT MATCH`, `bench` `pp512: 1,016.7 tok/s` (`504 ms`).

## 3. Graveyard — What We Tested, Evaluated, and Dropped / Reverted

1. **Google LiteRT-LM Q2/Q3 package (evaluated, not adopted):** Shrunk GPU weights to `10–14 GiB`, but ran slower on Mac (`43.7–60.3 tok/s`, single-token decode) and lacked runtime GGUF LoRA loading. Instead, we ported the useful memory concepts (INT8 KV cache + private GPU allocations + NVMe Engram streaming) directly into `qwen4-metal` while keeping 4-bit quality and `114.9 tok/s` MTP speed.
2. **`MTLPurgeableStateVolatile` on non-pinned prefix checkpoints (implemented, reverted):** Intended to let macOS reclaim idle checkpoint buffers under memory pressure, but macOS purged turn checkpoints *between turns* even with plenty of RAM (`test-cache` dropped to `cached=0`). Removed so checkpoints reliably hit `96.6%` across multi-turn sessions.
3. **`pi` LoRA (`pi-lora-adapter.gguf`) as saved default (removed):** The 206 KB Pi-specific adapter was active by default and hurt OpenCode runs. Removed `pi` from built-in LoRAs, deleted `pi-lora-adapter.gguf`, and changed built-in + user default LoRA to `none`.
4. **First `--eco` design (`B=64` prefill cap + `MTP<=2`, reverted):** Proved race-to-idle physics the hard way — reading 20 GB weights 4× more often cut only `5.7 W` while doubling prefill time (`+81%` more Joules/1K tokens). Replaced with full-batch GPU duty-cycle pacing (`-37.0 W`).
5. **Sabi-Noema-1.5 (`27B` dense + LoopRes $R=2$) as daily agent driver (evaluated, not adopted):** Strong reported coding benchmarks (`90.9` GPQA, `87.4` LiveCodeBench, `78.7` Terminal-Bench) and shorter thinking traces, but dense 27B × 1.5× loop reads ~25 GB/token on M3 Max (`~12–16 tok/s` decode, ~10× heavier cold prefill on 17K prompts) and requires patched runtimes.
6. **Tier 1 Exp 1 — Dynamic MoE Expert Skipping (implemented, rolled back):** Routed experts in `Qwen4-35B-A3B` (`d=2048, ff=512`) are only ~25% of decode DRAM bandwidth, capping real speedup at `+2.4–3.8%` while shifting logits by `-0.5` to `-1.3` and breaking `24/24` parity.
7. **Tier 1 Exp 2 — Hesitation-Token Logit Bias (implemented, rolled back):** Penalizing `"Wait"`, `"Actually"`, `"Alternatively"`, `"Hmm"`, `"Perhaps"`, `"Hold"` by `-2.5` inside `<think>` saved **0 tokens** (`10,955` vs `10,817`). Qwen4 simply routed around the banned surface tokens with phrases like `"Let's double check"`.
8. **Aggressive Activation Steering (`alpha=2.0`, rejected):** Cut tokens `-33.7%` (`10,817 → 7,169`), but pushed the model out of `<think>` before checking edge cases (`0/4` pass). Gentle steering (`alpha=0.8`) kept opt-in instead.
9. **Tier 2 Exp #5 — `B=4` In-Place 2-Branch Tree MTP (`[t0, a1, a2, b1]`, implemented, rolled back):** Swapped slot 3 (`a3`) for `blk.40`'s free top-2 candidate `b1` whenever `logit(a1) - logit(b1) < margin`, reloading GDN/PLE snapshots and masking QSA attention for branch `b1`. Measured `23–26%` `b1` hit rate and **`+6.9%` speedup on low-acceptance greedy prose** (`69.8 → 74.6 tok/s`, `1.79 → 2.02 tok/step`), **but lost speed on high-acceptance code** (`104.0 → 102.2 / 95.8 tok/s`) and **lost `-5.9%` on real `temp=0.6` adaptive-temp coding** (`75.9 → 71.4 tok/s`). Why: sacrificing `a3` hurt whenever `a1, a2, a3` matched, expanding `cur_k=2` (`B=3 → B=4`) added MoE expert slots, linear wins forced GDN snapshot restores, and `b1` hits incurred a synchronous QSA KV blit plus FP16 snapshot tie-breaker drift. Rolled back to keep GDN/QSA kernels branch-free.
10. **Yukon `49,152` FR-Spec draft shortlist (implemented, rolled back):** Yukon's `49,152`-row shortlist was tuned to its 3 judge prompts; on real technical English, tokens in `[49152, 65535]` caused MTP acceptance to drop `2.21 → 1.92 tok/step` (`83.8 → 74.8 tok/s`). Restored `65,536`.
11. **Fused 4-pair `matvec_q6_k_draft_argmax` (implemented, rolled back):** Processing 4 row pairs per SIMD group cut threadgroups 4× and lowered M3 Max occupancy (`+0.19 ms` slower than `matvec_q6_k` writing 256 KB into L2 + 16-TG `argmax_draft_part/final`).
12. **Serial 1-TG `moe_router_select_bucket` & 2-row `hc_down_inject` / grouped MoE down (implemented, rolled back):** Serializing `B=4` top-k on 1 TG added `+0.83 ms` vs parallel 4-TG `moe_router_select`, while 2-row `hc_down_inject` (`+0.28 ms`) and 2-row `moe_down_grouped_q4k` (`+0.51 ms`) spilled registers on M3 Max.
13. **Fused `moe_reduce_hc_combine_rms` (implemented, rolled back):** Running per `(b, c)` stream caused each of the 4 HC streams to re-read all 8 expert partials (`256 KB × 4 = 1 MB` per layer, `+40 MB` extra L2 traffic/step), making `B=4` verify net slower than 1×-read `moe_reduce_8_shexp_f4` + `hc_combine_rms`.
14. **Grouped MoE (`use_grp`) at `B = 8` & GPU `vocab_topk32` sampler (implemented, rolled back in Phase 12):** Switching `B = 8` from `use_csr` to `use_grp` launched `4–8×` more threadgroups and dropped fresh coding `92.7 → 84.3 tok/s`; keeping `use_csr` and adding a zero-barrier `cnt == 1` fast path inside CSR won instead (`94.5–107.4 tok/s`). Similarly, 32-round GPU `vocab_topk32_part/final` lost `-7.8 tok/s` at `temp=0.6` (`97.0 → 89.2 tok/s`) vs the 1-pass GPU `argmax_vocab` + `snap_margin` fast-path + NEON CPU fallback, and `top_p`-truncating DFlash2 `q_rows` reduced Leviathan acceptance vs smooth `softmax(scores / temp)`. Both were reverted.
15. **Phase 14 skipped / replaced items:** (a) **Serial 11-bit `qsa_idx_select_top_blocks` histogram** scanned 2,048 bins on thread 0 (`735.6 µs` at 8K vs `103.5 µs` bisection); replaced immediately with the parallel 4-pass 8-bit radix scan (`68.1 µs` at 8K, `1,152 µs` at 1M). (b) **MoE Top-K fused into `gate/up` at `B=1` / `B<=8`:** `B=1` would duplicate router work across 1,024 TGs, and `B=2..8` needs bucket output before indirect grid launch; kept separate with `sbuf[0]` race fixed. (c) **Single-pass DFlash2 2-branch tree verify:** requires branch-aware GDN, PLE, QSA KV/RoPE, and sibling masking (cannot safely pack into one linear trunk pass). (d) **`packed_char4` inside `hc_down_inject_silu_q8_0`:** bit-exact but gave no speedup over aligned `ushort` loads on 34-byte `Q8_0` blocks.
16. **Phase 15 skipped items (evidence-backed):** (a) **Lossless entropy codec on `UD-IQ4_XS` (`rANS` / nibble):** byte entropy scan measured only `2.7%` redundancy on `IQ4_XS`/`Q4_K` (`0.2%` `Q5_K`, `1.3%` `Q6_K`) — zero chance of breaking even on GPU. (b) **FP16 GDN / `shared_exp` intermediates (`PolyStrata#867`):** every `enc_matmul`/`gemm_sg*`/`shexp_gate_up_silu_q8_0` takes `float* X`, and buffers are only `1 MB` / `128 KB` at `B=64`. (c) **Zero-shot `Looped T=2` middle-layer pass:** `Rapid-MLX --loop 3` requires a trained LoopRes adapter plus separate pass-2 GDN/KV state; blind layer repetition degrades quality. (d) **Full `EXLR8 k4` trellis decoder (4b):** `UD-Q4_K_XL` GGUF matches its KL (`0.03150` vs `0.03168`) while preserving all GGUF LoRAs and `11.5 GB` NVMe Engram.
17. **Phase 16 evaluated & skipped:** (a) **`LoyalAI/loyal-6gb` (`TQ1_0` rotated ternary 27B dense):** confirmed `40.5 tok/s` decode on M1 Max (`Beomi/loyal-6gb-metal` popcount) and `126.6 tok/s` prefill on M4 Pro — ~`2.5×` slower decode and ~`6–8×` slower prefill than `qwen4-metal`, with no MTP; ported only its `presence_penalty` recommendation. (b) **Genesis Blackwell `sm_120a` FP4/MXFP8 MMA & biased `threshold_single` OR-clause:** hardware-specific or lossy; Genesis vLLM prefix-cache patches P83–85 regressed `-29%`.
18. **Phase 17 tested & rolled back (3 items) + evaluated & skipped (`GSQ-RCO Q4_K_S`):** (a) **Persistent `MTLBinaryArchive` disk cache (Strata `#8193`):** slowed cold launch `+500 ms` (`12.01 → 12.53 s`) and added `+9 MB` RSS because macOS Metal's system shader cache already caches AIR→AGX pipelines. (b) **`chonk.cpp` Bellman DP lattice walk on DFlash2 (`temp=0`):** dropped greedy fresh coding `-5% to -15%` (`111.9 → 94.8 tok/s` IQ4_XS, `103.9 → 98.8` Q4_K_XL) because normalizing softmax over only the uncalibrated top-16 slice caused earlier step-0/1 rejects vs myopic greedy + `greedy_cum`. (c) **11-bit `hist[2048]` 2-pass QSA radix Top-K (OXIL `b278f9ac`):** `8 KB` TG memory + clearing `2,048` atomics hurt 28.6K Turn-2 latency vs our 1 KB `hist[256]` 4-pass radix (`130 → 242 ms`). (d) **`GSQ-RCO Q4_K_S` (+ 41 GB BF16 PLE):** requires new `Q2_K`/`Q3_K` MoE kernels, `3.55×` larger NVMe PLE table (`40.96 vs 11.52 GB`), and has no published KL comparison against `UD-Q4_K_XL` (`0.03150`).
19. **Phase 31 — Deterministic XML `<tool_call>` Jump-Forward Drafting (`TagDispatch`, implemented & reverted):** Pre-tokenized schema tool/parameter headers (`\n<function=...>`, `\n<parameter=...>`, `\n</function>\n</tool_call>`) to propose 3–7 XML boilerplate tokens at 0 ms CPU cost before DFlash2. A/B on 4 Anthropic tool-call prompts (3× parallel `read_file`, single-tool `edit_file`, `run_command`, thinking+`edit_file`) showed `+0.0%` `tok/step` (`10.20`, `4.92`, `5.25`, `5.36`) and `0% to -8.7%` `tok/s`: `DFlash2-Agent` (`Q4_K`, `2.62 ms`) + `SAM-Decoding` already draft 7-token XML blocks at near-100% accuracy, so shorter 3–4 token CPU jumps paid the same trunk verify latency for fewer tokens. Reverted cleanly.
20. **Phase 33 — TidalDecode Intra-Batch QSA Top-K Sharing (implemented & reverted):** Shared anchor token `b=0`'s QSA Top-K block selection (`share_idx_top`) across all `B=2..8` verify tokens (skipping 7/8 of indexer Q-proj, block-scoring, and radix Top-K). On a 22,489-token 3-needle Metal codebase haystack, decode sped up `+8.4%` (`58.6 → 63.5 tok/s`), **but needle recall regressed `3/3 → 2/3`** because later draft tokens in the same `B=8` batch could not retrieve distant needles different from token `b=0`'s query. Reverted immediately (Phase 8's `--qsa-budget 1024` already delivers `+19%` speedup with `3/3` exact needle recall).
21. **Phase 34 — Token Recycling + Carryover Draft Graph (implemented & reverted):** Built a 128 KB 8K-slot bigram adjacency graph populated from verified tokens and rejected DFlash2 draft suffixes. A/B showed `+0.0%` `tok/step` on `DFlash2` code (`3.16 → 3.16`), **`-17.4%` `tok/step` regression on `temp=0.6` DFlash2** (`3.04 → 2.51`, `85.8 → 71.2 tok/s`), and flat/noisy results on `MTP=3` (`-3.3%` code, `+4.4%` prose). `SAM-Decoding` already captures exact unbounded repeats and `DFlash2-Agent` beats context-free bigram carryover. Reverted cleanly.
22. **Phase 35 — FP16 (`half`) Trunk Intermediate `buf_moe_dn_part` (implemented & reverted):** Converted the largest trunk intermediate (`buf_moe_dn_part`, `[B*8, 2048]`, `8 MB` per layer at `B=128`) from FP32 to `half` across all MoE down-projection kernels and `moe_reduce_8_shexp_f4` (preserving FP32 accumulation). Saved only `8 MB` VRAM (`24,216 → 24,208 MB`) and gave essentially zero speed gain (`B=128` MoE `61.11 → 60.70 ms` `-0.7%`, `B=64` `35.26 → 35.05 ms` `-0.6%`, `B=8` regressed `13.74 → 14.15 ms` `+3.0%`; `bench` flat) while shifting `UD-Q4_K_XL` logits (`17.0957 → 17.0960`, 64-tok `12.1016 → 12.0696`). Root cause: every trunk intermediate at `B<=128` (`2–8 MB`) already fits inside Apple M3 Max's `48 MB` SLC, so halving it saves zero DRAM traffic while adding `half` conversion overhead. Reverted cleanly.
23. **Phase 37 (part) — Offline Disk Weight-Repack Cache (`--repack`, micro-benchmarked & skipped):** SLC-busted M3 Max micro-benchmark (`8× 2048×12288`) showed tile-repacked `[N/64][K/64]` `Q4_K` gained only `-1.3% to -1.8%` (`5.34 → 5.26 ms` at `B=128`) at `+11.1%` weight bloat, and repacked `Q8_0` gained only `~1%` (`5.31 → 5.26 ms`) over zero-repack aligned-word GGUF `Q8_0`. Kept the zero-repack aligned-word `Q8_0` kernel optimization instead of adding a multi-GB repack cache.
24. **Phase 38 — DEER Confidence-Based `<think>` Early Exit & Termination-Lag Guard (implemented & reverted):** Instrumented real `<think>` traces across 6 unit-tested Python algorithmic problems (`lru_ttl`, `expr_eval`, `lex_topo`, `interval_set`, `rle_codec`, `cron_next`, `-n 4096`). Found that `top1 - logit(</think>)` stays `13–24` throughout reasoning until the single closing newline (0 early termination-lag triggers), and cutting `<think>` on post-draft re-check transitions (`"Wait"`, `"Let"`, `"Edge"` after completed code fences + `ema_margin >= 2.5`) cut tokens `-42.4%` (`17,343 → 9,990`) and time `-43.1%` (`185.6 → 105.6 s`) **but regressed unit-test pass rate `4/6 → 3/6`** (`rle_codec` broke because interrupting `"Edge"` skipped an actual edge-case fix). Reverted cleanly; existing `--think-loop-guard`, `thinking.budget_tokens`, and gentle `--steer-vec` cover intentional caps.
25. **Phase 41 — `MoE-Spec` Tree Expert Budgeting (implemented & reverted):** Added a 1-TG `moe_spec_budget` kernel capping unique active experts per layer on draft slots `b=1..B-1` (protecting root `b=0`'s exact top-8 experts) and renormalizing surviving draft router weights. Measured `DDTree` (`B=4/8`) telemetry on `UD-Q4_K_XL` + `DFlash2-Agent`: tree siblings already share heavy expert overlap, averaging only **`25.13` unique experts/layer (greedy)** and **`27.90` (`temp=0.6`)** out of `256`. Pruning even `4–12` draft expert slots shifted draft verification logits enough to hurt acceptance and break greedy parity (`39–57` diff lines): greedy `118.6` → `115.8` (`K=32`) / `120.5` (`K=24`, 46 diff lines) / `110.0` (`K=16`, `-7.3%`); `temp=0.6` thinking dropped monotonically **`111.9` (`3.81 tok/step`) → `106.1` (`K=24`, `-5.2%`) → `83.5` (`K=16`, `-25.4%`, `2.38 tok/step`)**. Reverted cleanly.
26. **Phase 43 — Chunkwise WY Parallel GDN Prefill (`C=32`, FP32 `simdgroup_float8x8`, implemented & reverted):** Implemented 2-stage `gdn_wy_prep` + `gdn_wy_scan` kernels solving `T=(I+A)^{-1}` per 32-token chunk and scanning with `simdgroup_float8x8` MMA. On Apple M3 Max, `B=128` GDN conv+l2+rec regressed **`5.59 → 9.30 ms` (`+66%` slower)** and `pp512` dropped **`1010.8 → 984.7 tok/s` (`-2.6%`)**: M3 Max has no FP32 tensor speedup over ALU FMAs, while WY adds ~3× FLOPs, `270 MB` of intermediate `W/U/M` traffic across 30 layers, and `24 KB` TG SRAM that halves occupancy (`128` vs `256` TGs). The existing zero-TG-SRAM register-tiled `gdn_recurrent_prefill` is already only `5.59 ms` (`4.5%` of `B=128` prefill). Reverted cleanly.
27. **Phase 44 — `Saguaro` CPU P-Core Overlapped `DFlash2` (micro-benchmarked & skipped):** Built a 12-P-core ARM64 NEON (`vdotq_s32`) benchmark matching `DFlash2-Agent`'s `523 MB` sweep (`413 MB` trunk + `110 MB` 65K LM head). Measured **`5.06 ms` solo (`108.4 GB/s`)** and **`4.68 ms` under GPU load (`117.2 GB/s`)**, while unified-RAM contention slowed live `UD-Q4_K_XL` GPU decode by **`1.44 ms/step` (`124.6 → 119.7 tok/s`, `-3.9%` continuous; `~0.45 ms/step` at 30% duty)** and doubled cold prefill (`11.3 → 22.7 s`). Because `DFlash2` cross-attends to the target trunk's 5-layer hidden taps (`buf_taps`) produced only after verify finishes, overlapping on CPU forces both outcome prediction (`~15–25%` top-1 hit rate → `<= 0.66 ms/step` ceiling) and stale hidden taps — leaving `< 0.2 ms/step` net headroom before stale-tap acceptance loss. Skipped cleanly.
28. **Phase 45 — Hybrid `DFlash2` + Native `blk.40` `MTP` Adaptive Fallback (benchmarked & skipped):** Compared `Q4_K` `DFlash2-Agent` (`BASTION DDTree`) vs native `blk.40` (`MTP=3`) across 5 domains (`UD-Q4_K_XL` `k8v4`, `-n 320`, `--no-eco`): English prose (`87.2` vs `87.8 tok/s`, `2.22` vs `2.01 tok/step`), Spanish science (`96.5` vs `79.6 tok/s`, `+21.2%`), math proof (`116.3` vs `83.3 tok/s`, `+39.6%`), creative fiction (`78.3` vs `77.1 tok/s`, `+1.6%`), and C++ code (`119.6` vs `82.6 tok/s`, `+44.8%`). With `Q4_K` DFlash2 matching `blk.40` draft latency (`2.64` vs `2.61 ms`) and `BASTION DDTree` auto-tightening to wide `B=4` trees on OOD text, `DFlash2` already wins or ties every domain — adding an online `blk.40` fallback has no upside. Skipped cleanly.
29. **Phase 49 — Continuous Micro-Batching `B=2..4` Concurrent Server Decode (evaluated & skipped):** Benchmarked live `qwen4 serve` concurrency (`UD-Q4_K_XL` `k8v4`, `BASTION DDTree`): `N=1` `90.8–132.5 tok/s` (`2.20 s`), `N=2` `104.0 tok/s` aggregate (`per-req 1.72 / 3.85 s`), `N=4` `103.4 tok/s` aggregate (`1.59 / 3.60 / 5.45 / 7.74 s`). Because single-request `BASTION DDTree` + `SAM` already saturate `B=4/8` GPU utilization, non-speculative `B=2` micro-batching (`~17 ms` uncorrelated → `~118 tok/s` aggregate) gains only `~+13%` aggregate while doubling Request-1 latency (`3.4 s` vs `1.7 s`) and disabling `531 tok/s` SAM edits; `B=4` (`~169 tok/s` aggregate) drops per-stream speed to `42 tok/s`, adds `+240 MB` GDN state + `4×` KV VRAM (`+9.4 GB` at 256K), and requires per-slot indirection across 27 hot GDN/QSA/PLE Metal kernels. Not worth the complexity or RAM tax for a single-user local MacBook server. Skipped cleanly.
30. **Phase 53 (part) — `BM=32` `gemm_hc_down_q8` for `B > 64` HC Down-Projection (implemented & reverted):** Switching `B > 64` HC down from zero-barrier `BM=8` K-split (`p_hc_down_sg8_q8`) to `BM=32` (`p_hc_down_q8`) regressed `B=128` HC mix+combine from `17.62 → 19.54 ms` (`+1.92 ms`). Reverted; `BM=8` K-split stays resident in M3 Max's 48 MB SLC.
31. **Phase 58 (part) — Per-Turn `--auto-effort` Forced `</think>` Truncation (implemented & reverted):** Truncating `</think>` at `1,536` tokens on routine `role == "tool"` turns regressed live OpenCode `1a_tomli_bug` from `PASS/PASS (252.7 s, 4.71 Wh)` to `FAIL/FAIL (360.0 s timeout, 6.47 Wh)` because Qwen4 sets `Reasoning effort` at token 1 of the system header and mid-thought cutoffs interrupted code-reading analysis after `read_file`. Reverted cleanly in favor of session-level `#low` / `#medium` OpenCode variants.

---

## 4. Active Feature Inventory (Current Shipped Engine)

| Component | Source Files | LOC | What It Does |
|---|---|---:|---|
| GGUF v3 `mmap` loader | [src/gguf.h](src/gguf.h), [src/gguf.cpp](src/gguf.cpp) | 583 | Zero-copy `MAP_SHARED` tensor indexing, split GGUF discovery, LoRA parsing |
| Exact Qwen4 BPE tokenizer | [src/tokenizer.h](src/tokenizer.h), [src/tokenizer.cpp](src/tokenizer.cpp) | 757 | 7-branch Unicode pre-tokenizer (`100%` exact vs `llama-tokenize`), zero-copy `token_bytes`, `is_han_token` mask, ChatML + XML tool formatting, KV-preserving thinking toggle |
| NVMe Engram store | [src/engram.h](src/engram.h), [src/engram.cpp](src/engram.cpp) | 436 | `F_NOCACHE` 11.52 GB stream, **8-way exact-LRU** 19 MB cache, tree-parent n-grams, native `__fp16`, always-on E-core `QOS_CLASS_UTILITY` |
| Metal compute kernels | [src/kernels.metal](src/kernels.metal) | 8,672 | Runtime-compiled shaders: 2-row/SIMD matvecs, vectorized `gemm_sg*`/`gemm_sg8`/`gemm_sg16` + aligned-word `Q8_0` (`char2`) + row-indexed `--vocab-prune` `Q6_K` LM head, hoisted/K-split HC, fused HC/SwiGLU/GDN, deferred-tape FP32 replay & IA-DeltaNet GDN, affine GDN stitch + DriftGuard, pipelined block-softmax & shared-KV `split-8` QSA, Delta-RoPE shifts, `f16`/`q8`/`k8v4`/WHT-`q4`/`nvfp4`/PolarQuant `q3`/Lloyd-Max `k3v2` & `q2` KV, parallel 4-pass 8-bit radix QSA Top-K, FP16-MMA `IQ4_XS`/`Q4_K`/`Q5_K`/`Q6_K` (`half4`) CSR+grouped MoE, `F16`/`Q8_0`/`F32`/`BF16` LoRA, `Q4_K`/`Q8_0` `DFlash2` + `matmul_q6_k_indexed`, parallel argmax + margin |
| Inference engine + grammar | [src/engine.h](src/engine.h), [src/engine.mm](src/engine.mm), [src/grammar.h](src/grammar.h) | 8,290 | Native Metal 4 explicit compute backend + Metal 3 fallback, 8-thread async `MADV_WILLNEED` pre-faulting, Layer-39 prefill tail pruning, deferred GDN state tape + lazy FP32 replay (`-198 MB` VRAM), grow-on-use 1M KV, inline async Layer-0 Engram overlap, `Q4_K`/`Q8_0` `DFlash2-Agent` + `BASTION DDTree` (`B=4/7/8`) + RFC-8259 JSON/schema grammar pruning + `BlockV`, active-vocab LM-head pruning, `IA-DeltaNet` preconditioning, MTP=3 + `SAM-Decoding` wide PLD, multi-session & LoRA-isolated QSA KV + unlinked-fd NVMe spill (`--ckpt-spill-dir`) + NVMe v2 `.q4ck` checkpoints, multi-span affine `--stitch-cache` + DriftGuard, `warm_tokens()`, direct GGUF + PEFT `.safetensors` (`F32`/`F16`/`BF16`) hot-swap LoRAs, `ThermalPacer` (`auto`/`on`/`low`/`off`), `ThinkLoopGuard`, opt-in 8 KB steering |
| HTTP server (OpenAI + Anthropic) | [src/server.h](src/server.h), [src/server.cpp](src/server.cpp) | 2,292 | Zero-dep POSIX HTTP/1.1, non-blocking control plane, OpenAI `/v1/chat/completions`, `/v1/responses`, `/v1/warm`, Anthropic `/v1/messages` & `/count_tokens`, `response_format` `json_object`/`json_schema`, `reasoning_effort` (`low`/`medium`/`high`/`xhigh`) caps, `/tokenize`, `/detokenize`, per-request `+lora:scale` routing, `launchd` socket activation, loopback `Host` guard, live XML→JSON tool streaming |
| CLI & config | [src/cli_config.h](src/cli_config.h), [src/cli_config.cpp](src/cli_config.cpp), [src/json.h](src/json.h), [src/main.mm](src/main.mm) | 2,642 | `qwen4` CLI (`serve`, `warm`, `run`, `bench`, `verify`, `profile`, `test-cache`, `calibrate-steer`, `lora`, `context`, `config`, `daemon`, `status`, `schema`), default `serve` think guards + default NVMe spill (`~/.cache/qwen4/spill`, `--no-ckpt-spill`), `--think-max-tokens`, PEFT `.safetensors` LoRA (`opencode` built-in), `--vocab-prune`, `--ia-deltanet`, `--kv-cache q3|k3v2|q2`, `--stitch-cache`, `--eco=low`, `--json-mode`, `--idle-exit`, `--dflash` |

---

## 5. Standing vs Frontier Cloud Lab Models (Dec 2026)

- **Decode speed:** `70–115 tok/s` (peak `123 tok/s`) **beats typical frontier flagship APIs** (Claude Opus / GPT-5+ / Gemini Pro at `45–80 tok/s`) and runs at roughly half the speed of cloud Flash/Haiku tiers (`120–220+ tok/s`).
- **Cold prompt ingestion (TTFT):** `~25 s` on a fresh 17K OpenCode prompt (`665–1,034 tok/s`) vs `1–4 s` in the cloud; turns 2–N drop to `<0.4 s` via `96.6%` prefix checkpoint reuse.
- **Intelligence:** Matches upper-mid / fast cloud tiers on scoped bugs, features, and unit tests (`86.9%` BF16 / `~80–85%` `IQ4_XS` GPQA Diamond, `3/3` clean OpenCode passes on `jmespath.py`). Trails frontier flagships on thinking token efficiency (unless using `--lora bugfix` or `--steer-vec`) and huge 20-file architectural refactors.
- **Cost & privacy:** `$0/token`, 100% offline, ~`4.5%` laptop battery for 3 real coding tasks, and quiet `42 W` sustained operation via `--eco`.

---

## 6. Live OpenCode 4-Project Evaluation (Phase 50, Dec 2026)

Full benchmark table, SMC power telemetry, parallelization analysis, `harness-hub/Qwen4-35B-A3B-opencode-adapted` LoRA A/B, and tracked engine bug backlog live in [LIVE_EVAL_REPORT.md](LIVE_EVAL_REPORT.md):
- **4 real OSS repos (`hukkin/tomli` Python, `unjs/ufo` TypeScript, `tidwall/gjson` Go, `dtolnay/semver` Rust):** **`4/4` (`100%`) planted bugs fixed & verified** (`111–205 s`, `2.02–3.72 Wh`, `73.0–144.9 tok/s`, `89.8–94.9%` cache hit); **`2/4` new features** solved on base Qwen4 and **`4/4` (`8/8 = 100%` total!)** with `qwen4-35b-a3b+opencode` LoRA at `temp=1.0` (`@unique` +86 LOC, `extract_keys` +29 LOC via `#medium`; `1a_tomli_bug` dropped to `110.9 s` / `2.02 Wh` via `#low`).
- **2-way parallel OpenCode (`3a` + `4a`):** Phase 50 exposed `BUG-1` (`0.0%` cache hit, `0/2` timeout). Phase 51's per-checkpoint QSA KV snapshots + default `serve` think guards recovered it to **`92.2%` cache hit (`558,608 / 605,716` tok)** and **`2/2 PASS/PASS`** (`20,320` gen tok, `3,614 MB` RSS, `7.13 Wh`).
- **Eco mode (`--eco=on` vs `--no-eco`):** Cut sustained SMC power **`-46.1%` (`77.5 → 41.8 W`, peak `92.0 → 52.8 W`)** at `30.5 tok/s` (`~2.4 h` continuous on 100 Wh battery).
