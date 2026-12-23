# Contributing to `qwen4-metal`

Contributions, bug fixes, kernel improvements, and test reports on other Apple Silicon chips (M1, M2, M4, M5) are welcome.

---

## Non-Negotiable Invariants

1. **Zero external dependencies:** The binary links only `-framework Metal -framework Foundation`. Do not add third-party libraries, CMake/Cargo/Python build requirements, or vendored dependencies.
2. **Zero-copy weights:** Model weights and LoRA adapters are `mmap`ed (`MAP_SHARED`) and passed directly to Metal (`newBufferWithBytesNoCopy:`). Code that duplicates weight bytes into private RSS is a regression.
3. **Runtime-compiled shaders:** [`src/kernels.metal`](src/kernels.metal) compiles at runtime via `newLibraryWithSource:` with `MTLMathModeSafe`. Shader edits take effect on the next run without rebuilding C++. Keep Metal 3 fallback working alongside Metal 4.
4. **No large binary assets in Git:** Never commit `.gguf`, `.safetensors`, or model/LoRA weights. Add download recipes to [`justfile`](justfile) instead.

---

## Build Workflow

Requires macOS on Apple Silicon, Xcode Command Line Tools (`clang++`), and [`just`](https://github.com/casey/just):

```bash
just          # Parallel incremental build (-std=c++17 -O3 -mcpu=native)
just clean    # Remove build/ and ./qwen4-metal
```

Compile with zero warnings (`-Wall -Wextra -Wno-unused-parameter`).

---

## Mandatory Verification Gates

Run these checks before opening a pull request that touches engine, kernel, or tokenizer code.

### 1. 24/24 Exact Greedy Parity (Both Quantizations)

```bash
just verify           # UD-Q4_K_XL -> first token "Paris", logit 17.0957
just verify iq4_xs    # UD-IQ4_XS  -> first token "Paris", logit 17.1052
```

Compare the full 24-token continuation, not only the first token.

### 2. Multi-Batch & Determinism Checks

The five-token prompt skips `B=7..8` GEMMs, CSR split paths, and `B>32` Hyper-Connection projections. When touching shaders or dispatch thresholds, compare `--raw-ids` at **7, 8, 33, 64, and 128 tokens** against a saved baseline binary (with its matching `--kernels` file):

```bash
./qwen4-metal verify \
  -m models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --kv-cache f16 --no-eco --no-dflash -n 24 \
  --raw-ids "$(seq 512 17 1583 | paste -sd, -)"
```

Run the 64-token check twice in fresh processes and verify all 10 printed logits and the full continuation match with zero drift. Multi-tile expert tails (`1..4` rows) use different arithmetic from full tiles, so row assignment must stay deterministic.

### 3. Prefix Cache Parity

```bash
just test-cache
```

Output must report `EXACT MATCH` across multi-turn, branched, and async Engram prefill paths.

### 4. Clean Benchmarking Rules

- Always run GPU benchmarks **serially** on an idle machine with `--no-eco`.
- Compare against a saved baseline binary using its own `--kernels` file (shader edits affect old binaries unless `--kernels` is pinned).
- Record exact model, KV cache format, flags, hardware, and `just bench` / `just profile` numbers in your PR description (and in [ENGINEERING_LOG.md](ENGINEERING_LOG.md) for performance work).

---

## Hardware Test Reports

`qwen4-metal` is developed and verified on an **Apple M3 Max (40-core GPU, 64 GB)**. Reports from M1, M2, M4, or M5 Macs are especially valuable. Please include:

- Chip, GPU core count, unified memory, and macOS version
- Output of `just verify` (or `just verify iq4_xs`)
- Output of `just bench` and `just profile` (with `--no-eco`)
