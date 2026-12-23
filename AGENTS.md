# qwen4-metal

Zero-dependency C++/Objective-C++ Metal inference engine for `Qwen4-35B-A3B`
on Apple Silicon. Full usage, benchmarks, and the `src/` file map live in
`README.md` — read it before changing engine behavior.

## Build

```sh
just        # clang++ -std=c++17 -O3 -mcpu=native, links Metal + Foundation only
just clean
```

Metal shaders (`src/kernels.metal`) compile at runtime via
`newLibraryWithSource:` — there is no offline shader step and no `xcrun metal`
dependency. Shader changes take effect on the next binary run, not on rebuild.

## Verify

After any engine, kernel, or tokenizer change, run the parity check — it must
stay 24/24 exact against the recorded greedy output:

```sh
./qwen4-metal verify -m models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf --kv-cache f16 --no-eco --no-dflash -n 24 -p "The capital of France is"
```

Repeat with `UD-Q4_K_XL`. The first `Paris` logits are `17.1052` and
`17.0957`, respectively. Compare the entire continuation. The five-token
prompt misses the `B=7..8` GEMMs, CSR split and `B>32` HC projection.
For those paths, compare `--raw-ids` at 7, 8, 33 and 128 tokens against a
saved binary with its own `--kernels` file.

Repeat the 64-token case across fresh processes. A useful fixture is
`--raw-ids "$(seq 512 17 1583 | paste -sd, -)"`. Check both the ten printed logits
and continuation. The last 1–4 rows of a multi-tile expert use different
arithmetic from its full tiles, so their assignment must stay deterministic.

Other gates: `bench` (throughput), `test-cache` (look for `EXACT MATCH`),
`profile` (per-stage timing). Run GPU benchmarks serially with `--no-eco`.
See README for flags.

## Conventions

- **Zero dependencies**: the only allowed frameworks are Metal and Foundation.
  No third-party libraries, no vendored code — GGUF parsing, BPE, JSON, and
  HTTP are all hand-rolled in `src/`. Keep it that way.
- **Zero-copy weights**: model files are `mmap`ed, never copied into private
  memory. New code paths that duplicate weight bytes into RSS are regressions.
- `models/` holds ~32 GB of GGUF splits and `*.gguf` files at the repo root are
  LoRA adapters — treat them as read-only inputs.
- The `qwen4` CLI is symlinked at `~/.local/bin/qwen4`; user settings live in
  `~/.config/qwen4/config.json`. Don't edit user config from repo code paths
  without being asked.
