#pragma once

#include "engram.h"
#include "gguf.h"
#include "tokenizer.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace qwen4 {

enum class EcoMode { Auto, On, Low, Off };
enum class KVCacheType { F16, Q8, Q4, K8V4, NVFP4, Q3, K3V2, Q2 };

struct EngineConfig {
    std::string model_path;
    std::string engram_path;      // optional; auto-detected from -00002-of-00002.gguf if empty
    std::string lora_path;        // optional single LoRA adapter.gguf
    std::vector<std::string> lora_paths; // optional stacked GGUF LoRAs (overrides lora_path if non-empty)
    std::vector<float> lora_scales;      // optional per-adapter scale multipliers (defaults to 1.0f)
    std::string kernels_path;     // path to kernels.metal
    uint32_t max_seq = 32768;     // KV cache capacity (32K = ~650 MB FP16 across 10 QSA layers)
    uint32_t max_batch = 128;     // prefill chunk size (simdgroup_matrix + CSR MoE)
    size_t engram_cache_mb = 32;  // bounded RAM cache for NVMe-streamed Engram
    uint32_t max_checkpoints = 6; // multi-turn prefix state checkpoints (~33 MB FP16 each)
    std::string checkpoint_dir;   // optional NVMe directory for cross-restart prefix checkpoint persistence
    bool enable_mtp = true;
    KVCacheType kv_cache = KVCacheType::F16; // F16 (512 B/head), Q8 (272 B/head), Q4 (160 B/head)
                                           // K8V4 = 272 B/head Q8 K + 160 B/head WHT-Q4 V
                                           // NVFP4 = 160 B/head, unrotated E2M1 with FP16 scales per 16 values (Qwen4 QAT-native)
    EcoMode eco = EcoMode::Auto;  // Auto: dynamic thermal + LPM GPU pacing; On: quiet mode (~35-42 W); Off: unthrottled
    bool adaptive_temp = true;     // Drop temp toward 0 on low-entropy tokens (boosts MTP + syntax accuracy when temp > 0)
    std::string steer_vec_path;    // Optional 8 KB activation-steering vector (2048 f32) applied inside <think>
    float steer_alpha = 0.0f;
    uint32_t steer_start_layer = 18;
    uint32_t steer_end_layer = 26;
    uint32_t qsa_budget = 0;       // 0 = model default (2048); >0 overrides QSA sparse top-k token budget
    uint32_t qsa_think_budget = 0; // >0 shrinks QSA sparse top-k budget only while inside <think>
    std::string dflash_dir;        // optional DFlash2 safetensors directory (zero-copy mmap block-diffusion drafter)
    bool think_loop_guard = false;
    uint32_t think_budget_reserve = 0;     // 0 = disabled; close </think> at or below this remaining budget
    uint32_t think_max_tokens = 0;         // 0 = unlimited; hard per-turn cap on tokens inside <think>
    uint32_t think_loop_min_tokens = 1024; // minimum think tokens before checking for repeats
    uint32_t think_loop_repeat_12gram = 3; // close </think> when a 12-gram reaches this count in the window
    uint32_t think_loop_window = 512;      // sliding window in think tokens
    bool think_loop_phrase_close = true; // allow a phrase to finish before the loop guard closes </think>
    bool stitch_cache = false;           // opt-in HYPIC non-prefix edited-file QSA KV + Delta-RoPE state stitching
    bool vocab_prune = false;            // Phase 52: opt-in Latin/code active-vocab target LM-head pruning (auto-disabled on non-Latin prompts)
    float ia_deltanet_lambda = 0.0f;     // Phase 55: >0 enables opt-in IA-DeltaNet diagonal past-key preconditioning (arXiv:2611.34985)
    std::string ckpt_spill_dir;          // Phase 57: optional NVMe spill directory for evicted checkpoint QSA KV banks
};

struct SamplingParams {
    float temp = 0.0f;            // 0 = greedy
    float top_p = 0.95f;
    int top_k = 20;
    int max_tokens = 512;
    int mtp_draft = 3;            // 0 = disable MTP speculation, 1..5 = draft tokens/step
    bool ignore_eos = false;
    size_t pinned_boundary = 0;   // optional pinned checkpoint boundary (system + tools)
    // Optional prefill progress/cancel callback (done_tokens, total_to_prefill); return false to abort.
    std::function<bool(size_t, size_t)> on_prefill;
    float min_p = 0.0f;           // 0 = disabled; keep tokens with p >= min_p * p_top1
    float think_temp = -1.0f;     // < 0 = inherit temp; >= 0 overrides temp inside <think>
    float han_damp = 1.0f;        // 1 = disabled; < 1 scales Han token logits
    bool damp_han_skip_prompt = true; // skip Han damping if the user prompt contains Han tokens
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    std::vector<int32_t> prediction_tokens; // OpenAI Predicted Outputs draft hint (read-only for SAM lookup)
    std::vector<size_t> cache_breakpoints;  // Client-declared cache_control message-end boundary indices
    int think_budget_tokens = 0;            // >0 caps thinking tokens and forces </think>
    bool has_lora_overrides = false;        // true => apply lora_overrides for this request only (empty = mute all)
    std::vector<std::pair<std::string, float>> lora_overrides; // (resolved_path, scale) pairs
    bool json_mode = false;                 // Phase 50: RFC-8259 constrained JSON object decoding (+ DDTree pruning)
    std::vector<std::string> json_allowed_keys; // optional top-level key whitelist for strict json_schema
};

struct GenMetrics {
    int prompt_tokens = 0;
    int cached_prefix_tokens = 0;
    bool checkpoint_hit = false;
    bool aborted = false;
    int generated_tokens = 0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int mtp_steps = 0;
    int mtp_drafted = 0;
    int mtp_accepted = 0;
    double rss_mb = 0.0;
    double metal_mb = 0.0;
    EngramStats engram;
};

class Qwen4Engine {
public:
    Qwen4Engine();
    ~Qwen4Engine();
    Qwen4Engine(const Qwen4Engine&) = delete;
    Qwen4Engine& operator=(const Qwen4Engine&) = delete;

    bool init(const EngineConfig& cfg);
    // Attach an additional zero-copy GGUF LoRA adapter at runtime (deduplicated by path).
    bool attach_lora(const std::string& path, float default_scale = 0.0f);
    void reset();
    void clear_checkpoints();
    bool keep_weights_resident(bool active);

    // Evaluates a sequence of tokens and returns the next greedy token id (or -1 if aborted via on_chunk).
    // If out_logits != nullptr, copies the last token's vocab logits (size vocab_size).
    int32_t eval_tokens(const int32_t* tokens, int n_tokens, float* out_logits = nullptr,
                        const std::function<bool(int)>& on_chunk = nullptr);

    // Extracts mean hidden state (buf_mixed, [2048]) at layer_idx across the last `tail_tokens` of `tokens`.
    bool probe_layer_mean(const std::vector<int32_t>& tokens, uint32_t layer_idx,
                          int tail_tokens, std::vector<float>& out_mean);

    // Prints per-component GPU millisecond breakdown for B=1 decode and B=64 prefill.
    void profile_components();

    // Full generation loop with prefix reuse and optional MTP speculative decoding.
    std::vector<int32_t> generate(const std::vector<int32_t>& prompt,
                                  const SamplingParams& sp,
                                  const std::function<bool(int32_t, const std::string&)>& on_token,
                                  GenMetrics* metrics = nullptr);

    // Fast (<1 ms) read-only estimate of reusable cached prefix tokens (live + RAM + disk checkpoints).
    size_t estimate_cached_prefix(const std::vector<int32_t>& prompt) const;

    // Prefill tokens into live KV and save a TurnBoundary checkpoint without generating output tokens.
    bool warm_tokens(const std::vector<int32_t>& prompt, GenMetrics* metrics = nullptr);
    bool stitch_cache_enabled() const { return cfg_.stitch_cache; }

    const Tokenizer& tokenizer() const { return tokenizer_; }
    const Qwen4HParams& hparams() const { return gguf_.hparams; }
    bool has_mtp() const { return has_mtp_; }
    bool has_dflash() const { return has_dflash_; }
    bool has_lora() const { return has_lora_; }
    bool has_engram() const { return engram_.is_open(); }

    static double current_rss_mb();
    double current_metal_mb() const;

private:
    struct Impl;
    Impl* impl_ = nullptr;

    EngineConfig cfg_;
    GGUFFile gguf_;
    std::vector<std::unique_ptr<GGUFFile>> lora_ggufs_;
    EngramStore engram_;
    Tokenizer tokenizer_;

    std::vector<int32_t> history_;
    std::vector<int32_t> kv_tokens_;
    uint32_t cur_pos_ = 0;
    uint32_t mtp_pos_ = 0;
    bool has_mtp_ = false;
    bool has_dflash_ = false;
    bool has_lora_ = false;
    float lora_scale_ = 0.0f;
};

} // namespace qwen4
