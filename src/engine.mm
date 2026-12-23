#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine.h"
#include "grammar.h"
#include "json.h"

#include <algorithm>
#include <array>
#include <cassert>
#ifdef __aarch64__
#include <arm_neon.h>
#endif
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <dirent.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <fstream>
#include <mach/mach.h>
#include <optional>
#include <random>
#include <sstream>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <unordered_map>
#include <unordered_set>
#include <unistd.h>

namespace qwen4 {

namespace {

struct MatMulParams { uint32_t K, N, B; float scale; };
struct EmbedParams  { uint32_t n_embd, hc, qtype; };
struct MTPFuseParams { uint32_t n_embd, hc, qtype; float eps; };
struct RMSParams    { uint32_t dim, n_rows; float eps; uint32_t weight_stride; };
struct PLEParams    { uint32_t n_embd, hc, B, kern, dil; float eps; uint32_t save_snaps; uint32_t tree_parents; };
struct GDNParams    { uint32_t B, conv_dim, n_k_heads, n_v_heads, head_dim; float eps; uint32_t save_snaps; int32_t restore_slot; uint32_t tree_parents; uint32_t tape_write; uint32_t replay_count; uint32_t replay_path; };
struct DeltaRopeParams {
    uint32_t n_items;
    uint32_t n_head_kv;
    uint32_t head_dim;
    uint32_t rope_dim;
    int32_t  delta_pos;
    float    rope_theta;
};

struct QSAParams    {
    uint32_t B, pos0, n_head, n_head_kv, head_dim, rope_dim, max_seq;
    float rope_theta, eps, kq_scale;
    uint32_t idx_n_head, idx_head_dim, idx_budget, idx_kpool;
    uint32_t tree_depths;
    uint32_t tree_anc0;
    uint32_t tree_anc1;
};
struct MoEParams    { uint32_t K, N, n_expert, top_k, B; };
struct SteerParams  { uint32_t n_embd; float alpha; };
struct LoRAParams   { uint32_t K, N, rank, B; float scale; };
struct DFlashTapParams      { uint32_t B, n_embd, n_taps, tap_idx; };
struct DFlashConvParams     { uint32_t B, H, num_groups, side, has_res; };
struct DFlashKVParams       { uint32_t N, n_q, n_kv, head_dim, start_pos, write_head, max_ctx; float rope_theta, eps; };
struct DFlashAttnParams     { uint32_t B, n_head, n_kv, ctx_len, max_ctx; float kq_scale; };
struct DFlashTopKParams     { uint32_t S, V_main, V_tail, tail_start; float out_mul; uint32_t n_extra; };
static_assert(sizeof(DFlashTopKParams) == 24);
struct DFlashBilinearParams { uint32_t S, top_k, rank, anchor_id; };

struct TensorRef {
    id<MTLBuffer> buf = nil;
    NSUInteger off = 0;
    GGMLType type = GGMLType::F32;
    uint64_t dims[4] = {1, 1, 1, 1};
    bool valid() const { return buf != nil; }
};

struct LoRAPair {
    TensorRef a, b;
    uint32_t rank = 0;
    uint32_t adapter_idx = 0;
    float scale = 0.0f; // base alpha / rank
    bool valid() const { return a.valid() && b.valid() && rank > 0; }
};

struct LayerWeights {
    TensorRef hc_attn_norm, hc_attn_down_inject, hc_attn_down, hc_attn_inject, hc_attn_up;
    TensorRef hc_ffn_norm, hc_ffn_down_inject, hc_ffn_down, hc_ffn_inject, hc_ffn_up;

    // Linear attention (Gated DeltaNet)
    TensorRef wqkv_z, wqkv, wqkv_gate;
    TensorRef ssm_conv1d, ssm_dt, ssm_a, ssm_beta_alpha, ssm_beta, ssm_alpha, ssm_norm, ssm_out;

    // Full attention (QSA)
    TensorRef wq, wk, wv, wo, q_norm, k_norm;
    TensorRef idx_q_proj, idx_k_proj, idx_q_norm, idx_k_norm;

    // PLE (layer 1)
    TensorRef ple_key, ple_value, ple_norm_key, ple_norm_query, ple_norm_conv, ple_conv1d;

    // MoE + Shared expert
    TensorRef ffn_gate_inp, ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    TensorRef ffn_gate_inp_shexp, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    // MTP extra weights (layer 40)
    TensorRef nextn_eh_proj, nextn_enorm, nextn_hnorm;
    TensorRef nextn_hc_head_norm, nextn_hc_head_down, nextn_hc_head_up;

    // Optional per-layer stacked GGUF LoRA adapters (F16/Q8_0/F32)
    std::vector<LoRAPair> lora_qkv_z, lora_ba, lora_ssm_out;
    std::vector<LoRAPair> lora_q, lora_k, lora_v, lora_o;
    std::vector<LoRAPair> lora_shexp_g, lora_shexp_u, lora_shexp_d;
    std::vector<LoRAPair> lora_moe_down; // 3D MoE expert down LoRA [512, r, 256] + [r, 2048, 256]
    bool has_shexp_lora() const { return !lora_shexp_g.empty() || !lora_shexp_u.empty() || !lora_shexp_d.empty(); }
};

static constexpr uint32_t kMaxDraft = 6; // 1 anchor + 5 MTP proposals
static constexpr uint32_t kMaxDflashBatch = 8; // 1 anchor + 7 DFlash2 proposals
static constexpr uint32_t kDflashTailStart = 248000; // Qwen4 special-token tail [248000..248319] (320 rows)
static constexpr uint32_t kMidPldBatch = 20; // mid wide PLD batch (stride 4, uses all 5 snap slots)
static constexpr uint32_t kWidePldBatch = 32;
static constexpr uint32_t kSuperPldBatch = 64;
static constexpr uint32_t kMaxPldBatch = 128;
static constexpr uint32_t kIdxRawRing = 1024; // power-of-2 ring matching kernels.metal (& 1023u)
static constexpr uint32_t kDraftVocabBase = 65536; // FR-Spec contiguous BPE prefix (covers ASCII/code, skips 183K rare/CJK)
static constexpr uint32_t kDraftVocabMaxExtra = 4096; // dynamic extra IDs >= 65536 from prompt/specials

static uint32_t verify_snap_stride(uint32_t batch) {
    if (batch <= kMaxDflashBatch) return 1u;
    if (batch <= kMidPldBatch) return 4u;
    if (batch <= kWidePldBatch) return 8u;
    if (batch <= kSuperPldBatch) return 16u;
    return 32u;
}

struct KVCacheFormat {
    const char* tag;
    size_t k_head_bytes, v_head_bytes;
    const char* store_kernel;
    const char* attn_kernel;
    const char* attn_g2_kernel;
    const char* split_kernel;
};

static KVCacheFormat kv_cache_format(KVCacheType type) {
    switch (type) {
        case KVCacheType::Q8:
            return {"q8", 272, 272, "qsa_prep_kv_store_q8", "qsa_attn_gated_q8", "qsa_attn_gated_g2_q8", "qsa_attn_split_q8"};
        case KVCacheType::Q4:
            return {"q4", 160, 160, "qsa_prep_kv_store_q4", "qsa_attn_gated_q4", "qsa_attn_gated_g2_q4", "qsa_attn_split_q4"};
        case KVCacheType::K8V4:
            return {"k8v4", 272, 160, "qsa_prep_kv_store_k8v4", "qsa_attn_gated_k8v4", "qsa_attn_gated_g2_k8v4", "qsa_attn_split_k8v4"};
        case KVCacheType::NVFP4:
            return {"nvfp4", 160, 160, "qsa_prep_kv_store_nvfp4", "qsa_attn_gated_nvfp4", "qsa_attn_gated_g2_nvfp4", "qsa_attn_split_nvfp4"};
        case KVCacheType::Q3:
            return {"q3", 112, 112, "qsa_prep_kv_store_q3", "qsa_attn_gated_q3", "qsa_attn_gated_g2_q3", "qsa_attn_split_q3"};
        case KVCacheType::K3V2:
            return {"k3v2", 112, 80, "qsa_prep_kv_store_k3v2", "qsa_attn_gated_k3v2", "qsa_attn_gated_g2_k3v2", "qsa_attn_split_k3v2"};
        case KVCacheType::Q2:
            return {"q2", 80, 80, "qsa_prep_kv_store_q2", "qsa_attn_gated_q2", "qsa_attn_gated_g2_q2", "qsa_attn_split_q2"};
        case KVCacheType::F16:
            return {"f16", 512, 512, "qsa_prep_kv_store", "qsa_attn_gated", "qsa_attn_gated_g2", "qsa_attn_split"};
    }
    __builtin_unreachable();
}

struct ThinkLoopWindow {
    using Gram = std::array<int32_t, 12>;
    struct GramHash {
        size_t operator()(const Gram& gram) const {
            uint64_t hash = 14695981039346656037ull;
            for (int32_t token : gram) {
                hash ^= (uint32_t)token;
                hash *= 1099511628211ull;
            }
            return (size_t)hash;
        }
    };

    uint32_t limit;
    const std::vector<int32_t>* prompt_ref;
    bool prompt_indexed = false;
    std::unordered_set<uint64_t> prompt_grams;
    std::deque<int32_t> tokens;
    std::unordered_map<Gram, uint32_t, GramHash> counts;

    ThinkLoopWindow(uint32_t window, const std::vector<int32_t>& prompt)
        : limit(std::max(12u, window)), prompt_ref(&prompt) {}

    void clear() {
        tokens.clear();
        counts.clear();
    }

    bool push(int32_t token, uint32_t threshold) {
        if (tokens.size() == limit) {
            Gram oldest;
            std::copy_n(tokens.begin(), oldest.size(), oldest.begin());
            auto entry = counts.find(oldest);
            if (--entry->second == 0) counts.erase(entry);
            tokens.pop_front();
        }
        tokens.push_back(token);
        Gram newest;
        if (tokens.size() < newest.size()) return false;
        std::copy_n(tokens.end() - newest.size(), newest.size(), newest.begin());
        if (++counts[newest] < threshold) return false;
        if (!prompt_indexed) {
            Gram gram;
            for (size_t i = 0; i + gram.size() <= prompt_ref->size(); ++i) {
                std::copy_n(prompt_ref->begin() + i, gram.size(), gram.begin());
                prompt_grams.insert(GramHash{}(gram));
            }
            prompt_indexed = true;
        }
        return prompt_grams.count(GramHash{}(newest)) == 0;
    }
};

// Online Suffix Automaton (SAM-Decoding, ACL 2025 arXiv:2411.10666) + SuffixDecoding (NeurIPS 2025)
// + OpenAI Predicted Outputs & forward-cursor local edit resync (EfficientEdit, arXiv:2506.02780).
struct SamAutomaton {
    struct State {
        int32_t len = 0;
        int32_t link = -1;
        int32_t first_pos = -1;
        int32_t last_pos = -1;
        std::vector<std::pair<int32_t, int32_t>> next;

        int32_t find_edge(int32_t tok) const {
            for (const auto& kv : next) {
                if (kv.first == tok) return kv.second;
            }
            return -1;
        }
        void set_edge(int32_t tok, int32_t dst) {
            for (auto& kv : next) {
                if (kv.first == tok) { kv.second = dst; return; }
            }
            next.push_back({tok, dst});
        }
    };

    std::vector<State> st;
    std::vector<int32_t> tokens;
    int32_t last = 0;

    SamAutomaton() { reset(); }

    void reset() {
        st.clear();
        st.reserve(4096);
        st.push_back(State{0, -1, -1, -1, {}});
        tokens.clear();
        last = 0;
    }

    void extend(int32_t tok) {
        const int32_t pos = (int32_t)tokens.size();
        tokens.push_back(tok);
        const int32_t cur = (int32_t)st.size();
        st.push_back(State{st[last].len + 1, 0, pos, pos, {}});
        int32_t p = last;
        while (p != -1 && st[p].find_edge(tok) < 0) {
            st[p].set_edge(tok, cur);
            p = st[p].link;
        }
        if (p != -1) {
            const int32_t q = st[p].find_edge(tok);
            if (st[p].len + 1 == st[q].len) {
                st[cur].link = q;
            } else {
                const int32_t clone = (int32_t)st.size();
                st.push_back(st[q]);
                st[clone].len = st[p].len + 1;
                while (p != -1 && st[p].find_edge(tok) == q) {
                    st[p].set_edge(tok, clone);
                    p = st[p].link;
                }
                st[q].link = st[cur].link = clone;
            }
        }
        // Propagate last_pos up a bounded number of suffix links so recent matches stay fresh.
        for (int32_t u = st[cur].link, hops = 0; u > 0 && hops < 16; u = st[u].link, ++hops) {
            st[u].last_pos = pos;
        }
        last = cur;
    }

    // Walks up to 64 suffix tokens from root (<200 ns); returns exact longest match length & end index.
    bool match(const int32_t* tail, int tail_len, int32_t& out_pos, int32_t& out_len) const {
        if (tokens.size() < 4u || tail_len <= 0) return false;
        int32_t v = 0, l = 0;
        for (int i = 0; i < tail_len; ++i) {
            const int32_t c = tail[i];
            while (v > 0 && st[v].find_edge(c) < 0) {
                v = st[v].link;
                l = st[v].len;
            }
            const int32_t nxt = st[v].find_edge(c);
            if (nxt >= 0) { v = nxt; ++l; }
            else { v = 0; l = 0; }
        }
        if (l < 3 || v <= 0) return false;
        const int32_t n = (int32_t)tokens.size();
        int32_t pos = st[v].last_pos;
        if (pos < 0 || pos + 2 >= n) pos = st[v].first_pos;
        if (pos < 0 || pos + 2 >= n) return false;
        out_pos = pos;
        out_len = l;
        return true;
    }
};

struct PldIndex {
    static constexpr size_t kMaxGlobalTokens = 65536u;
    SamAutomaton live_sam;
    SamAutomaton global_sam;
    SamAutomaton pred_sam;
    int32_t live_cursor = -1;
    int32_t pred_cursor = -1;
    int32_t last_source = 0; // 0=none, 1=pred, 2=live, 3=global
    int32_t last_match_end = -1;

    void clear() {
        live_sam.reset();
        live_cursor = -1;
        last_source = 0;
        last_match_end = -1;
    }

    void set_prediction(const std::vector<int32_t>& pred_toks) {
        pred_sam.reset();
        pred_cursor = -1;
        if (pred_toks.size() >= 4u) {
            pred_sam.st.reserve(pred_toks.size() * 2 + 16);
            pred_sam.tokens.reserve(pred_toks.size());
            for (int32_t t : pred_toks) pred_sam.extend(t);
            pred_cursor = 0;
        }
    }

    void ingest_global(const int32_t* toks, size_t n) {
        if (n < 8u) return;
        if (global_sam.tokens.size() + n > kMaxGlobalTokens) global_sam.reset();
        const size_t cap = std::min(n, kMaxGlobalTokens);
        const size_t start = n - cap;
        for (size_t i = start; i < n; ++i) global_sam.extend(toks[i]);
    }

    void note_commit(int accepted) {
        if (accepted >= 2 && last_match_end >= 0) {
            if (last_source == 1) pred_cursor = last_match_end + accepted;
            else if (last_source == 2) live_cursor = last_match_end + accepted;
        }
    }

    void sync(const std::vector<int32_t>& hist) {
        const size_t cur = live_sam.tokens.size();
        if (hist.size() < cur || (cur > 0 && hist[0] != live_sam.tokens[0]) ||
            (cur > 4 && hist[cur - 1] != live_sam.tokens[cur - 1])) {
            live_sam.reset();
            live_cursor = -1;
        }
        const size_t start = live_sam.tokens.size();
        if (hist.size() > start) {
            if (live_sam.st.capacity() < hist.size() * 2 + 16) {
                live_sam.st.reserve(hist.size() * 2 + 16);
                live_sam.tokens.reserve(hist.size());
            }
            for (size_t i = start; i < hist.size(); ++i) live_sam.extend(hist[i]);
        }
    }

    static int width_from_match(int match_len, int max_draft, bool conservative) {
        int w = 0;
        if (match_len >= 16) w = 127;
        else if (match_len >= 10) w = 63;
        else if (match_len >= 7) w = 31;
        else if (match_len >= 5) w = 19;
        else if (match_len >= 4) w = 3;
        if (conservative && w > 19) w = std::max(19, w / 2);
        return std::min(max_draft, w);
    }

    // Local forward-cursor 3-token resync after edit hunks (EfficientEdit).
    static int forward_resync(const std::vector<int32_t>& src, int32_t cursor,
                              int32_t t0, int32_t t1, int32_t t2, int max_draft,
                              int32_t* out_draft, int32_t& out_end) {
        if (cursor < 0 || src.size() < 6u) return 0;
        const size_t lo = std::max<size_t>(2u, (size_t)cursor);
        const size_t hi = std::min<size_t>(src.size() - 2u, lo + 256u);
        for (size_t m = lo; m < hi; ++m) {
            if (src[m] == t2 && src[m - 1] == t1 && src[m - 2] == t0) {
                const int avail = (int)std::min<size_t>((size_t)std::min(max_draft, 63), src.size() - 1u - m);
                if (avail >= 2) {
                    std::copy_n(src.data() + m + 1u, avail, out_draft);
                    out_end = (int32_t)m;
                    return avail;
                }
            }
        }
        return 0;
    }

    int lookup(const std::vector<int32_t>& hist, int32_t next_tok, int max_draft,
               int32_t* out_draft, bool prefer_dflash, bool conservative) {
        last_source = 0;
        last_match_end = -1;
        const size_t n = hist.size();
        if (n < 4u || max_draft < 2) return 0;
        sync(hist);

        int32_t tail[65];
        const int prev_n = (int)std::min<size_t>(n, 64u);
        std::copy_n(hist.data() + n - (size_t)prev_n, prev_n, tail);
        tail[prev_n] = next_tok;
        const int tail_len = prev_n + 1;

        auto copy_from = [&](const std::vector<int32_t>& src, int32_t pos, int want, int src_id) -> int {
            if (want < 2 || pos < 0 || (size_t)pos + 2u >= src.size()) return 0;
            const int avail = (int)std::min<size_t>((size_t)want, src.size() - 1u - (size_t)pos);
            if (avail < 2) return 0;
            std::copy_n(src.data() + (size_t)pos + 1u, avail, out_draft);
            last_source = src_id;
            last_match_end = pos;
            return avail;
        };

        // 1. OpenAI Predicted Outputs (highest priority when supplied by client)
        if (!pred_sam.tokens.empty()) {
            int32_t pos = -1, mlen = 0;
            if (pred_sam.match(tail, tail_len, pos, mlen) && mlen >= (prefer_dflash ? 5 : 4)) {
                int w = width_from_match(mlen, max_draft, conservative);
                if (int got = copy_from(pred_sam.tokens, pos, w, 1)) return got;
            }
            if (pred_cursor >= 0 && prev_n >= 2) {
                int32_t pos_f = -1;
                int got = forward_resync(pred_sam.tokens, pred_cursor,
                                         hist[n - 2], hist[n - 1], next_tok, max_draft, out_draft, pos_f);
                if (got >= 2) { last_source = 1; last_match_end = pos_f; return got; }
            }
        }

        // 2. Live prompt + generation SAM (unbounded exact longest suffix match)
        {
            int32_t pos = -1, mlen = 0;
            const int min_live = prefer_dflash ? 6 : 4;
            if (live_sam.match(tail, tail_len, pos, mlen) && mlen >= min_live) {
                int w = width_from_match(mlen, max_draft, conservative);
                if (int got = copy_from(live_sam.tokens, pos, w, 2)) return got;
            }
            if (live_cursor >= 0 && prev_n >= 2) {
                int32_t pos_f = -1;
                int got = forward_resync(live_sam.tokens, live_cursor,
                                         hist[n - 2], hist[n - 1], next_tok, max_draft, out_draft, pos_f);
                if (got >= 2) { last_source = 2; last_match_end = pos_f; return got; }
            }
        }

        // 3. Persistent cross-request global suffix cache (high-confidence >=7 token match)
        if (!global_sam.tokens.empty()) {
            int32_t pos = -1, mlen = 0;
            if (global_sam.match(tail, tail_len, pos, mlen) && mlen >= 7) {
                int w = width_from_match(mlen, max_draft, conservative);
                if (int got = copy_from(global_sam.tokens, pos, w, 3)) return got;
            }
        }
        return 0;
    }
};

static uint32_t token_count(uint32_t id, const uint16_t* gen_counts, const int32_t* pending_toks,
                            int n_pending) {
    uint32_t count = gen_counts[id];
    for (int i = 0; i < n_pending; ++i) count += (uint32_t)pending_toks[i] == id;
    return std::min<uint32_t>(count, UINT16_MAX);
}

static float sampling_logit(const float* logits, uint32_t idx, uint32_t real_id, const Tokenizer* han_tokenizer,
                            const SamplingParams& sp, const uint16_t* gen_counts,
                            const int32_t* pending_toks, int n_pending) {
    float l = logits[idx];
    if (han_tokenizer && std::isfinite(l) && han_tokenizer->is_han_token((int32_t)real_id)) {
        l = l > 0.0f ? l * sp.han_damp : l / sp.han_damp;
    }
    if (gen_counts) {
        const uint32_t count = token_count(real_id, gen_counts, pending_toks, n_pending);
        if (count > 0) l -= sp.presence_penalty + sp.frequency_penalty * (float)count;
    }
    return l;
}

static void build_filtered_probs(const float* logits, uint32_t vocab, const SamplingParams& sp, float eff_temp,
                                  std::vector<std::pair<float, int32_t>>& cand,
                                  bool adaptive_temp, const Tokenizer* han_tokenizer,
                                  const uint16_t* gen_counts, const int32_t* pending_toks, int n_pending,
                                  const uint32_t* active_ids = nullptr) {
    cand.clear();
    int k = sp.top_k > 0 ? std::min<int>(sp.top_k, (int)vocab) : (int)vocab;
    if (k <= 64) {
        cand.reserve((size_t)k + 1);
        float thresh = -INFINITY;
        auto push_cand = [&](float v, int32_t id) {
            auto it = cand.begin();
            while (it != cand.end() && it->first >= v) ++it;
            cand.insert(it, {v, id});
            if ((int)cand.size() > k) cand.pop_back();
            if ((int)cand.size() == k) thresh = cand.back().first;
        };
        uint32_t i = 0;
#ifdef __aarch64__
        const bool can_skip = sp.presence_penalty >= 0.0f && sp.frequency_penalty >= 0.0f;
        for (; can_skip && i + 16u <= vocab; i += 16u) {
            float32x4_t a0 = vld1q_f32(logits + i + 0u);
            float32x4_t a1 = vld1q_f32(logits + i + 4u);
            float32x4_t a2 = vld1q_f32(logits + i + 8u);
            float32x4_t a3 = vld1q_f32(logits + i + 12u);
            float32x4_t mx = vmaxq_f32(vmaxq_f32(a0, a1), vmaxq_f32(a2, a3));
            if (vmaxvq_f32(mx) <= thresh) continue;
            for (uint32_t j = 0; j < 16u; ++j) {
                uint32_t rid = active_ids ? active_ids[i + j] : (i + j);
                float v = sampling_logit(logits, i + j, rid, han_tokenizer, sp, gen_counts, pending_toks, n_pending);
                if (v > thresh) push_cand(v, (int32_t)rid);
            }
        }
#endif
        for (; i < vocab; ++i) {
            uint32_t rid = active_ids ? active_ids[i] : i;
            float v = sampling_logit(logits, i, rid, han_tokenizer, sp, gen_counts, pending_toks, n_pending);
            if (v > thresh) push_cand(v, (int32_t)rid);
        }
    } else {
        cand.reserve(vocab);
        for (uint32_t i = 0; i < vocab; ++i) {
            uint32_t rid = active_ids ? active_ids[i] : i;
            cand.emplace_back(sampling_logit(logits, i, rid, han_tokenizer, sp, gen_counts, pending_toks, n_pending), (int32_t)rid);
        }
        if (k < (int)vocab) {
            std::nth_element(cand.begin(), cand.begin() + k, cand.end(),
                             [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize((size_t)k);
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    }

    float max_l = cand[0].first;
    if (adaptive_temp && eff_temp > 0.0f) {
        float sum1 = 0.0f;
        float probs1[64];
        size_t n_e = std::min<size_t>(cand.size(), 64);
        for (size_t i = 0; i < n_e; ++i) {
            probs1[i] = std::exp(cand[i].first - max_l);
            sum1 += probs1[i];
        }
        float H = 0.0f;
        if (sum1 > 0.0f) {
            for (size_t i = 0; i < n_e; ++i) {
                float p = probs1[i] / sum1;
                if (p > 1e-7f) H -= p * std::log(p);
            }
        }
        if (H < 0.35f) {
            // Confident syntax/path token: snap to greedy (maximizes MTP acceptance + prevents typos).
            int32_t top_id = cand[0].second;
            cand.clear();
            cand.push_back({1.0f, top_id});
            return;
        }
        eff_temp *= std::min(1.0f, (H - 0.35f) / 0.85f);
        if (eff_temp < 0.05f) {
            int32_t top_id = cand[0].second;
            cand.clear();
            cand.push_back({1.0f, top_id});
            return;
        }
    }

    float sum = 0.0f;
    for (auto& c : cand) {
        c.first = std::exp((c.first - max_l) / eff_temp);
        sum += c.first;
    }
    float cum = 0.0f;
    const float min_prob = sp.min_p * (cand.front().first / sum);
    size_t keep = cand.size();
    for (size_t i = 0; i < cand.size(); ++i) {
        cand[i].first /= sum;
        if (i > 0 && sp.min_p > 0.0f && cand[i].first < min_prob) { keep = i; break; }
        cum += cand[i].first;
        if (cum >= sp.top_p) { keep = i + 1; break; }
    }
    cand.resize(keep);
    float total = 0.0f;
    for (const auto& c : cand) total += c.first;
    if (total > 0.0f) {
        for (auto& c : cand) c.first /= total;
    }
}

static int32_t sample_from_probs(const std::vector<std::pair<float, int32_t>>& probs,
                                 std::mt19937& rng, int32_t exclude_id = -1) {
    float total = 0.0f;
    for (const auto& c : probs) {
        if (c.second != exclude_id) total += c.first;
    }
    if (total <= 0.0f) return probs[0].second;
    std::uniform_real_distribution<float> dist(0.0f, total);
    float r = dist(rng);
    float acc = 0.0f;
    int32_t last = probs[0].second;
    for (const auto& c : probs) {
        if (c.second == exclude_id) continue;
        last = c.second;
        acc += c.first;
        if (r <= acc) return c.second;
    }
    return last;
}

static int32_t sample_logits(const float* logits, uint32_t vocab, const SamplingParams& sp, float eff_temp,
                             std::mt19937& rng, bool adaptive_temp, const Tokenizer* han_tokenizer,
                             const uint16_t* gen_counts, const int32_t* pending_toks, int n_pending,
                             const uint32_t* active_ids = nullptr) {
    if (eff_temp <= 0.0f) {
        uint32_t rid0 = active_ids ? active_ids[0] : 0u;
        int32_t best = (int32_t)rid0;
        float best_v = sampling_logit(logits, 0, rid0, han_tokenizer, sp, gen_counts, pending_toks, n_pending);
        for (uint32_t i = 1; i < vocab; ++i) {
            uint32_t rid = active_ids ? active_ids[i] : i;
            const float l = sampling_logit(logits, i, rid, han_tokenizer, sp, gen_counts, pending_toks, n_pending);
            if (l > best_v) { best_v = l; best = (int32_t)rid; }
        }
        return best;
    }
    std::vector<std::pair<float, int32_t>> probs;
    build_filtered_probs(logits, vocab, sp, eff_temp, probs, adaptive_temp, han_tokenizer,
                         gen_counts, pending_toks, n_pending, active_ids);
    return sample_from_probs(probs, rng);
}

static bool prefix_eq(const std::vector<int32_t>& a, const std::vector<int32_t>& b, size_t n) {
    return a.size() >= n && b.size() >= n && std::equal(a.begin(), a.begin() + n, b.begin());
}

template<class Owner>
using PipeSlot = id<MTLComputePipelineState> __strong* (*)(Owner&);

template<class Owner>
struct PipeDesc {
    PipeSlot<Owner> slot;
    const char* kernel;
    GGMLType type = static_cast<GGMLType>(UINT32_MAX);
};

#define PIPE_DESC(Owner, field, ...) {+[](Owner& o) -> id<MTLComputePipelineState> __strong* { return &o.field; }, __VA_ARGS__}

} // namespace

struct Qwen4Engine::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    // Weight backing buffers (zero-copy over mmap!)
    std::vector<id<MTLBuffer>> weight_bufs;
    id<MTLResidencySet> residency = nil;
    id<MTLIOCommandQueue> io_queue = nil;
    std::vector<id<MTLBuffer>> lora_bufs;
    std::vector<std::string> lora_adapter_paths;
    std::vector<float> default_lora_scales;
    std::vector<float> active_lora_scales;
    uint64_t live_lora_sig = 0;
    uint64_t live_kv_lora_sig = 0;
    uint64_t active_lora_sig = 0;
    uint64_t default_lora_sig = 0;

    // Pipelines — B==1 specialized fast matvecs
    id<MTLComputePipelineState> p_mv_q8_0 = nil;
    id<MTLComputePipelineState> p_mv_q4_k = nil;
    id<MTLComputePipelineState> p_mv_q5_k = nil;
    id<MTLComputePipelineState> p_mv_q6_k = nil;
    id<MTLComputePipelineState> p_mv_bf16 = nil;
    id<MTLComputePipelineState> p_mv_f32  = nil;

    // Function-constant specialized pipelines for BT in {1, 2, 3, 4, 8}
    struct BTSet {
        uint32_t bt = 1;
        id<MTLComputePipelineState> mm_q8_0 = nil;
        id<MTLComputePipelineState> mm_q4_k = nil;
        id<MTLComputePipelineState> mm_q5_k = nil;
        id<MTLComputePipelineState> mm_q6_k = nil;
        id<MTLComputePipelineState> mm_iq4_xs = nil;
        id<MTLComputePipelineState> mm_bf16 = nil;
        id<MTLComputePipelineState> mm_f16 = nil;
        id<MTLComputePipelineState> mm_f32 = nil;
        id<MTLComputePipelineState> hc_down_inj_q8_0 = nil;
        id<MTLComputePipelineState> hc_up_gm_q6k = nil;
        id<MTLComputePipelineState> hc_up_gm_q8_0 = nil;
        id<MTLComputePipelineState> moe_router_gemv = nil;
        id<MTLComputePipelineState> shexp_gu_q8_0 = nil;
    };
    BTSet bt_sets[5]; // 0:BT=1, 1:BT=2, 2:BT=3, 3:BT=4, 4:BT=8

    const BTSet& bt_for(uint32_t B) const {
        if (B <= 1) return bt_sets[0];
        if (B == 2) return bt_sets[1];
        if (B == 3) return bt_sets[2];
        if (B == 4) return bt_sets[3];
        return bt_sets[4];
    }

    id<MTLComputePipelineState> p_embed_hc = nil;
    id<MTLComputePipelineState> p_rms_norm = nil;
    id<MTLComputePipelineState> p_hc_split_silu = nil;
    id<MTLComputePipelineState> p_hc_down_q8 = nil;
    id<MTLComputePipelineState> p_hc_down_sg8_q8 = nil;
    id<MTLComputePipelineState> p_hc_up_gm_sg8_q6k = nil;
    id<MTLComputePipelineState> p_hc_up_gm_sg8_q8 = nil;
    id<MTLComputePipelineState> p_hc_up_gm_sg32_q6k = nil;
    id<MTLComputePipelineState> p_hc_up_gm_sg32_q8 = nil;
    id<MTLComputePipelineState> p_silu_inplace = nil;
    id<MTLComputePipelineState> p_hc_gate_mean = nil;
    id<MTLComputePipelineState> p_hc_combine = nil;
    id<MTLComputePipelineState> p_hc_combine_rms = nil;

    id<MTLComputePipelineState> p_ple_gate_value = nil;
    id<MTLComputePipelineState> p_ple_dilated_conv_add = nil;

    id<MTLComputePipelineState> p_gdn_conv1d_silu_l2 = nil;
    id<MTLComputePipelineState> p_gdn_rec_prefill = nil;
    id<MTLComputePipelineState> p_gdn_rec_prefill_ia = nil;
    id<MTLComputePipelineState> p_gdn_tape_fold = nil;
    id<MTLComputePipelineState> p_gdn_norm_gate = nil;
    id<MTLComputePipelineState> p_gdn_accum_log_decay = nil;
    id<MTLComputePipelineState> p_gdn_drift_probe = nil;
    id<MTLComputePipelineState> p_gdn_affine_compose = nil;

    id<MTLComputePipelineState> p_sg_q8_0 = nil;
    id<MTLComputePipelineState> p_sg_q8_0_n16 = nil;
    id<MTLComputePipelineState> p_sg_q4_k = nil;
    id<MTLComputePipelineState> p_sg_q5_k = nil;
    id<MTLComputePipelineState> p_sg_q6_k = nil;
    id<MTLComputePipelineState> p_sg_f32 = nil;
    id<MTLComputePipelineState> p_sg_f32_n16 = nil;
    id<MTLComputePipelineState> p_sg_bf16 = nil;
    id<MTLComputePipelineState> p_sg16_q8_0 = nil;
    id<MTLComputePipelineState> p_sg16_q4_k = nil;
    id<MTLComputePipelineState> p_sg16_q5_k = nil;
    id<MTLComputePipelineState> p_sg16_q6_k = nil;
    id<MTLComputePipelineState> p_sg16_bf16 = nil;
    id<MTLComputePipelineState> p_sg8_q8_0 = nil;
    id<MTLComputePipelineState> p_sg8_q6_k = nil;
    id<MTLComputePipelineState> p_sg8_q4_k = nil;
    id<MTLComputePipelineState> p_sg8_silu_mul_q8_0 = nil;
    id<MTLComputePipelineState> p_sg8_silu_mul_q4_k = nil;

    id<MTLComputePipelineState> p_copy_f32_to_f16 = nil;
    id<MTLComputePipelineState> p_copy_f16_to_f32 = nil;

    id<MTLComputePipelineState> p_qsa_prep_q_gate = nil;
    id<MTLComputePipelineState> p_qsa_prep_kv_store = nil;
    id<MTLComputePipelineState> p_qsa_idx_store_raw = nil;
    id<MTLComputePipelineState> p_qsa_idx_pool_blocks = nil;
    id<MTLComputePipelineState> p_qsa_delta_rope_k_f16 = nil;
    id<MTLComputePipelineState> p_qsa_delta_rope_k_q8 = nil;
    id<MTLComputePipelineState> p_qsa_delta_rope_idx_pool = nil;
    id<MTLComputePipelineState> p_qsa_idx_prep_q = nil;
    id<MTLComputePipelineState> p_qsa_idx_score_blocks = nil;
    id<MTLComputePipelineState> p_qsa_idx_score_blocks_mma = nil;
    id<MTLComputePipelineState> p_qsa_idx_select_top = nil;
    id<MTLComputePipelineState> p_qsa_attn_gated = nil;
    id<MTLComputePipelineState> p_qsa_attn_gated_g2 = nil;
    id<MTLComputePipelineState> p_qsa_attn_split = nil;
    id<MTLComputePipelineState> p_qsa_attn_split_merge = nil;
    bool qsa_split_enabled = true;

    id<MTLComputePipelineState> p_moe_router_sel = nil;
    id<MTLComputePipelineState> p_moe_bucket = nil;
    id<MTLComputePipelineState> p_moe_gu_grp_iq4xs = nil;
    id<MTLComputePipelineState> p_moe_gu_grp_q4k = nil;
    id<MTLComputePipelineState> p_moe_gu_grp_q5k = nil;
    id<MTLComputePipelineState> p_moe_gu_grp_q6k = nil;
    id<MTLComputePipelineState> p_moe_dn_grp_q4k = nil;
    id<MTLComputePipelineState> p_moe_dn_grp_q5k = nil;
    id<MTLComputePipelineState> p_moe_dn_grp_q6k = nil;
    id<MTLComputePipelineState> p_moe_bucket_csr = nil;
    id<MTLComputePipelineState> p_moe_gu_csr_iq4xs = nil;
    id<MTLComputePipelineState> p_moe_gu_csr_q4k = nil;
    id<MTLComputePipelineState> p_moe_gu_vec_q4k = nil;
    id<MTLComputePipelineState> p_moe_gu_csr_q5k = nil;
    id<MTLComputePipelineState> p_moe_gu_vec_q5k = nil;
    id<MTLComputePipelineState> p_moe_gu_csr_q6k = nil;
    id<MTLComputePipelineState> p_moe_gu_vec_q6k = nil;
    id<MTLComputePipelineState> p_moe_dn_csr_q4k = nil;
    id<MTLComputePipelineState> p_moe_dn_csr_q5k = nil;
    id<MTLComputePipelineState> p_moe_dn_vec_q5k = nil;
    id<MTLComputePipelineState> p_moe_dn_csr_q6k = nil;
    id<MTLComputePipelineState> p_moe_dn_vec_q6k = nil;
    id<MTLComputePipelineState> p_moe_reduce_8_shexp = nil;
    id<MTLComputePipelineState> p_moe_gu_iq4xs = nil;
    id<MTLComputePipelineState> p_moe_gu_q4k = nil;
    id<MTLComputePipelineState> p_moe_gu_q5k = nil;
    id<MTLComputePipelineState> p_moe_gu_q6k = nil;
    id<MTLComputePipelineState> p_moe_down_q4k = nil;
    id<MTLComputePipelineState> p_moe_down_q5k = nil;
    id<MTLComputePipelineState> p_moe_down_q6k = nil;
    id<MTLComputePipelineState> p_silu_mul = nil;

    id<MTLComputePipelineState> p_lora_a = nil;
    id<MTLComputePipelineState> p_lora_b_add = nil;
    id<MTLComputePipelineState> p_lora_b_add_q8_0 = nil;
    id<MTLComputePipelineState> p_lora_b_add_f32 = nil;
    id<MTLComputePipelineState> p_lora_b_add_bf16 = nil;
    id<MTLComputePipelineState> p_lora_moe_a_f16 = nil;
    id<MTLComputePipelineState> p_lora_moe_b_add_f16 = nil;
    id<MTLComputePipelineState> p_mtp_fuse_embed_norms = nil;
    id<MTLComputePipelineState> p_argmax_vocab_part = nil;
    id<MTLComputePipelineState> p_argmax_vocab_final = nil;
    id<MTLComputePipelineState> p_argmax_vocab_final_mapped = nil;
    id<MTLComputePipelineState> p_mv_q6_k_idx = nil;
    id<MTLComputePipelineState> p_mv_q6_k_rowidx = nil;
    id<MTLComputePipelineState> p_mm_q6_k_rowidx[5] = {nil, nil, nil, nil, nil};
    id<MTLComputePipelineState> p_sg8_q6_k_rowidx = nil;
    id<MTLComputePipelineState> p_sg_q6_k_rowidx = nil;
    std::vector<uint32_t> active_vocab_ids;
    std::vector<uint8_t> active_vocab_mask;
    id<MTLBuffer> buf_active_vocab_ids = nil;
    bool active_vocab_prune_req = false;
    id<MTLComputePipelineState> p_argmax_draft_part = nil;
    id<MTLComputePipelineState> p_argmax_draft_final = nil;
    id<MTLComputePipelineState> p_add_steer_vec = nil;
    id<MTLBuffer> buf_steer_vec = nil;
    id<MTLBuffer> buf_probe_mixed = nil;
    float steer_alpha = 0.0f;
    uint32_t steer_start_layer = 18;
    uint32_t steer_end_layer = 26;
    bool steer_active = false;
    bool in_think_now = false;
    EcoMode eco_mode = EcoMode::Auto;
    uint32_t qsa_budget = 0;
    uint32_t qsa_think_budget = 0;
    int probe_layer = -1;

    // Model weights
    TensorRef tok_embd, output_w;
    TensorRef hc_head_norm, hc_head_down, hc_head_up;
    std::vector<LayerWeights> layers;

    // Max LoRA rank loaded (determines buf_lora_tmp width)
    uint32_t max_lora_rank = 64;
    std::vector<LoRAPair> lora_output; // optional stacked LM head output.weight LoRAs (e.g., multilingual-fix)

    id<MTLBuffer> buf_gdn_cum_log_decay = nil; // [n_lin * 32] f32 shared (only when --stitch-cache)
    id<MTLBuffer> buf_gdn_gamma = nil;         // [n_lin * 32] f32 shared
    id<MTLBuffer> buf_gdn_drift = nil;         // [n_lin * 32] float2 shared
    bool track_gdn_decay = false;
    struct GdnStitchAnchor {
        size_t pos = 0;
        uint64_t lora_sig = 0;
        std::vector<id<MTLBuffer>> gdn_ssm;  // n_lin x FP16 [32, 128, 128]
        std::vector<id<MTLBuffer>> gdn_conv; // n_lin x FP32 [3, 8192]
        id<MTLBuffer> ple_conv = nil;
        std::vector<float> cum_log_decay;    // n_lin * 32
    };
    static constexpr size_t kMaxGdnStitchAnchors = 16;
    std::vector<GdnStitchAnchor> gdn_stitch_anchors;
    size_t gdn_stitch_anchor_next = 0;
    size_t gdn_stitch_last_pos = 0;

    void capture_gdn_stitch_anchor(size_t pos) {
        if (!buf_gdn_cum_log_decay || gdn_ssm_states.empty()) return;
        const size_t n_lin = gdn_ssm_states.size();
        if (gdn_stitch_anchors.size() < kMaxGdnStitchAnchors) {
            gdn_stitch_anchors.emplace_back();
            gdn_stitch_anchor_next = gdn_stitch_anchors.size() - 1;
        }
        GdnStitchAnchor& a = gdn_stitch_anchors[gdn_stitch_anchor_next];
        gdn_stitch_anchor_next = (gdn_stitch_anchor_next + 1) % kMaxGdnStitchAnchors;
        if (a.gdn_ssm.empty()) {
            a.gdn_ssm.resize(n_lin);
            a.gdn_conv.resize(n_lin);
            for (size_t i = 0; i < n_lin; ++i) {
                a.gdn_ssm[i] = alloc_private(CkptLayout::ssm_f16_bytes);
                a.gdn_conv[i] = alloc_private(ckpt_layout.conv_bytes);
            }
            a.ple_conv = alloc_private(ckpt_layout.ple_bytes);
            a.cum_log_decay.resize(n_lin * 32u, 0.0f);
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
            const uint32_t ssm_elems = 32u * 128u * 128u;
            [cenc setComputePipelineState:p_copy_f32_to_f16];
            for (size_t i = 0; i < n_lin; ++i) {
                [cenc setBuffer:gdn_ssm_states[i] offset:0 atIndex:0];
                [cenc setBuffer:a.gdn_ssm[i] offset:0 atIndex:1];
                [cenc setBytes:&ssm_elems length:sizeof(uint32_t) atIndex:2];
                [cenc dispatchThreadgroups:MTLSizeMake((ssm_elems / 4u + 255u) / 256u, 1, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
            [cenc endEncoding];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (size_t i = 0; i < n_lin; ++i) {
                [blit copyFromBuffer:gdn_conv_states[i] sourceOffset:0 toBuffer:a.gdn_conv[i] destinationOffset:0 size:ckpt_layout.conv_bytes];
            }
            if (ple_conv_state && a.ple_conv) {
                [blit copyFromBuffer:ple_conv_state sourceOffset:0 toBuffer:a.ple_conv destinationOffset:0 size:ckpt_layout.ple_bytes];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        a.pos = pos;
        a.lora_sig = active_lora_sig;
        std::memcpy(a.cum_log_decay.data(), [buf_gdn_cum_log_decay contents], n_lin * 32u * sizeof(float));
        gdn_stitch_last_pos = pos;
    }

    bool compose_gdn_span_with_driftguard(const GdnStitchAnchor& a0, const GdnStitchAnchor& a1,
                                          float drift_thresh, float& out_rel_drift, uint32_t& out_active_heads) {
        const size_t n_lin = gdn_ssm_states.size();
        if (!buf_gdn_gamma || !buf_gdn_drift || a0.gdn_ssm.size() != n_lin || a1.gdn_ssm.size() != n_lin) return false;
        float* gp = (float*)[buf_gdn_gamma contents];
        out_active_heads = 0;
        for (size_t i = 0; i < n_lin * 32u; ++i) {
            float dlog = a1.cum_log_decay[i] - a0.cum_log_decay[i];
            float g = (dlog > -20.0f && dlog <= 0.01f) ? std::exp(dlog) : 0.0f;
            if (g < 1e-3f) g = 0.0f;
            else ++out_active_heads;
            gp[i] = g;
        }
        // Step 1: Fail-Closed DriftGuard probe (read-only on live gdn_ssm_states).
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
            [cenc setComputePipelineState:p_gdn_drift_probe];
            for (size_t i = 0; i < n_lin; ++i) {
                [cenc setBuffer:gdn_ssm_states[i] offset:0 atIndex:0];
                [cenc setBuffer:a0.gdn_ssm[i] offset:0 atIndex:1];
                [cenc setBuffer:a1.gdn_ssm[i] offset:0 atIndex:2];
                [cenc setBuffer:buf_gdn_gamma offset:(NSUInteger)(i * 32u * sizeof(float)) atIndex:3];
                [cenc setBuffer:buf_gdn_drift offset:(NSUInteger)(i * 32u * 2u * sizeof(float)) atIndex:4];
                [cenc dispatchThreadgroups:MTLSizeMake(32, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [cenc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const float* dp = (const float*)[buf_gdn_drift contents];
        double tot_num = 0.0, tot_den = 0.0;
        for (size_t i = 0; i < n_lin * 32u; ++i) {
            tot_num += (double)dp[i * 2u];
            tot_den += (double)dp[i * 2u + 1u];
        }
        out_rel_drift = (float)std::sqrt(tot_num / (tot_den + 1e-6));
        if (!std::isfinite(out_rel_drift) || out_rel_drift > drift_thresh) return false;

        // Step 2: Apply decay-sparse affine composition + restore a1 conv states.
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
            [cenc setComputePipelineState:p_gdn_affine_compose];
            for (size_t i = 0; i < n_lin; ++i) {
                [cenc setBuffer:gdn_ssm_states[i] offset:0 atIndex:0];
                [cenc setBuffer:a0.gdn_ssm[i] offset:0 atIndex:1];
                [cenc setBuffer:a1.gdn_ssm[i] offset:0 atIndex:2];
                [cenc setBuffer:buf_gdn_gamma offset:(NSUInteger)(i * 32u * sizeof(float)) atIndex:3];
                [cenc dispatchThreadgroups:MTLSizeMake(32, 32, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
            [cenc endEncoding];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            for (size_t i = 0; i < n_lin; ++i) {
                [blit copyFromBuffer:a1.gdn_conv[i] sourceOffset:0 toBuffer:gdn_conv_states[i] destinationOffset:0 size:ckpt_layout.conv_bytes];
            }
            if (ple_conv_state && a1.ple_conv) {
                [blit copyFromBuffer:a1.ple_conv sourceOffset:0 toBuffer:ple_conv_state destinationOffset:0 size:ckpt_layout.ple_bytes];
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        std::memcpy([buf_gdn_cum_log_decay contents], a1.cum_log_decay.data(), n_lin * 32u * sizeof(float));
        return true;
    }

    // Persistent states
    // 30 linear layers: conv_state [3, 8192] f32, ssm_state [32, 128, 128] f32
    std::vector<int> layer_to_lin; // -1 if full attn
    std::vector<int> layer_to_qsa; // -1 if linear attn
    std::vector<id<MTLBuffer>> gdn_conv_states;
    std::vector<id<MTLBuffer>> gdn_ssm_states;
    std::vector<id<MTLBuffer>> gdn_ia_diag;
    float ia_deltanet_lambda = 0.0f;
    // MTP rollback snapshots (size kMaxDraft each)
    std::vector<id<MTLBuffer>> gdn_conv_snaps;
    std::vector<id<MTLBuffer>> gdn_ssm_snaps; // lazily allocated only for B > 8 SAM verify or --ia-deltanet
    // Phase 60: Ping-pong deferred GDN state tape for B<=8 verify (2 x 30 x 194 KB = 11.6 MB vs 210 MB FP16 snaps).
    static constexpr uint32_t kMaxGdnTape = 8u;
    static constexpr size_t kGdnTapeBytes = 49664ull * sizeof(float);
    std::vector<id<MTLBuffer>> gdn_tape[2];
    uint32_t gdn_tape_ping = 0u;
    struct PendingGdnTape {
        bool active = false;
        uint32_t replay_count = 0u;
        uint32_t replay_path = 0u;
    } pending_gdn_tape;

    void ensure_gdn_ssm_snaps() {
        if (!gdn_ssm_snaps.empty() && gdn_ssm_snaps[0] != nil) return;
        const size_t n_snaps = kMaxDflashBatch - 1u;
        for (size_t i = 0; i < gdn_ssm_snaps.size(); ++i) {
            if (!gdn_ssm_snaps[i]) gdn_ssm_snaps[i] = alloc_private(n_snaps * CkptLayout::ssm_f16_bytes);
        }
    }

    // PLE dilated conv state [9, 8192] f32 + snapshots
    id<MTLBuffer> ple_conv_state = nil;
    id<MTLBuffer> ple_conv_snaps = nil;

    // Multi-turn prefix state checkpoints, allocated on first use.
    // Nonempty roles are ordered from highest to lowest priority.
    enum class CkptRole { Empty, PinnedHeader, ChainBase, PostDecode, TurnBoundary, CoarsePrefill };
    struct PrefixCheckpoint {
        std::vector<int32_t> tokens;
        uint64_t lora_sig = 0;
        CkptRole role = CkptRole::Empty;
        bool is_pinned() const { return role == CkptRole::PinnedHeader; }
        uint64_t last_used = 0;
        std::vector<id<MTLBuffer>> gdn_conv;     // 30 x [3, 8192] f32 (2.81 MB)
        std::vector<id<MTLBuffer>> gdn_ssm;      // 30 x [32, 128, 128] f32 (60.0 MB)
        id<MTLBuffer> ple_conv = nil;            // [9, 8192] f32 (0.28 MB)
        id<MTLBuffer> h_trunk = nil;             // [4, 2048] f32 (32 KB)
        id<MTLBuffer> idx_raw_tail = nil;        // n_qsa x [4, 128] f16 (11 KB)
        std::vector<id<MTLBuffer>> df_ring_k;    // optional DFlash2 5-layer ring K (5.2 MB)
        std::vector<id<MTLBuffer>> df_ring_v;    // optional DFlash2 5-layer ring V (5.2 MB)
        uint32_t df_seq_pos = 0, df_ctx_len = 0, df_write_head = 0;
        // Phase 51 (BUG-1): self-contained per-checkpoint QSA KV + indexer pool snapshots for multi-agent / side-query isolation.
        std::vector<id<MTLBuffer>> qsa_kv_k;
        std::vector<id<MTLBuffer>> qsa_kv_v;
        std::vector<id<MTLBuffer>> qsa_idx_pool;
        size_t qsa_kv_tokens = 0;
        size_t qsa_kv_bytes = 0;
        // Phase 57: unlinked-on-open NVMe spill fd when QSA KV snapshot is evicted from GPU RAM budget.
        int qsa_spill_fd = -1;
        size_t qsa_spill_tokens = 0;
        size_t qsa_spill_bytes = 0;
    };
    struct CkptLayout {
        static constexpr uint32_t ssm_elems = 32u * 128u * 128u;
        static constexpr size_t ssm_bytes = ssm_elems * sizeof(float);
        static constexpr size_t ssm_f16_bytes = ssm_elems * sizeof(uint16_t);
        static constexpr size_t idx_pool_row_bytes = 136u; // 128 B INT8 + 4 half scales (per 32-elem SIMD group)
        size_t ple_bytes, h_bytes, conv_bytes, idx_row_bytes, k_token_bytes, v_token_bytes, df_ring_bytes;

        size_t idx_tail_bytes() const { return 4 * idx_row_bytes; }
        size_t tail_ring_offset(size_t n_tokens) const {
            return ((n_tokens & ~3u) & (kIdxRawRing - 1u)) * idx_row_bytes;
        }
        struct DiskBytes { size_t k, v, pool, stage; };
        DiskBytes disk_bytes(size_t n_tokens) const {
            const size_t k = n_tokens * k_token_bytes;
            const size_t v = n_tokens * v_token_bytes;
            const size_t pool = (n_tokens >> 2) * idx_pool_row_bytes;
            return {k, v, pool, std::max({ple_bytes, h_bytes, conv_bytes, ssm_f16_bytes,
                                         k, v, pool, idx_tail_bytes(), size_t{4096}})};
        }
    };
    CkptLayout ckpt_layout{};
    std::vector<PrefixCheckpoint> checkpoints;
    uint64_t ckpt_clock = 0;
    size_t ckpt_kv_budget_bytes = 1536ull * 1024ull * 1024ull; // 1.5 GB cap across RAM checkpoint QSA KV snapshots
    std::string ckpt_spill_dir;
    uint64_t qsa_spill_seq = 0;

    struct StLoraMap {
        int fd = -1;
        uint8_t* mapped = nullptr;
        size_t len = 0;
    };
    std::vector<StLoraMap> lora_st_maps;

    // NVMe persistent prefix checkpoints (optional, enabled via --checkpoint-dir)
    struct DiskCkptEntry {
        std::string path;
        uint32_t n_tokens = 0;
        uint64_t token_hash = 0;
        timespec mtime{};
    };
    struct DiskCkptHeader {
        uint32_t magic;
        uint32_t version;
        uint32_t kv_type;
        uint32_t n_tokens;
        uint32_t n_lin;
        uint32_t n_qsa_trunk;
        uint32_t k_head_bytes;
        uint32_t v_head_bytes;
        uint32_t n_pools;
        uint64_t token_hash;
        uint64_t model_sig;
        uint64_t reserved[2];
    };
    static constexpr uint32_t kDiskCkptMagic = 0x4B433451u; // "Q4CK"
    static constexpr uint32_t kDiskCkptVersion = 3u; // v3: INT8 136 B/pool idx_pool_k
    std::string checkpoint_dir;
    uint64_t model_sig = 0;
    size_t kv_k_head_bytes_cfg = 0;
    size_t kv_v_head_bytes_cfg = 0;
    KVCacheType kv_cache = KVCacheType::F16;
    int mtp_qsa_idx_cfg = -1;
    uint32_t kv_cap = 0;
    uint32_t kv_written_hi = 0;
    uint32_t kv_max_seq_cfg = 0;
    uint32_t kv_max_batch_cfg = 0;
    std::vector<DiskCkptEntry> disk_ckpts;

    // QSA layers: KV cache and FP16 indexer raw/pooled keys
    std::vector<id<MTLBuffer>> kv_k;
    std::vector<id<MTLBuffer>> kv_v;
    std::vector<id<MTLBuffer>> idx_raw_k;
    std::vector<id<MTLBuffer>> idx_pool_k;

    // Scratch buffers (sized for max_batch)
    id<MTLBuffer> buf_tokens = nil;       // [max_batch] i32
    id<MTLBuffer> buf_res_hc = nil;       // [max_batch, 4, 2048] f32
    id<MTLBuffer> buf_h_trunk = nil;      // [kMaxDraft, 4, 2048] f32 (saved trunk residuals for MTP)
    id<MTLBuffer> buf_h_mtp = nil;        // [4, 2048] f32 (MTP rolling hidden state)
    id<MTLBuffer> buf_xn = nil;           // [max_batch, 8192] f32
    id<MTLBuffer> buf_lo_inj = nil;       // [max_batch, 260] f32
    id<MTLBuffer> buf_lo = nil;           // [max_batch, 256] f32
    id<MTLBuffer> buf_inj = nil;          // [max_batch, 4] f32
    id<MTLBuffer> buf_hc_gate = nil;      // [max_batch, 8192] f32
    id<MTLBuffer> buf_mixed = nil;        // [max_batch, 2048] f32
    id<MTLBuffer> buf_block_out = nil;    // [max_batch, 2048] f32

    // PLE scratch (double-buffered for async Engram prefill overlap, always on E-cores)
    id<MTLBuffer> buf_ple_emb[2] = {nil, nil}; // 2 x [max_batch, 2048] f32
    dispatch_queue_t engram_q = dispatch_queue_create(
        "qwen4.engram",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_UTILITY, 0));
    dispatch_queue_t engram_verify_q = dispatch_queue_create(
        "qwen4.engram.verify",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
    dispatch_group_t engram_verify_grp = dispatch_group_create();
    PldIndex pld;

    struct ThermalPacer {
        double heat = 0.0;          // virtual heatsink load in [0, 1]
        double smooth_ratio = 0.0;  // smoothed sleep/work ratio
        std::chrono::steady_clock::time_point last_t{};
        bool has_last = false;
        int last_band = 0;

        static const char* startup_label(EcoMode mode) {
            if (mode == EcoMode::On)  return "on(quiet)";
            if (mode == EcoMode::Low) return "low(25%-duty)";
            if (mode == EcoMode::Off) return "off";
            NSProcessInfo* pi = [NSProcessInfo processInfo];
            NSProcessInfoThermalState ts = [pi thermalState];
            if (ts >= NSProcessInfoThermalStateCritical) return "auto(critical)";
            if (ts >= NSProcessInfoThermalStateSerious)  return "auto(serious)";
            if (ts >= NSProcessInfoThermalStateFair)     return "auto(fair)";
            if ([pi isLowPowerModeEnabled])              return "auto(low-power)";
            return "auto";
        }

        void pace(EcoMode mode, std::chrono::steady_clock::time_point t_work_start, bool can_sleep) {
            auto now = std::chrono::steady_clock::now();
            if (mode == EcoMode::Off) {
                smooth_ratio = 0.0;
                last_t = now;
                has_last = true;
                return;
            }
            double work_s = std::max(0.0, std::chrono::duration<double>(now - t_work_start).count());
            // Cap single-call GPU credit at 1s so cold Metal shader JIT / page-in is not counted as GPU heat.
            double active_s = std::min(work_s, 1.0);
            double idle_s = has_last
                ? std::max(0.0, std::chrono::duration<double>(t_work_start - last_t).count())
                : 0.0;
            last_t = now; // recorded before sleep so pacing sleep counts toward cooling
            has_last = true;

            if (idle_s > 0.0) heat *= std::exp(-idle_s / 30.0);
            if (active_s > 0.0) heat = 1.0 - (1.0 - heat) * std::exp(-active_s / 45.0);
            heat = std::clamp(heat, 0.0, 1.0);

            NSProcessInfo* pi = [NSProcessInfo processInfo];
            NSProcessInfoThermalState ts = [pi thermalState];
            bool lpm = [pi isLowPowerModeEnabled];

            double target = 0.0;
            int band = 0;
            const char* state_name = "nominal";

            if (mode == EcoMode::Low) {
                if (ts >= NSProcessInfoThermalStateCritical)      { target = 3.60; band = 4; state_name = "low+critical"; }
                else if (ts >= NSProcessInfoThermalStateSerious)  { target = 3.20; band = 3; state_name = "low+serious"; }
                else                                              { target = 3.00; band = 2; state_name = "low"; }
            } else if (mode == EcoMode::On) {
                if (ts >= NSProcessInfoThermalStateCritical)      { target = 2.60; band = 4; state_name = "quiet+critical"; }
                else if (ts >= NSProcessInfoThermalStateSerious)  { target = 2.10; band = 3; state_name = "quiet+serious"; }
                else                                              { target = 1.80; band = 2; state_name = "quiet"; }
            } else {
                double base = 0.0;
                if (ts >= NSProcessInfoThermalStateCritical)      { base = 2.50; band = 4; state_name = "critical"; }
                else if (ts >= NSProcessInfoThermalStateSerious)  { base = 1.50; band = 3; state_name = "serious"; }
                else if (ts >= NSProcessInfoThermalStateFair)     { base = 0.65; band = 2; state_name = "fair"; }

                if (lpm) {
                    // On Low Power Mode while Nominal, let macOS hardware voltage/clock scaling handle battery efficiency.
                    if (ts >= NSProcessInfoThermalStateFair) {
                        target = base + 0.35;
                    } else {
                        target = 0.0;
                        band = 5;
                        state_name = "low-power";
                    }
                } else {
                    double load_ramp = (heat > 0.35) ? std::min(0.65, (heat - 0.35) * 1.5) : 0.0;
                    target = std::max(base, load_ramp);
                    if (band == 0 && load_ramp > 0.05) {
                        band = 1;
                        state_name = "warm";
                    }
                }
            }

            double dt = std::max(work_s + idle_s, 0.05);
            double alpha = (mode == EcoMode::On || mode == EcoMode::Low) ? 1.0 : (1.0 - std::exp(-dt / 3.0));
            smooth_ratio += alpha * (target - smooth_ratio);
            if (target == 0.0 && smooth_ratio < 0.02) smooth_ratio = 0.0;

            if (mode == EcoMode::Auto && band != last_band) {
                last_band = band;
                double duty = 100.0 / (1.0 + smooth_ratio);
                fprintf(stderr, "[eco] state=%s heat=%.0f%% pace=%.2fx (duty ~%.0f%%)\n",
                        state_name, heat * 100.0, smooth_ratio, duty);
            }

            if (can_sleep && smooth_ratio > 0.0 && active_s > 0.0) {
                int64_t sleep_us = std::min<int64_t>((int64_t)(active_s * 1e6 * smooth_ratio), 1000000);
                if (sleep_us >= 500) usleep((useconds_t)sleep_us);
            }
        }
    };
    ThermalPacer pacer;
    id<MTLBuffer> buf_ple_key = nil;      // [max_batch, 8192] f32
    id<MTLBuffer> buf_ple_key_n = nil;    // [max_batch, 8192] f32
    id<MTLBuffer> buf_ple_query_n = nil;  // [max_batch, 8192] f32
    id<MTLBuffer> buf_ple_val = nil;      // [max_batch, 2048] f32
    id<MTLBuffer> buf_ple_gated = nil;    // [max_batch, 8192] f32
    id<MTLBuffer> buf_ple_norm = nil;     // [max_batch, 8192] f32

    // GDN scratch
    id<MTLBuffer> buf_qkvz = nil;         // [max_batch, 12288] f32
    id<MTLBuffer> buf_conv_out = nil;     // [max_batch, 8192] f32
    id<MTLBuffer> buf_ba = nil;           // [max_batch, 64] f32
    id<MTLBuffer> buf_gdn_out = nil;      // [max_batch, 4096] f32

    // QSA scratch
    id<MTLBuffer> buf_q_full = nil;       // [max_batch, 8192] f32
    id<MTLBuffer> buf_q_rot = nil;        // [max_batch, 4096] f32
    id<MTLBuffer> buf_q_gate = nil;       // [max_batch, 4096] f32
    id<MTLBuffer> buf_k_cur = nil;        // [max_batch, 512] f32
    id<MTLBuffer> buf_v_cur = nil;        // [max_batch, 512] f32
    id<MTLBuffer> buf_attn_out = nil;     // [max_batch, 4096] f32
    id<MTLBuffer> buf_idx_k_raw = nil;    // [max_batch, 128] f32
    id<MTLBuffer> buf_idx_q_raw = nil;    // [max_batch, 512] f32
    id<MTLBuffer> buf_idx_q_rot = nil;    // [max_batch, 512] f32
    id<MTLBuffer> buf_idx_scores = nil;   // [max_batch, max_seq / 4] f32
    id<MTLBuffer> buf_qsa_split_out = nil; // [16, 4, 256] f32 (64 KB)
    id<MTLBuffer> buf_qsa_split_ml = nil;  // [16, 4] float2 (512 B)
    id<MTLBuffer> buf_idx_top = nil;      // [max_batch, 512] u32

    // MoE scratch
    id<MTLBuffer> buf_router_logits = nil; // [max_batch, 256] f32
    id<MTLBuffer> buf_top_ids = nil;       // [max_batch, 8] u32
    id<MTLBuffer> buf_top_w = nil;         // [max_batch, 8] f32
    id<MTLBuffer> buf_moe_h = nil;         // [max_batch, 8, 512] f32
    id<MTLBuffer> buf_moe_tiles = nil;     // [max_batch * 8] MoETile (24 B each)
    id<MTLBuffer> buf_moe_sorted_bk = nil; // [max_batch * 8] u32
    id<MTLBuffer> buf_moe_csr_tiles = nil; // [256 + max_batch * 8] MoETileCSR (12 B each)
    id<MTLBuffer> buf_indirect_gu = nil;   // MTLDispatchThreadgroupsIndirectArguments
    id<MTLBuffer> buf_indirect_dn = nil;   // MTLDispatchThreadgroupsIndirectArguments
    id<MTLBuffer> buf_moe_dn_part = nil;   // [max_batch * 8, 2048] f32
    id<MTLBuffer> buf_shexp_g = nil;       // [max_batch, 512] f32
    id<MTLBuffer> buf_shexp_u = nil;       // [max_batch, 512] f32
    id<MTLBuffer> buf_shexp_out = nil;     // [max_batch, 2048] f32
    id<MTLBuffer> buf_shexp_gate = nil;    // [max_batch] f32

    // LoRA + MTP + Logits scratch
    id<MTLBuffer> buf_lora_tmp = nil;      // [max_batch, max_lora_rank] f32
    id<MTLBuffer> buf_lora_moe_tmp = nil;  // [max_batch * 8, max_lora_rank] f32
    id<MTLBuffer> buf_mtp_tok = nil;       // [kMaxDraft] i32 (chained draft tokens)
    id<MTLBuffer> buf_mtp_margin = nil;    // [kMaxDraft] f32 (draft top1-top2 logit margins)
    id<MTLBuffer> buf_mtp_eh = nil;       // [4, 4096] f32
    id<MTLBuffer> buf_logits = nil;       // [kMaxPldBatch, vocab_size] f32
    id<MTLBuffer> buf_argmax = nil;       // [kMaxPldBatch] i32
    id<MTLBuffer> buf_vocab_margin = nil; // [kMaxPldBatch] f32 (target top1-top2 margin)
    id<MTLBuffer> buf_argmax_val = nil;   // partial argmax values (private)
    id<MTLBuffer> buf_argmax_val2 = nil;  // partial runner-up values for draft margin (private)
    id<MTLBuffer> buf_argmax_idx = nil;   // partial argmax indices (private)
    id<MTLBuffer> buf_draft_extra_ids = nil; // [kDraftVocabMaxExtra] u32 (FR-Spec extra IDs >= kDraftVocabBase)

    // Optional native zero-copy DFlash2 block-diffusion speculative drafter
    struct DFlashLayerWeights {
        TensorRef input_ln, post_attn_ln;
        TensorRef attn_conv_base, attn_conv_proj;
        TensorRef mlp_conv_base, mlp_conv_proj;
        TensorRef wq, wk, wv, wo, q_norm, k_norm;
        TensorRef w_gate, w_up, w_down;
    };
    template<class Owner>
    struct DFlashTensorDesc {
        TensorRef Owner::*member;
        const char* name;
        uint32_t K = 0, N = 0;
    };
    struct TreeVerifySpec {
        bool active = false;
        int32_t parents[kMaxDflashBatch] = {-1, 0, 1, 2, 3, 4, 5, 6};
        uint32_t depths[kMaxDflashBatch] = {0, 1, 2, 3, 4, 5, 6, 7};
        uint32_t packed_parents = 0;
        uint32_t packed_depths = 0;
        uint32_t anc0 = 0;
        uint32_t anc1 = 0;

        void pack(uint32_t B) {
            bool is_linear = true;
            for (uint32_t b = 0; b < B; ++b) {
                if (parents[b] != (int32_t)b - 1) { is_linear = false; break; }
            }
            if (is_linear || B <= 1u) {
                active = false;
                packed_parents = packed_depths = anc0 = anc1 = 0u;
                return;
            }
            active = true;
            packed_parents = 0u;
            packed_depths = 0u;
            anc0 = 0u;
            anc1 = 0u;
            for (uint32_t b = 0; b < B; ++b) {
                uint32_t p_enc = (uint32_t)(parents[b] + 1);
                packed_parents |= (p_enc & 0xFu) << (b * 4u);
                packed_depths  |= (depths[b] & 0xFu) << (b * 4u);
                uint32_t mask = 0u;
                for (int cur = (int)b; cur >= 0; cur = parents[cur]) mask |= (1u << (uint32_t)cur);
                if (b < 4u) anc0 |= (mask & 0xFFu) << (b * 8u);
                else        anc1 |= (mask & 0xFFu) << ((b - 4u) * 8u);
            }
        }
    };

    struct PendingTreeCommit {
        bool active = false;
        uint32_t prev_pos0 = 0;
        uint32_t win_len = 0;
        uint32_t win_path[kMaxDflashBatch] = {};
        bool need_compact = false;
    };
    PendingTreeCommit pending_tree;

    struct DFlashDraftResult {
        int32_t tokens[kMaxDflashBatch];
        uint32_t cand_ids[kMaxDflashBatch - 1][16];
        float q_rows[kMaxDflashBatch - 1][16];
        float node_q[kMaxDflashBatch];
        float expected_acc = 0.0f;
        int n_draft = 0;
        TreeVerifySpec tree;
    };
    struct DFlashState {
        bool active = false;
        int fd = -1;
        uint8_t* mapped = nullptr;
        size_t mapped_len = 0;
        id<MTLBuffer> weight_buf = nil;
        int fd2 = -1;
        uint8_t* mapped2 = nullptr;
        size_t mapped_len2 = 0;
        id<MTLBuffer> weight_buf2 = nil;

        uint32_t hidden_size = 2048;
        uint32_t num_layers = 5;
        uint32_t intermediate_size = 6144;
        uint32_t n_head = 16;
        uint32_t n_head_kv = 2;
        uint32_t head_dim = 128;
        uint32_t sliding_window = 2048;
        uint32_t max_ctx = 2040;
        uint32_t block_size = 8;
        uint32_t mask_token_id = 248077;
        uint32_t conv_group_size = 16;
        uint32_t num_groups = 128;
        uint32_t selector_rank = 256;
        uint32_t selector_top_k = 16;
        float rope_theta = 10000000.0f;
        float rms_eps = 1e-6f;
        float output_multiplier = 1.0f;
        std::vector<uint32_t> target_layer_ids;
        int layer_tap_idx[64];

        TensorRef fc, hidden_norm, norm;
        TensorRef sel_hidden_proj, sel_pred_cb, sel_succ_cb;
        std::vector<DFlashLayerWeights> layers;

        id<MTLComputePipelineState> p_capture_tap = nil;
        id<MTLComputePipelineState> p_rms_norm_bf16 = nil;
        id<MTLComputePipelineState> p_grouped_conv = nil;
        id<MTLComputePipelineState> p_ctx_kv_store = nil;
        id<MTLComputePipelineState> p_block_qkv_prep = nil;
        id<MTLComputePipelineState> p_ring_attn = nil;
        id<MTLComputePipelineState> p_topk16_part = nil;
        id<MTLComputePipelineState> p_topk16_final = nil;
        id<MTLComputePipelineState> p_bilinear_pair = nil;
        id<MTLComputePipelineState> p_q6_k_indexed = nil;

        id<MTLBuffer> buf_taps = nil;        // [max_batch, n_taps, H] f32
        std::vector<id<MTLBuffer>> ring_k;   // num_layers x [n_head_kv, max_ctx, 128] f16
        std::vector<id<MTLBuffer>> ring_v;   // num_layers x [n_head_kv, max_ctx, 128] f16
        uint32_t ring_seq_pos = 0;
        uint32_t ring_ctx_len = 0;
        uint32_t ring_write_head = 0;

        id<MTLBuffer> buf_ctx_proj = nil;    // [max_batch, H] f32
        id<MTLBuffer> buf_ctx_h = nil;       // [max_batch, H] f32
        id<MTLBuffer> buf_ctx_k = nil;
        id<MTLBuffer> buf_ctx_v = nil;

        id<MTLBuffer> buf_toks = nil;        // [8] i32 (shared)
        id<MTLBuffer> buf_h = nil;           // [8, H] f32
        id<MTLBuffer> buf_x = nil;           // [8, H] f32
        id<MTLBuffer> buf_cx = nil;          // [8, H] f32
        id<MTLBuffer> buf_conv_proj = nil;   // [8, 4 * num_groups] f32
        id<MTLBuffer> buf_q = nil;           // [8, n_head * 128] f32
        id<MTLBuffer> buf_k = nil;           // [8, n_head_kv * 128] f32
        id<MTLBuffer> buf_v = nil;           // [8, n_head_kv * 128] f32
        id<MTLBuffer> buf_q_rot = nil;       // [8, n_head, 128] f32
        id<MTLBuffer> buf_k_blk = nil;       // [n_head_kv, 8, 128] f16
        id<MTLBuffer> buf_v_blk = nil;       // [n_head_kv, 8, 128] f16
        id<MTLBuffer> buf_attn = nil;        // [8, H] f32
        id<MTLBuffer> buf_out = nil;         // [8, H] f32
        id<MTLBuffer> buf_gate = nil;        // [8, intermediate_size] f32
        id<MTLBuffer> buf_up = nil;          // [8, intermediate_size] f32
        id<MTLBuffer> buf_h_proj = nil;      // [7, selector_rank] f32
        id<MTLBuffer> buf_logits_tail = nil; // [7, 512] f32
        id<MTLBuffer> buf_logits_extra = nil; // [7, kDraftVocabMaxExtra] f32
        id<MTLBuffer> buf_part_val = nil;    // [7, 64, 16] f32
        id<MTLBuffer> buf_part_idx = nil;    // [7, 64, 16] u32
        id<MTLBuffer> buf_cand_ids = nil;    // [7, 16] u32 (shared)
        id<MTLBuffer> buf_unary = nil;       // [7, 16] f32 (shared)
        id<MTLBuffer> buf_pair = nil;        // [7, 16, 16] f32 (shared)

        DFlashState() {
            for (int& v : layer_tap_idx) v = -1;
        }
        void close() {
            fc = hidden_norm = norm = {};
            sel_hidden_proj = sel_pred_cb = sel_succ_cb = {};
            layers.clear();
            weight_buf = nil;
            weight_buf2 = nil;
            if (mapped && mapped_len > 0) {
                munmap(mapped, mapped_len);
                mapped = nullptr;
                mapped_len = 0;
            }
            if (fd >= 0) {
                ::close(fd);
                fd = -1;
            }
            if (mapped2) {
                munmap(mapped2, mapped_len2);
                mapped2 = nullptr;
                mapped_len2 = 0;
            }
            if (fd2 >= 0) {
                ::close(fd2);
                fd2 = -1;
            }
            active = false;
        }
    };
    DFlashState df;

    ~Impl() {
        for (auto& ck : checkpoints) {
            if (ck.qsa_spill_fd >= 0) {
                ::close(ck.qsa_spill_fd);
                ck.qsa_spill_fd = -1;
            }
        }
        df.close();
        for (auto& m : lora_st_maps) {
            if (m.mapped && m.len) munmap(m.mapped, m.len);
            if (m.fd >= 0) ::close(m.fd);
        }
        lora_st_maps.clear();
    }

    id<MTLComputePipelineState> make_pipe(const char* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
        if (!fn) {
            fprintf(stderr, "Metal kernel not found: %s\n", name);
            return nil;
        }
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            fprintf(stderr, "Pipeline creation failed for %s: %s\n", name, [[err localizedDescription] UTF8String]);
        }
        return p;
    }

    id<MTLComputePipelineState> make_pipe_bt(const char* name, uint32_t bt_val) {
        NSError* err = nil;
        MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
        [fcv setConstantValue:&bt_val type:MTLDataTypeUInt atIndex:0];
        id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]
                                       constantValues:fcv error:&err];
        if (!fn) {
            fprintf(stderr, "Metal kernel (%s, BT=%u) error: %s\n", name, bt_val,
                    err ? [[err localizedDescription] UTF8String] : "not found");
            return nil;
        }
        id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!p) {
            fprintf(stderr, "Pipeline failed (%s, BT=%u): %s\n", name, bt_val, [[err localizedDescription] UTF8String]);
        }
        return p;
    }

    // Metal 4 explicit compute backend (macOS 26+, toggle via QWEN4_METAL4=0|1)
    bool use_metal4 = false;
    id m4_queue = nil;       // id<MTL4CommandQueue>
    id m4_alloc0 = nil;      // id<MTL4CommandAllocator>
    id m4_alloc1 = nil;      // id<MTL4CommandAllocator> (for async Layer 1..39 cb)
    id m4_cb0 = nil;         // id<MTL4CommandBuffer>
    id m4_cb1 = nil;         // id<MTL4CommandBuffer>
    id m4_arg_table = nil;   // id<MTL4ArgumentTable>
    id m4_rset = nil;        // id<MTLResidencySet>
    bool m4_rset_dirty = false;
    id<MTLSharedEvent> m4_ev = nil;
    uint64_t m4_ev_val = 0;
    id<MTLBuffer> buf_m4_uniform = nil; // 1 MB shared uniform bump buffer

    struct ComputeEnc {
        id<MTLComputeCommandEncoder> e3 = nil;
        id e4 = nil;
        id arg = nil;
        uint8_t* uni_cpu = nullptr;
        uint64_t uni_gpu = 0;
        uint32_t* uni_off = nullptr;
        uint32_t uni_cap = 0;
        bool is_m4 = false;

        ComputeEnc() = default;
        ComputeEnc(id<MTLComputeCommandEncoder> e) : e3(e) {}

        [[clang::always_inline]] void set_pso(id<MTLComputePipelineState> pso) const {
            if (is_m4) {
                if (@available(macOS 26.0, *)) [(id<MTL4ComputeCommandEncoder>)e4 setComputePipelineState:pso];
            } else {
                [e3 setComputePipelineState:pso];
            }
        }
        [[clang::always_inline]] void set_buf(id<MTLBuffer> buf, NSUInteger off, NSUInteger idx) const {
            if (is_m4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ArgumentTable>)arg setAddress:(buf ? ([buf gpuAddress] + off) : 0ULL) atIndex:idx];
                }
            } else {
                [e3 setBuffer:buf offset:off atIndex:idx];
            }
        }
        [[clang::always_inline]] void set_bytes(const void* data, NSUInteger len, NSUInteger idx) const {
            if (is_m4) {
                uint32_t off = *uni_off;
                uint32_t step = (uint32_t)((len + 15u) & ~15u);
                if (off + step <= uni_cap) {
                    std::memcpy(uni_cpu + off, data, len);
                    if (@available(macOS 26.0, *)) {
                        [(id<MTL4ArgumentTable>)arg setAddress:(uni_gpu + off) atIndex:idx];
                    }
                    *uni_off = off + step;
                }
            } else {
                [e3 setBytes:data length:len atIndex:idx];
            }
        }
        [[clang::always_inline]] void dispatch(MTLSize grid, MTLSize tg) const {
            if (is_m4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ComputeCommandEncoder>)e4 dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                }
            } else {
                [e3 dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
        }
        [[clang::always_inline]] void dispatch_indirect(id<MTLBuffer> buf, NSUInteger off, MTLSize tg) const {
            if (is_m4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ComputeCommandEncoder>)e4 dispatchThreadgroupsWithIndirectBuffer:([buf gpuAddress] + off)
                                                                       threadsPerThreadgroup:tg];
                }
            } else {
                [e3 dispatchThreadgroupsWithIndirectBuffer:buf indirectBufferOffset:off threadsPerThreadgroup:tg];
            }
        }
        [[clang::always_inline]] void barrier(bool concurrent) const {
            if (is_m4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ComputeCommandEncoder>)e4 barrierAfterEncoderStages:MTLStageDispatch
                                                             beforeEncoderStages:MTLStageDispatch
                                                               visibilityOptions:MTL4VisibilityOptionDevice];
                }
            } else if (concurrent) {
                [e3 memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        [[clang::always_inline]] void copy_buf(id<MTLBuffer> src, NSUInteger soff,
                                               id<MTLBuffer> dst, NSUInteger doff, NSUInteger sz) const {
            if (is_m4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ComputeCommandEncoder>)e4 copyFromBuffer:src sourceOffset:soff
                                                             toBuffer:dst destinationOffset:doff size:sz];
                }
            }
        }
        [[clang::always_inline]] void barrier_blit_to_dispatch() const {
            if (is_m4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ComputeCommandEncoder>)e4 barrierAfterEncoderStages:MTLStageBlit
                                                             beforeEncoderStages:MTLStageDispatch
                                                               visibilityOptions:MTL4VisibilityOptionDevice];
                }
            }
        }
        [[clang::always_inline]] void barrier_dispatch_to_blit() const {
            if (is_m4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ComputeCommandEncoder>)e4 barrierAfterEncoderStages:MTLStageDispatch
                                                             beforeEncoderStages:MTLStageBlit
                                                               visibilityOptions:MTL4VisibilityOptionDevice];
                }
            }
        }
    };

    void track_m4(id<MTLBuffer> b) {
        if (!b || !m4_rset) return;
        if (@available(macOS 15.0, *)) {
            [(id<MTLResidencySet>)m4_rset addAllocation:b];
            m4_rset_dirty = true;
        }
    }

    void untrack_m4(id<MTLBuffer> b) {
        if (!b || !m4_rset) return;
        if (@available(macOS 15.0, *)) {
            [(id<MTLResidencySet>)m4_rset removeAllocation:b];
            m4_rset_dirty = true;
        }
    }

    void sync_m4_residency() {
        if (!m4_rset || !m4_rset_dirty) return;
        if (@available(macOS 15.0, *)) {
            [(id<MTLResidencySet>)m4_rset commit];
            m4_rset_dirty = false;
        }
    }

    void init_metal4() {
        const char* env = std::getenv("QWEN4_METAL4");
        if (env && std::strcmp(env, "0") == 0) return;
        if (@available(macOS 26.0, *)) {
            NSError* err = nil;
            id<MTL4CommandQueue> q4 = [device newMTL4CommandQueue];
            id<MTL4CommandAllocator> a0 = [device newCommandAllocator];
            id<MTL4CommandAllocator> a1 = [device newCommandAllocator];
            id<MTL4CommandBuffer> c0 = [device newCommandBuffer];
            id<MTL4CommandBuffer> c1 = [device newCommandBuffer];
            MTL4ArgumentTableDescriptor* atd = [MTL4ArgumentTableDescriptor new];
            atd.maxBufferBindCount = 16;
            id<MTL4ArgumentTable> at = [device newArgumentTableWithDescriptor:atd error:&err];
            MTLResidencySetDescriptor* rsd = [MTLResidencySetDescriptor new];
            rsd.initialCapacity = 512;
            id<MTLResidencySet> rset = [device newResidencySetWithDescriptor:rsd error:&err];
            id<MTLSharedEvent> ev = [device newSharedEvent];
            id<MTLBuffer> ubuf = [device newBufferWithLength:1024u * 1024u options:MTLResourceStorageModeShared];
            if (q4 && a0 && a1 && c0 && c1 && at && rset && ev && ubuf) {
                [rset addAllocation:ubuf];
                [rset commit];
                [rset requestResidency];
                [q4 addResidencySet:rset];
                m4_queue = q4;
                m4_alloc0 = a0;
                m4_alloc1 = a1;
                m4_cb0 = c0;
                m4_cb1 = c1;
                m4_arg_table = at;
                m4_rset = rset;
                m4_rset_dirty = false;
                m4_ev = ev;
                m4_ev_val = 0;
                buf_m4_uniform = ubuf;
                use_metal4 = true;
            }
        }
    }

    ComputeEnc make_m4_enc(id e4, uint32_t* uni_off) const {
        ComputeEnc ce;
        ce.e4 = e4;
        ce.arg = m4_arg_table;
        ce.uni_cpu = (uint8_t*)[buf_m4_uniform contents];
        ce.uni_gpu = [buf_m4_uniform gpuAddress];
        ce.uni_off = uni_off;
        ce.uni_cap = (uint32_t)[buf_m4_uniform length];
        ce.is_m4 = true;
        return ce;
    }

    id<MTLBuffer> alloc_shared(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        if (b) {
            std::memset([b contents], 0, sz);
            track_m4(b);
        }
        return b;
    }

    id<MTLBuffer> alloc_shared_lazy(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModeShared];
        track_m4(b);
        return b;
    }

    id<MTLBuffer> alloc_private(size_t bytes) {
        size_t sz = std::max<size_t>(bytes, 256);
        id<MTLBuffer> b = [device newBufferWithLength:sz options:MTLResourceStorageModePrivate];
        track_m4(b);
        return b;
    }

    template<class Owner, size_t N>
    bool make_pipes(Owner& owner, const PipeDesc<Owner> (&descs)[N]) {
        bool valid = true;
        for (const auto& desc : descs) {
            id<MTLComputePipelineState> __strong* dst = desc.slot(owner);
            *dst = make_pipe(desc.kernel);
            valid &= (*dst != nil);
        }
        return valid;
    }

    static const auto& mv_pipes() {
        static constexpr PipeDesc<Impl> k[] = {
            PIPE_DESC(Impl, p_mv_q8_0, "matvec_q8_0", GGMLType::Q8_0),
            PIPE_DESC(Impl, p_mv_q4_k, "matvec_q4_k", GGMLType::Q4_K),
            PIPE_DESC(Impl, p_mv_q5_k, "matvec_q5_k", GGMLType::Q5_K),
            PIPE_DESC(Impl, p_mv_q6_k, "matvec_q6_k", GGMLType::Q6_K),
            PIPE_DESC(Impl, p_mv_bf16, "matvec_bf16", GGMLType::BF16),
            PIPE_DESC(Impl, p_mv_f32, "matvec_f32", GGMLType::F32),
        };
        return k;
    }
    static constexpr PipeDesc<BTSet> bt_pipes[] = {
        PIPE_DESC(BTSet, mm_q8_0, "matmul_q8_0", GGMLType::Q8_0),
        PIPE_DESC(BTSet, mm_q4_k, "matmul_q4_k", GGMLType::Q4_K),
        PIPE_DESC(BTSet, mm_q5_k, "matmul_q5_k", GGMLType::Q5_K),
        PIPE_DESC(BTSet, mm_q6_k, "matmul_q6_k", GGMLType::Q6_K),
        PIPE_DESC(BTSet, mm_iq4_xs, "matmul_iq4_xs", GGMLType::IQ4_XS),
        PIPE_DESC(BTSet, mm_bf16, "matmul_bf16", GGMLType::BF16),
        PIPE_DESC(BTSet, mm_f16, "matmul_f16", GGMLType::F16),
        PIPE_DESC(BTSet, mm_f32, "matmul_f32", GGMLType::F32),
        PIPE_DESC(BTSet, hc_down_inj_q8_0, "hc_down_inject_silu_q8_0"),
        PIPE_DESC(BTSet, hc_up_gm_q6k, "hc_up_gate_mean_q6k"),
        PIPE_DESC(BTSet, hc_up_gm_q8_0, "hc_up_gate_mean_q8_0"),
        PIPE_DESC(BTSet, moe_router_gemv, "moe_router_gemv"),
        PIPE_DESC(BTSet, shexp_gu_q8_0, "shexp_gate_up_silu_q8_0"),
    };
    static const auto& sg_pipes() {
        static constexpr PipeDesc<Impl> k[] = {
            PIPE_DESC(Impl, p_sg_q8_0, "gemm_sg_q8_0", GGMLType::Q8_0),
            PIPE_DESC(Impl, p_sg_q8_0_n16, "gemm_sg_q8_0_n16"),
            PIPE_DESC(Impl, p_sg_q4_k, "gemm_sg_q4_k", GGMLType::Q4_K),
            PIPE_DESC(Impl, p_sg_q5_k, "gemm_sg_q5_k", GGMLType::Q5_K),
            PIPE_DESC(Impl, p_sg_q6_k, "gemm_sg_q6_k", GGMLType::Q6_K),
            PIPE_DESC(Impl, p_sg_f32, "gemm_sg_f32", GGMLType::F32),
            PIPE_DESC(Impl, p_sg_f32_n16, "gemm_sg_f32_n16"),
            PIPE_DESC(Impl, p_sg_bf16, "gemm_sg_bf16", GGMLType::BF16),
        };
        return k;
    }
    static const auto& sg16_pipes() {
        static constexpr PipeDesc<Impl> k[] = {
            PIPE_DESC(Impl, p_sg16_q8_0, "gemm_sg16_q8_0", GGMLType::Q8_0),
            PIPE_DESC(Impl, p_sg16_q4_k, "gemm_sg16_q4_k", GGMLType::Q4_K),
            PIPE_DESC(Impl, p_sg16_q5_k, "gemm_sg16_q5_k", GGMLType::Q5_K),
            PIPE_DESC(Impl, p_sg16_q6_k, "gemm_sg16_q6_k", GGMLType::Q6_K),
            PIPE_DESC(Impl, p_sg16_bf16, "gemm_sg16_bf16", GGMLType::BF16),
            PIPE_DESC(Impl, p_sg8_q8_0, "gemm_sg8_q8_0"),
            PIPE_DESC(Impl, p_sg8_q6_k, "gemm_sg8_q6_k"),
            PIPE_DESC(Impl, p_sg8_q4_k, "gemm_sg8_q4_k"),
        };
        return k;
    }
    static const auto& moe_gu_grp_pipes() {
        static constexpr PipeDesc<Impl> k[] = {
            PIPE_DESC(Impl, p_moe_gu_grp_iq4xs, "moe_gate_up_grouped_iq4xs", GGMLType::IQ4_XS),
            PIPE_DESC(Impl, p_moe_gu_grp_q4k, "moe_gate_up_grouped_q4k", GGMLType::Q4_K),
            PIPE_DESC(Impl, p_moe_gu_grp_q5k, "moe_gate_up_grouped_q5k", GGMLType::Q5_K),
            PIPE_DESC(Impl, p_moe_gu_grp_q6k, "moe_gate_up_grouped_q6k", GGMLType::Q6_K),
        };
        return k;
    }
    static const auto& moe_dn_grp_pipes() {
        static constexpr PipeDesc<Impl> k[] = {
            PIPE_DESC(Impl, p_moe_dn_grp_q4k, "moe_down_grouped_q4k", GGMLType::Q4_K),
            PIPE_DESC(Impl, p_moe_dn_grp_q5k, "moe_down_grouped_q5k", GGMLType::Q5_K),
            PIPE_DESC(Impl, p_moe_dn_grp_q6k, "moe_down_grouped_q6k", GGMLType::Q6_K),
        };
        return k;
    }
    static const auto& moe_gu_csr_pipes() {
        static constexpr PipeDesc<Impl> k[] = {
            PIPE_DESC(Impl, p_moe_gu_csr_iq4xs, "moe_gate_up_csr_iq4xs", GGMLType::IQ4_XS),
            PIPE_DESC(Impl, p_moe_gu_csr_q4k, "moe_gate_up_csr_q4k", GGMLType::Q4_K),
            PIPE_DESC(Impl, p_moe_gu_csr_q5k, "moe_gate_up_csr_q5k", GGMLType::Q5_K),
            PIPE_DESC(Impl, p_moe_gu_csr_q6k, "moe_gate_up_csr_q6k", GGMLType::Q6_K),
        };
        return k;
    }
    static const auto& moe_dn_csr_pipes() {
        static constexpr PipeDesc<Impl> k[] = {
            PIPE_DESC(Impl, p_moe_dn_csr_q4k, "moe_down_csr_q4k", GGMLType::Q4_K),
            PIPE_DESC(Impl, p_moe_dn_csr_q5k, "moe_down_csr_q5k", GGMLType::Q5_K),
            PIPE_DESC(Impl, p_moe_dn_csr_q6k, "moe_down_csr_q6k", GGMLType::Q6_K),
        };
        return k;
    }
    static const auto& moe_gu_pipes() {
        static constexpr PipeDesc<Impl> k[] = {
            PIPE_DESC(Impl, p_moe_gu_iq4xs, "moe_gate_up_silu_iq4xs", GGMLType::IQ4_XS),
            PIPE_DESC(Impl, p_moe_gu_q4k, "moe_gate_up_silu_q4k", GGMLType::Q4_K),
            PIPE_DESC(Impl, p_moe_gu_q5k, "moe_gate_up_silu_q5k", GGMLType::Q5_K),
            PIPE_DESC(Impl, p_moe_gu_q6k, "moe_gate_up_silu_q6k", GGMLType::Q6_K),
        };
        return k;
    }
    static const auto& moe_dn_pipes() {
        static constexpr PipeDesc<Impl> k[] = {
            PIPE_DESC(Impl, p_moe_down_q4k, "moe_down_accum_q4k", GGMLType::Q4_K),
            PIPE_DESC(Impl, p_moe_down_q5k, "moe_down_accum_q5k", GGMLType::Q5_K),
            PIPE_DESC(Impl, p_moe_down_q6k, "moe_down_accum_q6k", GGMLType::Q6_K),
        };
        return k;
    }

    template<class Owner, size_t N>
    static id<MTLComputePipelineState> lookup_pipe(const Owner& owner, const PipeDesc<Owner> (&descs)[N], GGMLType t) {
        for (const auto& desc : descs) {
            if (desc.type == t) return *desc.slot(const_cast<Owner&>(owner));
        }
        return nil;
    }

    id<MTLComputePipelineState> mm_pipe_for(const BTSet& bs, GGMLType t) const {
        if (id<MTLComputePipelineState> p = lookup_pipe(bs, bt_pipes, t)) return p;
        fprintf(stderr, "Unsupported MatMul quant type: %u (%s)\n", (uint32_t)t, ggml_type_name(t));
        std::abort();
    }

    template<size_t N>
    id<MTLComputePipelineState> pipe_for(const PipeDesc<Impl> (&descs)[N], GGMLType t) const {
        return lookup_pipe(*this, descs, t);
    }

    void enc_lm_head_pruned(const ComputeEnc& enc, const Qwen4HParams& hp, uint32_t B) {
        const uint32_t K = hp.n_embd;
        const uint32_t N = (uint32_t)active_vocab_ids.size();
        MatMulParams p{K, N, B, 1.0f};
        if (B == 1u) {
            enc.set_pso(p_mv_q6_k_rowidx);
            enc.set_buf(output_w.buf, output_w.off, 0);
            enc.set_buf(buf_mixed, 0, 1);
            enc.set_buf(buf_logits, 0, 2);
            enc.set_bytes(&p, sizeof(p), 3);
            enc.set_buf(buf_active_vocab_ids, 0, 4);
            enc.dispatch(MTLSizeMake((N + 7u) / 8u, 1, 1), MTLSizeMake(32, 4, 1));
        } else if (B >= 7u && B <= 8u) {
            enc.set_pso(p_sg8_q6_k_rowidx);
            enc.set_buf(output_w.buf, output_w.off, 0);
            enc.set_buf(buf_mixed, 0, 1);
            enc.set_buf(buf_logits, 0, 2);
            enc.set_bytes(&p, sizeof(p), 3);
            enc.set_buf(buf_active_vocab_ids, 0, 4);
            enc.dispatch(MTLSizeMake((N + 31u) / 32u, 1, 1), MTLSizeMake(128, 1, 1));
        } else if (B >= 9u) {
            enc.set_pso(p_sg_q6_k_rowidx);
            enc.set_buf(output_w.buf, output_w.off, 0);
            enc.set_buf(buf_mixed, 0, 1);
            enc.set_buf(buf_logits, 0, 2);
            enc.set_bytes(&p, sizeof(p), 3);
            enc.set_buf(buf_active_vocab_ids, 0, 4);
            enc.dispatch(MTLSizeMake((N + 63u) / 64u, (B + 31u) / 32u, 1), MTLSizeMake(128, 1, 1));
        } else {
            int bi = (B <= 1u) ? 0 : (B == 2u ? 1 : (B == 3u ? 2 : 3));
            uint32_t bt = bt_sets[bi].bt;
            enc.set_pso(p_mm_q6_k_rowidx[bi]);
            enc.set_buf(output_w.buf, output_w.off, 0);
            enc.set_buf(buf_mixed, 0, 1);
            enc.set_buf(buf_logits, 0, 2);
            enc.set_bytes(&p, sizeof(p), 3);
            enc.set_buf(buf_active_vocab_ids, 0, 4);
            enc.dispatch(MTLSizeMake((N + 7u) / 8u, (B + bt - 1u) / bt, 1), MTLSizeMake(32, 4, 1));
        }
    }

    void enc_matmul(const ComputeEnc& enc, const TensorRef& W,
                    id<MTLBuffer> X, NSUInteger x_off,
                    id<MTLBuffer> Y, NSUInteger y_off,
                    uint32_t K, uint32_t N, uint32_t B, float scale = 1.0f) {
        MatMulParams p{K, N, B, scale};
        if (B == 1) {
            id<MTLComputePipelineState> mv = pipe_for(mv_pipes(), W.type);
            if (mv) {
                uint32_t rows_per_sg = (W.type == GGMLType::Q8_0 || W.type == GGMLType::Q6_K) ? 2u : 1u;
                uint32_t n_sg = (N <= 512) ? 1u : 4u;
                uint32_t rows_per_tg = n_sg * rows_per_sg;
                enc.set_pso(mv);
                enc.set_buf(W.buf, W.off, 0);
                enc.set_buf(X, x_off, 1);
                enc.set_buf(Y, y_off, 2);
                enc.set_bytes(&p, sizeof(p), 3);
                enc.dispatch(MTLSizeMake((N + rows_per_tg - 1) / rows_per_tg, 1, 1), MTLSizeMake(32, n_sg, 1));
                return;
            }
        }
        bool k_ok = true;
        if (W.type == GGMLType::Q4_K || W.type == GGMLType::Q5_K || W.type == GGMLType::Q6_K) {
            k_ok = (K % 256 == 0);
        }
        if (B >= 7 && B <= 8 && N >= 256) {
            id<MTLComputePipelineState> sg8 = nil;
            if (W.type == GGMLType::Q8_0 && (K % 64 == 0)) sg8 = p_sg8_q8_0;
            else if (W.type == GGMLType::Q6_K && (K % 256 == 0)) sg8 = p_sg8_q6_k;
            else if (W.type == GGMLType::Q4_K && (K % 256 == 0)) sg8 = p_sg8_q4_k;
            if (sg8) {
                enc.set_pso(sg8);
                enc.set_buf(W.buf, W.off, 0);
                enc.set_buf(X, x_off, 1);
                enc.set_buf(Y, y_off, 2);
                enc.set_bytes(&p, sizeof(p), 3);
                enc.dispatch(MTLSizeMake((N + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1));
                return;
            }
        }
        if (B >= 7 && B <= 16 && N >= 256 && (K % 32 == 0) && k_ok && !(B <= 8 && W.type == GGMLType::Q5_K)) {
            id<MTLComputePipelineState> sg16 = pipe_for(sg16_pipes(), W.type);
            if (sg16) {
                enc.set_pso(sg16);
                enc.set_buf(W.buf, W.off, 0);
                enc.set_buf(X, x_off, 1);
                enc.set_buf(Y, y_off, 2);
                enc.set_bytes(&p, sizeof(p), 3);
                enc.dispatch(MTLSizeMake((N + 31) / 32, (B + 15) / 16, 1), MTLSizeMake(128, 1, 1));
                return;
            }
        }
        if (B >= 16 && N >= 16 && (K % 32 == 0)) {
            // Narrow-N (N <= 512) uses BN=16 tile to saturate all 40 M3 Max GPU cores (skip N <= 128 at B <= 32)
            if (N <= 512 && (N >= 256 || B > 32) && (W.type == GGMLType::Q8_0 || W.type == GGMLType::F32)) {
                id<MTLComputePipelineState> sg16 = (W.type == GGMLType::Q8_0) ? p_sg_q8_0_n16 : p_sg_f32_n16;
                if (sg16) {
                    enc.set_pso(sg16);
                    enc.set_buf(W.buf, W.off, 0);
                    enc.set_buf(X, x_off, 1);
                    enc.set_buf(Y, y_off, 2);
                    enc.set_bytes(&p, sizeof(p), 3);
                    enc.dispatch(MTLSizeMake((N + 15) / 16, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1));
                    return;
                }
            }
            if (N > 512 || B > 32) {
                id<MTLComputePipelineState> sg = k_ok ? pipe_for(sg_pipes(), W.type) : nil;
                if (sg) {
                    enc.set_pso(sg);
                    enc.set_buf(W.buf, W.off, 0);
                    enc.set_buf(X, x_off, 1);
                    enc.set_buf(Y, y_off, 2);
                    enc.set_bytes(&p, sizeof(p), 3);
                    enc.dispatch(MTLSizeMake((N + 63) / 64, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1));
                    return;
                }
            }
        }
        const BTSet& bs = (B >= 8 && W.type != GGMLType::Q5_K) ? bt_sets[3] : bt_for(B); // BT=4 avoids spills on small-N fallback; Q5_K BT=8 reads weights once at B=8
        enc.set_pso(mm_pipe_for(bs, W.type));
        enc.set_buf(W.buf, W.off, 0);
        enc.set_buf(X, x_off, 1);
        enc.set_buf(Y, y_off, 2);
        enc.set_bytes(&p, sizeof(p), 3);
        uint32_t rows_per_tg = (W.type == GGMLType::Q8_0 || W.type == GGMLType::Q5_K || W.type == GGMLType::Q6_K) ? 8u : 4u;
        MTLSize grid = MTLSizeMake((N + rows_per_tg - 1u) / rows_per_tg, (B + bs.bt - 1) / bs.bt, 1);
        MTLSize tg   = MTLSizeMake(32, 4, 1);
        enc.dispatch(grid, tg);
    }

    void enc_rms(const ComputeEnc& enc, id<MTLBuffer> X, NSUInteger x_off,
                 const TensorRef& W, id<MTLBuffer> Y, NSUInteger y_off,
                 uint32_t dim, uint32_t n_rows, float eps, uint32_t w_stride) {
        RMSParams p{dim, n_rows, eps, w_stride};
        enc.set_pso(p_rms_norm);
        enc.set_buf(X, x_off, 0);
        enc.set_buf(W.buf, W.off, 1);
        enc.set_buf(Y, y_off, 2);
        enc.set_bytes(&p, sizeof(p), 3);
        enc.dispatch(MTLSizeMake(n_rows, 1, 1), MTLSizeMake(256, 1, 1));
    }

    static inline void enc_barrier(const ComputeEnc& enc, bool concurrent) {
        enc.barrier(concurrent);
    }

    void enc_hc_mix(const ComputeEnc& enc, const Qwen4HParams& hp,
                    id<MTLBuffer> res_hc, NSUInteger res_off,
                    const TensorRef& w_norm, const TensorRef& w_down_inj,
                    const TensorRef& w_down, const TensorRef& w_up,
                    uint32_t B, bool need_inject, bool skip_rms = false, bool concurrent = false) {
        const uint32_t hc = hp.hc_count;
        const uint32_t hc_dim = hc * hp.n_embd;
        const uint32_t lr = hp.hc_low_rank;
        const float inv_hc = 1.0f / (float)hc;

        if (!skip_rms) {
            enc_rms(enc, res_hc, res_off, w_norm, buf_xn, 0, hp.n_embd, B * hc, hp.rms_eps, hc);
            enc_barrier(enc, concurrent);
        }

        const BTSet& bs = bt_for(B);
        if (w_down_inj.valid()) {
            if (B >= 7 && w_down_inj.type == GGMLType::Q8_0 && hc_dim == 8192 && lr == 256 && hc == 4 && p_hc_down_sg8_q8) {
                enc.set_pso(p_hc_down_sg8_q8);
                enc.set_buf(w_down_inj.buf, w_down_inj.off, 0);
                enc.set_buf(buf_xn, 0, 1);
                enc.set_buf(buf_lo, 0, 2);
                enc.set_buf(buf_inj, 0, 3);
                enc.set_bytes(&B, sizeof(B), 4);
                enc.dispatch(MTLSizeMake(33, (B + 7) / 8, 1), MTLSizeMake(128, 1, 1));
            } else if (B < 7 && w_down_inj.type == GGMLType::Q8_0) {
                const BTSet& bsh = (B >= 8) ? bt_sets[3] : bs;
                enc.set_pso(bsh.hc_down_inj_q8_0);
                enc.set_buf(w_down_inj.buf, w_down_inj.off, 0);
                enc.set_buf(buf_xn, 0, 1);
                enc.set_buf(buf_lo, 0, 2);
                enc.set_buf(buf_inj, 0, 3);
                enc.set_bytes(&hc_dim, sizeof(hc_dim), 4);
                enc.set_bytes(&lr, sizeof(lr), 5);
                enc.set_bytes(&hc, sizeof(hc), 6);
                enc.set_bytes(&B, sizeof(B), 7);
                enc.dispatch(MTLSizeMake(lr + hc, (B + bsh.bt - 1) / bsh.bt, 1), MTLSizeMake(32, 2, 1));
            } else if (w_down_inj.type == GGMLType::Q8_0 && hc_dim == 8192 && lr == 256 && hc == 4) {
                enc.set_pso(p_hc_down_q8);
                enc.set_buf(w_down_inj.buf, w_down_inj.off, 0);
                enc.set_buf(buf_xn, 0, 1);
                enc.set_buf(buf_lo, 0, 2);
                enc.set_buf(buf_inj, 0, 3);
                enc.set_bytes(&B, sizeof(B), 4);
                enc.dispatch(MTLSizeMake(17, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1));
            } else {
                enc_matmul(enc, w_down_inj, buf_xn, 0, buf_lo_inj, 0, hc_dim, lr + hc, B, inv_hc);
                enc_barrier(enc, concurrent);
                enc.set_pso(p_hc_split_silu);
                enc.set_buf(buf_lo_inj, 0, 0);
                enc.set_buf(buf_lo, 0, 1);
                enc.set_buf(buf_inj, 0, 2);
                enc.set_bytes(&lr, sizeof(lr), 3);
                enc.set_bytes(&hc, sizeof(hc), 4);
                enc.dispatch(MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            }
        } else {
            (void)need_inject;
            enc_matmul(enc, w_down, buf_xn, 0, buf_lo, 0, hc_dim, lr, B, inv_hc);
            enc_barrier(enc, concurrent);
            uint32_t n_el = B * lr;
            enc.set_pso(p_silu_inplace);
            enc.set_buf(buf_lo, 0, 0);
            enc.set_bytes(&n_el, sizeof(n_el), 1);
            enc.dispatch(MTLSizeMake((n_el + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        }
        enc_barrier(enc, concurrent);

        if (B >= 17 && lr == 256 && hc == 4 &&
            ((w_up.type == GGMLType::Q6_K && p_hc_up_gm_sg32_q6k) ||
             (w_up.type == GGMLType::Q8_0 && p_hc_up_gm_sg32_q8))) {
            enc.set_pso((w_up.type == GGMLType::Q6_K ? p_hc_up_gm_sg32_q6k : p_hc_up_gm_sg32_q8));
            enc.set_buf(w_up.buf, w_up.off, 0);
            enc.set_buf(buf_lo, 0, 1);
            enc.set_buf(buf_xn, 0, 2);
            enc.set_buf(buf_mixed, 0, 3);
            enc.set_bytes(&hp.n_embd, sizeof(uint32_t), 4);
            enc.set_bytes(&B, sizeof(B), 5);
            enc.dispatch(MTLSizeMake((hp.n_embd + 7) / 8, (B + 31) / 32, 1), MTLSizeMake(128, 1, 1));
        } else if (B >= 7 && B <= 16 && lr == 256 && hc == 4 &&
            ((w_up.type == GGMLType::Q6_K && p_hc_up_gm_sg8_q6k) ||
             (w_up.type == GGMLType::Q8_0 && p_hc_up_gm_sg8_q8))) {
            enc.set_pso((w_up.type == GGMLType::Q6_K ? p_hc_up_gm_sg8_q6k : p_hc_up_gm_sg8_q8));
            enc.set_buf(w_up.buf, w_up.off, 0);
            enc.set_buf(buf_lo, 0, 1);
            enc.set_buf(buf_xn, 0, 2);
            enc.set_buf(buf_mixed, 0, 3);
            enc.set_bytes(&hp.n_embd, sizeof(uint32_t), 4);
            enc.set_bytes(&B, sizeof(B), 5);
            enc.dispatch(MTLSizeMake((hp.n_embd + 7) / 8, (B + 7) / 8, 1), MTLSizeMake(128, 1, 1));
        } else if (B < 16 && (w_up.type == GGMLType::Q6_K || w_up.type == GGMLType::Q8_0)) {
            const BTSet& bsh = (B >= 8) ? bt_sets[3] : bs; // BT=4 avoids register spill on 512*(B/4) TGs
            enc.set_pso((w_up.type == GGMLType::Q6_K ? bsh.hc_up_gm_q6k : bsh.hc_up_gm_q8_0));
            enc.set_buf(w_up.buf, w_up.off, 0);
            enc.set_buf(buf_lo, 0, 1);
            enc.set_buf(buf_xn, 0, 2);
            enc.set_buf(buf_mixed, 0, 3);
            enc.set_bytes(&hp.n_embd, sizeof(uint32_t), 4);
            enc.set_bytes(&B, sizeof(B), 5);
            enc.dispatch(MTLSizeMake((hp.n_embd + 3) / 4, (B + bsh.bt - 1) / bsh.bt, 1), MTLSizeMake(32, 4, 1));
        } else {
            enc_matmul(enc, w_up, buf_lo, 0, buf_hc_gate, 0, lr, hc_dim, B, 1.0f);
            enc_barrier(enc, concurrent);
            enc.set_pso(p_hc_gate_mean);
            enc.set_buf(buf_xn, 0, 0);
            enc.set_buf(buf_hc_gate, 0, 1);
            enc.set_buf(buf_mixed, 0, 2);
            enc.set_bytes(&hp.n_embd, sizeof(uint32_t), 3);
            enc.set_bytes(&hc, sizeof(uint32_t), 4);
            enc.dispatch(MTLSizeMake((hp.n_embd + 255) / 256, B, 1), MTLSizeMake(256, 1, 1));
        }
        enc_barrier(enc, concurrent);
    }

    void enc_hc_combine(const ComputeEnc& enc, const Qwen4HParams& hp,
                        id<MTLBuffer> res_hc, id<MTLBuffer> block_out, uint32_t B,
                        bool concurrent = false, NSUInteger res_off = 0, NSUInteger inj_off = 0) {
        enc.set_pso(p_hc_combine);
        enc.set_buf(res_hc, res_off, 0);
        enc.set_buf(block_out, 0, 1);
        enc.set_buf(buf_inj, inj_off, 2);
        enc.set_bytes(&hp.n_embd, sizeof(uint32_t), 3);
        enc.set_bytes(&hp.hc_count, sizeof(uint32_t), 4);
        enc.dispatch(MTLSizeMake(((hp.n_embd / 4) + 63) / 64, B, 1), MTLSizeMake(64, 1, 1));
        enc_barrier(enc, concurrent);
    }

    void enc_hc_combine_rms(const ComputeEnc& enc, const Qwen4HParams& hp,
                            id<MTLBuffer> res_hc, id<MTLBuffer> block_out,
                            const TensorRef& next_norm, uint32_t B,
                            bool concurrent = false, NSUInteger res_off = 0, NSUInteger inj_off = 0) {
        RMSParams rp{hp.n_embd, B * hp.hc_count, hp.rms_eps, hp.hc_count};
        enc.set_pso(p_hc_combine_rms);
        enc.set_buf(res_hc, res_off, 0);
        enc.set_buf(block_out, 0, 1);
        enc.set_buf(buf_inj, inj_off, 2);
        enc.set_buf(next_norm.buf, next_norm.off, 3);
        enc.set_buf(buf_xn, 0, 4);
        enc.set_bytes(&rp, sizeof(rp), 5);
        enc.dispatch(MTLSizeMake(B * hp.hc_count, 1, 1), MTLSizeMake(256, 1, 1));
        enc_barrier(enc, concurrent);
    }

    void enc_lora_add(const ComputeEnc& enc, const std::vector<LoRAPair>& lps,
                      id<MTLBuffer> X, id<MTLBuffer> Y,
                      uint32_t K, uint32_t N, uint32_t B, bool concurrent = false,
                      NSUInteger X_off = 0) {
        for (const auto& lp : lps) {
            if (!lp.valid()) continue;
            const float mult = (lp.adapter_idx < active_lora_scales.size()) ? active_lora_scales[lp.adapter_idx] : 0.0f;
            if (mult == 0.0f) continue;
            const float eff_scale = lp.scale * mult;
            LoRAParams par{K, N, lp.rank, B, eff_scale};
            if (lp.a.type == GGMLType::F16) {
                enc.set_pso(p_lora_a);
                enc.set_buf(lp.a.buf, lp.a.off, 0);
                enc.set_buf(X, X_off, 1);
                enc.set_buf(buf_lora_tmp, 0, 2);
                enc.set_bytes(&par, sizeof(par), 3);
                enc.dispatch(MTLSizeMake(lp.rank, B, 1), MTLSizeMake(128, 1, 1));
            } else {
                enc_matmul(enc, lp.a, X, X_off, buf_lora_tmp, 0, K, lp.rank, B, eff_scale);
            }
            enc_barrier(enc, concurrent);

            id<MTLComputePipelineState> pb = (lp.b.type == GGMLType::Q8_0) ? p_lora_b_add_q8_0
                                           : (lp.b.type == GGMLType::F32)  ? p_lora_b_add_f32
                                           : (lp.b.type == GGMLType::BF16) ? p_lora_b_add_bf16
                                           : p_lora_b_add;
            enc.set_pso(pb);
            enc.set_buf(lp.b.buf, lp.b.off, 0);
            enc.set_buf(buf_lora_tmp, 0, 1);
            enc.set_buf(Y, 0, 2);
            enc.set_bytes(&par, sizeof(par), 3);
            enc.dispatch(MTLSizeMake((N + 255) / 256, B, 1), MTLSizeMake(256, 1, 1));
            enc_barrier(enc, concurrent);
        }
    }

    void enc_qsa_layer(const ComputeEnc& enc, const Qwen4HParams& hp,
                       const LayerWeights& lw, int qsa_idx, uint32_t pos0, uint32_t B,
                       uint32_t max_seq, bool apply_lora, float lora_scale, bool concurrent = false,
                       const TreeVerifySpec* tree = nullptr,
                       bool kv_only = false, uint32_t tail_q = 0) {
        QSAParams qp{};
        qp.B = B;
        qp.pos0 = pos0;
        qp.n_head = hp.n_head;
        qp.n_head_kv = hp.n_head_kv;
        qp.head_dim = hp.head_dim;
        qp.rope_dim = hp.rope_dim;
        qp.max_seq = max_seq;
        qp.rope_theta = hp.rope_freq_base;
        qp.eps = hp.rms_eps;
        qp.kq_scale = 1.0f / std::sqrt((float)hp.head_dim);
        qp.idx_n_head = hp.indexer_n_head;
        qp.idx_head_dim = hp.indexer_head_dim;
        uint32_t eff_budget = (qsa_budget > 0 && qsa_budget < hp.indexer_top_k) ? qsa_budget : hp.indexer_top_k;
        if (qsa_budget == 0 && (eco_mode == EcoMode::On || eco_mode == EcoMode::Low || (eco_mode == EcoMode::Auto && pacer.last_band >= 2 && pacer.last_band <= 4))) {
            eff_budget = std::min<uint32_t>(eff_budget, 1024u);
        }
        if (in_think_now && qsa_think_budget > 0 && qsa_think_budget < eff_budget) {
            eff_budget = qsa_think_budget;
        }
        eff_budget = std::max<uint32_t>(hp.indexer_compress_ratio * 8u,
                                        (eff_budget / hp.indexer_compress_ratio) * hp.indexer_compress_ratio);
        qp.idx_budget = eff_budget;
        qp.idx_kpool = hp.indexer_compress_ratio;
        const bool is_tree = tree && tree->active;
        if (is_tree) {
            qp.tree_depths = tree->packed_depths;
            qp.tree_anc0 = tree->anc0;
            qp.tree_anc1 = tree->anc1;
        }

        uint32_t old_pools = pos0 >> 2;
        uint32_t new_pools = is_tree ? old_pools : ((pos0 + B) >> 2);
        uint32_t top_k_blocks = eff_budget / hp.indexer_compress_ratio;
        bool do_sparse = !kv_only && (new_pools > top_k_blocks);

        // Phase 59: on final trunk layer during prefill, compute K/V/idx_pool for all B rows,
        // and prune Q/attention/O to 0 rows (intermediate chunks) or tail_q rows (final chunk).
        const bool prune_q = (!kv_only && tail_q > 0u && tail_q < B);
        const uint32_t qB = prune_q ? tail_q : B;
        const uint32_t q_tok_off = prune_q ? (B - tail_q) : 0u;
        const NSUInteger q_x_off = (NSUInteger)q_tok_off * hp.n_embd * sizeof(float);
        QSAParams qp_q = qp;
        qp_q.B = qB;
        qp_q.pos0 = pos0 + q_tok_off;

        // Concurrent Group 1: all input projections read buf_mixed only and write disjoint buffers.
        enc_matmul(enc, lw.idx_k_proj, buf_mixed, 0, buf_idx_k_raw, 0, hp.n_embd, hp.indexer_head_dim, B);
        if (do_sparse) {
            enc_matmul(enc, lw.idx_q_proj, buf_mixed, q_x_off, buf_idx_q_raw, 0, hp.n_embd, hp.indexer_n_head * hp.indexer_head_dim, qB);
        }
        if (!kv_only) {
            enc_matmul(enc, lw.wq, buf_mixed, q_x_off, buf_q_full, 0, hp.n_embd, hp.n_head * hp.head_dim * 2, qB);
        }
        enc_matmul(enc, lw.wk, buf_mixed, 0, buf_k_cur,  0, hp.n_embd, hp.n_head_kv * hp.head_dim, B);
        enc_matmul(enc, lw.wv, buf_mixed, 0, buf_v_cur,  0, hp.n_embd, hp.n_head_kv * hp.head_dim, B);
        enc_barrier(enc, concurrent);

        if (apply_lora) {
            (void)lora_scale;
            if (!kv_only) {
                enc_lora_add(enc, lw.lora_q, buf_mixed, buf_q_full, hp.n_embd, hp.n_head * hp.head_dim * 2, qB, concurrent, q_x_off);
            }
            enc_lora_add(enc, lw.lora_k, buf_mixed, buf_k_cur,  hp.n_embd, hp.n_head_kv * hp.head_dim, B, concurrent);
            enc_lora_add(enc, lw.lora_v, buf_mixed, buf_v_cur,  hp.n_embd, hp.n_head_kv * hp.head_dim, B, concurrent);
        }

        // Concurrent Group 2: all norm/RoPE/KV-store prep kernels write disjoint buffers.
        enc.set_pso(p_qsa_idx_store_raw);
        enc.set_buf(buf_idx_k_raw, 0, 0);
        enc.set_buf(idx_raw_k[qsa_idx], 0, 1);
        enc.set_bytes(&qp, sizeof(qp), 2);
        enc.dispatch(MTLSizeMake(B, 1, 1), MTLSizeMake(128, 1, 1));

        if (do_sparse) {
            enc.set_pso(p_qsa_idx_prep_q);
            enc.set_buf(buf_idx_q_raw, 0, 0);
            enc.set_buf(lw.idx_q_norm.buf, lw.idx_q_norm.off, 1);
            enc.set_buf(buf_idx_q_rot, 0, 2);
            enc.set_bytes(&qp_q, sizeof(qp_q), 3);
            enc.dispatch(MTLSizeMake(hp.indexer_n_head, qB, 1), MTLSizeMake(128, 1, 1));
        }

        if (!kv_only) {
            enc.set_pso(p_qsa_prep_q_gate);
            enc.set_buf(buf_q_full, 0, 0);
            enc.set_buf(lw.q_norm.buf, lw.q_norm.off, 1);
            enc.set_buf(buf_q_rot, 0, 2);
            enc.set_buf(buf_q_gate, 0, 3);
            enc.set_bytes(&qp_q, sizeof(qp_q), 4);
            enc.dispatch(MTLSizeMake(hp.n_head, qB, 1), MTLSizeMake(hp.head_dim, 1, 1));
        }

        enc.set_pso(p_qsa_prep_kv_store);
        enc.set_buf(buf_k_cur, 0, 0);
        enc.set_buf(buf_v_cur, 0, 1);
        enc.set_buf(lw.k_norm.buf, lw.k_norm.off, 2);
        enc.set_buf(kv_k[qsa_idx], 0, 3);
        enc.set_buf(kv_v[qsa_idx], 0, 4);
        enc.set_bytes(&qp, sizeof(qp), 5);
        enc.dispatch(MTLSizeMake(hp.n_head_kv, B, 1), MTLSizeMake(hp.head_dim, 1, 1));
        enc_barrier(enc, concurrent);

        if (new_pools > old_pools) {
            uint32_t n_new = new_pools - old_pools;
            enc.set_pso(p_qsa_idx_pool_blocks);
            enc.set_buf(idx_raw_k[qsa_idx], 0, 0);
            enc.set_buf(lw.idx_k_norm.buf, lw.idx_k_norm.off, 1);
            enc.set_buf(idx_pool_k[qsa_idx], 0, 2);
            enc.set_bytes(&qp, sizeof(qp), 3);
            enc.set_bytes(&old_pools, sizeof(old_pools), 4);
            enc.dispatch(MTLSizeMake(n_new, 1, 1), MTLSizeMake(128, 1, 1));
            enc_barrier(enc, concurrent);
        }

        if (kv_only) return;

        if (do_sparse) {
            if (qB >= 8u && new_pools >= 32u && p_qsa_idx_score_blocks_mma) {
                enc.set_pso(p_qsa_idx_score_blocks_mma);
                enc.set_buf(buf_idx_q_rot, 0, 0);
                enc.set_buf(idx_pool_k[qsa_idx], 0, 1);
                enc.set_buf(buf_idx_scores, 0, 2);
                enc.set_bytes(&new_pools, sizeof(new_pools), 3);
                enc.set_bytes(&qp_q.pos0, sizeof(qp_q.pos0), 4);
                enc.set_bytes(&qB, sizeof(qB), 5);
                enc.dispatch(MTLSizeMake((new_pools + 31u) / 32u, (qB + 15u) / 16u, 1), MTLSizeMake(128, 1, 1));
            } else {
                enc.set_pso(p_qsa_idx_score_blocks);
                enc.set_buf(buf_idx_q_rot, 0, 0);
                enc.set_buf(idx_pool_k[qsa_idx], 0, 1);
                enc.set_buf(buf_idx_scores, 0, 2);
                enc.set_bytes(&new_pools, sizeof(new_pools), 3);
                enc.set_bytes(&qp_q.pos0, sizeof(qp_q.pos0), 4);
                enc.dispatch(MTLSizeMake((new_pools + 3) / 4, qB, 1), MTLSizeMake(32, 4, 1));
            }
            enc_barrier(enc, concurrent);

            enc.set_pso(p_qsa_idx_select_top);
            enc.set_buf(buf_idx_scores, 0, 0);
            enc.set_buf(buf_idx_top, 0, 1);
            enc.set_bytes(&new_pools, sizeof(new_pools), 2);
            enc.set_bytes(&top_k_blocks, sizeof(top_k_blocks), 3);
            enc.dispatch(MTLSizeMake(qB, 1, 1), MTLSizeMake(256, 1, 1));
            enc_barrier(enc, concurrent);
        }

        // Barrier-free 8-SIMD split-KV GQA attention + fused sigmoid(gate)
        // Phase 61: For qB == 1 with long context (>= 512), share KV across 2 Q heads x 8 splits (64 TGs, 2x less KV bandwidth).
        if (qsa_split_enabled && qB == 1u && (qp_q.pos0 + 1u) >= 512u && hp.n_head % 2u == 0u && p_qsa_attn_split && p_qsa_attn_split_merge) {
            enc.set_pso(p_qsa_attn_split);
            enc.set_buf(buf_q_rot, 0, 0);
            enc.set_buf(kv_k[qsa_idx], 0, 1);
            enc.set_buf(kv_v[qsa_idx], 0, 2);
            enc.set_buf(buf_idx_top, 0, 3);
            enc.set_buf(buf_qsa_split_out, 0, 4);
            enc.set_buf(buf_qsa_split_ml, 0, 5);
            enc.set_bytes(&qp_q, sizeof(qp_q), 6);
            enc.dispatch(MTLSizeMake(hp.n_head / 2u, 8, 1), MTLSizeMake(32, 8, 1));
            enc_barrier(enc, concurrent);

            uint32_t do_wht = (kv_cache == KVCacheType::Q4 || kv_cache == KVCacheType::K8V4 ||
                               kv_cache == KVCacheType::Q3 || kv_cache == KVCacheType::K3V2 ||
                               kv_cache == KVCacheType::Q2);
            enc.set_pso(p_qsa_attn_split_merge);
            enc.set_buf(buf_qsa_split_out, 0, 0);
            enc.set_buf(buf_qsa_split_ml, 0, 1);
            enc.set_buf(buf_q_gate, 0, 2);
            enc.set_buf(buf_attn_out, 0, 3);
            enc.set_bytes(&do_wht, sizeof(uint32_t), 4);
            enc.dispatch(MTLSizeMake(hp.n_head, 1, 1), MTLSizeMake(32, 8, 1));
            enc_barrier(enc, concurrent);
        } else {
            const bool use_g2 = qB >= 8u && hp.n_head % 2u == 0u && p_qsa_attn_gated_g2 != nil;
            enc.set_pso(use_g2 ? p_qsa_attn_gated_g2 : p_qsa_attn_gated);
            enc.set_buf(buf_q_rot, 0, 0);
            enc.set_buf(buf_q_gate, 0, 1);
            enc.set_buf(kv_k[qsa_idx], 0, 2);
            enc.set_buf(kv_v[qsa_idx], 0, 3);
            enc.set_buf(buf_idx_top, 0, 4);
            enc.set_buf(buf_attn_out, 0, 5);
            enc.set_bytes(&qp_q, sizeof(qp_q), 6);
            enc.dispatch(MTLSizeMake(use_g2 ? hp.n_head / 2u : hp.n_head, qB, 1), MTLSizeMake(32, 8, 1));
            enc_barrier(enc, concurrent);
        }

        // Output projection + optional LoRA
        enc_matmul(enc, lw.wo, buf_attn_out, 0, buf_block_out, 0, hp.n_head * hp.head_dim, hp.n_embd, qB);
        if (apply_lora && !lw.lora_o.empty()) {
            enc_barrier(enc, concurrent);
            enc_lora_add(enc, lw.lora_o, buf_attn_out, buf_block_out, hp.n_head * hp.head_dim, hp.n_embd, qB, concurrent);
        } else {
            enc_barrier(enc, concurrent);
        }
    }

    void enc_moe_layer(id<MTLCommandBuffer> cb, ComputeEnc& enc, const Qwen4HParams& hp,
                       const LayerWeights& lw, uint32_t B, bool concurrent = false) {
        const BTSet& bs = bt_for(B);
        MoEParams mp_gu{hp.n_embd, hp.n_ff_exp, hp.n_expert, hp.n_expert_used, B};
        MoEParams mp_dn{hp.n_ff_exp, hp.n_embd, hp.n_expert, hp.n_expert_used, B};
        const bool shexp_fused_gu = (B < 16 && !lw.has_shexp_lora() && lw.ffn_gate_shexp.type == GGMLType::Q8_0);
        const auto gate_type = lw.ffn_gate_exps.type;
        const auto down_type = lw.ffn_down_exps.type;
        id<MTLComputePipelineState> p_gu_csr = B >= 8 ? pipe_for(moe_gu_csr_pipes(), gate_type) : nil;
        id<MTLComputePipelineState> p_dn_csr = p_gu_csr ? pipe_for(moe_dn_csr_pipes(), down_type) : nil;
        const bool use_csr = p_dn_csr != nil;
        id<MTLComputePipelineState> p_gu_grp = !use_csr && B > 1 ? pipe_for(moe_gu_grp_pipes(), gate_type) : nil;
        id<MTLComputePipelineState> p_dn_grp = p_gu_grp ? pipe_for(moe_dn_grp_pipes(), down_type) : nil;
        const bool use_grp = p_dn_grp != nil;

        // Stage 1 (concurrent): router GEMV + shared-expert gate_inp + shared-expert gate/up all read buf_mixed.
        if (B >= 16) {
            enc_matmul(enc, lw.ffn_gate_inp, buf_mixed, 0, buf_router_logits, 0, hp.n_embd, hp.n_expert, B);
        } else {
            enc.set_pso(bs.moe_router_gemv);
            enc.set_buf(lw.ffn_gate_inp.buf, lw.ffn_gate_inp.off, 0);
            enc.set_buf(buf_mixed, 0, 1);
            enc.set_buf(buf_router_logits, 0, 2);
            enc.set_bytes(&mp_gu, sizeof(mp_gu), 3);
            enc.dispatch(MTLSizeMake((hp.n_expert + 3) / 4, (B + bs.bt - 1) / bs.bt, 1), MTLSizeMake(32, 4, 1));
        }
        enc_matmul(enc, lw.ffn_gate_inp_shexp, buf_mixed, 0, buf_shexp_gate, 0, hp.n_embd, 1, B);
        if (shexp_fused_gu) {
            MatMulParams p_gu_sh{hp.n_embd, hp.n_ff_shexp, B, 1.0f};
            if (B >= 7 && B <= 8 && (hp.n_embd % 64 == 0) && p_sg8_silu_mul_q8_0) {
                enc.set_pso(p_sg8_silu_mul_q8_0);
                enc.set_buf(lw.ffn_gate_shexp.buf, lw.ffn_gate_shexp.off, 0);
                enc.set_buf(lw.ffn_up_shexp.buf, lw.ffn_up_shexp.off, 1);
                enc.set_buf(buf_mixed, 0, 2);
                enc.set_buf(buf_shexp_g, 0, 3);
                enc.set_bytes(&p_gu_sh, sizeof(p_gu_sh), 4);
                enc.dispatch(MTLSizeMake((hp.n_ff_shexp + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1));
            } else {
                enc.set_pso(bs.shexp_gu_q8_0);
                enc.set_buf(lw.ffn_gate_shexp.buf, lw.ffn_gate_shexp.off, 0);
                enc.set_buf(lw.ffn_up_shexp.buf, lw.ffn_up_shexp.off, 1);
                enc.set_buf(buf_mixed, 0, 2);
                enc.set_buf(buf_shexp_g, 0, 3);
                enc.set_bytes(&p_gu_sh, sizeof(p_gu_sh), 4);
                enc.dispatch(MTLSizeMake((hp.n_ff_shexp + 1) / 2, (B + bs.bt - 1) / bs.bt, 1), MTLSizeMake(32, 2, 1));
            }
        } else {
            enc_matmul(enc, lw.ffn_gate_shexp, buf_mixed, 0, buf_shexp_g, 0, hp.n_embd, hp.n_ff_shexp, B);
            enc_matmul(enc, lw.ffn_up_shexp,   buf_mixed, 0, buf_shexp_u, 0, hp.n_embd, hp.n_ff_shexp, B);
        }
        enc_barrier(enc, concurrent);

        if (!shexp_fused_gu && lw.has_shexp_lora()) {
            enc_lora_add(enc, lw.lora_shexp_g, buf_mixed, buf_shexp_g, hp.n_embd, hp.n_ff_shexp, B, concurrent);
            enc_lora_add(enc, lw.lora_shexp_u, buf_mixed, buf_shexp_u, hp.n_embd, hp.n_ff_shexp, B, concurrent);
        }

        // Stage 2 (concurrent): router top-k selection || shared-expert silu_mul (when unfused).
        enc.set_pso(p_moe_router_sel);
        enc.set_buf(buf_router_logits, 0, 0);
        enc.set_buf(buf_top_ids, 0, 1);
        enc.set_buf(buf_top_w, 0, 2);
        enc.set_bytes(&mp_gu, sizeof(mp_gu), 3);
        enc.dispatch(MTLSizeMake(B, 1, 1), MTLSizeMake(hp.n_expert, 1, 1));
        if (!shexp_fused_gu) {
            uint32_t n_sh = B * hp.n_ff_shexp;
            enc.set_pso(p_silu_mul);
            enc.set_buf(buf_shexp_g, 0, 0);
            enc.set_buf(buf_shexp_u, 0, 1);
            enc.set_buf(buf_shexp_g, 0, 2);
            enc.set_bytes(&n_sh, sizeof(n_sh), 3);
            enc.dispatch(MTLSizeMake((n_sh + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
        }
        enc_barrier(enc, concurrent);

        auto enc_moe_reduce = [&]() {
            enc.set_pso(p_moe_reduce_8_shexp);
            enc.set_buf(buf_moe_dn_part, 0, 0);
            enc.set_buf(buf_top_w, 0, 1);
            enc.set_buf(buf_shexp_out, 0, 2);
            enc.set_buf(buf_shexp_gate, 0, 3);
            enc.set_buf(buf_block_out, 0, 4);
            enc.set_bytes(&hp.n_embd, sizeof(uint32_t), 5);
            enc.dispatch(MTLSizeMake(((hp.n_embd / 4) + 63) / 64, B, 1), MTLSizeMake(64, 1, 1));
            enc_barrier(enc, concurrent);
        };

        auto finish_bucket = [&]() __attribute__((always_inline)) {
            // Metal 4 fences indirect dispatch reads with an intra-pass barrier; Metal 3 splits encoders.
            if (enc.is_m4) {
                enc.barrier(true);
            } else if (concurrent && cb) {
                [enc.e3 endEncoding];
                enc.e3 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            } else {
                enc_barrier(enc, concurrent);
            }
        };
        auto enc_shared_down = [&]() __attribute__((always_inline)) {
            enc_matmul(enc, lw.ffn_down_shexp, buf_shexp_g, 0, buf_shexp_out, 0, hp.n_ff_shexp, hp.n_embd, B);
            enc_barrier(enc, concurrent);
            if (!lw.lora_shexp_d.empty()) {
                enc_lora_add(enc, lw.lora_shexp_d, buf_shexp_g, buf_shexp_out, hp.n_ff_shexp, hp.n_embd, B, concurrent);
            }
        };

        if (use_csr) {
            // Stage 3: CSR bucketing (1 TG) -> barrier -> Stage 4: MoE gate+up || shared-expert down!
            id<MTLComputePipelineState> vec_gu = gate_type == GGMLType::Q4_K ? p_moe_gu_vec_q4k
                : (gate_type == GGMLType::Q5_K ? p_moe_gu_vec_q5k
                    : (gate_type == GGMLType::Q6_K ? p_moe_gu_vec_q6k : nil));
            id<MTLComputePipelineState> vec_dn = down_type == GGMLType::Q5_K ? p_moe_dn_vec_q5k : p_moe_dn_vec_q6k;
            uint32_t split = B <= 64 && vec_gu && vec_dn && gate_type != GGMLType::IQ4_XS && down_type != GGMLType::Q4_K;
            enc.set_pso(p_moe_bucket_csr);
            enc.set_bytes(&split, sizeof(split), 8);
            enc.set_buf(buf_top_ids, 0, 0);
            enc.set_buf(buf_moe_sorted_bk, 0, 1);
            enc.set_buf(buf_moe_csr_tiles, 0, 2);
            enc.set_buf(buf_indirect_gu, 0, 3);
            enc.set_buf(buf_indirect_dn, 0, 4);
            enc.set_bytes(&B, sizeof(B), 5);
            enc.set_bytes(&hp.n_ff_exp, sizeof(uint32_t), 6);
            enc.set_bytes(&hp.n_embd, sizeof(uint32_t), 7);
            enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(hp.n_expert, 1, 1));
            finish_bucket();

            enc.set_pso(p_gu_csr);
            enc.set_buf(lw.ffn_gate_exps.buf, lw.ffn_gate_exps.off, 0);
            enc.set_buf(lw.ffn_up_exps.buf, lw.ffn_up_exps.off, 1);
            enc.set_buf(buf_mixed, 0, 2);
            enc.set_buf(buf_moe_sorted_bk, 0, 3);
            enc.set_buf(buf_moe_csr_tiles, 0, 4);
            enc.set_buf(buf_moe_h, 0, 5);
            enc.set_bytes(&mp_gu, sizeof(mp_gu), 6);
            enc.dispatch_indirect(buf_indirect_gu, 0, MTLSizeMake(32, 4, 1));
            if (split) {
                enc.set_pso(vec_gu);
                enc.dispatch_indirect(buf_indirect_gu, 16, MTLSizeMake(32, 4, 1));
            }
            enc_shared_down();

            enc.set_pso(p_dn_csr);
            enc.set_buf(lw.ffn_down_exps.buf, lw.ffn_down_exps.off, 0);
            enc.set_buf(buf_moe_h, 0, 1);
            enc.set_buf(buf_moe_sorted_bk, 0, 2);
            enc.set_buf(buf_moe_csr_tiles, 0, 3);
            enc.set_buf(buf_moe_dn_part, 0, 4);
            enc.set_bytes(&mp_dn, sizeof(mp_dn), 5);
            enc.dispatch_indirect(buf_indirect_dn, 0, MTLSizeMake(32, 4, 1));
            if (split) {
                enc.set_pso(vec_dn);
                enc.dispatch_indirect(buf_indirect_dn, 16, MTLSizeMake(32, 4, 1));
            }
            enc_barrier(enc, concurrent);

            enc_moe_reduce();
        } else if (use_grp) {
            enc.set_pso(p_moe_bucket);
            enc.set_buf(buf_top_ids, 0, 0);
            enc.set_buf(buf_moe_tiles, 0, 1);
            enc.set_buf(buf_indirect_gu, 0, 2);
            enc.set_buf(buf_indirect_dn, 0, 3);
            enc.set_bytes(&B, sizeof(B), 4);
            enc.set_bytes(&hp.n_ff_exp, sizeof(uint32_t), 5);
            enc.set_bytes(&hp.n_embd, sizeof(uint32_t), 6);
            enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(hp.n_expert, 1, 1));
            finish_bucket();

            // Stage 4 (concurrent): MoE gate+up || shared-expert down (fills wave tail!)
            enc.set_pso(p_gu_grp);
            enc.set_buf(lw.ffn_gate_exps.buf, lw.ffn_gate_exps.off, 0);
            enc.set_buf(lw.ffn_up_exps.buf, lw.ffn_up_exps.off, 1);
            enc.set_buf(buf_mixed, 0, 2);
            enc.set_buf(buf_moe_tiles, 0, 3);
            enc.set_buf(buf_moe_h, 0, 4);
            enc.set_bytes(&mp_gu, sizeof(mp_gu), 5);
            enc.dispatch_indirect(buf_indirect_gu, 0, MTLSizeMake(32, 4, 1));
            enc_shared_down();

            enc.set_pso(p_dn_grp);
            enc.set_buf(lw.ffn_down_exps.buf, lw.ffn_down_exps.off, 0);
            enc.set_buf(buf_moe_h, 0, 1);
            enc.set_buf(buf_moe_tiles, 0, 2);
            enc.set_buf(buf_moe_dn_part, 0, 3);
            enc.set_bytes(&mp_dn, sizeof(mp_dn), 4);
            enc.dispatch_indirect(buf_indirect_dn, 0, MTLSizeMake(32, 4, 1));
            enc_barrier(enc, concurrent);

            enc_moe_reduce();
        } else {
            id<MTLComputePipelineState> p_gu = pipe_for(moe_gu_pipes(), gate_type);
            id<MTLComputePipelineState> p_dn = pipe_for(moe_dn_pipes(), down_type);
            assert(p_gu != nil && p_dn != nil);
            enc.set_pso(p_gu);
            enc.set_buf(lw.ffn_gate_exps.buf, lw.ffn_gate_exps.off, 0);
            enc.set_buf(lw.ffn_up_exps.buf, lw.ffn_up_exps.off, 1);
            enc.set_buf(buf_mixed, 0, 2);
            enc.set_buf(buf_top_ids, 0, 3);
            enc.set_buf(buf_moe_h, 0, 4);
            enc.set_bytes(&mp_gu, sizeof(mp_gu), 5);
            enc.dispatch(MTLSizeMake((hp.n_ff_exp + 3) / 4, hp.n_expert_used, B), MTLSizeMake(32, 4, 1));
            enc_shared_down();

            enc.set_pso(p_dn);
            enc.set_buf(lw.ffn_down_exps.buf, lw.ffn_down_exps.off, 0);
            enc.set_buf(buf_moe_h, 0, 1);
            enc.set_buf(buf_top_ids, 0, 2);
            enc.set_buf(buf_top_w, 0, 3);
            enc.set_buf(buf_block_out, 0, 4);
            enc.set_bytes(&mp_dn, sizeof(mp_dn), 5);
            enc.set_buf(buf_shexp_out, 0, 6);
            enc.set_buf(buf_shexp_gate, 0, 7);
            enc.dispatch(MTLSizeMake((hp.n_embd + 3) / 4, B, 1), MTLSizeMake(32, 4, 1));
            enc_barrier(enc, concurrent);
        }

        // Optional stacked 3D MoE expert down LoRAs (linear addition into buf_block_out)
        for (const auto& lp : lw.lora_moe_down) {
            if (!lp.valid() || lp.a.type != GGMLType::F16) continue;
            LoRAParams par{hp.n_ff_exp, hp.n_embd, lp.rank, B, lp.scale};
            enc.set_pso(p_lora_moe_a_f16);
            enc.set_buf(lp.a.buf, lp.a.off, 0);
            enc.set_buf(buf_moe_h, 0, 1);
            enc.set_buf(buf_top_ids, 0, 2);
            enc.set_buf(buf_lora_moe_tmp, 0, 3);
            enc.set_bytes(&par, sizeof(par), 4);
            enc.dispatch(MTLSizeMake(hp.n_expert_used, B, 1), MTLSizeMake(128, 1, 1));
            enc_barrier(enc, concurrent);

            enc.set_pso(p_lora_moe_b_add_f16);
            enc.set_buf(lp.b.buf, lp.b.off, 0);
            enc.set_buf(buf_lora_moe_tmp, 0, 1);
            enc.set_buf(buf_top_ids, 0, 2);
            enc.set_buf(buf_top_w, 0, 3);
            enc.set_buf(buf_block_out, 0, 4);
            enc.set_bytes(&par, sizeof(par), 5);
            enc.dispatch(MTLSizeMake((hp.n_embd + 255) / 256, B, 1), MTLSizeMake(256, 1, 1));
            enc_barrier(enc, concurrent);
        }
    }

    void ensure_kv_capacity(const Qwen4HParams& hp, uint32_t needed) {
        if (needed <= kv_cap) return;
        uint32_t old_cap = kv_cap;
        uint32_t new_cap = std::max<uint32_t>(old_cap ? old_cap * 2u : 8192u, needed);
        new_cap = ((new_cap + 8191u) / 8192u) * 8192u;
        if (kv_max_seq_cfg > 0 && new_cap > kv_max_seq_cfg) new_cap = std::max<uint32_t>(kv_max_seq_cfg, needed);

        const size_t k_token_bytes   = hp.n_head_kv * kv_k_head_bytes_cfg;
        const size_t v_token_bytes   = hp.n_head_kv * kv_v_head_bytes_cfg;
        const size_t new_pool_bytes  = (size_t)(new_cap / 4u + 1u) * CkptLayout::idx_pool_row_bytes;
        const size_t copy_toks       = std::min<size_t>(kv_written_hi, old_cap);
        const size_t copy_pool_bytes = (copy_toks > 0) ? ((copy_toks / 4u + 1u) * CkptLayout::idx_pool_row_bytes) : 0u;

        std::vector<id<MTLBuffer>> nk(kv_k.size(), nil), nv(kv_v.size(), nil), np(idx_pool_k.size(), nil);
        for (size_t i = 0; i < kv_k.size(); ++i) {
            if ((int)i == mtp_qsa_idx_cfg || !kv_k[i]) continue;
            nk[i] = alloc_private(new_cap * k_token_bytes);
            nv[i] = alloc_private(new_cap * v_token_bytes);
            np[i] = alloc_private(new_pool_bytes);
        }
        id<MTLBuffer> new_scores = alloc_private((size_t)kv_max_batch_cfg * (new_cap / 4u + 1u) * sizeof(float));

        if (copy_toks > 0) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                for (size_t i = 0; i < kv_k.size(); ++i) {
                    if (!nk[i]) continue;
                    [blit copyFromBuffer:kv_k[i] sourceOffset:0 toBuffer:nk[i] destinationOffset:0 size:copy_toks * k_token_bytes];
                    [blit copyFromBuffer:kv_v[i] sourceOffset:0 toBuffer:nv[i] destinationOffset:0 size:copy_toks * v_token_bytes];
                    if (copy_pool_bytes > 0) {
                        [blit copyFromBuffer:idx_pool_k[i] sourceOffset:0 toBuffer:np[i] destinationOffset:0 size:copy_pool_bytes];
                    }
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }

        for (size_t i = 0; i < kv_k.size(); ++i) {
            if (!nk[i]) continue;
            untrack_m4(kv_k[i]);
            untrack_m4(kv_v[i]);
            untrack_m4(idx_pool_k[i]);
            kv_k[i] = nk[i];
            kv_v[i] = nv[i];
            idx_pool_k[i] = np[i];
        }
        untrack_m4(buf_idx_scores);
        buf_idx_scores = new_scores;
        kv_cap = new_cap;
        fprintf(stderr, "[kv] grew capacity %u -> %u tok (copied %zu live tok | Metal: %.1f MB)\n",
                old_cap, new_cap, copy_toks, (double)[device currentAllocatedSize] / (1024.0 * 1024.0));
    }

    // Shift cached QSA KV + indexer pool [old_c0 .. old_c0 + c_keep) -> [new_c0 .. new_c0 + c_keep)
    // and apply exact Delta-RoPE R(theta * delta) in a single Metal pass (zero persistent RAM).
    void shift_qsa_suffix_delta_rope(const Qwen4HParams& hp, size_t old_c0, size_t new_c0, size_t c_keep) {
        if (c_keep == 0 || old_c0 == new_c0) return;
        const int32_t delta = (int32_t)((int64_t)new_c0 - (int64_t)old_c0);
        const size_t k_tok_bytes = (size_t)hp.n_head_kv * kv_k_head_bytes_cfg;
        const size_t v_tok_bytes = (size_t)hp.n_head_kv * kv_v_head_bytes_cfg;
        const size_t k_bytes = c_keep * k_tok_bytes;
        const size_t v_bytes = c_keep * v_tok_bytes;
        const size_t old_blk = old_c0 / 4u;
        const size_t new_blk = new_c0 / 4u;
        const size_t n_blk = c_keep / 4u;
        const size_t p_bytes = n_blk * CkptLayout::idx_pool_row_bytes;
        const int32_t delta_blk_tok = (int32_t)((int64_t)new_blk - (int64_t)old_blk) * 4;
        id<MTLComputePipelineState> p_k_rope = (kv_k_head_bytes_cfg == 512u) ? p_qsa_delta_rope_k_f16 : p_qsa_delta_rope_k_q8;

        @autoreleasepool {
            id<MTLBuffer> k_tmp = [device newBufferWithLength:k_bytes options:MTLResourceStorageModePrivate];
            id<MTLBuffer> v_tmp = [device newBufferWithLength:v_bytes options:MTLResourceStorageModePrivate];
            id<MTLBuffer> p_tmp = (n_blk > 0 && old_blk != new_blk)
                ? [device newBufferWithLength:p_bytes options:MTLResourceStorageModePrivate] : nil;

            DeltaRopeParams kp{(uint32_t)c_keep, hp.n_head_kv, hp.head_dim, hp.rope_dim, delta, hp.rope_freq_base};
            DeltaRopeParams pp{(uint32_t)n_blk, 1u, hp.indexer_head_dim, hp.rope_dim, delta_blk_tok, hp.rope_freq_base};

            id<MTLCommandBuffer> cb = [queue commandBuffer];
            for (size_t i = 0; i < kv_k.size(); ++i) {
                if ((int)i == mtp_qsa_idx_cfg || !kv_k[i]) continue;
                id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoder];
                [cenc setComputePipelineState:p_k_rope];
                [cenc setBuffer:kv_k[i] offset:(NSUInteger)(old_c0 * k_tok_bytes) atIndex:0];
                [cenc setBuffer:k_tmp offset:0 atIndex:1];
                [cenc setBytes:&kp length:sizeof(kp) atIndex:2];
                [cenc dispatchThreadgroups:MTLSizeMake(hp.n_head_kv, c_keep, 1)
                     threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                if (p_tmp) {
                    [cenc setComputePipelineState:p_qsa_delta_rope_idx_pool];
                    [cenc setBuffer:idx_pool_k[i] offset:(NSUInteger)(old_blk * CkptLayout::idx_pool_row_bytes) atIndex:0];
                    [cenc setBuffer:p_tmp offset:0 atIndex:1];
                    [cenc setBytes:&pp length:sizeof(pp) atIndex:2];
                    [cenc dispatchThreadgroups:MTLSizeMake(n_blk, 1, 1)
                         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [cenc endEncoding];

                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:k_tmp sourceOffset:0 toBuffer:kv_k[i]
                   destinationOffset:(NSUInteger)(new_c0 * k_tok_bytes) size:k_bytes];
                [blit copyFromBuffer:kv_v[i] sourceOffset:(NSUInteger)(old_c0 * v_tok_bytes)
                            toBuffer:v_tmp destinationOffset:0 size:v_bytes];
                [blit copyFromBuffer:v_tmp sourceOffset:0 toBuffer:kv_v[i]
                   destinationOffset:(NSUInteger)(new_c0 * v_tok_bytes) size:v_bytes];
                if (p_tmp) {
                    [blit copyFromBuffer:p_tmp sourceOffset:0 toBuffer:idx_pool_k[i]
                       destinationOffset:(NSUInteger)(new_blk * CkptLayout::idx_pool_row_bytes) size:p_bytes];
                }
                [blit endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    // Compact winning tree branch rows (KV + idx_raw_k + DFlash taps) and pool newly completed 4-tok blocks.
    void encode_tree_commit_m4(const ComputeEnc& enc, const Qwen4HParams& hp) {
        if (!pending_tree.active) return;
        const uint32_t p0 = pending_tree.prev_pos0;
        const uint32_t L = pending_tree.win_len;
        if (pending_tree.need_compact) {
            const size_t k_row = (size_t)hp.n_head_kv * kv_k_head_bytes_cfg;
            const size_t v_row = (size_t)hp.n_head_kv * kv_v_head_bytes_cfg;
            const size_t raw_row = 128u * sizeof(uint16_t);
            const size_t tap_row = df.active ? ((size_t)df.target_layer_ids.size() * df.hidden_size * sizeof(float)) : 0u;
            for (uint32_t j = 1u; j < L; ++j) {
                uint32_t src_slot = pending_tree.win_path[j];
                if (src_slot == j) continue;
                if (tap_row > 0u && df.buf_taps) {
                    enc.copy_buf(df.buf_taps, (NSUInteger)src_slot * tap_row,
                                 df.buf_taps, (NSUInteger)j * tap_row, tap_row);
                }
                for (size_t qi = 0; qi < kv_k.size(); ++qi) {
                    if ((int)qi == mtp_qsa_idx_cfg || !kv_k[qi]) continue;
                    enc.copy_buf(kv_k[qi], (NSUInteger)(p0 + src_slot) * k_row,
                                 kv_k[qi], (NSUInteger)(p0 + j) * k_row, k_row);
                    enc.copy_buf(kv_v[qi], (NSUInteger)(p0 + src_slot) * v_row,
                                 kv_v[qi], (NSUInteger)(p0 + j) * v_row, v_row);
                    enc.copy_buf(idx_raw_k[qi], (NSUInteger)((p0 + src_slot) & 1023u) * raw_row,
                                 idx_raw_k[qi], (NSUInteger)((p0 + j) & 1023u) * raw_row, raw_row);
                }
            }
            enc.barrier_blit_to_dispatch();
        }
        const uint32_t blk0 = p0 >> 2;
        const uint32_t blk1 = (p0 + L) >> 2;
        if (blk1 > blk0) {
            const uint32_t n_new = blk1 - blk0;
            QSAParams qp{};
            qp.rope_dim = hp.rope_dim;
            qp.rope_theta = hp.rope_freq_base;
            qp.eps = hp.rms_eps;
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                if (hp.is_linear_layer(il)) continue;
                int qi = layer_to_qsa[il];
                enc.set_pso(p_qsa_idx_pool_blocks);
                enc.set_buf(idx_raw_k[qi], 0, 0);
                enc.set_buf(layers[il].idx_k_norm.buf, layers[il].idx_k_norm.off, 1);
                enc.set_buf(idx_pool_k[qi], 0, 2);
                enc.set_bytes(&qp, sizeof(qp), 3);
                enc.set_bytes(&blk0, sizeof(blk0), 4);
                enc.dispatch(MTLSizeMake(n_new, 1, 1), MTLSizeMake(128, 1, 1));
            }
            enc_barrier(enc, true);
        }
        pending_tree.active = false;
    }

    void flush_pending_tree_commit(const Qwen4HParams& hp) {
        if (!pending_tree.active) return;
        @autoreleasepool {
            if (use_metal4) {
                sync_m4_residency();
                if (@available(macOS 26.0, *)) {
                    uint32_t uni_off = 0;
                    [(id<MTL4CommandAllocator>)m4_alloc0 reset];
                    id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)m4_cb0;
                    [cb4 beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)m4_alloc0];
                    id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
                    [e4 setArgumentTable:(id<MTL4ArgumentTable>)m4_arg_table];
                    ComputeEnc enc = make_m4_enc(e4, &uni_off);
                    encode_tree_commit_m4(enc, hp);
                    [e4 endEncoding];
                    [cb4 endCommandBuffer];
                    id<MTL4CommandBuffer> cbs[1] = {cb4};
                    [(id<MTL4CommandQueue>)m4_queue commit:cbs count:1];
                    m4_ev_val++;
                    [(id<MTL4CommandQueue>)m4_queue signalEvent:m4_ev value:m4_ev_val];
                    [m4_ev waitUntilSignaledValue:m4_ev_val timeoutMS:60000];
                    return;
                }
            }
            const uint32_t p0 = pending_tree.prev_pos0;
            const uint32_t L = pending_tree.win_len;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (pending_tree.need_compact) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                const size_t k_row = (size_t)hp.n_head_kv * kv_k_head_bytes_cfg;
                const size_t v_row = (size_t)hp.n_head_kv * kv_v_head_bytes_cfg;
                const size_t raw_row = 128u * sizeof(uint16_t);
                const size_t tap_row = df.active ? ((size_t)df.target_layer_ids.size() * df.hidden_size * sizeof(float)) : 0u;
                for (uint32_t j = 1u; j < L; ++j) {
                    uint32_t src_slot = pending_tree.win_path[j];
                    if (src_slot == j) continue;
                    if (tap_row > 0u && df.buf_taps) {
                        [blit copyFromBuffer:df.buf_taps sourceOffset:(NSUInteger)src_slot * tap_row
                                    toBuffer:df.buf_taps destinationOffset:(NSUInteger)j * tap_row size:tap_row];
                    }
                    for (size_t qi = 0; qi < kv_k.size(); ++qi) {
                        if ((int)qi == mtp_qsa_idx_cfg || !kv_k[qi]) continue;
                        [blit copyFromBuffer:kv_k[qi] sourceOffset:(NSUInteger)(p0 + src_slot) * k_row
                                    toBuffer:kv_k[qi] destinationOffset:(NSUInteger)(p0 + j) * k_row size:k_row];
                        [blit copyFromBuffer:kv_v[qi] sourceOffset:(NSUInteger)(p0 + src_slot) * v_row
                                    toBuffer:kv_v[qi] destinationOffset:(NSUInteger)(p0 + j) * v_row size:v_row];
                        [blit copyFromBuffer:idx_raw_k[qi] sourceOffset:(NSUInteger)((p0 + src_slot) & 1023u) * raw_row
                                    toBuffer:idx_raw_k[qi] destinationOffset:(NSUInteger)((p0 + j) & 1023u) * raw_row size:raw_row];
                    }
                }
                [blit endEncoding];
            }
            const uint32_t blk0 = p0 >> 2;
            const uint32_t blk1 = (p0 + L) >> 2;
            if (blk1 > blk0) {
                const uint32_t n_new = blk1 - blk0;
                QSAParams qp{};
                qp.rope_dim = hp.rope_dim;
                qp.rope_theta = hp.rope_freq_base;
                qp.eps = hp.rms_eps;
                id<MTLComputeCommandEncoder> cenc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (uint32_t il = 0; il < hp.n_layer; ++il) {
                    if (hp.is_linear_layer(il)) continue;
                    int qi = layer_to_qsa[il];
                    [cenc setComputePipelineState:p_qsa_idx_pool_blocks];
                    [cenc setBuffer:idx_raw_k[qi] offset:0 atIndex:0];
                    [cenc setBuffer:layers[il].idx_k_norm.buf offset:layers[il].idx_k_norm.off atIndex:1];
                    [cenc setBuffer:idx_pool_k[qi] offset:0 atIndex:2];
                    [cenc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [cenc setBytes:&blk0 length:sizeof(blk0) atIndex:4];
                    [cenc dispatchThreadgroups:MTLSizeMake(n_new, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [cenc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            pending_tree.active = false;
        }
    }

    // Runs trunk forward pass on B tokens (with optional snapshot saving for MTP verify)
    // Computes logits for the last `n_logits` tokens (1 for normal decode/prefill, B for MTP verify).
    void run_trunk_chunk(const Qwen4HParams& hp, EngramStore& engram,
                         const int32_t* tokens, uint32_t B,
                         const int32_t* prev_tokens, int n_prev,
                         uint32_t pos0, uint32_t max_seq,
                         bool has_lora, float lora_scale,
                         uint32_t n_logits, uint32_t snap_stride,
                         int restore_snap_idx = -1,
                         int prefetched_ple_slot = -1,
                         bool capture_dflash = true, bool save_last_trunk = false,
                         uint32_t append_count = 0,
                         const TreeVerifySpec* tree = nullptr) {
        if (pending_tree.active) flush_pending_tree_commit(hp);
        ensure_kv_capacity(hp, pos0 + B);
        if (pos0 + B > kv_written_hi) kv_written_hi = pos0 + B;
        std::memcpy([buf_tokens contents], tokens, B * sizeof(int32_t));
        const bool is_tree = tree && tree->active;
        const int32_t* tree_par_ptr = is_tree ? tree->parents : nullptr;
        const uint32_t tree_par_packed = is_tree ? tree->packed_parents : 0u;

        // Overlap NVMe Engram fetch with Layer 0 GPU execution + Layers 1..39 CPU encoding when not pre-fetched.
        static const bool allow_async_verify = []() {
            const char* e = std::getenv("QWEN4_ASYNC_ENGRAM_VERIFY");
            return !e || std::strcmp(e, "0") != 0;
        }();
        id<MTLBuffer> cur_ple_buf = buf_ple_emb[prefetched_ple_slot >= 0 ? prefetched_ple_slot : 0];
        const bool async_inline_ple = (prefetched_ple_slot < 0 && allow_async_verify &&
                                       engram.is_open() && hp.has_ple && hp.ple_layer > 0u);
        if (async_inline_ple) {
            float* dst_ptr = (float*)[cur_ple_buf contents];
            EngramStore* eng_ptr = &engram;
            dispatch_group_async(engram_verify_grp, engram_verify_q, ^{
                eng_ptr->lookup_batch(tokens, (int)B, prev_tokens, n_prev, dst_ptr, tree_par_ptr);
            });
        } else if (prefetched_ple_slot < 0 && engram.is_open() && hp.has_ple) {
            engram.lookup_batch(tokens, (int)B, prev_tokens, n_prev, (float*)[cur_ple_buf contents], tree_par_ptr);
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = nil;
            id cur_m4_cb = nil;
            uint32_t m4_uni_off = 0;
            ComputeEnc enc;

            if (use_metal4) {
                sync_m4_residency();
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4CommandAllocator>)m4_alloc0 reset];
                    id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)m4_cb0;
                    [cb4 beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)m4_alloc0];
                    id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
                    [e4 setArgumentTable:(id<MTL4ArgumentTable>)m4_arg_table];
                    cur_m4_cb = cb4;
                    enc = make_m4_enc(e4, &m4_uni_off);
                    if (restore_snap_idx >= 0) {
                        const uint32_t hc_dim = hp.hc_count * hp.n_embd;
                        const uint32_t conv_dim = hp.ssm_group_count * hp.ssm_state_size * 2 + hp.ssm_inner_size;
                        const size_t ple_bytes = 9ull * hc_dim * sizeof(float);
                        const size_t gdn_c_bytes = 3ull * conv_dim * sizeof(float);
                        if (ple_conv_state && ple_conv_snaps) {
                            enc.copy_buf(ple_conv_snaps, (NSUInteger)restore_snap_idx * ple_bytes,
                                         ple_conv_state, 0, ple_bytes);
                        }
                        for (size_t i = 0; i < gdn_conv_states.size(); ++i) {
                            enc.copy_buf(gdn_conv_snaps[i], (NSUInteger)restore_snap_idx * gdn_c_bytes,
                                         gdn_conv_states[i], 0, gdn_c_bytes);
                        }
                        enc.barrier_blit_to_dispatch();
                    }
                }
            } else {
                cb = [queue commandBuffer];
                if (restore_snap_idx >= 0) {
                    id<MTLBlitCommandEncoder> rblit = [cb blitCommandEncoder];
                    encode_restore_snapshots_blit(rblit, hp, (uint32_t)restore_snap_idx);
                    [rblit endEncoding];
                }
                enc = ComputeEnc([cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]);
            }
            // Consume the previous step's taps before this pass overwrites them.
            if (append_count) enc_dflash_append_context(enc, 0, append_count, pos0 - append_count);

            // Phase 60: deferred GDN tape eliminates FP16 SSM snap writes on B<=8 verify steps.
            const bool use_gdn_tape = (snap_stride == 1u && B >= 2u && B <= kMaxGdnTape &&
                                       ia_deltanet_lambda == 0.0f && !gdn_tape[0].empty());
            const bool need_ssm_snaps = (snap_stride > 0u && !use_gdn_tape);
            if (need_ssm_snaps) ensure_gdn_ssm_snaps();
            const uint32_t gdn_replay_cnt = pending_gdn_tape.active ? pending_gdn_tape.replay_count : 0u;
            const uint32_t gdn_replay_path = pending_gdn_tape.active ? pending_gdn_tape.replay_path : 0u;
            const uint32_t tape_in_idx = gdn_tape_ping;
            if (use_gdn_tape) gdn_tape_ping ^= 1u;
            const uint32_t tape_out_idx = gdn_tape_ping;
            const int32_t gdn_ssm_restore = pending_gdn_tape.active ? -1 : restore_snap_idx;
            pending_gdn_tape = {};
            // 1. Token embeddings -> broadcast to 4 HC streams
            EmbedParams ep{hp.n_embd, hp.hc_count, (uint32_t)tok_embd.type};
            enc.set_pso(p_embed_hc);
            enc.set_buf(tok_embd.buf, tok_embd.off, 0);
            enc.set_buf(buf_tokens, 0, 1);
            enc.set_buf(buf_res_hc, 0, 2);
            enc.set_bytes(&ep, sizeof(ep), 3);
            enc.dispatch(MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            enc_barrier(enc, true);

            bool xn_ready = false;
            // 2. All 40 trunk layers inside ONE concurrent command buffer!
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                const LayerWeights& lw = layers[il];

                // PLE / Engram injection at layer 1
                if (hp.has_ple && il == hp.ple_layer && engram.is_open()) {
                    const uint32_t hc_dim = hp.hc_count * hp.n_embd;
                    enc_matmul(enc, lw.ple_key,   cur_ple_buf, 0, buf_ple_key, 0, hp.n_embd, hc_dim, B);
                    enc_matmul(enc, lw.ple_value, cur_ple_buf, 0, buf_ple_val, 0, hp.n_embd, hp.n_embd, B);
                    enc_rms(enc, buf_res_hc, 0, lw.ple_norm_query, buf_ple_query_n, 0, hp.n_embd, B * hp.hc_count, hp.rms_eps, hp.hc_count);
                    enc_barrier(enc, true);

                    enc_rms(enc, buf_ple_key, 0, lw.ple_norm_key, buf_ple_key_n, 0, hp.n_embd, B * hp.hc_count, hp.rms_eps, hp.hc_count);
                    enc_barrier(enc, true);

                    PLEParams pp{hp.n_embd, hp.hc_count, B, hp.ple_conv_kernel, hp.ple_ngram_size, hp.rms_eps, snap_stride, tree_par_packed};
                    enc.set_pso(p_ple_gate_value);
                    enc.set_buf(buf_ple_key_n, 0, 0);
                    enc.set_buf(buf_ple_query_n, 0, 1);
                    enc.set_buf(buf_ple_val, 0, 2);
                    enc.set_buf(buf_ple_gated, 0, 3);
                    enc.set_bytes(&pp, sizeof(pp), 4);
                    enc.dispatch(MTLSizeMake(hp.hc_count, B, 1), MTLSizeMake(256, 1, 1));
                    enc_barrier(enc, true);

                    enc_rms(enc, buf_ple_gated, 0, lw.ple_norm_conv, buf_ple_norm, 0, hp.n_embd, B * hp.hc_count, hp.rms_eps, hp.hc_count);
                    enc_barrier(enc, true);

                    enc.set_pso(p_ple_dilated_conv_add);
                    enc.set_buf(buf_res_hc, 0, 0);
                    enc.set_buf(buf_ple_gated, 0, 1);
                    enc.set_buf(buf_ple_norm, 0, 2);
                    enc.set_buf(lw.ple_conv1d.buf, lw.ple_conv1d.off, 3);
                    enc.set_buf(ple_conv_state, 0, 4);
                    enc.set_buf(ple_conv_snaps ? ple_conv_snaps : ple_conv_state, 0, 5);
                    enc.set_bytes(&pp, sizeof(pp), 6);
                    enc.dispatch(MTLSizeMake((hc_dim + 255) / 256, 1, 1), MTLSizeMake(256, 1, 1));
                    enc_barrier(enc, true);
                    xn_ready = false;
                }

                // Pre-attention HC mix
                enc_hc_mix(enc, hp, buf_res_hc, 0, lw.hc_attn_norm, lw.hc_attn_down_inject,
                           lw.hc_attn_down, lw.hc_attn_up, B, true, xn_ready, true);

                // DFlash2 PostNextHcMix tap capture: layer `il` captures output of layer `il - 1` (overlaps with Q/K/V/GDN!)
                if (capture_dflash && df.active && il < 64u && df.layer_tap_idx[il] >= 0) {
                    DFlashTapParams tp{B, hp.n_embd, (uint32_t)df.target_layer_ids.size(), (uint32_t)df.layer_tap_idx[il]};
                    enc.set_pso(df.p_capture_tap);
                    enc.set_buf(buf_mixed, 0, 0);
                    enc.set_buf(df.buf_taps, 0, 1);
                    enc.set_bytes(&tp, sizeof(tp), 2);
                    enc.dispatch(MTLSizeMake(((hp.n_embd / 4u) + 63u) / 64u, B, 1), MTLSizeMake(64, 1, 1));
                }

                // Token mixer: Linear Gated DeltaNet OR Full QSA Attention
                if (hp.is_linear_layer(il)) {
                    int li = layer_to_lin[il];
                    uint32_t conv_dim = hp.ssm_group_count * hp.ssm_state_size * 2 + hp.ssm_inner_size; // 8192
                    enc_matmul(enc, lw.wqkv_z, buf_mixed, 0, buf_qkvz, 0, hp.n_embd, conv_dim + hp.ssm_inner_size, B);
                    enc_matmul(enc, lw.ssm_beta_alpha, buf_mixed, 0, buf_ba, 0, hp.n_embd, hp.ssm_dt_rank * 2, B);
                    enc_barrier(enc, true);
                    if (has_lora) {
                        enc_lora_add(enc, lw.lora_qkv_z, buf_mixed, buf_qkvz, hp.n_embd, conv_dim + hp.ssm_inner_size, B, true);
                        enc_lora_add(enc, lw.lora_ba,    buf_mixed, buf_ba,   hp.n_embd, hp.ssm_dt_rank * 2, B, true);
                    }

                    GDNParams gp{B, conv_dim, hp.ssm_group_count, hp.ssm_dt_rank, hp.ssm_state_size, hp.rms_eps,
                                 snap_stride, gdn_ssm_restore, tree_par_packed,
                                 use_gdn_tape ? 1u : 0u, gdn_replay_cnt, gdn_replay_path};
                    enc.set_pso(p_gdn_conv1d_silu_l2);
                    enc.set_buf(buf_qkvz, 0, 0);
                    enc.set_buf(lw.ssm_conv1d.buf, lw.ssm_conv1d.off, 1);
                    enc.set_buf(gdn_conv_states[li], 0, 2);
                    enc.set_buf(buf_conv_out, 0, 3);
                    enc.set_buf(gdn_conv_snaps[li] ? gdn_conv_snaps[li] : gdn_conv_states[li], 0, 4);
                    enc.set_bytes(&gp, sizeof(gp), 5);
                    enc.dispatch(MTLSizeMake(conv_dim / 128u, (B + 15) / 16, 1), MTLSizeMake(128, 1, 1));
                    if (track_gdn_decay && buf_gdn_cum_log_decay) {
                        enc.set_pso(p_gdn_accum_log_decay);
                        enc.set_buf(buf_ba, 0, 0);
                        enc.set_buf(lw.ssm_dt.buf, lw.ssm_dt.off, 1);
                        enc.set_buf(lw.ssm_a.buf, lw.ssm_a.off, 2);
                        enc.set_buf(buf_gdn_cum_log_decay, (NSUInteger)(li * 32u * sizeof(float)), 3);
                        enc.set_bytes(&B, sizeof(uint32_t), 4);
                        enc.dispatch(MTLSizeMake(1, 1, 1), MTLSizeMake(32, 1, 1));
                    }
                    enc_barrier(enc, true);

                    if (ia_deltanet_lambda > 0.0f && (size_t)li < gdn_ia_diag.size() && gdn_ia_diag[li]) {
                        enc.set_pso(p_gdn_rec_prefill_ia);
                        enc.set_buf(buf_conv_out, 0, 0);
                        enc.set_buf(buf_ba, 0, 1);
                        enc.set_buf(lw.ssm_dt.buf, lw.ssm_dt.off, 2);
                        enc.set_buf(lw.ssm_a.buf, lw.ssm_a.off, 3);
                        enc.set_buf(gdn_ssm_states[li], 0, 4);
                        enc.set_buf(buf_gdn_out, 0, 5);
                        enc.set_buf(gdn_ssm_snaps[li] ? gdn_ssm_snaps[li] : gdn_ssm_states[li], 0, 6);
                        enc.set_bytes(&gp, sizeof(gp), 7);
                        enc.set_buf(gdn_ia_diag[li], 0, 8);
                        enc.set_bytes(&ia_deltanet_lambda, sizeof(float), 9);
                    } else {
                        enc.set_pso(p_gdn_rec_prefill);
                        enc.set_buf(buf_conv_out, 0, 0);
                        enc.set_buf(buf_ba, 0, 1);
                        enc.set_buf(lw.ssm_dt.buf, lw.ssm_dt.off, 2);
                        enc.set_buf(lw.ssm_a.buf, lw.ssm_a.off, 3);
                        enc.set_buf(gdn_ssm_states[li], 0, 4);
                        enc.set_buf(buf_gdn_out, 0, 5);
                        enc.set_buf(gdn_ssm_snaps[li] ? gdn_ssm_snaps[li] : gdn_ssm_states[li], 0, 6);
                        enc.set_bytes(&gp, sizeof(gp), 7);
                        enc.set_buf(!gdn_tape[tape_in_idx].empty() ? gdn_tape[tape_in_idx][li] : gdn_ssm_states[li], 0, 8);
                        enc.set_buf(!gdn_tape[tape_out_idx].empty() ? gdn_tape[tape_out_idx][li] : gdn_ssm_states[li], 0, 9);
                    }
                    enc.dispatch(MTLSizeMake(hp.ssm_dt_rank, 8, 1), MTLSizeMake(32, 4, 1));
                    enc_barrier(enc, true);

                    enc.set_pso(p_gdn_norm_gate);
                    enc.set_buf(buf_gdn_out, 0, 0);
                    enc.set_buf(buf_qkvz, 0, 1);
                    enc.set_buf(lw.ssm_norm.buf, lw.ssm_norm.off, 2);
                    enc.set_bytes(&gp, sizeof(gp), 3);
                    enc.dispatch(MTLSizeMake(hp.ssm_dt_rank, B, 1), MTLSizeMake(128, 1, 1));
                    enc_barrier(enc, true);

                    enc_matmul(enc, lw.ssm_out, buf_gdn_out, 0, buf_block_out, 0, hp.ssm_inner_size, hp.n_embd, B);
                    if (has_lora && !lw.lora_ssm_out.empty()) {
                        enc_barrier(enc, true);
                        enc_lora_add(enc, lw.lora_ssm_out, buf_gdn_out, buf_block_out, hp.ssm_inner_size, hp.n_embd, B, true);
                    } else {
                        enc_barrier(enc, true);
                    }
                } else {
                    int qi = layer_to_qsa[il];
                    const bool is_last_layer = (il + 1u == hp.n_layer);
                    const uint32_t last_tail_need = n_logits > 0 ? n_logits : (save_last_trunk ? 1u : 0u);
                    const bool last_kv_only = is_last_layer && B > 1u && probe_layer != (int)il && !tree && last_tail_need == 0u;
                    const bool last_tail_prune = is_last_layer && B >= 16u && probe_layer != (int)il && !tree &&
                                                 last_tail_need > 0u && last_tail_need < B;
                    if (last_kv_only) {
                        // Phase 59: non-final prefill chunk on layer 39 only needs K/V/idx_pool stored in KV cache.
                        enc_qsa_layer(enc, hp, lw, qi, pos0, B, max_seq, has_lora, lora_scale, true, tree, true, 0u);
                        xn_ready = false;
                        continue;
                    }
                    if (last_tail_prune) {
                        // Phase 59: final prefill chunk on layer 39 stores K/V/idx for all B rows, then runs Q/Attn/O/MoE/HC only on the last `last_tail_need` rows.
                        enc_qsa_layer(enc, hp, lw, qi, pos0, B, max_seq, has_lora, lora_scale, true, tree, false, last_tail_need);
                        const uint32_t tok_off = B - last_tail_need;
                        const NSUInteger res_off = (NSUInteger)tok_off * hp.hc_count * hp.n_embd * sizeof(float);
                        const NSUInteger inj_off = (NSUInteger)tok_off * hp.hc_count * sizeof(float);
                        enc_hc_combine_rms(enc, hp, buf_res_hc, buf_block_out, lw.hc_ffn_norm, last_tail_need, true, res_off, inj_off);
                        enc_hc_mix(enc, hp, buf_res_hc, res_off, lw.hc_ffn_norm, lw.hc_ffn_down_inject,
                                   lw.hc_ffn_down, lw.hc_ffn_up, last_tail_need, true, true, true);
                        enc_moe_layer(cb, enc, hp, lw, last_tail_need, true);
                        if (steer_active && buf_steer_vec && steer_alpha != 0.0f &&
                            il >= steer_start_layer && il <= steer_end_layer) {
                            SteerParams sp_st{hp.n_embd, steer_alpha};
                            enc.set_pso(p_add_steer_vec);
                            enc.set_buf(buf_block_out, 0, 0);
                            enc.set_buf(buf_steer_vec, 0, 1);
                            enc.set_bytes(&sp_st, sizeof(sp_st), 2);
                            enc.dispatch(MTLSizeMake(((hp.n_embd / 4) + 63) / 64, last_tail_need, 1), MTLSizeMake(64, 1, 1));
                            enc_barrier(enc, true);
                        }
                        enc_hc_combine(enc, hp, buf_res_hc, buf_block_out, last_tail_need, true, res_off, 0);
                        xn_ready = false;
                        continue;
                    }
                    enc_qsa_layer(enc, hp, lw, qi, pos0, B, max_seq, has_lora, lora_scale, true, tree);
                }

                // Fused Post-attention HC combine + Pre-FFN RMSNorm
                enc_hc_combine_rms(enc, hp, buf_res_hc, buf_block_out, lw.hc_ffn_norm, B, true);

                // Pre-FFN HC mix -> MoE + Shared Expert -> Post-FFN HC combine (+ next layer RMSNorm when no PLE)
                enc_hc_mix(enc, hp, buf_res_hc, 0, lw.hc_ffn_norm, lw.hc_ffn_down_inject,
                           lw.hc_ffn_down, lw.hc_ffn_up, B, true, true, true);
                if (probe_layer >= 0 && (int)il == probe_layer && buf_probe_mixed) {
                    if (enc.is_m4) {
                        enc.barrier_dispatch_to_blit();
                        enc.copy_buf(buf_mixed, 0, buf_probe_mixed, 0, (NSUInteger)B * hp.n_embd * sizeof(float));
                        enc.barrier_blit_to_dispatch();
                    } else {
                        [enc.e3 endEncoding];
                        id<MTLBlitCommandEncoder> pblit = [cb blitCommandEncoder];
                        [pblit copyFromBuffer:buf_mixed sourceOffset:0 toBuffer:buf_probe_mixed destinationOffset:0
                                         size:(NSUInteger)B * hp.n_embd * sizeof(float)];
                        [pblit endEncoding];
                        enc.e3 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    }
                }
                enc_moe_layer(cb, enc, hp, lw, B, true);
                if (steer_active && buf_steer_vec && steer_alpha != 0.0f &&
                    il >= steer_start_layer && il <= steer_end_layer) {
                    SteerParams sp_st{hp.n_embd, steer_alpha};
                    enc.set_pso(p_add_steer_vec);
                    enc.set_buf(buf_block_out, 0, 0);
                    enc.set_buf(buf_steer_vec, 0, 1);
                    enc.set_bytes(&sp_st, sizeof(sp_st), 2);
                    enc.dispatch(MTLSizeMake(((hp.n_embd / 4) + 63) / 64, B, 1), MTLSizeMake(64, 1, 1));
                    enc_barrier(enc, true);
                }
                bool next_has_ple = (hp.has_ple && (il + 1u) == hp.ple_layer && engram.is_open());
                if (il + 1u < hp.n_layer && !next_has_ple) {
                    enc_hc_combine_rms(enc, hp, buf_res_hc, buf_block_out, layers[il + 1u].hc_attn_norm, B, true);
                    xn_ready = true;
                } else {
                    enc_hc_combine(enc, hp, buf_res_hc, buf_block_out, B, true);
                    xn_ready = false;
                }
                if (async_inline_ple && next_has_ple) {
                    if (enc.is_m4) {
                        if (@available(macOS 26.0, *)) {
                            [(id<MTL4ComputeCommandEncoder>)enc.e4 endEncoding];
                            id<MTL4CommandBuffer> cb0 = (id<MTL4CommandBuffer>)cur_m4_cb;
                            [cb0 endCommandBuffer];
                            id<MTL4CommandBuffer> cbs[1] = {cb0};
                            [(id<MTL4CommandQueue>)m4_queue commit:cbs count:1];

                            [(id<MTL4CommandAllocator>)m4_alloc1 reset];
                            id<MTL4CommandBuffer> cb1 = (id<MTL4CommandBuffer>)m4_cb1;
                            [cb1 beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)m4_alloc1];
                            id<MTL4ComputeCommandEncoder> e4 = [cb1 computeCommandEncoder];
                            [e4 setArgumentTable:(id<MTL4ArgumentTable>)m4_arg_table];
                            [e4 barrierAfterQueueStages:MTLStageDispatch
                                           beforeStages:MTLStageDispatch
                                      visibilityOptions:MTL4VisibilityOptionDevice];
                            cur_m4_cb = cb1;
                            enc = make_m4_enc(e4, &m4_uni_off);
                        }
                    } else {
                        [enc.e3 endEncoding];
                        [cb commit];
                        cb = [queue commandBuffer];
                        enc.e3 = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    }
                }
            }

            // 3. Final HC head mixer + LM head ONLY for the last `n_logits` tokens!
            if (n_logits > 0) {
                uint32_t start_tok = B - n_logits;
                NSUInteger res_off = (NSUInteger)start_tok * hp.hc_count * hp.n_embd * sizeof(float);
                enc_hc_mix(enc, hp, buf_res_hc, res_off, hc_head_norm, TensorRef{}, hc_head_down, hc_head_up, n_logits, false, false, true);
                const bool pruned_lm = active_vocab_prune_req && !active_vocab_ids.empty() &&
                                       output_w.type == GGMLType::Q6_K && (!has_lora || lora_output.empty());
                const uint32_t lm_n = pruned_lm ? (uint32_t)active_vocab_ids.size() : hp.vocab_size;
                if (pruned_lm) {
                    enc_lm_head_pruned(enc, hp, n_logits);
                    enc_barrier(enc, true);
                } else {
                    enc_matmul(enc, output_w, buf_mixed, 0, buf_logits, 0, hp.n_embd, hp.vocab_size, n_logits);
                    if (has_lora && !lora_output.empty()) {
                        enc_barrier(enc, true);
                        enc_lora_add(enc, lora_output, buf_mixed, buf_logits, hp.n_embd, hp.vocab_size, n_logits, true);
                    } else {
                        enc_barrier(enc, true);
                    }
                }

                enc.set_pso(p_argmax_vocab_part);
                enc.set_buf(buf_logits, 0, 0);
                enc.set_buf(buf_argmax_val, 0, 1);
                enc.set_buf(buf_argmax_idx, 0, 2);
                enc.set_buf(buf_argmax_val2, 0, 3);
                enc.set_bytes(&lm_n, sizeof(uint32_t), 4);
                enc.dispatch(MTLSizeMake(64, n_logits, 1), MTLSizeMake(256, 1, 1));
                enc_barrier(enc, true);
                enc.set_pso(pruned_lm ? p_argmax_vocab_final_mapped : p_argmax_vocab_final);
                enc.set_buf(buf_argmax_val, 0, 0);
                enc.set_buf(buf_argmax_idx, 0, 1);
                enc.set_buf(buf_argmax_val2, 0, 2);
                enc.set_buf(buf_argmax, 0, 3);
                enc.set_buf(buf_vocab_margin, 0, 4);
                if (pruned_lm) enc.set_buf(buf_active_vocab_ids, 0, 5);
                enc.dispatch(MTLSizeMake(n_logits, 1, 1), MTLSizeMake(64, 1, 1));
            }

            if (enc.is_m4) {
                if (@available(macOS 26.0, *)) {
                    if (n_logits > 0 || save_last_trunk) {
                        uint32_t n_save = n_logits > 0 ? std::min(n_logits, kMaxPldBatch) : 1u;
                        uint32_t start_tok = B - n_save;
                        size_t bytes = (size_t)n_save * hp.hc_count * hp.n_embd * sizeof(float);
                        size_t src_off = (size_t)start_tok * hp.hc_count * hp.n_embd * sizeof(float);
                        enc.barrier_dispatch_to_blit();
                        enc.copy_buf(buf_res_hc, src_off, buf_h_trunk, 0, bytes);
                    }
                    [(id<MTL4ComputeCommandEncoder>)enc.e4 endEncoding];
                    id<MTL4CommandBuffer> cbf = (id<MTL4CommandBuffer>)cur_m4_cb;
                    [cbf endCommandBuffer];
                    if (async_inline_ple) {
                        dispatch_group_wait(engram_verify_grp, DISPATCH_TIME_FOREVER);
                    }
                    id<MTL4CommandBuffer> cbs[1] = {cbf};
                    [(id<MTL4CommandQueue>)m4_queue commit:cbs count:1];
                    m4_ev_val++;
                    [(id<MTL4CommandQueue>)m4_queue signalEvent:m4_ev value:m4_ev_val];
                    [m4_ev waitUntilSignaledValue:m4_ev_val timeoutMS:60000];
                }
            } else {
                [enc.e3 endEncoding];

                // Checkpoints need the last residual even when the LM head is skipped.
                if (n_logits > 0 || save_last_trunk) {
                    uint32_t n_save = n_logits > 0 ? std::min(n_logits, kMaxPldBatch) : 1u;
                    uint32_t start_tok = B - n_save;
                    size_t bytes = (size_t)n_save * hp.hc_count * hp.n_embd * sizeof(float);
                    size_t src_off = (size_t)start_tok * hp.hc_count * hp.n_embd * sizeof(float);
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    [blit copyFromBuffer:buf_res_hc sourceOffset:src_off toBuffer:buf_h_trunk destinationOffset:0 size:bytes];
                    [blit endEncoding];
                }

                if (async_inline_ple) {
                    dispatch_group_wait(engram_verify_grp, DISPATCH_TIME_FOREVER);
                }
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
    }

    template<bool ToCkpt>
    void copy_ckpt_buffers(id<MTLBlitCommandEncoder> blit, const PrefixCheckpoint& ck, size_t n_tokens) {
        auto copy = [&](id<MTLBuffer> live, id<MTLBuffer> saved, size_t bytes,
                        size_t live_off = 0, size_t saved_off = 0) {
            if constexpr (ToCkpt) {
                [blit copyFromBuffer:live sourceOffset:live_off toBuffer:saved destinationOffset:saved_off size:bytes];
            } else {
                [blit copyFromBuffer:saved sourceOffset:saved_off toBuffer:live destinationOffset:live_off size:bytes];
            }
        };
        if (ple_conv_state && ck.ple_conv) copy(ple_conv_state, ck.ple_conv, ckpt_layout.ple_bytes);
        if (buf_h_trunk && ck.h_trunk) copy(buf_h_trunk, ck.h_trunk, ckpt_layout.h_bytes);
        if (ck.idx_raw_tail && (n_tokens & 3u) != 0) {
            const size_t ring_off = ckpt_layout.tail_ring_offset(n_tokens);
            const size_t bytes = ckpt_layout.idx_tail_bytes();
            for (size_t i = 0; i < idx_raw_k.size(); ++i) {
                if (idx_raw_k[i]) copy(idx_raw_k[i], ck.idx_raw_tail, bytes, ring_off, i * bytes);
            }
        }
        for (size_t i = 0; i < gdn_conv_states.size(); ++i) {
            copy(gdn_conv_states[i], ck.gdn_conv[i], ckpt_layout.conv_bytes);
            copy(gdn_ssm_states[i], ck.gdn_ssm[i], CkptLayout::ssm_bytes);
        }
        if (df.active && ck.df_ring_k.size() == df.num_layers) {
            for (uint32_t l = 0; l < df.num_layers; ++l) {
                copy(df.ring_k[l], ck.df_ring_k[l], ckpt_layout.df_ring_bytes);
                copy(df.ring_v[l], ck.df_ring_v[l], ckpt_layout.df_ring_bytes);
            }
        }
    }

    struct QsaSpillHeader {
        uint32_t magic = 0x51345350u; // "Q4SP"
        uint32_t n_qsa = 0;
        uint64_t n_tokens = 0;
        uint64_t k_bytes = 0;
        uint64_t v_bytes = 0;
        uint64_t p_bytes = 0;
    };

    void unlink_ckpt_qsa_spill(PrefixCheckpoint& ck) {
        if (ck.qsa_spill_fd >= 0) {
            ::close(ck.qsa_spill_fd);
            ck.qsa_spill_fd = -1;
        }
        ck.qsa_spill_tokens = 0;
        ck.qsa_spill_bytes = 0;
    }

    void release_ckpt_qsa_kv(PrefixCheckpoint& ck, bool keep_spill = false) {
        ck.qsa_kv_k.clear();
        ck.qsa_kv_v.clear();
        ck.qsa_idx_pool.clear();
        ck.qsa_kv_tokens = 0;
        ck.qsa_kv_bytes = 0;
        if (!keep_spill) unlink_ckpt_qsa_spill(ck);
    }

    size_t total_ckpt_kv_bytes(size_t skip_slot = SIZE_MAX) const {
        size_t tot = 0;
        for (size_t i = 0; i < checkpoints.size(); ++i) {
            if (i != skip_slot) tot += checkpoints[i].qsa_kv_bytes;
        }
        return tot;
    }

    bool write_qsa_buffers_to_spill_file(const std::vector<id<MTLBuffer>>& src_k,
                                         const std::vector<id<MTLBuffer>>& src_v,
                                         const std::vector<id<MTLBuffer>>& src_p,
                                         size_t n_tokens,
                                         int& out_fd,
                                         size_t& out_bytes,
                                         double& out_ms) {
        if (ckpt_spill_dir.empty() || n_tokens == 0 || !ensure_dir_exists(ckpt_spill_dir)) return false;
        std::vector<size_t> layers;
        for (size_t i = 0; i < src_k.size() && i < src_v.size(); ++i) {
            if ((int)i == mtp_qsa_idx_cfg || !src_k[i] || !src_v[i]) continue;
            layers.push_back(i);
        }
        if (layers.empty()) return false;
        const size_t k_bytes = n_tokens * ckpt_layout.k_token_bytes;
        const size_t v_bytes = n_tokens * ckpt_layout.v_token_bytes;
        size_t p_bytes = (n_tokens / 4u) * CkptLayout::idx_pool_row_bytes;
        if (p_bytes > 0) {
            for (size_t li : layers) {
                if (li >= src_p.size() || !src_p[li]) { p_bytes = 0; break; }
            }
        }
        const size_t layer_bytes = k_bytes + v_bytes + p_bytes;
        const size_t total_bytes = layers.size() * layer_bytes;
        if (total_bytes == 0) return false;

        char fname[96];
        snprintf(fname, sizeof(fname), "qsa_spill_%d_%llu.bin",
                 (int)getpid(), (unsigned long long)(++qsa_spill_seq));
        std::string path = ckpt_spill_dir + "/" + fname;
        int fd = ::open(path.c_str(), O_CREAT | O_RDWR | O_TRUNC, 0600);
        if (fd < 0) return false;
        // Immediately unlink so APFS reclaims blocks automatically on close or abnormal termination.
        ::unlink(path.c_str());
        fcntl(fd, F_NOCACHE, 1);

        auto t0 = std::chrono::steady_clock::now();
        QsaSpillHeader hdr{};
        hdr.n_qsa = (uint32_t)layers.size();
        hdr.n_tokens = (uint64_t)n_tokens;
        hdr.k_bytes = (uint64_t)k_bytes;
        hdr.v_bytes = (uint64_t)v_bytes;
        hdr.p_bytes = (uint64_t)p_bytes;
        bool ok = write_all_fd(fd, &hdr, sizeof(hdr));

        const size_t stage_cap = std::min(total_bytes, std::max(layer_bytes, size_t(64ull * 1024ull * 1024ull)));
        const size_t layers_per_batch = std::max<size_t>(1u, stage_cap / layer_bytes);
        @autoreleasepool {
            id<MTLBuffer> stage = ok ? [device newBufferWithLength:(layers_per_batch * layer_bytes)
                                                           options:MTLResourceStorageModeShared] : nil;
            if (ok && !stage) ok = false;
            for (size_t b0 = 0; ok && b0 < layers.size(); b0 += layers_per_batch) {
                const size_t b1 = std::min(layers.size(), b0 + layers_per_batch);
                const size_t batch_bytes = (b1 - b0) * layer_bytes;
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                size_t off = 0;
                for (size_t idx = b0; idx < b1; ++idx) {
                    const size_t li = layers[idx];
                    [blit copyFromBuffer:src_k[li] sourceOffset:0 toBuffer:stage destinationOffset:off size:k_bytes];
                    off += k_bytes;
                    [blit copyFromBuffer:src_v[li] sourceOffset:0 toBuffer:stage destinationOffset:off size:v_bytes];
                    off += v_bytes;
                    if (p_bytes > 0) {
                        [blit copyFromBuffer:src_p[li] sourceOffset:0 toBuffer:stage destinationOffset:off size:p_bytes];
                        off += p_bytes;
                    }
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted || !write_all_fd(fd, [stage contents], batch_bytes)) {
                    ok = false;
                }
            }
        }
        if (!ok) {
            ::close(fd);
            return false;
        }
        out_fd = fd;
        out_bytes = total_bytes;
        out_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    bool spill_ckpt_qsa_kv_to_nvme(size_t slot_idx) {
        PrefixCheckpoint& ck = checkpoints[slot_idx];
        if (ckpt_spill_dir.empty() || ck.qsa_kv_tokens == 0) return false;
        int fd = -1;
        size_t bytes = 0;
        double ms = 0.0;
        if (!write_qsa_buffers_to_spill_file(ck.qsa_kv_k, ck.qsa_kv_v, ck.qsa_idx_pool,
                                             ck.qsa_kv_tokens, fd, bytes, ms)) {
            return false;
        }
        const size_t spilled_tokens = ck.qsa_kv_tokens;
        unlink_ckpt_qsa_spill(ck);
        ck.qsa_spill_fd = fd;
        ck.qsa_spill_tokens = spilled_tokens;
        ck.qsa_spill_bytes = bytes;
        release_ckpt_qsa_kv(ck, /*keep_spill=*/true);
        fprintf(stderr, "[ckpt-spill] Spilled slot %zu (%zu tok, %.1f MB) to NVMe in %.1f ms\n",
                slot_idx, spilled_tokens, (double)bytes / (1024.0 * 1024.0), ms);
        return true;
    }

    bool restore_ckpt_qsa_kv_from_nvme(const PrefixCheckpoint& ck) {
        if (ck.qsa_spill_fd < 0 || ck.qsa_spill_tokens == 0) return false;
        std::vector<size_t> layers;
        for (size_t i = 0; i < kv_k.size() && i < kv_v.size(); ++i) {
            if ((int)i == mtp_qsa_idx_cfg || !kv_k[i] || !kv_v[i]) continue;
            layers.push_back(i);
        }
        if (layers.empty()) return false;
        int fd = ck.qsa_spill_fd;
        if (::lseek(fd, 0, SEEK_SET) != 0) return false;

        auto t0 = std::chrono::steady_clock::now();
        QsaSpillHeader hdr{};
        bool ok = read_all_fd(fd, &hdr, sizeof(hdr));
        const size_t n_tok = ck.qsa_spill_tokens;
        const size_t exp_k = n_tok * ckpt_layout.k_token_bytes;
        const size_t exp_v = n_tok * ckpt_layout.v_token_bytes;
        const size_t exp_p = (n_tok / 4u) * CkptLayout::idx_pool_row_bytes;
        if (!ok || hdr.magic != 0x51345350u || hdr.n_qsa != (uint32_t)layers.size() ||
            hdr.n_tokens != (uint64_t)n_tok || hdr.k_bytes != (uint64_t)exp_k ||
            hdr.v_bytes != (uint64_t)exp_v || (hdr.p_bytes != 0 && hdr.p_bytes != (uint64_t)exp_p)) {
            return false;
        }
        const size_t p_bytes = (size_t)hdr.p_bytes;
        const size_t layer_bytes = exp_k + exp_v + p_bytes;
        const size_t total_bytes = layers.size() * layer_bytes;
        const size_t stage_cap = std::min(total_bytes, std::max(layer_bytes, size_t(64ull * 1024ull * 1024ull)));
        const size_t layers_per_batch = std::max<size_t>(1u, stage_cap / layer_bytes);

        @autoreleasepool {
            id<MTLBuffer> stage = [device newBufferWithLength:(layers_per_batch * layer_bytes)
                                                      options:MTLResourceStorageModeShared];
            if (!stage) ok = false;
            for (size_t b0 = 0; ok && b0 < layers.size(); b0 += layers_per_batch) {
                const size_t b1 = std::min(layers.size(), b0 + layers_per_batch);
                const size_t batch_bytes = (b1 - b0) * layer_bytes;
                if (!read_all_fd(fd, [stage contents], batch_bytes)) { ok = false; break; }
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                size_t off = 0;
                for (size_t idx = b0; idx < b1; ++idx) {
                    const size_t li = layers[idx];
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:kv_k[li] destinationOffset:0 size:exp_k];
                    off += exp_k;
                    [blit copyFromBuffer:stage sourceOffset:off toBuffer:kv_v[li] destinationOffset:0 size:exp_v];
                    off += exp_v;
                    if (p_bytes > 0) {
                        if (li < idx_pool_k.size() && idx_pool_k[li]) {
                            [blit copyFromBuffer:stage sourceOffset:off toBuffer:idx_pool_k[li] destinationOffset:0 size:p_bytes];
                        }
                        off += p_bytes;
                    }
                }
                [blit endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) ok = false;
            }
        }
        if (!ok) return false;
        kv_written_hi = std::max<uint32_t>(kv_written_hi, (uint32_t)n_tok);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[ckpt-spill] Restored %zu tok (%.1f MB) from NVMe in %.1f ms\n",
                n_tok, (double)total_bytes / (1024.0 * 1024.0), ms);
        return true;
    }

    size_t compute_ckpt_qsa_kv_bytes(size_t n_tokens) const {
        if (n_tokens < 512) return 0;
        size_t n_qsa_live = 0;
        for (size_t i = 0; i < kv_k.size(); ++i) {
            if ((int)i != mtp_qsa_idx_cfg && kv_k[i] && kv_v[i]) ++n_qsa_live;
        }
        const size_t k_bytes = n_tokens * ckpt_layout.k_token_bytes;
        const size_t v_bytes = n_tokens * ckpt_layout.v_token_bytes;
        const size_t p_bytes = (n_tokens / 4u) * CkptLayout::idx_pool_row_bytes;
        return n_qsa_live * (k_bytes + v_bytes + p_bytes);
    }

    bool prepare_ckpt_qsa_kv_budget(size_t slot_idx, size_t need_bytes) {
        if (ckpt_kv_budget_bytes == 0 || need_bytes == 0 || need_bytes > ckpt_kv_budget_bytes) return false;
        while (total_ckpt_kv_bytes(slot_idx) + need_bytes > ckpt_kv_budget_bytes) {
            size_t victim = SIZE_MAX;
            for (size_t i = 0; i < checkpoints.size(); ++i) {
                if (i == slot_idx || checkpoints[i].qsa_kv_bytes == 0) continue;
                if (victim == SIZE_MAX || checkpoints[i].role > checkpoints[victim].role ||
                    (checkpoints[i].role == checkpoints[victim].role &&
                     checkpoints[i].last_used < checkpoints[victim].last_used)) victim = i;
            }
            if (victim == SIZE_MAX) break;
            if (!spill_ckpt_qsa_kv_to_nvme(victim)) {
                release_ckpt_qsa_kv(checkpoints[victim]);
            }
        }
        return total_ckpt_kv_bytes(slot_idx) + need_bytes <= ckpt_kv_budget_bytes;
    }

    bool encode_save_ckpt_qsa_kv(id<MTLBlitCommandEncoder> blit, size_t slot_idx, size_t n_tokens) {
        PrefixCheckpoint& ck = checkpoints[slot_idx];
        const size_t need_bytes = compute_ckpt_qsa_kv_bytes(n_tokens);
        if (need_bytes == 0 || total_ckpt_kv_bytes(slot_idx) + need_bytes > ckpt_kv_budget_bytes) {
            release_ckpt_qsa_kv(ck);
            return false;
        }
        const size_t k_bytes = n_tokens * ckpt_layout.k_token_bytes;
        const size_t v_bytes = n_tokens * ckpt_layout.v_token_bytes;
        const size_t p_bytes = (n_tokens / 4u) * CkptLayout::idx_pool_row_bytes;
        const size_t n_slots = kv_k.size();
        ck.qsa_kv_k.resize(n_slots, nil);
        ck.qsa_kv_v.resize(n_slots, nil);
        ck.qsa_idx_pool.resize(n_slots, nil);
        auto ensure_buf = [&](__strong id<MTLBuffer>& b, size_t bytes) -> id<MTLBuffer> {
            if (bytes == 0) { b = nil; return nil; }
            if (!b || [b length] < bytes || [b length] > bytes * 2u) {
                b = [device newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
            }
            return b;
        };
        for (size_t i = 0; i < n_slots; ++i) {
            if ((int)i == mtp_qsa_idx_cfg || !kv_k[i] || !kv_v[i]) continue;
            id<MTLBuffer> bk = ensure_buf(ck.qsa_kv_k[i], k_bytes);
            id<MTLBuffer> bv = ensure_buf(ck.qsa_kv_v[i], v_bytes);
            if (!bk || !bv) { release_ckpt_qsa_kv(ck); return false; }
            [blit copyFromBuffer:kv_k[i] sourceOffset:0 toBuffer:bk destinationOffset:0 size:k_bytes];
            [blit copyFromBuffer:kv_v[i] sourceOffset:0 toBuffer:bv destinationOffset:0 size:v_bytes];
            if (p_bytes > 0 && i < idx_pool_k.size() && idx_pool_k[i]) {
                id<MTLBuffer> bp = ensure_buf(ck.qsa_idx_pool[i], p_bytes);
                if (!bp) { release_ckpt_qsa_kv(ck); return false; }
                [blit copyFromBuffer:idx_pool_k[i] sourceOffset:0 toBuffer:bp destinationOffset:0 size:p_bytes];
            }
        }
        ck.qsa_kv_tokens = n_tokens;
        ck.qsa_kv_bytes = need_bytes;
        return true;
    }

    void save_checkpoint(size_t slot_idx, const std::vector<int32_t>& tokens, CkptRole role, bool save_qsa_kv = false) {
        if (slot_idx >= checkpoints.size()) return;
        PrefixCheckpoint& ck = checkpoints[slot_idx];
        const bool want_qsa = save_qsa_kv ||
            ((role == CkptRole::PostDecode || role == CkptRole::PinnedHeader) &&
             tokens.size() >= 1024u);

        // Lazy allocation on first save so single-turn runs pay 0 MB extra
        if (ck.gdn_ssm.empty()) {
            size_t n_lin = gdn_ssm_states.size();
            ck.gdn_conv.resize(n_lin);
            ck.gdn_ssm.resize(n_lin);
            for (size_t i = 0; i < n_lin; ++i) {
                ck.gdn_conv[i] = alloc_private(ckpt_layout.conv_bytes);
                ck.gdn_ssm[i] = alloc_private(CkptLayout::ssm_bytes);
            }
            ck.ple_conv = alloc_private(ckpt_layout.ple_bytes);
            ck.h_trunk = alloc_private(ckpt_layout.h_bytes);
            ck.idx_raw_tail = alloc_private(idx_raw_k.size() * ckpt_layout.idx_tail_bytes());
            if (df.active) {
                ck.df_ring_k.resize(df.num_layers);
                ck.df_ring_v.resize(df.num_layers);
                for (uint32_t l = 0; l < df.num_layers; ++l) {
                    ck.df_ring_k[l] = alloc_private(ckpt_layout.df_ring_bytes);
                    ck.df_ring_v[l] = alloc_private(ckpt_layout.df_ring_bytes);
                }
            }
        }

        const bool keep_existing_qsa = want_qsa && ck.tokens == tokens && ck.lora_sig == active_lora_sig &&
            (ck.qsa_kv_tokens == tokens.size() || (ck.qsa_spill_tokens == tokens.size() && ck.qsa_spill_fd >= 0));
        bool save_qsa_to_ram = false;
        bool direct_spill_qsa = false;
        if (!want_qsa && ck.tokens != tokens) {
            release_ckpt_qsa_kv(ck);
        } else if (want_qsa && !keep_existing_qsa) {
            unlink_ckpt_qsa_spill(ck);
            const size_t need_bytes = compute_ckpt_qsa_kv_bytes(tokens.size());
            if (need_bytes > 0 && prepare_ckpt_qsa_kv_budget(slot_idx, need_bytes)) {
                save_qsa_to_ram = true;
            } else if (need_bytes > 0 && !ckpt_spill_dir.empty()) {
                release_ckpt_qsa_kv(ck);
                direct_spill_qsa = true;
            } else {
                release_ckpt_qsa_kv(ck);
            }
        }

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            copy_ckpt_buffers<true>(blit, ck, tokens.size());
            if (save_qsa_to_ram) encode_save_ckpt_qsa_kv(blit, slot_idx, tokens.size());
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }

        if (direct_spill_qsa) {
            int fd = -1;
            size_t bytes = 0;
            double ms = 0.0;
            if (write_qsa_buffers_to_spill_file(kv_k, kv_v, idx_pool_k, tokens.size(), fd, bytes, ms)) {
                ck.qsa_spill_fd = fd;
                ck.qsa_spill_tokens = tokens.size();
                ck.qsa_spill_bytes = bytes;
                fprintf(stderr, "[ckpt-spill] Direct-spilled slot %zu (%zu tok, %.1f MB) to NVMe in %.1f ms\n",
                        slot_idx, tokens.size(), (double)bytes / (1024.0 * 1024.0), ms);
            }
        }

        ck.role = ck.tokens == tokens && ck.lora_sig == active_lora_sig && ck.role != CkptRole::Empty ? std::min(ck.role, role) : role;
        ck.tokens = tokens;
        ck.lora_sig = active_lora_sig;
        ck.last_used = ++ckpt_clock;
        pending_gdn_tape = {};
        if (df.active) {
            ck.df_seq_pos = df.ring_seq_pos;
            ck.df_ctx_len = df.ring_ctx_len;
            ck.df_write_head = df.ring_write_head;
        }

        if (active_lora_sig == default_lora_sig &&
            (ck.role == CkptRole::PinnedHeader || ck.role == CkptRole::ChainBase || ck.role == CkptRole::TurnBoundary)) {
            save_disk_checkpoint(slot_idx, tokens);
        }
    }

    static uint64_t fnv1a_tokens(const int32_t* toks, size_t n) {
        uint64_t h = 14695981039346656037ull;
        for (size_t i = 0; i < n; ++i) {
            uint32_t v = (uint32_t)toks[i];
            h ^= (v & 0xFFu); h *= 1099511628211ull;
            h ^= ((v >> 8) & 0xFFu); h *= 1099511628211ull;
            h ^= ((v >> 16) & 0xFFu); h *= 1099511628211ull;
            h ^= ((v >> 24) & 0xFFu); h *= 1099511628211ull;
        }
        return h;
    }

    static bool ensure_dir_exists(const std::string& dir) {
        if (dir.empty()) return false;
        std::string cur;
        for (size_t i = 0; i < dir.size(); ++i) {
            cur.push_back(dir[i]);
            if (dir[i] == '/' && cur.size() > 1) mkdir(cur.c_str(), 0755);
        }
        if (mkdir(dir.c_str(), 0755) != 0 && errno != EEXIST) return false;
        struct stat st{};
        return stat(dir.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
    }

    static bool write_all_fd(int fd, const void* data, size_t bytes) {
        const uint8_t* p = (const uint8_t*)data;
        while (bytes > 0) {
            ssize_t w = ::write(fd, p, bytes);
            if (w <= 0) return false;
            p += w;
            bytes -= (size_t)w;
        }
        return true;
    }

    static bool read_all_fd(int fd, void* data, size_t bytes) {
        uint8_t* p = (uint8_t*)data;
        while (bytes > 0) {
            ssize_t r = ::read(fd, p, bytes);
            if (r <= 0) return false;
            p += r;
            bytes -= (size_t)r;
        }
        return true;
    }

    void scan_disk_checkpoints() {
        disk_ckpts.clear();
        if (checkpoint_dir.empty()) return;
        DIR* dp = opendir(checkpoint_dir.c_str());
        if (!dp) return;
        while (struct dirent* de = readdir(dp)) {
            std::string name(de->d_name);
            if (name.size() < 6 || name.compare(name.size() - 5, 5, ".q4ck") != 0) continue;
            std::string full = checkpoint_dir + "/" + name;
            struct stat st{};
            if (stat(full.c_str(), &st) != 0 || !S_ISREG(st.st_mode)) continue;
            int fd = ::open(full.c_str(), O_RDONLY);
            if (fd < 0) continue;
            DiskCkptHeader hdr{};
            bool ok = read_all_fd(fd, &hdr, sizeof(hdr));
            ::close(fd);
            if (!ok || !valid_disk_checkpoint_header(hdr)) {
                continue;
            }
            disk_ckpts.push_back({full, hdr.n_tokens, hdr.token_hash, st.st_mtimespec});
        }
        closedir(dp);
    }

    bool valid_disk_checkpoint_header(const DiskCkptHeader& hdr) const {
        return hdr.magic == kDiskCkptMagic && hdr.version == kDiskCkptVersion &&
               hdr.kv_type == (uint32_t)kv_cache && hdr.k_head_bytes == kv_k_head_bytes_cfg &&
               hdr.v_head_bytes == kv_v_head_bytes_cfg && hdr.model_sig == model_sig &&
               hdr.n_tokens > 0 && hdr.n_tokens <= kv_max_seq_cfg && hdr.n_pools == (hdr.n_tokens >> 2);
    }

    template<bool ToDisk, bool ConvertSsm = false>
    bool transfer_disk_ckpt(int fd, id<MTLBuffer> stage, id<MTLBuffer> buffer, size_t bytes, size_t offset = 0) {
        if (bytes == 0) return true;
        if constexpr (!ToDisk) {
            if (!read_all_fd(fd, [stage contents], bytes)) return false;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBuffer> src = ToDisk ? buffer : stage;
            id<MTLBuffer> dst = ToDisk ? stage : buffer;
            if constexpr (ConvertSsm) {
                // The v2 disk format stores the recurrent state in FP16.
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:ToDisk ? p_copy_f32_to_f16 : p_copy_f16_to_f32];
                [enc setBuffer:src offset:0 atIndex:0];
                [enc setBuffer:dst offset:0 atIndex:1];
                const uint32_t elems = CkptLayout::ssm_elems;
                [enc setBytes:&elems length:sizeof(elems) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(((elems / 4u) + 255) / 256, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [enc endEncoding];
            } else {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                [blit copyFromBuffer:src sourceOffset:ToDisk ? offset : 0
                            toBuffer:dst destinationOffset:ToDisk ? 0 : offset size:bytes];
                [blit endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) return false;
        }
        if constexpr (ToDisk) return write_all_fd(fd, [stage contents], bytes);
        return true;
    }

    void save_disk_checkpoint(size_t slot_idx, const std::vector<int32_t>& tokens) {
        if (checkpoint_dir.empty() || tokens.size() < 64 || slot_idx >= checkpoints.size()) return;
        const PrefixCheckpoint& ck = checkpoints[slot_idx];
        if (ck.gdn_ssm.empty() || !ensure_dir_exists(checkpoint_dir)) return;

        const uint64_t thash = fnv1a_tokens(tokens.data(), tokens.size());
        char fname[96];
        snprintf(fname, sizeof(fname), "ckpt_%016llx_%zu_%s.q4ck",
                 (unsigned long long)thash, tokens.size(), kv_cache_format(kv_cache).tag);
        std::string final_path = checkpoint_dir + "/" + fname;
        struct stat st_exist{};
        if (stat(final_path.c_str(), &st_exist) == 0) return; // already persisted

        const size_t n_tok = tokens.size();
        const size_t n_pools = n_tok >> 2;
        const auto bytes = ckpt_layout.disk_bytes(n_tok);
        const size_t tail_bytes = ckpt_layout.idx_tail_bytes();
        const bool has_tail = ((n_tok & 3u) != 0);

        uint32_t n_qsa_trunk = 0;
        for (size_t i = 0; i < kv_k.size(); ++i) {
            if ((int)i == mtp_qsa_idx_cfg || !kv_k[i]) continue;
            n_qsa_trunk++;
        }

        id<MTLBuffer> stage = [device newBufferWithLength:bytes.stage options:MTLResourceStorageModeShared];
        if (!stage) return;

        std::string tmp_path = final_path + ".tmp";
        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_NOFOLLOW, 0600);
        if (fd < 0) return;
        fcntl(fd, F_NOCACHE, 1);
        auto blit_and_write = [&](id<MTLBuffer> src, size_t count, size_t offset = 0) {
            return transfer_disk_ckpt<true>(fd, stage, src, count, offset);
        };

        DiskCkptHeader hdr{};
        hdr.magic = kDiskCkptMagic;
        hdr.version = kDiskCkptVersion;
        hdr.kv_type = (uint32_t)kv_cache;
        hdr.n_tokens = (uint32_t)n_tok;
        hdr.n_lin = (uint32_t)ck.gdn_ssm.size();
        hdr.n_qsa_trunk = n_qsa_trunk;
        hdr.k_head_bytes = (uint32_t)kv_k_head_bytes_cfg;
        hdr.v_head_bytes = (uint32_t)kv_v_head_bytes_cfg;
        hdr.n_pools = (uint32_t)n_pools;
        hdr.token_hash = thash;
        hdr.model_sig = model_sig;

        auto t0 = std::chrono::steady_clock::now();
        bool ok = write_all_fd(fd, &hdr, sizeof(hdr))
               && write_all_fd(fd, tokens.data(), n_tok * sizeof(int32_t))
               && blit_and_write(ck.ple_conv, ckpt_layout.ple_bytes)
               && blit_and_write(ck.h_trunk, ckpt_layout.h_bytes);
        for (size_t i = 0; ok && i < ck.gdn_ssm.size(); ++i) {
            ok = blit_and_write(ck.gdn_conv[i], ckpt_layout.conv_bytes)
              && transfer_disk_ckpt<true, true>(fd, stage, ck.gdn_ssm[i], CkptLayout::ssm_f16_bytes);
        }
        for (size_t i = 0; ok && i < kv_k.size(); ++i) {
            if ((int)i == mtp_qsa_idx_cfg || !kv_k[i]) continue;
            ok = blit_and_write(kv_k[i], bytes.k)
              && blit_and_write(kv_v[i], bytes.v)
              && blit_and_write(idx_pool_k[i], bytes.pool);
            if (ok && has_tail && ck.idx_raw_tail) {
                ok = blit_and_write(ck.idx_raw_tail, tail_bytes, i * tail_bytes);
            }
        }
        ::close(fd);
        if (ok && ::rename(tmp_path.c_str(), final_path.c_str()) == 0) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            struct stat st{};
            double mb = (stat(final_path.c_str(), &st) == 0) ? ((double)st.st_size / (1024.0 * 1024.0)) : 0.0;
            fprintf(stderr, "[ckpt-disk] saved %zu tok (%.1f MB in %.0f ms) -> %s\n", n_tok, mb, ms, fname);
            disk_ckpts.push_back({final_path, (uint32_t)n_tok, thash, st.st_mtimespec});
            // Keep at most 16 checkpoints on disk (LRU prune oldest).
            if (disk_ckpts.size() > 16) {
                std::sort(disk_ckpts.begin(), disk_ckpts.end(),
                          [](const DiskCkptEntry& a, const DiskCkptEntry& b) {
                              if (a.mtime.tv_sec != b.mtime.tv_sec) return a.mtime.tv_sec < b.mtime.tv_sec;
                              return a.mtime.tv_nsec < b.mtime.tv_nsec;
                          });
                while (disk_ckpts.size() > 16) {
                    ::unlink(disk_ckpts.front().path.c_str());
                    disk_ckpts.erase(disk_ckpts.begin());
                }
            }
        } else {
            ::unlink(tmp_path.c_str());
        }
    }

    bool restore_disk_checkpoint(const Qwen4HParams& hp, const std::vector<int32_t>& prompt,
                                 size_t min_len, std::vector<int32_t>& out_tokens, bool& dirty) {
        if (checkpoint_dir.empty() || disk_ckpts.empty()) return false;
        DiskCkptEntry* best = nullptr;
        for (auto& e : disk_ckpts) {
            if (e.n_tokens <= min_len || e.n_tokens >= prompt.size()) continue;
            if (best && e.n_tokens <= best->n_tokens) continue;
            if (fnv1a_tokens(prompt.data(), e.n_tokens) == e.token_hash) {
                best = &e;
            }
        }
        if (!best) return false;

        int fd = ::open(best->path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        fcntl(fd, F_NOCACHE, 1);

        auto t0 = std::chrono::steady_clock::now();
        DiskCkptHeader hdr{};
        if (!read_all_fd(fd, &hdr, sizeof(hdr)) || !valid_disk_checkpoint_header(hdr) ||
            hdr.n_tokens != best->n_tokens || hdr.n_lin != gdn_ssm_states.size()) {
            ::close(fd);
            return false;
        }

        std::vector<int32_t> file_toks(hdr.n_tokens);
        if (!read_all_fd(fd, file_toks.data(), hdr.n_tokens * sizeof(int32_t)) ||
            std::memcmp(file_toks.data(), prompt.data(), hdr.n_tokens * sizeof(int32_t)) != 0) {
            ::close(fd);
            return false;
        }

        const auto bytes = ckpt_layout.disk_bytes(hdr.n_tokens);
        const bool has_tail = ((hdr.n_tokens & 3u) != 0);
        const size_t data_off = sizeof(hdr) + (size_t)hdr.n_tokens * sizeof(int32_t);

        dirty = true;
        ensure_kv_capacity(hp, hdr.n_tokens);
        if (hdr.n_tokens > kv_written_hi) kv_written_hi = hdr.n_tokens;
        const size_t tail_ring_off = ckpt_layout.tail_ring_offset(hdr.n_tokens);

        // Fast path: stream all buffers directly from NVMe into StorageModePrivate GPU memory
        // in ONE concurrent MTLIOCommandBuffer + ONE batched FP16->FP32 GDN unpack pass.
        bool ok = false;
        bool used_mtlio = false;
        @autoreleasepool {
            if (!io_queue) {
                MTLIOCommandQueueDescriptor* iod = [MTLIOCommandQueueDescriptor new];
                iod.type = MTLIOCommandQueueTypeConcurrent;
                iod.priority = MTLIOPriorityHigh;
                NSError* qerr = nil;
                io_queue = [device newIOCommandQueueWithDescriptor:iod error:&qerr];
            }
            if (io_queue) {
                NSError* herr = nil;
                NSURL* furl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:best->path.c_str()]];
                id<MTLIOFileHandle> fh = [device newIOFileHandleWithURL:furl error:&herr];
                const size_t n_lin = gdn_ssm_states.size();
                id<MTLBuffer> gdn_f16_packed = (fh && n_lin > 0)
                    ? [device newBufferWithLength:n_lin * CkptLayout::ssm_f16_bytes options:MTLResourceStorageModePrivate]
                    : nil;
                if (fh && (n_lin == 0 || gdn_f16_packed)) {
                    id<MTLIOCommandBuffer> iocb = [io_queue commandBuffer];
                    size_t foff = data_off;
                    auto load_buf = [&](id<MTLBuffer> dst, size_t dst_off, size_t sz) {
                        if (sz == 0) return;
                        [iocb loadBuffer:dst offset:dst_off size:sz sourceHandle:fh sourceHandleOffset:foff];
                        foff += sz;
                    };
                    load_buf(ple_conv_state, 0, ckpt_layout.ple_bytes);
                    load_buf(buf_h_trunk, 0, ckpt_layout.h_bytes);
                    for (size_t i = 0; i < n_lin; ++i) {
                        load_buf(gdn_conv_states[i], 0, ckpt_layout.conv_bytes);
                        load_buf(gdn_f16_packed, i * CkptLayout::ssm_f16_bytes, CkptLayout::ssm_f16_bytes);
                    }
                    for (size_t i = 0; i < kv_k.size(); ++i) {
                        if ((int)i == mtp_qsa_idx_cfg || !kv_k[i]) continue;
                        load_buf(kv_k[i], 0, bytes.k);
                        load_buf(kv_v[i], 0, bytes.v);
                        load_buf(idx_pool_k[i], 0, bytes.pool);
                        if (has_tail && idx_raw_k[i]) {
                            load_buf(idx_raw_k[i], tail_ring_off, ckpt_layout.idx_tail_bytes());
                        }
                    }
                    [iocb commit];
                    [iocb waitUntilCompleted];
                    if (iocb.status == MTLIOStatusComplete) {
                        id<MTLCommandBuffer> cb = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                        [enc setComputePipelineState:p_copy_f16_to_f32];
                        const uint32_t elems = CkptLayout::ssm_elems;
                        const MTLSize tg = MTLSizeMake(((elems / 4u) + 255u) / 256u, 1, 1);
                        const MTLSize th = MTLSizeMake(256, 1, 1);
                        for (size_t i = 0; i < n_lin; ++i) {
                            [enc setBuffer:gdn_f16_packed offset:i * CkptLayout::ssm_f16_bytes atIndex:0];
                            [enc setBuffer:gdn_ssm_states[i] offset:0 atIndex:1];
                            [enc setBytes:&elems length:sizeof(elems) atIndex:2];
                            [enc dispatchThreadgroups:tg threadsPerThreadgroup:th];
                        }
                        [enc endEncoding];
                        [cb commit];
                        [cb waitUntilCompleted];
                        ok = (cb.status == MTLCommandBufferStatusCompleted);
                        used_mtlio = ok;
                    }
                }
            }
        }

        if (!used_mtlio) {
            id<MTLBuffer> stage = [device newBufferWithLength:bytes.stage options:MTLResourceStorageModeShared];
            if (!stage) { ::close(fd); return false; }
            auto read_and_blit = [&](id<MTLBuffer> dst, size_t count, size_t offset = 0) {
                return transfer_disk_ckpt<false>(fd, stage, dst, count, offset);
            };
            ok = read_and_blit(ple_conv_state, ckpt_layout.ple_bytes)
              && read_and_blit(buf_h_trunk, ckpt_layout.h_bytes);
            for (size_t i = 0; ok && i < gdn_ssm_states.size(); ++i) {
                ok = read_and_blit(gdn_conv_states[i], ckpt_layout.conv_bytes)
                  && transfer_disk_ckpt<false, true>(fd, stage, gdn_ssm_states[i], CkptLayout::ssm_f16_bytes);
            }
            for (size_t i = 0; ok && i < kv_k.size(); ++i) {
                if ((int)i == mtp_qsa_idx_cfg || !kv_k[i]) continue;
                ok = read_and_blit(kv_k[i], bytes.k)
                  && read_and_blit(kv_v[i], bytes.v)
                  && read_and_blit(idx_pool_k[i], bytes.pool);
                if (ok && has_tail && idx_raw_k[i]) {
                    ok = read_and_blit(idx_raw_k[i], ckpt_layout.idx_tail_bytes(), tail_ring_off);
                }
            }
        }
        ::close(fd);
        if (!ok) return false;

        const bool touched = ::utimes(best->path.c_str(), nullptr) == 0;
        best->mtime = {time(nullptr), 0};
        struct stat st{};
        if (touched && stat(best->path.c_str(), &st) == 0) best->mtime = st.st_mtimespec;

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[ckpt-disk] restored %u tok in %.0f ms (%s) from %s\n",
                hdr.n_tokens, ms, used_mtlio ? "MTLIO" : "posix", best->path.c_str());
        if (df.active) {
            df.ring_seq_pos = hdr.n_tokens;
            df.ring_ctx_len = 0;
            df.ring_write_head = 0;
        }
        out_tokens = std::move(file_toks);
        return true;
    }

    bool restore_checkpoint(size_t slot_idx, const Qwen4HParams* hp = nullptr, bool restore_qsa_kv = false) {
        if (slot_idx >= checkpoints.size()) return false;
        PrefixCheckpoint& ck = checkpoints[slot_idx];
        if (ck.gdn_ssm.empty()) return false;
        const bool ram_qsa = (ck.qsa_kv_tokens == ck.tokens.size());
        const bool spill_qsa = (!ram_qsa && ck.qsa_spill_tokens == ck.tokens.size() && ck.qsa_spill_fd >= 0);
        if (restore_qsa_kv) {
            if ((!ram_qsa && !spill_qsa) || !hp) return false;
            ensure_kv_capacity(*hp, (uint32_t)(ck.tokens.size() + 64u));
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            copy_ckpt_buffers<false>(blit, ck, ck.tokens.size());
            if (restore_qsa_kv && ram_qsa) {
                const size_t n_tok = ck.qsa_kv_tokens;
                const size_t k_bytes = n_tok * ckpt_layout.k_token_bytes;
                const size_t v_bytes = n_tok * ckpt_layout.v_token_bytes;
                const size_t p_bytes = (n_tok / 4u) * CkptLayout::idx_pool_row_bytes;
                for (size_t i = 0; i < kv_k.size() && i < ck.qsa_kv_k.size(); ++i) {
                    if ((int)i == mtp_qsa_idx_cfg || !kv_k[i] || !ck.qsa_kv_k[i]) continue;
                    [blit copyFromBuffer:ck.qsa_kv_k[i] sourceOffset:0 toBuffer:kv_k[i] destinationOffset:0 size:k_bytes];
                    [blit copyFromBuffer:ck.qsa_kv_v[i] sourceOffset:0 toBuffer:kv_v[i] destinationOffset:0 size:v_bytes];
                    if (p_bytes > 0 && i < idx_pool_k.size() && idx_pool_k[i] && ck.qsa_idx_pool[i]) {
                        [blit copyFromBuffer:ck.qsa_idx_pool[i] sourceOffset:0 toBuffer:idx_pool_k[i] destinationOffset:0 size:p_bytes];
                    }
                }
                kv_written_hi = std::max<uint32_t>(kv_written_hi, (uint32_t)n_tok);
            }
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        if (restore_qsa_kv && spill_qsa) {
            if (!restore_ckpt_qsa_kv_from_nvme(ck)) return false;
        }
        ck.last_used = ++ckpt_clock;
        pending_gdn_tape = {};
        if (df.active) {
            df.ring_seq_pos = ck.df_seq_pos;
            df.ring_ctx_len = ck.df_ctx_len;
            df.ring_write_head = ck.df_write_head;
        }
        return true;
    }

    size_t pick_checkpoint_slot(const std::vector<int32_t>& tokens, CkptRole role,
                                const std::vector<int32_t>& kv_tokens,
                                size_t protect_slot = SIZE_MAX) const {
        if (checkpoints.empty()) return SIZE_MAX;
        for (size_t i = 0; i < checkpoints.size(); ++i) {
            if (checkpoints[i].tokens == tokens) return i;
        }
        if (role == CkptRole::PinnedHeader) {
            if (checkpoints[0].role == CkptRole::Empty || tokens.size() * 2u >= checkpoints[0].tokens.size()) {
                return 0;
            }
            return SIZE_MAX;
        }
        const size_t start = (checkpoints.size() > 1 && checkpoints[0].is_pinned()) ? 1 : 0;
        size_t best = SIZE_MAX;
        size_t oldest_dead = SIZE_MAX;
        size_t same_session_pd = SIZE_MAX;
        for (size_t i = start; i < checkpoints.size(); ++i) {
            if (i == protect_slot) continue;
            const auto& ck = checkpoints[i];
            if (ck.role == CkptRole::Empty) return i;
            const size_t ck_qsa_toks = ck.qsa_kv_tokens ? ck.qsa_kv_tokens : ck.qsa_spill_tokens;
            const bool self_contained = (ck_qsa_toks == ck.tokens.size() && ck_qsa_toks > 0);
            if (tokens.size() < 1024u && self_contained && ck_qsa_toks >= 1024u) continue;
            if (role == CkptRole::CoarsePrefill && self_contained) continue;
            if (!self_contained && !prefix_eq(kv_tokens, ck.tokens, ck.tokens.size()) &&
                (oldest_dead == SIZE_MAX || ck.last_used < checkpoints[oldest_dead].last_used)) {
                oldest_dead = i;
            }
            if (role == CkptRole::PostDecode && ck.role == CkptRole::PostDecode &&
                ck.tokens.size() < tokens.size() && prefix_eq(tokens, ck.tokens, ck.tokens.size()) &&
                (same_session_pd == SIZE_MAX || ck.tokens.size() < checkpoints[same_session_pd].tokens.size())) {
                same_session_pd = i;
            }
            if (best == SIZE_MAX || ck.role > checkpoints[best].role ||
                (ck.role == checkpoints[best].role && ck.last_used < checkpoints[best].last_used)) best = i;
        }
        if (oldest_dead != SIZE_MAX) return oldest_dead;
        if (same_session_pd != SIZE_MAX && best != SIZE_MAX && checkpoints[best].role <= CkptRole::PostDecode) {
            return same_session_pd;
        }
        return best;
    }

    void encode_restore_snapshots_blit(id<MTLBlitCommandEncoder> blit, const Qwen4HParams& hp, uint32_t snap_idx) {
        const uint32_t hc_dim = hp.hc_count * hp.n_embd;
        const uint32_t conv_dim = hp.ssm_group_count * hp.ssm_state_size * 2 + hp.ssm_inner_size;
        const size_t ple_bytes = 9ull * hc_dim * sizeof(float);
        const size_t gdn_c_bytes = 3ull * conv_dim * sizeof(float);

        if (ple_conv_state && ple_conv_snaps) {
            [blit copyFromBuffer:ple_conv_snaps sourceOffset:snap_idx * ple_bytes
                        toBuffer:ple_conv_state destinationOffset:0 size:ple_bytes];
        }
        for (size_t i = 0; i < gdn_conv_states.size(); ++i) {
            [blit copyFromBuffer:gdn_conv_snaps[i] sourceOffset:snap_idx * gdn_c_bytes
                        toBuffer:gdn_conv_states[i] destinationOffset:0 size:gdn_c_bytes];
        }
    }

    void encode_restore_snapshots_compute(id<MTLComputeCommandEncoder> enc, const Qwen4HParams& hp, uint32_t snap_idx) {
        (void)hp;
        const uint32_t gdn_s_elems = 32u * 128u * 128u;
        const size_t gdn_s_f16_bytes = (size_t)gdn_s_elems * sizeof(uint16_t);
        const uint32_t n_vec = gdn_s_elems / 4u;
        [enc setComputePipelineState:p_copy_f16_to_f32];
        for (size_t i = 0; i < gdn_ssm_states.size(); ++i) {
            [enc setBuffer:gdn_ssm_snaps[i] offset:(NSUInteger)snap_idx * gdn_s_f16_bytes atIndex:0];
            [enc setBuffer:gdn_ssm_states[i] offset:0 atIndex:1];
            [enc setBytes:&gdn_s_elems length:sizeof(uint32_t) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((n_vec + 255) / 256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    // Flush deferred snapshot rollback, deferred GDN tape fold, and/or h_trunk[slot]->h_trunk[0] copy on loop exit.
    void flush_pending_mtp_state(const Qwen4HParams& hp, int restore_snap_idx, uint32_t h_trunk_slot) {
        if (restore_snap_idx < 0 && h_trunk_slot == 0 && !pending_gdn_tape.active) return;
        const size_t h_bytes = (size_t)hp.hc_count * hp.n_embd * sizeof(float);
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (restore_snap_idx >= 0 || (h_trunk_slot > 0 && buf_h_trunk)) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                if (restore_snap_idx >= 0) {
                    encode_restore_snapshots_blit(blit, hp, (uint32_t)restore_snap_idx);
                }
                if (h_trunk_slot > 0 && buf_h_trunk) {
                    [blit copyFromBuffer:buf_h_trunk sourceOffset:(NSUInteger)h_trunk_slot * h_bytes
                                toBuffer:buf_h_trunk destinationOffset:0 size:h_bytes];
                }
                [blit endEncoding];
            }
            if (pending_gdn_tape.active && pending_gdn_tape.replay_count > 0u && !gdn_tape[gdn_tape_ping].empty()) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                uint32_t rinfo[2] = {pending_gdn_tape.replay_count, pending_gdn_tape.replay_path};
                [enc setComputePipelineState:p_gdn_tape_fold];
                for (size_t i = 0; i < gdn_ssm_states.size(); ++i) {
                    [enc setBuffer:gdn_ssm_states[i] offset:0 atIndex:0];
                    [enc setBuffer:gdn_tape[gdn_tape_ping][i] offset:0 atIndex:1];
                    [enc setBytes:rinfo length:sizeof(rinfo) atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                }
                [enc endEncoding];
                pending_gdn_tape = {};
            } else if (restore_snap_idx >= 0 && !gdn_ssm_snaps.empty() && gdn_ssm_snaps[0] != nil) {
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                encode_restore_snapshots_compute(enc, hp, (uint32_t)restore_snap_idx);
                [enc endEncoding];
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
    }

    // Chained single-command-buffer MTP draft: folds any pending GDN/PLE rollback and uses FR-Spec pruned LM head.
    // Writes top1-top2 logit margins to out_margins (if non-null) for confidence-gated verify pruning.
    void run_mtp_draft_chain(const Qwen4HParams& hp, int32_t seed_tok, uint32_t pos0,
                             uint32_t max_seq, int n_draft, int restore_snap_idx,
                             uint32_t h_trunk_slot, uint32_t draft_n_extra, int32_t* out_batch,
                             float* out_margins = nullptr) {
        const LayerWeights& lw = layers[hp.n_layer];
        const int mtp_qsa_idx = layer_to_qsa[hp.n_layer];
        const uint32_t hc = hp.hc_count;
        const uint32_t hc_dim = hc * hp.n_embd;
        const NSUInteger h_trunk_off = (NSUInteger)h_trunk_slot * hc_dim * sizeof(float);
        const bool use_fr_spec = (output_w.type == GGMLType::Q6_K && hp.vocab_size > kDraftVocabBase);

        int32_t* tok_buf = (int32_t*)[buf_mtp_tok contents];
        tok_buf[0] = seed_tok;
        float* margin_buf = (float*)[buf_mtp_margin contents];
        for (int k = 0; k < n_draft; ++k) margin_buf[k] = 10.0f;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (restore_snap_idx >= 0) {
                id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                encode_restore_snapshots_blit(blit, hp, (uint32_t)restore_snap_idx);
                [blit endEncoding];
            }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (restore_snap_idx >= 0 && !pending_gdn_tape.active && !gdn_ssm_snaps.empty() && gdn_ssm_snaps[0] != nil) {
                encode_restore_snapshots_compute(enc, hp, (uint32_t)restore_snap_idx);
            }

            for (int k = 0; k < n_draft; ++k) {
                id<MTLBuffer> h_src = (k == 0) ? buf_h_trunk : buf_res_hc;
                NSUInteger h_src_off = (k == 0) ? h_trunk_off : 0;
                MTPFuseParams mfp{hp.n_embd, hc, (uint32_t)tok_embd.type, hp.rms_eps};
                [enc setComputePipelineState:p_mtp_fuse_embed_norms];
                [enc setBuffer:tok_embd.buf offset:tok_embd.off atIndex:0];
                [enc setBuffer:buf_mtp_tok offset:(NSUInteger)k * sizeof(int32_t) atIndex:1];
                [enc setBuffer:h_src offset:h_src_off atIndex:2];
                [enc setBuffer:lw.nextn_enorm.buf offset:lw.nextn_enorm.off atIndex:3];
                [enc setBuffer:lw.nextn_hnorm.buf offset:lw.nextn_hnorm.off atIndex:4];
                [enc setBuffer:buf_mtp_eh offset:0 atIndex:5];
                [enc setBytes:&mfp length:sizeof(mfp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(2, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                enc_barrier(enc, true);

                enc_matmul(enc, lw.nextn_eh_proj, buf_mtp_eh, 0, buf_res_hc, 0, 2 * hp.n_embd, hp.n_embd, hc);
                enc_barrier(enc, true);

                enc_hc_mix(enc, hp, buf_res_hc, 0, lw.hc_attn_norm, lw.hc_attn_down_inject,
                           lw.hc_attn_down, lw.hc_attn_up, 1, true, false, true);
                enc_qsa_layer(enc, hp, lw, mtp_qsa_idx, (uint32_t)k, 1, kMaxDraft, false, 0.0f, true);
                enc_hc_combine_rms(enc, hp, buf_res_hc, buf_block_out, lw.hc_ffn_norm, 1, true);

                enc_hc_mix(enc, hp, buf_res_hc, 0, lw.hc_ffn_norm, lw.hc_ffn_down_inject,
                           lw.hc_ffn_down, lw.hc_ffn_up, 1, true, true, true);
                { ComputeEnc ce(enc); enc_moe_layer(cb, ce, hp, lw, 1, true); enc = ce.e3; }
                enc_hc_combine_rms(enc, hp, buf_res_hc, buf_block_out, lw.nextn_hc_head_norm, 1, true);

                enc_hc_mix(enc, hp, buf_res_hc, 0, lw.nextn_hc_head_norm, TensorRef{},
                           lw.nextn_hc_head_down, lw.nextn_hc_head_up, 1, false, true, true);
                if (use_fr_spec) {
                    enc_matmul(enc, output_w, buf_mixed, 0, buf_logits, 0, hp.n_embd, kDraftVocabBase, 1);
                    if (draft_n_extra > 0) {
                        MatMulParams ep_idx{hp.n_embd, draft_n_extra, 1u, 1.0f};
                        [enc setComputePipelineState:p_mv_q6_k_idx];
                        [enc setBuffer:output_w.buf offset:output_w.off atIndex:0];
                        [enc setBuffer:buf_mixed offset:0 atIndex:1];
                        [enc setBuffer:buf_draft_extra_ids offset:0 atIndex:2];
                        [enc setBuffer:buf_logits offset:(NSUInteger)kDraftVocabBase * sizeof(float) atIndex:3];
                        [enc setBytes:&ep_idx length:sizeof(ep_idx) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((draft_n_extra + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    }
                    enc_barrier(enc, true);
                    uint32_t base_n = kDraftVocabBase;
                    uint32_t total_n = kDraftVocabBase + draft_n_extra;
                    [enc setComputePipelineState:p_argmax_draft_part];
                    [enc setBuffer:buf_logits offset:0 atIndex:0];
                    [enc setBuffer:buf_argmax_val offset:0 atIndex:1];
                    [enc setBuffer:buf_argmax_idx offset:0 atIndex:2];
                    [enc setBuffer:buf_argmax_val2 offset:0 atIndex:3];
                    [enc setBytes:&total_n length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_barrier(enc, true);
                    [enc setComputePipelineState:p_argmax_draft_final];
                    [enc setBuffer:buf_argmax_val offset:0 atIndex:0];
                    [enc setBuffer:buf_argmax_idx offset:0 atIndex:1];
                    [enc setBuffer:buf_argmax_val2 offset:0 atIndex:2];
                    [enc setBuffer:buf_draft_extra_ids offset:0 atIndex:3];
                    [enc setBuffer:buf_mtp_tok offset:(NSUInteger)(k + 1) * sizeof(int32_t) atIndex:4];
                    [enc setBuffer:buf_mtp_margin offset:(NSUInteger)k * sizeof(float) atIndex:5];
                    [enc setBytes:&base_n length:sizeof(uint32_t) atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    enc_matmul(enc, output_w, buf_mixed, 0, buf_logits, 0, hp.n_embd, hp.vocab_size, 1);
                    enc_barrier(enc, true);
                    [enc setComputePipelineState:p_argmax_vocab_part];
                    [enc setBuffer:buf_logits offset:0 atIndex:0];
                    [enc setBuffer:buf_argmax_val offset:0 atIndex:1];
                    [enc setBuffer:buf_argmax_idx offset:0 atIndex:2];
                    [enc setBuffer:buf_argmax_val2 offset:0 atIndex:3];
                    [enc setBytes:&hp.vocab_size length:sizeof(uint32_t) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    enc_barrier(enc, true);
                    [enc setComputePipelineState:p_argmax_vocab_final];
                    [enc setBuffer:buf_argmax_val offset:0 atIndex:0];
                    [enc setBuffer:buf_argmax_idx offset:0 atIndex:1];
                    [enc setBuffer:buf_argmax_val2 offset:0 atIndex:2];
                    [enc setBuffer:buf_mtp_tok offset:(NSUInteger)(k + 1) * sizeof(int32_t) atIndex:3];
                    [enc setBuffer:buf_mtp_margin offset:(NSUInteger)k * sizeof(float) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                }
                if (k + 1 < n_draft) enc_barrier(enc, true);
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        std::memcpy(out_batch, tok_buf, (size_t)(1 + n_draft) * sizeof(int32_t));
        if (out_margins) std::memcpy(out_margins, margin_buf, (size_t)n_draft * sizeof(float));
    }

    bool load_dflash(const std::string& dir, uint32_t max_batch, const Qwen4HParams& hp) {
        std::string cfg_path = dir + "/config.json";
        std::string st_path  = dir + "/model.safetensors";

        std::ifstream cf(cfg_path);
        if (!cf.is_open()) {
            fprintf(stderr, "[dflash] Failed to open %s\n", cfg_path.c_str());
            return false;
        }
        std::stringstream ss;
        ss << cf.rdbuf();
        JsonValue jcfg;
        if (!JsonValue::parse(ss.str(), jcfg) || !jcfg.is_object()) {
            fprintf(stderr, "[dflash] Invalid JSON in %s\n", cfg_path.c_str());
            return false;
        }

        auto get_u32 = [](const JsonValue* obj, const char* k, uint32_t def) -> uint32_t {
            if (!obj) return def;
            const JsonValue* v = obj->find(k);
            return (v && v->is_number()) ? (uint32_t)v->num : def;
        };
        auto get_f32 = [](const JsonValue* obj, const char* k, float def) -> float {
            if (!obj) return def;
            const JsonValue* v = obj->find(k);
            return (v && v->is_number()) ? (float)v->num : def;
        };

        const JsonValue* dcfg = jcfg.find("dflash_config");
        df.hidden_size       = get_u32(&jcfg, "hidden_size", 2048);
        df.num_layers        = get_u32(&jcfg, "num_hidden_layers", 5);
        df.intermediate_size = get_u32(&jcfg, "intermediate_size", 6144);
        df.n_head            = get_u32(&jcfg, "num_attention_heads", 16);
        df.n_head_kv         = get_u32(&jcfg, "num_key_value_heads", 2);
        df.head_dim          = get_u32(&jcfg, "head_dim", 128);
        df.sliding_window    = get_u32(&jcfg, "sliding_window", 2048);
        df.block_size        = get_u32(dcfg, "block_size", get_u32(&jcfg, "block_size", 8));
        df.mask_token_id     = get_u32(dcfg, "mask_token_id", 248077);
        df.conv_group_size   = get_u32(dcfg, "conv_group_size", 16);
        df.num_groups        = df.hidden_size / std::max<uint32_t>(1u, df.conv_group_size);
        df.selector_rank     = get_u32(dcfg, "selector_rank", 256);
        df.selector_top_k    = get_u32(dcfg, "selector_top_k", 16);
        df.rope_theta        = get_f32(&jcfg, "rope_theta", 10000000.0f);
        df.rms_eps           = get_f32(&jcfg, "rms_norm_eps", 1e-6f);
        df.output_multiplier = get_f32(dcfg, "output_multiplier", 1.0f);
        df.max_ctx           = (df.sliding_window > df.block_size) ? (df.sliding_window - df.block_size) : 2040u;

        df.target_layer_ids.clear();
        for (int& v : df.layer_tap_idx) v = -1;
        if (dcfg) {
            if (const JsonValue* tl = dcfg->find("target_layer_ids"); tl && tl->is_array()) {
                for (const auto& item : tl->arr) {
                    if (item.is_number()) df.target_layer_ids.push_back((uint32_t)item.num);
                }
            }
        }
        if (df.target_layer_ids.empty() || df.hidden_size != hp.n_embd || df.head_dim != 128 ||
            df.block_size != kMaxDflashBatch || df.selector_top_k != 16 || df.selector_rank != 256) {
            fprintf(stderr, "[dflash] Unsupported config: H=%u head_dim=%u block=%u topk=%u rank=%u taps=%zu\n",
                    df.hidden_size, df.head_dim, df.block_size, df.selector_top_k, df.selector_rank, df.target_layer_ids.size());
            return false;
        }
        for (size_t i = 0; i < df.target_layer_ids.size(); ++i) {
            uint32_t cap_layer = df.target_layer_ids[i] + 1u; // PostNextHcMix: layer il captures output of layer il-1
            if (cap_layer >= hp.n_layer || cap_layer >= 64u) {
                fprintf(stderr, "[dflash] Invalid tap target layer %u\n", df.target_layer_ids[i]);
                return false;
            }
            df.layer_tap_idx[cap_layer] = (int)i;
        }

        struct SafetensorsHeader {
            JsonValue tensors;
            size_t file_size = 0;
            size_t data_start = 0;
        };
        auto map_weights = [&](const std::string& path, bool optional, int& fd, uint8_t*& mapped,
                               size_t& mapped_len, __strong id<MTLBuffer>& weights, SafetensorsHeader& header) {
            fd = ::open(path.c_str(), O_RDONLY);
            if (fd < 0 && optional && errno == ENOENT) return true;
            struct stat st{};
            if (fd < 0 || fstat(fd, &st) != 0 || st.st_size < 16) {
                fprintf(stderr, "[dflash] Cannot read safetensors file: %s\n", path.c_str());
                return false;
            }
            header.file_size = (size_t)st.st_size;
            const size_t page_size = (size_t)getpagesize();
            mapped_len = (header.file_size + page_size - 1u) & ~(page_size - 1u);
            void* ptr = mmap(nullptr, mapped_len, PROT_READ, MAP_SHARED, fd, 0);
            if (ptr == MAP_FAILED) {
                fprintf(stderr, "[dflash] mmap failed for %s\n", path.c_str());
                return false;
            }
            madvise(ptr, mapped_len, MADV_WILLNEED);
            mapped = (uint8_t*)ptr;
            uint64_t header_len = 0;
            std::memcpy(&header_len, mapped, sizeof(header_len));
            if (header_len > header.file_size - sizeof(header_len) ||
                !JsonValue::parse(std::string((const char*)mapped + sizeof(header_len), (size_t)header_len),
                                  header.tensors) || !header.tensors.is_object()) {
                fprintf(stderr, "[dflash] Invalid safetensors header: %s\n", path.c_str());
                return false;
            }
            header.data_start = sizeof(header_len) + (size_t)header_len;
            weights = [device newBufferWithBytesNoCopy:mapped length:mapped_len
                                              options:MTLResourceStorageModeShared deallocator:nil];
            if (!weights) fprintf(stderr, "[dflash] Cannot wrap zero-copy Metal buffer for %s\n", path.c_str());
            else track_m4(weights);
            return weights != nil;
        };
        SafetensorsHeader base_header, fallback_header;
        const char* force_bf16 = std::getenv("QWEN4_DFLASH_BF16");
        const char* force_q4k  = std::getenv("QWEN4_DFLASH_Q4K");
        const char* force_q8   = std::getenv("QWEN4_DFLASH_Q8");
        const bool use_bf16 = force_bf16 && std::strcmp(force_bf16, "1") == 0;
        const bool want_q4k = !use_bf16 && (!force_q8 || std::strcmp(force_q8, "1") != 0) &&
                              (!force_q4k || std::strcmp(force_q4k, "0") != 0);
        bool loaded_q4k = false;
        if (want_q4k &&
            !map_weights(dir + "/model.q4_k.safetensors", true, df.fd, df.mapped, df.mapped_len,
                         df.weight_buf, base_header)) {
            df.close();
            return false;
        }
        loaded_q4k = (df.weight_buf != nil);
        if (!use_bf16 && df.weight_buf == nil &&
            !map_weights(dir + "/model.q8_0.safetensors", true, df.fd, df.mapped, df.mapped_len,
                         df.weight_buf, base_header)) {
            df.close();
            return false;
        }
        const bool has_q8_file = df.weight_buf != nil;
        const bool needs_companion = has_q8_file && !base_header.tensors.find("hidden_norm.weight");
        if ((!has_q8_file &&
             !map_weights(st_path, false, df.fd, df.mapped, df.mapped_len, df.weight_buf, base_header)) ||
            (needs_companion &&
             !map_weights(st_path, false, df.fd2, df.mapped2, df.mapped_len2, df.weight_buf2, fallback_header))) {
            df.close();
            return false;
        }

        size_t q8_tensors = 0;
        auto bind_st = [&](const std::string& name, uint32_t K = 0, uint32_t N = 0) -> TensorRef {
            const JsonValue* base_meta = base_header.tensors.find(name);
            const auto& header = base_meta ? base_header : fallback_header;
            const JsonValue* meta = base_meta ? base_meta : fallback_header.tensors.find(name);
            if (!meta) {
                fprintf(stderr, "[dflash] Missing safetensors tensor: %s\n", name.c_str());
                return {};
            }
            const JsonValue* offsets = meta->find("data_offsets");
            const double off0 = offsets && offsets->is_array() && offsets->arr.size() == 2
                ? offsets->arr[0].as_number(-1) : -1;
            const double off1 = off0 >= 0 ? offsets->arr[1].as_number(-1) : -1;
            if (!(off0 >= 0 && off1 > off0 && off1 <= header.file_size - header.data_start) ||
                std::floor(off0) != off0 || std::floor(off1) != off1) {
                fprintf(stderr, "[dflash] Invalid safetensors offsets: %s\n", name.c_str());
                return {};
            }
            const JsonValue* dtype = meta->find("dtype");
            const std::string dt = dtype ? dtype->as_string() : "BF16";
            TensorRef r;
            r.buf = base_meta ? df.weight_buf : df.weight_buf2;
            if (K > 0 && (dt == "Q8_0" || dt == "Q4_K" || dt == "Q5_K")) {
                GGMLType qt = (dt == "Q4_K") ? GGMLType::Q4_K : ((dt == "Q5_K") ? GGMLType::Q5_K : GGMLType::Q8_0);
                const size_t expected = ggml_row_bytes(qt, K) * N;
                if (K % ggml_block_size(qt) != 0 || off1 - off0 != expected) {
                    fprintf(stderr, "[dflash] Invalid %s tensor %s: K=%u bytes=%.0f expected=%zu\n",
                            dt.c_str(), name.c_str(), K, off1 - off0, expected);
                    return {};
                }
                r.type = qt;
                ++q8_tensors;
            } else {
                r.type = (dt == "F16") ? GGMLType::F16 : ((dt == "F32") ? GGMLType::F32 : GGMLType::BF16);
            }
            r.off = header.data_start + (size_t)off0;
            return r;
        };

        const uint32_t H = df.hidden_size;
        const uint32_t q_dim = df.n_head * df.head_dim;
        const uint32_t proj_dim = 4u * df.num_groups;
        const size_t n_taps = df.target_layer_ids.size();
        const uint32_t kv_dim = df.n_head_kv * df.head_dim;
        auto bind_req = [&](auto& owner, const auto& descs, const std::string& prefix) {
            bool valid = true;
            for (const auto& desc : descs) {
                TensorRef& tensor = owner.*desc.member;
                tensor = bind_st(prefix + desc.name, desc.K, desc.N);
                valid &= tensor.valid();
            }
            return valid;
        };
        const DFlashTensorDesc<DFlashState> model_tensors[] = {
            {&DFlashState::fc, "fc.weight", (uint32_t)n_taps * H, H},
            {&DFlashState::hidden_norm, "hidden_norm.weight"},
            {&DFlashState::norm, "norm.weight"},
            {&DFlashState::sel_hidden_proj, "candidate_selector.hidden_projection.weight", H, df.selector_rank},
            {&DFlashState::sel_pred_cb, "candidate_selector.predecessor_codebook"},
            {&DFlashState::sel_succ_cb, "candidate_selector.successor_codebook"},
        };
        if (!bind_req(df, model_tensors, "")) {
            df.close();
            return false;
        }

        const DFlashTensorDesc<DFlashLayerWeights> layer_tensors[] = {
            {&DFlashLayerWeights::input_ln, "input_layernorm.weight"},
            {&DFlashLayerWeights::post_attn_ln, "post_attention_layernorm.weight"},
            {&DFlashLayerWeights::attn_conv_base, "attention_conv.base_kernel"},
            {&DFlashLayerWeights::attn_conv_proj, "attention_conv.kernel_projection.weight", H, proj_dim},
            {&DFlashLayerWeights::mlp_conv_base, "mlp_conv.base_kernel"},
            {&DFlashLayerWeights::mlp_conv_proj, "mlp_conv.kernel_projection.weight", H, proj_dim},
            {&DFlashLayerWeights::wq, "self_attn.q_proj.weight", H, q_dim},
            {&DFlashLayerWeights::wk, "self_attn.k_proj.weight", H, kv_dim},
            {&DFlashLayerWeights::wv, "self_attn.v_proj.weight", H, kv_dim},
            {&DFlashLayerWeights::wo, "self_attn.o_proj.weight", q_dim, H},
            {&DFlashLayerWeights::q_norm, "self_attn.q_norm.weight"},
            {&DFlashLayerWeights::k_norm, "self_attn.k_norm.weight"},
            {&DFlashLayerWeights::w_gate, "mlp.gate_proj.weight", H, df.intermediate_size},
            {&DFlashLayerWeights::w_up, "mlp.up_proj.weight", H, df.intermediate_size},
            {&DFlashLayerWeights::w_down, "mlp.down_proj.weight", df.intermediate_size, H},
        };
        df.layers.resize(df.num_layers);
        for (uint32_t l = 0; l < df.num_layers; ++l) {
            std::string p = "layers." + std::to_string(l) + ".";
            if (!bind_req(df.layers[l], layer_tensors, p)) {
                df.close();
                return false;
            }
        }

        static constexpr PipeDesc<DFlashState> pipes[] = {
            PIPE_DESC(DFlashState, p_capture_tap, "dflash_capture_tap"),
            PIPE_DESC(DFlashState, p_rms_norm_bf16, "rms_norm_bf16"),
            PIPE_DESC(DFlashState, p_grouped_conv, "dflash_grouped_conv"),
            PIPE_DESC(DFlashState, p_ctx_kv_store, "dflash_ctx_kv_store"),
            PIPE_DESC(DFlashState, p_block_qkv_prep, "dflash_block_qkv_prep"),
            PIPE_DESC(DFlashState, p_ring_attn, "dflash_ring_attn"),
            PIPE_DESC(DFlashState, p_topk16_part, "dflash_topk16_part"),
            PIPE_DESC(DFlashState, p_topk16_final, "dflash_topk16_final"),
            PIPE_DESC(DFlashState, p_bilinear_pair, "dflash_bilinear_pair"),
            PIPE_DESC(DFlashState, p_q6_k_indexed, "matmul_q6_k_indexed"),
        };
        if (!make_pipes(df, pipes)) {
            df.close();
            return false;
        }

        const size_t ring_bytes = (size_t)df.n_head_kv * df.max_ctx * df.head_dim * sizeof(uint16_t);
        df.buf_taps = alloc_private((size_t)max_batch * n_taps * df.hidden_size * sizeof(float));
        df.ring_k.resize(df.num_layers);
        df.ring_v.resize(df.num_layers);
        for (uint32_t l = 0; l < df.num_layers; ++l) {
            df.ring_k[l] = alloc_private(ring_bytes);
            df.ring_v[l] = alloc_private(ring_bytes);
        }
        df.buf_ctx_proj  = alloc_private((size_t)max_batch * df.hidden_size * sizeof(float));
        df.buf_ctx_h     = alloc_private((size_t)max_batch * df.hidden_size * sizeof(float));
        const size_t ctx_bytes = (size_t)df.num_layers * max_batch * kv_dim * sizeof(float);
        df.buf_ctx_k     = alloc_private(ctx_bytes);
        df.buf_ctx_v     = alloc_private(ctx_bytes);

        const size_t B = df.block_size;
        const size_t S = df.block_size - 1u;
        df.buf_toks        = alloc_shared(B * sizeof(int32_t));
        df.buf_h           = alloc_private(B * df.hidden_size * sizeof(float));
        df.buf_x           = alloc_private(B * df.hidden_size * sizeof(float));
        df.buf_cx          = alloc_private(B * df.hidden_size * sizeof(float));
        df.buf_conv_proj   = alloc_private(B * 4u * df.num_groups * sizeof(float));
        df.buf_q           = alloc_private(B * df.n_head * df.head_dim * sizeof(float));
        df.buf_k           = alloc_private(B * kv_dim * sizeof(float));
        df.buf_v           = alloc_private(B * kv_dim * sizeof(float));
        df.buf_q_rot       = alloc_private(B * df.n_head * df.head_dim * sizeof(float));
        df.buf_k_blk       = alloc_private(B * kv_dim * sizeof(uint16_t));
        df.buf_v_blk       = alloc_private(B * kv_dim * sizeof(uint16_t));
        df.buf_attn        = alloc_private(B * df.hidden_size * sizeof(float));
        df.buf_out         = alloc_private(B * df.hidden_size * sizeof(float));
        df.buf_gate        = alloc_private(B * df.intermediate_size * sizeof(float));
        df.buf_up          = alloc_private(B * df.intermediate_size * sizeof(float));
        df.buf_h_proj      = alloc_private(S * df.selector_rank * sizeof(float));
        df.buf_logits_tail = alloc_private(S * 512u * sizeof(float));
        df.buf_logits_extra = alloc_private(S * kDraftVocabMaxExtra * sizeof(float));
        df.buf_part_val    = alloc_private(S * 64u * 16u * sizeof(float));
        df.buf_part_idx    = alloc_private(S * 64u * 16u * sizeof(uint32_t));
        df.buf_cand_ids    = alloc_shared(S * 16u * sizeof(uint32_t));
        df.buf_unary       = alloc_shared(S * 16u * sizeof(float));
        df.buf_pair        = alloc_shared(S * 16u * 16u * sizeof(float));

        df.active = true;
        const char* weight_mode = loaded_q4k ? "single-file Q4_K/Q8_0"
            : (needs_companion ? "companion Q8_0" : (has_q8_file ? "single-file Q8_0" : "BF16"));
        const size_t mapped_bytes = df.mapped_len + df.mapped_len2;
        fprintf(stderr, "[dflash] Loaded %u-layer drafter (%s, %zu quant tensors, zero-copy %.1f MB, block=%u, window=%u, taps=%zu)\n",
                df.num_layers, weight_mode, q8_tensors, (double)mapped_bytes / 1e6,
                df.block_size, df.sliding_window, n_taps);
        return true;
    }

    void enc_dflash_rms_bf16(const ComputeEnc& enc, id<MTLBuffer> X, NSUInteger x_off,
                             const TensorRef& W, id<MTLBuffer> Y, NSUInteger y_off,
                             uint32_t dim, uint32_t n_rows) {
        RMSParams rp{dim, n_rows, df.rms_eps, 1u};
        enc.set_pso(df.p_rms_norm_bf16);
        enc.set_buf(X, x_off, 0);
        enc.set_buf(W.buf, W.off, 1);
        enc.set_buf(Y, y_off, 2);
        enc.set_bytes(&rp, sizeof(rp), 3);
        enc.dispatch(MTLSizeMake(n_rows, 1, 1), MTLSizeMake(256, 1, 1));
    }

    void enc_dflash_append_context(const ComputeEnc& enc, uint32_t tap_skip, uint32_t n_tok, uint32_t start_pos) {
        if (!df.active || n_tok == 0) return;
        const uint32_t n_taps = (uint32_t)df.target_layer_ids.size();
        const uint32_t tap_w  = n_taps * df.hidden_size;
        const uint32_t kv_dim = df.n_head_kv * df.head_dim;
        NSUInteger tap_off = (NSUInteger)tap_skip * tap_w * sizeof(float);

        enc_matmul(enc, df.fc, df.buf_taps, tap_off, df.buf_ctx_proj, 0, tap_w, df.hidden_size, n_tok);
        enc_barrier(enc, true);
        enc_dflash_rms_bf16(enc, df.buf_ctx_proj, 0, df.hidden_norm, df.buf_ctx_h, 0, df.hidden_size, n_tok);
        enc_barrier(enc, true);

        DFlashKVParams kp{n_tok, df.n_head, df.n_head_kv, df.head_dim, start_pos, df.ring_write_head, df.max_ctx,
                          df.rope_theta, df.rms_eps};
        const size_t layer_bytes = (size_t)n_tok * kv_dim * sizeof(float);
        for (uint32_t l = 0; l < df.num_layers; ++l) {
            const auto& lw = df.layers[l];
            enc_matmul(enc, lw.wk, df.buf_ctx_h, 0, df.buf_ctx_k, l * layer_bytes, df.hidden_size, kv_dim, n_tok);
            enc_matmul(enc, lw.wv, df.buf_ctx_h, 0, df.buf_ctx_v, l * layer_bytes, df.hidden_size, kv_dim, n_tok);
        }
        enc_barrier(enc, true);
        for (uint32_t l = 0; l < df.num_layers; ++l) {
            const auto& lw = df.layers[l];
            enc.set_pso(df.p_ctx_kv_store);
            enc.set_buf(df.buf_ctx_k, l * layer_bytes, 0);
            enc.set_buf(df.buf_ctx_v, l * layer_bytes, 1);
            enc.set_buf(lw.k_norm.buf, lw.k_norm.off, 2);
            enc.set_buf(df.ring_k[l], 0, 3);
            enc.set_buf(df.ring_v[l], 0, 4);
            enc.set_bytes(&kp, sizeof(kp), 5);
            enc.dispatch(MTLSizeMake(df.n_head_kv, n_tok, 1), MTLSizeMake(128, 1, 1));
        }
        enc_barrier(enc, true);

        df.ring_seq_pos = start_pos + n_tok;
        df.ring_ctx_len = std::min<uint32_t>(df.max_ctx, df.ring_ctx_len + n_tok);
        df.ring_write_head = (df.ring_write_head + n_tok) % df.max_ctx;
    }

    void dflash_append_context_sync(uint32_t tap_skip, uint32_t n_tok, uint32_t start_pos) {
        if (!df.active || n_tok == 0) return;
        @autoreleasepool {
            if (use_metal4) {
                sync_m4_residency();
                if (@available(macOS 26.0, *)) {
                    uint32_t uni_off = 0;
                    [(id<MTL4CommandAllocator>)m4_alloc0 reset];
                    id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)m4_cb0;
                    [cb4 beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)m4_alloc0];
                    id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
                    [e4 setArgumentTable:(id<MTL4ArgumentTable>)m4_arg_table];
                    ComputeEnc enc = make_m4_enc(e4, &uni_off);
                    enc_dflash_append_context(enc, tap_skip, n_tok, start_pos);
                    [e4 endEncoding];
                    [cb4 endCommandBuffer];
                    id<MTL4CommandBuffer> cbs[1] = {cb4};
                    [(id<MTL4CommandQueue>)m4_queue commit:cbs count:1];
                    m4_ev_val++;
                    [(id<MTL4CommandQueue>)m4_queue signalEvent:m4_ev value:m4_ev_val];
                    [m4_ev waitUntilSignaledValue:m4_ev_val timeoutMS:60000];
                }
            } else {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                enc_dflash_append_context(enc, tap_skip, n_tok, start_pos);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }
    }

    [[clang::always_inline]]
    void enc_dflash_conv(const ComputeEnc& enc, const TensorRef& base,
                         id<MTLBuffer> src, id<MTLBuffer> dst, const DFlashConvParams& params) {
        enc.set_pso(df.p_grouped_conv);
        enc.set_buf(src, 0, 0);
        enc.set_buf(df.buf_conv_proj, 0, 1);
        enc.set_buf(base.buf, base.off, 2);
        enc.set_buf(df.buf_h, 0, 3);
        enc.set_buf(dst, 0, 4);
        enc.set_bytes(&params, sizeof(params), 5);
        enc.dispatch(MTLSizeMake((params.H + 127u) / 128u, params.B, 1), MTLSizeMake(128, 1, 1));
        enc_barrier(enc, true);
    }

    void run_dflash_propose_block(const Qwen4HParams& hp, int32_t anchor, int max_draft, float temp,
                                  uint32_t draft_n_extra, uint32_t pend_skip, uint32_t pend_n, uint32_t pend_pos,
                                  std::mt19937& rng, DFlashDraftResult& out, bool adapt_temp_enabled = true,
                                  float hop_cal = 0.88f,
                                  const JsonGrammar* gram = nullptr,
                                  const JsonGrammarState* gram_root = nullptr) {
        const uint32_t B = df.block_size; // 8
        const uint32_t S = B - 1u;        // 7
        const uint32_t H = df.hidden_size;
        const uint32_t kv_dim = df.n_head_kv * df.head_dim;
        const uint32_t proj_dim = 4u * df.num_groups;

        if (!use_metal4 && pending_tree.active) flush_pending_tree_commit(hp);
        int32_t* toks = (int32_t*)[df.buf_toks contents];
        toks[0] = anchor;
        for (uint32_t i = 1; i < B; ++i) toks[i] = (int32_t)df.mask_token_id;

        @autoreleasepool {
            id<MTLCommandBuffer> cb = nil;
            uint32_t m4_uni_off = 0;
            ComputeEnc enc;
            if (use_metal4) {
                sync_m4_residency();
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4CommandAllocator>)m4_alloc0 reset];
                    id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)m4_cb0;
                    [cb4 beginCommandBufferWithAllocator:(id<MTL4CommandAllocator>)m4_alloc0];
                    id<MTL4ComputeCommandEncoder> e4 = [cb4 computeCommandEncoder];
                    [e4 setArgumentTable:(id<MTL4ArgumentTable>)m4_arg_table];
                    enc = make_m4_enc(e4, &m4_uni_off);
                }
            } else {
                cb = [queue commandBuffer];
                enc = ComputeEnc([cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]);
            }

                    if (enc.is_m4 && pending_tree.active) {
                        encode_tree_commit_m4(enc, hp);
                    }
                    // 0. Optional fused context append from previous verify step (0 extra GPU sync!)
                    if (pend_n > 0u) {
                        enc_dflash_append_context(enc, pend_skip, pend_n, pend_pos);
                    }

            // 1. Embed [anchor, MASK*7] via target's tok_embd (single-stream hc=1)
            EmbedParams ep{H, 1u, (uint32_t)tok_embd.type};
            enc.set_pso(p_embed_hc);
            enc.set_buf(tok_embd.buf, tok_embd.off, 0);
            enc.set_buf(df.buf_toks, 0, 1);
            enc.set_buf(df.buf_h, 0, 2);
            enc.set_bytes(&ep, sizeof(ep), 3);
            enc.dispatch(MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
            enc_barrier(enc, true);

            const DFlashKVParams qkvp{B, df.n_head, df.n_head_kv, df.head_dim, df.ring_seq_pos, 0u, df.max_ctx,
                                      df.rope_theta, df.rms_eps};
            const DFlashAttnParams ap{B, df.n_head, df.n_head_kv, df.ring_ctx_len, df.max_ctx,
                                      1.0f / std::sqrt((float)df.head_dim)};
            const DFlashConvParams conv_in{B, H, df.num_groups, 0u, 0u};
            const DFlashConvParams conv_out{B, H, df.num_groups, 1u, 1u};
            const uint32_t n_mlp = B * df.intermediate_size;

            // 2. 5 causal sliding-window DFlash2 decoder layers
            for (uint32_t l = 0; l < df.num_layers; ++l) {
                const auto& lw = df.layers[l];
                // Pre-attention norm + dynamic grouped causal conv (side 0)
                enc_dflash_rms_bf16(enc, df.buf_h, 0, lw.input_ln, df.buf_x, 0, H, B);
                enc_barrier(enc, true);

                enc_matmul(enc, lw.attn_conv_proj, df.buf_x, 0, df.buf_conv_proj, 0, H, proj_dim, B);
                enc_barrier(enc, true);
                enc_dflash_conv(enc, lw.attn_conv_base, df.buf_x, df.buf_cx, conv_in);

                // Q/K/V projections (concurrent)
                enc_matmul(enc, lw.wq, df.buf_cx, 0, df.buf_q, 0, H, df.n_head * df.head_dim, B);
                enc_matmul(enc, lw.wk, df.buf_cx, 0, df.buf_k, 0, H, kv_dim, B);
                enc_matmul(enc, lw.wv, df.buf_cx, 0, df.buf_v, 0, H, kv_dim, B);
                enc_barrier(enc, true);

                // Q/K RMSNorm + NeoX RoPE + FP16 block KV pack
                enc.set_pso(df.p_block_qkv_prep);
                enc.set_buf(df.buf_q, 0, 0);
                enc.set_buf(df.buf_k, 0, 1);
                enc.set_buf(df.buf_v, 0, 2);
                enc.set_buf(lw.q_norm.buf, lw.q_norm.off, 3);
                enc.set_buf(lw.k_norm.buf, lw.k_norm.off, 4);
                enc.set_buf(df.buf_q_rot, 0, 5);
                enc.set_buf(df.buf_k_blk, 0, 6);
                enc.set_buf(df.buf_v_blk, 0, 7);
                enc.set_bytes(&qkvp, sizeof(qkvp), 8);
                enc.dispatch(MTLSizeMake(df.n_head + df.n_head_kv, B, 1), MTLSizeMake(128, 1, 1));
                enc_barrier(enc, true);

                // Causal sliding-window GQA over context ring + self-block
                enc.set_pso(df.p_ring_attn);
                enc.set_buf(df.buf_q_rot, 0, 0);
                enc.set_buf(df.ring_k[l], 0, 1);
                enc.set_buf(df.ring_v[l], 0, 2);
                enc.set_buf(df.buf_k_blk, 0, 3);
                enc.set_buf(df.buf_v_blk, 0, 4);
                enc.set_buf(df.buf_attn, 0, 5);
                enc.set_bytes(&ap, sizeof(ap), 6);
                enc.dispatch(MTLSizeMake(df.n_head, B, 1), MTLSizeMake(32, 8, 1));
                enc_barrier(enc, true);

                // O projection + conv finish (side 1) + residual add into buf_h
                enc_matmul(enc, lw.wo, df.buf_attn, 0, df.buf_out, 0, df.n_head * df.head_dim, H, B);
                enc_barrier(enc, true);
                enc_dflash_conv(enc, lw.attn_conv_base, df.buf_out, df.buf_h, conv_out);

                // Post-attention norm + MLP dynamic grouped causal conv (side 0)
                enc_dflash_rms_bf16(enc, df.buf_h, 0, lw.post_attn_ln, df.buf_x, 0, H, B);
                enc_barrier(enc, true);

                enc_matmul(enc, lw.mlp_conv_proj, df.buf_x, 0, df.buf_conv_proj, 0, H, proj_dim, B);
                enc_barrier(enc, true);
                enc_dflash_conv(enc, lw.mlp_conv_base, df.buf_x, df.buf_cx, conv_in);

                // Fused SwiGLU MLP when Q8_0 or Q4_K (1x X read, 0 intermediate traffic), else separate gate || up + silu_mul
                id<MTLComputePipelineState> p_df_fused = nil;
                if (B == 8 && lw.w_gate.type == lw.w_up.type) {
                    if (lw.w_gate.type == GGMLType::Q8_0 && (H % 64 == 0)) p_df_fused = p_sg8_silu_mul_q8_0;
                    else if (lw.w_gate.type == GGMLType::Q4_K && (H % 256 == 0)) p_df_fused = p_sg8_silu_mul_q4_k;
                }
                if (p_df_fused) {
                    MatMulParams mp_df_mlp{H, df.intermediate_size, B, 1.0f};
                    enc.set_pso(p_df_fused);
                    enc.set_buf(lw.w_gate.buf, lw.w_gate.off, 0);
                    enc.set_buf(lw.w_up.buf, lw.w_up.off, 1);
                    enc.set_buf(df.buf_cx, 0, 2);
                    enc.set_buf(df.buf_gate, 0, 3);
                    enc.set_bytes(&mp_df_mlp, sizeof(mp_df_mlp), 4);
                    enc.dispatch(MTLSizeMake((df.intermediate_size + 31) / 32, 1, 1), MTLSizeMake(128, 1, 1));
                    enc_barrier(enc, true);
                } else {
                    enc_matmul(enc, lw.w_gate, df.buf_cx, 0, df.buf_gate, 0, H, df.intermediate_size, B);
                    enc_matmul(enc, lw.w_up,   df.buf_cx, 0, df.buf_up,   0, H, df.intermediate_size, B);
                    enc_barrier(enc, true);

                    enc.set_pso(p_silu_mul);
                    enc.set_buf(df.buf_gate, 0, 0);
                    enc.set_buf(df.buf_up, 0, 1);
                    enc.set_buf(df.buf_gate, 0, 2);
                    enc.set_bytes(&n_mlp, sizeof(n_mlp), 3);
                    enc.dispatch(MTLSizeMake((n_mlp + 255u) / 256u, 1, 1), MTLSizeMake(256, 1, 1));
                    enc_barrier(enc, true);
                }

                enc_matmul(enc, lw.w_down, df.buf_gate, 0, df.buf_out, 0, df.intermediate_size, H, B);
                enc_barrier(enc, true);

                // MLP conv finish (side 1) + residual add into buf_h
                enc_dflash_conv(enc, lw.mlp_conv_base, df.buf_out, df.buf_h, conv_out);
            }

            // 3. Final RMSNorm -> proposal_hs = buf_x[1..7]
            enc_dflash_rms_bf16(enc, df.buf_h, 0, df.norm, df.buf_x, 0, H, B);
            enc_barrier(enc, true);

            const NSUInteger prop_off = (NSUInteger)H * sizeof(float);
            const bool do_subset = output_w.type == GGMLType::Q6_K &&
                                   hp.vocab_size > kDflashTailStart &&
                                   (hp.vocab_size - kDflashTailStart) <= 512u;
            const uint32_t v_main = do_subset ? kDraftVocabBase : hp.vocab_size;
            const uint32_t v_tail = do_subset ? (hp.vocab_size - kDflashTailStart) : 0u;
            const uint32_t n_extra = do_subset ? draft_n_extra : 0u;

            // Concurrent: selector hidden projection || LM head (reusing target output_w + buf_logits)
            enc_matmul(enc, df.sel_hidden_proj, df.buf_x, prop_off, df.buf_h_proj, 0, H, df.selector_rank, S);
            enc_matmul(enc, output_w, df.buf_x, prop_off, buf_logits, 0, H, v_main, S);
            if (do_subset) {
                TensorRef tail_w = output_w;
                tail_w.off += (NSUInteger)kDflashTailStart * (NSUInteger)(H / 256u) * 210ul;
                enc_matmul(enc, tail_w, df.buf_x, prop_off, df.buf_logits_tail, 0, H, v_tail, S);
            }
            if (n_extra > 0) {
                constexpr uint32_t simdgroups = 8u;
                MatMulParams params{H, n_extra, S, 1.0f};
                enc.set_pso(df.p_q6_k_indexed);
                enc.set_buf(output_w.buf, output_w.off, 0);
                enc.set_buf(df.buf_x, prop_off, 1);
                enc.set_buf(buf_draft_extra_ids, 0, 2);
                enc.set_buf(df.buf_logits_extra, 0, 3);
                enc.set_bytes(&params, sizeof(params), 4);
                enc.dispatch(MTLSizeMake((n_extra + simdgroups - 1u) / simdgroups, S, 1), MTLSizeMake(32u * simdgroups, 1, 1));
            }
            enc_barrier(enc, true);

            // 4. GPU Top-16 unary candidates + low-rank bilinear pair transition scores
            DFlashTopKParams tkp{S, v_main, v_tail, kDflashTailStart, df.output_multiplier, n_extra};
            enc.set_pso(df.p_topk16_part);
            enc.set_buf(buf_logits, 0, 0);
            enc.set_buf(df.buf_logits_tail, 0, 1);
            enc.set_buf(df.buf_part_val, 0, 2);
            enc.set_buf(df.buf_part_idx, 0, 3);
            enc.set_bytes(&tkp, sizeof(tkp), 4);
            enc.set_buf(df.buf_logits_extra, 0, 5);
            enc.set_buf(buf_draft_extra_ids, 0, 6);
            enc.dispatch(MTLSizeMake(64, S, 1), MTLSizeMake(256, 1, 1));
            enc_barrier(enc, true);

            enc.set_pso(df.p_topk16_final);
            enc.set_buf(df.buf_part_val, 0, 0);
            enc.set_buf(df.buf_part_idx, 0, 1);
            enc.set_buf(df.buf_cand_ids, 0, 2);
            enc.set_buf(df.buf_unary, 0, 3);
            enc.set_bytes(&tkp, sizeof(tkp), 4);
            enc.dispatch(MTLSizeMake(S, 1, 1), MTLSizeMake(256, 1, 1));
            enc_barrier(enc, true);

            DFlashBilinearParams bp{S, df.selector_top_k, df.selector_rank, (uint32_t)anchor};
            enc.set_pso(df.p_bilinear_pair);
            enc.set_buf(df.buf_cand_ids, 0, 0);
            enc.set_buf(df.buf_h_proj, 0, 1);
            enc.set_buf(df.sel_pred_cb.buf, df.sel_pred_cb.off, 2);
            enc.set_buf(df.sel_succ_cb.buf, df.sel_succ_cb.off, 3);
            enc.set_buf(df.buf_pair, 0, 4);
            enc.set_bytes(&bp, sizeof(bp), 5);
            enc.dispatch(MTLSizeMake(16, S, 1), MTLSizeMake(32, 4, 1));

            if (enc.is_m4) {
                if (@available(macOS 26.0, *)) {
                    [(id<MTL4ComputeCommandEncoder>)enc.e4 endEncoding];
                    id<MTL4CommandBuffer> cb4 = (id<MTL4CommandBuffer>)m4_cb0;
                    [cb4 endCommandBuffer];
                    id<MTL4CommandBuffer> cbs[1] = {cb4};
                    [(id<MTL4CommandQueue>)m4_queue commit:cbs count:1];
                    m4_ev_val++;
                    [(id<MTL4CommandQueue>)m4_queue signalEvent:m4_ev value:m4_ev_val];
                    [m4_ev waitUntilSignaledValue:m4_ev_val timeoutMS:60000];
                }
            } else {
                [enc.e3 endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }
        }

        // 5. Walk 7x16 bilinear candidate lattice on CPU (<2 us)
        const uint32_t* cand_ids = (const uint32_t*)[df.buf_cand_ids contents];
        const float* unary       = (const float*)[df.buf_unary contents];
        const float* pair        = (const float*)[df.buf_pair contents];

        const bool greedy = (temp <= 0.0f);
        std::uniform_real_distribution<float> udist(0.0f, 1.0f);

        out.tokens[0] = anchor;
        const int n_slots = std::min<int>(max_draft, (int)S);
        uint32_t prev_idx = 0u;
        float greedy_cum = 1.0f;
        float samp_cum = 1.0f;
        int dyn_k = n_slots;
        for (uint32_t s = 0; s < (uint32_t)n_slots; ++s) {
            const uint32_t row_base = (s * 16u + prev_idx) * 16u;
            float scores[16];
            float max_v = -INFINITY;
            uint32_t best = 0u;
            for (uint32_t c = 0; c < 16u; ++c) {
                out.cand_ids[s][c] = cand_ids[s * 16u + c];
                scores[c] = unary[s * 16u + c] + pair[row_base + c];
                if (scores[c] > max_v) { max_v = scores[c]; best = c; }
            }
            uint32_t chosen = best;
            if (greedy) {
                float sum1 = 0.0f;
                for (uint32_t c = 0; c < 16u; ++c) sum1 += std::exp(scores[c] - max_v);
                for (uint32_t c = 0; c < 16u; ++c) out.q_rows[s][c] = (c == chosen) ? 1.0f : 0.0f;
                greedy_cum *= 0.95f * ((sum1 > 0.0f) ? (1.0f / sum1) : 1.0f);
            } else {
                float inv_t = 1.0f / std::max(temp, 1e-5f);
                float sum = 0.0f;
                for (uint32_t c = 0; c < 16u; ++c) {
                    out.q_rows[s][c] = std::exp((scores[c] - max_v) * inv_t);
                    sum += out.q_rows[s][c];
                }
                float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
                for (uint32_t c = 0; c < 16u; ++c) out.q_rows[s][c] *= inv_sum;
                float u = std::min(0.999999f, udist(rng));
                float cdf = 0.0f;
                chosen = 15u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    cdf += out.q_rows[s][c];
                    if (u < cdf) { chosen = c; break; }
                }
                if (adapt_temp_enabled) samp_cum *= 0.95f * out.q_rows[s][chosen];
            }
            out.tokens[1 + s] = (int32_t)out.cand_ids[s][chosen];
            prev_idx = chosen;
            // Keep DFlash2 verify batches on fast B=4 (BT=4) or B=7..8 (gemm_sg8), never slow B=5..6.
            if ((greedy && s == 2u && greedy_cum < 0.14f) ||
                (!greedy && adapt_temp_enabled && s == 2u && samp_cum < 0.08f)) {
                dyn_k = 3;
                break;
            }
            if (greedy && s == 5u && greedy_cum < 0.14f) {
                dyn_k = 6;
                break;
            }
        }
        out.n_draft = dyn_k;
        out.tree = TreeVerifySpec{};
        out.node_q[0] = 1.0f;
        for (int k = 1; k <= dyn_k; ++k) out.node_q[k] = 1.0f;

        // Phase 40 DDTree bilinear tree builder (default ON for DFlash2; QWEN4_DDTREE=0 disables).
        static const bool ddtree_on = []() {
            const char* e = std::getenv("QWEN4_DDTREE");
            return !e || std::strcmp(e, "0") != 0;
        }();
        static const bool ddtree_sampled = []() {
            const char* e = std::getenv("QWEN4_DDTREE_SAMPLED");
            return !e || std::strcmp(e, "0") != 0;
        }();
        static const bool ddtree_always_b8 = []() {
            const char* e = std::getenv("QWEN4_DDTREE_ALWAYS_B8");
            return e && std::strcmp(e, "1") == 0;
        }();
        static const float ddtree_branch_min = []() {
            if (const char* e = std::getenv("QWEN4_DDTREE_MINP")) return std::strtof(e, nullptr);
            return 0.08f;
        }();
        static const bool bastion_on = []() {
            const char* e = std::getenv("QWEN4_BASTION");
            return !e || std::strcmp(e, "0") != 0;
        }();
        if (ddtree_on && n_slots >= 2 && (greedy || ddtree_sampled)) {
            const int budget = (bastion_on || ddtree_always_b8) ? n_slots : dyn_k;
            struct TNode { int parent; int depth; uint32_t cid_idx; int32_t tok; float prob; float cond_p; JsonGrammarState gstate; };
            std::vector<TNode> nodes;
            nodes.reserve((size_t)(1 + budget));
            JsonGrammarState root_gs = (gram && gram_root) ? *gram_root : JsonGrammarState{};
            nodes.push_back({-1, 0, 0u, anchor, 1.0f, 1.0f, root_gs});
            std::vector<TNode> frontier;
            const float inv_t = greedy ? 1.0f : (1.0f / std::max(temp, 1e-5f));
            const float hop_disc = bastion_on ? 0.95f : 1.0f;
            auto expand = [&](int nid) {
                int d = nodes[nid].depth;
                if (d >= n_slots) return;
                uint32_t rbase = ((uint32_t)d * 16u + nodes[nid].cid_idx) * 16u;
                float sc[16], mx = -INFINITY;
                bool ok[16];
                JsonGrammarState next_gs[16];
                int n_ok = 0;
                for (uint32_t c = 0; c < 16u; ++c) {
                    int32_t cid = (int32_t)cand_ids[(uint32_t)d * 16u + c];
                    ok[c] = !gram || gram->advance(nodes[nid].gstate, cid, next_gs[c]);
                    if (ok[c]) {
                        sc[c] = (unary[(uint32_t)d * 16u + c] + pair[rbase + c]) * inv_t;
                        if (sc[c] > mx) mx = sc[c];
                        ++n_ok;
                    } else {
                        sc[c] = -INFINITY;
                    }
                }
                if (n_ok == 0) return;
                float sum = 0.0f;
                for (uint32_t c = 0; c < 16u; ++c) {
                    sc[c] = ok[c] ? std::exp(sc[c] - mx) : 0.0f;
                    sum += sc[c];
                }
                float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                uint32_t first_ok = 16u;
                for (uint32_t c = 0; c < 16u; ++c) {
                    if (!ok[c]) continue;
                    if (first_ok == 16u) first_ok = c;
                    float cp = sc[c] * inv;
                    float jp = nodes[nid].prob * (hop_disc * cp);
                    if (cp >= ddtree_branch_min || c == first_ok) {
                        frontier.push_back({nid, d + 1, c, (int32_t)cand_ids[(uint32_t)d * 16u + c], jp, cp, next_gs[c]});
                    }
                }
            };
            expand(0);
            while ((int)nodes.size() < 1 + budget && !frontier.empty()) {
                auto best_it = std::max_element(frontier.begin(), frontier.end(),
                                                [](const TNode& a, const TNode& b) { return a.prob < b.prob; });
                TNode ch = *best_it;
                frontier.erase(best_it);
                int nid = (int)nodes.size();
                nodes.push_back(ch);
                expand(nid);
            }
            int n_nodes = (int)nodes.size();
            if (bastion_on && n_nodes >= 4) {
                // Latency-aware throughput planner over fast GPU batches B in {4, 7, 8}.
                const int cands[3] = {4, 7, 8};
                const float costs[3] = {22.1f, 28.4f, 29.5f};
                int best_n = n_nodes;
                float best_rate = -1.0f;
                float cum = 0.0f;
                int ci = 0;
                for (int b = 1; b < n_nodes; ++b) {
                    cum += nodes[b].prob;
                    while (ci < 3 && cands[ci] < b + 1) ++ci;
                    if (ci < 3 && cands[ci] == b + 1) {
                        float rate = (1.0f + hop_cal * cum) / costs[ci];
                        if (rate > best_rate) { best_rate = rate; best_n = b + 1; }
                    }
                }
                if (best_rate >= 0.0f) n_nodes = best_n;
            }
            out.n_draft = n_nodes - 1;
            out.expected_acc = 0.0f;
            for (int b = 0; b < n_nodes; ++b) {
                out.tokens[b] = nodes[b].tok;
                out.node_q[b] = nodes[b].cond_p;
                if (b > 0) out.expected_acc += nodes[b].prob;
                out.tree.parents[b] = (int32_t)nodes[b].parent;
                out.tree.depths[b] = (uint32_t)nodes[b].depth;
            }
            out.tree.pack((uint32_t)n_nodes);
        }
    }

    int32_t eval_tokens_internal(Qwen4Engine& engine, const int32_t* tokens, int n_tokens,
                                 float* out_logits, const std::function<bool(int)>& on_chunk,
                                 bool compute_logits = true);
};

Qwen4Engine::Qwen4Engine() : impl_(new Impl()) {}
Qwen4Engine::~Qwen4Engine() { delete impl_; }

double Qwen4Engine::current_rss_mb() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&info, &count) == KERN_SUCCESS) {
        return (double)info.phys_footprint / (1024.0 * 1024.0);
    }
    return 0.0;
}

double Qwen4Engine::current_metal_mb() const {
    if (!impl_ || !impl_->device) return 0.0;
    return (double)[impl_->device currentAllocatedSize] / (1024.0 * 1024.0);
}

bool Qwen4Engine::init(const EngineConfig& cfg) {
    cfg_ = cfg;
    if (!gguf_.open(cfg.model_path, /*map_weights=*/true, /*load_tokenizer=*/true)) {
        return false;
    }
    if (!tokenizer_.init(gguf_.tok)) {
        fprintf(stderr, "Failed to initialize tokenizer from GGUF\n");
        return false;
    }
    gguf_.tok = {}; // free ~50-80 MB duplicate token/merge strings after tokenizer init

    const Qwen4HParams& hp = gguf_.hparams;
    fprintf(stderr, "[model] Qwen4-35B-A3B: %u trunk + %u MTP layers, d=%u, hc=%u, experts=%ux%u (top-%u), vocab=%u\n",
            hp.n_layer, hp.n_layer_nextn, hp.n_embd, hp.hc_count,
            hp.n_expert, hp.n_ff_exp, hp.n_expert_used, hp.vocab_size);

    // Auto-detect split Engram file if not passed explicitly
    std::string eng_path = cfg.engram_path;
    if (eng_path.empty()) {
        size_t pos = cfg.model_path.find("-00001-of-00002.gguf");
        if (pos != std::string::npos) {
            std::string cand = cfg.model_path.substr(0, pos) + "-00002-of-00002.gguf";
            if (access(cand.c_str(), R_OK) == 0) eng_path = cand;
        }
    }
    if (!eng_path.empty() && hp.has_ple) {
        if (!engram_.open(eng_path, hp, cfg.engram_cache_mb)) {
            fprintf(stderr, "Warning: failed to open Engram at %s\n", eng_path.c_str());
        }
    }

    // Initialize Metal device & compile kernels.metal
    impl_->device = MTLCreateSystemDefaultDevice();
    if (!impl_->device) {
        fprintf(stderr, "No Metal device found\n");
        return false;
    }
    impl_->queue = [impl_->device newCommandQueue];
    impl_->init_metal4();
    fprintf(stderr, "[metal] Device: %s | maxBuffer: %.1f GB | recommendedWorkingSet: %.1f GB%s\n",
            [[impl_->device name] UTF8String],
            (double)[impl_->device maxBufferLength] / 1e9,
            (double)[impl_->device recommendedMaxWorkingSetSize] / 1e9,
            impl_->use_metal4 ? " | Metal4" : "");

    std::ifstream kf(cfg.kernels_path);
    if (!kf) {
        fprintf(stderr, "Failed to read Metal kernels: %s\n", cfg.kernels_path.c_str());
        return false;
    }
    std::stringstream kss;
    kss << kf.rdbuf();
    std::string ksrc = kss.str();

    // Overlap 8-thread parallel MADV_WILLNEED pre-faulting of read-only MAP_SHARED weights with shader compilation.
    dispatch_group_t prefault_grp = nil;
    if (gguf_.mapped && gguf_.file_size > 0) {
        const GGUFTensorInfo* ple_ti = gguf_.find("ple_embed_tokens.weight");
        uint8_t* base_p = gguf_.mapped;
        size_t total_sz = gguf_.file_size;
        size_t skip_beg = ple_ti ? (size_t)ple_ti->file_offset : total_sz;
        size_t skip_end = ple_ti ? std::min<size_t>(total_sz, (size_t)(ple_ti->file_offset + ple_ti->nbytes)) : total_sz;
        prefault_grp = dispatch_group_create();
        dispatch_queue_t pq = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        auto launch_range = [&](size_t r_beg, size_t r_end) {
            if (r_end <= r_beg) return;
            const size_t len = r_end - r_beg;
            const size_t n_t = 8;
            const size_t chunk = (len / n_t) & ~16383ull;
            for (size_t t = 0; t < n_t; ++t) {
                size_t b = r_beg + t * chunk;
                size_t e = (t + 1 == n_t) ? r_end : std::min(r_end, b + chunk);
                if (e <= b) continue;
                dispatch_group_async(prefault_grp, pq, ^{
                    madvise(base_p + b, e - b, MADV_WILLNEED);
                });
            }
        };
        launch_range(0, skip_beg);
        launch_range(skip_end, total_sz);
    }

    NSError* err = nil;
    MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    impl_->lib = [impl_->device newLibraryWithSource:[NSString stringWithUTF8String:ksrc.c_str()]
                                             options:opts error:&err];
    if (!impl_->lib) {
        fprintf(stderr, "Metal shader compilation failed:\n%s\n", [[err localizedDescription] UTF8String]);
        return false;
    }

    impl_->make_pipes(*impl_, Impl::mv_pipes());
    const uint32_t bt_vals[5] = {1, 2, 3, 4, 8};
    for (int s = 0; s < 5; ++s) {
        auto& bs = impl_->bt_sets[s];
        bs.bt = bt_vals[s];
        for (const auto& desc : Impl::bt_pipes) *desc.slot(bs) = impl_->make_pipe_bt(desc.kernel, bs.bt);
        impl_->p_mm_q6_k_rowidx[s] = impl_->make_pipe_bt("matmul_q6_k_rowidx", bs.bt);
    }

    static constexpr PipeDesc<Impl> core_pipes[] = {
        PIPE_DESC(Impl, p_embed_hc, "embed_tokens_hc"),
        PIPE_DESC(Impl, p_rms_norm, "rms_norm_f32"),
        PIPE_DESC(Impl, p_hc_split_silu, "hc_split_silu"),
        PIPE_DESC(Impl, p_hc_down_q8, "gemm_hc_down_q8_0"),
        PIPE_DESC(Impl, p_hc_down_sg8_q8, "gemm_sg8_hc_down_q8_0"),
        PIPE_DESC(Impl, p_hc_up_gm_sg8_q6k, "gemm_sg8_hc_up_gm_q6_k"),
        PIPE_DESC(Impl, p_hc_up_gm_sg8_q8, "gemm_sg8_hc_up_gm_q8_0"),
        PIPE_DESC(Impl, p_hc_up_gm_sg32_q6k, "gemm_sg32_hc_up_gm_q6_k"),
        PIPE_DESC(Impl, p_hc_up_gm_sg32_q8, "gemm_sg32_hc_up_gm_q8_0"),
        PIPE_DESC(Impl, p_sg8_silu_mul_q8_0, "gemm_sg8_silu_mul_q8_0"),
        PIPE_DESC(Impl, p_sg8_silu_mul_q4_k, "gemm_sg8_silu_mul_q4_k"),
        PIPE_DESC(Impl, p_silu_inplace, "silu_inplace"),
        PIPE_DESC(Impl, p_hc_gate_mean, "hc_gate_mean"),
        PIPE_DESC(Impl, p_hc_combine, "hc_combine"),
        PIPE_DESC(Impl, p_hc_combine_rms, "hc_combine_rms"),
        PIPE_DESC(Impl, p_ple_gate_value, "ple_gate_value"),
        PIPE_DESC(Impl, p_ple_dilated_conv_add, "ple_dilated_conv_add"),
        PIPE_DESC(Impl, p_gdn_conv1d_silu_l2, "gdn_conv1d_silu_l2"),
        PIPE_DESC(Impl, p_gdn_rec_prefill, "gdn_recurrent_prefill"),
        PIPE_DESC(Impl, p_gdn_rec_prefill_ia, "gdn_recurrent_prefill_ia"),
        PIPE_DESC(Impl, p_gdn_tape_fold, "gdn_tape_fold"),
        PIPE_DESC(Impl, p_gdn_norm_gate, "gdn_norm_gate"),
        PIPE_DESC(Impl, p_gdn_accum_log_decay, "gdn_accum_log_decay"),
        PIPE_DESC(Impl, p_gdn_drift_probe, "gdn_drift_probe"),
        PIPE_DESC(Impl, p_gdn_affine_compose, "gdn_affine_compose"),
    };
    impl_->make_pipes(*impl_, core_pipes);
    impl_->make_pipes(*impl_, Impl::sg_pipes());
    impl_->make_pipes(*impl_, Impl::sg16_pipes());

    const KVCacheFormat kv_format = kv_cache_format(cfg.kv_cache);
    struct KVPipe {
        PipeSlot<Impl> slot;
        const char* kernel;
        const char* KVCacheFormat::*format_kernel = nullptr;
    };
    static constexpr KVPipe kv_pipes[] = {
        PIPE_DESC(Impl, p_copy_f32_to_f16, "copy_f32_to_f16"),
        PIPE_DESC(Impl, p_copy_f16_to_f32, "copy_f16_to_f32"),
        PIPE_DESC(Impl, p_qsa_prep_q_gate, "qsa_prep_q_gate"),
        PIPE_DESC(Impl, p_qsa_prep_kv_store, nullptr, &KVCacheFormat::store_kernel),
        PIPE_DESC(Impl, p_qsa_idx_store_raw, "qsa_idx_store_raw"),
        PIPE_DESC(Impl, p_qsa_idx_pool_blocks, "qsa_idx_pool_blocks"),
        PIPE_DESC(Impl, p_qsa_delta_rope_k_f16, "qsa_delta_rope_k_f16"),
        PIPE_DESC(Impl, p_qsa_delta_rope_k_q8, "qsa_delta_rope_k_q8"),
        PIPE_DESC(Impl, p_qsa_delta_rope_idx_pool, "qsa_delta_rope_idx_pool"),
        PIPE_DESC(Impl, p_qsa_idx_prep_q, "qsa_idx_prep_q"),
        PIPE_DESC(Impl, p_qsa_idx_score_blocks, "qsa_idx_score_blocks"),
        PIPE_DESC(Impl, p_qsa_idx_score_blocks_mma, "qsa_idx_score_blocks_mma"),
        PIPE_DESC(Impl, p_qsa_idx_select_top, "qsa_idx_select_top_blocks"),
        PIPE_DESC(Impl, p_qsa_attn_gated, nullptr, &KVCacheFormat::attn_kernel),
        PIPE_DESC(Impl, p_qsa_attn_gated_g2, nullptr, &KVCacheFormat::attn_g2_kernel),
        PIPE_DESC(Impl, p_qsa_attn_split, nullptr, &KVCacheFormat::split_kernel),
        PIPE_DESC(Impl, p_qsa_attn_split_merge, "qsa_attn_split_merge"),
        PIPE_DESC(Impl, p_moe_router_sel, "moe_router_select"),
        PIPE_DESC(Impl, p_moe_gu_vec_q4k, "moe_gate_up_vec_q4k"),
        PIPE_DESC(Impl, p_moe_gu_vec_q5k, "moe_gate_up_vec_q5k"),
        PIPE_DESC(Impl, p_moe_gu_vec_q6k, "moe_gate_up_vec_q6k"),
        PIPE_DESC(Impl, p_moe_dn_vec_q5k, "moe_down_vec_q5k"),
        PIPE_DESC(Impl, p_moe_dn_vec_q6k, "moe_down_vec_q6k"),
        PIPE_DESC(Impl, p_moe_bucket, "moe_bucket_experts"),
    };
    for (const auto& desc : kv_pipes) {
        *desc.slot(*impl_) = impl_->make_pipe(desc.format_kernel ? kv_format.*desc.format_kernel : desc.kernel);
    }
    impl_->make_pipes(*impl_, Impl::moe_gu_grp_pipes());
    impl_->make_pipes(*impl_, Impl::moe_dn_grp_pipes());
    impl_->p_moe_bucket_csr = impl_->make_pipe("moe_bucket_csr");
    impl_->make_pipes(*impl_, Impl::moe_gu_csr_pipes());
    impl_->make_pipes(*impl_, Impl::moe_dn_csr_pipes());
    impl_->p_moe_reduce_8_shexp = impl_->make_pipe("moe_reduce_8_shexp_f4");
    impl_->make_pipes(*impl_, Impl::moe_gu_pipes());
    impl_->make_pipes(*impl_, Impl::moe_dn_pipes());

    static constexpr PipeDesc<Impl> tail_pipes[] = {
        PIPE_DESC(Impl, p_silu_mul, "silu_mul_f32"),
        PIPE_DESC(Impl, p_lora_a, "lora_a_f16"),
        PIPE_DESC(Impl, p_lora_b_add, "lora_b_add_f16"),
        PIPE_DESC(Impl, p_lora_b_add_q8_0, "lora_b_add_q8_0"),
        PIPE_DESC(Impl, p_lora_b_add_f32, "lora_b_add_f32"),
        PIPE_DESC(Impl, p_lora_b_add_bf16, "lora_b_add_bf16"),
        PIPE_DESC(Impl, p_lora_moe_a_f16, "lora_moe_a_f16"),
        PIPE_DESC(Impl, p_lora_moe_b_add_f16, "lora_moe_b_add_f16"),
        PIPE_DESC(Impl, p_mtp_fuse_embed_norms, "mtp_fuse_embed_norms"),
        PIPE_DESC(Impl, p_argmax_vocab_part, "argmax_vocab_part"),
        PIPE_DESC(Impl, p_argmax_vocab_final, "argmax_vocab_final"),
        PIPE_DESC(Impl, p_argmax_vocab_final_mapped, "argmax_vocab_final_mapped"),
        PIPE_DESC(Impl, p_mv_q6_k_idx, "matvec_q6_k_indexed"),
        PIPE_DESC(Impl, p_mv_q6_k_rowidx, "matvec_q6_k_rowidx"),
        PIPE_DESC(Impl, p_sg8_q6_k_rowidx, "gemm_sg8_q6_k_rowidx"),
        PIPE_DESC(Impl, p_sg_q6_k_rowidx, "gemm_sg_q6_k_rowidx"),
        PIPE_DESC(Impl, p_argmax_draft_part, "argmax_draft_part"),
        PIPE_DESC(Impl, p_argmax_draft_final, "argmax_draft_final"),
        PIPE_DESC(Impl, p_add_steer_vec, "add_steer_vec_f4"),
    };
    impl_->make_pipes(*impl_, tail_pipes);

    if (prefault_grp) dispatch_group_wait(prefault_grp, DISPATCH_TIME_FOREVER);

    // Wrap mmap'd core GGUF in zero-copy MTLBuffer (single buffer on M3 Max 64GB!)
    size_t page_sz = (size_t)getpagesize();
    size_t aligned_len = (gguf_.file_size + page_sz - 1) & ~(page_sz - 1);
    id<MTLBuffer> main_buf = nil;
    if (aligned_len <= [impl_->device maxBufferLength]) {
        main_buf = [impl_->device newBufferWithBytesNoCopy:gguf_.mapped
                                                    length:aligned_len
                                                   options:MTLResourceStorageModeShared
                                               deallocator:nil];
        if (main_buf) {
            impl_->weight_bufs.push_back(main_buf);
            impl_->track_m4(main_buf);
        }
    }

    auto bind_tensor = [&](const std::string& name, bool required = true) -> TensorRef {
        TensorRef r;
        const GGUFTensorInfo* ti = gguf_.find(name);
        if (!ti) {
            if (required) fprintf(stderr, "Missing required tensor: %s\n", name.c_str());
            return r;
        }
        r.type = ti->type;
        for (int d = 0; d < 4; ++d) r.dims[d] = ti->dims[d];
        if (main_buf) {
            r.buf = main_buf;
            r.off = (NSUInteger)ti->file_offset;
        } else {
            // Fallback: page-aligned zero-copy per tensor if file > maxBufferLength
            uint64_t p_off = ti->file_offset & ~(uint64_t)(page_sz - 1);
            uint64_t delta = ti->file_offset - p_off;
            size_t len = (size_t)((delta + ti->nbytes + page_sz - 1) & ~(uint64_t)(page_sz - 1));
            id<MTLBuffer> tb = [impl_->device newBufferWithBytesNoCopy:(gguf_.mapped + p_off)
                                                               length:len
                                                              options:MTLResourceStorageModeShared
                                                          deallocator:nil];
            impl_->weight_bufs.push_back(tb);
            impl_->track_m4(tb);
            r.buf = tb;
            r.off = (NSUInteger)delta;
        }
        return r;
    };

    static constexpr std::pair<TensorRef Impl::*, const char*> model_tensors[] = {
        {&Impl::tok_embd, "token_embd.weight"},
        {&Impl::output_w, "output.weight"},
        {&Impl::hc_head_norm, "output_hc_norm.weight"},
        {&Impl::hc_head_down, "output_hc_down.weight"},
        {&Impl::hc_head_up, "output_hc_up.weight"},
    };
    for (const auto& [member, name] : model_tensors) (*impl_).*member = bind_tensor(name);

    struct LayerTensor {
        TensorRef LayerWeights::*member;
        const char* name;
        std::vector<LoRAPair> LayerWeights::*lora = nullptr;
    };
    struct HCTensors { LayerTensor norm, fused, down, inject, up; };
    static constexpr HCTensors hc_tensors[] = {
        {{&LayerWeights::hc_attn_norm, "hc_attn_norm.weight"},
         {&LayerWeights::hc_attn_down_inject, "hc_attn_down_inject.weight"},
         {&LayerWeights::hc_attn_down, "hc_attn_down.weight"},
         {&LayerWeights::hc_attn_inject, "hc_attn_inject.weight"},
         {&LayerWeights::hc_attn_up, "hc_attn_up.weight"}},
        {{&LayerWeights::hc_ffn_norm, "hc_ffn_norm.weight"},
         {&LayerWeights::hc_ffn_down_inject, "hc_ffn_down_inject.weight"},
         {&LayerWeights::hc_ffn_down, "hc_ffn_down.weight"},
         {&LayerWeights::hc_ffn_inject, "hc_ffn_inject.weight"},
         {&LayerWeights::hc_ffn_up, "hc_ffn_up.weight"}},
    };
    static constexpr LayerTensor linear_tensors[] = {
        {&LayerWeights::wqkv_z, "attn_qkv_gate.weight", &LayerWeights::lora_qkv_z},
        {&LayerWeights::ssm_conv1d, "ssm_conv1d.weight"},
        {&LayerWeights::ssm_dt, "ssm_dt.bias"},
        {&LayerWeights::ssm_a, "ssm_a"},
        {&LayerWeights::ssm_beta_alpha, "ssm_beta_alpha.weight", &LayerWeights::lora_ba},
        {&LayerWeights::ssm_norm, "ssm_norm.weight"},
        {&LayerWeights::ssm_out, "ssm_out.weight", &LayerWeights::lora_ssm_out},
    };
    static constexpr LayerTensor qsa_tensors[] = {
        {&LayerWeights::wq, "attn_q.weight", &LayerWeights::lora_q},
        {&LayerWeights::wk, "attn_k.weight", &LayerWeights::lora_k},
        {&LayerWeights::wv, "attn_v.weight", &LayerWeights::lora_v},
        {&LayerWeights::wo, "attn_output.weight", &LayerWeights::lora_o},
        {&LayerWeights::q_norm, "attn_q_norm.weight"},
        {&LayerWeights::k_norm, "attn_k_norm.weight"},
        {&LayerWeights::idx_q_proj, "indexer.q_proj.weight"},
        {&LayerWeights::idx_k_proj, "indexer.k_proj.weight"},
        {&LayerWeights::idx_q_norm, "indexer.q_norm.weight"},
        {&LayerWeights::idx_k_norm, "indexer.k_norm.weight"},
    };
    static constexpr LayerTensor ple_tensors[] = {
        {&LayerWeights::ple_key, "ple_key.weight"},
        {&LayerWeights::ple_value, "ple_value.weight"},
        {&LayerWeights::ple_norm_key, "ple_norm_key.weight"},
        {&LayerWeights::ple_norm_query, "ple_norm_query.weight"},
        {&LayerWeights::ple_norm_conv, "ple_norm_conv.weight"},
        {&LayerWeights::ple_conv1d, "ple_conv1d.weight"},
    };
    static constexpr LayerTensor moe_down{&LayerWeights::ffn_down_exps, "ffn_down_exps.weight", &LayerWeights::lora_moe_down};
    static constexpr LayerTensor moe_tensors[] = {
        {&LayerWeights::ffn_gate_inp, "ffn_gate_inp.weight"},
        {&LayerWeights::ffn_gate_exps, "ffn_gate_exps.weight"},
        {&LayerWeights::ffn_up_exps, "ffn_up_exps.weight"},
        moe_down,
    };
    static constexpr LayerTensor shared_tensors[] = {
        {&LayerWeights::ffn_gate_inp_shexp, "ffn_gate_inp_shexp.weight"},
        {&LayerWeights::ffn_gate_shexp, "ffn_gate_shexp.weight", &LayerWeights::lora_shexp_g},
        {&LayerWeights::ffn_up_shexp, "ffn_up_shexp.weight", &LayerWeights::lora_shexp_u},
        {&LayerWeights::ffn_down_shexp, "ffn_down_shexp.weight", &LayerWeights::lora_shexp_d},
    };
    static constexpr LayerTensor mtp_tensors[] = {
        {&LayerWeights::nextn_eh_proj, "nextn.eh_proj.weight"},
        {&LayerWeights::nextn_enorm, "nextn.enorm.weight"},
        {&LayerWeights::nextn_hnorm, "nextn.hnorm.weight"},
        {&LayerWeights::nextn_hc_head_norm, "nextn.hc_head_norm.weight"},
        {&LayerWeights::nextn_hc_head_down, "nextn.hc_head_down.weight"},
        {&LayerWeights::nextn_hc_head_up, "nextn.hc_head_up.weight"},
    };

    uint32_t total_blocks = hp.n_layer_all;
    impl_->layers.resize(total_blocks);
    impl_->layer_to_lin.assign(total_blocks, -1);
    impl_->layer_to_qsa.assign(total_blocks, -1);

    int n_lin = 0, n_qsa = 0;
    for (uint32_t il = 0; il < total_blocks; ++il) {
        auto& lw = impl_->layers[il];
        std::string p = "blk." + std::to_string(il) + ".";

        auto bind = [&](const LayerTensor& desc, bool required = true) {
            lw.*desc.member = bind_tensor(p + desc.name, required);
        };
        for (const auto& hc : hc_tensors) {
            bind(hc.norm);
            bind(hc.fused, false);
            if (!(lw.*hc.fused.member).valid()) {
                bind(hc.down);
                bind(hc.inject);
            }
            bind(hc.up);
        }

        if (hp.is_linear_layer(il)) {
            impl_->layer_to_lin[il] = n_lin++;
            for (const auto& desc : linear_tensors) bind(desc);
        } else {
            impl_->layer_to_qsa[il] = n_qsa++;
            for (const auto& desc : qsa_tensors) bind(desc);
        }

        if (hp.has_ple && il == hp.ple_layer) {
            for (const auto& desc : ple_tensors) bind(desc);
        }

        for (const auto& desc : moe_tensors) bind(desc);
        auto check_moe_type = [&](const char* name, const TensorRef& weight, GGMLType extra_type, bool allow_q6k = false) {
            if (!weight.valid()) return false;
            if (weight.type == GGMLType::Q4_K || weight.type == GGMLType::Q5_K ||
                weight.type == extra_type || (allow_q6k && weight.type == GGMLType::Q6_K)) return true;
            fprintf(stderr, "Unsupported MoE GGMLType in %s%s: %s (%u); expected Q4_K, Q5_K, or %s\n",
                    p.c_str(), name, ggml_type_name(weight.type), (unsigned)weight.type, ggml_type_name(extra_type));
            return false;
        };
        if (!check_moe_type("ffn_gate_exps.weight", lw.ffn_gate_exps, GGMLType::IQ4_XS, true) ||
            !check_moe_type("ffn_up_exps.weight", lw.ffn_up_exps, GGMLType::IQ4_XS, true) ||
            !check_moe_type(moe_down.name, lw.ffn_down_exps, GGMLType::Q6_K)) return false;
        if (lw.ffn_gate_exps.type != lw.ffn_up_exps.type) {
            fprintf(stderr, "Layer %u MoE gate/up GGMLTypes must match: %s vs %s\n", il,
                    ggml_type_name(lw.ffn_gate_exps.type), ggml_type_name(lw.ffn_up_exps.type));
            return false;
        }
        for (const auto& desc : shared_tensors) bind(desc);

        if (il == hp.n_layer) {
            for (const auto& desc : mtp_tensors) bind(desc, false);
            has_mtp_ = cfg.enable_mtp && lw.nextn_eh_proj.valid();
        }
    }

    // Optional stacked GGUF LoRA adapters (zero-copy mmap, F16/Q8_0/F32)
    std::vector<std::string> all_lora_paths = cfg.lora_paths;
    if (all_lora_paths.empty() && !cfg.lora_path.empty()) {
        all_lora_paths.push_back(cfg.lora_path);
    }
    for (size_t li = 0; li < all_lora_paths.size(); ++li) {
        const float scale_mult = (li < cfg.lora_scales.size()) ? cfg.lora_scales[li] : 1.0f;
        attach_lora(all_lora_paths[li], scale_mult);
    }
    {
        uint64_t sig = 0;
        for (size_t i = 0; i < impl_->default_lora_scales.size(); ++i) {
            float sc = impl_->default_lora_scales[i];
            if (sc != 0.0f) {
                uint32_t sb = 0;
                std::memcpy(&sb, &sc, 4);
                sig = (sig ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ull ^ sb)) * 1099511628211ull;
            }
        }
        impl_->default_lora_sig = sig;
        impl_->active_lora_sig = sig;
        impl_->live_lora_sig = sig;
        impl_->live_kv_lora_sig = sig;
        impl_->active_lora_scales = impl_->default_lora_scales;
    }

    // Advise OS VM that sparse MoE expert blocks are randomly accessed (avoids cold sequential SSD readahead)
    if (gguf_.mapped) {
        for (const auto& [tname, ti] : gguf_.tensors) {
            if (tname.find("_exps.weight") != std::string::npos) {
                size_t p_off = (size_t)(ti.file_offset & ~(uint64_t)(page_sz - 1));
                size_t p_len = (size_t)((ti.file_offset - p_off + ti.nbytes + page_sz - 1) & ~(uint64_t)(page_sz - 1));
                if (p_off + p_len <= gguf_.file_size) {
                    madvise(gguf_.mapped + p_off, p_len, MADV_RANDOM);
                }
            }
        }
    }

    // Optional native zero-copy DFlash2 block-diffusion drafter (--dflash <DIR>)
    has_dflash_ = false;
    if (!cfg.dflash_dir.empty()) {
        if (!impl_->load_dflash(cfg.dflash_dir, cfg.max_batch, hp)) {
            fprintf(stderr, "Failed to load DFlash2 drafter from %s\n", cfg.dflash_dir.c_str());
            return false;
        }
        has_dflash_ = true;
    }

    // Allocate persistent recurrent & KV states (StorageModePrivate for GPU-only buffers)
    const uint32_t hc_dim = hp.hc_count * hp.n_embd;
    const uint32_t conv_dim = hp.ssm_group_count * hp.ssm_state_size * 2 + hp.ssm_inner_size;
    const size_t k_token_bytes = hp.n_head_kv * kv_format.k_head_bytes;
    const size_t v_token_bytes = hp.n_head_kv * kv_format.v_head_bytes;
    const auto& df = impl_->df;
    impl_->ckpt_layout = {9ull * hc_dim * sizeof(float), (size_t)hc_dim * sizeof(float),
                          3ull * conv_dim * sizeof(float), hp.indexer_head_dim * sizeof(uint16_t),
                          k_token_bytes, v_token_bytes,
                          (size_t)df.n_head_kv * df.max_ctx * df.head_dim * sizeof(uint16_t)};
    const auto& layout = impl_->ckpt_layout;
    // PLD can verify 8 rows at stride 1 even when only MTP is enabled.
    const size_t n_snaps = (has_dflash_ || has_mtp_) ? kMaxDflashBatch - 1u : 0u;

    impl_->gdn_conv_states.resize(n_lin);
    impl_->gdn_ssm_states.resize(n_lin);
    impl_->gdn_conv_snaps.resize(n_lin);
    impl_->gdn_ssm_snaps.resize(n_lin, nil);
    if (n_snaps > 0) {
        impl_->gdn_tape[0].resize(n_lin);
        impl_->gdn_tape[1].resize(n_lin);
    }
    for (int i = 0; i < n_lin; ++i) {
        impl_->gdn_conv_states[i] = impl_->alloc_private(layout.conv_bytes);
        impl_->gdn_ssm_states[i]  = impl_->alloc_private(Impl::CkptLayout::ssm_bytes);
        if (n_snaps > 0) {
            impl_->gdn_conv_snaps[i] = impl_->alloc_private(n_snaps * layout.conv_bytes);
            impl_->gdn_tape[0][i]    = impl_->alloc_private(Impl::kGdnTapeBytes);
            impl_->gdn_tape[1][i]    = impl_->alloc_private(Impl::kGdnTapeBytes);
        }
    }
    impl_->ple_conv_state = impl_->alloc_private(layout.ple_bytes);
    if (n_snaps > 0) {
        impl_->ple_conv_snaps = impl_->alloc_private(n_snaps * layout.ple_bytes);
    }

    impl_->kv_k.resize(n_qsa);
    impl_->kv_v.resize(n_qsa);
    impl_->idx_raw_k.resize(n_qsa);
    impl_->idx_pool_k.resize(n_qsa);
    const uint32_t init_kv_cap = std::min<uint32_t>(cfg.max_seq, 8192u);
    impl_->kv_cache = cfg.kv_cache;
    impl_->kv_k_head_bytes_cfg = kv_format.k_head_bytes;
    impl_->kv_v_head_bytes_cfg = kv_format.v_head_bytes;
    impl_->kv_cap = init_kv_cap;
    impl_->kv_written_hi = 0;
    impl_->kv_max_seq_cfg = cfg.max_seq;
    impl_->kv_max_batch_cfg = cfg.max_batch;
    size_t idx_raw_bytes = (size_t)kIdxRawRing * hp.indexer_head_dim * sizeof(uint16_t);
    size_t idx_pool_bytes = (size_t)(init_kv_cap / 4 + 1) * Impl::CkptLayout::idx_pool_row_bytes;
    const int mtp_qsa_idx = (hp.n_layer < total_blocks) ? impl_->layer_to_qsa[hp.n_layer] : -1;
    for (int i = 0; i < n_qsa; ++i) {
        if (!has_mtp_ && i == mtp_qsa_idx) continue; // skip blk.40 KV when MTP is disabled
        const bool mtp_layer = i == mtp_qsa_idx;
        const uint32_t capacity = mtp_layer ? kMaxDraft : init_kv_cap;
        impl_->kv_k[i]       = impl_->alloc_private(capacity * k_token_bytes);
        impl_->kv_v[i]       = impl_->alloc_private(capacity * v_token_bytes);
        impl_->idx_raw_k[i]  = impl_->alloc_private(idx_raw_bytes);
        impl_->idx_pool_k[i] = impl_->alloc_private(mtp_layer ? 4ull * Impl::CkptLayout::idx_pool_row_bytes : idx_pool_bytes);
    }

    // Allocate scratch buffers (only CPU-touched buffers use StorageModeShared)
    const size_t B = cfg.max_batch;
    impl_->buf_tokens     = impl_->alloc_shared(B * sizeof(int32_t));
    impl_->buf_res_hc     = impl_->alloc_private(B * hc_dim * sizeof(float));
    impl_->buf_h_trunk    = impl_->alloc_private((size_t)kMaxPldBatch * hc_dim * sizeof(float));
    impl_->buf_h_mtp      = impl_->alloc_private(hc_dim * sizeof(float));
    impl_->buf_xn         = impl_->alloc_private(B * hc_dim * sizeof(float));
    impl_->buf_lo_inj     = impl_->alloc_private(B * (hp.hc_low_rank + hp.hc_count) * sizeof(float));
    impl_->buf_lo         = impl_->alloc_private(B * hp.hc_low_rank * sizeof(float));
    impl_->buf_inj        = impl_->alloc_private(B * hp.hc_count * sizeof(float));
    impl_->buf_hc_gate    = impl_->alloc_private(B * hc_dim * sizeof(float));
    impl_->buf_mixed      = impl_->alloc_private(B * hp.n_embd * sizeof(float));
    impl_->buf_block_out  = impl_->alloc_private(B * hp.n_embd * sizeof(float));

    impl_->buf_ple_emb[0]  = impl_->alloc_shared(B * hp.n_embd * sizeof(float));
    impl_->buf_ple_emb[1]  = impl_->alloc_shared(B * hp.n_embd * sizeof(float));
    impl_->buf_ple_key     = impl_->alloc_private(B * hc_dim * sizeof(float));
    impl_->buf_ple_key_n   = impl_->alloc_private(B * hc_dim * sizeof(float));
    impl_->buf_ple_query_n = impl_->alloc_private(B * hc_dim * sizeof(float));
    impl_->buf_ple_val     = impl_->alloc_private(B * hp.n_embd * sizeof(float));
    impl_->buf_ple_gated   = impl_->alloc_private(B * hc_dim * sizeof(float));
    impl_->buf_ple_norm    = impl_->alloc_private(B * hc_dim * sizeof(float));

    impl_->buf_qkvz       = impl_->alloc_private(B * (conv_dim + hp.ssm_inner_size) * sizeof(float));
    impl_->buf_conv_out   = impl_->alloc_private(B * conv_dim * sizeof(float));
    impl_->buf_ba         = impl_->alloc_private(B * hp.ssm_dt_rank * 2 * sizeof(float));
    impl_->buf_gdn_out    = impl_->alloc_private(B * hp.ssm_inner_size * sizeof(float));

    impl_->buf_q_full     = impl_->alloc_private(B * hp.n_head * hp.head_dim * 2 * sizeof(float));
    impl_->buf_q_rot      = impl_->alloc_private(B * hp.n_head * hp.head_dim * sizeof(float));
    impl_->buf_q_gate     = impl_->alloc_private(B * hp.n_head * hp.head_dim * sizeof(float));
    impl_->buf_k_cur      = impl_->alloc_private(B * hp.n_head_kv * hp.head_dim * sizeof(float));
    impl_->buf_v_cur      = impl_->alloc_private(B * hp.n_head_kv * hp.head_dim * sizeof(float));
    impl_->buf_attn_out   = impl_->alloc_private(B * hp.n_head * hp.head_dim * sizeof(float));
    impl_->buf_idx_k_raw  = impl_->alloc_private(B * hp.indexer_head_dim * sizeof(float));
    impl_->buf_idx_q_raw  = impl_->alloc_private(B * hp.indexer_n_head * hp.indexer_head_dim * sizeof(float));
    impl_->buf_idx_q_rot  = impl_->alloc_private(B * hp.indexer_n_head * hp.indexer_head_dim * sizeof(float));
    impl_->buf_idx_scores = impl_->alloc_private(B * (init_kv_cap / 4 + 1) * sizeof(float));
    impl_->buf_qsa_split_out = impl_->alloc_private((size_t)hp.n_head * 8u * hp.head_dim * sizeof(float));
    impl_->buf_qsa_split_ml  = impl_->alloc_private((size_t)hp.n_head * 8u * 2u * sizeof(float));
    impl_->buf_idx_top    = impl_->alloc_private(B * (hp.indexer_top_k / hp.indexer_compress_ratio) * sizeof(uint32_t));

    impl_->buf_router_logits = impl_->alloc_private(B * hp.n_expert * sizeof(float));
    impl_->buf_top_ids       = impl_->alloc_private(B * hp.n_expert_used * sizeof(uint32_t));
    impl_->buf_top_w         = impl_->alloc_private(B * hp.n_expert_used * sizeof(float));
    impl_->buf_moe_h         = impl_->alloc_private(B * hp.n_expert_used * hp.n_ff_exp * sizeof(float));
    impl_->buf_moe_tiles     = impl_->alloc_private(B * hp.n_expert_used * 6 * sizeof(uint32_t));
    impl_->buf_moe_sorted_bk = impl_->alloc_private(B * hp.n_expert_used * sizeof(uint32_t));
    impl_->buf_moe_csr_tiles = impl_->alloc_private((hp.n_expert + B * hp.n_expert_used) * 3 * sizeof(uint32_t));
    impl_->buf_indirect_gu   = impl_->alloc_private(32);
    impl_->buf_indirect_dn   = impl_->alloc_private(32);
    impl_->buf_moe_dn_part   = impl_->alloc_private(B * hp.n_expert_used * hp.n_embd * sizeof(float));
    impl_->buf_shexp_g       = impl_->alloc_private(B * hp.n_ff_shexp * sizeof(float));
    impl_->buf_shexp_u       = impl_->alloc_private(B * hp.n_ff_shexp * sizeof(float));
    impl_->buf_shexp_out     = impl_->alloc_private(B * hp.n_embd * sizeof(float));
    impl_->buf_shexp_gate    = impl_->alloc_private(B * sizeof(float));

    impl_->buf_lora_tmp      = impl_->alloc_private(B * impl_->max_lora_rank * sizeof(float));
    impl_->buf_lora_moe_tmp  = impl_->alloc_private(B * hp.n_expert_used * impl_->max_lora_rank * sizeof(float));
    impl_->buf_mtp_tok       = impl_->alloc_shared((size_t)kMaxDraft * sizeof(int32_t));
    impl_->buf_mtp_margin    = impl_->alloc_shared((size_t)kMaxDraft * sizeof(float));
    impl_->buf_mtp_eh     = impl_->alloc_private(hp.hc_count * 2 * hp.n_embd * sizeof(float));
    impl_->buf_logits       = impl_->alloc_shared_lazy((size_t)kMaxPldBatch * hp.vocab_size * sizeof(float));
    impl_->buf_argmax       = impl_->alloc_shared((size_t)kMaxPldBatch * sizeof(int32_t));
    impl_->buf_vocab_margin = impl_->alloc_shared((size_t)kMaxPldBatch * sizeof(float));
    size_t n_argmax_pairs = (size_t)kMaxPldBatch * 64u;
    impl_->buf_argmax_val  = impl_->alloc_private(n_argmax_pairs * sizeof(float));
    impl_->buf_argmax_val2 = impl_->alloc_private(n_argmax_pairs * sizeof(float));
    impl_->buf_argmax_idx  = impl_->alloc_private(n_argmax_pairs * sizeof(uint32_t));
    impl_->buf_draft_extra_ids = impl_->alloc_shared((size_t)kDraftVocabMaxExtra * sizeof(uint32_t));
    impl_->steer_alpha = cfg.steer_alpha;
    impl_->steer_start_layer = cfg.steer_start_layer;
    impl_->steer_end_layer = cfg.steer_end_layer;
    impl_->qsa_budget = cfg.qsa_budget;
    impl_->qsa_think_budget = cfg.qsa_think_budget;
    impl_->eco_mode = cfg.eco;

    if (!cfg.steer_vec_path.empty()) {
        std::ifstream sf(cfg.steer_vec_path, std::ios::binary);
        std::vector<float> svec(hp.n_embd, 0.0f);
        if (sf && sf.read(reinterpret_cast<char*>(svec.data()), (std::streamsize)(hp.n_embd * sizeof(float)))) {
            impl_->buf_steer_vec = impl_->alloc_shared(hp.n_embd * sizeof(float));
            std::memcpy([impl_->buf_steer_vec contents], svec.data(), hp.n_embd * sizeof(float));
            fprintf(stderr, "[steer] Loaded 8 KB steering vector %s (alpha=%.2f, layers %u..%u)\n",
                    cfg.steer_vec_path.c_str(), cfg.steer_alpha, cfg.steer_start_layer, cfg.steer_end_layer);
        } else {
            fprintf(stderr, "[steer] Warning: failed to read %s\n", cfg.steer_vec_path.c_str());
        }
    }

    if (cfg.stitch_cache && n_lin > 0) {
        impl_->buf_gdn_cum_log_decay = impl_->alloc_shared((size_t)n_lin * 32u * sizeof(float));
        impl_->buf_gdn_gamma = impl_->alloc_shared((size_t)n_lin * 32u * sizeof(float));
        impl_->buf_gdn_drift = impl_->alloc_shared((size_t)n_lin * 32u * 2u * sizeof(float));
        std::memset([impl_->buf_gdn_cum_log_decay contents], 0, (size_t)n_lin * 32u * sizeof(float));
    }
    impl_->ia_deltanet_lambda = cfg.ia_deltanet_lambda;
    if (cfg.ia_deltanet_lambda > 0.0f && n_lin > 0) {
        impl_->gdn_ia_diag.resize(n_lin);
        for (int i = 0; i < n_lin; ++i) {
            impl_->gdn_ia_diag[i] = impl_->alloc_private(32ull * 128ull * sizeof(float));
        }
        fprintf(stderr, "[ia-deltanet] Enabled diagonal past-key preconditioning (lambda=%.2f, 480 KB)\n",
                cfg.ia_deltanet_lambda);
    }
    impl_->checkpoints.resize(cfg.max_checkpoints);
    impl_->checkpoint_dir = cfg.checkpoint_dir;
    impl_->mtp_qsa_idx_cfg = mtp_qsa_idx;
    if (cfg.vocab_prune && impl_->output_w.type == GGMLType::Q6_K) {
        auto is_latin_utf8 = [](const std::string& s) -> bool {
            size_t i = 0, n = s.size();
            while (i < n) {
                unsigned char c = (unsigned char)s[i];
                if (c < 0x80) { ++i; continue; }
                uint32_t cp = 0;
                size_t need = 0;
                if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; need = 2; }
                else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; need = 3; }
                else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; need = 4; }
                else return true;
                if (i + need > n) return true;
                for (size_t k = 1; k < need; ++k) {
                    unsigned char ck = (unsigned char)s[i + k];
                    if ((ck & 0xC0) != 0x80) return true;
                    cp = (cp << 6) | (ck & 0x3F);
                }
                i += need;
                if (!(cp <= 0x024F || (cp >= 0x2000 && cp <= 0x26FF))) return false;
            }
            return true;
        };
        impl_->active_vocab_mask.assign(hp.vocab_size, 0);
        impl_->active_vocab_ids.reserve(hp.vocab_size);
        for (uint32_t id = 0; id < hp.vocab_size; ++id) {
            bool keep = (id < 256u || id >= kDflashTailStart || is_latin_utf8(tokenizer_.token_bytes((int32_t)id)));
            if (keep) {
                impl_->active_vocab_mask[id] = 1;
                impl_->active_vocab_ids.push_back(id);
            }
        }
        impl_->buf_active_vocab_ids = impl_->alloc_shared(impl_->active_vocab_ids.size() * sizeof(uint32_t));
        std::memcpy([impl_->buf_active_vocab_ids contents], impl_->active_vocab_ids.data(),
                    impl_->active_vocab_ids.size() * sizeof(uint32_t));
        fprintf(stderr, "[vocab-prune] Active Latin/code target LM head: %zu/%u rows (%.1f%%)\n",
                impl_->active_vocab_ids.size(), hp.vocab_size,
                100.0 * (double)impl_->active_vocab_ids.size() / (double)hp.vocab_size);
    }
    if (const char* env_mb = std::getenv("QWEN4_CKPT_KV_MB"); env_mb && *env_mb) {
        long mb = std::strtol(env_mb, nullptr, 10);
        if (mb >= 0) impl_->ckpt_kv_budget_bytes = (size_t)mb * 1024ull * 1024ull;
    }
    impl_->ckpt_spill_dir = cfg.ckpt_spill_dir;
    if (impl_->ckpt_spill_dir.empty()) {
        if (const char* env_spill = std::getenv("QWEN4_CKPT_SPILL_DIR"); env_spill && *env_spill) {
            impl_->ckpt_spill_dir = env_spill;
        }
    }
    if (impl_->ckpt_spill_dir == "none" || impl_->ckpt_spill_dir == "off") {
        impl_->ckpt_spill_dir.clear();
    }
    if (!impl_->ckpt_spill_dir.empty()) {
        if (impl_->ensure_dir_exists(impl_->ckpt_spill_dir)) {
            fprintf(stderr, "[ckpt-spill] NVMe QSA KV spill enabled: %s (RAM cap: %.0f MB)\n",
                    impl_->ckpt_spill_dir.c_str(),
                    (double)impl_->ckpt_kv_budget_bytes / (1024.0 * 1024.0));
        } else {
            fprintf(stderr, "[ckpt-spill] Failed to create spill dir %s; disabled\n",
                    impl_->ckpt_spill_dir.c_str());
            impl_->ckpt_spill_dir.clear();
        }
    }
    {
        uint64_t sig = 14695981039346656037ull;
        auto mix = [&](uint64_t v) { sig ^= v; sig *= 1099511628211ull; };
        mix((uint64_t)gguf_.file_size);
        mix((uint64_t)hp.n_layer);
        mix((uint64_t)hp.vocab_size);
        for (const auto& lp : cfg.lora_paths) {
            for (char ch : lp) mix((uint64_t)(uint8_t)ch);
        }
        if (cfg.lora_paths.empty()) {
            for (char ch : cfg.lora_path) mix((uint64_t)(uint8_t)ch);
        }
        impl_->model_sig = sig;
    }
    impl_->scan_disk_checkpoints();
    if (!impl_->disk_ckpts.empty()) {
        fprintf(stderr, "[ckpt-disk] Indexed %zu NVMe prefix checkpoint(s) in %s\n",
                impl_->disk_ckpts.size(), impl_->checkpoint_dir.c_str());
    }
    reset();

    const char* eco_label = Impl::ThermalPacer::startup_label(cfg.eco);
    const char* draft_label = has_dflash_ ? "dflash2" : (has_mtp_ ? "on" : "off");
    fprintf(stderr, "[ready] RSS: %.1f MB | Metal allocated: %.1f MB | max_seq=%u | max_batch=%u | kv=%s | ckpts=%u | MTP=%s | eco=%s\n",
            current_rss_mb(), current_metal_mb(), cfg.max_seq, cfg.max_batch, kv_format.tag, cfg.max_checkpoints, draft_label, eco_label);
    return true;
}

bool Qwen4Engine::attach_lora(const std::string& lpath, float default_scale) {
    if (!impl_ || lpath.empty()) return false;
    for (size_t i = 0; i < impl_->lora_adapter_paths.size(); ++i) {
        if (impl_->lora_adapter_paths[i] == lpath) return true;
    }

    const Qwen4HParams& hp = gguf_.hparams;
    const uint32_t adapter_idx = (uint32_t)impl_->lora_adapter_paths.size();
    const uint32_t prev_max_rank = impl_->max_lora_rank;
    uint32_t adapter_max_rank = 0;
    uint32_t n_pairs = 0;
    float alpha = 32.0f;
    id<MTLBuffer> lbuf = nil;
    std::unique_ptr<GGUFFile> lg;

    // Phase 51 (BUG-5): direct zero-copy PEFT .safetensors LoRA loading (or adapter dir).
    std::string st_path = lpath;
    struct stat lstat{};
    if (stat(lpath.c_str(), &lstat) == 0 && S_ISDIR(lstat.st_mode)) {
        st_path = lpath + "/adapter_model.safetensors";
    }
    const bool is_safetensors = st_path.size() > 12 &&
        st_path.compare(st_path.size() - 12, 12, ".safetensors") == 0;

    if (is_safetensors) {
        size_t slash = st_path.rfind('/');
        std::string cfg_path = (slash != std::string::npos ? st_path.substr(0, slash + 1) : "") + "adapter_config.json";
        if (std::ifstream cf(cfg_path); cf) {
            std::stringstream css;
            css << cf.rdbuf();
            JsonValue jcfg;
            if (JsonValue::parse(css.str(), jcfg) && jcfg.is_object()) {
                if (const auto* av = jcfg.find("lora_alpha"); av && av->is_number()) alpha = (float)av->num;
            }
        }
        int fd = ::open(st_path.c_str(), O_RDONLY);
        if (fd < 0) { fprintf(stderr, "[lora] Failed to open %s\n", st_path.c_str()); return false; }
        struct stat st{};
        if (fstat(fd, &st) != 0 || st.st_size < 16) { ::close(fd); return false; }
        const size_t fsize = (size_t)st.st_size;
        const size_t page_sz = (size_t)getpagesize();
        const size_t mlen = (fsize + page_sz - 1u) & ~(page_sz - 1u);
        void* ptr = mmap(nullptr, mlen, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) { ::close(fd); return false; }
        madvise(ptr, mlen, MADV_WILLNEED);
        uint8_t* mapped = (uint8_t*)ptr;
        uint64_t hlen = 0;
        std::memcpy(&hlen, mapped, sizeof(hlen));
        JsonValue hdr;
        if (hlen > fsize - sizeof(hlen) ||
            !JsonValue::parse(std::string((const char*)mapped + sizeof(hlen), (size_t)hlen), hdr) ||
            !hdr.is_object()) {
            munmap(mapped, mlen);
            ::close(fd);
            fprintf(stderr, "[lora] Invalid safetensors header: %s\n", st_path.c_str());
            return false;
        }
        const size_t data_base = sizeof(hlen) + (size_t)hlen;
        lbuf = [impl_->device newBufferWithBytesNoCopy:mapped length:mlen
                                               options:MTLResourceStorageModeShared deallocator:nil];
        if (!lbuf) {
            lbuf = [impl_->device newBufferWithBytes:mapped length:fsize options:MTLResourceStorageModeShared];
        }
        impl_->track_m4(lbuf);

        auto parse_st_tensor = [&](const std::string& key, TensorRef& out) -> bool {
            const JsonValue* tv = hdr.find(key);
            if (!tv || !tv->is_object()) return false;
            const JsonValue* dt = tv->find("dtype");
            const JsonValue* sh = tv->find("shape");
            const JsonValue* of = tv->find("data_offsets");
            if (!dt || !dt->is_string() || !sh || !sh->is_array() || sh->arr.size() != 2 ||
                !of || !of->is_array() || of->arr.size() != 2) return false;
            GGMLType gt = GGMLType::F32;
            if (dt->str == "F32") gt = GGMLType::F32;
            else if (dt->str == "F16") gt = GGMLType::F16;
            else if (dt->str == "BF16") gt = GGMLType::BF16;
            else return false;
            out.buf = lbuf;
            out.off = (NSUInteger)(data_base + (size_t)of->arr[0].num);
            out.type = gt;
            out.dims[0] = (uint64_t)sh->arr[1].num;
            out.dims[1] = (uint64_t)sh->arr[0].num;
            out.dims[2] = out.dims[3] = 1;
            return true;
        };
        auto bind_st_pair = [&](uint32_t il, const char* mod) -> LoRAPair {
            LoRAPair lp;
            const std::string prefixes[2] = {
                "base_model.model.model.language_model.layers." + std::to_string(il) + "." + mod,
                "base_model.model.model.layers." + std::to_string(il) + "." + mod,
            };
            for (const auto& pfx : prefixes) {
                if (parse_st_tensor(pfx + ".lora_A.weight", lp.a) &&
                    parse_st_tensor(pfx + ".lora_B.weight", lp.b)) {
                    lp.rank = (uint32_t)lp.a.dims[1];
                    lp.adapter_idx = adapter_idx;
                    lp.scale = (lp.rank > 0) ? (alpha / (float)lp.rank) : 0.0f;
                    if (lp.rank > adapter_max_rank) adapter_max_rank = lp.rank;
                    if (lp.rank > impl_->max_lora_rank) impl_->max_lora_rank = lp.rank;
                    return lp;
                }
            }
            return LoRAPair{};
        };
        struct StSlot { const char* mod; std::vector<LoRAPair> LayerWeights::*slot; };
        static constexpr StSlot kStLin[] = {
            {"linear_attn.in_proj_qkvz", &LayerWeights::lora_qkv_z},
            {"linear_attn.in_proj_ba",   &LayerWeights::lora_ba},
            {"linear_attn.out_proj",     &LayerWeights::lora_ssm_out},
        };
        static constexpr StSlot kStQsa[] = {
            {"self_attn.q_proj", &LayerWeights::lora_q},
            {"self_attn.k_proj", &LayerWeights::lora_k},
            {"self_attn.v_proj", &LayerWeights::lora_v},
            {"self_attn.o_proj", &LayerWeights::lora_o},
        };
        static constexpr StSlot kStSh[] = {
            {"mlp.shared_expert.gate_proj", &LayerWeights::lora_shexp_g},
            {"mlp.shared_expert.up_proj",   &LayerWeights::lora_shexp_u},
            {"mlp.shared_expert.down_proj", &LayerWeights::lora_shexp_d},
        };
        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            auto& lw = impl_->layers[il];
            auto attach = [&](const StSlot& s) {
                LoRAPair lp = bind_st_pair(il, s.mod);
                if (lp.valid()) { (lw.*s.slot).push_back(lp); ++n_pairs; }
            };
            if (hp.is_linear_layer(il)) { for (const auto& s : kStLin) attach(s); }
            else { for (const auto& s : kStQsa) attach(s); }
            for (const auto& s : kStSh) attach(s);
        }
        if (n_pairs == 0) {
            munmap(mapped, mlen);
            ::close(fd);
            fprintf(stderr, "[lora] Warning: no matching PEFT safetensors pairs found in %s\n", st_path.c_str());
            return false;
        }
        impl_->lora_st_maps.push_back({fd, mapped, mlen});
    } else {
        lg = std::make_unique<GGUFFile>();
        if (!lg->open(lpath, /*map_weights=*/true, /*load_tokenizer=*/false)) return false;
        alpha = lg->lora_alpha;
        const size_t page_sz = (size_t)getpagesize();
        size_t l_aligned = (lg->file_size + page_sz - 1) & ~(page_sz - 1);
        lbuf = [impl_->device newBufferWithBytesNoCopy:lg->mapped
                                                length:l_aligned
                                               options:MTLResourceStorageModeShared
                                           deallocator:nil];
        if (!lbuf) {
            lbuf = [impl_->device newBufferWithBytes:lg->mapped
                                              length:lg->file_size
                                             options:MTLResourceStorageModeShared];
        }
        impl_->track_m4(lbuf);

        auto bind_lora_pair = [&](const std::string& base) -> LoRAPair {
            LoRAPair lp;
            const auto* ta = lg->find(base + ".lora_a");
            const auto* tb = lg->find(base + ".lora_b");
            if (!ta || !tb) return lp;
            lp.a.buf = lbuf; lp.a.off = (NSUInteger)ta->file_offset; lp.a.type = ta->type;
            lp.b.buf = lbuf; lp.b.off = (NSUInteger)tb->file_offset; lp.b.type = tb->type;
            for (int d = 0; d < 4; ++d) { lp.a.dims[d] = ta->dims[d]; lp.b.dims[d] = tb->dims[d]; }
            lp.rank = (uint32_t)ta->dims[1];
            lp.adapter_idx = adapter_idx;
            lp.scale = (lp.rank > 0) ? (alpha / (float)lp.rank) : 0.0f;
            if (lp.rank > adapter_max_rank) adapter_max_rank = lp.rank;
            if (lp.rank > impl_->max_lora_rank) impl_->max_lora_rank = lp.rank;
            return lp;
        };

        struct LoraSlot { const char* name; std::vector<LoRAPair> LayerWeights::*slot; };
        static constexpr LoraSlot kLin[] = {
            {"attn_qkv_gate.weight", &LayerWeights::lora_qkv_z},
            {"ssm_beta_alpha.weight", &LayerWeights::lora_ba},
            {"ssm_out.weight", &LayerWeights::lora_ssm_out},
        };
        static constexpr LoraSlot kQsa[] = {
            {"attn_q.weight", &LayerWeights::lora_q},
            {"attn_k.weight", &LayerWeights::lora_k},
            {"attn_v.weight", &LayerWeights::lora_v},
            {"attn_output.weight", &LayerWeights::lora_o},
        };
        static constexpr LoraSlot kSh[] = {
            {"ffn_gate_shexp.weight", &LayerWeights::lora_shexp_g},
            {"ffn_up_shexp.weight", &LayerWeights::lora_shexp_u},
            {"ffn_down_shexp.weight", &LayerWeights::lora_shexp_d},
            {"ffn_down_exps.weight", &LayerWeights::lora_moe_down},
        };

        for (uint32_t il = 0; il < hp.n_layer; ++il) {
            auto& lw = impl_->layers[il];
            std::string p = "blk." + std::to_string(il) + ".";
            auto attach = [&](const LoraSlot& s) {
                LoRAPair lp = bind_lora_pair(p + s.name);
                if (lp.valid()) { (lw.*s.slot).push_back(lp); ++n_pairs; }
            };
            if (hp.is_linear_layer(il)) { for (const auto& s : kLin) attach(s); }
            else { for (const auto& s : kQsa) attach(s); }
            for (const auto& s : kSh) attach(s);
        }
        LoRAPair out_lp = bind_lora_pair("output.weight");
        if (out_lp.valid()) { impl_->lora_output.push_back(out_lp); ++n_pairs; }
        if (n_pairs == 0) {
            fprintf(stderr, "[lora] Warning: no matching LoRA pairs found in %s\n", lpath.c_str());
            return false;
        }
    }

    impl_->lora_bufs.push_back(lbuf);
    impl_->lora_adapter_paths.push_back(lpath);
    impl_->default_lora_scales.push_back(default_scale);
    impl_->active_lora_scales.push_back(default_scale);
    if (impl_->buf_lora_tmp && impl_->max_lora_rank > prev_max_rank) {
        uint32_t B = std::max<uint32_t>(cfg_.max_batch, 128u);
        impl_->buf_lora_tmp = impl_->alloc_private(B * impl_->max_lora_rank * sizeof(float));
        impl_->buf_lora_moe_tmp = impl_->alloc_private(B * hp.n_expert_used * impl_->max_lora_rank * sizeof(float));
    }
    if (default_scale != 0.0f) {
        has_lora_ = true;
        lora_scale_ = alpha * default_scale;
    }
    char scale_desc[32];
    if (default_scale == 0.0f) snprintf(scale_desc, sizeof(scale_desc), "on-demand");
    else snprintf(scale_desc, sizeof(scale_desc), "scale=%.2f", default_scale);
    fprintf(stderr, "[lora] Loaded %s: %u pairs (%s, alpha=%.1f, %s, rank=%u)\n",
            lpath.c_str(), n_pairs, is_safetensors ? "safetensors" : "gguf", alpha, scale_desc, adapter_max_rank);
    if (lg) lora_ggufs_.push_back(std::move(lg));
    return true;
}

bool Qwen4Engine::keep_weights_resident(bool active) {
    if (@available(macOS 15.0, *)) {
        auto& set = impl_->residency;
        if (!active) {
            if (set) [impl_->queue removeResidencySet:set];
            [set endResidency];
            set = nil;
            return false;
        }
        if (!set) {
            set = [impl_->device newResidencySetWithDescriptor:[MTLResidencySetDescriptor new] error:nil];
            if (!set) return false;
            for (auto buf : impl_->weight_bufs) [set addAllocation:buf];
            [set commit];
            [impl_->queue addResidencySet:set];
        }
        [set requestResidency];
        return true;
    }
    return false;
}

void Qwen4Engine::reset() {
    cur_pos_ = 0;
    mtp_pos_ = 0;
    history_.clear();
    impl_->pld.clear();
    impl_->pending_gdn_tape = {};
    if (impl_->buf_gdn_cum_log_decay) {
        std::memset([impl_->buf_gdn_cum_log_decay contents], 0, [impl_->buf_gdn_cum_log_decay length]);
        impl_->gdn_stitch_last_pos = 0;
    }
    if (impl_->df.active) {
        impl_->df.ring_seq_pos = 0;
        impl_->df.ring_ctx_len = 0;
        impl_->df.ring_write_head = 0;
    }
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        for (auto b : impl_->gdn_conv_states) [blit fillBuffer:b range:NSMakeRange(0, [b length]) value:0];
        for (auto b : impl_->gdn_ssm_states)  [blit fillBuffer:b range:NSMakeRange(0, [b length]) value:0];
        for (auto b : impl_->gdn_ia_diag)     if (b) [blit fillBuffer:b range:NSMakeRange(0, [b length]) value:0];
        if (impl_->ple_conv_state) [blit fillBuffer:impl_->ple_conv_state range:NSMakeRange(0, [impl_->ple_conv_state length]) value:0];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
}

void Qwen4Engine::clear_checkpoints() {
    kv_tokens_.clear();
    impl_->kv_written_hi = 0;
    for (auto& ck : impl_->checkpoints) {
        ck.tokens.clear();
        ck.role = Impl::CkptRole::Empty;
        ck.last_used = 0;
        impl_->release_ckpt_qsa_kv(ck);
    }
}

int32_t Qwen4Engine::eval_tokens(const int32_t* tokens, int n_tokens, float* out_logits,
                                 const std::function<bool(int)>& on_chunk) {
    return impl_->eval_tokens_internal(*this, tokens, n_tokens, out_logits, on_chunk);
}

int32_t Qwen4Engine::Impl::eval_tokens_internal(Qwen4Engine& engine, const int32_t* tokens, int n_tokens,
                                                float* out_logits, const std::function<bool(int)>& on_chunk,
                                                bool compute_logits) {
    const Qwen4HParams& hp = engine.gguf_.hparams;
    auto& history = engine.history_;
    auto& kv_tokens = engine.kv_tokens_;
    auto& cur_pos = engine.cur_pos_;
    auto& engram = engine.engram_;
    const auto& cfg = engine.cfg_;
    const int max_prev = (int)hp.ple_ngram_size - 1;
    const int eff_batch = (int)cfg.max_batch;
    const bool async_engram = (n_tokens > eff_batch && engram.is_open() && hp.has_ple);
    int cur_slot = 0;
    dispatch_group_t engram_grp = async_engram ? dispatch_group_create() : nullptr;

    const size_t base_hist_len = history.size();
    auto gather_prev = [&](int next_off, int32_t* prev_buf) -> int {
        int total_before = (int)base_hist_len + next_off;
        int n_p = std::min(max_prev, total_before);
        for (int i = 0; i < n_p; ++i) {
            int pos_in_all = total_before - n_p + i;
            if (pos_in_all < (int)base_hist_len) prev_buf[i] = history[(size_t)pos_in_all];
            else prev_buf[i] = tokens[pos_in_all - (int)base_hist_len];
        }
        return n_p;
    };

    if (async_engram) {
        int chunk0 = std::min<int>(eff_batch, n_tokens);
        int32_t prev0[8];
        int n_prev0 = gather_prev(0, prev0);
        engram.lookup_batch(tokens, chunk0, prev0, n_prev0, (float*)[buf_ple_emb[0] contents]);
    }

    const uint32_t final_pos = cur_pos + (uint32_t)n_tokens;
    ensure_kv_capacity(hp, final_pos);
    uint32_t df_keep_start = cur_pos;
    if (df.active && (uint32_t)n_tokens > df.max_ctx) {
        // Project whole chunks so checkpoint splits do not change DFlash2 matmul shapes.
        df_keep_start += (((uint32_t)n_tokens - df.max_ctx) / (uint32_t)eff_batch) * (uint32_t)eff_batch;
    }
    const bool skip_df_prefix = cur_pos < df_keep_start;
    if (skip_df_prefix) {
        // A full trailing window lands in the same ring slots across prefill splits.
        df.ring_ctx_len = 0;
        df.ring_write_head = df_keep_start % df.max_ctx;
    }

    int offset = 0;
    while (offset < n_tokens) {
        int chunk = std::min<int>(eff_batch, n_tokens - offset);
        bool is_last = (offset + chunk == n_tokens);
        int n_prev = std::min<int>(max_prev, (int)history.size());
        const int32_t* prev_ptr = n_prev > 0 ? (history.data() + history.size() - n_prev) : nullptr;
        const bool need_df_tap = df.active && (cur_pos + (uint32_t)chunk > df_keep_start);

        bool launched_next = false;
        if (async_engram && !is_last) {
            int next_off = offset + chunk;
            int next_chunk = std::min<int>(eff_batch, n_tokens - next_off);
            int next_slot = 1 - cur_slot;
            int32_t next_prev[8];
            int n_next_prev = gather_prev(next_off, next_prev);
            struct PrevCopy { int32_t v[8]; } pcopy{};
            for (int i = 0; i < n_next_prev; ++i) pcopy.v[i] = next_prev[i];
            float* dst_ptr = (float*)[buf_ple_emb[next_slot] contents];
            EngramStore* eng_ptr = &engram;
            dispatch_group_async(engram_grp, engram_q, ^{
                eng_ptr->lookup_batch(tokens + next_off, next_chunk, pcopy.v, n_next_prev, dst_ptr);
            });
            launched_next = true;
        }

        auto t_chunk = std::chrono::steady_clock::now();
        track_gdn_decay = cfg.stitch_cache && (buf_gdn_cum_log_decay != nil);
        run_trunk_chunk(hp, engram, tokens + offset, (uint32_t)chunk, prev_ptr, n_prev, cur_pos, cfg.max_seq,
                        engine.has_lora_, engine.lora_scale_, is_last && compute_logits ? 1u : 0u, /*snap_stride=*/0u,
                        -1, async_engram ? cur_slot : -1, need_df_tap, /*save_last_trunk=*/is_last);
        track_gdn_decay = false;

        if (df.active) {
            if (need_df_tap) {
                dflash_append_context_sync(0u, (uint32_t)chunk, cur_pos);
            } else {
                df.ring_seq_pos = cur_pos + (uint32_t)chunk;
            }
        }

        if (launched_next) {
            dispatch_group_wait(engram_grp, DISPATCH_TIME_FOREVER);
            cur_slot = 1 - cur_slot;
        }

        if (cur_pos + (uint32_t)chunk > kv_tokens.size()) {
            kv_tokens.resize(cur_pos + (uint32_t)chunk, -1);
        }
        std::copy_n(tokens + offset, chunk, kv_tokens.begin() + cur_pos);
        history.insert(history.end(), tokens + offset, tokens + offset + chunk);
        cur_pos += (uint32_t)chunk;
        offset += chunk;
        if (cfg.stitch_cache && buf_gdn_cum_log_decay && cur_pos >= 1024u &&
            (cur_pos >= gdn_stitch_last_pos + 1024u || (is_last && n_tokens >= 1024))) {
            capture_gdn_stitch_anchor(cur_pos);
        }
        if (on_chunk && !on_chunk(offset)) {
            if (skip_df_prefix && df.ring_ctx_len < df.max_ctx) {
                df.ring_ctx_len = 0;
                df.ring_write_head = 0;
            }
            return -1;
        }
        pacer.pace(cfg.eco, t_chunk, /*can_sleep=*/!is_last);
    }

    if (!compute_logits) return 0;
    if (out_logits) {
        std::memcpy(out_logits, [buf_logits contents], hp.vocab_size * sizeof(float));
    }
    return *(const int32_t*)[buf_argmax contents];
}

bool Qwen4Engine::probe_layer_mean(const std::vector<int32_t>& tokens, uint32_t layer_idx,
                                   int tail_tokens, std::vector<float>& out_mean) {
    if (tokens.empty() || layer_idx >= gguf_.hparams.n_layer) return false;
    const Qwen4HParams& hp = gguf_.hparams;
    reset();
    if (!impl_->buf_probe_mixed) {
        impl_->buf_probe_mixed = impl_->alloc_shared((size_t)cfg_.max_batch * hp.n_embd * sizeof(float));
    }
    int n_tok = (int)tokens.size();
    int chunk = std::min<int>(n_tok, (int)cfg_.max_batch);
    // Prefill any leading tokens beyond one chunk without probing, then probe the final chunk.
    if (n_tok > chunk) {
        impl_->probe_layer = -1;
        eval_tokens(tokens.data(), n_tok - chunk, nullptr);
    }
    impl_->probe_layer = (int)layer_idx;
    eval_tokens(tokens.data() + (n_tok - chunk), chunk, nullptr);
    impl_->probe_layer = -1;

    const float* p = (const float*)[impl_->buf_probe_mixed contents];
    int n_use = std::max(1, std::min(tail_tokens, chunk));
    out_mean.assign(hp.n_embd, 0.0f);
    for (int t = chunk - n_use; t < chunk; ++t) {
        const float* row = p + (size_t)t * hp.n_embd;
        for (uint32_t i = 0; i < hp.n_embd; ++i) out_mean[i] += row[i];
    }
    float inv = 1.0f / (float)n_use;
    for (uint32_t i = 0; i < hp.n_embd; ++i) out_mean[i] *= inv;
    return true;
}

void Qwen4Engine::profile_components() {
    const Qwen4HParams& hp = gguf_.hparams;
    auto gpu_ms_mode = [&](const char* label, int iters, bool concurrent, auto fn) {
        auto make_enc = [&](id<MTLCommandBuffer> cb) {
            return concurrent ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]
                              : [cb computeCommandEncoder];
        };
        // warmup
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = make_enc(cb);
            fn(cb, enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        double total_ms = 0.0;
        for (int i = 0; i < iters; ++i) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [impl_->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = make_enc(cb);
                fn(cb, enc);
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                total_ms += ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            }
        }
        printf("  %-34s %6.2f ms\n", label, total_ms / iters);
    };
    auto gpu_ms = [&](const char* label, int iters, auto fn) {
        gpu_ms_mode(label, iters, false, [&](id<MTLCommandBuffer>, __strong id<MTLComputeCommandEncoder>& enc) { fn(enc); });
    };

    // Seed with 16 tokens so states/KV are non-empty
    std::vector<int32_t> seed(16, 760);
    reset();
    eval_tokens(seed.data(), (int)seed.size(), nullptr);

    const uint32_t conv_dim = hp.ssm_group_count * hp.ssm_state_size * 2 + hp.ssm_inner_size;
    auto profile_batch = [&](uint32_t PB, const char* title, int iters, bool with_lm) {
        printf("\n=== GPU COMPONENT PROFILE (B=%u %s, 40 layers) ===\n", PB, title);
        char lbl[64];
        snprintf(lbl, sizeof(lbl), "B=%u HC mix+combine (80x)", PB);
        gpu_ms_mode(lbl, iters, true, [&](id<MTLCommandBuffer>, __strong id<MTLComputeCommandEncoder>& enc) {
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                const auto& lw = impl_->layers[il];
                impl_->enc_hc_mix(enc, hp, impl_->buf_res_hc, 0, lw.hc_attn_norm, lw.hc_attn_down_inject, lw.hc_attn_down, lw.hc_attn_up, PB, true, il > 0, true);
                impl_->enc_hc_combine_rms(enc, hp, impl_->buf_res_hc, impl_->buf_block_out, lw.hc_ffn_norm, PB, true);
                impl_->enc_hc_mix(enc, hp, impl_->buf_res_hc, 0, lw.hc_ffn_norm, lw.hc_ffn_down_inject, lw.hc_ffn_down, lw.hc_ffn_up, PB, true, true, true);
                if (il + 1u < hp.n_layer)
                    impl_->enc_hc_combine_rms(enc, hp, impl_->buf_res_hc, impl_->buf_block_out, impl_->layers[il + 1u].hc_attn_norm, PB, true);
                else
                    impl_->enc_hc_combine(enc, hp, impl_->buf_res_hc, impl_->buf_block_out, PB, true);
            }
        });
        snprintf(lbl, sizeof(lbl), "B=%u GDN qkvz + ba + out (30x)", PB);
        gpu_ms_mode(lbl, iters, true, [&](id<MTLCommandBuffer>, __strong id<MTLComputeCommandEncoder>& enc) {
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                if (!hp.is_linear_layer(il)) continue;
                const auto& lw = impl_->layers[il];
                impl_->enc_matmul(enc, lw.wqkv_z, impl_->buf_mixed, 0, impl_->buf_qkvz, 0, hp.n_embd, conv_dim + hp.ssm_inner_size, PB);
                impl_->enc_matmul(enc, lw.ssm_beta_alpha, impl_->buf_mixed, 0, impl_->buf_ba, 0, hp.n_embd, hp.ssm_dt_rank * 2, PB);
                impl_->enc_barrier(enc, true);
                impl_->enc_matmul(enc, lw.ssm_out, impl_->buf_gdn_out, 0, impl_->buf_block_out, 0, hp.ssm_inner_size, hp.n_embd, PB);
                impl_->enc_barrier(enc, true);
            }
        });
        snprintf(lbl, sizeof(lbl), "B=%u GDN conv+l2+rec (30x)", PB);
        gpu_ms(lbl, iters, [&](id<MTLComputeCommandEncoder> enc) {
            const uint32_t snap = with_lm && PB > 1u && (has_mtp_ || has_dflash_)
                ? verify_snap_stride(PB)
                : 0u;
            const bool prof_tape = (snap == 1u && PB >= 2u && PB <= Impl::kMaxGdnTape && !impl_->gdn_tape[0].empty());
            if (snap > 0u && !prof_tape) impl_->ensure_gdn_ssm_snaps();
            GDNParams gp{PB, conv_dim, hp.ssm_group_count, hp.ssm_dt_rank, hp.ssm_state_size, hp.rms_eps,
                         snap, -1, 0u, prof_tape ? 1u : 0u, 0u, 0u};
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                if (!hp.is_linear_layer(il)) continue;
                int li = impl_->layer_to_lin[il];
                const auto& lw = impl_->layers[il];
                [enc setComputePipelineState:impl_->p_gdn_conv1d_silu_l2];
                [enc setBuffer:impl_->buf_qkvz offset:0 atIndex:0];
                [enc setBuffer:lw.ssm_conv1d.buf offset:lw.ssm_conv1d.off atIndex:1];
                [enc setBuffer:impl_->gdn_conv_states[li] offset:0 atIndex:2];
                [enc setBuffer:impl_->buf_conv_out offset:0 atIndex:3];
                [enc setBuffer:impl_->gdn_conv_snaps[li] ? impl_->gdn_conv_snaps[li] : impl_->gdn_conv_states[li] offset:0 atIndex:4];
                [enc setBytes:&gp length:sizeof(gp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(conv_dim / 128u, (PB + 15) / 16, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc setComputePipelineState:impl_->p_gdn_rec_prefill];
                [enc setBuffer:impl_->buf_conv_out offset:0 atIndex:0];
                [enc setBuffer:impl_->buf_ba offset:0 atIndex:1];
                [enc setBuffer:lw.ssm_dt.buf offset:lw.ssm_dt.off atIndex:2];
                [enc setBuffer:lw.ssm_a.buf offset:lw.ssm_a.off atIndex:3];
                [enc setBuffer:impl_->gdn_ssm_states[li] offset:0 atIndex:4];
                [enc setBuffer:impl_->buf_gdn_out offset:0 atIndex:5];
                [enc setBuffer:impl_->gdn_ssm_snaps[li] ? impl_->gdn_ssm_snaps[li] : impl_->gdn_ssm_states[li] offset:0 atIndex:6];
                [enc setBytes:&gp length:sizeof(gp) atIndex:7];
                [enc setBuffer:!impl_->gdn_tape[0].empty() ? impl_->gdn_tape[0][li] : impl_->gdn_ssm_states[li] offset:0 atIndex:8];
                [enc setBuffer:!impl_->gdn_tape[1].empty() ? impl_->gdn_tape[1][li] : impl_->gdn_ssm_states[li] offset:0 atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, 8, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [enc setComputePipelineState:impl_->p_gdn_norm_gate];
                [enc setBuffer:impl_->buf_gdn_out offset:0 atIndex:0];
                [enc setBuffer:impl_->buf_qkvz offset:0 atIndex:1];
                [enc setBuffer:lw.ssm_norm.buf offset:lw.ssm_norm.off atIndex:2];
                [enc setBytes:&gp length:sizeof(gp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(hp.ssm_dt_rank, PB, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        });
        snprintf(lbl, sizeof(lbl), "B=%u QSA full layers (10x)", PB);
        gpu_ms_mode(lbl, iters, true, [&](id<MTLCommandBuffer>, __strong id<MTLComputeCommandEncoder>& enc) {
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                if (hp.is_linear_layer(il)) continue;
                impl_->enc_qsa_layer(enc, hp, impl_->layers[il], impl_->layer_to_qsa[il], 16, PB, cfg_.max_seq, false, 0.0f, true);
            }
        });
        snprintf(lbl, sizeof(lbl), "B=%u MoE + SharedExp (40x)", PB);
        gpu_ms_mode(lbl, iters, true, [&](id<MTLCommandBuffer> cb, __strong id<MTLComputeCommandEncoder>& enc) {
            Impl::ComputeEnc ce(enc);
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                impl_->enc_moe_layer(cb, ce, hp, impl_->layers[il], PB, true);
            }
            enc = ce.e3;
        });
        if (with_lm) {
            snprintf(lbl, sizeof(lbl), "B=%u LM Head Q6_K (1x)", PB);
            gpu_ms(lbl, iters, [&](id<MTLComputeCommandEncoder> enc) {
                impl_->enc_matmul(enc, impl_->output_w, impl_->buf_mixed, 0, impl_->buf_logits, 0, hp.n_embd, hp.vocab_size, PB);
            });
            if (!impl_->active_vocab_ids.empty()) {
                snprintf(lbl, sizeof(lbl), "B=%u LM Head pruned (1x)", PB);
                gpu_ms(lbl, iters, [&](id<MTLComputeCommandEncoder> enc) {
                    Impl::ComputeEnc ce(enc);
                    impl_->enc_lm_head_pruned(ce, hp, PB);
                });
            }
        }
    };

    profile_batch(1, "decode", 5, true);
    if (cfg_.max_batch >= 4u) profile_batch(4, "MTP verify", 3, true);
    if (cfg_.max_batch >= 8u) profile_batch(8, "DFlash verify", 3, true);
    if (cfg_.max_batch >= kMidPldBatch) profile_batch(kMidPldBatch, "mid PLD verify", 3, true);
    if (cfg_.max_batch >= kWidePldBatch) profile_batch(kWidePldBatch, "wide PLD verify", 3, true);
    if (cfg_.max_batch >= kSuperPldBatch) profile_batch(kSuperPldBatch, "super PLD verify", 3, true);

    if (has_mtp_) {
        int32_t dummy[kMaxDraft];
        impl_->run_mtp_draft_chain(hp, 760, 16, cfg_.max_seq, 3, -1, 0, 0, dummy);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) impl_->run_mtp_draft_chain(hp, 760, 16, cfg_.max_seq, 3, -1, 0, 0, dummy);
        double mtp3_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 5.0;
        printf("\n  %-34s %6.2f ms\n", "MTP draft chain (3 steps)", mtp3_ms);
    }
    if (has_dflash_) {
        std::mt19937 prng(42u);
        Impl::DFlashDraftResult df_res{};
        impl_->run_dflash_propose_block(hp, 760, 7, 0.0f, 0u, 0u, 0u, 0u, prng, df_res);
        auto td0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) impl_->run_dflash_propose_block(hp, 760, 7, 0.0f, 0u, 0u, 0u, 0u, prng, df_res);
        double df_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count() / 5.0;
        printf("  %-34s %6.2f ms\n", "DFlash2 block draft (7 proposals)", df_ms);
    }

    const uint32_t PB = std::min<uint32_t>(cfg_.max_batch, 128u);
    profile_batch(PB, "prefill", 2, false);

    // Direct A/B benchmark: B=1 QSA 1-pass vs 2-pass split-KV at seq_len=2048 & 8192
    impl_->ensure_kv_capacity(hp, 8193u);
    printf("\n=== GPU A/B PROFILE: B=1 LONG-CONTEXT QSA (10 layers) ===\n");
    for (uint32_t pos : {2048u, 8192u}) {
        char lbl[64];
        impl_->qsa_split_enabled = false;
        snprintf(lbl, sizeof(lbl), "B=1 QSA pos=%u (1-pass, 16 TG)", pos);
        gpu_ms_mode(lbl, 5, true, [&](id<MTLCommandBuffer>, __strong id<MTLComputeCommandEncoder>& enc) {
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                if (hp.is_linear_layer(il)) continue;
                impl_->enc_qsa_layer(enc, hp, impl_->layers[il], impl_->layer_to_qsa[il], pos, 1, cfg_.max_seq, false, 0.0f, true);
            }
        });
        impl_->qsa_split_enabled = true;
        snprintf(lbl, sizeof(lbl), "B=1 QSA pos=%u (split-8 g2, 64 TG)", pos);
        gpu_ms_mode(lbl, 5, true, [&](id<MTLCommandBuffer>, __strong id<MTLComputeCommandEncoder>& enc) {
            for (uint32_t il = 0; il < hp.n_layer; ++il) {
                if (hp.is_linear_layer(il)) continue;
                impl_->enc_qsa_layer(enc, hp, impl_->layers[il], impl_->layer_to_qsa[il], pos, 1, cfg_.max_seq, false, 0.0f, true);
            }
        });
    }
    fflush(stdout);
}

size_t Qwen4Engine::estimate_cached_prefix(const std::vector<int32_t>& prompt) const {
    if (!impl_ || prompt.empty()) return 0;
    const uint64_t sig = impl_->active_lora_sig;
    size_t reuse = 0;
    if (!history_.empty() && prompt.size() > history_.size() &&
        impl_->live_lora_sig == sig && impl_->live_kv_lora_sig == sig &&
        prefix_eq(history_, prompt, history_.size()) &&
        prefix_eq(kv_tokens_, history_, history_.size())) {
        reuse = history_.size();
    }
    for (const auto& ck : impl_->checkpoints) {
        size_t clen = ck.tokens.size();
        const bool live_kv_ok = (impl_->live_kv_lora_sig == sig) && prefix_eq(kv_tokens_, ck.tokens, clen);
        const bool spill_kv_ok = (ck.qsa_spill_tokens == clen && ck.qsa_spill_fd >= 0);
        if (clen > reuse && clen < prompt.size() && ck.lora_sig == sig &&
            prefix_eq(ck.tokens, prompt, clen) &&
            (live_kv_ok || ck.qsa_kv_tokens == clen || spill_kv_ok)) {
            reuse = clen;
        }
    }
    if (!impl_->checkpoint_dir.empty() && sig == impl_->default_lora_sig) {
        for (const auto& e : impl_->disk_ckpts) {
            if (e.n_tokens > reuse && e.n_tokens < prompt.size() &&
                impl_->fnv1a_tokens(prompt.data(), e.n_tokens) == e.token_hash) {
                reuse = e.n_tokens;
            }
        }
    }
    return reuse;
}

std::vector<int32_t> Qwen4Engine::generate(const std::vector<int32_t>& prompt,
                                           const SamplingParams& sp,
                                           const std::function<bool(int32_t, const std::string&)>& on_token,
                                           GenMetrics* metrics) {
    const Qwen4HParams& hp = gguf_.hparams;
    std::mt19937 rng(sp.temp > 0.0f || sp.think_temp > 0.0f ? std::random_device{}() : 42u);
    std::vector<int32_t> generated;
    if (prompt.empty()) return generated;
    using CkptRole = Impl::CkptRole;

    // Resolve active per-request LoRA scales (0 GPU overhead when muted) and compute LoRA signature.
    if (sp.has_lora_overrides) {
        for (const auto& ov : sp.lora_overrides) {
            if (!ov.first.empty() && ov.second != 0.0f) attach_lora(ov.first, 0.0f);
        }
        impl_->active_lora_scales.assign(impl_->lora_adapter_paths.size(), 0.0f);
        for (const auto& ov : sp.lora_overrides) {
            for (size_t i = 0; i < impl_->lora_adapter_paths.size(); ++i) {
                if (impl_->lora_adapter_paths[i] == ov.first) impl_->active_lora_scales[i] = ov.second;
            }
        }
    } else {
        impl_->active_lora_scales = impl_->default_lora_scales;
    }
    uint64_t new_lora_sig = 0;
    bool any_active_lora = false;
    for (size_t i = 0; i < impl_->active_lora_scales.size(); ++i) {
        float sc = impl_->active_lora_scales[i];
        if (sc != 0.0f) {
            any_active_lora = true;
            uint32_t sb = 0;
            std::memcpy(&sb, &sc, 4);
            new_lora_sig = (new_lora_sig ^ (uint64_t(i + 1) * 0x9e3779b97f4a7c15ull ^ sb)) * 1099511628211ull;
        }
    }
    auto preserve_outgoing_session = [&](size_t protect_slot) {
        if (cfg_.max_checkpoints <= 1 || history_.size() < 1024u ||
            impl_->live_kv_lora_sig != impl_->live_lora_sig ||
            !prefix_eq(kv_tokens_, history_, history_.size())) return;
        for (const auto& ck : impl_->checkpoints) {
            if (ck.tokens == history_ && ck.lora_sig == impl_->live_lora_sig &&
                (ck.qsa_kv_tokens == history_.size() ||
                 (ck.qsa_spill_tokens == history_.size() && ck.qsa_spill_fd >= 0))) return;
        }
        size_t save_slot = impl_->pick_checkpoint_slot(history_, CkptRole::PostDecode, kv_tokens_, protect_slot);
        if (save_slot != SIZE_MAX) {
            const uint64_t saved_sig = impl_->active_lora_sig;
            impl_->active_lora_sig = impl_->live_lora_sig;
            impl_->save_checkpoint(save_slot, history_, CkptRole::PostDecode, /*save_qsa_kv=*/true);
            impl_->active_lora_sig = saved_sig;
        }
    };

    has_lora_ = any_active_lora;
    impl_->active_lora_sig = new_lora_sig;
    if (new_lora_sig != impl_->live_lora_sig) {
        preserve_outgoing_session(SIZE_MAX);
        reset();
        kv_tokens_.clear();
        impl_->live_lora_sig = new_lora_sig;
        impl_->live_kv_lora_sig = new_lora_sig;
    }

    bool req_vocab_prune = cfg_.vocab_prune && !impl_->active_vocab_ids.empty() &&
                           impl_->output_w.type == GGMLType::Q6_K && (!has_lora_ || impl_->lora_output.empty());
    if (req_vocab_prune) {
        for (int32_t tid : prompt) {
            if (tid < 0 || (uint32_t)tid >= hp.vocab_size || !impl_->active_vocab_mask[(size_t)tid]) {
                req_vocab_prune = false;
                break;
            }
        }
    }
    impl_->active_vocab_prune_req = req_vocab_prune;
    const uint32_t eff_vocab = req_vocab_prune ? (uint32_t)impl_->active_vocab_ids.size() : hp.vocab_size;
    const uint32_t* eff_vocab_ids = req_vocab_prune ? impl_->active_vocab_ids.data() : nullptr;

    // Prefix reuse: check live history first, then saved multi-turn checkpoints.
    // A checkpoint at len L is sound iff prompt[0..L-1] matches and QSA KV matches both tokens and lora_sig.
    size_t reuse = 0;
    bool ckpt_hit = false;
    int best_slot = -1;
    bool best_needs_qsa = false;

    if (!history_.empty() && prompt.size() > history_.size() &&
        impl_->live_kv_lora_sig == new_lora_sig &&
        prefix_eq(history_, prompt, history_.size()) &&
        prefix_eq(kv_tokens_, history_, history_.size())) {
        reuse = history_.size();
    }

    for (size_t s = 0; s < impl_->checkpoints.size(); ++s) {
        auto& ck = impl_->checkpoints[s];
        size_t clen = ck.tokens.size();
        if (clen == 0 || clen >= prompt.size() || ck.lora_sig != new_lora_sig || !prefix_eq(ck.tokens, prompt, clen)) continue;
        if (ck.is_pinned() || ck.role == CkptRole::ChainBase) ck.last_used = ++impl_->ckpt_clock;
        const bool live_kv_ok = (impl_->live_kv_lora_sig == new_lora_sig) && prefix_eq(kv_tokens_, ck.tokens, clen);
        const bool snap_kv_ok = (ck.qsa_kv_tokens == clen) || (ck.qsa_spill_tokens == clen && ck.qsa_spill_fd >= 0);
        if ((live_kv_ok || snap_kv_ok) && (clen > reuse || (clen == reuse && best_needs_qsa && live_kv_ok))) {
            reuse = clen;
            best_slot = (int)s;
            best_needs_qsa = !live_kv_ok;
        }
    }

    // Preserve outgoing live session's QSA KV before switching sessions or running a short side-query.
    if ((best_slot >= 0 && best_needs_qsa) || (best_slot < 0 && reuse == 0)) {
        preserve_outgoing_session(best_slot >= 0 ? (size_t)best_slot : SIZE_MAX);
    }

    std::vector<int32_t> disk_toks;
    bool dirty = false;
    if (new_lora_sig == impl_->default_lora_sig && impl_->restore_disk_checkpoint(hp, prompt, reuse, disk_toks, dirty)) {
        impl_->pld.clear();
    if (impl_->buf_gdn_cum_log_decay) {
        std::memset([impl_->buf_gdn_cum_log_decay contents], 0, [impl_->buf_gdn_cum_log_decay length]);
        impl_->gdn_stitch_last_pos = 0;
    }
        history_ = disk_toks;
        kv_tokens_ = std::move(disk_toks);
        impl_->live_kv_lora_sig = new_lora_sig;
        cur_pos_ = (uint32_t)history_.size();
        reuse = history_.size();
        ckpt_hit = true;
    } else if (dirty) {
        clear_checkpoints();
        reset();
        reuse = 0;
    } else if (best_slot >= 0) {
        if (impl_->restore_checkpoint((size_t)best_slot, &hp, best_needs_qsa)) {
            impl_->pld.clear();
    if (impl_->buf_gdn_cum_log_decay) {
        std::memset([impl_->buf_gdn_cum_log_decay contents], 0, [impl_->buf_gdn_cum_log_decay length]);
        impl_->gdn_stitch_last_pos = 0;
    }
            history_ = impl_->checkpoints[(size_t)best_slot].tokens;
            if (best_needs_qsa) {
                kv_tokens_ = history_;
                impl_->live_kv_lora_sig = new_lora_sig;
            }
            cur_pos_ = (uint32_t)history_.size();
            ckpt_hit = true;
        } else {
            reuse = 0;
            reset();
        }
    } else if (reuse == 0) {
        if (!impl_->checkpoints.empty() && !impl_->checkpoints[0].tokens.empty()) {
            const auto& ck0 = impl_->checkpoints[0].tokens;
            size_t lim = std::min(ck0.size(), prompt.size());
            size_t diff_pos = 0;
            while (diff_pos < lim && ck0[diff_pos] == prompt[diff_pos]) diff_pos++;
            if (diff_pos < ck0.size()) {
                std::string old_s = tokenizer_.decode_token(ck0[diff_pos]);
                std::string new_s = (diff_pos < prompt.size()) ? tokenizer_.decode_token(prompt[diff_pos]) : "<eof>";
                fprintf(stderr, "[cache] miss vs slot0 (len=%zu): first diff at tok %zu ('%s' -> '%s')\n",
                        ck0.size(), diff_pos, old_s.c_str(), new_s.c_str());
            } else if (!prefix_eq(kv_tokens_, ck0, ck0.size())) {
                fprintf(stderr, "[cache] miss vs slot0 (len=%zu): kv_tokens mismatch (kv_len=%zu)\n",
                        ck0.size(), kv_tokens_.size());
            }
        }
        reset();
    }

    auto t_prefill0 = std::chrono::steady_clock::now();
    bool aborted = false;
    auto t_prefill1 = t_prefill0;
    auto t_dec0 = t_prefill0;
    int mtp_steps = 0, mtp_drafted = 0, mtp_accepted = 0;
    const size_t total_to_prefill = prompt.size() > reuse ? (prompt.size() - reuse) : 0;

    std::vector<std::pair<size_t, CkptRole>> ckpt_targets;
    if (cfg_.max_checkpoints > 0) {
        int32_t im_end = tokenizer_.im_end_id();
        std::vector<size_t> ends;
        for (size_t i = 0; i + 1 < prompt.size(); ++i) {
            if (prompt[i] == im_end) ends.push_back(i + 1);
        }
        auto add_target = [&](size_t pos, CkptRole role) {
            if (pos < 64 || pos <= reuse || pos >= prompt.size()) return;
            ckpt_targets.emplace_back(pos, role);
        };
        size_t pinned_boundary = sp.pinned_boundary;
        if (pinned_boundary == 0 && !ends.empty()) pinned_boundary = ends.front();
        add_target(pinned_boundary, CkptRole::PinnedHeader);
        if (cfg_.max_checkpoints >= 3) {
            const auto chain_base = std::upper_bound(ends.begin(), ends.end(), pinned_boundary);
            if (chain_base != ends.end()) add_target(*chain_base, CkptRole::ChainBase);
        }
        if (cfg_.max_checkpoints > 1) {
            if (ends.size() >= 2) add_target(ends[ends.size() - 2], CkptRole::TurnBoundary);
            if (!ends.empty()) add_target(ends.back(), CkptRole::TurnBoundary);
        }
        // Pin client-declared Anthropic cache_control breakpoints (up to 4).
        for (size_t bp_idx : sp.cache_breakpoints) {
            if (bp_idx < ends.size()) add_target(ends[bp_idx], CkptRole::ChainBase);
        }

        std::sort(ckpt_targets.begin(), ckpt_targets.end());
        ckpt_targets.erase(std::unique(ckpt_targets.begin(), ckpt_targets.end(),
                                       [](const auto& a, const auto& b) { return a.first == b.first; }),
                           ckpt_targets.end());

        // Mid-prefill coarse checkpoints inside the last long un-checkpointed span (vllm#75424).
        constexpr size_t coarse_block = 2048;
        constexpr size_t min_tail = 64;
        if (cfg_.max_checkpoints >= 3 && prompt.size() >= coarse_block + min_tail) {
            size_t gap_lo = 0, gap_hi = 0;
            size_t prev = reuse;
            for (const auto& target : ckpt_targets) {
                if (target.first > prev + coarse_block + min_tail) {
                    gap_lo = prev;
                    gap_hi = target.first;
                }
                prev = target.first;
            }
            if (prompt.size() > prev + coarse_block + min_tail) {
                gap_lo = prev;
                gap_hi = prompt.size();
            }
            if (gap_hi > gap_lo) {
                const size_t tail_coarse = ((gap_hi - min_tail) / coarse_block) * coarse_block;
                if (tail_coarse >= coarse_block && tail_coarse > gap_lo + 512u) {
                    const size_t prev_coarse = tail_coarse - coarse_block;
                    if (cfg_.max_checkpoints >= 5 && prev_coarse >= coarse_block && prev_coarse > gap_lo + 512u) {
                        add_target(prev_coarse, CkptRole::CoarsePrefill);
                    }
                    add_target(tail_coarse, CkptRole::CoarsePrefill);
                }
            }
        }
        std::sort(ckpt_targets.begin(), ckpt_targets.end());
        ckpt_targets.erase(std::unique(ckpt_targets.begin(), ckpt_targets.end(),
                                       [](const auto& a, const auto& b) { return a.first == b.first; }),
                           ckpt_targets.end());
    }

    // Optional HYPIC non-prefix edited-file QSA KV + Delta-RoPE state stitching (--stitch-cache).
    // Supports one or more disjoint unchanged trailing/middle spans (multi-file edits in a single turn).
    struct StitchSpan { size_t old_c0, new_c0, keep; };
    std::vector<StitchSpan> stitch_spans;
    size_t stitch_c_keep = 0;
    const bool can_stitch_kv = (cfg_.kv_cache == KVCacheType::F16 ||
                                cfg_.kv_cache == KVCacheType::Q8 ||
                                cfg_.kv_cache == KVCacheType::K8V4);
    if (cfg_.stitch_cache && can_stitch_kv &&
        prompt.size() > reuse + 1536u && kv_tokens_.size() >= reuse + 1024u) {
        constexpr size_t kAnchor = 16u;
        constexpr size_t kStep = 32u;
        constexpr size_t kLeadRefresh = 128u;
        constexpr size_t kTailRefresh = 256u;
        std::unordered_map<uint64_t, size_t> anchor_map;
        anchor_map.reserve((kv_tokens_.size() - reuse) / kStep + 16u);
        for (size_t op = reuse; op + kAnchor <= kv_tokens_.size(); op += kStep) {
            uint64_t h = Impl::fnv1a_tokens(kv_tokens_.data() + op, kAnchor);
            anchor_map.emplace(h, op);
        }
        size_t min_o = reuse;
        size_t min_n = reuse;
        for (size_t np = reuse + 1u; np + kAnchor <= prompt.size(); ++np) {
            if (np < min_n) { np = min_n; if (np + kAnchor > prompt.size()) break; }
            uint64_t h = Impl::fnv1a_tokens(prompt.data() + np, kAnchor);
            auto it = anchor_map.find(h);
            if (it == anchor_map.end()) continue;
            size_t op = it->second;
            if (op < min_o) continue;
            if (std::memcmp(kv_tokens_.data() + op, prompt.data() + np, kAnchor * sizeof(int32_t)) != 0) continue;
            size_t lo_o = op, lo_n = np;
            while (lo_o > min_o && lo_n > min_n && kv_tokens_[lo_o - 1] == prompt[lo_n - 1]) { --lo_o; --lo_n; }
            size_t hi_o = op + kAnchor, hi_n = np + kAnchor;
            while (hi_o < kv_tokens_.size() && hi_n < prompt.size() && kv_tokens_[hi_o] == prompt[hi_n]) { ++hi_o; ++hi_n; }
            size_t len = hi_n - lo_n;
            if (len >= 1024u && lo_n > min_n) {
                size_t lead_n0 = lo_n + kLeadRefresh;
                size_t align_pad = kLeadRefresh + ((4u - (lead_n0 & 3u)) & 3u);
                size_t max_end_n = (prompt.size() > kTailRefresh) ? (prompt.size() - kTailRefresh) : 0u;
                size_t usable_hi_n = std::min(hi_n, max_end_n);
                if (usable_hi_n > lo_n + align_pad + 768u) {
                    size_t cand_o0 = lo_o + align_pad;
                    size_t cand_n0 = lo_n + align_pad;
                    size_t cand_keep = (usable_hi_n - cand_n0) & ~3ul;
                    if (cand_keep >= 768u && cand_o0 + cand_keep <= kv_tokens_.size() &&
                        cand_n0 + cand_keep < prompt.size()) {
                        stitch_spans.push_back({cand_o0, cand_n0, cand_keep});
                        stitch_c_keep += cand_keep;
                        min_o = cand_o0 + cand_keep;
                        min_n = cand_n0 + cand_keep;
                    }
                }
            }
            np = hi_n > 0 ? (hi_n - 1u) : hi_n;
        }
    }

    size_t pf_pos = reuse;
    auto run_pf_span = [&](size_t target, bool compute_logits) -> bool {
        if (target <= pf_pos) return true;
        size_t base_done = pf_pos - reuse;
        auto cb = sp.on_prefill
            ? std::function<bool(int)>([&](int chunk_done) {
                return sp.on_prefill(base_done + (size_t)chunk_done, total_to_prefill);
            })
            : std::function<bool(int)>{};
        int32_t rc = impl_->eval_tokens_internal(*this, prompt.data() + pf_pos, (int)(target - pf_pos),
                                                 nullptr, cb, compute_logits);
        if (rc < 0) {
            aborted = true;
            return false;
        }
        pf_pos = target;
        return true;
    };

    if (!stitch_spans.empty()) {
        const uint32_t need_cap = (uint32_t)std::min<size_t>(cfg_.max_seq, prompt.size() + (size_t)sp.max_tokens + 64u);
        impl_->ensure_kv_capacity(hp, need_cap);
        // Overlap-safe ordering: right-shifting spans (new > old) right-to-left, left-shifting spans left-to-right.
        for (int si = (int)stitch_spans.size() - 1; si >= 0; --si) {
            const auto& s = stitch_spans[(size_t)si];
            if (s.new_c0 >= s.old_c0) impl_->shift_qsa_suffix_delta_rope(hp, s.old_c0, s.new_c0, s.keep);
        }
        for (size_t si = 0; si < stitch_spans.size(); ++si) {
            const auto& s = stitch_spans[si];
            if (s.new_c0 < s.old_c0) impl_->shift_qsa_suffix_delta_rope(hp, s.old_c0, s.new_c0, s.keep);
        }
        float drift_thresh = 0.35f;
        if (const char* dt_env = std::getenv("QWEN4_DRIFT_MAX"); dt_env && *dt_env) {
            float parsed = std::strtof(dt_env, nullptr);
            if (parsed > 0.0f) drift_thresh = parsed;
        }
        size_t actual_stitched = 0;
        for (const auto& s : stitch_spans) {
            // Find inner GDN stitch anchor pair [a0, a1] inside [s.old_c0, s.old_c0 + s.keep] for exact affine composition.
            int ia0 = -1, ia1 = -1;
            for (size_t i = 0; i < impl_->gdn_stitch_anchors.size(); ++i) {
                const auto& a = impl_->gdn_stitch_anchors[i];
                if (a.lora_sig != new_lora_sig) continue;
                if (a.pos >= s.old_c0 && a.pos <= s.old_c0 + s.keep) {
                    if (ia0 < 0 || a.pos < impl_->gdn_stitch_anchors[(size_t)ia0].pos) ia0 = (int)i;
                    if (ia1 < 0 || a.pos > impl_->gdn_stitch_anchors[(size_t)ia1].pos) ia1 = (int)i;
                }
            }
            const bool have_gdn_pair = (ia0 >= 0 && ia1 >= 0 &&
                impl_->gdn_stitch_anchors[(size_t)ia1].pos >= impl_->gdn_stitch_anchors[(size_t)ia0].pos + 768u);
            if (have_gdn_pair) {
                const auto& a0 = impl_->gdn_stitch_anchors[(size_t)ia0];
                const auto& a1 = impl_->gdn_stitch_anchors[(size_t)ia1];
                const size_t new_a0 = s.new_c0 + (a0.pos - s.old_c0);
                const size_t new_a1 = s.new_c0 + (a1.pos - s.old_c0);
                if (!run_pf_span(new_a0, /*compute_logits=*/false)) break;
                float rel_drift = 0.0f;
                uint32_t act_heads = 0;
                if (impl_->compose_gdn_span_with_driftguard(a0, a1, drift_thresh, rel_drift, act_heads)) {
                    cur_pos_ = (uint32_t)new_a1;
                    history_.assign(prompt.begin(), prompt.begin() + new_a1);
                    if (new_a1 > kv_tokens_.size()) kv_tokens_.resize(new_a1, -1);
                    std::copy(prompt.begin() + new_a0, prompt.begin() + new_a1, kv_tokens_.begin() + new_a0);
                    impl_->kv_written_hi = std::max<size_t>(impl_->kv_written_hi, new_a1);
                    pf_pos = new_a1;
                    actual_stitched += (new_a1 - new_a0);
                    fprintf(stderr, "[hypic] gdn-compose: span=%zu tok, active_heads=%u/960, rel_drift=%.4f (PASS <= %.2f)\n",
                            new_a1 - new_a0, act_heads, rel_drift, drift_thresh);
                } else {
                    fprintf(stderr, "[hypic] DriftGuard REJECTED span=%zu tok (rel_drift=%.4f > %.2f) -> exact prefill\n",
                            new_a1 - new_a0, rel_drift, drift_thresh);
                    if (!run_pf_span(new_a1, /*compute_logits=*/false)) break;
                }
            } else {
                if (!run_pf_span(s.new_c0, /*compute_logits=*/false)) break;
                const size_t jump_to = s.new_c0 + s.keep;
                cur_pos_ = (uint32_t)jump_to;
                history_.assign(prompt.begin(), prompt.begin() + jump_to);
                if (jump_to > kv_tokens_.size()) kv_tokens_.resize(jump_to, -1);
                std::copy(prompt.begin() + s.new_c0, prompt.begin() + jump_to, kv_tokens_.begin() + s.new_c0);
                impl_->kv_written_hi = std::max<size_t>(impl_->kv_written_hi, jump_to);
                pf_pos = jump_to;
                actual_stitched += s.keep;
            }
        }
        stitch_c_keep = actual_stitched;
        if (!aborted) {
            fprintf(stderr, "[hypic] stitched %zu span(s), %zu tok (prefill=%zu/%zu tok)\n",
                    stitch_spans.size(), stitch_c_keep,
                    prompt.size() - reuse - stitch_c_keep, prompt.size() - reuse);
        }
    }

    for (const auto& [bpos, role] : ckpt_targets) {
        if (bpos <= pf_pos) continue;
        if (!run_pf_span(bpos, /*compute_logits=*/false)) break;
        size_t slot = impl_->pick_checkpoint_slot(history_, role, kv_tokens_);
        if (slot != SIZE_MAX) impl_->save_checkpoint(slot, history_, role);
    }

    if (!aborted && pf_pos < prompt.size()) {
        run_pf_span(prompt.size(), /*compute_logits=*/true);
    }
    t_prefill1 = std::chrono::steady_clock::now();
    t_dec0 = t_prefill1;

    if (!aborted) {
    // Track <think>...</think> phase for optional 8 KB activation steering.
    const int32_t think_id = tokenizer_.think_id();
    const int32_t think_end_id = tokenizer_.think_end_id();
    bool in_think = false;
    for (int32_t tid : prompt) {
        if (tid == think_id) in_think = true;
        else if (tid == think_end_id) in_think = false;
    }

    const Tokenizer* han_tokenizer = nullptr;
    if (sp.han_damp > 0.0f && sp.han_damp < 1.0f &&
        (!sp.damp_han_skip_prompt || std::none_of(prompt.begin(), prompt.end(),
            [&](int32_t tid) { return tokenizer_.is_han_token(tid); }))) {
        han_tokenizer = &tokenizer_;
    }
    auto eff_temp = [&](bool thinking) {
        return sp.think_temp >= 0.0f && thinking ? sp.think_temp : sp.temp;
    };
    auto snap_margin_for = [&](float t) {
        if (t <= 0.0f) return 0.0f;
        const int k_eff = sp.top_k > 0 ? std::min<int>(sp.top_k, (int)hp.vocab_size) : (int)hp.vocab_size;
        const bool legacy = sp.min_p == 0.0f && sp.think_temp < 0.0f;
        float margin = INFINITY;
        if (k_eff <= 1) {
            margin = 0.0f;
        } else if (sp.top_p > 0.0f && sp.top_p < 1.0f) {
            const float tail = legacy ? 1.0f - sp.top_p : std::max(1.0f - sp.top_p, 1e-6f);
            margin = t * logf((float)(k_eff - 1) * sp.top_p / tail) + (legacy ? 1e-3f : 0.0f);
        }
        if (cfg_.adaptive_temp) margin = std::min(margin, 8.0f);
        if (sp.min_p > 0.0f && sp.min_p < 1.0f) {
            // At equality min-p still keeps the runner-up.
            const float min_p_margin = t * logf(1.0f / sp.min_p);
            margin = std::min(margin, std::nextafter(min_p_margin, INFINITY));
        }
        return margin;
    };
    const float snap_margins[] = {snap_margin_for(eff_temp(false)), snap_margin_for(eff_temp(true))};
    const float* vocab_margins = (const float*)[impl_->buf_vocab_margin contents];
    const int32_t* vocab_argmax = (const int32_t*)[impl_->buf_argmax contents];
    const float* all_logits = (const float*)[impl_->buf_logits contents];
    std::vector<uint16_t> gen_counts;
    if (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) gen_counts.resize(hp.vocab_size);
    const uint16_t* counts = gen_counts.empty() ? nullptr : gen_counts.data();
    const bool penalties_can_boost = sp.presence_penalty < 0.0f || sp.frequency_penalty < 0.0f;
    std::unique_ptr<JsonGrammar> json_gram;
    JsonGrammarState gram_state{};
    if (sp.json_mode) {
        json_gram.reset(new JsonGrammar(tokenizer_, sp.json_allowed_keys));
    }
    auto gram_state_after = [&](bool cur_thinking, const int32_t* pending_toks, int n_pending, bool& out_active) -> JsonGrammarState {
        out_active = (json_gram != nullptr) && !cur_thinking;
        if (!json_gram) return gram_state;
        JsonGrammarState st = gram_state;
        bool th = in_think;
        for (int i = 0; i < n_pending; ++i) {
            int32_t pt = pending_toks[i];
            if (pt == think_id) { th = true; continue; }
            if (pt == think_end_id) { th = false; continue; }
            if (!th) {
                JsonGrammarState nxt;
                if (json_gram->advance(st, pt, nxt)) st = nxt;
            }
        }
        out_active = !th;
        return st;
    };
    auto can_snap = [&](int row, bool thinking, const int32_t* pending_toks, int n_pending) {
        if (counts && (penalties_can_boost || token_count(vocab_argmax[row], counts, pending_toks, n_pending) > 0)) {
            return false;
        }
        if (han_tokenizer && han_tokenizer->is_han_token(vocab_argmax[row])) return false;
        if (json_gram) {
            bool gact = false;
            JsonGrammarState st = gram_state_after(thinking, pending_toks, n_pending, gact);
            if (gact && !json_gram->can_accept(st, vocab_argmax[row])) return false;
        }
        return eff_temp(thinking) <= 0.0f || vocab_margins[row] >= snap_margins[thinking];
    };
    auto filter_probs_grammar = [&](std::vector<std::pair<float, int32_t>>& probs, int row, bool thinking,
                                    const int32_t* pending_toks, int n_pending) {
        if (!json_gram) return;
        bool gact = false;
        JsonGrammarState st = gram_state_after(thinking, pending_toks, n_pending, gact);
        if (!gact) return;
        float sum = 0.0f;
        size_t w = 0;
        for (size_t i = 0; i < probs.size(); ++i) {
            if (json_gram->can_accept(st, probs[i].second)) {
                probs[w++] = probs[i];
                sum += probs[i].first;
            }
        }
        probs.resize(w);
        if (sum > 1e-12f) {
            float inv = 1.0f / sum;
            for (auto& pr : probs) pr.first *= inv;
        } else {
            int32_t best = json_gram->pick_greedy(st, all_logits + (size_t)row * eff_vocab, eff_vocab, eff_vocab_ids);
            probs.assign(1, {1.0f, best});
        }
    };
    auto sample_target = [&](int row, bool thinking, const int32_t* pending_toks = nullptr, int n_pending = 0) {
        if (can_snap(row, thinking, pending_toks, n_pending)) return vocab_argmax[row];
        if (json_gram) {
            bool gact = false;
            JsonGrammarState st = gram_state_after(thinking, pending_toks, n_pending, gact);
            if (gact) {
                const float t = eff_temp(thinking);
                if (t <= 0.0f) {
                    return json_gram->pick_greedy(st, all_logits + (size_t)row * eff_vocab, eff_vocab, eff_vocab_ids);
                }
                std::vector<std::pair<float, int32_t>> tmp_probs;
                build_filtered_probs(all_logits + (size_t)row * eff_vocab, eff_vocab, sp, t,
                                     tmp_probs, cfg_.adaptive_temp, han_tokenizer, counts, pending_toks, n_pending, eff_vocab_ids);
                filter_probs_grammar(tmp_probs, row, thinking, pending_toks, n_pending);
                return sample_from_probs(tmp_probs, rng);
            }
        }
        return sample_logits(all_logits + (size_t)row * eff_vocab, eff_vocab, sp, eff_temp(thinking),
                             rng, cfg_.adaptive_temp, han_tokenizer, counts, pending_toks, n_pending, eff_vocab_ids);
    };

    int32_t next_tok = sample_target(0, in_think);

    // Sync MTP position to end of prompt (MTP drafts on top of the trunk's last position)
    mtp_pos_ = cur_pos_ - 1;

    t_dec0 = std::chrono::steady_clock::now();
    const bool use_dflash = has_dflash_ && sp.mtp_draft > 0;
    const bool use_mtp = (has_mtp_ || use_dflash) && sp.mtp_draft > 0;
    const uint32_t max_stride1_B = use_dflash ? kMaxDflashBatch : kMaxDraft;
    uint32_t pld_max_batch = kMaxPldBatch;
    if (const char* value = std::getenv("QWEN4_MAX_PLD")) {
        char* end = nullptr;
        const long width = std::strtol(value, &end, 10);
        if (*end == '\0' && width >= 6 && width <= kMaxPldBatch) pld_max_batch = (uint32_t)width;
    }
    const char* adapt_temp_env = std::getenv("QWEN4_DF2_ADAPT_TEMP");
    const bool adapt_temp_enabled = !adapt_temp_env || std::strcmp(adapt_temp_env, "0") != 0;
    const int max_pld_draft = (int)std::min(cfg_.max_batch, pld_max_batch) - 1;
    const int base_pld_cap = std::min(max_pld_draft, (int)max_stride1_B - 1);
    const int max_k = std::min<int>(sp.mtp_draft, (int)kMaxDraft - 1);
    constexpr float ema_cutoff = 0.55f;
    int cur_k = max_k;
    int pld_cap = base_pld_cap;
    int full_super_accepts = 0;
    float ema_acc = 1.5f;
    int mtp_cooldown = 0;
    std::vector<std::pair<float, int32_t>> spec_probs;
    std::uniform_real_distribution<float> spec_u(0.0f, 1.0f);
    int pending_restore_snap = -1;
    uint32_t pending_h_slot = 0;
    uint32_t pending_df_n = 0;
    uint32_t pending_df_pos = 0;

    // DFlash already scores the special-token tail separately.
    uint32_t* extra_buf = (uint32_t*)[impl_->buf_draft_extra_ids contents];
    uint32_t draft_n_extra = 0;
    const uint32_t extra_end = use_dflash ? std::min(hp.vocab_size, kDflashTailStart) : hp.vocab_size;
    std::vector<uint8_t> extra_seen;
    if (use_mtp) extra_seen.assign((extra_end + 7u) >> 3, 0u);
    auto add_draft_extra = [&](int32_t tid) {
        if (tid < (int32_t)kDraftVocabBase || (uint32_t)tid >= extra_end || draft_n_extra >= kDraftVocabMaxExtra) return;
        uint32_t u = (uint32_t)tid;
        uint8_t mask = (uint8_t)(1u << (u & 7u));
        if (extra_seen[u >> 3] & mask) return;
        extra_seen[u >> 3] |= mask;
        extra_buf[draft_n_extra++] = u;
    };
    if (use_mtp && !use_dflash) {
        add_draft_extra(tokenizer_.eos_id());
        add_draft_extra(tokenizer_.im_start_id());
        add_draft_extra(tokenizer_.im_end_id());
        add_draft_extra(tokenizer_.think_id());
        add_draft_extra(tokenizer_.think_end_id());
        add_draft_extra(tokenizer_.tool_call_id());
        add_draft_extra(tokenizer_.tool_call_end_id());
    }
    if (use_mtp) {
        for (int32_t tid : prompt) add_draft_extra(tid);
    }

    const uint32_t eff_think_reserve = cfg_.think_budget_reserve > 0
        ? std::min<uint32_t>(cfg_.think_budget_reserve, (uint32_t)std::max(1, sp.max_tokens / 4))
        : 0u;
    uint32_t eff_think_budget = sp.think_budget_tokens > 0 ? (uint32_t)sp.think_budget_tokens : 0u;
    if (cfg_.think_max_tokens > 0) {
        eff_think_budget = (eff_think_budget > 0) ? std::min(eff_think_budget, cfg_.think_max_tokens) : cfg_.think_max_tokens;
    }
    const bool guard_active = think_end_id >= 0 &&
        (cfg_.think_loop_guard || eff_think_reserve > 0 || eff_think_budget > 0);
    std::optional<ThinkLoopWindow> think_window;
    if (guard_active && cfg_.think_loop_guard) think_window.emplace(cfg_.think_loop_window, prompt);
    uint32_t think_tokens_emitted = 0;
    bool think_repeat = false;
    std::deque<int32_t> forced_queue;
    int guard_stage = 0;
    uint32_t phrase_end_think_tok = 0;
    auto guard_next = [&](int32_t tok) -> int32_t {
        if (!guard_active || !in_think) return tok;
        const int remaining = sp.max_tokens - (int)generated.size();
        if (remaining <= 0) return tok;
        const bool budget = (eff_think_reserve > 0 && (uint32_t)remaining <= eff_think_reserve) ||
                            (eff_think_budget > 0 && think_tokens_emitted >= eff_think_budget);
        if (forced_queue.empty() && tok == think_end_id) return tok;
        if (!budget && !forced_queue.empty()) return forced_queue.front();
        if (!budget && (!think_repeat || think_tokens_emitted < cfg_.think_loop_min_tokens)) return tok;

        if (!budget && cfg_.think_loop_phrase_close) {
            if (guard_stage == 1 && think_tokens_emitted > phrase_end_think_tok + 4096u) guard_stage = 0;
            if (guard_stage == 0) {
                for (int32_t id : tokenizer_.encode(
                         "\n\nI'm going in circles. I already have enough to act. I'll decide now and stop re-checking.\n\n",
                         /*parse_special=*/false)) {
                    if (id >= 0 && (uint32_t)id < kDflashTailStart && !tokenizer_.is_stop_token(id)) {
                        forced_queue.push_back(id);
                    }
                }
                if (!forced_queue.empty()) {
                    guard_stage = 1;
                    phrase_end_think_tok = think_tokens_emitted + (uint32_t)forced_queue.size();
                    think_repeat = false;
                    think_window->clear();
                    fprintf(stderr, "[think-guard] injected phrase-close think_toks=%u phrase_toks=%zu rem=%d\n",
                            think_tokens_emitted, forced_queue.size(), remaining);
                    return forced_queue.front();
                }
            }
        }
        forced_queue.assign(1, think_end_id);
        guard_stage = 2;
        fprintf(stderr, "[think-guard] forced </think> reason=%s think_toks=%u rem=%d\n",
                budget ? "budget" : "repeat", think_tokens_emitted, remaining);
        return forced_queue.front();
    };

    auto update_think_mode = [&] {
        impl_->in_think_now = in_think;
        impl_->steer_active = in_think && (impl_->buf_steer_vec != nil) && (impl_->steer_alpha != 0.0f);
    };
    auto emit = [&](int32_t tok) -> bool {
        if (!sp.ignore_eos && tokenizer_.is_stop_token(tok)) return false;
        if (tok == think_id) in_think = true;
        else if (tok == think_end_id) {
            in_think = false;
            think_tokens_emitted = 0;
            think_repeat = false;
            guard_stage = 0;
            phrase_end_think_tok = 0;
            if (think_window) think_window->clear();
        } else if (guard_active && in_think) {
            ++think_tokens_emitted;
            if (think_window && forced_queue.empty()) {
                think_repeat = think_window->push(tok, cfg_.think_loop_repeat_12gram);
            }
        } else if (json_gram && !in_think) {
            JsonGrammarState nxt;
            if (json_gram->advance(gram_state, tok, nxt)) gram_state = nxt;
        }
        generated.push_back(tok);
        if (counts && gen_counts[tok] < UINT16_MAX) ++gen_counts[tok];
        if (use_mtp) add_draft_extra(tok);
        if (on_token) {
            if (!on_token(tok, tokenizer_.decode_token(tok))) return false;
        }
        return (int)generated.size() < sp.max_tokens;
    };

    Impl::DFlashDraftResult df_res{};
    float df_hop_cal = 0.88f;
    float df_ema_act = 2.5f, df_ema_pred = 2.5f;
    next_tok = guard_next(next_tok);
    bool keep_going = emit(next_tok);
    update_think_mode();
    impl_->pld.set_prediction(sp.prediction_tokens);
    bool sam_conservative = false;
    while (keep_going && cur_pos_ + max_stride1_B < cfg_.max_seq) {
        auto t_step = std::chrono::steady_clock::now();
        // The queue retains the emitted token until its single-row forward pass.
        const bool forced_step = !forced_queue.empty();
        if (forced_step) forced_queue.pop_front();
        if (!use_mtp) {
            int32_t tok_in = next_tok;
            eval_tokens(&tok_in, 1, nullptr);
            next_tok = forced_queue.empty() ? sample_target(0, in_think) : forced_queue.front();
            next_tok = guard_next(next_tok);
            if (!emit(next_tok)) break;
            update_think_mode();
            impl_->pacer.pace(cfg_.eco, t_step, /*can_sleep=*/true);
        } else {
            // 1. Try 0-ms Prompt Lookup Decoding (PLD); fall back to DFlash2 or FR-Spec MTP draft chain.
            int32_t batch_toks[kMaxPldBatch];
            batch_toks[0] = next_tok;
            const int remaining = sp.max_tokens - (int)generated.size();
            int max_step_draft = forced_step ? 0
                : std::min({(int)std::min(cfg_.max_batch, kMaxPldBatch) - 1, remaining - 1,
                            (int)(cfg_.max_seq - cur_pos_ - 1u)});
            if (guard_active && in_think && eff_think_reserve > 0) {
                const int before_reserve = remaining - (int)std::min((uint32_t)remaining, eff_think_reserve);
                max_step_draft = std::min(max_step_draft, before_reserve);
            }
            if (guard_active && in_think && eff_think_budget > 0) {
                const int before_cap = std::max(0, (int)eff_think_budget - (int)think_tokens_emitted);
                max_step_draft = std::min(max_step_draft, before_cap);
            }
            int step_draft = impl_->pld.lookup(history_, next_tok, max_step_draft,
                                               batch_toks + 1, use_dflash, sam_conservative);
            if (json_gram && !in_think && step_draft > 0) {
                JsonGrammarState st = gram_state;
                int ok_len = 0;
                for (; ok_len < step_draft; ++ok_len) {
                    JsonGrammarState nxt;
                    if (!json_gram->advance(st, batch_toks[1 + ok_len], nxt)) break;
                    st = nxt;
                }
                step_draft = ok_len;
            }
            bool used_pld = (step_draft >= 2);
            bool used_dflash = false;
            int trunk_restore_snap = -1;
            if (used_pld || max_step_draft == 0) {
                trunk_restore_snap = pending_restore_snap;
                pending_restore_snap = -1;
                pending_h_slot = 0;
            } else if (use_dflash) {
                int df_max = std::min<int>(kMaxDflashBatch - 1, max_step_draft);
                impl_->run_dflash_propose_block(hp, next_tok, df_max, eff_temp(in_think), draft_n_extra,
                                                 0u, pending_df_n, pending_df_pos, rng, df_res, adapt_temp_enabled,
                                                 df_hop_cal,
                                                 (json_gram && !in_think) ? json_gram.get() : nullptr,
                                                 (json_gram && !in_think) ? &gram_state : nullptr);
                pending_df_n = 0u;
                step_draft = df_res.n_draft;
                for (int k = 0; k <= step_draft; ++k) batch_toks[k] = df_res.tokens[k];
                used_dflash = true;
                trunk_restore_snap = pending_restore_snap;
                pending_restore_snap = -1;
                pending_h_slot = 0;
            } else if (cur_k == 0) {
                // Low-acceptance energy-saving B=1 cooldown (probing cur_k=1 after 16 tokens).
                if (pending_restore_snap >= 0) {
                    trunk_restore_snap = pending_restore_snap;
                    pending_restore_snap = -1;
                }
                pending_h_slot = 0;
                int32_t tok_in = next_tok;
                int n_prev_1 = std::min<int>((int)hp.ple_ngram_size - 1, (int)history_.size());
                const int32_t* prev_ptr_1 = n_prev_1 > 0 ? (history_.data() + history_.size() - n_prev_1) : nullptr;
                impl_->run_trunk_chunk(hp, engram_, &tok_in, 1, prev_ptr_1, n_prev_1,
                                       cur_pos_, cfg_.max_seq, has_lora_, lora_scale_,
                                       1, /*snap_stride=*/0u, trunk_restore_snap);
                if (cur_pos_ + 1 > kv_tokens_.size()) kv_tokens_.resize(cur_pos_ + 1, -1);
                kv_tokens_[cur_pos_] = tok_in;
                history_.push_back(tok_in);
                cur_pos_ += 1;
                pld_cap = base_pld_cap;
                full_super_accepts = 0;
                next_tok = sample_target(0, in_think);
                if (--mtp_cooldown <= 0) { cur_k = 1; ema_acc = 0.8f; }
                next_tok = guard_next(next_tok);
                if (!emit(next_tok)) break;
                update_think_mode();
                impl_->pacer.pace(cfg_.eco, t_step, /*can_sleep=*/true);
                continue;
            } else {
                step_draft = std::min(cur_k, max_step_draft);
                float draft_margins[kMaxDraft];
                impl_->run_mtp_draft_chain(hp, next_tok, cur_pos_, cfg_.max_seq, step_draft,
                                           pending_restore_snap, pending_h_slot, draft_n_extra,
                                           batch_toks, draft_margins);
                pending_restore_snap = -1;
                pending_h_slot = 0;
                // Confidence-gated verify pruning: skip verifying trailing tokens after a low-margin draft
                // (saves ~2-5 ms of wasted B=4 MoE expert reads while keeping 100% lossless verification).
                const float margin_thresh = eff_temp(in_think) > 0.0f ? 0.65f : 0.45f;
                for (int k = 0; k < step_draft - 1; ++k) {
                    if (draft_margins[k] < margin_thresh) {
                        step_draft = k + 1;
                        break;
                    }
                }
            }

            // 2. Verify all (1 + step_draft) tokens in ONE batched trunk forward pass (saving FP16 snapshots).
            uint32_t B = (uint32_t)(1 + step_draft);
            uint32_t snap_stride = verify_snap_stride(B);
            int n_prev = std::min<int>((int)hp.ple_ngram_size - 1, (int)history_.size());
            const int32_t* prev_ptr = n_prev > 0 ? (history_.data() + history_.size() - n_prev) : nullptr;
            uint32_t old_pos = cur_pos_;

            const bool used_tree = used_dflash && df_res.tree.active;
            impl_->run_trunk_chunk(hp, engram_, batch_toks, B, prev_ptr, n_prev,
                                   cur_pos_, cfg_.max_seq, has_lora_, lora_scale_,
                                   B, snap_stride, trunk_restore_snap, -1, true, false, pending_df_n,
                                   used_tree ? &df_res.tree : nullptr);
            pending_df_n = 0;

            int accepted = 0;
            int32_t next_after = 0;
            uint32_t win_path[kMaxPldBatch];
            for (uint32_t k = 0; k < B; ++k) win_path[k] = k;
            {
                // Exact speculative sampling:
                // - DDTree (greedy or sampled): exact tree walk along ancestor paths.
                // - DFlash2 (temp > 0): Exact Joint Block Verification (Sun et al., arXiv:2403.10444 Alg 2).
                // - Greedy / PLD / MTP: token-level verification (Dirac q(d)=1).
                bool verify_in_think = in_think;
                auto advance_verify_phase = [&](int32_t tok) {
                    if (tok == think_id) verify_in_think = true;
                    else if (tok == think_end_id) verify_in_think = false;
                };
                if (used_tree) {
                    int cur = 0;
                    win_path[0] = 0u;
                    int32_t path_toks[kMaxDflashBatch];
                    while (true) {
                        const float t = eff_temp(verify_in_think);
                        if (t <= 0.0f || can_snap(cur, verify_in_think, path_toks, accepted)) {
                            int32_t want = sample_target(cur, verify_in_think, path_toks, accepted);
                            int found = -1;
                            for (int b = cur + 1; b < (int)B; ++b) {
                                if (df_res.tree.parents[b] == cur && batch_toks[b] == want) {
                                    found = b;
                                    break;
                                }
                            }
                            if (found >= 0) {
                                path_toks[accepted] = want;
                                accepted++;
                                win_path[accepted] = (uint32_t)found;
                                advance_verify_phase(want);
                                cur = found;
                            } else {
                                next_after = want;
                                break;
                            }
                        } else {
                            // Exact multi-branch residual speculative tree sampling (SpecInfer/EAGLE-2).
                            build_filtered_probs(all_logits + (size_t)cur * eff_vocab, eff_vocab, sp, t,
                                                 spec_probs, cfg_.adaptive_temp, han_tokenizer, counts, path_toks, accepted, eff_vocab_ids);
                            filter_probs_grammar(spec_probs, cur, verify_in_think, path_toks, accepted);
                            int accepted_child = -1;
                            for (int b = cur + 1; b < (int)B; ++b) {
                                if (df_res.tree.parents[b] != cur) continue;
                                int32_t ctok = batch_toks[b];
                                float p_c = 0.0f;
                                for (const auto& pr : spec_probs) {
                                    if (pr.second == ctok) { p_c = pr.first; break; }
                                }
                                float q_c = std::max(df_res.node_q[b], 1e-6f);
                                float acc_p = std::min(1.0f, p_c / q_c);
                                if (spec_u(rng) < acc_p) {
                                    accepted_child = b;
                                    break;
                                }
                                // Residual update: subtract accepted mass q_c on rejected child token and renormalize.
                                float sum_r = 0.0f;
                                for (auto& pr : spec_probs) {
                                    if (pr.second == ctok) pr.first = std::max(0.0f, pr.first - q_c);
                                    sum_r += pr.first;
                                }
                                if (sum_r > 1e-12f) {
                                    float inv_r = 1.0f / sum_r;
                                    for (auto& pr : spec_probs) pr.first *= inv_r;
                                }
                            }
                            if (accepted_child >= 0) {
                                int32_t ctok = batch_toks[accepted_child];
                                path_toks[accepted] = ctok;
                                accepted++;
                                win_path[accepted] = (uint32_t)accepted_child;
                                advance_verify_phase(ctok);
                                cur = accepted_child;
                            } else {
                                next_after = sample_from_probs(spec_probs, rng);
                                break;
                            }
                        }
                    }
                } else if (used_dflash && (sp.temp > 0.0f || sp.think_temp > 0.0f)) {
                    // Precompute target distributions along the drafted chain up to the first zero-prob token.
                    std::vector<std::vector<std::pair<float, int32_t>>> slot_probs(step_draft);
                    std::vector<bool> slot_valid(step_draft, false);
                    auto find_df_q = [&](int slot, int32_t tok, float missing = 0.0f) -> float {
                        for (int c = 0; c < 16; ++c) {
                            if ((int32_t)df_res.cand_ids[slot][c] == tok) return df_res.q_rows[slot][c];
                        }
                        return missing;
                    };
                    auto ensure_slot_probs = [&](int slot, bool slot_in_think) {
                        if (slot_valid[slot]) return;
                        const float t = eff_temp(slot_in_think);
                        if (can_snap(slot, slot_in_think, batch_toks + 1, slot) || t <= 0.0f) {
                            int32_t best = sample_target(slot, slot_in_think, batch_toks + 1, slot);
                            slot_probs[slot].assign(1, {1.0f, best});
                        } else {
                            build_filtered_probs(all_logits + (size_t)slot * eff_vocab, eff_vocab, sp, t,
                                                 slot_probs[slot], cfg_.adaptive_temp, han_tokenizer,
                                                 counts, batch_toks + 1, slot, eff_vocab_ids);
                        }
                        slot_valid[slot] = true;
                    };

                    // Track think state at every slot 0..step_draft (step_draft < kMaxDflashBatch)
                    bool slot_think[kMaxDflashBatch + 1];
                    slot_think[0] = verify_in_think;
                    for (int k = 1; k <= step_draft; ++k) {
                        bool st = slot_think[k - 1];
                        if (batch_toks[k] == think_id) st = true;
                        else if (batch_toks[k] == think_end_id) st = false;
                        slot_think[k] = st;
                    }

                    int tau = 0;
                    double p_tau = 1.0;
                    double p_cur = 1.0;
                    for (int i = 1; i <= step_draft; ++i) {
                        const int k = i - 1;
                        ensure_slot_probs(k, slot_think[k]);
                        const int32_t draft_tok = batch_toks[i];
                        double mb = 0.0;
                        for (const auto& c : slot_probs[k]) {
                            if (c.second == draft_tok) { mb = (double)c.first; break; }
                        }
                        const double ms = (double)find_df_q(k, draft_tok, 1.0f);
                        const double p_i = (ms > 1e-12) ? std::min(p_cur * (mb / ms), 1.0) : 0.0;
                        p_cur = p_i;
                        if (p_i <= 1e-15) break;

                        double h_i = 0.0;
                        if (i == step_draft) {
                            h_i = p_i;
                        } else {
                            ensure_slot_probs(i, slot_think[i]);
                            double s_i = 0.0;
                            for (const auto& c : slot_probs[i]) {
                                double rv = p_i * (double)c.first - (double)find_df_q(i, c.second, 0.0f);
                                if (rv > 0.0) s_i += rv;
                            }
                            if (s_i > 1e-15) {
                                h_i = s_i / (s_i + (1.0 - p_i));
                            }
                        }
                        if ((double)spec_u(rng) <= h_i) {
                            tau = i;
                            p_tau = p_i;
                        }
                    }

                    accepted = tau;
                    if (tau == step_draft) {
                        next_after = forced_queue.empty()
                            ? sample_target(step_draft, slot_think[step_draft], batch_toks + 1, step_draft)
                            : forced_queue.front();
                    } else {
                        ensure_slot_probs(tau, slot_think[tau]);
                        double res_sum = 0.0;
                        std::vector<std::pair<float, int32_t>> res_probs;
                        res_probs.reserve(slot_probs[tau].size());
                        for (const auto& c : slot_probs[tau]) {
                            double rv = p_tau * (double)c.first - (double)find_df_q(tau, c.second, 0.0f);
                            if (rv > 0.0) {
                                res_probs.push_back({(float)rv, c.second});
                                res_sum += rv;
                            }
                        }
                        if (res_sum > 1e-12) {
                            const float inv_sum = (float)(1.0 / res_sum);
                            for (auto& r : res_probs) r.first *= inv_sum;
                            next_after = sample_from_probs(res_probs, rng);
                        } else {
                            next_after = sample_from_probs(slot_probs[tau], rng);
                        }
                    }
                } else {
                    bool rejected = false;
                    for (int k = 0; k < step_draft; ++k) {
                        if (k > 0) advance_verify_phase(batch_toks[k]);
                        int32_t draft_tok = batch_toks[k + 1];
                        const float t = eff_temp(verify_in_think);
                        if (can_snap(k, verify_in_think, batch_toks + 1, k) || t <= 0.0f) {
                            const int32_t best = sample_target(k, verify_in_think, batch_toks + 1, k);
                            if (best == draft_tok) {
                                accepted++;
                            } else {
                                next_after = best;
                                rejected = true;
                                break;
                            }
                            continue;
                        }
                        build_filtered_probs(all_logits + (size_t)k * eff_vocab, eff_vocab, sp, t,
                                             spec_probs, cfg_.adaptive_temp, han_tokenizer, counts, batch_toks + 1, k, eff_vocab_ids);
                        float p_draft = 0.0f;
                        for (const auto& c : spec_probs) {
                            if (c.second == draft_tok) { p_draft = c.first; break; }
                        }
                        if (spec_u(rng) < p_draft) {
                            accepted++;
                        } else {
                            next_after = sample_from_probs(spec_probs, rng, draft_tok);
                            rejected = true;
                            break;
                        }
                    }
                    if (!rejected) {
                        if (step_draft > 0) advance_verify_phase(batch_toks[step_draft]);
                        next_after = forced_queue.empty()
                            ? sample_target(step_draft, verify_in_think, batch_toks + 1, step_draft) : forced_queue.front();
                    }
                }
            }

            // Stop the commit before a forced token so it gets its own B=1 step.
            int committed = 0;
            for (; committed < accepted; ++committed) {
                const int32_t tok = batch_toks[win_path[committed + 1]];
                const int32_t guarded_tok = guard_next(tok);
                if (!forced_queue.empty()) {
                    next_after = guarded_tok;
                    break;
                }
                const size_t emitted = generated.size();
                if (!emit(tok)) {
                    if (generated.size() != emitted) ++committed;
                    keep_going = false;
                    break;
                }
            }
            accepted = committed;
            if (keep_going && forced_queue.empty()) next_after = guard_next(next_after);
            else if (keep_going && forced_step) next_after = guard_next(next_after);

            const bool full_super = used_pld && pld_cap < max_pld_draft && pld_cap == (int)kSuperPldBatch - 1 &&
                                    step_draft == (int)kSuperPldBatch - 1 && accepted == step_draft;
            full_super_accepts = full_super ? full_super_accepts + 1 : 0;
            if (used_pld) {
                impl_->pld.note_commit(accepted);
                sam_conservative = (step_draft >= 16 && accepted < 4);
                if (accepted == step_draft) {
                    if (full_super_accepts >= 2) {
                        pld_cap = max_pld_draft;
                    } else if (step_draft >= (int)kWidePldBatch - 1) {
                        pld_cap = std::max(pld_cap, std::min(max_pld_draft, (int)kSuperPldBatch - 1));
                    } else if (step_draft >= (int)kMidPldBatch - 1) {
                        pld_cap = std::max(pld_cap, std::min(max_pld_draft, (int)kWidePldBatch - 1));
                    } else if (step_draft >= base_pld_cap) {
                        pld_cap = std::max(pld_cap, std::min(max_pld_draft, (int)kMidPldBatch - 1));
                    }
                } else if (accepted < base_pld_cap) {
                    pld_cap = base_pld_cap;
                } else if (accepted < (int)kMidPldBatch - 1) {
                    pld_cap = std::min(pld_cap, (int)kMidPldBatch - 1);
                } else if (accepted < (int)kWidePldBatch - 1) {
                    pld_cap = std::min(pld_cap, (int)kWidePldBatch - 1);
                } else if (accepted < (int)kSuperPldBatch - 1) {
                    pld_cap = std::min(pld_cap, (int)kSuperPldBatch - 1);
                }
            } else {
                sam_conservative = false;
                pld_cap = base_pld_cap;
                if (!use_dflash && step_draft > 0) {
                    ema_acc = 0.75f * ema_acc + 0.25f * (float)accepted;
                    if (accepted == step_draft && cur_k < max_k) cur_k++;
                    else if (accepted == 0 && cur_k > 1) cur_k--;
                    else if (accepted == 1 && cur_k > 3) cur_k--;
                    else if (cur_k == 1 && ema_acc < ema_cutoff) { cur_k = 0; mtp_cooldown = 16; }
                }
            }

            mtp_steps++;
            mtp_drafted += step_draft;
            mtp_accepted += accepted;

            // Advance history, kv_tokens_ & cur_pos_ by (1 + accepted) tokens
            if (cur_pos_ + (uint32_t)(1 + accepted) > kv_tokens_.size()) {
                kv_tokens_.resize(cur_pos_ + (uint32_t)(1 + accepted), -1);
            }
            for (int k = 0; k <= accepted; ++k) {
                int32_t tok_k = batch_toks[win_path[k]];
                kv_tokens_[cur_pos_ + (uint32_t)k] = tok_k;
                history_.push_back(tok_k);
            }
            cur_pos_ += (uint32_t)(1 + accepted);
            const size_t overwritten_end = std::min<size_t>(kv_tokens_.size(), old_pos + B);
            std::fill(kv_tokens_.begin() + cur_pos_, kv_tokens_.begin() + overwritten_end, -1);
            if (has_dflash_) {
                pending_df_n = (uint32_t)(1 + accepted);
                pending_df_pos = old_pos;
            }

            // Restore the last snapshot at or before the committed token, then replay any gap.
            pending_restore_snap = -1;
            const uint32_t win_node = win_path[accepted];
            const bool used_gdn_tape = (snap_stride == 1u && B >= 2u && B <= Impl::kMaxGdnTape &&
                                        impl_->ia_deltanet_lambda == 0.0f && !impl_->gdn_tape[0].empty());
            if (used_gdn_tape) {
                uint32_t rpath = 0u;
                for (int k = 0; k <= accepted; ++k) {
                    rpath |= (win_path[k] & 0xFu) << (4u * (uint32_t)k);
                }
                impl_->pending_gdn_tape = {true, (uint32_t)(1 + accepted), rpath};
            }
            if (used_tree) {
                if (df_res.expected_acc > 0.15f) {
                    df_ema_act = 0.88f * df_ema_act + 0.12f * (float)accepted;
                    df_ema_pred = 0.88f * df_ema_pred + 0.12f * df_res.expected_acc;
                    df_hop_cal = std::max(0.35f, std::min(1.15f, df_ema_act / std::max(df_ema_pred, 0.25f)));
                }
                bool need_compact = false;
                for (int k = 1; k <= accepted; ++k) {
                    if (win_path[k] != (uint32_t)k) { need_compact = true; break; }
                }
                impl_->pending_tree.active = true;
                impl_->pending_tree.prev_pos0 = old_pos;
                impl_->pending_tree.win_len = (uint32_t)(1 + accepted);
                impl_->pending_tree.need_compact = need_compact;
                for (int k = 0; k <= accepted; ++k) impl_->pending_tree.win_path[k] = win_path[k];
                if (win_node + 1u < B) pending_restore_snap = (int)win_node;
                pending_h_slot = win_node;
            } else {
                if (accepted < step_draft) {
                    uint32_t snap_slot = (uint32_t)accepted / snap_stride;
                    uint32_t snap_tok = snap_slot * snap_stride;
                    uint32_t rem = (uint32_t)accepted - snap_tok;
                    if (rem == 0u) {
                        pending_restore_snap = (int)snap_slot;
                    } else {
                        // Replay leaves the captured taps intact for the next draft or trunk pass.
                        size_t replay_hist_pos = history_.size() - (size_t)rem;
                        int n_prev_r = std::min<int>((int)hp.ple_ngram_size - 1, (int)replay_hist_pos);
                        const int32_t* prev_ptr_r = n_prev_r > 0 ? (history_.data() + replay_hist_pos - n_prev_r) : nullptr;
                        impl_->run_trunk_chunk(hp, engram_, batch_toks + snap_tok + 1, rem, prev_ptr_r, n_prev_r,
                                               cur_pos_ - rem, cfg_.max_seq, has_lora_, lora_scale_,
                                               0u, /*snap_stride=*/0u, (int)snap_slot, -1, /*capture_dflash=*/false);
                    }
                }
                pending_h_slot = (uint32_t)accepted;
            }

            if (!keep_going) break;

            next_tok = next_after;
            if (!emit(next_tok)) break;
            update_think_mode();
            impl_->pacer.pace(cfg_.eco, t_step, /*can_sleep=*/true);
        }
    }
    impl_->flush_pending_tree_commit(hp);
    impl_->flush_pending_mtp_state(hp, pending_restore_snap, pending_h_slot);
    if (pending_df_n > 0u) {
        impl_->dflash_append_context_sync(0u, pending_df_n, pending_df_pos);
        pending_df_n = 0u;
    }
    impl_->in_think_now = false;
    impl_->steer_active = false;
    impl_->active_vocab_prune_req = false;
    }

    auto t_dec1 = std::chrono::steady_clock::now();
    // Save end-of-turn checkpoint so branching from an earlier turn after another turn is instant
    if (!aborted && cfg_.max_checkpoints > 1 && generated.size() >= 16 && history_.size() >= 64) {
        size_t slot = impl_->pick_checkpoint_slot(history_, CkptRole::PostDecode, kv_tokens_);
        if (slot != SIZE_MAX && impl_->checkpoints[slot].tokens != history_) {
            impl_->save_checkpoint(slot, history_, CkptRole::PostDecode);
        }
    }
    if (!aborted && generated.size() >= 16) {
        impl_->pld.ingest_global(generated.data(), generated.size());
    }
    if (metrics) {
        metrics->prompt_tokens = (int)prompt.size();
        metrics->cached_prefix_tokens = (int)(reuse + stitch_c_keep);
        metrics->checkpoint_hit = ckpt_hit;
        metrics->aborted = aborted;
        metrics->generated_tokens = (int)generated.size();
        metrics->prefill_ms = std::chrono::duration<double, std::milli>(t_prefill1 - t_prefill0).count();
        metrics->decode_ms  = std::chrono::duration<double, std::milli>(t_dec1 - t_dec0).count();
        metrics->mtp_steps = mtp_steps;
        metrics->mtp_drafted = mtp_drafted;
        metrics->mtp_accepted = mtp_accepted;
        metrics->rss_mb = current_rss_mb();
        metrics->metal_mb = current_metal_mb();
        metrics->engram = engram_.stats();
    }
    return generated;
}

bool Qwen4Engine::warm_tokens(const std::vector<int32_t>& prompt, GenMetrics* metrics) {
    if (prompt.empty()) return true;
    const auto& hp = gguf_.hparams;
    auto prefix_eq = [](const std::vector<int32_t>& a, const std::vector<int32_t>& b, size_t n) {
        return a.size() >= n && b.size() >= n &&
               std::memcmp(a.data(), b.data(), n * sizeof(int32_t)) == 0;
    };
    size_t reuse = 0;
    if (!history_.empty() && history_.size() <= prompt.size() &&
        prefix_eq(history_, prompt, history_.size()) &&
        prefix_eq(kv_tokens_, history_, history_.size())) {
        reuse = history_.size();
    } else {
        reset();
    }
    auto t0 = std::chrono::steady_clock::now();
    if (prompt.size() > reuse) {
        const uint32_t need_cap = (uint32_t)std::min<size_t>(cfg_.max_seq, prompt.size() + 64u);
        impl_->ensure_kv_capacity(hp, need_cap);
        int32_t rc = impl_->eval_tokens_internal(*this, prompt.data() + reuse,
                                                 (int)(prompt.size() - reuse), nullptr, {},
                                                 /*compute_logits=*/false);
        if (rc < 0) return false;
    }
    if (cfg_.max_checkpoints > 0 && history_.size() >= 64) {
        impl_->live_kv_lora_sig = impl_->active_lora_sig;
        size_t slot = impl_->pick_checkpoint_slot(history_, Impl::CkptRole::TurnBoundary, kv_tokens_);
        if (slot != SIZE_MAX) impl_->save_checkpoint(slot, history_, Impl::CkptRole::TurnBoundary, /*save_qsa_kv=*/true);
    }
    auto t1 = std::chrono::steady_clock::now();
    if (metrics) {
        metrics->prompt_tokens = (int)prompt.size();
        metrics->cached_prefix_tokens = (int)reuse;
        metrics->prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        metrics->rss_mb = current_rss_mb();
        metrics->metal_mb = current_metal_mb();
    }
    return true;
}

} // namespace qwen4
