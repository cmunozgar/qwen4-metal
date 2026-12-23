#pragma once

#include "gguf.h"

#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct EngramStats {
    uint64_t lookups = 0;
    uint64_t cache_hits = 0;
    uint64_t ssd_reads = 0;
    double total_read_ms = 0.0;
};

// NVMe-streamed Engram (per_layer_token_embd) reader with F_NOCACHE so the 11.5 GB table
// never bloats macOS unified buffer cache / RSS, backed by a bounded raw-row cache.
class EngramStore {
public:
    EngramStore() = default;
    ~EngramStore();
    EngramStore(const EngramStore&) = delete;
    EngramStore& operator=(const EngramStore&) = delete;

    bool open(const std::string& engram_gguf_path, const Qwen4HParams& hp, size_t cache_mb = 32);
    void close();
    bool is_open() const { return fd_ >= 0; }

    // Computes the 16 n-gram row indices for a sequence of tokens ending at each position
    // and fills out_emb[n_tokens * 2048] (f32).
    // prev_tokens holds up to (ngram_size - 1) tokens preceding tokens[0], oldest first.
    void lookup_batch(const int32_t* tokens, int n_tokens,
                      const int32_t* prev_tokens, int n_prev,
                      float* out_emb, const int32_t* tree_parents = nullptr);

    const EngramStats& stats() const { return stats_; }
    size_t cache_bytes() const { return cache_bytes_; }

private:
    void read_and_dequant_row(uint32_t row_idx, float* dst);

    int fd_ = -1;
    uint64_t tensor_file_offset_ = 0;
    uint64_t n_rows_ = 0;
    GGMLType type_ = GGMLType::IQ4_NL;
    size_t row_bytes_ = 72;
    Qwen4HParams hp_;

    // 8-way set-associative exact-LRU raw quantized row cache (cache_slots_ is a power of 2, multiple of 8).
    // Storing raw IQ4_NL bytes (72 B/row) fits ~262K rows in ~19 MB RAM.
    size_t cache_slots_ = 0;
    size_t cache_sets_ = 0;
    size_t cache_bytes_ = 0;
    std::vector<uint32_t> cache_tags_; // UINT32_MAX = empty
    std::vector<uint32_t> cache_lru_;  // per-set 8-nibble exact LRU order (nibble 0 = MRU, nibble 7 = LRU)
    std::vector<uint8_t> cache_data_;

    // Persistent scratch buffers (avoids per-call malloc/free on decode & prefill).
    struct PendingMiss { int out_idx; uint32_t uniq_idx; };
    std::vector<uint32_t> scratch_row_ids_;
    std::vector<PendingMiss> scratch_misses_;
    std::vector<uint32_t> scratch_uniq_rows_;
    std::vector<size_t> scratch_uniq_slots_;
    std::vector<uint8_t> scratch_tmp_raw_;
    std::vector<uint32_t> scratch_d_row_;
    std::vector<uint32_t> scratch_d_uid_;

    EngramStats stats_;
};

} // namespace qwen4
