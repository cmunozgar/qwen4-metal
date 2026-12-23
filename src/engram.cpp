#include "engram.h"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

namespace qwen4 {

namespace {

static constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static inline float fp16_to_fp32(uint16_t h) {
#if defined(__aarch64__) || defined(__ARM_FP16_FORMAT_IEEE)
    __fp16 f;
    std::memcpy(&f, &h, sizeof(f));
    return (float)f;
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
#endif
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

static void dequant_iq4_nl(const uint8_t* src, float* dst, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        uint16_t d16;
        std::memcpy(&d16, src, 2);
        float d = fp16_to_fp32(d16);
        const uint8_t* qs = src + 2;
        for (int j = 0; j < 16; ++j) {
            dst[j]      = d * kValuesIQ4NL[qs[j] & 0x0F];
            dst[j + 16] = d * kValuesIQ4NL[qs[j] >> 4];
        }
        src += 18;
        dst += 32;
    }
}

static void dequant_q8_0(const uint8_t* src, float* dst, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        uint16_t d16;
        std::memcpy(&d16, src, 2);
        float d = fp16_to_fp32(d16);
        const int8_t* qs = (const int8_t*)(src + 2);
        for (int j = 0; j < 32; ++j) dst[j] = d * qs[j];
        src += 34;
        dst += 32;
    }
}

static void dequant_q5_1(const uint8_t* src, float* dst, int n) {
    const int nb = n / 32;
    for (int i = 0; i < nb; ++i) {
        uint16_t d16, m16;
        std::memcpy(&d16, src, 2);
        std::memcpy(&m16, src + 2, 2);
        float d = fp16_to_fp32(d16);
        float m = fp16_to_fp32(m16);
        uint32_t qh;
        std::memcpy(&qh, src + 4, 4);
        const uint8_t* qs = src + 8;
        for (int j = 0; j < 16; ++j) {
            uint8_t xh0 = ((qh >> j) & 1u) << 4;
            uint8_t xh1 = ((qh >> (j + 16)) & 1u) << 4;
            dst[j]      = d * ((qs[j] & 0x0F) | xh0) + m;
            dst[j + 16] = d * ((qs[j] >> 4)   | xh1) + m;
        }
        src += 24;
        dst += 32;
    }
}

static void dequant_bf16(const uint8_t* src, float* dst, int n) {
    const uint16_t* p = (const uint16_t*)src;
    for (int i = 0; i < n; ++i) dst[i] = bf16_to_fp32(p[i]);
}

static inline void dequant_row(GGMLType type, const uint8_t* src, float* dst, int dim) {
    switch (type) {
        case GGMLType::IQ4_NL: dequant_iq4_nl(src, dst, dim); break;
        case GGMLType::Q8_0:   dequant_q8_0(src, dst, dim); break;
        case GGMLType::Q5_1:   dequant_q5_1(src, dst, dim); break;
        case GGMLType::BF16:   dequant_bf16(src, dst, dim); break;
        default: std::memset(dst, 0, (size_t)dim * sizeof(float)); break;
    }
}

} // namespace

EngramStore::~EngramStore() { close(); }

void EngramStore::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

bool EngramStore::open(const std::string& engram_gguf_path, const Qwen4HParams& hp, size_t cache_mb) {
    close();
    hp_ = hp;

    GGUFFile hdr;
    if (!hdr.open(engram_gguf_path, /*map_weights=*/false, /*load_tokenizer=*/false)) {
        return false;
    }
    const GGUFTensorInfo* ti = hdr.find("per_layer_token_embd.weight");
    if (!ti) {
        fprintf(stderr, "Engram file missing per_layer_token_embd.weight: %s\n", engram_gguf_path.c_str());
        return false;
    }
    if (ti->dims[0] != hp_.ple_head_dim) {
        fprintf(stderr, "Engram dim mismatch: expected %u, got %llu\n", hp_.ple_head_dim, ti->dims[0]);
        return false;
    }

    tensor_file_offset_ = ti->file_offset;
    n_rows_ = ti->dims[1];
    type_ = ti->type;
    row_bytes_ = ggml_row_bytes(type_, (int64_t)ti->dims[0]);
    hdr.close();

    fd_ = ::open(engram_gguf_path.c_str(), O_RDONLY);
    if (fd_ < 0) return false;

    // Bypass macOS unified buffer cache so streaming the 11.5 GB table never consumes RAM.
    fcntl(fd_, F_NOCACHE, 1);

    size_t target_bytes = cache_mb * 1024ull * 1024ull;
    size_t per_slot = row_bytes_ + sizeof(uint32_t);
    size_t slots = 8;
    while (slots * 2 * per_slot <= target_bytes) slots *= 2;
    cache_slots_ = slots;
    cache_sets_  = slots >> 3;
    cache_bytes_ = slots * per_slot + cache_sets_ * sizeof(uint32_t);
    cache_tags_.assign(slots, UINT32_MAX);
    cache_lru_.assign(cache_sets_, 0x76543210u);
    cache_data_.resize(slots * row_bytes_);

    fprintf(stderr, "[engram] NVMe F_NOCACHE stream ready: %llu rows x %u (%s, %zu B/row), 8-way LRU cache: %.1f MB (%zu rows)\n",
            n_rows_, hp_.ple_head_dim, ggml_type_name(type_), row_bytes_,
            (double)cache_bytes_ / (1024.0 * 1024.0), cache_slots_);
    return true;
}

static inline void lru8_touch(uint32_t& order, uint32_t way) {
    uint32_t o = order;
    if ((o & 0xFu) == way) return;
    uint32_t out = way;
    uint32_t sh = 4u;
    for (uint32_t i = 0; i < 8u; ++i) {
        uint32_t w = (o >> (i * 4u)) & 0xFu;
        if (w != way) {
            out |= (w << sh);
            sh += 4u;
        }
    }
    order = out;
}

void EngramStore::read_and_dequant_row(uint32_t row_idx, float* dst) {
    stats_.lookups++;
    size_t set = ((size_t)(row_idx * 2654435761u)) & (cache_sets_ - 1);
    size_t base = set << 3;
    for (size_t w = 0; w < 8; ++w) {
        if (cache_tags_[base + w] == row_idx) {
            stats_.cache_hits++;
            lru8_touch(cache_lru_[set], (uint32_t)w);
            dequant_row(type_, cache_data_.data() + (base + w) * row_bytes_, dst, (int)hp_.ple_head_dim);
            return;
        }
    }
    uint32_t victim_w = (cache_lru_[set] >> 28) & 7u;
    for (uint32_t w = 0; w < 8u; ++w) {
        if (cache_tags_[base + w] == UINT32_MAX) { victim_w = w; break; }
    }
    lru8_touch(cache_lru_[set], victim_w);
    size_t victim = base + victim_w;
    uint8_t* slot_ptr = cache_data_.data() + victim * row_bytes_;
    auto t0 = std::chrono::steady_clock::now();
    off_t off = (off_t)(tensor_file_offset_ + (uint64_t)row_idx * row_bytes_);
    ssize_t got = pread(fd_, slot_ptr, row_bytes_, off);
    auto t1 = std::chrono::steady_clock::now();
    stats_.ssd_reads++;
    stats_.total_read_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (got != (ssize_t)row_bytes_) {
        cache_tags_[victim] = UINT32_MAX;
        std::memset(dst, 0, hp_.ple_head_dim * sizeof(float));
        return;
    }
    cache_tags_[victim] = row_idx;
    dequant_row(type_, slot_ptr, dst, (int)hp_.ple_head_dim);
}

void EngramStore::lookup_batch(const int32_t* tokens, int n_tokens,
                               const int32_t* prev_tokens, int n_prev,
                               float* out_emb, const int32_t* tree_parents) {
    const int n_gram   = (int)hp_.ple_ngram_size;
    const int per_gram = (int)hp_.ple_heads_per_ngram;
    const int n_heads  = (int)hp_.ple_n_heads;
    const int head_dim = (int)hp_.ple_head_dim;
    const int64_t eos  = (int64_t)hp_.ple_eos_token_id;
    const int total    = n_tokens * n_heads;

    // 1. Compute all row indices up front into persistent scratch buffer
    scratch_row_ids_.resize((size_t)total);
    int64_t ctx[8];
    for (int i = 0; i < n_tokens; ++i) {
        ctx[0] = (int64_t)tokens[i];
        bool cut = false;
        int cur = i;
        for (int s = 1; s < n_gram; ++s) {
            int64_t t = -1;
            if (!cut) {
                cur = (cur >= 0) ? (tree_parents ? tree_parents[cur] : (cur - 1)) : (cur - 1);
                if (cur >= 0) t = (int64_t)tokens[cur];
                else {
                    int pidx = n_prev + cur;
                    if (pidx >= 0 && pidx < n_prev) t = (int64_t)prev_tokens[pidx];
                }
            }
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }
        for (int n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t)ctx[0] * hp_.ple_layer_multipliers[0];
            for (int j = 1; j < n; ++j) mixed ^= (uint64_t)ctx[j] * hp_.ple_layer_multipliers[j];
            int base = (n - 2) * per_gram;
            for (int g = 0; g < per_gram; ++g) {
                int hi = base + g;
                scratch_row_ids_[(size_t)(i * n_heads + hi)] =
                    (uint32_t)(mixed % hp_.ple_head_vocab_sizes[hi] + hp_.ple_head_offsets[hi]);
            }
        }
    }

    // 2. Check 4-way cache and deduplicate unique misses before issuing NVMe pread()
    scratch_misses_.clear();
    scratch_uniq_rows_.clear();
    scratch_uniq_slots_.clear();
    stats_.lookups += (uint64_t)total;

    // Small open-addressed dedup table for this batch (size = next pow2 >= 2 * total, min 128)
    size_t dmask = 127;
    while (dmask + 1 < (size_t)total * 2) dmask = (dmask << 1) | 1;
    scratch_d_row_.assign(dmask + 1, UINT32_MAX);
    scratch_d_uid_.resize(dmask + 1);
    uint32_t* d_row = scratch_d_row_.data();
    uint32_t* d_uid = scratch_d_uid_.data();

    const size_t set_mask = cache_sets_ - 1;
    for (int idx = 0; idx < total; ++idx) {
        uint32_t row = scratch_row_ids_[(size_t)idx];
        size_t set = ((size_t)(row * 2654435761u)) & set_mask;
        size_t base = set << 3;
        uint32_t hit_w = 8u;
        const uint32_t* tags = cache_tags_.data() + base;
        for (uint32_t w = 0; w < 8u; ++w) {
            if (tags[w] == row) { hit_w = w; break; }
        }

        if (hit_w < 8u) {
            stats_.cache_hits++;
            lru8_touch(cache_lru_[set], hit_w);
            dequant_row(type_, cache_data_.data() + (base + hit_w) * row_bytes_, out_emb + (size_t)idx * head_dim, head_dim);
        } else {
            size_t dp = ((size_t)(row * 2654435761u)) & dmask;
            uint32_t uid = UINT32_MAX;
            while (d_row[dp] != UINT32_MAX) {
                if (d_row[dp] == row) { uid = d_uid[dp]; break; }
                dp = (dp + 1) & dmask;
            }
            if (uid == UINT32_MAX) {
                uid = (uint32_t)scratch_uniq_rows_.size();
                d_row[dp] = row;
                d_uid[dp] = uid;
                // Reserve in LRU order. Tags are only published after the batch reads finish.
                uint32_t victim_w = (cache_lru_[set] >> 28) & 7u;
                lru8_touch(cache_lru_[set], victim_w);
                scratch_uniq_rows_.push_back(row);
                scratch_uniq_slots_.push_back(base + victim_w);
            }
            scratch_misses_.push_back({idx, uid});
        }
    }

    const size_t n_uniq = scratch_uniq_rows_.size();
    if (n_uniq == 0) return;

    // 3. Issue parallel preads only for unique missing rows
    auto t0 = std::chrono::steady_clock::now();
    const size_t rb = row_bytes_;
    scratch_tmp_raw_.resize(n_uniq * rb);
    const int fd = fd_;
    const uint64_t base_off = tensor_file_offset_;
    uint8_t* tmp_ptr = scratch_tmp_raw_.data();
    uint32_t* uniq_ptr = scratch_uniq_rows_.data();
    auto read_row = ^(size_t m) {
        off_t off = (off_t)(base_off + (uint64_t)uniq_ptr[m] * rb);
        if (pread(fd, tmp_ptr + m * rb, rb, off) != (ssize_t)rb) {
            std::memset(tmp_ptr + m * rb, 0, rb);
            uniq_ptr[m] = UINT32_MAX;
        }
    };

    if (n_uniq >= 4) {
        // Dispatch NVMe preads on E-cores (QOS_CLASS_UTILITY) to keep P-cores idle.
        dispatch_apply(n_uniq, dispatch_get_global_queue(QOS_CLASS_UTILITY, 0), read_row);
    } else {
        for (size_t m = 0; m < n_uniq; ++m) {
            read_row(m);
        }
    }
    auto t1 = std::chrono::steady_clock::now();
    stats_.ssd_reads += n_uniq;
    stats_.total_read_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();

    for (size_t m = 0; m < n_uniq; ++m) {
        if (uniq_ptr[m] == UINT32_MAX) continue;
        size_t slot = scratch_uniq_slots_[m];
        std::memcpy(cache_data_.data() + slot * rb, tmp_ptr + m * rb, rb);
        cache_tags_[slot] = uniq_ptr[m];
    }
    for (const auto& pm : scratch_misses_) {
        dequant_row(type_, tmp_ptr + (size_t)pm.uniq_idx * rb, out_emb + (size_t)pm.out_idx * head_dim, head_dim);
    }
}

} // namespace qwen4
