#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

enum class GGMLType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    I8      = 24,
    I16     = 25,
    I32     = 26,
    I64     = 27,
    F64     = 28,
    IQ1_M   = 29,
    BF16    = 30,
};

size_t ggml_block_size(GGMLType t);
size_t ggml_type_size(GGMLType t);
size_t ggml_row_bytes(GGMLType t, int64_t ne0);
const char* ggml_type_name(GGMLType t);

struct GGUFTensorInfo {
    std::string name;
    uint32_t n_dims = 0;
    uint64_t dims[4] = {1, 1, 1, 1};
    GGMLType type = GGMLType::F32;
    uint64_t offset = 0;      // relative to data_offset
    uint64_t file_offset = 0; // absolute offset in file
    uint64_t nbytes = 0;
};

struct Qwen4HParams {
    uint32_t vocab_size = 248320;
    uint32_t n_embd = 2048;
    uint32_t n_layer = 40;
    uint32_t n_layer_all = 41; // includes MTP block 40 if present
    uint32_t n_layer_nextn = 1;
    uint32_t n_head = 16;
    uint32_t n_head_kv = 2;
    uint32_t head_dim = 256;
    uint32_t rope_dim = 64;
    float rope_freq_base = 10000000.0f;
    float rms_eps = 1e-6f;
    uint32_t full_attention_interval = 4;

    uint32_t n_expert = 256;
    uint32_t n_expert_used = 8;
    uint32_t n_ff_exp = 512;
    uint32_t n_ff_shexp = 512;

    uint32_t hc_count = 4;
    uint32_t hc_low_rank = 256;

    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_state_size = 128;
    uint32_t ssm_group_count = 16;   // linear key heads
    uint32_t ssm_dt_rank = 32;       // linear value heads
    uint32_t ssm_inner_size = 4096;  // 32 * 128

    uint32_t indexer_n_head = 4;
    uint32_t indexer_head_dim = 128;
    uint32_t indexer_top_k = 2048;
    uint32_t indexer_compress_ratio = 4;

    uint32_t ple_layer = 1; // 0-indexed layer with PLE/Engram
    bool has_ple = false;
    uint32_t ple_ngram_size = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_n_heads = 16;
    uint32_t ple_head_dim = 128;
    uint32_t ple_conv_kernel = 4;
    uint32_t ple_eos_token_id = 248044;
    uint32_t ple_image_token_id = 248056;
    std::vector<uint64_t> ple_layer_multipliers;
    std::vector<uint32_t> ple_head_offsets;
    std::vector<uint32_t> ple_head_vocab_sizes;

    uint32_t bos_token_id = 248044;
    uint32_t eos_token_id = 248044;
    bool is_linear_layer(uint32_t il) const {
        return il < n_layer && ((il + 1) % full_attention_interval != 0);
    }
};

struct TokenizerData {
    std::vector<std::string> tokens;
    std::vector<int32_t> token_types;
    std::vector<std::string> merges;
    std::string chat_template;
    uint32_t bos_id = 248044;
    uint32_t eos_id = 248044;
    uint32_t pad_id = 248044;
};

struct GGUFFile {
    std::string path;
    int fd = -1;
    uint8_t* mapped = nullptr;
    size_t file_size = 0;
    uint64_t data_offset = 0;
    uint32_t alignment = 32;

    std::unordered_map<std::string, GGUFTensorInfo> tensors;
    Qwen4HParams hparams;
    TokenizerData tok;
    float lora_alpha = 0.0f;

    GGUFFile() = default;
    ~GGUFFile();
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    // map_weights=false parses header only (used for NVMe-streamed Engram file)
    bool open(const std::string& filepath, bool map_weights = true, bool load_tokenizer = false);
    void close();

    const GGUFTensorInfo* find(const std::string& name) const;
    const uint8_t* tensor_data(const GGUFTensorInfo& info) const;
};

} // namespace qwen4
