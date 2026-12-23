#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace qwen4 {

size_t ggml_block_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:
        case GGMLType::F16:
        case GGMLType::BF16:
        case GGMLType::I8:
        case GGMLType::I16:
        case GGMLType::I32:
        case GGMLType::I64:
        case GGMLType::F64:
            return 1;
        case GGMLType::Q4_0:
        case GGMLType::Q4_1:
        case GGMLType::Q5_0:
        case GGMLType::Q5_1:
        case GGMLType::Q8_0:
        case GGMLType::Q8_1:
        case GGMLType::IQ4_NL:
            return 32;
        case GGMLType::Q2_K:
        case GGMLType::Q3_K:
        case GGMLType::Q4_K:
        case GGMLType::Q5_K:
        case GGMLType::Q6_K:
        case GGMLType::Q8_K:
        case GGMLType::IQ2_XXS:
        case GGMLType::IQ2_XS:
        case GGMLType::IQ3_XXS:
        case GGMLType::IQ1_S:
        case GGMLType::IQ3_S:
        case GGMLType::IQ2_S:
        case GGMLType::IQ4_XS:
        case GGMLType::IQ1_M:
            return 256;
    }
    return 1;
}

size_t ggml_type_size(GGMLType t) {
    switch (t) {
        case GGMLType::F32:     return 4;
        case GGMLType::F16:     return 2;
        case GGMLType::BF16:    return 2;
        case GGMLType::Q4_0:    return 18;
        case GGMLType::Q4_1:    return 20;
        case GGMLType::Q5_0:    return 22;
        case GGMLType::Q5_1:    return 24;
        case GGMLType::Q8_0:    return 34;
        case GGMLType::Q8_1:    return 36;
        case GGMLType::Q2_K:    return 84;
        case GGMLType::Q3_K:    return 110;
        case GGMLType::Q4_K:    return 144;
        case GGMLType::Q5_K:    return 176;
        case GGMLType::Q6_K:    return 210;
        case GGMLType::Q8_K:    return 292;
        case GGMLType::IQ4_NL:  return 18;
        case GGMLType::IQ4_XS:  return 136;
        case GGMLType::I8:      return 1;
        case GGMLType::I16:     return 2;
        case GGMLType::I32:     return 4;
        case GGMLType::I64:     return 8;
        case GGMLType::F64:     return 8;
        default:                return 0;
    }
}

size_t ggml_row_bytes(GGMLType t, int64_t ne0) {
    size_t bs = ggml_block_size(t);
    return (size_t(ne0) / bs) * ggml_type_size(t);
}

const char* ggml_type_name(GGMLType t) {
    switch (t) {
        case GGMLType::F32:    return "F32";
        case GGMLType::F16:    return "F16";
        case GGMLType::BF16:   return "BF16";
        case GGMLType::Q5_1:   return "Q5_1";
        case GGMLType::Q8_0:   return "Q8_0";
        case GGMLType::Q4_K:   return "Q4_K";
        case GGMLType::Q5_K:   return "Q5_K";
        case GGMLType::Q6_K:   return "Q6_K";
        case GGMLType::IQ4_NL: return "IQ4_NL";
        case GGMLType::IQ4_XS: return "IQ4_XS";
        default:               return "OTHER";
    }
}

namespace {

enum GGUFValType : uint32_t {
    V_UINT8   = 0,
    V_INT8    = 1,
    V_UINT16  = 2,
    V_INT16   = 3,
    V_UINT32  = 4,
    V_INT32   = 5,
    V_FLOAT32 = 6,
    V_BOOL    = 7,
    V_STRING  = 8,
    V_ARRAY   = 9,
    V_UINT64  = 10,
    V_INT64   = 11,
    V_FLOAT64 = 12,
};

struct FileReader {
    int fd;
    size_t file_size;
    std::vector<uint8_t> buf;
    uint64_t buf_start = 0;
    uint64_t pos = 0;

    FileReader(int fd_, size_t sz) : fd(fd_), file_size(sz), buf(4 * 1024 * 1024) {}

    void ensure(size_t n) {
        if (pos >= buf_start && pos + n <= buf_start + buf.size() && buf_valid > 0 &&
            pos + n <= buf_start + buf_valid) {
            return;
        }
        if (n > buf.size()) {
            buf.resize(n);
        }
        size_t to_read = buf.size();
        if (pos + to_read > file_size) to_read = file_size - pos;
        ssize_t got = pread(fd, buf.data(), to_read, (off_t)pos);
        if (got < (ssize_t)n) {
            fprintf(stderr, "GGUF truncated read at %llu (wanted %zu, got %zd)\n", pos, n, got);
            std::abort();
        }
        buf_start = pos;
        buf_valid = (size_t)got;
    }

    size_t buf_valid = 0;

    template <typename T>
    T read() {
        ensure(sizeof(T));
        T v;
        std::memcpy(&v, buf.data() + (pos - buf_start), sizeof(T));
        pos += sizeof(T);
        return v;
    }

    std::string read_str() {
        uint64_t len = read<uint64_t>();
        ensure(len);
        std::string s((const char*)(buf.data() + (pos - buf_start)), len);
        pos += len;
        return s;
    }

    void skip(uint64_t n) { pos += n; }

    void skip_val(uint32_t vt) {
        switch (vt) {
            case V_UINT8: case V_INT8: case V_BOOL: skip(1); break;
            case V_UINT16: case V_INT16:            skip(2); break;
            case V_UINT32: case V_INT32: case V_FLOAT32: skip(4); break;
            case V_UINT64: case V_INT64: case V_FLOAT64: skip(8); break;
            case V_STRING: { uint64_t len = read<uint64_t>(); skip(len); break; }
            case V_ARRAY: {
                uint32_t et = read<uint32_t>();
                uint64_t n = read<uint64_t>();
                if (et == V_UINT8 || et == V_INT8 || et == V_BOOL) skip(n);
                else if (et == V_UINT16 || et == V_INT16) skip(n * 2);
                else if (et == V_UINT32 || et == V_INT32 || et == V_FLOAT32) skip(n * 4);
                else if (et == V_UINT64 || et == V_INT64 || et == V_FLOAT64) skip(n * 8);
                else {
                    for (uint64_t i = 0; i < n; ++i) skip_val(et);
                }
                break;
            }
        }
    }

    uint64_t read_u64_any(uint32_t vt) {
        switch (vt) {
            case V_UINT32: return read<uint32_t>();
            case V_INT32:  return (uint64_t)read<int32_t>();
            case V_UINT64: return read<uint64_t>();
            case V_INT64:  return (uint64_t)read<int64_t>();
            default:       skip_val(vt); return 0;
        }
    }

    float read_f32_any(uint32_t vt) {
        if (vt == V_FLOAT32) return read<float>();
        if (vt == V_FLOAT64) return (float)read<double>();
        skip_val(vt);
        return 0.0f;
    }
};

} // namespace

GGUFFile::~GGUFFile() { close(); }

void GGUFFile::close() {
    if (mapped && mapped != MAP_FAILED) {
        munmap(mapped, file_size);
        mapped = nullptr;
    }
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool GGUFFile::open(const std::string& filepath, bool map_weights, bool load_tokenizer) {
    close();
    path = filepath;
    fd = ::open(filepath.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "Failed to open GGUF: %s\n", filepath.c_str());
        return false;
    }
    struct stat st{};
    if (fstat(fd, &st) != 0) {
        close();
        return false;
    }
    file_size = (size_t)st.st_size;

    FileReader r(fd, file_size);
    char magic[4];
    r.ensure(4);
    std::memcpy(magic, r.buf.data(), 4);
    r.skip(4);
    if (std::memcmp(magic, "GGUF", 4) != 0) {
        fprintf(stderr, "Invalid GGUF magic in %s\n", filepath.c_str());
        close();
        return false;
    }
    uint32_t version = r.read<uint32_t>();
    if (version < 2 || version > 3) {
        fprintf(stderr, "Unsupported GGUF version %u\n", version);
        close();
        return false;
    }
    uint64_t n_tensors = r.read<uint64_t>();
    uint64_t n_kv = r.read<uint64_t>();

    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.read_str();
        uint32_t vt = r.read<uint32_t>();

        if (key == "general.alignment") {
            alignment = (uint32_t)r.read_u64_any(vt);
        } else if (key == "adapter.lora.alpha") {
            lora_alpha = r.read_f32_any(vt);
        } else if (key == "qwen4exp.block_count") {
            hparams.n_layer_all = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.nextn_predict_layers") {
            hparams.n_layer_nextn = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.embedding_length") {
            hparams.n_embd = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.attention.head_count") {
            hparams.n_head = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.attention.head_count_kv") {
            hparams.n_head_kv = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.attention.key_length") {
            hparams.head_dim = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.rope.dimension_count") {
            hparams.rope_dim = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.rope.freq_base") {
            hparams.rope_freq_base = r.read_f32_any(vt);
        } else if (key == "qwen4exp.attention.layer_norm_rms_epsilon") {
            hparams.rms_eps = r.read_f32_any(vt);
        } else if (key == "qwen4exp.full_attention_interval") {
            hparams.full_attention_interval = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.expert_count") {
            hparams.n_expert = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.expert_used_count") {
            hparams.n_expert_used = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.expert_feed_forward_length") {
            hparams.n_ff_exp = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.expert_shared_feed_forward_length") {
            hparams.n_ff_shexp = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.hyper_connection.count") {
            hparams.hc_count = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.hyper_connection.low_rank") {
            hparams.hc_low_rank = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ssm.conv_kernel") {
            hparams.ssm_conv_kernel = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ssm.state_size") {
            hparams.ssm_state_size = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ssm.group_count") {
            hparams.ssm_group_count = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ssm.time_step_rank") {
            hparams.ssm_dt_rank = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ssm.inner_size") {
            hparams.ssm_inner_size = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.attention.indexer.head_count") {
            hparams.indexer_n_head = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.attention.indexer.key_length") {
            hparams.indexer_head_dim = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.attention.indexer.top_k") {
            hparams.indexer_top_k = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ple.ngram_size") {
            hparams.ple_ngram_size = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ple.heads_per_ngram") {
            hparams.ple_heads_per_ngram = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ple.conv_kernel") {
            hparams.ple_conv_kernel = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ple.eos_token_id") {
            hparams.ple_eos_token_id = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ple.image_token_id") {
            hparams.ple_image_token_id = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.embedding_length_per_layer_input") {
            hparams.ple_head_dim = (uint32_t)r.read_u64_any(vt);
        } else if (key == "qwen4exp.ple.layers" && vt == V_ARRAY) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n = r.read<uint64_t>();
            for (uint64_t j = 0; j < n; ++j) {
                uint64_t v = r.read_u64_any(et);
                if (j == 0) { hparams.ple_layer = (uint32_t)v; hparams.has_ple = true; }
            }
        } else if (key == "qwen4exp.ple.layer_multipliers" && vt == V_ARRAY) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n = r.read<uint64_t>();
            hparams.ple_layer_multipliers.resize(n);
            for (uint64_t j = 0; j < n; ++j) hparams.ple_layer_multipliers[j] = r.read_u64_any(et);
        } else if (key == "qwen4exp.ple.head_offsets" && vt == V_ARRAY) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n = r.read<uint64_t>();
            hparams.ple_head_offsets.resize(n);
            for (uint64_t j = 0; j < n; ++j) hparams.ple_head_offsets[j] = (uint32_t)r.read_u64_any(et);
        } else if (key == "qwen4exp.ple.head_vocab_sizes" && vt == V_ARRAY) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n = r.read<uint64_t>();
            hparams.ple_head_vocab_sizes.resize(n);
            for (uint64_t j = 0; j < n; ++j) hparams.ple_head_vocab_sizes[j] = (uint32_t)r.read_u64_any(et);
        } else if (key == "tokenizer.ggml.bos_token_id") {
            hparams.bos_token_id = tok.bos_id = (uint32_t)r.read_u64_any(vt);
        } else if (key == "tokenizer.ggml.eos_token_id") {
            hparams.eos_token_id = tok.eos_id = (uint32_t)r.read_u64_any(vt);
        } else if (key == "tokenizer.ggml.padding_token_id") {
            tok.pad_id = (uint32_t)r.read_u64_any(vt);
        } else if (load_tokenizer && key == "tokenizer.chat_template" && vt == V_STRING) {
            tok.chat_template = r.read_str();
        } else if (load_tokenizer && key == "tokenizer.ggml.tokens" && vt == V_ARRAY) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n = r.read<uint64_t>();
            hparams.vocab_size = (uint32_t)n;
            tok.tokens.resize(n);
            if (et == V_STRING) {
                for (uint64_t j = 0; j < n; ++j) tok.tokens[j] = r.read_str();
            } else {
                for (uint64_t j = 0; j < n; ++j) r.skip_val(et);
            }
        } else if (load_tokenizer && key == "tokenizer.ggml.token_type" && vt == V_ARRAY) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n = r.read<uint64_t>();
            tok.token_types.resize(n);
            for (uint64_t j = 0; j < n; ++j) tok.token_types[j] = (int32_t)r.read_u64_any(et);
        } else if (load_tokenizer && key == "tokenizer.ggml.merges" && vt == V_ARRAY) {
            uint32_t et = r.read<uint32_t>();
            uint64_t n = r.read<uint64_t>();
            tok.merges.resize(n);
            if (et == V_STRING) {
                for (uint64_t j = 0; j < n; ++j) tok.merges[j] = r.read_str();
            } else {
                for (uint64_t j = 0; j < n; ++j) r.skip_val(et);
            }
        } else {
            r.skip_val(vt);
        }
    }

    if (hparams.n_layer_all > hparams.n_layer_nextn) {
        hparams.n_layer = hparams.n_layer_all - hparams.n_layer_nextn;
    }
    if (hparams.has_ple) {
        hparams.ple_n_heads = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
    }

    std::vector<GGUFTensorInfo> list;
    list.reserve(n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        GGUFTensorInfo ti;
        ti.name = r.read_str();
        ti.n_dims = r.read<uint32_t>();
        for (uint32_t d = 0; d < ti.n_dims && d < 4; ++d) {
            ti.dims[d] = r.read<uint64_t>();
        }
        ti.type = (GGMLType)r.read<uint32_t>();
        ti.offset = r.read<uint64_t>();
        uint64_t rows = ti.dims[1] * ti.dims[2] * ti.dims[3];
        ti.nbytes = ggml_row_bytes(ti.type, (int64_t)ti.dims[0]) * rows;
        list.push_back(std::move(ti));
    }

    uint64_t align = alignment ? alignment : 32;
    data_offset = (r.pos + align - 1) & ~(align - 1);

    tensors.reserve(list.size() * 2);
    for (auto& ti : list) {
        ti.file_offset = data_offset + ti.offset;
        tensors.emplace(ti.name, std::move(ti));
    }

    if (map_weights) {
        // MAP_SHARED avoids XNU copy-on-write shadow page faults on read-only GPU weights.
        void* p = mmap(nullptr, file_size, PROT_READ, MAP_SHARED, fd, 0);
        if (p == MAP_FAILED) {
            fprintf(stderr, "mmap failed for %s\n", filepath.c_str());
            close();
            return false;
        }
        mapped = (uint8_t*)p;
    }
    return true;
}

const GGUFTensorInfo* GGUFFile::find(const std::string& name) const {
    auto it = tensors.find(name);
    return it == tensors.end() ? nullptr : &it->second;
}

const uint8_t* GGUFFile::tensor_data(const GGUFTensorInfo& info) const {
    return mapped ? (mapped + info.file_offset) : nullptr;
}

} // namespace qwen4
