#pragma once

#include "gguf.h"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {

struct ToolCallSpec {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::string tool_call_id;
    std::vector<ToolCallSpec> tool_calls;

    ChatMessage() = default;
    ChatMessage(std::string r, std::string c) : role(std::move(r)), content(std::move(c)) {}
};

struct ChatFormatOptions {
    bool add_generation_prompt = true;
    std::string reasoning_effort = "high"; // "off", "low", "high", "xhigh"
    bool preserve_thinking = true;
    std::vector<std::string> tools_json;   // normalized {"type":"function","function":{...}} strings
    std::string forced_tool_name;          // non-empty when tool_choice forces a specific function
};

struct EncodedChat {
    std::vector<int32_t> tokens;
    size_t pinned_boundary = 0;            // token count right after system + tools header
};

class Tokenizer {
public:
    bool init(const TokenizerData& data);

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const;
    std::string decode(const std::vector<int32_t>& ids) const;
    std::string decode_token(int32_t id) const;
    const std::string& token_bytes(int32_t id) const {
        static const std::string kEmpty;
        return (id >= 0 && (size_t)id < id_to_bytes_.size()) ? id_to_bytes_[(size_t)id] : kEmpty;
    }

    // Official Qwen4 ChatML + XML tool-calling encoder (anti-injection: data uses parse_special=false).
    EncodedChat encode_chat(const std::vector<ChatMessage>& messages,
                            const ChatFormatOptions& opts) const;

    // Convenience wrapper for CLI single-turn / simple chat formatting.
    std::string format_chat(const std::vector<ChatMessage>& messages,
                            bool add_generation_prompt = true,
                            bool enable_thinking = true) const;

    int32_t eos_id() const { return eos_id_; }
    int32_t im_start_id() const { return im_start_id_; }
    int32_t im_end_id() const { return im_end_id_; }
    int32_t think_id() const { return think_id_; }
    int32_t think_end_id() const { return think_end_id_; }
    int32_t tool_call_id() const { return tool_call_id_; }
    int32_t tool_call_end_id() const { return tool_call_end_id_; }
    bool is_stop_token(int32_t id) const { return id == eos_id_ || id == im_end_id_; }
    bool is_han_token(int32_t id) const;
    size_t vocab_size() const { return id_to_piece_.size(); }

private:
    void bpe_encode_chunk(const std::string& byte_encoded, std::vector<int32_t>& out) const;

    std::vector<std::string> id_to_piece_;
    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t> is_han_;
    std::unordered_map<std::string, int32_t> piece_to_id_;
    std::unordered_map<std::string, int32_t> merge_ranks_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_; // sorted longest-first

    std::string byte_to_utf8_[256];
    std::unordered_map<std::string, uint8_t> utf8_to_byte_;

    int32_t eos_id_ = 248044;
    int32_t im_start_id_ = 248045;
    int32_t im_end_id_ = 248046;
    int32_t tool_call_id_ = 248058;
    int32_t tool_call_end_id_ = 248059;
    int32_t think_id_ = 248068;
    int32_t think_end_id_ = 248069;
};

} // namespace qwen4
