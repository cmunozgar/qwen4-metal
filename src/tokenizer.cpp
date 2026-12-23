#include "tokenizer.h"
#include "json.h"

#include <algorithm>
#include <climits>
#include <cstdio>
#include <queue>
#include <tuple>

namespace qwen4 {

namespace {

static std::string codepoint_to_utf8(uint32_t cp) {
    std::string s;
    if (cp < 0x80) {
        s.push_back((char)cp);
    } else if (cp < 0x800) {
        s.push_back((char)(0xC0 | (cp >> 6)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    } else {
        s.push_back((char)(0xE0 | (cp >> 12)));
        s.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
        s.push_back((char)(0x80 | (cp & 0x3F)));
    }
    return s;
}

static uint32_t decode_utf8(const std::string& s, size_t pos, size_t& len) {
    unsigned char b0 = (unsigned char)s[pos];
    if (b0 < 0x80) { len = 1; return b0; }
    if ((b0 & 0xE0) == 0xC0 && pos + 1 < s.size()) {
        len = 2;
        return ((uint32_t)(b0 & 0x1Fu) << 6) | ((uint32_t)(unsigned char)s[pos + 1] & 0x3Fu);
    }
    if ((b0 & 0xF0) == 0xE0 && pos + 2 < s.size()) {
        len = 3;
        return ((uint32_t)(b0 & 0x0Fu) << 12) | (((uint32_t)(unsigned char)s[pos + 1] & 0x3Fu) << 6) |
               ((uint32_t)(unsigned char)s[pos + 2] & 0x3Fu);
    }
    if ((b0 & 0xF8) == 0xF0 && pos + 3 < s.size()) {
        len = 4;
        return ((uint32_t)(b0 & 0x07u) << 18) | (((uint32_t)(unsigned char)s[pos + 1] & 0x3Fu) << 12) |
               (((uint32_t)(unsigned char)s[pos + 2] & 0x3Fu) << 6) | ((uint32_t)(unsigned char)s[pos + 3] & 0x3Fu);
    }
    len = 1;
    return b0;
}

static bool is_unicode_letter_or_mark(uint32_t cp) {
    if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return true;
    if (cp < 0x80u) return false;
    if (cp >= 0xC0u && cp <= 0xFFu) return cp != 0xD7u && cp != 0xF7u;
    if (cp >= 0x0100u && cp <= 0x1FFFu) return true;
    if (cp >= 0x20D0u && cp <= 0x20FFu) return true;
    if (cp >= 0x2C00u && cp <= 0x2FFFu) return true;
    if (cp >= 0x3040u && cp <= 0x30FFu) return true;
    if (cp >= 0x3400u && cp <= 0x9FFFu) return true;
    if (cp >= 0xAC00u && cp <= 0xD7AFu) return true;
    if (cp >= 0xF900u && cp <= 0xFAFFu) return true;
    if (cp >= 0xFE20u && cp <= 0xFE2Fu) return true;
    if (cp >= 0x20000u && cp <= 0x2FFFFu) return true;
    return false;
}

static bool is_unicode_digit(uint32_t cp) { return cp >= '0' && cp <= '9'; }

static bool is_unicode_space(uint32_t cp) {
    return cp == ' ' || cp == '\t' || cp == '\r' || cp == '\n' || cp == '\v' || cp == '\f' ||
           cp == 0x00A0u || (cp >= 0x2000u && cp <= 0x200Bu) || cp == 0x3000u;
}

// Qwen4 pre-tokenizer matching llama.cpp `qwen4` / Qwen3.5+ BPE regex:
// (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+|\s*[\r\n]+|\s+(?!\S)|\s+
static std::vector<std::string> pretokenize(const std::string& text) {
    std::vector<std::string> out;
    const size_t n = text.size();
    size_t i = 0;
    while (i < n) {
        // 1. Contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive)
        if (text[i] == '\'' && i + 1 < n) {
            char c1 = (char)tolower((unsigned char)text[i + 1]);
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                out.push_back(text.substr(i, 2));
                i += 2;
                continue;
            }
            if (i + 2 < n) {
                char c2 = (char)tolower((unsigned char)text[i + 2]);
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                    out.push_back(text.substr(i, 3));
                    i += 3;
                    continue;
                }
            }
        }

        size_t len0 = 0;
        uint32_t cp0 = decode_utf8(text, i, len0);

        // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
        if (is_unicode_letter_or_mark(cp0)) {
            size_t j = i + len0;
            while (j < n) {
                size_t l = 0;
                uint32_t cp = decode_utf8(text, j, l);
                if (is_unicode_letter_or_mark(cp)) j += l;
                else break;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }
        if (cp0 != '\r' && cp0 != '\n' && !is_unicode_digit(cp0) && i + len0 < n) {
            size_t len1 = 0;
            uint32_t cp1 = decode_utf8(text, i + len0, len1);
            if (is_unicode_letter_or_mark(cp1)) {
                size_t j = i + len0 + len1;
                while (j < n) {
                    size_t l = 0;
                    uint32_t cp = decode_utf8(text, j, l);
                    if (is_unicode_letter_or_mark(cp)) j += l;
                    else break;
                }
                out.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
        }

        // 3. Single digit (\p{N})
        if (is_unicode_digit(cp0)) {
            out.push_back(text.substr(i, len0));
            i += len0;
            continue;
        }

        // 4. Optional single ASCII space + 1+ non-space/non-letter/non-digit ( ?[^\s\p{L}\p{M}\p{N}]+)
        auto is_punct = [](uint32_t cp) {
            return !is_unicode_space(cp) && !is_unicode_letter_or_mark(cp) && !is_unicode_digit(cp);
        };
        if (is_punct(cp0) || (cp0 == ' ' && i + 1 < n && [&]() {
                size_t l1 = 0;
                return is_punct(decode_utf8(text, i + 1, l1));
            }())) {
            size_t j = (cp0 == ' ') ? (i + 1) : (i + len0);
            while (j < n) {
                size_t l = 0;
                uint32_t cp = decode_utf8(text, j, l);
                if (is_punct(cp)) j += l;
                else break;
            }
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        // 5. \s*[\r\n]+ (greedy whitespace ending at the last \r or \n in the whitespace run)
        if (is_unicode_space(cp0)) {
            size_t j = i;
            size_t last_nl_end = std::string::npos;
            while (j < n) {
                size_t l = 0;
                uint32_t cp = decode_utf8(text, j, l);
                if (!is_unicode_space(cp)) break;
                j += l;
                if (cp == '\r' || cp == '\n') last_nl_end = j;
            }
            if (last_nl_end != std::string::npos) {
                out.push_back(text.substr(i, last_nl_end - i));
                i = last_nl_end;
                continue;
            }

            // 6. \s+(?!\S) — leave final space char when followed by non-space (if >1 space char)
            if (j < n && j > i + len0) {
                // Step back one codepoint from j
                size_t prev = i;
                size_t cur = i;
                while (cur < j) {
                    size_t l = 0;
                    decode_utf8(text, cur, l);
                    prev = cur;
                    cur += l;
                }
                out.push_back(text.substr(i, prev - i));
                i = prev;
                continue;
            }

            // 7. \s+
            out.push_back(text.substr(i, j - i));
            i = j;
            continue;
        }

        out.push_back(text.substr(i, len0));
        i += len0;
    }
    return out;
}

} // namespace

bool Tokenizer::init(const TokenizerData& data) {
    // Build GPT-2 byte <-> unicode table
    bool direct[256] = {};
    for (int b = 33; b <= 126; ++b) direct[b] = true;
    for (int b = 161; b <= 172; ++b) direct[b] = true;
    for (int b = 174; b <= 255; ++b) direct[b] = true;

    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        uint32_t cp = direct[b] ? (uint32_t)b : (uint32_t)(256 + extra++);
        std::string u = codepoint_to_utf8(cp);
        byte_to_utf8_[b] = u;
        utf8_to_byte_[u] = (uint8_t)b;
    }

    id_to_piece_ = data.tokens;
    id_to_bytes_.resize(id_to_piece_.size());
    is_han_.assign(id_to_piece_.size(), 0);
    piece_to_id_.reserve(id_to_piece_.size() * 2);

    for (size_t i = 0; i < id_to_piece_.size(); ++i) {
        const std::string& p = id_to_piece_[i];
        piece_to_id_[p] = (int32_t)i;

        bool is_control = (i < data.token_types.size() && data.token_types[i] == 3);
        if (is_control || (!p.empty() && p.front() == '<' && p.back() == '>' && p.size() >= 4)) {
            if (is_control) {
                special_tokens_.emplace_back(p, (int32_t)i);
            }
        }

        if (is_control) {
            id_to_bytes_[i] = p;
        } else {
            // Decode GPT-2 unicode chars back to raw UTF-8 bytes
            std::string raw;
            raw.reserve(p.size());
            size_t pos = 0;
            while (pos < p.size()) {
                unsigned char lead = (unsigned char)p[pos];
                size_t clen = 1;
                if ((lead & 0xE0) == 0xC0) clen = 2;
                else if ((lead & 0xF0) == 0xE0) clen = 3;
                else if ((lead & 0xF8) == 0xF0) clen = 4;
                if (pos + clen > p.size()) clen = 1;
                std::string ch = p.substr(pos, clen);
                auto it = utf8_to_byte_.find(ch);
                if (it != utf8_to_byte_.end()) {
                    raw.push_back((char)it->second);
                } else {
                    raw.append(ch);
                }
                pos += clen;
            }
            if (i != data.eos_id) {
                for (size_t offset = 0, len = 0; offset < raw.size(); offset += len) {
                    uint32_t cp = decode_utf8(raw, offset, len);
                    if ((cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) ||
                        (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0x20000 && cp <= 0x2FFFF)) {
                        is_han_[i] = 1;
                        break;
                    }
                }
            }
            id_to_bytes_[i] = std::move(raw);
        }
    }

    // Ensure <think> and </think> are also recognized as special if present in vocab
    for (const char* sp : {"<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>", "<tool_call>", "</tool_call>"}) {
        auto it = piece_to_id_.find(sp);
        if (it != piece_to_id_.end()) {
            bool found = false;
            for (const auto& kv : special_tokens_) {
                if (kv.second == it->second) { found = true; break; }
            }
            if (!found) special_tokens_.emplace_back(sp, it->second);
        }
    }

    std::sort(special_tokens_.begin(), special_tokens_.end(),
              [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

    merge_ranks_.reserve(data.merges.size() * 2);
    for (size_t i = 0; i < data.merges.size(); ++i) {
        merge_ranks_[data.merges[i]] = (int32_t)i;
    }

    eos_id_ = (int32_t)data.eos_id;
    auto lookup_sp = [&](const char* name, int32_t& dst) {
        auto it = piece_to_id_.find(name);
        if (it != piece_to_id_.end()) dst = it->second;
    };
    lookup_sp("<|im_start|>", im_start_id_);
    lookup_sp("<|im_end|>", im_end_id_);
    lookup_sp("<tool_call>", tool_call_id_);
    lookup_sp("</tool_call>", tool_call_end_id_);
    lookup_sp("<think>", think_id_);
    lookup_sp("</think>", think_end_id_);

    return !id_to_piece_.empty();
}

bool Tokenizer::is_han_token(int32_t id) const {
    return id >= 0 && static_cast<size_t>(id) < is_han_.size() && is_han_[id] != 0;
}

void Tokenizer::bpe_encode_chunk(const std::string& byte_encoded, std::vector<int32_t>& out) const {
    if (byte_encoded.empty()) return;

    // Split byte_encoded into individual UTF-8 codepoints (each represents 1 original byte)
    std::vector<std::string> syms;
    size_t pos = 0;
    while (pos < byte_encoded.size()) {
        unsigned char lead = (unsigned char)byte_encoded[pos];
        size_t clen = 1;
        if ((lead & 0xE0) == 0xC0) clen = 2;
        else if ((lead & 0xF0) == 0xE0) clen = 3;
        else if ((lead & 0xF8) == 0xF0) clen = 4;
        if (pos + clen > byte_encoded.size()) clen = 1;
        syms.push_back(byte_encoded.substr(pos, clen));
        pos += clen;
    }

    if (syms.size() >= 64) {
        const size_t n = syms.size();
        std::vector<size_t> prev(n), next(n);
        // Rank and original position preserve leftmost ties. Length detects stale pairs.
        using Pair = std::tuple<int32_t, size_t, size_t>;
        std::priority_queue<Pair, std::vector<Pair>, std::greater<Pair>> pairs;
        auto enqueue = [&](size_t i) {
            if (i == n || next[i] == n) return;
            const auto& right = syms[next[i]];
            auto it = merge_ranks_.find(syms[i] + ' ' + right);
            if (it != merge_ranks_.end()) pairs.emplace(it->second, i, syms[i].size() + right.size());
        };
        for (size_t i = 0; i < n; ++i) {
            prev[i] = i ? i - 1 : n;
            next[i] = i + 1;
            enqueue(i);
        }
        while (!pairs.empty()) {
            auto [rank, i, length] = pairs.top();
            pairs.pop();
            size_t j = next[i];
            if (j == n || syms[i].size() + syms[j].size() != length) continue;
            syms[i] += syms[j];
            next[i] = next[j];
            if (next[i] != n) prev[next[i]] = i;
            next[j] = n;
            enqueue(prev[i]);
            enqueue(i);
        }
        for (size_t i = 0; i < n; i = next[i]) {
            auto it = piece_to_id_.find(syms[i]);
            if (it != piece_to_id_.end()) out.push_back(it->second);
        }
        return;
    }
    while (syms.size() >= 2) {
        int32_t best_rank = INT_MAX;
        size_t best_idx = 0;
        for (size_t i = 0; i + 1 < syms.size(); ++i) {
            std::string key;
            key.reserve(syms[i].size() + 1 + syms[i + 1].size());
            key.append(syms[i]);
            key.push_back(' ');
            key.append(syms[i + 1]);
            auto it = merge_ranks_.find(key);
            if (it != merge_ranks_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx = i;
            }
        }
        if (best_rank == INT_MAX) break;
        syms[best_idx] += syms[best_idx + 1];
        syms.erase(syms.begin() + (ptrdiff_t)(best_idx + 1));
    }

    for (const auto& s : syms) {
        auto it = piece_to_id_.find(s);
        if (it != piece_to_id_.end()) {
            out.push_back(it->second);
        }
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string& text, bool parse_special) const {
    std::vector<int32_t> out;
    size_t pos = 0;
    const size_t n = text.size();

    auto encode_plain = [&](size_t start, size_t end) {
        if (start >= end) return;
        std::vector<std::string> chunks = pretokenize(text.substr(start, end - start));
        for (const auto& ch : chunks) {
            std::string mapped;
            mapped.reserve(ch.size() * 2);
            for (unsigned char b : ch) mapped.append(byte_to_utf8_[b]);
            bpe_encode_chunk(mapped, out);
        }
    };

    if (!parse_special) {
        encode_plain(0, n);
        return out;
    }

    size_t plain_start = 0;
    while (pos < n) {
        bool matched = false;
        if (text[pos] == '<') {
            for (const auto& sp : special_tokens_) {
                if (pos + sp.first.size() <= n &&
                    text.compare(pos, sp.first.size(), sp.first) == 0) {
                    encode_plain(plain_start, pos);
                    out.push_back(sp.second);
                    pos += sp.first.size();
                    plain_start = pos;
                    matched = true;
                    break;
                }
            }
        }
        if (!matched) pos++;
    }
    encode_plain(plain_start, n);
    return out;
}

std::string Tokenizer::decode_token(int32_t id) const {
    if (id < 0 || (size_t)id >= id_to_bytes_.size()) return "";
    return id_to_bytes_[(size_t)id];
}

std::string Tokenizer::decode(const std::vector<int32_t>& ids) const {
    std::string out;
    for (int32_t id : ids) out.append(decode_token(id));
    return out;
}

namespace {

static std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    return s.substr(a, b - a);
}

static std::string render_tools_block(const std::vector<std::string>& tools_json) {
    std::string out =
        "# Tools\n\n"
        "You may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        "<tools>\n";
    for (const auto& tj : tools_json) {
        out += tj;
        out += "\n";
    }
    out +=
        "</tools>\n\n"
        "If you choose to call a function, use exactly this format:\n"
        "<tool_call>\n"
        "<function={function-name}>\n"
        "<parameter={parameter-name}>\n"
        "{parameter-value}\n"
        "</parameter>\n"
        "</function>\n"
        "</tool_call>";
    return out;
}

static std::string render_tool_call_body(const ToolCallSpec& tc) {
    std::string body = "\n<function=" + tc.name + ">\n";
    JsonValue args;
    if (!tc.arguments_json.empty() && JsonValue::parse(tc.arguments_json, args) && args.is_object()) {
        for (const auto& kv : args.obj) {
            body += "<parameter=" + kv.first + ">\n";
            body += kv.second.is_string() ? kv.second.str : kv.second.dump();
            body += "\n</parameter>\n";
        }
    }
    body += "</function>\n";
    return body;
}

// Reorder consecutive tool-result runs to match the preceding assistant's tool_calls[].id order
// (matches official Qwen4 Jinja chat template semantics).
static std::vector<ChatMessage> reorder_tool_results(const std::vector<ChatMessage>& messages) {
    std::vector<ChatMessage> out;
    out.reserve(messages.size());
    std::vector<std::string> call_ids;
    std::vector<std::pair<int, const ChatMessage*>> pending;
    bool unresolved = false;

    auto flush_pending = [&]() {
        if (pending.empty()) return;
        if (!unresolved) {
            std::stable_sort(pending.begin(), pending.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (const auto& item : pending) out.push_back(*item.second);
        pending.clear();
        unresolved = false;
    };

    for (const auto& m : messages) {
        if (m.role != "tool") {
            flush_pending();
            if (m.role == "assistant") {
                call_ids.clear();
                for (const auto& tc : m.tool_calls) {
                    if (!tc.id.empty()) call_ids.push_back(tc.id);
                }
            }
            out.push_back(m);
        } else {
            int pos = -1;
            if (!m.tool_call_id.empty()) {
                for (size_t k = 0; k < call_ids.size(); ++k) {
                    if (call_ids[k] == m.tool_call_id) { pos = (int)k; break; }
                }
            }
            if (pos < 0) unresolved = true;
            pending.emplace_back(pos, &m);
        }
    }
    flush_pending();
    return out;
}

} // namespace

EncodedChat Tokenizer::encode_chat(const std::vector<ChatMessage>& raw_messages,
                                   const ChatFormatOptions& opts) const {
    EncodedChat res;
    auto append_text = [&](const std::string& text) {
        if (text.empty()) return;
        auto ids = encode(text, /*parse_special=*/false);
        res.tokens.insert(res.tokens.end(), ids.begin(), ids.end());
    };
    auto append_tok = [&](int32_t id) {
        res.tokens.push_back(id);
    };

    const std::string effort = opts.reasoning_effort.empty() ? "high" : opts.reasoning_effort;
    // Keep system header stable across thinking=on/off toggles so prefix checkpoints stay valid;
    // effort == "off" still closes <think></think> at the generation suffix.
    const std::string sys_effort = (effort == "off") ? "high" : effort;

    // 1. Official Qwen4 system header block (reasoning effort + optional <tools> schema list)
    append_tok(im_start_id_);
    std::string sys_hdr = "system\nReasoning effort is set to " + sys_effort + ".";
    if (!opts.tools_json.empty()) {
        sys_hdr += "\n\n" + render_tools_block(opts.tools_json);
    }
    append_text(sys_hdr);
    append_tok(im_end_id_);
    append_text("\n");
    res.pinned_boundary = res.tokens.size();

    // 2. Reorder tool-result runs to match assistant tool_call_id order
    std::vector<ChatMessage> messages = reorder_tool_results(raw_messages);

    int last_user = -1;
    if (!opts.preserve_thinking) {
        for (size_t i = 0; i < messages.size(); ++i) {
            if (messages[i].role == "user") last_user = (int)i;
        }
    }

    // 3. Encode each message (data uses parse_special=false for anti-injection)
    bool in_leading_system = true;
    for (size_t i = 0; i < messages.size(); ++i) {
        const auto& m = messages[i];
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (role != "system") in_leading_system = false;

        if (role == "system" || role == "user") {
            append_tok(im_start_id_);
            append_text(role + "\n" + m.content);
            append_tok(im_end_id_);
            append_text("\n");
            if (in_leading_system) {
                res.pinned_boundary = res.tokens.size();
            }
        } else if (role == "assistant") {
            std::string reasoning = (!opts.preserve_thinking && (int)i < last_user)
                ? std::string() : trim_ws(m.reasoning);
            std::string content = trim_ws(m.content);

            append_tok(im_start_id_);
            append_text("assistant\n");
            append_tok(think_id_);
            append_text(reasoning);
            append_tok(think_end_id_);
            append_text(content);
            for (const auto& tc : m.tool_calls) {
                append_tok(tool_call_id_);
                append_text(render_tool_call_body(tc));
                append_tok(tool_call_end_id_);
            }
            append_tok(im_end_id_);
            append_text("\n");
        } else if (role == "tool") {
            append_tok(im_start_id_);
            append_text("tool\n" + m.content + "\n");
            append_tok(im_end_id_);
            append_text("\n");
        }
    }

    // 4. Generation prompt
    if (opts.add_generation_prompt) {
        append_tok(im_start_id_);
        append_text("assistant\n");
        append_tok(think_id_);
        if (effort == "off") {
            append_tok(think_end_id_);
            if (!opts.forced_tool_name.empty()) {
                append_tok(tool_call_id_);
                append_text("\n<function=" + opts.forced_tool_name + ">\n");
            }
        }
    }

    return res;
}

std::string Tokenizer::format_chat(const std::vector<ChatMessage>& messages,
                                   bool add_generation_prompt,
                                   bool enable_thinking) const {
    std::string out = "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n";
    for (const auto& m : messages) {
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "assistant") {
            out += "<|im_start|>assistant\n<think>" + trim_ws(m.reasoning) + "</think>" + trim_ws(m.content);
            for (const auto& tc : m.tool_calls) {
                out += "<tool_call>" + render_tool_call_body(tc) + "</tool_call>";
            }
            out += "<|im_end|>\n";
        } else if (role == "tool") {
            out += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
        } else {
            out += "<|im_start|>" + role + "\n" + m.content + "<|im_end|>\n";
        }
    }
    if (add_generation_prompt) {
        out += "<|im_start|>assistant\n<think>";
        if (!enable_thinking) out += "</think>";
    }
    return out;
}

} // namespace qwen4
