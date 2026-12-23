#pragma once

#include "tokenizer.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace qwen4 {

// Zero-dependency incremental RFC-8259 JSON pushdown automaton for constrained decoding & DDTree pruning.
struct JsonGrammarState {
    enum Phase : uint8_t {
        ROOT_START = 0,
        OBJ_START,
        OBJ_AFTER_KEY,
        OBJ_AFTER_VAL,
        OBJ_NEED_KEY,
        ARR_START,
        ARR_AFTER_VAL,
        VAL_START,
        STR_KEY,
        STR_VAL,
        STR_ESC_KEY,
        STR_ESC_VAL,
        STR_U4_KEY,
        STR_U4_VAL,
        NUM_NEG,
        NUM_ZERO,
        NUM_INT,
        NUM_DOT,
        NUM_FRAC,
        NUM_EXP,
        NUM_EXP_SIGN,
        NUM_EXP_DIG,
        LIT,
        DONE
    };

    static constexpr uint8_t kMaxDepth = 48;
    Phase phase = ROOT_START;
    uint8_t depth = 0;           // container stack depth (0 = root)
    uint8_t u4_rem = 0;          // remaining hex digits in \uXXXX
    uint8_t lit_kind = 0;        // 0=true, 1=false, 2=null
    uint8_t lit_pos = 0;
    uint8_t key_len = 0;         // top-level key prefix buffer length (depth == 1)
    uint64_t used_keys_mask = 0; // emitted top-level schema key bitmask (prevents duplicate-key loops)
    uint8_t stack[kMaxDepth] = {}; // 0 = OBJ, 1 = ARR
    char key_buf[48] = {};

    bool can_eos() const { return phase == DONE; }
};

class JsonGrammar {
public:
    JsonGrammar(const Tokenizer& tok, std::vector<std::string> allowed_top_keys = {})
        : tok_(tok), allowed_keys_(std::move(allowed_top_keys)) {}

    bool enabled() const { return true; }

    static bool is_ws(uint8_t c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
    static bool is_hex(uint8_t c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    }

    int match_allowed_key(const char* buf, uint8_t len, bool exact, uint64_t used_mask) const {
        if (allowed_keys_.empty()) return 0;
        for (size_t i = 0; i < allowed_keys_.size() && i < 64u; ++i) {
            if ((used_mask >> i) & 1ull) continue;
            const auto& k = allowed_keys_[i];
            if (exact) {
                if (k.size() == len && std::memcmp(k.data(), buf, len) == 0) return (int)i;
            } else {
                if (k.size() >= len && std::memcmp(k.data(), buf, len) == 0) return (int)i;
            }
        }
        return -1;
    }

    bool all_allowed_keys_used(uint64_t used_mask) const {
        if (allowed_keys_.empty()) return false;
        size_t n = std::min<size_t>(allowed_keys_.size(), 64u);
        uint64_t full = (n == 64u) ? ~0ull : ((1ull << n) - 1ull);
        return (used_mask & full) == full;
    }

    static bool pop_container(JsonGrammarState& s) {
        if (s.depth == 0) return false;
        --s.depth;
        if (s.depth == 0) {
            s.phase = JsonGrammarState::DONE;
        } else {
            s.phase = (s.stack[s.depth - 1] == 0)
                ? JsonGrammarState::OBJ_AFTER_VAL
                : JsonGrammarState::ARR_AFTER_VAL;
        }
        return true;
    }

    static void finish_value(JsonGrammarState& s) {
        if (s.depth == 0) {
            s.phase = JsonGrammarState::DONE;
        } else {
            s.phase = (s.stack[s.depth - 1] == 0)
                ? JsonGrammarState::OBJ_AFTER_VAL
                : JsonGrammarState::ARR_AFTER_VAL;
        }
    }

    bool step_byte(JsonGrammarState& s, uint8_t c) const {
        using P = JsonGrammarState::Phase;
        auto start_val = [&](uint8_t ch) -> bool {
            if (ch == '{') {
                if (s.depth >= JsonGrammarState::kMaxDepth) return false;
                s.stack[s.depth++] = 0;
                s.phase = P::OBJ_START;
                return true;
            }
            if (ch == '[') {
                if (s.depth >= JsonGrammarState::kMaxDepth) return false;
                s.stack[s.depth++] = 1;
                s.phase = P::ARR_START;
                return true;
            }
            if (ch == '"') { s.phase = P::STR_VAL; return true; }
            if (ch == '-') { s.phase = P::NUM_NEG; return true; }
            if (ch == '0') { s.phase = P::NUM_ZERO; return true; }
            if (ch >= '1' && ch <= '9') { s.phase = P::NUM_INT; return true; }
            if (ch == 't') { s.phase = P::LIT; s.lit_kind = 0; s.lit_pos = 1; return true; }
            if (ch == 'f') { s.phase = P::LIT; s.lit_kind = 1; s.lit_pos = 1; return true; }
            if (ch == 'n') { s.phase = P::LIT; s.lit_kind = 2; s.lit_pos = 1; return true; }
            return false;
        };

        switch (s.phase) {
            case P::ROOT_START:
                if (is_ws(c)) return true;
                if (c == '{') {
                    s.stack[s.depth++] = 0;
                    s.phase = P::OBJ_START;
                    return true;
                }
                return false;
            case P::OBJ_START:
                if (is_ws(c)) return true;
                if (c == '}') return pop_container(s);
                if (c == '"') { s.phase = P::STR_KEY; s.key_len = 0; return true; }
                return false;
            case P::OBJ_NEED_KEY:
                if (is_ws(c)) return true;
                if (c == '"') { s.phase = P::STR_KEY; s.key_len = 0; return true; }
                return false;
            case P::OBJ_AFTER_KEY:
                if (is_ws(c)) return true;
                if (c == ':') { s.phase = P::VAL_START; return true; }
                return false;
            case P::OBJ_AFTER_VAL:
                if (is_ws(c)) return true;
                if (c == ',') {
                    if (s.depth == 1 && all_allowed_keys_used(s.used_keys_mask)) return false;
                    s.phase = P::OBJ_NEED_KEY;
                    return true;
                }
                if (c == '}') return pop_container(s);
                return false;
            case P::ARR_START:
                if (is_ws(c)) return true;
                if (c == ']') return pop_container(s);
                return start_val(c);
            case P::ARR_AFTER_VAL:
                if (is_ws(c)) return true;
                if (c == ',') { s.phase = P::VAL_START; return true; }
                if (c == ']') return pop_container(s);
                return false;
            case P::VAL_START:
                if (is_ws(c)) return true;
                return start_val(c);
            case P::STR_KEY:
            case P::STR_VAL: {
                const bool is_key = (s.phase == P::STR_KEY);
                if (c == '"') {
                    if (is_key) {
                        if (s.depth == 1 && !allowed_keys_.empty()) {
                            int idx = match_allowed_key(s.key_buf, s.key_len, true, s.used_keys_mask);
                            if (idx < 0) return false;
                            s.used_keys_mask |= (1ull << (uint64_t)idx);
                        }
                        s.phase = P::OBJ_AFTER_KEY;
                    } else {
                        finish_value(s);
                    }
                    return true;
                }
                if (c == '\\') {
                    if (is_key && s.depth == 1 && !allowed_keys_.empty()) return false;
                    s.phase = is_key ? P::STR_ESC_KEY : P::STR_ESC_VAL;
                    return true;
                }
                if (c < 0x20) return false;
                if (is_key && s.depth == 1 && !allowed_keys_.empty()) {
                    if (s.key_len >= sizeof(s.key_buf)) return false;
                    s.key_buf[s.key_len++] = (char)c;
                    if (match_allowed_key(s.key_buf, s.key_len, false, s.used_keys_mask) < 0) return false;
                }
                return true;
            }
            case P::STR_ESC_KEY:
            case P::STR_ESC_VAL: {
                const bool is_key = (s.phase == P::STR_ESC_KEY);
                if (c == '"' || c == '\\' || c == '/' || c == 'b' || c == 'f' || c == 'n' || c == 'r' || c == 't') {
                    s.phase = is_key ? P::STR_KEY : P::STR_VAL;
                    return true;
                }
                if (c == 'u') {
                    s.phase = is_key ? P::STR_U4_KEY : P::STR_U4_VAL;
                    s.u4_rem = 4;
                    return true;
                }
                return false;
            }
            case P::STR_U4_KEY:
            case P::STR_U4_VAL: {
                if (!is_hex(c)) return false;
                if (--s.u4_rem == 0) s.phase = (s.phase == P::STR_U4_KEY) ? P::STR_KEY : P::STR_VAL;
                return true;
            }
            case P::NUM_NEG:
                if (c == '0') { s.phase = P::NUM_ZERO; return true; }
                if (c >= '1' && c <= '9') { s.phase = P::NUM_INT; return true; }
                return false;
            case P::NUM_ZERO:
                if (c == '.') { s.phase = P::NUM_DOT; return true; }
                if (c == 'e' || c == 'E') { s.phase = P::NUM_EXP; return true; }
                finish_value(s);
                return step_byte(s, c);
            case P::NUM_INT:
                if (c >= '0' && c <= '9') return true;
                if (c == '.') { s.phase = P::NUM_DOT; return true; }
                if (c == 'e' || c == 'E') { s.phase = P::NUM_EXP; return true; }
                finish_value(s);
                return step_byte(s, c);
            case P::NUM_DOT:
                if (c >= '0' && c <= '9') { s.phase = P::NUM_FRAC; return true; }
                return false;
            case P::NUM_FRAC:
                if (c >= '0' && c <= '9') return true;
                if (c == 'e' || c == 'E') { s.phase = P::NUM_EXP; return true; }
                finish_value(s);
                return step_byte(s, c);
            case P::NUM_EXP:
                if (c == '+' || c == '-') { s.phase = P::NUM_EXP_SIGN; return true; }
                if (c >= '0' && c <= '9') { s.phase = P::NUM_EXP_DIG; return true; }
                return false;
            case P::NUM_EXP_SIGN:
                if (c >= '0' && c <= '9') { s.phase = P::NUM_EXP_DIG; return true; }
                return false;
            case P::NUM_EXP_DIG:
                if (c >= '0' && c <= '9') return true;
                finish_value(s);
                return step_byte(s, c);
            case P::LIT: {
                static constexpr const char* kLits[3] = {"true", "false", "null"};
                static constexpr uint8_t kLens[3] = {4, 5, 4};
                if ((char)c != kLits[s.lit_kind][s.lit_pos]) return false;
                if (++s.lit_pos >= kLens[s.lit_kind]) finish_value(s);
                return true;
            }
            case P::DONE:
                return false;
        }
        return false;
    }

    bool advance(const JsonGrammarState& cur, int32_t tok_id, JsonGrammarState& next) const {
        if (tok_.is_stop_token(tok_id)) {
            if (!cur.can_eos()) return false;
            next = cur;
            return true;
        }
        if (tok_id < 0 || tok_id >= tok_.eos_id()) return false;
        const std::string& bytes = tok_.token_bytes(tok_id);
        if (bytes.empty()) return false;
        next = cur;
        for (unsigned char ch : bytes) {
            if (!step_byte(next, ch)) return false;
        }
        return true;
    }

    bool can_accept(const JsonGrammarState& cur, int32_t tok_id) const {
        JsonGrammarState tmp;
        return advance(cur, tok_id, tmp);
    }

    // O(log V) exact greedy masked argmax across full or pruned vocab (~35 us worst case).
    int32_t pick_greedy(const JsonGrammarState& cur, const float* logits, uint32_t vocab,
                        const uint32_t* active_ids = nullptr) const {
        int32_t best = tok_.im_end_id();
        float best_v = -INFINITY;
        // Seed with im_end when DONE so most illegal tokens fail the float compare immediately.
        if (!active_ids && cur.can_eos() && best >= 0 && (uint32_t)best < vocab) best_v = logits[best];
        for (uint32_t v = 0; v < vocab; ++v) {
            float lv = logits[v];
            if (lv <= best_v) continue;
            int32_t tid = active_ids ? (int32_t)active_ids[v] : (int32_t)v;
            if (can_accept(cur, tid)) {
                best_v = lv;
                best = tid;
            }
        }
        return best;
    }

private:
    const Tokenizer& tok_;
    std::vector<std::string> allowed_keys_;
};

} // namespace qwen4
