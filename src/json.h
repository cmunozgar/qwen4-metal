#pragma once

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace qwen4 {

struct JsonValue {
    enum Type { Null, Bool, Number, String, Array, Object };
    Type type = Null;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> arr;
    // Preserve insertion order for deterministic tool/parameter serialization
    std::vector<std::pair<std::string, JsonValue>> obj;

    static JsonValue make_null() { return JsonValue{}; }
    static JsonValue make_bool(bool v) { JsonValue j; j.type = Bool; j.b = v; return j; }
    static JsonValue make_number(double v) { JsonValue j; j.type = Number; j.num = v; return j; }
    static JsonValue make_string(std::string v) { JsonValue j; j.type = String; j.str = std::move(v); return j; }
    static JsonValue make_array() { JsonValue j; j.type = Array; return j; }
    static JsonValue make_object() { JsonValue j; j.type = Object; return j; }

    bool is_null() const { return type == Null; }
    bool is_bool() const { return type == Bool; }
    bool is_number() const { return type == Number; }
    bool is_string() const { return type == String; }
    bool is_array() const { return type == Array; }
    bool is_object() const { return type == Object; }

    const JsonValue* find(const std::string& key) const {
        if (type != Object) return nullptr;
        for (const auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    JsonValue* find(const std::string& key) {
        if (type != Object) return nullptr;
        for (auto& kv : obj) {
            if (kv.first == key) return &kv.second;
        }
        return nullptr;
    }

    void set(const std::string& key, JsonValue val) {
        type = Object;
        for (auto& kv : obj) {
            if (kv.first == key) { kv.second = std::move(val); return; }
        }
        obj.emplace_back(key, std::move(val));
    }

    std::string as_string(const std::string& def = "") const {
        return type == String ? str : def;
    }

    double as_number(double def = 0.0) const {
        return type == Number ? num : def;
    }

    int as_int(int def = 0) const {
        return type == Number ? (int)num : def;
    }

    bool as_bool(bool def = false) const {
        return type == Bool ? b : def;
    }

    static std::string escape_string(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char buf[8];
                        snprintf(buf, sizeof(buf), "\\u%04x", c);
                        out += buf;
                    } else {
                        out.push_back((char)c);
                    }
            }
        }
        return out;
    }

    void dump_to(std::string& out) const {
        switch (type) {
            case Null: out += "null"; break;
            case Bool: out += (b ? "true" : "false"); break;
            case Number: {
                if (std::isfinite(num) && std::floor(num) == num && std::fabs(num) < 9e15) {
                    char buf[32];
                    snprintf(buf, sizeof(buf), "%lld", (long long)num);
                    out += buf;
                } else {
                    char buf[64];
                    snprintf(buf, sizeof(buf), "%.15g", num);
                    out += buf;
                }
                break;
            }
            case String:
                out.push_back('"');
                out += escape_string(str);
                out.push_back('"');
                break;
            case Array:
                out.push_back('[');
                for (size_t i = 0; i < arr.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    arr[i].dump_to(out);
                }
                out.push_back(']');
                break;
            case Object:
                out.push_back('{');
                for (size_t i = 0; i < obj.size(); ++i) {
                    if (i > 0) out.push_back(',');
                    out.push_back('"');
                    out += escape_string(obj[i].first);
                    out += "\":";
                    obj[i].second.dump_to(out);
                }
                out.push_back('}');
                break;
        }
    }

    std::string dump() const {
        std::string out;
        dump_to(out);
        return out;
    }

    static bool parse(const std::string& s, JsonValue& out) {
        size_t i = 0;
        if (!parse_val(s, i, out, 0)) return false;
        skip_ws(s, i);
        return i == s.size();
    }

private:
    static void skip_ws(const std::string& s, size_t& i) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) i++;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back((char)cp);
        } else if (cp < 0x800) {
            out.push_back((char)(0xC0 | (cp >> 6)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back((char)(0xE0 | (cp >> 12)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        } else {
            out.push_back((char)(0xF0 | (cp >> 18)));
            out.push_back((char)(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back((char)(0x80 | (cp & 0x3F)));
        }
    }

    static bool parse_hex4(const std::string& s, size_t& i, uint32_t& out) {
        if (i + 4 > s.size()) return false;
        uint32_t v = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else return false;
        }
        out = v;
        return true;
    }

    static bool parse_str(const std::string& s, size_t& i, std::string& out) {
        if (i >= s.size() || s[i] != '"') return false;
        i++;
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return false;
                char e = s[i++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0;
                        if (!parse_hex4(s, i, cp)) return false;
                        // Handle UTF-16 surrogate pairs
                        if (cp >= 0xD800 && cp <= 0xDBFF && i + 2 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                            size_t save = i;
                            i += 2;
                            uint32_t low = 0;
                            if (parse_hex4(s, i, low) && low >= 0xDC00 && low <= 0xDFFF) {
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (low - 0xDC00u));
                            } else {
                                i = save;
                            }
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    static bool parse_val(const std::string& s, size_t& i, JsonValue& out, int depth) {
        if (depth > 64) return false;
        skip_ws(s, i);
        if (i >= s.size()) return false;
        char c = s[i];
        if (c == '"') {
            out = JsonValue{};
            out.type = String;
            return parse_str(s, i, out.str);
        }
        if (c == '{') {
            i++;
            out = make_object();
            skip_ws(s, i);
            if (i < s.size() && s[i] == '}') { i++; return true; }
            while (i < s.size()) {
                skip_ws(s, i);
                std::string key;
                if (!parse_str(s, i, key)) return false;
                skip_ws(s, i);
                if (i >= s.size() || s[i] != ':') return false;
                i++;
                JsonValue val;
                if (!parse_val(s, i, val, depth + 1)) return false;
                out.set(key, std::move(val));
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') { i++; continue; }
                if (i < s.size() && s[i] == '}') { i++; return true; }
                return false;
            }
            return false;
        }
        if (c == '[') {
            i++;
            out = make_array();
            skip_ws(s, i);
            if (i < s.size() && s[i] == ']') { i++; return true; }
            while (i < s.size()) {
                JsonValue val;
                if (!parse_val(s, i, val, depth + 1)) return false;
                out.arr.push_back(std::move(val));
                skip_ws(s, i);
                if (i < s.size() && s[i] == ',') { i++; continue; }
                if (i < s.size() && s[i] == ']') { i++; return true; }
                return false;
            }
            return false;
        }
        if (s.compare(i, 4, "true") == 0)  { i += 4; out = make_bool(true); return true; }
        if (s.compare(i, 5, "false") == 0) { i += 5; out = make_bool(false); return true; }
        if (s.compare(i, 4, "null") == 0)  { i += 4; out = make_null(); return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = s.c_str() + i;
            char* end = nullptr;
            double v = std::strtod(start, &end);
            if (end == start) return false;
            i += (size_t)(end - start);
            out = make_number(v);
            return true;
        }
        return false;
    }
};

} // namespace qwen4
