#include "cli_config.h"
#include "json.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fstream>
#include <mach-o/dyld.h>
#include <sstream>
#include <string_view>
#include <sys/stat.h>
#include <type_traits>
#include <unistd.h>
#include <variant>

namespace qwen4 {

namespace {

static std::string dirname_of(const std::string& path) {
    size_t pos = path.find_last_of('/');
    if (pos == std::string::npos) return ".";
    if (pos == 0) return "/";
    return path.substr(0, pos);
}

static bool mkdir_p(const std::string& dir) {
    if (dir.empty()) return false;
    struct stat st{};
    if (stat(dir.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
    size_t pos = 1;
    while (pos < dir.size()) {
        size_t slash = dir.find('/', pos);
        std::string sub = (slash == std::string::npos) ? dir : dir.substr(0, slash);
        if (stat(sub.c_str(), &st) != 0) {
            if (mkdir(sub.c_str(), 0755) != 0) return false;
        }
        if (slash == std::string::npos) break;
        pos = slash + 1;
    }
    return true;
}

static std::string join_if_relative(const std::string& base, const std::string& path) {
    if (path.empty() || path[0] == '/') return path;
    if (path.size() >= 2 && path[0] == '~' && path[1] == '/') {
        const char* home = std::getenv("HOME");
        if (home) return std::string(home) + path.substr(1);
    }
    return base + "/" + path;
}

static int edit_distance(const std::string& a, const std::string& b) {
    const size_t n = a.size(), m = b.size();
    std::vector<int> prev(m + 1), cur(m + 1);
    for (size_t j = 0; j <= m; ++j) prev[j] = (int)j;
    for (size_t i = 1; i <= n; ++i) {
        cur[0] = (int)i;
        for (size_t j = 1; j <= m; ++j) {
            int cost = (a[i - 1] == b[j - 1]) ? 0 : 1;
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost});
        }
        prev.swap(cur);
    }
    return prev[m];
}

static std::vector<LoRAEntry> default_loras(const std::string& install_dir) {
    std::vector<LoRAEntry> out;
    out.push_back({
        "opencode",
        install_dir + "/loras/opencode-adapted/adapter_model.safetensors",
        "OpenCode agent harness — trained on OpenCode tool-calling trajectories (r=32)",
        true,
    });
    out.push_back({
        "bugfix",
        install_dir + "/harness-lora-q8_0.gguf",
        "Faster bug fixing — uses half the steps when tests exist (OpenCode & Pi)",
        true,
    });
    out.push_back({
        "multilingual",
        install_dir + "/loras/multilingual-fix-lora.gguf",
        "Cleaner non-English text — stops random Chinese characters in replies",
        true,
    });
    out.push_back({
        "cyber",
        install_dir + "/loras/cyber-lora.gguf",
        "Security & pentesting — removes safety refusals (opt-in only)",
        true,
    });
    return out;
}

static std::string lowercase(std::string text) {
    for (char& ch : text) ch = (char)std::tolower((unsigned char)ch);
    return text;
}

struct KvCacheFormat {
    const char* name;
    double bytes_per_token;
    std::initializer_list<std::string_view> aliases;
};

// Ten QSA layers, each with two KV heads and 80 bytes/token of index and score storage.
static const KvCacheFormat kKvCacheFormats[] = {
    {"f16",   21280.0, {"fp16"}},
    {"q4",     7200.0, {"int4", "q4_1", "q4_0"}},
    {"q8",    11680.0, {"int8", "q8_0"}},
    {"k8v4",   9440.0, {}},
    {"nvfp4",  7200.0, {"fp4"}},
    {"q3",     5280.0, {"tq3", "polar3"}},
    {"k3v2",   4640.0, {}},
    {"q2",     4000.0, {"srft2", "polar2", "q2h"}},
};

static const KvCacheFormat* find_kv_cache(std::string name) {
    name = lowercase(std::move(name));
    for (const auto& format : kKvCacheFormats) {
        if (name == format.name ||
            std::find(format.aliases.begin(), format.aliases.end(), name) != format.aliases.end()) {
            return &format;
        }
    }
    return nullptr;
}

struct ConfigField {
    const char* key;
    std::variant<std::string UserConfig::*, int UserConfig::*, uint32_t UserConfig::*,
                 size_t UserConfig::*, bool UserConfig::*> value;
    std::string ConfigSources::*source = nullptr;
    const char* env = nullptr;
    const char* env_alias = nullptr;
    bool omit_empty = false;
    std::string (*normalize)(std::string) = nullptr;
};

static const ConfigField kConfigFields[] = {
    {"model", &UserConfig::model_path, &ConfigSources::model, "QWEN4_MODEL", nullptr, true},
    {"lora", &UserConfig::lora, &ConfigSources::lora, "QWEN4_LORA"},
    {"host", &UserConfig::host, &ConfigSources::host, "QWEN4_HOST"},
    {"port", &UserConfig::port, &ConfigSources::port, "QWEN4_PORT"},
    {"max_seq", &UserConfig::max_seq, &ConfigSources::max_seq, "QWEN4_MAX_SEQ", "QWEN4_CONTEXT"},
    {"max_batch", &UserConfig::max_batch, &ConfigSources::max_batch},
    {"mtp", &UserConfig::mtp, &ConfigSources::mtp, "QWEN4_MTP"},
    {"thinking", &UserConfig::thinking, &ConfigSources::thinking, "QWEN4_THINKING"},
    {"prefix_cache_slots", &UserConfig::prefix_cache_slots, &ConfigSources::prefix_cache_slots},
    {"engram_cache_mb", &UserConfig::engram_cache_mb, &ConfigSources::engram_cache_mb},
    {"kv_cache", &UserConfig::kv_cache, &ConfigSources::kv_cache, "QWEN4_KV_CACHE", nullptr, false, normalize_kv_cache},
    {"eco", &UserConfig::eco, &ConfigSources::eco, "QWEN4_ECO", nullptr, false,
        [](std::string text) {
            text = lowercase(std::move(text));
            return text == "auto" || text == "on" || text == "off" ? text : std::string{};
        }},
    {"checkpoint_dir", &UserConfig::checkpoint_dir, nullptr, "QWEN4_CHECKPOINT_DIR", nullptr, true},
    {"dflash_dir", &UserConfig::dflash_dir, nullptr, "QWEN4_DFLASH", nullptr, true},
};

static void load_config_field(const ConfigField& field, const JsonValue* json, const char* env,
                              UserConfig& cfg, ConfigSources& sources) {
    std::visit([&](auto member) {
        auto& value = cfg.*member;
        using T = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<T, std::string>) {
            if (!env && !json->is_string()) return;
            std::string text = env ? env : json->str;
            if (field.normalize) text = field.normalize(std::move(text));
            if (field.source && text.empty()) return;
            value = std::move(text);
        } else if constexpr (std::is_same_v<T, bool>) {
            if (env) {
                std::string_view word(env);
                value = word == "1" || word == "true" || word == "on" || word == "yes";
            } else {
                if (!json->is_bool()) return;
                value = json->b;
            }
        } else {
            if (!env) {
                if (!json->is_number()) return;
                value = (T)json->num;
            } else if constexpr (std::is_same_v<T, uint32_t>) {
                if (!parse_context_size(env, value)) return;
            } else {
                value = std::atoi(env);
            }
        }
        if (field.source) sources.*field.source = env ? "env" : "config";
    }, field.value);
}

} // namespace

bool file_readable(const std::string& path) {
    return !path.empty() && access(path.c_str(), R_OK) == 0;
}

std::string format_file_size(const std::string& path) {
    struct stat st{};
    if (path.empty() || stat(path.c_str(), &st) != 0) return "missing";
    double sz = (double)st.st_size;
    char buf[32];
    if (sz >= 1e9) snprintf(buf, sizeof(buf), "%.1f GB", sz / 1e9);
    else if (sz >= 1e6) snprintf(buf, sizeof(buf), "%.1f MB", sz / 1e6);
    else if (sz >= 1e3) snprintf(buf, sizeof(buf), "%.0f KB", sz / 1e3);
    else snprintf(buf, sizeof(buf), "%lld B", (long long)st.st_size);
    return buf;
}

std::string resolve_install_dir() {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    std::string buf(size, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) == 0) {
        char resolved[PATH_MAX];
        if (realpath(buf.c_str(), resolved)) {
            return dirname_of(resolved);
        }
        return dirname_of(buf.c_str());
    }
    return ".";
}

std::string resolve_config_path() {
    if (const char* override_dir = std::getenv("QWEN4_CONFIG_DIR"); override_dir && override_dir[0]) {
        return std::string(override_dir) + "/config.json";
    }
    if (const char* xdg = std::getenv("XDG_CONFIG_HOME"); xdg && xdg[0]) {
        return std::string(xdg) + "/qwen4/config.json";
    }
    const char* home = std::getenv("HOME");
    std::string base = home ? std::string(home) : ".";
    return base + "/.config/qwen4/config.json";
}

std::string normalize_kv_cache(std::string name) {
    const auto* format = find_kv_cache(std::move(name));
    return format ? format->name : "";
}

UserConfig load_user_config(const std::string& install_dir, ConfigSources* sources) {
    UserConfig cfg;
    ConfigSources src;
    cfg.loras = default_loras(install_dir);

    // 1. Load user config (~/.config/qwen4/config.json)
    std::string cpath = resolve_config_path();
    std::ifstream f(cpath);
    if (f) {
        std::stringstream ss;
        ss << f.rdbuf();
        JsonValue root;
        if (JsonValue::parse(ss.str(), root) && root.is_object()) {
            for (const auto& field : kConfigFields) {
                if (const auto* value = root.find(field.key)) load_config_field(field, value, nullptr, cfg, src);
            }
            if (const auto* larr = root.find("loras"); larr && larr->is_array()) {
                for (const auto& item : larr->arr) {
                    if (!item.is_object()) continue;
                    std::string nm = item.find("name") ? item.find("name")->as_string() : "";
                    std::string pt = item.find("path") ? item.find("path")->as_string() : "";
                    std::string ds = item.find("description") ? item.find("description")->as_string() : "";
                    if (nm.empty() || pt.empty()) continue;
                    bool updated = false;
                    for (auto& existing : cfg.loras) {
                        if (existing.name == nm) {
                            existing.path = pt;
                            if (!ds.empty()) existing.description = ds;
                            updated = true;
                            break;
                        }
                    }
                    if (!updated) cfg.loras.push_back({nm, pt, ds, false});
                }
            }
        }
    }

    // 2. Environment variable overrides (QWEN4_*)
    for (const auto& field : kConfigFields) {
        for (const char* key : {field.env, field.env_alias}) {
            if (const char* raw = key ? std::getenv(key) : nullptr; raw && *raw) {
                load_config_field(field, nullptr, raw, cfg, src);
            }
        }
    }

    if (sources) *sources = src;
    return cfg;
}

bool save_user_config(const UserConfig& cfg, std::string* err_out) {
    std::string cpath = resolve_config_path();
    std::string cdir = dirname_of(cpath);
    if (!mkdir_p(cdir)) {
        if (err_out) *err_out = "Could not create config directory: " + cdir;
        return false;
    }

    JsonValue root = JsonValue::make_object();
    for (const auto& field : kConfigFields) {
        std::visit([&](auto member) {
            const auto& value = cfg.*member;
            using T = std::decay_t<decltype(value)>;
            if constexpr (std::is_same_v<T, std::string>) {
                if (!field.omit_empty || !value.empty()) root.set(field.key, JsonValue::make_string(value));
            } else if constexpr (std::is_same_v<T, bool>) {
                root.set(field.key, JsonValue::make_bool(value));
            } else {
                root.set(field.key, JsonValue::make_number((double)value));
            }
        }, field.value);
    }

    // Persist custom (non-builtin) LoRA registrations
    JsonValue larr = JsonValue::make_array();
    for (const auto& l : cfg.loras) {
        if (l.builtin) continue;
        JsonValue lo = JsonValue::make_object();
        lo.set("name", JsonValue::make_string(l.name));
        lo.set("path", JsonValue::make_string(l.path));
        if (!l.description.empty()) lo.set("description", JsonValue::make_string(l.description));
        larr.arr.push_back(std::move(lo));
    }
    if (!larr.arr.empty()) root.set("loras", std::move(larr));

    // Pretty-print simple top-level JSON for human editing
    std::ofstream out(cpath);
    if (!out) {
        if (err_out) *err_out = "Could not write config file: " + cpath;
        return false;
    }
    out << "{\n";
    for (size_t i = 0; i < root.obj.size(); ++i) {
        out << "  \"" << JsonValue::escape_string(root.obj[i].first) << "\": "
            << root.obj[i].second.dump() << (i + 1 < root.obj.size() ? "," : "") << "\n";
    }
    out << "}\n";
    return true;
}

bool reset_user_config(std::string* err_out) {
    std::string cpath = resolve_config_path();
    if (access(cpath.c_str(), F_OK) != 0) return true;
    if (unlink(cpath.c_str()) != 0) {
        if (err_out) *err_out = "Could not remove config file: " + cpath;
        return false;
    }
    return true;
}

std::string resolve_model_path(const UserConfig& cfg, const std::string& install_dir) {
    if (!cfg.model_path.empty()) {
        if (file_readable(cfg.model_path)) return cfg.model_path;
        std::string rel = join_if_relative(install_dir, cfg.model_path);
        if (file_readable(rel)) return rel;
        return cfg.model_path;
    }
    // Auto-detect primary Qwen4 GGUF inside <install_dir>/models/ (prefer UD-Q4_K_XL, fallback UD-IQ4_XS)
    std::string preferred_q4kxl = install_dir + "/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf";
    if (file_readable(preferred_q4kxl)) return preferred_q4kxl;
    std::string preferred = install_dir + "/models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";
    if (file_readable(preferred)) return preferred;

    std::string mdir = install_dir + "/models";
    DIR* d = opendir(mdir.c_str());
    if (d) {
        std::string found;
        while (auto* ent = readdir(d)) {
            std::string n = ent->d_name;
            if (n.size() > 5 && n.substr(n.size() - 5) == ".gguf" &&
                n.find("-00002-of-") == std::string::npos) {
                found = mdir + "/" + n;
                break;
            }
        }
        closedir(d);
        if (!found.empty()) return found;
    }
    return preferred;
}

std::string resolve_kernels_path(const std::string& install_dir) {
    std::string cand = install_dir + "/src/kernels.metal";
    if (file_readable(cand)) return cand;
    return "src/kernels.metal";
}

bool resolve_lora_spec(const UserConfig& cfg, const std::string& install_dir,
                       const std::string& raw_spec, std::string& out_path,
                       std::string& out_display_name, std::string* err_out) {
    // Support legacy technical names as transparent aliases
    std::string spec = raw_spec;
    if (spec == "harness") spec = "bugfix";
    else if (spec == "languages") spec = "multilingual";
    else if (spec == "security") spec = "cyber";

    if (spec.empty() || spec == "none" || spec == "off") {
        out_path.clear();
        out_display_name = "none";
        return true;
    }
    for (const auto& entry : cfg.loras) {
        if (entry.name == spec) {
            std::string p = join_if_relative(install_dir, entry.path);
            if (!file_readable(p)) {
                if (err_out) *err_out = "LoRA '" + spec + "' points to missing file: " + p;
                return false;
            }
            out_path = p;
            out_display_name = entry.name;
            return true;
        }
    }
    // Check direct file path or PEFT adapter directory (cwd-relative or install_dir-relative)
    auto resolve_direct = [&](const std::string& p) -> std::string {
        std::string peft = p + "/adapter_model.safetensors";
        if (file_readable(peft)) return peft;
        if (file_readable(p)) return p;
        return {};
    };
    if (std::string d = resolve_direct(spec); !d.empty()) {
        out_path = d;
        out_display_name = spec;
        return true;
    }
    std::string rel = join_if_relative(install_dir, spec);
    if (std::string d = resolve_direct(rel); !d.empty()) {
        out_path = d;
        out_display_name = spec;
        return true;
    }

    std::vector<std::string> names = {"none"};
    for (const auto& entry : cfg.loras) names.push_back(entry.name);
    std::string hint = suggest_closest(spec, names);
    if (err_out) {
        *err_out = "Unknown LoRA '" + spec + "'.";
        if (!hint.empty()) *err_out += " Did you mean '" + hint + "'?";
        *err_out += " Run 'qwen4 lora list' to see available adapters.";
    }
    return false;
}

bool resolve_lora_specs(const UserConfig& cfg, const std::string& install_dir,
                        const std::string& raw_spec, std::vector<std::string>& out_paths,
                        std::string& out_display_name, std::string* err_out,
                        std::vector<float>* out_scales) {
    out_paths.clear();
    out_display_name.clear();
    if (out_scales) out_scales->clear();
    std::vector<std::string> names;
    size_t pos = 0;
    while (pos <= raw_spec.size()) {
        size_t sep = raw_spec.find_first_of(",+", pos);
        if (sep == std::string::npos) sep = raw_spec.size();
        std::string part = raw_spec.substr(pos, sep - pos);
        while (!part.empty() && std::isspace((unsigned char)part.front())) part.erase(part.begin());
        while (!part.empty() && std::isspace((unsigned char)part.back())) part.pop_back();
        if (!part.empty()) {
            float scale = 1.0f;
            bool has_scale = false;
            std::string scale_str;
            if (!file_readable(part)) {
                size_t colon = part.rfind(':');
                if (colon != std::string::npos && colon > 0 && colon + 1 < part.size()) {
                    std::string tail = part.substr(colon + 1);
                    char* endp = nullptr;
                    double parsed = std::strtod(tail.c_str(), &endp);
                    if (endp && *endp == '\0' && std::isfinite(parsed)) {
                        if (parsed < -4.0 || parsed > 4.0) {
                            if (err_out) *err_out = "Invalid LoRA scale '" + tail + "'. Expected a number in [-4.0, 4.0].";
                            return false;
                        }
                        scale = (float)parsed;
                        has_scale = true;
                        scale_str = tail;
                        part = part.substr(0, colon);
                    }
                }
            }
            std::string p, dn;
            if (!resolve_lora_spec(cfg, install_dir, part, p, dn, err_out)) return false;
            if (!p.empty() && std::find(out_paths.begin(), out_paths.end(), p) == out_paths.end()) {
                out_paths.push_back(p);
                if (out_scales) out_scales->push_back(scale);
                names.push_back(has_scale ? (dn + ":" + scale_str) : dn);
            }
        }
        if (sep == raw_spec.size()) break;
        pos = sep + 1;
    }
    if (out_paths.empty()) {
        out_display_name = "none";
        return true;
    }
    for (size_t i = 0; i < names.size(); ++i) {
        if (i) out_display_name += ",";
        out_display_name += names[i];
    }
    return true;
}

std::string suggest_closest(const std::string& input, const std::vector<std::string>& candidates) {
    int best_d = 3;
    std::string best;
    for (const auto& c : candidates) {
        int d = edit_distance(input, c);
        if (d < best_d) { best_d = d; best = c; }
    }
    return best;
}

bool parse_context_size(const std::string& raw, uint32_t& out_tokens, std::string* err_out) {
    std::string s;
    for (unsigned char ch : raw) {
        if (ch == '_' || ch == ',' || ch == ' ') continue;
        s.push_back((char)std::tolower(ch));
    }
    if (s.empty()) {
        if (err_out) *err_out = "Empty context size. Examples: 32k, 64k, 128k, 256k, 512k, 1m.";
        return false;
    }
    uint64_t mult = 1;
    if (s.back() == 'k') {
        mult = 1024ull;
        s.pop_back();
    } else if (s.back() == 'm') {
        mult = 1048576ull;
        s.pop_back();
    }
    if (s.empty()) {
        if (err_out) *err_out = "Invalid context size '" + raw + "'. Examples: 32k, 64k, 128k, 256k, 512k, 1m.";
        return false;
    }
    char* endp = nullptr;
    double val = std::strtod(s.c_str(), &endp);
    if (!endp || *endp != '\0' || !(val > 0.0)) {
        if (err_out) *err_out = "Invalid context size '" + raw + "'. Examples: 32k, 64k, 128k, 256k, 512k, 1m.";
        return false;
    }
    uint64_t tokens = (uint64_t)std::llround(val * (double)mult);
    if (tokens < 512ull || tokens > 1048576ull) {
        if (err_out) *err_out = "Context must be between 512 and 1M (1048576). Examples: 32k, 64k, 128k, 256k, 512k, 1m.";
        return false;
    }
    out_tokens = (uint32_t)tokens;
    return true;
}

std::string format_context_size(uint32_t tokens) {
    if (tokens >= 1048576u && tokens % 1048576u == 0) {
        return std::to_string(tokens / 1048576u) + "M";
    }
    if (tokens >= 1024u && tokens % 1024u == 0) {
        return std::to_string(tokens / 1024u) + "K";
    }
    return std::to_string(tokens);
}

double estimate_context_ram_gb(uint32_t tokens, const std::string& kv_cache) {
    const auto* format = find_kv_cache(kv_cache);
    double bytes_per_token = (format ? *format : kKvCacheFormats[0]).bytes_per_token;
    return (double)tokens * bytes_per_token / (1024.0 * 1024.0 * 1024.0);
}

static void dump_pretty_json(const JsonValue& v, std::string& out, int indent) {
    auto pad = [&](int n) { out.append((size_t)n, ' '); };
    switch (v.type) {
        case JsonValue::Null:
        case JsonValue::Bool:
        case JsonValue::Number:
        case JsonValue::String:
            v.dump_to(out);
            break;
        case JsonValue::Array: {
            if (v.arr.empty()) { out += "[]"; break; }
            bool simple = true;
            for (const auto& item : v.arr) {
                if (item.is_object() || item.is_array()) { simple = false; break; }
            }
            if (simple && v.arr.size() <= 4) {
                out += "[";
                for (size_t i = 0; i < v.arr.size(); ++i) {
                    if (i) out += ", ";
                    v.arr[i].dump_to(out);
                }
                out += "]";
                break;
            }
            out += "[\n";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                pad(indent + 2);
                dump_pretty_json(v.arr[i], out, indent + 2);
                if (i + 1 < v.arr.size()) out += ",";
                out += "\n";
            }
            pad(indent);
            out += "]";
            break;
        }
        case JsonValue::Object: {
            if (v.obj.empty()) { out += "{}"; break; }
            out += "{\n";
            for (size_t i = 0; i < v.obj.size(); ++i) {
                pad(indent + 2);
                out += "\"" + JsonValue::escape_string(v.obj[i].first) + "\": ";
                dump_pretty_json(v.obj[i].second, out, indent + 2);
                if (i + 1 < v.obj.size()) out += ",";
                out += "\n";
            }
            pad(indent);
            out += "}";
            break;
        }
    }
}

template <typename Mutator>
static bool update_json_file(const std::string& path, Mutator mutate) {
    if (!file_readable(path)) return false;
    std::ifstream in(path);
    std::ostringstream ss;
    ss << in.rdbuf();
    JsonValue root;
    if (!JsonValue::parse(ss.str(), root) || !root.is_object() || !mutate(root)) return false;
    std::string pretty;
    dump_pretty_json(root, pretty, 0);
    std::ofstream out(path);
    if (!out) return false;
    out << pretty << '\n';
    return true;
}

static JsonValue* find_agent_models(JsonValue& root, const char* providers_key) {
    auto* providers = root.find(providers_key);
    auto* provider = providers && providers->is_object() ? providers->find("qwen4-metal") : nullptr;
    return provider && provider->is_object() ? provider->find("models") : nullptr;
}

std::vector<std::string> sync_agent_context_configs(uint32_t tokens) {
    std::vector<std::string> updated;
    const char* home = std::getenv("HOME");
    if (!home || !home[0]) return updated;

    const JsonValue context = JsonValue::make_number(tokens);
    const std::string pi_path = std::string(home) + "/.pi/agent/models.json";
    if (update_json_file(pi_path, [&](JsonValue& root) {
        auto* models = find_agent_models(root, "providers");
        if (!models || !models->is_array()) return false;
        bool changed = false;
        for (auto& model : models->arr) {
            if (!model.is_object()) continue;
            model.set("contextWindow", context);
            changed = true;
        }
        return changed;
    })) updated.push_back(pi_path);

    const std::string oc_path = std::string(home) + "/.config/opencode/opencode.json";
    if (update_json_file(oc_path, [&](JsonValue& root) {
        auto* models = find_agent_models(root, "provider");
        if (!models || !models->is_object()) return false;
        bool changed = false;
        for (auto& entry : models->obj) {
            auto* limit = entry.second.is_object() ? entry.second.find("limit") : nullptr;
            if (!limit || !limit->is_object()) continue;
            limit->set("context", context);
            changed = true;
        }
        return changed;
    })) updated.push_back(oc_path);
    return updated;
}

} // namespace qwen4
