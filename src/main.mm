#include "cli_config.h"
#include "engine.h"
#include "json.h"
#include "server.h"

#include <algorithm>
#include <arpa/inet.h>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <netinet/in.h>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
#include <vector>

using namespace qwen4;

namespace {

static constexpr const char* kVersion = "0.2.0";

struct Ansi {
    bool on = false;
    const char* bold()   const { return on ? "\033[1m"  : ""; }
    const char* dim()    const { return on ? "\033[2m"  : ""; }
    const char* green()  const { return on ? "\033[32m" : ""; }
    const char* cyan()   const { return on ? "\033[36m" : ""; }
    const char* yellow() const { return on ? "\033[33m" : ""; }
    const char* red()    const { return on ? "\033[31m" : ""; }
    const char* reset()  const { return on ? "\033[0m"  : ""; }
};

static bool should_color(int fd, bool no_color_flag) {
    if (no_color_flag) return false;
    if (const char* nc = std::getenv("NO_COLOR"); nc && nc[0]) return false;
    if (const char* qnc = std::getenv("QWEN4_NO_COLOR"); qnc && std::string(qnc) == "1") return false;
    if (const char* fc = std::getenv("FORCE_COLOR"); fc && fc[0]) return true;
    return isatty(fd) != 0;
}

static void print_error(const Ansi& c, const char* code, const std::string& msg, const std::string& next = "") {
    fprintf(stderr, "%s%sError [%s]:%s %s\n", c.bold(), c.red(), code, c.reset(), msg.c_str());
    if (!next.empty()) {
        fprintf(stderr, "%sHint:%s %s\n", c.dim(), c.reset(), next.c_str());
    }
}

static void handle_signal(int sig) {
    _exit(sig == SIGINT ? 130 : 143);
}

static std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    size_t start = 0;
    while (start < s.size()) {
        size_t comma = s.find(',', start);
        if (comma == std::string::npos) comma = s.size();
        out.push_back(std::stoi(s.substr(start, comma - start)));
        start = comma + 1;
    }
    return out;
}

static bool probe_server_health(const std::string& host, int port, std::string& body_out) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return false;
    timeval tv{0, 250000}; // 250 ms timeout
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        close(fd);
        return false;
    }
    if (connect(fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
        close(fd);
        return false;
    }
    const char* req = "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
    if (send(fd, req, std::strlen(req), 0) <= 0) {
        close(fd);
        return false;
    }
    char buf[2048];
    std::string resp;
    ssize_t n;
    while ((n = recv(fd, buf, sizeof(buf), 0)) > 0) resp.append(buf, (size_t)n);
    close(fd);
    if (resp.find("200 OK") == std::string::npos) return false;
    size_t sep = resp.find("\r\n\r\n");
    body_out = (sep != std::string::npos) ? resp.substr(sep + 4) : "";
    return true;
}

static void print_quick_summary(const Ansi& c, const UserConfig& cfg, const std::string& install_dir) {
    std::vector<std::string> lora_paths;
    std::string lora_name;
    resolve_lora_specs(cfg, install_dir, cfg.lora, lora_paths, lora_name, nullptr);
    printf("%sqwen4%s %s(v%s)%s — Local Apple Silicon engine for Qwen4-35B-A3B\n\n",
           c.bold(), c.reset(), c.dim(), kVersion, c.reset());
    printf("%sActive defaults:%s  lora=%s%s%s  context=%s%s%s  port=%s%d%s  mtp=%d  thinking=%s\n\n",
           c.bold(), c.reset(), c.cyan(), lora_name.c_str(), c.reset(),
           c.cyan(), format_context_size(cfg.max_seq).c_str(), c.reset(),
           c.cyan(), cfg.port, c.reset(), cfg.mtp, cfg.thinking ? "on" : "off");
    printf("%sCommon commands:%s\n", c.bold(), c.reset());
    printf("  qwen4 serve                     Start OpenAI server for Pi & OpenCode\n");
    printf("  qwen4 serve --lora bugfix       Start server with a LoRA adapter\n");
    printf("  qwen4 context 256k              Set context window (32k, 64k, 128k, 256k, 512k, 1m)\n");
    printf("  qwen4 lora list                 List installed LoRAs with descriptions\n");
    printf("  qwen4 lora use <name>           Set default LoRA (bugfix, multilingual, cyber, none)\n");
    printf("  qwen4 config list               Show saved settings and where they come from\n");
    printf("  qwen4 run \"Explain mutexes\"     Run a quick prompt in the terminal\n");
    printf("  qwen4 status                    Check if a local server is running\n\n");
    printf("Run %sqwen4 --help%s for all commands and flags.\n", c.cyan(), c.reset());
}

static void print_shared_engine_flags() {
    printf("      --kv-cache <f16|q8|q4|k8v4|nvfp4|q3> KV cache format (fp4=nvfp4, tq3=q3; default: from config, f16)\n");
    printf("      --think-loop-guard / --no-think-loop-guard   End thinking on repeats (default: on in serve, off in run)\n");
    printf("      --think-loop-hard-close          Close </think> immediately when the loop guard fires\n");
    printf("      --think-budget-reserve <N>       Tokens to leave for the answer (default: 2048 in serve, 0 in run)\n");
    printf("      --think-max-tokens <N>           Hard per-turn cap on <think> tokens (default: 0, unlimited)\n");
    printf("      --think-loop-min-tokens <N>      Think tokens before checking repeats (default: 1024)\n");
    printf("      --think-loop-repeat-12gram <N>   Occurrences of a 12-gram that end thinking (default: 3)\n");
    printf("      --think-loop-window <N>          Window in think tokens (default: 512)\n");
}

static void print_full_help(const Ansi& c) {
    printf("%sqwen4%s — Local Apple Silicon inference engine for Qwen4-35B-A3B\n\n", c.bold(), c.reset());
    printf("%sUsage:%s\n  qwen4 <command> [subcommand] [flags]\n\n", c.bold(), c.reset());
    printf("%sExamples:%s\n", c.bold(), c.reset());
    printf("  qwen4 serve                         Start server with saved defaults\n");
    printf("  qwen4 serve --lora bugfix --context 128k Override LoRA and context for one run\n");
    printf("  qwen4 context 256k                  Set default context window (syncs Pi & OpenCode)\n");
    printf("  qwen4 lora list                     See available LoRAs and active default\n");
    printf("  qwen4 lora use bugfix               Auto-load bugfix LoRA by default\n");
    printf("  qwen4 config set port 8080          Change a default setting\n");
    printf("  qwen4 run \"Write a binary search\"   Run a one-shot prompt\n");
    printf("  qwen4 bench                         Run pp512 + tg128 benchmark\n\n");
    printf("%sCommands:%s\n", c.bold(), c.reset());
    printf("  serve           Start OpenAI (/v1/chat/completions, /v1/responses) & Anthropic (/v1/messages) server\n");
    printf("  daemon <verb>   Manage macOS launchd socket-activated server (status, install, uninstall, plist)\n");
    printf("  context [size]  View or change context window (32k, 64k, 128k, 256k, 512k, 1m)\n");
    printf("  lora <verb>     Manage named LoRA adapters (list, use, add, remove)\n");
    printf("  config <verb>   View or change saved defaults (list, get, set, reset)\n");
    printf("  status          Show active config and check if local server is live\n");
    printf("  warm <files...> Pre-warm repo files into running server KV/stitch cache (/v1/warm)\n");
    printf("  run [prompt]    Run a single prompt in the terminal\n");
    printf("  bench           Benchmark prefill (pp512) and decode (tg128)\n");
    printf("  verify          Verify top-10 logits and greedy output\n");
    printf("  profile         Show per-component Metal GPU timing breakdown\n");
    printf("  test-cache      Verify multi-turn prefix checkpoints and parity\n\n");
    printf("%sGlobal flags:%s\n", c.bold(), c.reset());
    printf("  -h, --help              Show help for any command\n");
    printf("  -V, --version           Print version and exit\n");
    printf("  -o, --output <fmt>      Output format: text (default) or json\n");
    printf("      --json              Shorthand for --output json\n");
    printf("      --no-color          Disable ANSI colors (also respects NO_COLOR)\n\n");
    printf("%sShared engine flags:%s\n", c.bold(), c.reset());
    print_shared_engine_flags();
    printf("\n");
    printf("%sConfig & Env:%s\n", c.bold(), c.reset());
    printf("  Config file: %s\n", resolve_config_path().c_str());
    printf("  Env vars:    QWEN4_LORA, QWEN4_PORT, QWEN4_HOST, QWEN4_MODEL, QWEN4_MTP, QWEN4_MAX_SEQ, QWEN4_THINKING, QWEN4_KV_CACHE\n");
}

static void print_serve_help(const Ansi& c) {
    printf("%sUsage:%s qwen4 serve [flags]\n\n", c.bold(), c.reset());
    printf("Start the OpenAI-compatible server for Pi and OpenCode using your saved defaults.\n\n");
    printf("%sExamples:%s\n", c.bold(), c.reset());
    printf("  qwen4 serve\n");
    printf("  qwen4 serve --lora bugfix\n");
    printf("  qwen4 serve --lora none --port 9000 --no-think\n\n");
    printf("%sFlags:%s\n", c.bold(), c.reset());
    printf("  -l, --lora <name|path>     LoRA spec(s) with optional :scale (e.g. bugfix:0.6,multilingual)\n");
    printf("  -p, --port <N>             TCP port (default: from config, 8080)\n");
    printf("      --host <addr>          Bind address (default: 127.0.0.1)\n");
    printf("      --idle-exit <min>      Exit cleanly after N idle minutes (for launchd socket activation)\n");
    printf("  -m, --model <path>         Override model .gguf path\n");
    printf("      --context <size>       Context window, e.g. 64k, 128k, 256k, 1m (alias: --max-seq)\n");
    printf("      --mtp <0..5>           MTP speculative draft tokens (default: 3, adaptive up to 5)\n");
    printf("      --think / --no-think   Enable or disable thinking by default\n");
    printf("      --prefix-cache-slots N Multi-turn FP16 prefix checkpoints (default: 6)\n");
    printf("      --engram-cache <MB>    NVMe Engram RAM cache budget (default: 32)\n");
    printf("      --checkpoint-dir <DIR> Persist prefix checkpoints to NVMe for fast restart resume\n");
    printf("      --ckpt-spill-dir <DIR> Spill evicted checkpoint QSA KV banks to NVMe (default: ~/.cache/qwen4/spill; --no-ckpt-spill to disable)\n");
    printf("      --dflash <DIR>         Enable zero-copy DFlash2 block-diffusion speculative drafter\n");
    printf("      --eco[=auto|on|low|off] Low-power/thermal eco mode (low=25%% duty; --no-eco to disable)\n");
    print_shared_engine_flags();
    printf("\nRequest sampling fields: min_p, think_temperature, han_damp, presence_penalty, frequency_penalty\n");
}

static void print_lora_help(const Ansi& c) {
    printf("%sUsage:%s qwen4 lora <list|use|add|remove> [args]\n\n", c.bold(), c.reset());
    printf("Inspect and switch named LoRA adapters without typing file paths.\n\n");
    printf("%sExamples:%s\n", c.bold(), c.reset());
    printf("  qwen4 lora list\n");
    printf("  qwen4 lora use bugfix\n");
    printf("  qwen4 lora use none\n");
    printf("  qwen4 lora add unbound ~/models/unbound.gguf --description \"Unbound LoRA\"\n");
    printf("  qwen4 lora remove unbound\n");
}

static void print_config_help(const Ansi& c) {
    printf("%sUsage:%s qwen4 config <list|get|set|reset> [args]\n\n", c.bold(), c.reset());
    printf("View or edit saved defaults in %s.\n\n", resolve_config_path().c_str());
    printf("%sExamples:%s\n", c.bold(), c.reset());
    printf("  qwen4 config list\n");
    printf("  qwen4 config set lora harness\n");
    printf("  qwen4 config set context 256k\n");
    printf("  qwen4 config set port 8080\n");
    printf("  qwen4 config set thinking off\n");
    printf("  qwen4 config get lora\n");
    printf("  qwen4 config reset\n\n");
    printf("%sValid keys:%s\n", c.bold(), c.reset());
    printf("  lora, context (max-seq), kv-cache, eco, port, host, max-batch, mtp, thinking, prefix-cache-slots, engram-cache, model\n");
    printf("  kv-cache values: f16, q8, q4, k8v4, nvfp4 (alias: fp4), q3 (aliases: tq3, polar3)\n");
}

static void print_context_help(const Ansi& c) {
    printf("%sUsage:%s qwen4 context [size]\n\n", c.bold(), c.reset());
    printf("View or set the context window in human-readable units.\n");
    printf("Setting a new size updates qwen4 config and syncs Pi & OpenCode automatically.\n\n");
    printf("%sExamples:%s\n", c.bold(), c.reset());
    printf("  qwen4 context           Show current context and memory presets\n");
    printf("  qwen4 context 128k      Set 128K (131072 tokens, ~3.3 GB KV RAM)\n");
    printf("  qwen4 context 256k      Set 256K (262144 tokens, ~6.4 GB KV RAM)\n");
    printf("  qwen4 context 1m        Set 1M (1048576 tokens, ~25.6 GB KV RAM)\n");
}

static void print_run_help(const Ansi& c) {
    printf("%sUsage:%s qwen4 run [prompt] [flags]\n\n", c.bold(), c.reset());
    printf("%sExamples:%s\n", c.bold(), c.reset());
    printf("  qwen4 run \"Write a fast binary search in C++\"\n");
    printf("  qwen4 run -p \"Explain Raft\" --lora none --no-think -n 256\n\n");
    printf("%sFlags:%s\n", c.bold(), c.reset());
    printf("  -p, --prompt <text>        Prompt text (or pass as positional arg)\n");
    printf("  -l, --lora <name|path>     LoRA alias or .gguf path\n");
    printf("  -n, --max-tokens <N>       Max generated tokens (default: 512, verify: 24)\n");
    printf("      --temp <F>             Sampling temperature (default: 0.0 greedy)\n");
    printf("      --json-mode            Constrained RFC-8259 JSON object output (with DDTree pruning)\n");
    printf("      --min-p <F>            Minimum probability relative to the most likely token (default: 0, off)\n");
    printf("      --think-temp <F>       Temperature inside <think> (default: same as --temp)\n");
    printf("      --damp-han [F]         Han logit scale (default: 1, off; bare flag: 0.55)\n");
    printf("      --presence-penalty <F> Penalty for tokens already generated (range: [-2, 2]; default: 0)\n");
    printf("      --frequency-penalty <F> Penalty per prior occurrence of a generated token (range: [-2, 2]; default: 0)\n");
    printf("      --mtp <0..5>           MTP draft tokens (default: from config)\n");
    printf("      --think / --no-think   Enable or disable thinking block\n");
    printf("      --raw                  Skip ChatML template (raw completion)\n");
    printf("      --eco[=auto|on|low|off] Low-power/thermal eco mode (low=25%% duty; --no-eco to disable)\n");
    print_shared_engine_flags();
}

static bool parse_eco_str(const std::string& raw, EcoMode& out_mode, std::string* out_norm = nullptr) {
    std::string s = raw;
    for (char& ch : s) ch = (char)std::tolower((unsigned char)ch);
    if (s == "auto") { out_mode = EcoMode::Auto; if (out_norm) *out_norm = "auto"; return true; }
    if (s == "on" || s == "1" || s == "true" || s == "yes") { out_mode = EcoMode::On; if (out_norm) *out_norm = "on"; return true; }
    if (s == "low" || s == "ultra") { out_mode = EcoMode::Low; if (out_norm) *out_norm = "low"; return true; }
    if (s == "off" || s == "0" || s == "false" || s == "no") { out_mode = EcoMode::Off; if (out_norm) *out_norm = "off"; return true; }
    return false;
}

static bool parse_kv_cache_str(const std::string& raw, KVCacheType& out_type) {
    std::string name = normalize_kv_cache(raw);
    if (name == "f16") out_type = KVCacheType::F16;
    else if (name == "q8") out_type = KVCacheType::Q8;
    else if (name == "q4") out_type = KVCacheType::Q4;
    else if (name == "k8v4") out_type = KVCacheType::K8V4;
    else if (name == "nvfp4") out_type = KVCacheType::NVFP4;
    else if (name == "q3" || name == "tq3" || name == "polar3") out_type = KVCacheType::Q3;
    else if (name == "k3v2") out_type = KVCacheType::K3V2;
    else if (name == "q2" || name == "srft2" || name == "polar2" || name == "q2h") out_type = KVCacheType::Q2;
    else return false;
    return true;
}

static const char* kv_cache_name(KVCacheType type) {
    switch (type) {
        case KVCacheType::F16: return "f16";
        case KVCacheType::Q8: return "q8";
        case KVCacheType::Q4: return "q4";
        case KVCacheType::K8V4: return "k8v4";
        case KVCacheType::NVFP4: return "nvfp4";
        case KVCacheType::Q3: return "q3";
        case KVCacheType::K3V2: return "k3v2";
        case KVCacheType::Q2: return "q2";
    }
    return "f16";
}

static bool parse_bool_str(const std::string& v, bool& out) {
    if (v == "1" || v == "true" || v == "on" || v == "yes") { out = true; return true; }
    if (v == "0" || v == "false" || v == "off" || v == "no") { out = false; return true; }
    return false;
}

static std::string normalize_key(const std::string& k) {
    std::string out = k;
    for (char& ch : out) if (ch == '_') ch = '-';
    return out;
}

// Split "--flag=value" into flag and inline value.
static bool split_flag(const std::string& arg, std::string& flag, std::string& val, bool& has_val) {
    if (arg.size() > 2 && arg[0] == '-' && arg[1] == '-') {
        size_t eq = arg.find('=');
        if (eq != std::string::npos) {
            flag = arg.substr(0, eq);
            val = arg.substr(eq + 1);
            has_val = true;
            return true;
        }
    }
    flag = arg;
    has_val = false;
    return false;
}

} // namespace

int main(int argc, char** argv) {
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);

    // Pre-scan global flags (--no-color, --output/--json)
    bool no_color = false;
    bool json_out = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--no-color") no_color = true;
        else if (a == "--json" || a == "--output=json") json_out = true;
        else if ((a == "-o" || a == "--output") && i + 1 < argc && std::string(argv[i + 1]) == "json") json_out = true;
    }

    Ansi cout_c{should_color(STDOUT_FILENO, no_color)};
    Ansi cerr_c{should_color(STDERR_FILENO, no_color)};

    std::string install_dir = resolve_install_dir();
    ConfigSources sources;
    UserConfig cfg = load_user_config(install_dir, &sources);

    if (argc < 2) {
        print_quick_summary(cout_c, cfg, install_dir);
        return 0;
    }

    std::string cmd = argv[1];
    if (cmd == "-h" || cmd == "--help" || cmd == "help") {
        if (argc >= 3) {
            std::string sub = argv[2];
            if (sub == "serve")  { print_serve_help(cout_c); return 0; }
            if (sub == "lora" || sub == "loras") { print_lora_help(cout_c); return 0; }
            if (sub == "config") { print_config_help(cout_c); return 0; }
            if (sub == "run")    { print_run_help(cout_c); return 0; }
        }
        print_full_help(cout_c);
        return 0;
    }
    if (cmd == "-V" || cmd == "--version") {
        printf("qwen4 %s (qwen4-metal, Apple Silicon Metal, built %s)\n", kVersion, __DATE__);
        return 0;
    }

    // Check per-command --help early
    auto wants_help = [&]() -> bool {
        for (int i = 2; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "-h" || a == "--help") return true;
        }
        return false;
    };

    // =========================================================================
    // Fast metadata commands (zero GPU / model startup, <10 ms!)
    // =========================================================================
    if (cmd == "loras") {
        // Explicit friendly alias for "lora list"
        cmd = "lora";
    }

    if (cmd == "lora") {
        if (wants_help()) { print_lora_help(cout_c); return 0; }
        std::string verb = (argc >= 3 && argv[2][0] != '-') ? argv[2] : "list";

        if (verb == "list") {
            std::vector<std::string> active_paths;
            std::string active_name;
            resolve_lora_specs(cfg, install_dir, cfg.lora, active_paths, active_name, nullptr);
            auto is_active = [&](const LoRAEntry& l) {
                return std::find(active_paths.begin(), active_paths.end(), l.path) != active_paths.end();
            };

            if (json_out) {
                JsonValue root = JsonValue::make_object();
                root.set("active", JsonValue::make_string(active_name));
                JsonValue arr = JsonValue::make_array();
                for (const auto& l : cfg.loras) {
                    JsonValue o = JsonValue::make_object();
                    o.set("name", JsonValue::make_string(l.name));
                    o.set("active", JsonValue::make_bool(is_active(l)));
                    o.set("exists", JsonValue::make_bool(file_readable(l.path)));
                    o.set("size", JsonValue::make_string(format_file_size(l.path)));
                    o.set("description", JsonValue::make_string(l.description));
                    o.set("path", JsonValue::make_string(l.path));
                    arr.arr.push_back(std::move(o));
                }
                JsonValue none_o = JsonValue::make_object();
                none_o.set("name", JsonValue::make_string("none"));
                none_o.set("active", JsonValue::make_bool(active_paths.empty()));
                none_o.set("exists", JsonValue::make_bool(true));
                none_o.set("size", JsonValue::make_string("-"));
                none_o.set("description", JsonValue::make_string("Default base model — no extra tuning loaded"));
                arr.arr.push_back(std::move(none_o));
                root.set("loras", std::move(arr));
                printf("%s\n", root.dump().c_str());
                return 0;
            }
            size_t name_w = 10;
            for (const auto& l : cfg.loras) name_w = std::max(name_w, l.name.size() + 2);
            printf("%s%-*s %-8s %-9s %s%s\n", cout_c.bold(), (int)name_w, "NAME", "STATUS", "SIZE", "WHAT IT DOES", cout_c.reset());
            for (const auto& l : cfg.loras) {
                bool active = is_active(l);
                std::string st = active ? "active" : (file_readable(l.path) ? "ready" : "missing");
                const char* col = active ? cout_c.green() : (file_readable(l.path) ? cout_c.dim() : cout_c.red());
                printf("%-*s %s%-8s%s %-9s %s\n",
                       (int)name_w, l.name.c_str(), col, st.c_str(), cout_c.reset(),
                       format_file_size(l.path).c_str(), l.description.c_str());
            }
            bool none_active = active_paths.empty();
            printf("%-*s %s%-8s%s %-9s %s\n",
                   (int)name_w, "none", none_active ? cout_c.green() : cout_c.dim(),
                   none_active ? "active" : "ready", cout_c.reset(),
                   "-", "Default base model — no extra tuning loaded");
            printf("\n%sSwitch default:%s qwen4 lora use bugfix,multilingual   %sOne-off:%s qwen4 serve --lora <name>\n",
                   cout_c.dim(), cout_c.reset(), cout_c.dim(), cout_c.reset());
            return 0;
        }

        if (verb == "use") {
            if (argc < 4) {
                print_error(cerr_c, "CLI-001", "Missing LoRA name.", "Run 'qwen4 lora use bugfix', 'qwen4 lora use bugfix,multilingual', or 'qwen4 lora use none'.");
                return 2;
            }
            std::string target = argv[3];
            std::vector<std::string> resolved_paths;
            std::string display_name, err;
            if (!resolve_lora_specs(cfg, install_dir, target, resolved_paths, display_name, &err)) {
                print_error(cerr_c, "LORA-001", err);
                return 1;
            }
            cfg.lora = display_name;
            if (!save_user_config(cfg, &err)) {
                print_error(cerr_c, "CFG-001", err);
                return 1;
            }
            printf("%sDefault LoRA set to '%s'%s", cout_c.green(), display_name.c_str(), cout_c.reset());
            if (resolved_paths.size() == 1) printf(" (%s)", format_file_size(resolved_paths[0]).c_str());
            else if (resolved_paths.size() > 1) printf(" (%zu stacked adapters)", resolved_paths.size());
            printf(".\nNext: run %sqwen4 serve%s to start with this adapter.\n", cout_c.cyan(), cout_c.reset());
            return 0;
        }

        if (verb == "add") {
            if (argc < 5) {
                print_error(cerr_c, "CLI-001", "Expected: qwen4 lora add <name> <path.gguf> [--description \"...\"]");
                return 2;
            }
            std::string name = argv[3];
            std::string path = argv[4];
            std::string desc;
            for (int i = 5; i < argc; ++i) {
                std::string f, v; bool hv = false;
                split_flag(argv[i], f, v, hv);
                if (f == "--description" || f == "-d") {
                    desc = hv ? v : (i + 1 < argc ? argv[++i] : "");
                }
            }
            if (name == "none" || name == "off") {
                print_error(cerr_c, "LORA-002", "The name '" + name + "' is reserved.");
                return 2;
            }
            if (!file_readable(path)) {
                print_error(cerr_c, "LORA-001", "LoRA file not found or unreadable: " + path);
                return 1;
            }
            char absbuf[PATH_MAX];
            if (realpath(path.c_str(), absbuf)) path = absbuf;
            bool updated = false;
            for (auto& l : cfg.loras) {
                if (l.name == name) { l.path = path; l.description = desc; l.builtin = false; updated = true; break; }
            }
            if (!updated) cfg.loras.push_back({name, path, desc.empty() ? "Custom GGUF LoRA" : desc, false});
            std::string err;
            if (!save_user_config(cfg, &err)) {
                print_error(cerr_c, "CFG-001", err);
                return 1;
            }
            printf("%sRegistered LoRA '%s'%s -> %s (%s)\n",
                   cout_c.green(), name.c_str(), cout_c.reset(), path.c_str(), format_file_size(path).c_str());
            printf("Next: run %sqwen4 lora use %s%s to make it the default.\n", cout_c.cyan(), name.c_str(), cout_c.reset());
            return 0;
        }

        if (verb == "remove") {
            if (argc < 4) {
                print_error(cerr_c, "CLI-001", "Expected: qwen4 lora remove <name>");
                return 2;
            }
            std::string name = argv[3];
            auto it = std::find_if(cfg.loras.begin(), cfg.loras.end(), [&](const LoRAEntry& l) { return l.name == name; });
            if (it == cfg.loras.end()) {
                print_error(cerr_c, "LORA-001", "No LoRA named '" + name + "' found.", "Run 'qwen4 lora list' to see registered names.");
                return 1;
            }
            if (it->builtin) {
                print_error(cerr_c, "LORA-002", "'" + name + "' is a built-in LoRA alias and cannot be removed.", "Use 'qwen4 lora use none' to disable it.");
                return 2;
            }
            cfg.loras.erase(it);
            if (cfg.lora == name) cfg.lora = "none";
            std::string err;
            if (!save_user_config(cfg, &err)) { print_error(cerr_c, "CFG-001", err); return 1; }
            printf("Removed LoRA '%s'.\n", name.c_str());
            return 0;
        }

        print_error(cerr_c, "CLI-001", "Unknown lora subcommand '" + verb + "'.", "Valid subcommands: list, use, add, remove.");
        return 2;
    }

    if (cmd == "context" || cmd == "ctx") {
        if (wants_help()) { print_context_help(cout_c); return 0; }
        std::string arg = (argc >= 3 && argv[2][0] != '-') ? argv[2] : "";
        if (arg.empty() || arg == "list" || arg == "show") {
            if (json_out) {
                JsonValue root = JsonValue::make_object();
                root.set("context", JsonValue::make_string(format_context_size(cfg.max_seq)));
                root.set("tokens", JsonValue::make_number((double)cfg.max_seq));
                root.set("kv_cache", JsonValue::make_string(cfg.kv_cache));
                root.set("kv_ram_gb", JsonValue::make_number(estimate_context_ram_gb(cfg.max_seq, cfg.kv_cache)));
                root.set("source", JsonValue::make_string(sources.max_seq));
                printf("%s\n", root.dump().c_str());
                return 0;
            }
            printf("Active context: %s%s%s (%u tokens, kv=%s, ~%.1f GB KV RAM)\n\n",
                   cout_c.cyan(), format_context_size(cfg.max_seq).c_str(), cout_c.reset(),
                   cfg.max_seq, cfg.kv_cache.c_str(), estimate_context_ram_gb(cfg.max_seq, cfg.kv_cache));
            printf("%s%-8s %-10s %-10s %-10s %s%s\n",
                   cout_c.bold(), "SIZE", "STATUS", "TOKENS", "KV RAM", "NOTES", cout_c.reset());
            struct Preset { uint32_t tok; const char* note; };
            const Preset presets[] = {
                {   32768, "Minimal RAM (tight with full Pi skills/tools)" },
                {   65536, "Light coding sessions" },
                {  131072, "Balanced everyday coding" },
                {  262144, "Long multi-turn agent sessions" },
                {  524288, "Very large repositories" },
                { 1048576, "Model maximum" },
            };
            for (const auto& p : presets) {
                bool act = (cfg.max_seq == p.tok);
                const char* st = act ? "active" : "preset";
                const char* stc = act ? cout_c.green() : cout_c.dim();
                char ram[32];
                snprintf(ram, sizeof(ram), "~%.1f GB", estimate_context_ram_gb(p.tok, cfg.kv_cache));
                printf("%-8s %s%-10s%s %-10u %-10s %s\n",
                       format_context_size(p.tok).c_str(), stc, st, cout_c.reset(),
                       p.tok, ram, p.note);
            }
            printf("\n%sSwitch default:%s qwen4 context 128k    %sOne-off:%s qwen4 serve --context 128k\n",
                   cout_c.dim(), cout_c.reset(), cout_c.dim(), cout_c.reset());
            return 0;
        }
        uint32_t tokens = 0;
        std::string err;
        if (!parse_context_size(arg, tokens, &err)) {
            print_error(cerr_c, "CFG-002", err);
            return 2;
        }
        cfg.max_seq = tokens;
        if (!save_user_config(cfg, &err)) { print_error(cerr_c, "CFG-001", err); return 1; }
        auto synced = sync_agent_context_configs(tokens);
        if (json_out) {
            JsonValue root = JsonValue::make_object();
            root.set("context", JsonValue::make_string(format_context_size(tokens)));
            root.set("tokens", JsonValue::make_number((double)tokens));
            root.set("kv_ram_gb", JsonValue::make_number(estimate_context_ram_gb(tokens, cfg.kv_cache)));
            JsonValue sarr = JsonValue::make_array();
            for (const auto& sp : synced) sarr.arr.push_back(JsonValue::make_string(sp));
            root.set("synced", std::move(sarr));
            printf("%s\n", root.dump().c_str());
            return 0;
        }
        printf("%sContext set to %s%s (%u tokens, kv=%s, ~%.1f GB KV RAM)\n",
               cout_c.green(), format_context_size(tokens).c_str(), cout_c.reset(),
               tokens, cfg.kv_cache.c_str(), estimate_context_ram_gb(tokens, cfg.kv_cache));
        printf("  Updated: %s\n", resolve_config_path().c_str());
        for (const auto& sp : synced) printf("  Synced:  %s\n", sp.c_str());
        std::string hb;
        if (probe_server_health(cfg.host, cfg.port, hb)) {
            printf("\n%sNote:%s server is currently running; restart %sqwen4 serve%s to apply.\n",
                   cout_c.yellow(), cout_c.reset(), cout_c.cyan(), cout_c.reset());
        }
        return 0;
    }

    if (cmd == "config") {
        if (wants_help()) { print_config_help(cout_c); return 0; }
        std::string verb = (argc >= 3 && argv[2][0] != '-') ? argv[2] : "list";
        std::string resolved_model = resolve_model_path(cfg, install_dir);

        if (verb == "list") {
            if (json_out) {
                JsonValue root = JsonValue::make_object();
                root.set("config_path", JsonValue::make_string(resolve_config_path()));
                root.set("lora", JsonValue::make_string(cfg.lora));
                root.set("host", JsonValue::make_string(cfg.host));
                root.set("port", JsonValue::make_number((double)cfg.port));
                root.set("max_seq", JsonValue::make_number((double)cfg.max_seq));
                root.set("max_batch", JsonValue::make_number((double)cfg.max_batch));
                root.set("mtp", JsonValue::make_number((double)cfg.mtp));
                root.set("thinking", JsonValue::make_bool(cfg.thinking));
                root.set("prefix_cache_slots", JsonValue::make_number((double)cfg.prefix_cache_slots));
                root.set("engram_cache_mb", JsonValue::make_number((double)cfg.engram_cache_mb));
                root.set("kv_cache", JsonValue::make_string(cfg.kv_cache));
                root.set("eco", JsonValue::make_string(cfg.eco));
                root.set("model", JsonValue::make_string(resolved_model));
                printf("%s\n", root.dump().c_str());
                return 0;
            }
            printf("%sConfig file:%s %s\n\n", cout_c.bold(), cout_c.reset(), resolve_config_path().c_str());
            printf("%s%-20s %-10s %s%s\n", cout_c.bold(), "KEY", "SOURCE", "VALUE", cout_c.reset());
            auto row = [&](const char* k, const std::string& src, const std::string& val) {
                printf("%-20s %s%-10s%s %s\n", k, cout_c.dim(), src.c_str(), cout_c.reset(), val.c_str());
            };
            row("lora",               sources.lora,               cfg.lora);
            row("context",            sources.max_seq,            format_context_size(cfg.max_seq) + " (" + std::to_string(cfg.max_seq) + ")");
            row("host",               sources.host,               cfg.host);
            row("port",               sources.port,               std::to_string(cfg.port));
            row("max-batch",          sources.max_batch,          std::to_string(cfg.max_batch));
            row("mtp",                sources.mtp,                std::to_string(cfg.mtp));
            row("thinking",           sources.thinking,           cfg.thinking ? "on" : "off");
            row("prefix-cache-slots", sources.prefix_cache_slots, std::to_string(cfg.prefix_cache_slots));
            row("engram-cache",       sources.engram_cache_mb,    std::to_string(cfg.engram_cache_mb) + " MB");
            row("kv-cache",           sources.kv_cache,           cfg.kv_cache);
            row("eco",                sources.eco,                cfg.eco);
            row("model",              sources.model,              resolved_model);
            return 0;
        }

        if (verb == "get") {
            if (argc < 4) { print_error(cerr_c, "CLI-001", "Expected: qwen4 config get <key>"); return 2; }
            std::string k = normalize_key(argv[3]);
            if (k == "lora")               printf("%s\n", cfg.lora.c_str());
            else if (k == "host")          printf("%s\n", cfg.host.c_str());
            else if (k == "port")          printf("%d\n", cfg.port);
            else if (k == "max-seq" || k == "context" || k == "ctx") printf("%s (%u)\n", format_context_size(cfg.max_seq).c_str(), cfg.max_seq);
            else if (k == "max-batch")     printf("%u\n", cfg.max_batch);
            else if (k == "mtp")           printf("%d\n", cfg.mtp);
            else if (k == "thinking")      printf("%s\n", cfg.thinking ? "on" : "off");
            else if (k == "prefix-cache-slots") printf("%u\n", cfg.prefix_cache_slots);
            else if (k == "engram-cache")  printf("%zu\n", cfg.engram_cache_mb);
            else if (k == "kv-cache")      printf("%s\n", cfg.kv_cache.c_str());
            else if (k == "eco")           printf("%s\n", cfg.eco.c_str());
            else if (k == "model")         printf("%s\n", resolved_model.c_str());
            else {
                print_error(cerr_c, "CFG-002", "Unknown config key '" + k + "'.", "Run 'qwen4 config --help' to see valid keys.");
                return 2;
            }
            return 0;
        }

        if (verb == "set") {
            if (argc < 5) { print_error(cerr_c, "CLI-001", "Expected: qwen4 config set <key> <value>"); return 2; }
            std::string k = normalize_key(argv[3]);
            std::string v = argv[4];
            if (k == "lora") {
                std::vector<std::string> rps;
                std::string dn, err;
                if (!resolve_lora_specs(cfg, install_dir, v, rps, dn, &err)) { print_error(cerr_c, "LORA-001", err); return 1; }
                cfg.lora = dn;
                v = dn;
            } else if (k == "host") {
                cfg.host = v;
            } else if (k == "port") {
                int p = std::atoi(v.c_str());
                if (p < 1 || p > 65535) { print_error(cerr_c, "CFG-002", "Port must be between 1 and 65535."); return 2; }
                cfg.port = p;
            } else if (k == "max-seq" || k == "context" || k == "ctx") {
                uint32_t ms = 0;
                std::string perr;
                if (!parse_context_size(v, ms, &perr)) { print_error(cerr_c, "CFG-002", perr); return 2; }
                cfg.max_seq = ms;
                v = format_context_size(ms) + " (" + std::to_string(ms) + ")";
                sync_agent_context_configs(ms);
            } else if (k == "max-batch") {
                uint32_t mb = (uint32_t)std::strtoul(v.c_str(), nullptr, 10);
                if (mb < 1 || mb > 512) { print_error(cerr_c, "CFG-002", "max-batch must be between 1 and 512."); return 2; }
                cfg.max_batch = mb;
            } else if (k == "mtp") {
                int m = std::atoi(v.c_str());
                if (m < 0 || m > 5) { print_error(cerr_c, "CFG-002", "mtp must be between 0 and 5."); return 2; }
                cfg.mtp = m;
            } else if (k == "thinking") {
                bool b = true;
                if (!parse_bool_str(v, b)) { print_error(cerr_c, "CFG-002", "thinking must be on/off or true/false."); return 2; }
                cfg.thinking = b;
            } else if (k == "prefix-cache-slots") {
                cfg.prefix_cache_slots = (uint32_t)std::strtoul(v.c_str(), nullptr, 10);
            } else if (k == "engram-cache") {
                cfg.engram_cache_mb = std::stoull(v);
            } else if (k == "kv-cache") {
                std::string name = normalize_kv_cache(v);
                if (name.empty()) {
                    print_error(cerr_c, "CFG-002", "kv-cache must be f16, q8, q4, k8v4, nvfp4 (fp4), or q3 (tq3).");
                    return 2;
                }
                cfg.kv_cache = name;
                v = name;
            } else if (k == "eco") {
                EcoMode em = EcoMode::Auto;
                std::string norm;
                if (!parse_eco_str(v, em, &norm)) { print_error(cerr_c, "CFG-002", "eco must be auto, on, low, or off."); return 2; }
                cfg.eco = norm;
                v = norm;
            } else if (k == "model") {
                if (!file_readable(v)) { print_error(cerr_c, "MDL-001", "Model file not found: " + v); return 1; }
                cfg.model_path = v;
            } else {
                std::string hint = suggest_closest(k, {"lora","context","kv-cache","eco","host","port","max-seq","max-batch","mtp","thinking","prefix-cache-slots","engram-cache","model"});
                print_error(cerr_c, "CFG-002", "Unknown config key '" + k + "'." + (hint.empty() ? "" : " Did you mean '" + hint + "'?"));
                return 2;
            }
            std::string err;
            if (!save_user_config(cfg, &err)) { print_error(cerr_c, "CFG-001", err); return 1; }
            printf("%sSaved%s %s = %s (%s)\n", cout_c.green(), cout_c.reset(), k.c_str(), v.c_str(), resolve_config_path().c_str());
            return 0;
        }

        if (verb == "reset") {
            std::string err;
            if (!reset_user_config(&err)) { print_error(cerr_c, "CFG-001", err); return 1; }
            printf("Reset config to built-in defaults.\n");
            return 0;
        }

        print_error(cerr_c, "CLI-001", "Unknown config subcommand '" + verb + "'.", "Valid subcommands: list, get, set, reset.");
        return 2;
    }

    if (cmd == "schema") {
        JsonValue root = JsonValue::make_object();
        root.set("name", JsonValue::make_string("qwen4"));
        root.set("version", JsonValue::make_string(kVersion));
        JsonValue exits = JsonValue::make_object();
        exits.set("0", JsonValue::make_string("success"));
        exits.set("1", JsonValue::make_string("runtime error"));
        exits.set("2", JsonValue::make_string("usage / CLI argument error"));
        root.set("exit_codes", std::move(exits));
        JsonValue cmds = JsonValue::make_array();
        for (const char* c : {"serve", "daemon", "run", "bench", "verify", "profile", "test-cache",
                              "calibrate-steer", "context", "lora", "config", "status", "schema"}) {
            cmds.arr.push_back(JsonValue::make_string(c));
        }
        root.set("commands", std::move(cmds));
        JsonValue kvs = JsonValue::make_array();
        for (const char* k : {"f16", "q8", "k8v4", "q4", "nvfp4", "q3", "k3v2", "q2"}) kvs.arr.push_back(JsonValue::make_string(k));
        root.set("kv_caches", std::move(kvs));
        JsonValue eps = JsonValue::make_array();
        for (const char* e : {"GET /health", "GET /v1/models", "POST /v1/chat/completions",
                              "POST /v1/responses", "POST /v1/messages", "POST /v1/messages/count_tokens",
                              "POST /tokenize", "POST /detokenize"}) {
            eps.arr.push_back(JsonValue::make_string(e));
        }
        root.set("endpoints", std::move(eps));
        JsonValue flags = JsonValue::make_array();
        for (const char* f : {"-m/--model", "--kv-cache", "--max-seq", "--mtp", "--dflash", "--no-dflash",
                              "--lora", "--eco", "--no-eco", "--prefix-cache-slots", "--checkpoint-dir", "--ckpt-spill-dir",
                              "--temp", "--top-p", "--min-p", "--think-temp", "--damp-han",
                              "--presence-penalty", "--frequency-penalty", "--think-loop-guard",
                              "--host", "--port", "--idle-exit", "--json", "--no-color"}) {
            flags.arr.push_back(JsonValue::make_string(f));
        }
        root.set("flags", std::move(flags));
        printf("%s\n", root.dump().c_str());
        return 0;
    }

    if (cmd == "warm") {
        std::string host = cfg.host;
        int port = cfg.port;
        std::vector<std::string> files;
        for (int i = 2; i < argc; ++i) {
            std::string f, v;
            bool hv = false;
            split_flag(argv[i], f, v, hv);
            auto need = [&]() -> std::string { return hv ? v : ((i + 1 < argc) ? argv[++i] : ""); };
            if (f == "--host") host = need();
            else if (f == "--port" || f == "-p") port = std::atoi(need().c_str());
            else if (!f.empty() && f[0] != '-') files.push_back(argv[i]);
        }
        if (files.empty()) {
            print_error(cerr_c, "CLI-001", "Usage: qwen4 warm [--host H] [--port P] <file1> [file2 ...]");
            return 2;
        }
        std::string combined;
        for (const auto& fp : files) {
            std::ifstream ifs(fp, std::ios::binary);
            if (!ifs) {
                print_error(cerr_c, "IO-001", "Cannot read file: " + fp);
                return 1;
            }
            std::ostringstream ss;
            ss << "// File: " << fp << "\n" << ifs.rdbuf() << "\n";
            combined += ss.str();
        }
        JsonValue payload = JsonValue::make_object();
        JsonValue msgs = JsonValue::make_array();
        JsonValue m = JsonValue::make_object();
        m.set("role", JsonValue::make_string("user"));
        m.set("content", JsonValue::make_string(combined));
        msgs.arr.push_back(std::move(m));
        payload.set("messages", std::move(msgs));
        payload.set("partial", JsonValue::make_bool(true));
        std::string body_str = payload.dump();
        int fd = socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) { print_error(cerr_c, "NET-001", "socket() failed"); return 1; }
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1 ||
            connect(fd, (sockaddr*)&addr, sizeof(addr)) != 0) {
            close(fd);
            print_error(cerr_c, "NET-002", "Cannot connect to http://" + host + ":" + std::to_string(port) + " — start qwen4 serve first.");
            return 1;
        }
        std::string req = "POST /v1/warm HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: "
                        + std::to_string(body_str.size()) + "\r\nConnection: close\r\n\r\n" + body_str;
        size_t sent = 0;
        while (sent < req.size()) {
            ssize_t n = send(fd, req.data() + sent, req.size() - sent, 0);
            if (n <= 0) break;
            sent += (size_t)n;
        }
        std::string resp;
        char rbuf[4096];
        ssize_t rn;
        while ((rn = recv(fd, rbuf, sizeof(rbuf), 0)) > 0) resp.append(rbuf, (size_t)rn);
        close(fd);
        size_t hdr_end = resp.find("\r\n\r\n");
        std::string rbody = (hdr_end != std::string::npos) ? resp.substr(hdr_end + 4) : resp;
        if (json_out) {
            printf("%s\n", rbody.c_str());
        } else {
            JsonValue j;
            if (JsonValue::parse(rbody, j) && j.is_object() && j.find("tokens")) {
                printf("Warmed %.0f tok (cached %.0f) in %.0f ms (%.1f tok/s, stitch=%s) from %zu file(s)\n",
                       j.find("tokens")->num, j.find("cached_tokens")->num,
                       j.find("prefill_ms")->num, j.find("tok_per_sec")->num,
                       (j.find("stitch_cache") && j.find("stitch_cache")->b) ? "on" : "off",
                       files.size());
            } else {
                printf("%s\n", rbody.c_str());
            }
        }
        return 0;
    }

    if (cmd == "status") {
        std::string health_body;
        bool running = probe_server_health(cfg.host, cfg.port, health_body);
        std::vector<std::string> lora_paths;
        std::string lora_name;
        resolve_lora_specs(cfg, install_dir, cfg.lora, lora_paths, lora_name, nullptr);
        std::string model_path = resolve_model_path(cfg, install_dir);

        if (json_out) {
            JsonValue root = JsonValue::make_object();
            root.set("running", JsonValue::make_bool(running));
            root.set("url", JsonValue::make_string("http://" + cfg.host + ":" + std::to_string(cfg.port) + "/v1"));
            root.set("lora", JsonValue::make_string(lora_name));
            root.set("model", JsonValue::make_string(model_path));
            root.set("max_seq", JsonValue::make_number((double)cfg.max_seq));
            root.set("mtp", JsonValue::make_number((double)cfg.mtp));
            root.set("thinking", JsonValue::make_bool(cfg.thinking));
            printf("%s\n", root.dump().c_str());
            return 0;
        }
        printf("Server:   %s%s%s (http://%s:%d/v1)\n",
               running ? cout_c.green() : cout_c.yellow(),
               running ? "running" : "stopped", cout_c.reset(),
               cfg.host.c_str(), cfg.port);
        std::string lora_sz;
        if (lora_paths.size() == 1) lora_sz = " (" + format_file_size(lora_paths[0]) + ")";
        else if (lora_paths.size() > 1) lora_sz = " (" + std::to_string(lora_paths.size()) + " stacked)";
        printf("LoRA:     %s%s%s%s\n", cout_c.cyan(), lora_name.c_str(), cout_c.reset(), lora_sz.c_str());
        printf("Model:    %s (%s)\n", model_path.c_str(), format_file_size(model_path).c_str());
        printf("Defaults: context=%s (%u)  kv=%s  mtp=%d  thinking=%s  checkpoints=%u\n",
               format_context_size(cfg.max_seq).c_str(), cfg.max_seq, cfg.kv_cache.c_str(), cfg.mtp, cfg.thinking ? "on" : "off", cfg.prefix_cache_slots);
        if (!running) {
            printf("\nNext: run %sqwen4 serve%s to start the local server.\n", cout_c.cyan(), cout_c.reset());
        }
        return 0;
    }

    if (cmd == "daemon") {
        std::string verb = (argc >= 3 && argv[2][0] != '-') ? argv[2] : "status";
        int idle_min = 15;
        std::string host = cfg.host;
        int port = cfg.port;
        for (int i = 2; i < argc; ++i) {
            std::string f, v;
            bool hv = false;
            split_flag(argv[i], f, v, hv);
            auto need = [&]() -> std::string {
                if (hv) return v;
                return (i + 1 < argc) ? argv[++i] : "";
            };
            if (f == "--idle-exit") idle_min = std::max(0, std::atoi(need().c_str()));
            else if (f == "--port" || f == "-p") port = std::atoi(need().c_str());
            else if (f == "--host") host = need();
        }
        const char* home = std::getenv("HOME");
        std::string home_s = home ? home : ".";
        std::string label = "com.qwen4-metal.server";
        std::string plist_dir = home_s + "/Library/LaunchAgents";
        std::string plist_path = plist_dir + "/" + label + ".plist";
        std::string bin_path = install_dir + "/qwen4-metal";
        std::string log_path = "/tmp/qwen4-metal.log";

        auto xml_esc = [](const std::string& s) {
            std::string out;
            for (char c : s) {
                if (c == '&') out += "&amp;";
                else if (c == '<') out += "&lt;";
                else if (c == '>') out += "&gt;";
                else out.push_back(c);
            }
            return out;
        };
        auto build_plist = [&]() -> std::string {
            std::ostringstream os;
            os << "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n"
               << "<!DOCTYPE plist PUBLIC \"-//Apple//DTD PLIST 1.0//EN\" \"http://www.apple.com/DTDs/PropertyList-1.0.dtd\">\n"
               << "<plist version=\"1.0\">\n<dict>\n"
               << "  <key>Label</key>\n  <string>" << label << "</string>\n"
               << "  <key>ProgramArguments</key>\n  <array>\n"
               << "    <string>" << xml_esc(bin_path) << "</string>\n"
               << "    <string>serve</string>\n"
               << "    <string>--host</string>\n    <string>" << xml_esc(host) << "</string>\n"
               << "    <string>--port</string>\n    <string>" << port << "</string>\n";
            if (idle_min > 0) {
                os << "    <string>--idle-exit</string>\n    <string>" << idle_min << "</string>\n";
            }
            os << "  </array>\n"
               << "  <key>Sockets</key>\n  <dict>\n"
               << "    <key>Listeners</key>\n    <dict>\n"
               << "      <key>SockNodeName</key>\n      <string>" << xml_esc(host) << "</string>\n"
               << "      <key>SockServiceName</key>\n      <string>" << port << "</string>\n"
               << "      <key>SockType</key>\n      <string>stream</string>\n"
               << "    </dict>\n"
               << "  </dict>\n"
               << "  <key>StandardOutPath</key>\n  <string>" << log_path << "</string>\n"
               << "  <key>StandardErrorPath</key>\n  <string>" << log_path << "</string>\n"
               << "  <key>ProcessType</key>\n  <string>Interactive</string>\n"
               << "</dict>\n</plist>\n";
            return os.str();
        };

        if (wants_help()) {
            printf("%sUsage:%s qwen4 daemon <status|install|uninstall|plist> [--idle-exit <min>] [--port <N>] [--host <addr>]\n\n",
                   cout_c.bold(), cout_c.reset());
            printf("Manage macOS launchd socket activation (starts on first HTTP request, exits when idle to free GPU memory).\n");
            return 0;
        }
        if (verb == "plist") {
            printf("%s", build_plist().c_str());
            return 0;
        }
        if (verb == "status") {
            bool exists = file_readable(plist_path);
            std::string health_body;
            bool running = probe_server_health(host, port, health_body);
            if (json_out) {
                JsonValue r = JsonValue::make_object();
                r.set("label", JsonValue::make_string(label));
                r.set("plist", JsonValue::make_string(plist_path));
                r.set("installed", JsonValue::make_bool(exists));
                r.set("running", JsonValue::make_bool(running));
                printf("%s\n", r.dump().c_str());
                return 0;
            }
            printf("Daemon:   %s\n", label.c_str());
            printf("Plist:    %s (%s)\n", plist_path.c_str(), exists ? "installed" : "not installed");
            printf("Server:   %s (http://%s:%d/v1)\n", running ? "running" : "idle/stopped", host.c_str(), port);
            return 0;
        }
        if (verb == "install") {
            std::string mk = "mkdir -p \"" + plist_dir + "\"";
            (void)std::system(mk.c_str());
            std::ofstream out(plist_path);
            if (!out) {
                print_error(cerr_c, "SYS-001", "Could not write LaunchAgent plist: " + plist_path);
                return 1;
            }
            out << build_plist();
            out.close();
            std::string uid = std::to_string((unsigned long)getuid());
            std::string bootout = "launchctl bootout gui/" + uid + "/" + label + " >/dev/null 2>&1";
            (void)std::system(bootout.c_str());
            std::string bootstrap = "launchctl bootstrap gui/" + uid + " \"" + plist_path + "\"";
            int rc = std::system(bootstrap.c_str());
            if (rc != 0) {
                print_error(cerr_c, "SYS-002", "launchctl bootstrap failed for " + plist_path);
                return 1;
            }
            printf("Installed launchd socket-activated daemon: %s (http://%s:%d, idle-exit=%d min)\n",
                   plist_path.c_str(), host.c_str(), port, idle_min);
            return 0;
        }
        if (verb == "uninstall") {
            std::string uid = std::to_string((unsigned long)getuid());
            std::string bootout = "launchctl bootout gui/" + uid + "/" + label + " >/dev/null 2>&1";
            (void)std::system(bootout.c_str());
            unlink(plist_path.c_str());
            printf("Removed launchd daemon: %s\n", plist_path.c_str());
            return 0;
        }
        print_error(cerr_c, "CLI-001", "Unknown daemon subcommand '" + verb + "'. Expected: status, install, uninstall, or plist.");
        return 2;
    }

    // =========================================================================
    // Engine commands: serve, run, bench, verify, profile, test-cache
    // =========================================================================
    const std::vector<std::string> engine_cmds = {"serve", "run", "bench", "verify", "profile", "test-cache", "calibrate-steer"};
    if (std::find(engine_cmds.begin(), engine_cmds.end(), cmd) == engine_cmds.end()) {
        std::vector<std::string> all_cmds = {"serve", "daemon", "context", "ctx", "lora", "loras", "config", "status", "schema", "run", "bench", "verify", "profile", "test-cache", "calibrate-steer"};
        std::string hint = suggest_closest(cmd, all_cmds);
        print_error(cerr_c, "CLI-001", "Unknown command '" + cmd + "'." + (hint.empty() ? "" : " Did you mean '" + hint + "'?"),
                    "Run 'qwen4 --help' to see available commands.");
        return 2;
    }

    if (wants_help()) {
        if (cmd == "serve") print_serve_help(cout_c);
        else if (cmd == "run") print_run_help(cout_c);
        else print_full_help(cout_c);
        return 0;
    }

    EngineConfig ecfg;
    ecfg.model_path = resolve_model_path(cfg, install_dir);
    ecfg.kernels_path = resolve_kernels_path(install_dir);
    ecfg.max_seq = cfg.max_seq;
    ecfg.max_batch = cfg.max_batch;
    ecfg.engram_cache_mb = cfg.engram_cache_mb;
    ecfg.max_checkpoints = cfg.prefix_cache_slots;
    ecfg.checkpoint_dir = cfg.checkpoint_dir;
    ecfg.dflash_dir = cfg.dflash_dir;
    parse_kv_cache_str(cfg.kv_cache, ecfg.kv_cache);
    parse_eco_str(cfg.eco, ecfg.eco);

    SamplingParams sp;
    sp.max_tokens = cmd == "verify" ? 24 : 512;
    sp.mtp_draft = cfg.mtp;

    ServerConfig scfg;
    scfg.host = cfg.host;
    scfg.port = cfg.port;
    if (const char* env_idle = std::getenv("QWEN4_IDLE_EXIT"); env_idle && env_idle[0]) {
        double mins = std::strtod(env_idle, nullptr);
        if (std::isfinite(mins) && mins > 0.0) scfg.idle_exit_seconds = std::max(1, (int)std::llround(mins * 60.0));
    }

    std::string lora_spec = (cmd == "bench" || cmd == "verify" || cmd == "profile" || cmd == "test-cache" || cmd == "calibrate-steer")
        ? "none" : cfg.lora;
    std::string prompt;
    std::string raw_ids;
    bool chat_mode = (cmd == "run");
    bool enable_thinking = cfg.thinking;
    int bench_pp = 512;
    int bench_tg = 128;

    bool explicit_think_guard = false;
    bool explicit_think_reserve = false;
    bool explicit_ckpt_spill = false;
    for (int i = 2; i < argc; ++i) {
        std::string f, v;
        bool hv = false;
        split_flag(argv[i], f, v, hv);
        auto need = [&]() -> std::string {
            if (hv) return v;
            if (i + 1 >= argc) {
                print_error(cerr_c, "CLI-001", "Missing value for flag " + f);
                std::exit(2);
            }
            return argv[++i];
        };
        auto need_uint32 = [&]() -> uint32_t {
            std::string value = need();
            uint32_t number = 0;
            const char* end = value.data() + value.size();
            auto result = std::from_chars(value.data(), end, number);
            if (result.ec != std::errc{} || result.ptr != end) {
                print_error(cerr_c, "CLI-001", "Invalid value for " + f + ": '" + value + "'. Expected an integer from 0 to 4294967295.");
                std::exit(2);
            }
            return number;
        };
        auto need_sampling_float = [&](double min, double max, bool allow_zero, const char* range) -> float {
            std::string value = need();
            char* end = nullptr;
            double number = std::strtod(value.c_str(), &end);
            if (end == value.c_str() || *end != '\0' || !(number >= min && number <= max) ||
                (!allow_zero && static_cast<float>(number) == 0)) {
                print_error(cerr_c, "CLI-001", "Invalid value for " + f + ": '" + value + "'. Expected " + range + ".");
                std::exit(2);
            }
            return static_cast<float>(number);
        };

        if (f == "-m" || f == "--model") ecfg.model_path = need();
        else if (f == "--engram") ecfg.engram_path = need();
        else if (f == "-l" || f == "--lora") lora_spec = need();
        else if (f == "--kernels") ecfg.kernels_path = need();
        else if (f == "--max-seq" || f == "--context" || f == "--ctx") {
            std::string raw_ctx = need();
            std::string perr;
            if (!parse_context_size(raw_ctx, ecfg.max_seq, &perr)) {
                print_error(cerr_c, "CLI-001", perr);
                return 2;
            }
        }
        else if (f == "--max-batch") ecfg.max_batch = (uint32_t)std::stoul(need());
        else if (f == "--prefix-cache-slots") ecfg.max_checkpoints = (uint32_t)std::stoul(need());
        else if (f == "--checkpoint-dir") ecfg.checkpoint_dir = need();
        else if (f == "--ckpt-spill-dir") { ecfg.ckpt_spill_dir = need(); explicit_ckpt_spill = true; }
        else if (f == "--no-ckpt-spill") { ecfg.ckpt_spill_dir = "none"; explicit_ckpt_spill = true; }
        else if (f == "--dflash") ecfg.dflash_dir = need();
        else if (f == "--no-dflash") ecfg.dflash_dir.clear();
        else if (f == "--engram-cache") ecfg.engram_cache_mb = std::stoull(need());
        else if (f == "--kv-cache") {
            std::string raw_kv = need();
            if (!parse_kv_cache_str(raw_kv, ecfg.kv_cache)) {
                print_error(cerr_c, "CLI-001", "Invalid --kv-cache '" + raw_kv + "'. Expected: f16, q8, q4, k8v4, nvfp4, q3, k3v2, or q2.");
                return 2;
            }
        }
        else if (f == "--prompt" || (f == "-p" && cmd != "serve")) prompt = need();
        else if (f == "--port" || (f == "-p" && cmd == "serve")) scfg.port = std::stoi(need());
        else if (f == "--host") scfg.host = need();
        else if (f == "--idle-exit") {
            float mins = need_sampling_float(0, 10080, true, "a number of minutes in [0, 10080]");
            scfg.idle_exit_seconds = (mins > 0.0f) ? std::max(1, (int)std::llround((double)mins * 60.0)) : 0;
        }
        else if (f == "--raw-ids") raw_ids = need();
        else if (f == "-n" || f == "--max-tokens") sp.max_tokens = std::stoi(need());
        else if (f == "--mtp") sp.mtp_draft = std::stoi(need());
        else if (f == "--temp") sp.temp = std::stof(need());
        else if (f == "--min-p") sp.min_p = need_sampling_float(0, 1, true, "a number in [0, 1]");
        else if (f == "--presence-penalty") sp.presence_penalty = need_sampling_float(-2, 2, true, "a number in [-2, 2]");
        else if (f == "--frequency-penalty") sp.frequency_penalty = need_sampling_float(-2, 2, true, "a number in [-2, 2]");
        else if (f == "--think-temp") {
            sp.think_temp = need_sampling_float(0, std::numeric_limits<float>::max(), true, "a finite non-negative float");
        }
        else if (f == "--damp-han") {
            const char* next = (i + 1 < argc) ? argv[i + 1] : "";
            char* end = nullptr;
            std::strtod(next, &end);
            bool has_value = hv || (end != next && *end == '\0');
            sp.han_damp = has_value ? need_sampling_float(0, 1, false, "a number in (0, 1]") : 0.55f;
        }
        else if (f == "--chat") chat_mode = true;
        else if (f == "--raw") chat_mode = false;
        else if (f == "--json-mode") sp.json_mode = true;
        else if (f == "--think") enable_thinking = true;
        else if (f == "--no-think") enable_thinking = false;
        else if (f == "--eco") {
            if (hv) {
                if (!parse_eco_str(v, ecfg.eco)) {
                    print_error(cerr_c, "CLI-001", "Invalid --eco '" + v + "'. Expected: auto, on, low, or off.");
                    return 2;
                }
            } else {
                ecfg.eco = EcoMode::On;
            }
        }
        else if (f == "--no-eco") ecfg.eco = EcoMode::Off;
        else if (f == "--adaptive-temp") ecfg.adaptive_temp = true;
        else if (f == "--no-adaptive-temp") ecfg.adaptive_temp = false;
        else if (f == "--steer-vec") ecfg.steer_vec_path = need();
        else if (f == "--steer-alpha") ecfg.steer_alpha = std::stof(need());
        else if (f == "--qsa-budget") ecfg.qsa_budget = (uint32_t)std::stoul(need());
        else if (f == "--qsa-think-budget") ecfg.qsa_think_budget = (uint32_t)std::stoul(need());
        else if (f == "--think-loop-guard") { ecfg.think_loop_guard = true; explicit_think_guard = true; }
        else if (f == "--no-think-loop-guard") { ecfg.think_loop_guard = false; explicit_think_guard = true; }
        else if (f == "--stitch-cache") ecfg.stitch_cache = true;
        else if (f == "--no-stitch-cache") ecfg.stitch_cache = false;
        else if (f == "--vocab-prune") ecfg.vocab_prune = true;
        else if (f == "--no-vocab-prune") ecfg.vocab_prune = false;
        else if (f == "--ia-deltanet") {
            ecfg.ia_deltanet_lambda = 16.0f;
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                char* ep = nullptr;
                float v = std::strtof(argv[i + 1], &ep);
                if (ep && *ep == '\0' && v > 0.0f) { ecfg.ia_deltanet_lambda = v; ++i; }
            }
        }
        else if (f == "--think-loop-hard-close") ecfg.think_loop_phrase_close = false;
        else if (f == "--think-budget-reserve") { ecfg.think_budget_reserve = need_uint32(); explicit_think_reserve = true; }
        else if (f == "--think-max-tokens") ecfg.think_max_tokens = need_uint32();
        else if (f == "--think-loop-min-tokens") ecfg.think_loop_min_tokens = need_uint32();
        else if (f == "--think-loop-repeat-12gram") ecfg.think_loop_repeat_12gram = need_uint32();
        else if (f == "--think-loop-window") ecfg.think_loop_window = need_uint32();
        else if (f == "--pp") bench_pp = std::stoi(need());
        else if (f == "--tg") bench_tg = std::stoi(need());
        else if (f == "--no-color" || f == "--json") { /* already handled */ }
        else if (f == "-o" || f == "--output") { (void)need(); }
        else if (f[0] != '-' && prompt.empty() && (cmd == "run" || cmd == "verify" || cmd == "calibrate-steer")) {
            prompt = argv[i];
        } else {
            print_error(cerr_c, "CLI-001", "Unknown flag: " + std::string(argv[i]),
                        "Run 'qwen4 " + cmd + " --help' to see valid flags.");
            return 2;
        }
    }

    if (!file_readable(ecfg.model_path)) {
        print_error(cerr_c, "MDL-001", "Model file not found: " + ecfg.model_path,
                    "Set it with 'qwen4 config set model /path/to/model.gguf' or pass -m <path>.");
        return 1;
    }

    std::string lora_display, lora_err;
    if (!resolve_lora_specs(cfg, install_dir, lora_spec, ecfg.lora_paths, lora_display, &lora_err, &ecfg.lora_scales)) {
        print_error(cerr_c, "LORA-001", lora_err);
        return 1;
    }

    if (sp.mtp_draft == 0) ecfg.enable_mtp = false;
    if (cmd == "bench") ecfg.max_checkpoints = 0;
    if (cmd == "serve") {
        if (!explicit_think_guard) ecfg.think_loop_guard = true;
        if (!explicit_think_reserve) ecfg.think_budget_reserve = 2048;
        if (!explicit_ckpt_spill && ecfg.ckpt_spill_dir.empty()) {
            const char* env_spill = std::getenv("QWEN4_CKPT_SPILL_DIR");
            if (env_spill && *env_spill) {
                ecfg.ckpt_spill_dir = env_spill;
            } else {
                const char* home = std::getenv("HOME");
                ecfg.ckpt_spill_dir = (home && *home)
                    ? (std::string(home) + "/.cache/qwen4/spill")
                    : "/tmp/qwen4-spill";
            }
        }
    }

    Qwen4Engine engine;
    if (!engine.init(ecfg)) return 1;

    if (cmd == "calibrate-steer") {
        std::string out_path = prompt.empty() ? "/tmp/qwen4_concise_steer.bin" : prompt;
        const uint32_t probe_l = 22;
        const std::vector<std::string> concise = {
            "<|im_start|>user\nFix the off-by-one bug in binary_search.<|im_end|>\n<|im_start|>assistant\n<think>\nRoot cause: loop uses < instead of <=. Fix: change loop condition and return mid. Done.</think>",
            "<|im_start|>user\nWrite a Python function unique(arr) preserving order.<|im_end|>\n<|im_start|>assistant\n<think>\nUse a seen set with typed canonical keys for bool/int/list/dict. O(n), clean, done.</think>",
            "<|im_start|>user\nFix KeyError when optional header is missing.<|im_end|>\n<|im_start|>assistant\n<think>\nUse headers.get('X-Token') and handle None. Add one test. Done.</think>",
            "<|im_start|>user\nOptimize O(n^2) duplicate check in JS.<|im_end|>\n<|im_start|>assistant\n<think>\nReplace nested loop with Set. O(n) time, O(n) space. Write code now.</think>",
            "<|im_start|>user\nFix SQL injection in user lookup.<|im_end|>\n<|im_start|>assistant\n<think>\nReplace string interpolation with parameterized query ?. Done.</think>",
            "<|im_start|>user\nParse ISO-8601 duration string into seconds.<|im_end|>\n<|im_start|>assistant\n<think>\nRegex PT(?:(\\d+)H)?(?:(\\d+)M)?(?:(\\d+)S)?, sum components, validate input. Write code.</think>",
            "<|im_start|>user\nFix race condition in Go map access.<|im_end|>\n<|im_start|>assistant\n<think>\nGuard map with sync.RWMutex (RLock for read, Lock for write). Done.</think>",
            "<|im_start|>user\nImplement LRU cache with O(1) get and put.<|im_end|>\n<|im_start|>assistant\n<think>\nUse OrderedDict with move_to_end and popitem(last=False). Implement directly.</think>",
        };
        const std::vector<std::string> verbose = {
            "<|im_start|>user\nFix the off-by-one bug in binary_search.<|im_end|>\n<|im_start|>assistant\n<think>\nLet me carefully think through every possible case. Wait, what if hi is len(arr) vs len(arr)-1? Let me double-check both conventions. Actually, wait, what if the array is empty? Hold on, let me re-read and reconsider if mid could overflow. Alternatively, maybe we should check...",
            "<|im_start|>user\nWrite a Python function unique(arr) preserving order.<|im_end|>\n<|im_start|>assistant\n<think>\nWait, let me think carefully about Python equality. True == 1, right? Hold on, what about False == 0? And what about 1 == 1.0? Actually, let me double-check how float hashing works. Wait, what about nested dicts with different key orders? Alternatively, maybe we could use json.dumps? Wait no, json.dumps might fail on...",
            "<|im_start|>user\nFix KeyError when optional header is missing.<|im_end|>\n<|im_start|>assistant\n<think>\nHmm, let me check all callers first. Wait, could headers be case-insensitive? Actually, maybe HTTP/2 lowercases them. Hold on, let me double-check if None vs empty string matters. Alternatively, perhaps we should catch KeyError instead of .get()...",
            "<|im_start|>user\nOptimize O(n^2) duplicate check in JS.<|im_end|>\n<|im_start|>assistant\n<think>\nWait, let me think about edge cases in JavaScript Sets. Does Set use SameValueZero? Hold on, what about -0 vs +0 or NaN? Actually, let me double-check if objects are compared by reference. Perhaps we need to verify every single case before writing anything...",
            "<|im_start|>user\nFix SQL injection in user lookup.<|im_end|>\n<|im_start|>assistant\n<think>\nWait, which SQL driver is being used? Could placeholders be %s or ? or $1? Let me double-check. Actually, what if the table name is dynamic too? Hold on, let me reconsider whether an ORM or raw query is safer here. Perhaps...",
            "<|im_start|>user\nParse ISO-8601 duration string into seconds.<|im_end|>\n<|im_start|>assistant\n<think>\nWait, what about years, months, and weeks in ISO-8601? Hold on, how many days is a month? Actually, maybe P1D should also be supported. Let me double-check fractional seconds and negative durations. Alternatively, perhaps we should check the RFC...",
            "<|im_start|>user\nFix race condition in Go map access.<|im_end|>\n<|im_start|>assistant\n<think>\nWait, should we use sync.Mutex, sync.RWMutex, or sync.Map? Let me think carefully about read/write contention ratios. Actually, hold on, what if the map is copied? Let me double-check if a channel actor pattern would be better. Alternatively...",
            "<|im_start|>user\nImplement LRU cache with O(1) get and put.<|im_end|>\n<|im_start|>assistant\n<think>\nWait, should we implement a doubly linked list from scratch or use OrderedDict? Hold on, let me double-check thread safety and capacity <= 0. Actually, what if put updates an existing key? Let me trace through every pointer swap step by step...",
        };
        const uint32_t D = engine.hparams().n_embd;
        std::vector<double> sum_c(D, 0.0), sum_v(D, 0.0);
        std::vector<float> h;
        for (const auto& s : concise) {
            auto ids = engine.tokenizer().encode(s, true);
            engine.probe_layer_mean(ids, probe_l, 12, h);
            for (uint32_t i = 0; i < D; ++i) sum_c[i] += h[i];
        }
        for (const auto& s : verbose) {
            auto ids = engine.tokenizer().encode(s, true);
            engine.probe_layer_mean(ids, probe_l, 12, h);
            for (uint32_t i = 0; i < D; ++i) sum_v[i] += h[i];
        }
        std::vector<float> diff(D, 0.0f);
        double norm2 = 0.0;
        for (uint32_t i = 0; i < D; ++i) {
            double d = sum_c[i] / (double)concise.size() - sum_v[i] / (double)verbose.size();
            diff[i] = (float)d;
            norm2 += d * d;
        }
        double norm = std::sqrt(norm2);
        if (norm > 1e-8) {
            for (uint32_t i = 0; i < D; ++i) diff[i] = (float)((double)diff[i] / norm);
        }
        std::ofstream of(out_path, std::ios::binary);
        of.write(reinterpret_cast<const char*>(diff.data()), (std::streamsize)(D * sizeof(float)));
        printf("[steer] Saved unit steering vector (%zu bytes, raw L2=%.4f) to %s\n",
               (size_t)(D * sizeof(float)), norm, out_path.c_str());
        return 0;
    }

    if (cmd == "profile") {
        engine.profile_components();
        return 0;
    }

    if (cmd == "test-cache") {
        std::string sys =
            "You are a senior C++ and systems engineer helping build a high-performance inference engine. "
            "Always write clean, portable C++17 with clear invariants, zero undefined behavior, and concise answers. "
            "Available tools: read_file(path), edit_file(path, old, new), run_command(cmd), search_code(query). "
            "When answering questions, keep replies direct, accurate, and limited to one short paragraph.";
        auto run_turn = [&](const char* label, const std::vector<ChatMessage>& msgs, int max_tok) -> std::pair<std::string, GenMetrics> {
            std::string formatted = engine.tokenizer().format_chat(msgs, true, false);
            auto ids = engine.tokenizer().encode(formatted, true);
            SamplingParams tsp;
            tsp.temp = 0.0f;
            tsp.max_tokens = max_tok;
            tsp.mtp_draft = 0;
            std::string out;
            GenMetrics m{};
            engine.generate(ids, tsp, [&](int32_t, const std::string& piece) -> bool {
                out += piece;
                return true;
            }, &m);
            printf("[%s] prompt=%d cached=%d (ckpt=%s) prefill=%.1fms gen=%d rss=%.0fMB | out=\"%s\"\n",
                   label, m.prompt_tokens, m.cached_prefix_tokens, m.checkpoint_hit ? "yes" : "no",
                   m.prefill_ms, m.generated_tokens, m.rss_mb, out.c_str());
            fflush(stdout);
            return {out, m};
        };

        auto [out1, m1] = run_turn("T1 initial", {{"system", sys}, {"user", "What is a ring buffer?"}}, 20);
        auto [out2, m2] = run_turn("T2 append",  {{"system", sys}, {"user", "What is a ring buffer?"}, {"assistant", out1}, {"user", "How is it thread-safe?"}}, 16);
        auto [out3, m3] = run_turn("T3 branch",  {{"system", sys}, {"user", "What is a ring buffer?"}, {"assistant", out1}, {"user", "What is its time complexity?"}}, 16);
        auto [out4_cached, m4] = run_turn("T4 new-chat-ckpt", {{"system", sys}, {"user", "Define a mutex in one sentence."}}, 20);

        engine.clear_checkpoints();
        engine.reset();
        auto [out4_fresh, m5] = run_turn("T4 fresh-parity", {{"system", sys}, {"user", "Define a mutex in one sentence."}}, 20);
        printf("[PARITY] cached == fresh: %s\n", (out4_cached == out4_fresh) ? "EXACT MATCH" : "DIFF");
        return (out4_cached == out4_fresh) ? 0 : 1;
    }

    if (cmd == "verify") {
        if (prompt.empty()) prompt = "The capital of France is";
        std::vector<int32_t> ids = raw_ids.empty()
            ? engine.tokenizer().encode(prompt, true)
            : parse_csv_ids(raw_ids);
        fprintf(stderr, "[verify] Prompt tokens (%zu):", ids.size());
        for (int32_t id : ids) fprintf(stderr, " %d", id);
        fprintf(stderr, "\n");

        std::vector<float> logits(engine.hparams().vocab_size);
        int32_t next_id = engine.eval_tokens(ids.data(), (int)ids.size(), logits.data());

        std::vector<std::pair<float, int32_t>> top;
        top.reserve(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) top.emplace_back(logits[i], (int32_t)i);
        std::partial_sort(top.begin(), top.begin() + 10, top.end(),
                          [](const auto& a, const auto& b) { return a.first > b.first; });
        printf("Top-10 next token logits:\n");
        for (int i = 0; i < 10; ++i) {
            printf("  %2d. id=%-6d logit=%8.4f piece=%s\n",
                   i + 1, top[i].second, top[i].first, engine.tokenizer().decode_token(top[i].second).c_str());
        }

        printf("\nGreedy continuation (next=%d): ", next_id);
        std::cout << engine.tokenizer().decode_token(next_id) << std::flush;
        int32_t cur = next_id;
        for (int s = 1; s < sp.max_tokens; ++s) {
            cur = engine.eval_tokens(&cur, 1, nullptr);
            std::cout << engine.tokenizer().decode_token(cur) << std::flush;
        }
        printf("\n");
        return 0;
    }

    if (cmd == "bench") {
        std::vector<int32_t> prompt_ids;
        prompt_ids.reserve((size_t)bench_pp);
        auto seed = engine.tokenizer().encode("def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)\n", false);
        while ((int)prompt_ids.size() < bench_pp) {
            for (int32_t id : seed) {
                if ((int)prompt_ids.size() >= bench_pp) break;
                prompt_ids.push_back(id);
            }
        }

        SamplingParams bsp;
        bsp.temp = 0.0f;
        bsp.max_tokens = bench_tg;
        bsp.ignore_eos = true;

        bsp.mtp_draft = 0;
        GenMetrics m0{};
        engine.generate(prompt_ids, bsp, nullptr, &m0);
        double pp0 = m0.prefill_ms > 0 ? (m0.prompt_tokens * 1000.0 / m0.prefill_ms) : 0.0;
        double tg0 = m0.decode_ms > 0 ? (m0.generated_tokens * 1000.0 / m0.decode_ms) : 0.0;
        printf("BENCH [MTP=0] pp%d: %6.1f tok/s (%.0f ms) | tg%d: %6.1f tok/s (%.0f ms) | RSS: %.0f MB | Metal: %.0f MB | Engram hits: %llu/%llu (%.1f%%, %.1f ms SSD)\n",
               m0.prompt_tokens, pp0, m0.prefill_ms,
               m0.generated_tokens, tg0, m0.decode_ms,
               m0.rss_mb, m0.metal_mb,
               m0.engram.cache_hits, m0.engram.lookups,
               m0.engram.lookups ? (100.0 * m0.engram.cache_hits / m0.engram.lookups) : 0.0,
               m0.engram.total_read_ms);
        fflush(stdout);

        if (engine.has_mtp()) {
            for (int d : {2, 3}) {
                engine.clear_checkpoints();
                engine.reset();
                bsp.mtp_draft = d;
                GenMetrics md{};
                engine.generate(prompt_ids, bsp, nullptr, &md);
                double ppd = md.prefill_ms > 0 ? (md.prompt_tokens * 1000.0 / md.prefill_ms) : 0.0;
                double tgd = md.decode_ms > 0 ? (md.generated_tokens * 1000.0 / md.decode_ms) : 0.0;
                double avg_acc = md.mtp_steps > 0 ? (1.0 + (double)md.mtp_accepted / md.mtp_steps) : 1.0;
                printf("BENCH [MTP=%d] pp%d: %6.1f tok/s (%.0f ms) | tg%d: %6.1f tok/s (%.0f ms, %.2f tok/step, %.2fx) | RSS: %.0f MB\n",
                       d, md.prompt_tokens, ppd, md.prefill_ms,
                       md.generated_tokens, tgd, md.decode_ms,
                       avg_acc, tg0 > 0 ? (tgd / tg0) : 1.0, md.rss_mb);
                fflush(stdout);
            }
        }
        return 0;
    }

    if (cmd == "serve") {
        scfg.default_mtp_draft = sp.mtp_draft;
        scfg.default_thinking = enable_thinking;

        // Warm up mmap weights and Metal prefill pipelines using common tokens (avoids random NVMe Engram reads)
        auto tw0 = std::chrono::steady_clock::now();
        fprintf(stderr, "%s[qwen4]%s Warming up Metal pipelines and weights...\n", cerr_c.bold(), cerr_c.reset());
        auto warm_seed = engine.tokenizer().encode("int main() { return 0; }\n", false);
        std::vector<int32_t> warm_toks(ecfg.max_batch);
        for (size_t i = 0; i < warm_toks.size(); ++i) {
            warm_toks[i] = warm_seed.empty() ? 760 : warm_seed[i % warm_seed.size()];
        }
        engine.eval_tokens(warm_toks.data(), (int)warm_toks.size(), nullptr);
        engine.reset();
        engine.clear_checkpoints();
        double warm_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count();
        fprintf(stderr, "%s[qwen4]%s Warmup ready in %.1fs (RSS: %.0f MB)\n",
                cerr_c.bold(), cerr_c.reset(), warm_s, Qwen4Engine::current_rss_mb());

        std::string guard_str = " | think_guard=off";
        if (ecfg.think_loop_guard || ecfg.think_budget_reserve > 0 || ecfg.think_max_tokens > 0) {
            guard_str = " | think_guard=" + std::string(ecfg.think_loop_guard ? "on" : "off")
                      + "(res=" + std::to_string(ecfg.think_budget_reserve)
                      + (ecfg.think_max_tokens > 0 ? (",max=" + std::to_string(ecfg.think_max_tokens)) : "") + ")";
        }
        const bool spill_on = !ecfg.ckpt_spill_dir.empty() && ecfg.ckpt_spill_dir != "none" && ecfg.ckpt_spill_dir != "off";
        fprintf(stderr, "%s[qwen4]%s Serving %s%s%s | lora=%s%s%s | context=%s (%u) | kv=%s | batch=%u | mtp=%d | thinking=%s%s%s%s%s\n",
                cerr_c.bold(), cerr_c.reset(),
                cerr_c.cyan(), ("http://" + scfg.host + ":" + std::to_string(scfg.port) + "/v1").c_str(), cerr_c.reset(),
                cerr_c.green(), lora_display.c_str(), cerr_c.reset(),
                format_context_size(ecfg.max_seq).c_str(), ecfg.max_seq, kv_cache_name(ecfg.kv_cache), ecfg.max_batch, sp.mtp_draft, enable_thinking ? "on" : "off",
                guard_str.c_str(),
                spill_on ? " | spill=on" : "",
                ecfg.stitch_cache ? " | stitch=on" : "",
                ecfg.vocab_prune ? " | vocab_prune=on" : "");
        scfg.lora_resolver = [&](const std::string& spec, std::vector<std::pair<std::string, float>>& out) -> bool {
            std::vector<std::string> paths;
            std::vector<float> scales;
            std::string dn;
            if (!resolve_lora_specs(cfg, install_dir, spec, paths, dn, nullptr, &scales)) return false;
            out.clear();
            for (size_t i = 0; i < paths.size(); ++i) {
                out.emplace_back(paths[i], i < scales.size() ? scales[i] : 1.0f);
            }
            return true;
        };
        for (const auto& entry : cfg.loras) {
            std::string p, dn;
            if (resolve_lora_spec(cfg, install_dir, entry.name, p, dn, nullptr) && !p.empty()) {
                scfg.advertised_loras.push_back(entry.name);
            }
        }
        return run_http_server(engine, scfg);
    }

    if (cmd == "run") {
        if (prompt.empty() && raw_ids.empty()) {
            print_error(cerr_c, "CLI-001", "Missing prompt.", "Run: qwen4 run \"Write a fast binary search in C++\"");
            return 2;
        }
        std::string full_prompt = prompt;
        if (chat_mode && raw_ids.empty()) {
            full_prompt = engine.tokenizer().format_chat({{"user", prompt}}, true, enable_thinking);
        }
        std::vector<int32_t> ids = raw_ids.empty()
            ? engine.tokenizer().encode(full_prompt, true)
            : parse_csv_ids(raw_ids);

        GenMetrics m{};
        engine.generate(ids, sp, [](int32_t, const std::string& piece) -> bool {
            std::cout << piece << std::flush;
            return true;
        }, &m);
        std::cout << "\n";

        double pp = m.prefill_ms > 0 ? ((m.prompt_tokens - m.cached_prefix_tokens) * 1000.0 / m.prefill_ms) : 0.0;
        double tg = m.decode_ms > 0 ? (m.generated_tokens * 1000.0 / m.decode_ms) : 0.0;
        fprintf(stderr,
                "\n[stats] lora=%s | prefill: %d tok @ %.1f tok/s (%.0f ms) | decode: %d tok @ %.1f tok/s (%.0f ms) | "
                "MTP: %d/%d acc (%.2f tok/step) | RSS: %.0f MB\n",
                lora_display.c_str(), m.prompt_tokens, pp, m.prefill_ms,
                m.generated_tokens, tg, m.decode_ms,
                m.mtp_accepted, m.mtp_drafted,
                m.mtp_steps > 0 ? (1.0 + (double)m.mtp_accepted / m.mtp_steps) : 1.0,
                m.rss_mb);
        return 0;
    }

    return 1;
}
