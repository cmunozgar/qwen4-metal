#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

struct LoRAEntry {
    std::string name;        // friendly alias, e.g. "bugfix", "multilingual"
    std::string path;        // absolute or install-dir-relative path
    std::string description; // human-readable summary
    bool builtin = false;
};

struct UserConfig {
    std::string model_path;             // empty -> auto-detect from install_dir/models/
    std::string lora = "none";          // friendly name ("bugfix", "multilingual", "cyber", "none") or file path
    std::string host = "127.0.0.1";
    int port = 8080;
    uint32_t max_seq = 32768;
    uint32_t max_batch = 128;
    int mtp = 3;
    bool thinking = true;
    uint32_t prefix_cache_slots = 6;
    size_t engram_cache_mb = 32;
    std::string kv_cache = "f16";       // "f16", "q8", "q4", "k8v4", or "nvfp4"
    std::string eco = "auto";
    std::string checkpoint_dir;         // optional NVMe directory for persistent prefix checkpoints
    std::string dflash_dir;             // optional DFlash2 safetensors directory
    std::vector<LoRAEntry> loras;
};

// Tracks where each config field came from ("default", "config", "env", "flag").
struct ConfigSources {
    std::string model = "default";
    std::string lora = "default";
    std::string host = "default";
    std::string port = "default";
    std::string max_seq = "default";
    std::string max_batch = "default";
    std::string mtp = "default";
    std::string thinking = "default";
    std::string prefix_cache_slots = "default";
    std::string engram_cache_mb = "default";
    std::string kv_cache = "default";
    std::string eco = "default";
};

// Resolve the directory containing the qwen4-metal binary (follows symlinks).
std::string resolve_install_dir();

// Resolve XDG config file path: $QWEN4_CONFIG_DIR/config.json -> $XDG_CONFIG_HOME/qwen4/config.json -> ~/.config/qwen4/config.json
std::string resolve_config_path();

// Load config with precedence: env vars > user config.json > built-in defaults.
UserConfig load_user_config(const std::string& install_dir, ConfigSources* sources = nullptr);

// Save config to ~/.config/qwen4/config.json (creates parent dirs automatically).
bool save_user_config(const UserConfig& cfg, std::string* err_out = nullptr);

// Reset config file to defaults (removes user override file).
bool reset_user_config(std::string* err_out = nullptr);

// Resolve a model path (uses install_dir/models/... auto-detection if empty).
std::string resolve_model_path(const UserConfig& cfg, const std::string& install_dir);

// Resolve kernels.metal path relative to install_dir.
std::string resolve_kernels_path(const std::string& install_dir);

// Resolve a LoRA alias ("bugfix", "multilingual", "none") or file path to an absolute file path.
// Returns true on success (out_path == "" when spec == "none").
bool resolve_lora_spec(const UserConfig& cfg, const std::string& install_dir,
                       const std::string& spec, std::string& out_path,
                       std::string& out_display_name, std::string* err_out = nullptr);

// Resolve comma- or '+'-separated stacked LoRA specs with optional :scale suffix (e.g. "bugfix:0.6,multilingual").
bool resolve_lora_specs(const UserConfig& cfg, const std::string& install_dir,
                        const std::string& raw_spec, std::vector<std::string>& out_paths,
                        std::string& out_display_name, std::string* err_out = nullptr,
                        std::vector<float>* out_scales = nullptr);

// Return human-readable file size (e.g. "55.0 MB", "201 KB", "missing").
std::string format_file_size(const std::string& path);

// Check if a file exists and is readable.
bool file_readable(const std::string& path);

// Simple edit-distance suggestion for typos (returns "" if nothing is close).
std::string suggest_closest(const std::string& input, const std::vector<std::string>& candidates);

// Parse human-readable context size: "32k", "64k", "128k", "256k", "512k", "1m", or integer tokens (512..1048576).
bool parse_context_size(const std::string& raw, uint32_t& out_tokens, std::string* err_out = nullptr);

// Format token count cleanly (e.g. 262144 -> "256K", 1048576 -> "1M", 50000 -> "50000").
std::string format_context_size(uint32_t tokens);

// Return the canonical KV cache name, or an empty string for an unknown format.
std::string normalize_kv_cache(std::string name);

// Estimate KV + QSA indexer RAM in GiB for a given context length and cache format.
double estimate_context_ram_gb(uint32_t tokens, const std::string& kv_cache = "f16");

// Sync context size to Pi (~/.pi/agent/models.json) and OpenCode (~/.config/opencode/opencode.json) if present.
// Returns list of updated file paths.
std::vector<std::string> sync_agent_context_configs(uint32_t tokens);

} // namespace qwen4
