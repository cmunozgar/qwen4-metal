#pragma once

#include "engine.h"

#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace qwen4 {

struct ServerConfig {
    std::string host = "127.0.0.1";
    int port = 8080;
    int default_mtp_draft = 3;
    bool default_thinking = true;
    int idle_exit_seconds = 0; // >0 exits cleanly after N idle seconds (for launchd socket activation)
    // Optional per-request LoRA spec resolver ("bugfix:0.6,multilingual" -> [(path, scale)]).
    std::function<bool(const std::string&, std::vector<std::pair<std::string, float>>&)> lora_resolver;
    std::vector<std::string> advertised_loras; // e.g. ["bugfix", "multilingual"]
};

int run_http_server(Qwen4Engine& engine, const ServerConfig& cfg);

} // namespace qwen4
