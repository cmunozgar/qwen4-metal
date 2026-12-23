#include "server.h"
#include "json.h"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <deque>
#include <launch.h>
#include <limits>
#include <mutex>
#include <netinet/in.h>
#include <optional>
#include <poll.h>
#include <cstdlib>
#include <sstream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace qwen4 {

namespace {

static bool disconnected(int fd) {
    char byte;
    ssize_t n = recv(fd, &byte, 1, MSG_PEEK | MSG_DONTWAIT);
    return n == 0 || (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR);
}

static size_t complete_utf8(const std::string& text, size_t end) {
    if (!end) return 0;
    size_t i = end - 1;
    while (i && (text[i] & 0xc0) == 0x80) --i;
    unsigned char lead = text[i];
    size_t width = lead < 0xc0 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    return i + width > end ? i : end;
}

using ParamTypeMap = std::unordered_map<std::string, std::string>; // param_name -> schema type
using ToolSchemaMap = std::unordered_map<std::string, ParamTypeMap>;

struct ParsedToolCall {
    std::string id;
    std::string name;
    std::string arguments_json;
};

struct ChatRequest {
    std::vector<ChatMessage> messages;
    std::vector<std::string> tools_json;
    ToolSchemaMap tool_schemas;
    std::string forced_tool_name;
    std::string model = "qwen4-35b-a3b";
    std::string reasoning_effort;
    float temperature = 0.6f;
    float top_p = 0.95f;
    float min_p = 0.0f;
    float think_temperature = -1.0f;
    float han_damp = 1.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    int top_k = 20;
    int max_tokens = 4096;
    int think_budget_tokens = 0;
    bool stream = false;
    bool include_usage = false;
    bool enable_thinking = true;
    bool has_thinking_override = false;
    bool store_response = true;
    std::string previous_response_id;
    std::vector<std::string> stop_seqs;
    std::string prediction_text;
    bool has_cache_control = false;
    std::vector<size_t> cache_bp_msgs;
    bool json_mode = false;
    std::vector<std::string> json_allowed_keys;
};

static std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

static std::string trim_ws(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    return s.substr(a, b - a);
}

static std::string extract_text_content(const JsonValue* v) {
    if (!v || v->is_null()) return "";
    if (v->is_string()) return v->str;
    if (v->is_array()) {
        std::string out;
        for (const auto& item : v->arr) {
            if (item.is_string()) {
                out += item.str;
            } else if (item.is_object()) {
                const JsonValue* tp = item.find("type");
                std::string t = tp ? tp->as_string() : "text";
                if (t == "text" || t == "input_text" || t == "output_text") {
                    const JsonValue* tx = item.find("text");
                    if (tx && tx->is_string()) out += tx->str;
                }
            }
        }
        return out;
    }
    return v->dump();
}

static std::string extract_schema_type(const JsonValue* prop) {
    if (!prop || !prop->is_object()) return "";
    const JsonValue* tp = prop->find("type");
    if (!tp) return "";
    if (tp->is_string()) return tp->str;
    if (tp->is_array()) {
        for (const auto& el : tp->arr) {
            if (el.is_string() && el.str != "null") return el.str;
        }
    }
    return "";
}

static std::string normalize_reasoning_effort(const std::string& raw) {
    std::string e = to_lower_ascii(raw);
    if (e == "none" || e == "off" || e == "disabled") return "off";
    if (e == "low" || e == "minimal") return "low";
    if (e == "xhigh" || e == "max") return "xhigh";
    return "high"; // "medium", "high", etc.
}

static void apply_reasoning_effort(ChatRequest& req, const std::string& raw) {
    req.reasoning_effort = normalize_reasoning_effort(raw);
    req.enable_thinking = (req.reasoning_effort != "off");
    req.has_thinking_override = true;
    if (to_lower_ascii(raw) == "medium" && req.think_budget_tokens == 0) {
        req.think_budget_tokens = 4096;
    }
}

static bool parse_sampling_extensions(const JsonValue& root, ChatRequest& req) {
    if (const auto* v = root.find("min_p")) {
        if (!v->is_number() || !(v->num >= 0 && v->num <= 1)) return false;
        req.min_p = static_cast<float>(v->num);
    }
    if (const auto* v = root.find("think_temperature")) {
        if (!v->is_number() || !(v->num >= 0 && v->num <= std::numeric_limits<float>::max())) return false;
        req.think_temperature = static_cast<float>(v->num);
    }
    if (const auto* v = root.find("han_damp")) {
        if (!v->is_number() || !(v->num > 0 && v->num <= 1)) return false;
        req.han_damp = static_cast<float>(v->num);
        if (req.han_damp == 0) return false;
    }
    if (const auto* v = root.find("presence_penalty")) {
        if (!v->is_number() || !(v->num >= -2.0 && v->num <= 2.0)) return false;
        req.presence_penalty = static_cast<float>(v->num);
    }
    if (const auto* v = root.find("frequency_penalty")) {
        if (!v->is_number() || !(v->num >= -2.0 && v->num <= 2.0)) return false;
        req.frequency_penalty = static_cast<float>(v->num);
    }
    return true;
}

static bool parse_common_request_fields(const std::string& body, JsonValue& root, ChatRequest& req,
                                        bool is_anthropic) {
    if (!JsonValue::parse(body, root) || !root.is_object()) return false;
    if (!parse_sampling_extensions(root, req)) return false;

    if (const auto* v = root.find("model"); v && v->is_string() && !v->str.empty()) {
        req.model = v->str;
    }
    if (const auto* v = root.find("stream"); v && v->is_bool()) {
        req.stream = v->b;
    }
    if (const auto* v = root.find("temperature"); v && v->is_number()) {
        req.temperature = (float)v->num;
    }
    if (const auto* v = root.find("top_p"); v && v->is_number()) {
        req.top_p = (float)v->num;
    }
    if (const auto* v = root.find("top_k"); v && v->is_number()) {
        req.top_k = std::max(1, (int)v->num);
    }
    const auto* max_tokens = is_anthropic ? nullptr : root.find("max_completion_tokens");
    if (!max_tokens || !max_tokens->is_number()) max_tokens = root.find("max_tokens");
    if (max_tokens && max_tokens->is_number()) req.max_tokens = std::max(1, (int)max_tokens->num);

    if (const auto* stop = root.find(is_anthropic ? "stop_sequences" : "stop")) {
        if (stop->is_array()) {
            for (const auto& seq : stop->arr) {
                if (seq.is_string() && !seq.str.empty()) req.stop_seqs.push_back(seq.str);
            }
        } else if (!is_anthropic && stop->is_string() && !stop->str.empty()) {
            req.stop_seqs.push_back(stop->str);
        }
    }
    return true;
}

static void register_tool_schema(ChatRequest& req, const std::string& name, const JsonValue* schema) {
    if (name.empty()) return;
    ParamTypeMap types;
    if (const auto* props = schema && schema->is_object() ? schema->find("properties") : nullptr;
        props && props->is_object()) {
        for (const auto& property : props->obj) {
            std::string type = extract_schema_type(&property.second);
            if (!type.empty()) types[property.first] = std::move(type);
        }
    }
    req.tool_schemas[name] = std::move(types);
}

static JsonValue normalize_tool(JsonValue function) {
    JsonValue tool = JsonValue::make_object();
    tool.set("type", JsonValue::make_string("function"));
    tool.set("function", std::move(function));
    return tool;
}

static bool parse_chat_request(const std::string& body, ChatRequest& req) {
    JsonValue root;
    if (!parse_common_request_fields(body, root, req, false)) return false;
    if (const auto* v = root.find("stream_options"); v && v->is_object()) {
        if (const auto* iu = v->find("include_usage"); iu && iu->is_bool()) {
            req.include_usage = iu->b;
        }
    }

    // Thinking / reasoning controls (OpenAI reasoning_effort, Qwen enable_thinking, chat_template_kwargs)
    if (const auto* v = root.find("enable_thinking"); v && v->is_bool()) {
        req.enable_thinking = v->b;
        req.has_thinking_override = true;
    }
    if (const auto* ctk = root.find("chat_template_kwargs"); ctk && ctk->is_object()) {
        if (const auto* et = ctk->find("enable_thinking"); et && et->is_bool()) {
            req.enable_thinking = et->b;
            req.has_thinking_override = true;
        }
        if (const auto* re = ctk->find("reasoning_effort"); re && re->is_string()) {
            apply_reasoning_effort(req, re->str);
        }
    }
    if (const auto* v = root.find("reasoning_effort"); v && v->is_string()) {
        apply_reasoning_effort(req, v->str);
    } else if (const auto* v2 = root.find("reasoningEffort"); v2 && v2->is_string()) {
        apply_reasoning_effort(req, v2->str);
    }
    if (const auto* pred = root.find("prediction"); pred && pred->is_object()) {
        req.prediction_text = extract_text_content(pred->find("content"));
    }
    auto parse_json_fmt = [&](const JsonValue* fmt) {
        if (!fmt || !fmt->is_object()) return;
        const auto* tv = fmt->find("type");
        if (!tv || !tv->is_string()) return;
        if (tv->str == "json_object" || tv->str == "json_schema") {
            req.json_mode = true;
            const JsonValue* js = fmt->find("json_schema");
            const JsonValue* sc = (js && js->is_object()) ? js->find("schema") : fmt->find("schema");
            if (sc && sc->is_object()) {
                const auto* ap = sc->find("additionalProperties");
                const bool strict_keys = (ap && ap->is_bool() && !ap->b);
                const auto* props = sc->find("properties");
                if (strict_keys && props && props->is_object()) {
                    for (const auto& kv : props->obj) req.json_allowed_keys.push_back(kv.first);
                }
            }
        }
    };
    parse_json_fmt(root.find("response_format"));
    if (const auto* txt = root.find("text"); txt && txt->is_object()) {
        parse_json_fmt(txt->find("format"));
    }

    // Tool choice handling
    bool disable_tools = false;
    if (const auto* tc = root.find("tool_choice")) {
        if (tc->is_string() && tc->str == "none") {
            disable_tools = true;
        } else if (tc->is_object()) {
            if (const auto* fn = tc->find("function"); fn && fn->is_object()) {
                if (const auto* nm = fn->find("name"); nm && nm->is_string()) {
                    req.forced_tool_name = nm->str;
                }
            }
        }
    }

    // Tools array
    if (!disable_tools) {
        if (const auto* tools = root.find("tools"); tools && tools->is_array()) {
            for (const auto& item : tools->arr) {
                if (!item.is_object()) continue;
                const JsonValue* fn = item.find("function");
                if (!fn || !fn->is_object()) {
                    if (!item.find("name")) continue;
                    fn = &item;
                }
                req.tools_json.push_back(normalize_tool(*fn).dump());
                if (const auto* name = fn->find("name")) {
                    register_tool_schema(req, name->as_string(), fn->find("parameters"));
                }
            }
        }
    }

    // Messages array
    const JsonValue* msgs = root.find("messages");
    if (!msgs || !msgs->is_array() || msgs->arr.empty()) return false;
    for (const auto& m : msgs->arr) {
        if (!m.is_object()) continue;
        ChatMessage cm;
        if (const auto* r = m.find("role"); r && r->is_string()) cm.role = r->str;
        cm.content = extract_text_content(m.find("content"));
        if (const auto* rc = m.find("reasoning_content"); rc && !rc->is_null()) {
            cm.reasoning = extract_text_content(rc);
        } else if (const auto* rr = m.find("reasoning"); rr && !rr->is_null()) {
            cm.reasoning = extract_text_content(rr);
        }
        if (const auto* tid = m.find("tool_call_id"); tid && tid->is_string()) {
            cm.tool_call_id = tid->str;
        }
        if (const auto* tcs = m.find("tool_calls"); tcs && tcs->is_array()) {
            for (const auto& tc : tcs->arr) {
                if (!tc.is_object()) continue;
                ToolCallSpec spec;
                if (const auto* id = tc.find("id"); id && id->is_string()) spec.id = id->str;
                const JsonValue* fn = tc.find("function");
                const JsonValue* src = (fn && fn->is_object()) ? fn : &tc;
                if (const auto* nm = src->find("name"); nm && nm->is_string()) spec.name = nm->str;
                if (const auto* args = src->find("arguments")) {
                    spec.arguments_json = args->is_string() ? args->str : args->dump();
                }
                if (!spec.name.empty()) cm.tool_calls.push_back(std::move(spec));
            }
        }
        req.messages.push_back(std::move(cm));
    }

    return !req.messages.empty();
}

// Parse Anthropic Messages API (/v1/messages) into the shared ChatRequest representation.
static bool parse_anthropic_request(const std::string& body, ChatRequest& req) {
    JsonValue root;
    if (!parse_common_request_fields(body, root, req, true)) return false;
    bool thinking_explicitly_disabled = false;
    if (const auto* th = root.find("thinking"); th && th->is_object()) {
        if (const auto* tp = th->find("type"); tp && tp->is_string()) {
            if (tp->str == "disabled") {
                req.enable_thinking = false;
                req.reasoning_effort = "off";
                req.has_thinking_override = true;
                thinking_explicitly_disabled = true;
            } else if (tp->str == "enabled" || tp->str == "adaptive") {
                req.enable_thinking = true;
                req.reasoning_effort = "high";
                req.has_thinking_override = true;
            }
        }
        if (const auto* bt = th->find("budget_tokens"); bt && bt->is_number() && bt->num > 0) {
            req.think_budget_tokens = (int)bt->num;
        }
    }
    if (!thinking_explicitly_disabled) {
        if (const auto* oc = root.find("output_config"); oc && oc->is_object()) {
            if (const auto* ef = oc->find("effort"); ef && ef->is_string() && !ef->str.empty()) {
                req.reasoning_effort = normalize_reasoning_effort(ef->str);
                req.enable_thinking = (req.reasoning_effort != "off");
                req.has_thinking_override = true;
            }
        }
    }
    // Tool choice (Anthropic: {type: "auto"|"any"|"none"|"tool", name?: "..."})
    bool disable_tools = false;
    if (const auto* tc = root.find("tool_choice"); tc && tc->is_object()) {
        std::string tct = tc->find("type") ? tc->find("type")->as_string() : "";
        if (tct == "none") {
            disable_tools = true;
        } else if (tct == "tool") {
            if (const auto* nm = tc->find("name"); nm && nm->is_string()) {
                req.forced_tool_name = nm->str;
            }
        }
    }

    // Tools array (Anthropic uses input_schema instead of parameters)
    auto has_cc = [](const JsonValue& obj) -> bool {
        const JsonValue* cc = obj.find("cache_control");
        return cc && cc->is_object();
    };
    auto add_bp = [&](size_t msg_idx) {
        req.has_cache_control = true;
        if (req.cache_bp_msgs.size() < 4 &&
            std::find(req.cache_bp_msgs.begin(), req.cache_bp_msgs.end(), msg_idx) == req.cache_bp_msgs.end()) {
            req.cache_bp_msgs.push_back(msg_idx);
        }
    };
    bool tools_have_cc = false;
    if (!disable_tools) {
        if (const auto* tools = root.find("tools"); tools && tools->is_array()) {
            for (const auto& item : tools->arr) {
                if (!item.is_object()) continue;
                if (has_cc(item)) tools_have_cc = true;
                std::string tname = item.find("name") ? item.find("name")->as_string() : "";
                if (tname.empty()) continue;

                JsonValue fn = JsonValue::make_object();
                fn.set("name", JsonValue::make_string(tname));
                if (const auto* desc = item.find("description"); desc && desc->is_string()) {
                    fn.set("description", *desc);
                }
                const JsonValue* schema = item.find("input_schema");
                if (!schema) schema = item.find("parameters");
                if (schema && schema->is_object()) {
                    fn.set("parameters", *schema);
                    register_tool_schema(req, tname, schema);
                }
                req.tools_json.push_back(normalize_tool(std::move(fn)).dump());
            }
        }
    }

    // Optional top-level system prompt (string or array of text blocks)
    if (const auto* sys = root.find("system"); sys && !sys->is_null()) {
        bool sys_cc = tools_have_cc;
        if (sys->is_array()) {
            for (const auto& b : sys->arr) {
                if (b.is_object() && has_cc(b)) sys_cc = true;
            }
        }
        std::string sys_text = extract_text_content(sys);
        if (!sys_text.empty()) {
            ChatMessage sm;
            sm.role = "system";
            sm.content = std::move(sys_text);
            req.messages.push_back(std::move(sm));
            if (sys_cc) add_bp(0);
        }
    } else if (tools_have_cc) {
        req.has_cache_control = true;
    }

    const JsonValue* msgs = root.find("messages");
    if (!msgs || !msgs->is_array() || msgs->arr.empty()) return false;
    for (const auto& m : msgs->arr) {
        if (!m.is_object()) continue;
        const bool msg_cc = has_cc(m);
        std::string role = m.find("role") ? m.find("role")->as_string() : "user";
        const JsonValue* content = m.find("content");
        if (!content || content->is_string() || !content->is_array()) {
            ChatMessage cm;
            cm.role = role;
            cm.content = extract_text_content(content);
            req.messages.push_back(std::move(cm));
            if (msg_cc) add_bp(req.messages.size() - 1);
            continue;
        }

        if (role == "assistant") {
            ChatMessage cm;
            cm.role = "assistant";
            bool blk_cc = msg_cc;
            for (const auto& blk : content->arr) {
                if (!blk.is_object()) continue;
                if (has_cc(blk)) blk_cc = true;
                std::string bt = blk.find("type") ? blk.find("type")->as_string() : "";
                if (bt == "text") {
                    if (const auto* tx = blk.find("text"); tx && tx->is_string()) cm.content += tx->str;
                } else if (bt == "thinking") {
                    if (const auto* th = blk.find("thinking"); th && th->is_string()) cm.reasoning += th->str;
                } else if (bt == "tool_use") {
                    ToolCallSpec spec;
                    if (const auto* id = blk.find("id"); id && id->is_string()) spec.id = id->str;
                    if (const auto* nm = blk.find("name"); nm && nm->is_string()) spec.name = nm->str;
                    if (const auto* inp = blk.find("input")) {
                        spec.arguments_json = inp->is_string() ? inp->str : inp->dump();
                    } else {
                        spec.arguments_json = "{}";
                    }
                    if (!spec.name.empty()) cm.tool_calls.push_back(std::move(spec));
                }
            }
            req.messages.push_back(std::move(cm));
            if (blk_cc) add_bp(req.messages.size() - 1);
        } else {
            // User array can interleave tool_result and text blocks; emit tool responses first.
            std::string user_text;
            bool user_cc = msg_cc;
            for (const auto& blk : content->arr) {
                if (blk.is_string()) {
                    user_text += blk.str;
                    continue;
                }
                if (!blk.is_object()) continue;
                const bool b_cc = has_cc(blk);
                std::string bt = blk.find("type") ? blk.find("type")->as_string() : "";
                if (bt == "tool_result") {
                    ChatMessage tm;
                    tm.role = "tool";
                    if (const auto* tid = blk.find("tool_use_id"); tid && tid->is_string()) tm.tool_call_id = tid->str;
                    tm.content = extract_text_content(blk.find("content"));
                    req.messages.push_back(std::move(tm));
                    if (b_cc) add_bp(req.messages.size() - 1);
                } else if (bt == "text" || bt == "input_text") {
                    if (b_cc) user_cc = true;
                    if (const auto* tx = blk.find("text"); tx && tx->is_string()) {
                        if (!user_text.empty()) user_text += "\n";
                        user_text += tx->str;
                    }
                }
            }
            if (!user_text.empty()) {
                ChatMessage um;
                um.role = role;
                um.content = std::move(user_text);
                req.messages.push_back(std::move(um));
                if (user_cc) add_bp(req.messages.size() - 1);
            }
        }
    }

    return !req.messages.empty();
}

// Parse OpenAI Responses API (/v1/responses) into the shared ChatRequest representation.
static bool parse_responses_request(const std::string& body, ChatRequest& req) {
    JsonValue root;
    if (!parse_common_request_fields(body, root, req, false)) return false;

    if (const auto* mot = root.find("max_output_tokens"); mot && mot->is_number()) {
        req.max_tokens = std::max(1, (int)mot->num);
    }
    if (const auto* prev = root.find("previous_response_id"); prev && prev->is_string() && !prev->str.empty()) {
        req.previous_response_id = prev->str;
    }
    if (const auto* st = root.find("store"); st && st->is_bool()) {
        req.store_response = st->b;
    }
    if (const auto* rsn = root.find("reasoning"); rsn && rsn->is_object()) {
        if (const auto* ef = rsn->find("effort"); ef && ef->is_string() && !ef->str.empty()) {
            req.reasoning_effort = normalize_reasoning_effort(ef->str);
            req.enable_thinking = (req.reasoning_effort != "off");
            req.has_thinking_override = true;
        }
    }

    // Tool choice: "none" | "auto" | "required" | {type:"function", name:"..."}
    bool disable_tools = false;
    if (const auto* tc = root.find("tool_choice")) {
        if (tc->is_string() && tc->str == "none") {
            disable_tools = true;
        } else if (tc->is_object()) {
            if (const auto* nm = tc->find("name"); nm && nm->is_string() && !nm->str.empty()) {
                req.forced_tool_name = nm->str;
            } else if (const auto* fn = tc->find("function"); fn && fn->is_object()) {
                if (const auto* fnm = fn->find("name"); fnm && fnm->is_string()) {
                    req.forced_tool_name = fnm->str;
                }
            }
        }
    }

    // Flat Responses tools: [{type:"function", name, description, parameters}] (also tolerate nested function)
    if (!disable_tools) {
        if (const auto* tools = root.find("tools"); tools && tools->is_array()) {
            for (const auto& item : tools->arr) {
                if (!item.is_object()) continue;
                const JsonValue* src = item.find("function");
                if (!src || !src->is_object()) src = &item;
                const JsonValue* nm = src->find("name");
                if (!nm || !nm->is_string() || nm->str.empty()) continue;

                JsonValue fn = JsonValue::make_object();
                fn.set("name", JsonValue::make_string(nm->str));
                if (const auto* desc = src->find("description"); desc && desc->is_string()) {
                    fn.set("description", *desc);
                }
                const JsonValue* schema = src->find("parameters");
                if (!schema) schema = src->find("input_schema");
                if (schema && schema->is_object()) {
                    fn.set("parameters", *schema);
                    register_tool_schema(req, nm->str, schema);
                }
                req.tools_json.push_back(normalize_tool(std::move(fn)).dump());
            }
        }
    }

    if (const auto* inst = root.find("instructions"); inst && inst->is_string() && !inst->str.empty()) {
        req.messages.emplace_back("system", inst->str);
    }

    const JsonValue* inp = root.find("input");
    if (!inp || inp->is_null()) return false;
    if (inp->is_string()) {
        req.messages.emplace_back("user", inp->str);
        return true;
    }
    if (!inp->is_array()) return false;

    auto ensure_assistant_msg = [&]() -> ChatMessage& {
        if (req.messages.empty() || req.messages.back().role != "assistant") {
            req.messages.emplace_back("assistant", "");
        }
        return req.messages.back();
    };

    for (const auto& item : inp->arr) {
        if (item.is_string()) {
            req.messages.emplace_back("user", item.str);
            continue;
        }
        if (!item.is_object()) continue;
        std::string tp = item.find("type") ? item.find("type")->as_string() : "";

        if (tp == "function_call") {
            ToolCallSpec spec;
            if (const auto* cid = item.find("call_id"); cid && cid->is_string() && !cid->str.empty()) {
                spec.id = cid->str;
            } else if (const auto* id = item.find("id"); id && id->is_string()) {
                spec.id = id->str;
            }
            if (const auto* nm = item.find("name"); nm && nm->is_string()) spec.name = nm->str;
            if (const auto* args = item.find("arguments")) {
                spec.arguments_json = args->is_string() ? args->str : args->dump();
            } else {
                spec.arguments_json = "{}";
            }
            if (!spec.name.empty()) {
                ensure_assistant_msg().tool_calls.push_back(std::move(spec));
            }
        } else if (tp == "function_call_output") {
            ChatMessage tm;
            tm.role = "tool";
            if (const auto* cid = item.find("call_id"); cid && cid->is_string()) {
                tm.tool_call_id = cid->str;
            }
            tm.content = extract_text_content(item.find("output"));
            req.messages.push_back(std::move(tm));
        } else if (tp == "reasoning") {
            std::string rtext;
            if (const auto* rc = item.find("content"); rc && !rc->is_null()) {
                rtext = extract_text_content(rc);
                if (rtext.empty() && rc->is_array()) {
                    for (const auto& p : rc->arr) {
                        if (p.is_object()) {
                            if (const auto* tx = p.find("text"); tx && tx->is_string()) rtext += tx->str;
                        }
                    }
                }
            }
            if (rtext.empty()) {
                if (const auto* sm = item.find("summary"); sm && sm->is_array()) {
                    for (const auto& p : sm->arr) {
                        if (p.is_object()) {
                            if (const auto* tx = p.find("text"); tx && tx->is_string()) rtext += tx->str;
                        }
                    }
                }
            }
            if (!rtext.empty()) {
                auto& am = ensure_assistant_msg();
                am.reasoning += rtext;
            }
        } else if (tp == "item_reference") {
            continue;
        } else {
            // "message" or untyped role/content object
            std::string role = item.find("role") ? item.find("role")->as_string() : "user";
            if (role == "developer") role = "system";
            std::string text = extract_text_content(item.find("content"));
            if (role == "assistant" && !req.messages.empty() && req.messages.back().role == "assistant" &&
                req.messages.back().content.empty() && req.messages.back().tool_calls.empty()) {
                req.messages.back().content = std::move(text);
            } else {
                req.messages.emplace_back(std::move(role), std::move(text));
            }
        }
    }
    return !req.messages.empty();
}

// Convert a Qwen4 XML parameter string into a schema-typed JsonValue so TypeBox (Pi) and Zod (OpenCode) validate cleanly.
static JsonValue coerce_param_value(const std::string& raw, const std::string& schema_type) {
    if (schema_type == "string") {
        return JsonValue::make_string(raw);
    }
    std::string trimmed = trim_ws(raw);
    if (schema_type == "integer" || schema_type == "number" ||
        schema_type == "boolean" || schema_type == "array" || schema_type == "object") {
        JsonValue parsed;
        if (!trimmed.empty() && JsonValue::parse(trimmed, parsed)) {
            return parsed;
        }
        return JsonValue::make_string(raw);
    }
    // Untyped parameter: parse structured JSON / bool / null / clean numbers, keep everything else as string
    if (!trimmed.empty()) {
        char c0 = trimmed[0];
        if (c0 == '{' || c0 == '[' || trimmed == "true" || trimmed == "false" || trimmed == "null" ||
            c0 == '-' || (c0 >= '0' && c0 <= '9')) {
            JsonValue parsed;
            if (JsonValue::parse(trimmed, parsed)) {
                return parsed;
            }
        }
    }
    return JsonValue::make_string(raw);
}

// Parse one Qwen4 <tool_call>...</tool_call> body (supports official XML format and JSON fallback).
static bool parse_qwen4_tool_call(const std::string& body,
                                  const ToolSchemaMap& schemas,
                                  const std::string& call_id,
                                  ParsedToolCall& out) {
    out.id = call_id;
    out.name.clear();
    out.arguments_json = "{}";

    // 1. Official Qwen4 XML format: <function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>
    size_t fn_pos = body.find("<function=");
    if (fn_pos != std::string::npos) {
        size_t name_start = fn_pos + 10;
        size_t name_end = body.find('>', name_start);
        if (name_end == std::string::npos) return false;
        out.name = trim_ws(body.substr(name_start, name_end - name_start));
        if (out.name.empty()) return false;

        const ParamTypeMap* pmap = nullptr;
        auto sit = schemas.find(out.name);
        if (sit != schemas.end()) pmap = &sit->second;

        size_t fn_close = body.find("</function>", name_end + 1);
        size_t limit = (fn_close != std::string::npos) ? fn_close : body.size();

        JsonValue args_obj = JsonValue::make_object();
        size_t pos = name_end + 1;
        while (pos < limit) {
            size_t p_start = body.find("<parameter=", pos);
            if (p_start == std::string::npos || p_start >= limit) break;
            size_t k_start = p_start + 11;
            size_t k_end = body.find('>', k_start);
            if (k_end == std::string::npos || k_end >= limit) break;
            std::string pkey = trim_ws(body.substr(k_start, k_end - k_start));

            size_t v_start = k_end + 1;
            size_t p_close = body.find("</parameter>", v_start);
            if (p_close == std::string::npos || p_close > limit) {
                p_close = limit;
            }
            std::string pval = body.substr(v_start, p_close - v_start);
            // Strip the single template newline after <parameter=k> and before </parameter>
            if (!pval.empty() && pval.front() == '\n') pval.erase(0, 1);
            if (!pval.empty() && pval.back() == '\n') pval.pop_back();

            std::string stype;
            if (pmap) {
                auto pit = pmap->find(pkey);
                if (pit != pmap->end()) stype = pit->second;
            }
            args_obj.set(pkey, coerce_param_value(pval, stype));
            pos = (p_close < limit) ? (p_close + 12) : limit;
        }
        out.arguments_json = args_obj.dump();
        return true;
    }

    // 2. Fallback JSON format: {"name": "...", "arguments": {...}}
    std::string trimmed = trim_ws(body);
    JsonValue jv;
    if (JsonValue::parse(trimmed, jv) && jv.is_object()) {
        if (const auto* nm = jv.find("name"); nm && nm->is_string() && !nm->str.empty()) {
            out.name = nm->str;
            if (const auto* args = jv.find("arguments")) {
                out.arguments_json = args->is_string() ? args->str : args->dump();
            }
            return true;
        }
    }
    return false;
}

static bool send_all(int fd, const void* data, size_t len) {
    const char* p = (const char*)data;
    while (len > 0) {
        ssize_t n = send(fd, p, len, 0);
        if (n <= 0) return false;
        p += n;
        len -= (size_t)n;
    }
    return true;
}

static void send_json(int fd, int status, const std::string& json) {
    const char* reason = (status == 200) ? "OK"
        : (status == 400 ? "Bad Request"
            : (status == 403 ? "Forbidden"
                : (status == 503 ? "Service Unavailable" : "Not Found")));
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << reason << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "Content-Length: " << json.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << json;
    std::string resp = oss.str();
    send_all(fd, resp.data(), resp.size());
}

static void send_api_error(int cfd, int status, bool is_anth, const std::string& msg) {
    std::string escaped = JsonValue::escape_string(msg);
    send_json(cfd, status, is_anth
        ? "{\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\",\"message\":\"" + escaped + "\"}}"
        : "{\"error\":{\"message\":\"" + escaped + "\",\"type\":\"invalid_request_error\"}}");
}

// Read full HTTP/1.1 request supporting both Content-Length and Transfer-Encoding: chunked.
static bool read_http_request(int cfd, std::string& req_line, std::string& body, std::string& host_hdr) {
    host_hdr.clear();
    std::string raw;
    char buf[16384];
    size_t header_end = std::string::npos;
    bool is_chunked = false;
    bool has_cl = false;
    size_t content_len = 0;

    while (header_end == std::string::npos) {
        ssize_t n = recv(cfd, buf, sizeof(buf), 0);
        if (n <= 0) return false;
        raw.append(buf, (size_t)n);
        header_end = raw.find("\r\n\r\n");
        if (raw.size() > 64 * 1024 * 1024) return false;
    }

    std::string hdrs = raw.substr(0, header_end);
    size_t first_crlf = hdrs.find("\r\n");
    req_line = (first_crlf == std::string::npos) ? hdrs : hdrs.substr(0, first_crlf);

    // Parse headers case-insensitively
    bool expect_100 = false;
    size_t pos = (first_crlf == std::string::npos) ? hdrs.size() : first_crlf + 2;
    while (pos < hdrs.size()) {
        size_t eol = hdrs.find("\r\n", pos);
        if (eol == std::string::npos) eol = hdrs.size();
        std::string line = hdrs.substr(pos, eol - pos);
        size_t colon = line.find(':');
        if (colon != std::string::npos) {
            std::string hname = to_lower_ascii(trim_ws(line.substr(0, colon)));
            std::string hval = to_lower_ascii(trim_ws(line.substr(colon + 1)));
            if (hname == "content-length") {
                has_cl = true;
                content_len = (size_t)std::strtoull(hval.c_str(), nullptr, 10);
            } else if (hname == "transfer-encoding" && hval.find("chunked") != std::string::npos) {
                is_chunked = true;
            } else if (hname == "expect" && hval.find("100-continue") != std::string::npos) {
                expect_100 = true;
            } else if (hname == "host") {
                host_hdr = hval;
            }
        }
        pos = eol + 2;
    }

    if (expect_100) {
        const char* cont = "HTTP/1.1 100 Continue\r\n\r\n";
        send_all(cfd, cont, std::strlen(cont));
    }

    std::string rem = raw.substr(header_end + 4);
    if (is_chunked) {
        body.clear();
        size_t cur = 0;
        while (true) {
            size_t line_end = rem.find("\r\n", cur);
            while (line_end == std::string::npos) {
                ssize_t n = recv(cfd, buf, sizeof(buf), 0);
                if (n <= 0) return true;
                rem.append(buf, (size_t)n);
                line_end = rem.find("\r\n", cur);
            }
            std::string sz_str = trim_ws(rem.substr(cur, line_end - cur));
            size_t semi = sz_str.find(';');
            if (semi != std::string::npos) sz_str.resize(semi);
            size_t chunk_sz = (size_t)std::strtoull(sz_str.c_str(), nullptr, 16);
            cur = line_end + 2;
            if (chunk_sz == 0) break;
            while (rem.size() < cur + chunk_sz + 2) {
                ssize_t n = recv(cfd, buf, sizeof(buf), 0);
                if (n <= 0) return true;
                rem.append(buf, (size_t)n);
            }
            body.append(rem, cur, chunk_sz);
            cur += chunk_sz + 2;
        }
        return true;
    }

    if (has_cl) {
        while (rem.size() < content_len) {
            ssize_t n = recv(cfd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            rem.append(buf, (size_t)n);
        }
        body = rem.substr(0, std::min(rem.size(), content_len));
    } else {
        body = std::move(rem);
    }
    return true;
}

static std::string make_usage_json(const GenMetrics& m) {
    std::ostringstream u;
    u << "{\"prompt_tokens\":" << m.prompt_tokens
      << ",\"completion_tokens\":" << m.generated_tokens
      << ",\"total_tokens\":" << (m.prompt_tokens + m.generated_tokens)
      << ",\"prompt_tokens_details\":{\"cached_tokens\":" << m.cached_prefix_tokens << "}}";
    return u.str();
}

static ChatFormatOptions build_format_options(const ChatRequest& req) {
    ChatFormatOptions opts;
    opts.add_generation_prompt = true;
    opts.reasoning_effort = !req.reasoning_effort.empty() ? req.reasoning_effort : (req.enable_thinking ? "high" : "off");
    opts.tools_json = req.tools_json;
    opts.forced_tool_name = req.forced_tool_name;
    return opts;
}

static JsonValue make_tool_call_json_openai(const ParsedToolCall& call, std::optional<size_t> index = {},
                                           bool arguments_only = false) {
    JsonValue object = JsonValue::make_object();
    JsonValue function = JsonValue::make_object();
    if (index) object.set("index", JsonValue::make_number(*index));
    if (!arguments_only) {
        object.set("id", JsonValue::make_string(call.id));
        object.set("type", JsonValue::make_string("function"));
        function.set("name", JsonValue::make_string(call.name));
    }
    function.set("arguments", JsonValue::make_string(index && !arguments_only ? "" : call.arguments_json));
    object.set("function", std::move(function));
    return object;
}

static JsonValue make_tool_use_json_anth(const ParsedToolCall& call, bool streaming = false) {
    JsonValue object = JsonValue::make_object();
    object.set("type", JsonValue::make_string("tool_use"));
    object.set("id", JsonValue::make_string(call.id));
    object.set("name", JsonValue::make_string(call.name));
    JsonValue input;
    if (streaming || !JsonValue::parse(call.arguments_json, input) || !input.is_object()) {
        input = JsonValue::make_object();
    }
    object.set("input", std::move(input));
    return object;
}

static std::string make_anth_usage(int output, std::optional<int64_t> uncached_input,
                                   std::optional<int64_t> cache_read = {},
                                   std::optional<int64_t> cache_create = {}) {
    std::string usage = "{";
    if (uncached_input) usage += "\"input_tokens\":" + std::to_string(*uncached_input) + ",";
    if (cache_create) usage += "\"cache_creation_input_tokens\":" + std::to_string(*cache_create) + ",";
    if (cache_read) usage += "\"cache_read_input_tokens\":" + std::to_string(*cache_read) + ",";
    usage += "\"output_tokens\":" + std::to_string(output);
    return usage + "}";
}

static std::string make_anth_delta_event(int index, const char* type, const char* field,
                                         const std::string& value) {
    return "{\"type\":\"content_block_delta\",\"index\":" + std::to_string(index)
        + ",\"delta\":{\"type\":\"" + type + "\",\"" + field + "\":\""
        + JsonValue::escape_string(value) + "\"}}";
}

static JsonValue make_anth_content_block(const char* type, const std::string& content) {
    JsonValue block = JsonValue::make_object();
    block.set("type", JsonValue::make_string(type));
    block.set(type, JsonValue::make_string(content));
    return block;
}

static JsonValue make_responses_reasoning_item(const std::string& item_id, const std::string& status,
                                               const std::string& text) {
    JsonValue item = JsonValue::make_object();
    item.set("id", JsonValue::make_string(item_id));
    item.set("type", JsonValue::make_string("reasoning"));
    item.set("status", JsonValue::make_string(status));
    item.set("summary", JsonValue::make_array());
    JsonValue content = JsonValue::make_array();
    if (!text.empty()) {
        JsonValue part = JsonValue::make_object();
        part.set("type", JsonValue::make_string("reasoning_text"));
        part.set("text", JsonValue::make_string(text));
        content.arr.push_back(std::move(part));
    }
    item.set("content", std::move(content));
    return item;
}

static JsonValue make_responses_message_item(const std::string& item_id, const std::string& status,
                                             const std::string& text) {
    JsonValue item = JsonValue::make_object();
    item.set("id", JsonValue::make_string(item_id));
    item.set("type", JsonValue::make_string("message"));
    item.set("role", JsonValue::make_string("assistant"));
    item.set("status", JsonValue::make_string(status));
    JsonValue content = JsonValue::make_array();
    if (status == "completed" || !text.empty()) {
        JsonValue part = JsonValue::make_object();
        part.set("type", JsonValue::make_string("output_text"));
        part.set("text", JsonValue::make_string(text));
        part.set("annotations", JsonValue::make_array());
        content.arr.push_back(std::move(part));
    }
    item.set("content", std::move(content));
    return item;
}

static JsonValue make_responses_func_call_item(const std::string& item_id, const std::string& status,
                                               const ParsedToolCall& call, bool empty_args = false) {
    JsonValue item = JsonValue::make_object();
    item.set("id", JsonValue::make_string(item_id));
    item.set("type", JsonValue::make_string("function_call"));
    item.set("status", JsonValue::make_string(status));
    item.set("call_id", JsonValue::make_string(call.id));
    item.set("name", JsonValue::make_string(call.name));
    item.set("arguments", JsonValue::make_string(empty_args ? "" : call.arguments_json));
    return item;
}

static JsonValue make_responses_usage_json(const GenMetrics& m, int reasoning_tokens) {
    JsonValue u = JsonValue::make_object();
    u.set("input_tokens", JsonValue::make_number((double)m.prompt_tokens));
    JsonValue itd = JsonValue::make_object();
    itd.set("cached_tokens", JsonValue::make_number((double)m.cached_prefix_tokens));
    u.set("input_tokens_details", std::move(itd));
    u.set("output_tokens", JsonValue::make_number((double)m.generated_tokens));
    JsonValue otd = JsonValue::make_object();
    otd.set("reasoning_tokens", JsonValue::make_number((double)reasoning_tokens));
    u.set("output_tokens_details", std::move(otd));
    u.set("total_tokens", JsonValue::make_number((double)(m.prompt_tokens + m.generated_tokens)));
    return u;
}

static JsonValue make_responses_object(const std::string& cid, int64_t created_at, const std::string& model,
                                       const std::string& status, JsonValue output_arr,
                                       const std::string& output_text,
                                       std::optional<JsonValue> usage = {},
                                       bool incomplete_max_tokens = false) {
    JsonValue resp = JsonValue::make_object();
    resp.set("id", JsonValue::make_string(cid));
    resp.set("object", JsonValue::make_string("response"));
    resp.set("created_at", JsonValue::make_number((double)created_at));
    resp.set("status", JsonValue::make_string(status));
    resp.set("error", JsonValue::make_null());
    if (incomplete_max_tokens) {
        JsonValue inc = JsonValue::make_object();
        inc.set("reason", JsonValue::make_string("max_output_tokens"));
        resp.set("incomplete_details", std::move(inc));
    } else {
        resp.set("incomplete_details", JsonValue::make_null());
    }
    resp.set("model", JsonValue::make_string(model));
    resp.set("output", std::move(output_arr));
    resp.set("output_text", JsonValue::make_string(output_text));
    if (usage) resp.set("usage", std::move(*usage));
    else resp.set("usage", JsonValue::make_null());
    return resp;
}

struct PrevResponseStore {
    static constexpr size_t kMaxEntries = 32;
    std::deque<std::string> order;
    std::unordered_map<std::string, std::vector<ChatMessage>> entries;

    void put(const std::string& id, std::vector<ChatMessage> msgs) {
        if (entries.find(id) == entries.end()) {
            if (order.size() >= kMaxEntries) {
                entries.erase(order.front());
                order.pop_front();
            }
            order.push_back(id);
        }
        entries[id] = std::move(msgs);
    }

    const std::vector<ChatMessage>* get(const std::string& id) const {
        auto it = entries.find(id);
        return it == entries.end() ? nullptr : &it->second;
    }
};

} // namespace

int run_http_server(Qwen4Engine& engine, const ServerConfig& cfg) {
    std::signal(SIGPIPE, SIG_IGN);

    int srv = -1;
    bool from_launchd = false;
    {
        int* fds = nullptr;
        size_t cnt = 0;
        if (launch_activate_socket("Listeners", &fds, &cnt) == 0 && cnt > 0 && fds) {
            srv = fds[0];
            for (size_t i = 1; i < cnt; ++i) close(fds[i]);
            std::free(fds);
            from_launchd = true;
        }
    }
    if (srv < 0) {
        srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { perror("socket"); return 1; }
        int opt = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)cfg.port);
        inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr);

        if (bind(srv, (sockaddr*)&addr, sizeof(addr)) != 0) {
            perror("bind");
            close(srv);
            return 1;
        }
        if (listen(srv, 16) != 0) {
            perror("listen");
            close(srv);
            return 1;
        }
    }

    fprintf(stderr, "[server] OpenAI (/v1/chat/completions, /v1/responses) & Anthropic (/v1/messages) APIs listening on http://%s:%d%s%s\n",
            cfg.host.c_str(), cfg.port,
            from_launchd ? " (launchd socket)" : "",
            cfg.idle_exit_seconds > 0 ? (" (idle-exit=" + std::to_string(cfg.idle_exit_seconds) + "s)").c_str() : "");

    std::atomic<uint64_t> req_seq{0};
    std::mutex infer_mu;
    std::atomic<int> active_infer{0};
    std::atomic<int> active_workers{0};
    std::atomic<bool> generated_flag{false};
    auto now_epoch_ms = []() -> int64_t {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    };
    std::atomic<int64_t> last_activity_ms{now_epoch_ms()};
    PrevResponseStore prev_responses;

    const bool loopback_only = (cfg.host == "127.0.0.1" || cfg.host == "localhost" || cfg.host == "::1");
    auto is_allowed_host = [&](const std::string& h) -> bool {
        if (!loopback_only || h.empty()) return true;
        std::string name = h;
        if (!name.empty() && name.front() == '[') {
            size_t rb = name.find(']');
            if (rb != std::string::npos) name = name.substr(0, rb + 1);
        } else {
            size_t col = name.rfind(':');
            if (col != std::string::npos) name = name.substr(0, col);
        }
        return name == "127.0.0.1" || name == "localhost" || name == "[::1]";
    };

    auto handle_client = [&](int cfd) {
        struct WorkerGuard {
            int fd;
            std::atomic<int>& count;
            std::atomic<int64_t>& last_ms;
            int64_t (*clock_fn)();
            ~WorkerGuard() {
                if (fd >= 0) close(fd);
                last_ms.store(clock_fn(), std::memory_order_relaxed);
                count.fetch_sub(1, std::memory_order_relaxed);
            }
        } wguard{cfd, active_workers, last_activity_ms, +[]() -> int64_t {
            return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count();
        }};
        last_activity_ms.store(now_epoch_ms(), std::memory_order_relaxed);

        timeval timeout{30, 0};
        setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout));

        std::string req_line, body, host_hdr;
        if (!read_http_request(cfd, req_line, body, host_hdr)) return;
        if (!is_allowed_host(host_hdr)) {
            send_json(cfd, 403, "{\"error\":{\"message\":\"forbidden host header\"}}");
            return;
        }

        if (req_line.rfind("OPTIONS ", 0) == 0) {
            const char* cors =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
                "Access-Control-Allow-Headers: *\r\n"
                "Connection: close\r\n\r\n";
            send_all(cfd, cors, std::strlen(cors));
            return;
        }

        if (req_line.rfind("GET /health", 0) == 0) {
            bool busy = active_infer.load(std::memory_order_relaxed) > 0;
            send_json(cfd, 200, std::string("{\"status\":\"ok\",\"model\":\"qwen4-35b-a3b\",\"busy\":")
                + (busy ? "true}" : "false}"));
            return;
        }

        if (req_line.rfind("GET /v1/models/", 0) == 0) {
            send_json(cfd, 200, "{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"qwen4-metal\"}");
            return;
        }

        if (req_line.rfind("GET /v1/models", 0) == 0 || req_line.rfind("GET /models", 0) == 0) {
            std::string json = "{\"object\":\"list\",\"data\":[{\"id\":\"qwen4-35b-a3b\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"qwen4-metal\"}";
            for (const auto& ln : cfg.advertised_loras) {
                json += ",{\"id\":\"qwen4-35b-a3b+" + JsonValue::escape_string(ln)
                     + "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"qwen4-metal\"}";
            }
            json += "]}";
            send_json(cfd, 200, json);
            return;
        }

        if (req_line.rfind("POST /tokenize", 0) == 0) {
            JsonValue root;
            if (!JsonValue::parse(body, root) || !root.is_object()) {
                send_json(cfd, 400, "{\"error\":{\"message\":\"invalid json body\"}}");
                return;
            }
            const JsonValue* cv = root.find("content");
            if (!cv) cv = root.find("text");
            if (!cv || !cv->is_string()) {
                send_json(cfd, 400, "{\"error\":{\"message\":\"missing content string\"}}");
                return;
            }
            const JsonValue* spv = root.find("add_special");
            bool add_special = (spv && spv->is_bool()) ? spv->b : false;
            std::vector<int32_t> ids = engine.tokenizer().encode(cv->str, add_special);
            JsonValue out = JsonValue::make_object();
            JsonValue arr = JsonValue::make_array();
            arr.arr.reserve(ids.size());
            for (int32_t id : ids) arr.arr.push_back(JsonValue::make_number((double)id));
            out.set("tokens", std::move(arr));
            out.set("count", JsonValue::make_number((double)ids.size()));
            send_json(cfd, 200, out.dump());
            return;
        }

        if (req_line.rfind("POST /detokenize", 0) == 0) {
            JsonValue root;
            if (!JsonValue::parse(body, root) || !root.is_object()) {
                send_json(cfd, 400, "{\"error\":{\"message\":\"invalid json body\"}}");
                return;
            }
            const JsonValue* tv = root.find("tokens");
            if (!tv || !tv->is_array()) {
                send_json(cfd, 400, "{\"error\":{\"message\":\"missing tokens array\"}}");
                return;
            }
            std::vector<int32_t> ids;
            ids.reserve(tv->arr.size());
            for (const auto& el : tv->arr) {
                if (el.is_number()) ids.push_back((int32_t)el.num);
            }
            JsonValue out = JsonValue::make_object();
            out.set("content", JsonValue::make_string(engine.tokenizer().decode(ids)));
            send_json(cfd, 200, out.dump());
            return;
        }

        if (req_line.rfind("POST /v1/warm", 0) == 0 || req_line.rfind("POST /warm", 0) == 0) {
            JsonValue root;
            if (!JsonValue::parse(body, root) || !root.is_object()) {
                send_json(cfd, 400, "{\"error\":{\"message\":\"invalid json body\"}}");
                return;
            }
            std::vector<int32_t> ids;
            if (const JsonValue* pv = root.find("prompt"); pv && pv->is_string()) {
                ids = engine.tokenizer().encode(pv->str, true);
            } else if (const JsonValue* tv = root.find("text"); tv && tv->is_string()) {
                ids = engine.tokenizer().encode(tv->str, true);
            } else if (const JsonValue* mv = root.find("messages"); mv && mv->is_array()) {
                std::vector<ChatMessage> msgs;
                for (const auto& m : mv->arr) {
                    if (!m.is_object()) continue;
                    ChatMessage cm;
                    if (auto* r = m.find("role"); r && r->is_string()) cm.role = r->str;
                    if (auto* c = m.find("content"); c && c->is_string()) cm.content = c->str;
                    msgs.push_back(std::move(cm));
                }
                const JsonValue* thv = root.find("enable_thinking");
                bool th = (thv && thv->is_bool()) ? thv->b : cfg.default_thinking;
                ChatFormatOptions fopts;
                fopts.add_generation_prompt = false;
                fopts.reasoning_effort = th ? "high" : "off";
                ids = engine.tokenizer().encode_chat(msgs, fopts).tokens;
                // Trim trailing <|im_end|>\n + last token when warming a partial user message so BPE newline merges never bust prefix reuse.
                const JsonValue* partv = root.find("partial");
                if (partv && partv->is_bool() && partv->b && ids.size() >= 4) {
                    const auto im_end = engine.tokenizer().im_end_id();
                    if (ids.back() == 198 || ids.back() == im_end) ids.pop_back();
                    if (!ids.empty() && ids.back() == im_end) ids.pop_back();
                    if (!ids.empty()) ids.pop_back();
                }
            } else {
                send_json(cfd, 400, "{\"error\":{\"message\":\"missing prompt, text, or messages\"}}");
                return;
            }
            GenMetrics gm{};
            bool ok = false;
            {
                std::lock_guard<std::mutex> lk(infer_mu);
                active_infer.fetch_add(1, std::memory_order_relaxed);
                ok = engine.warm_tokens(ids, &gm);
                active_infer.fetch_sub(1, std::memory_order_relaxed);
            }
            if (!ok) {
                send_json(cfd, 500, "{\"error\":{\"message\":\"warm prefill failed\"}}");
                return;
            }
            double tok_s = (gm.prefill_ms > 0.0) ? ((gm.prompt_tokens - gm.cached_prefix_tokens) * 1000.0 / gm.prefill_ms) : 0.0;
            JsonValue out = JsonValue::make_object();
            out.set("tokens", JsonValue::make_number((double)gm.prompt_tokens));
            out.set("cached_tokens", JsonValue::make_number((double)gm.cached_prefix_tokens));
            out.set("prefill_ms", JsonValue::make_number(gm.prefill_ms));
            out.set("tok_per_sec", JsonValue::make_number(tok_s));
            out.set("stitch_cache", JsonValue::make_bool(engine.stitch_cache_enabled()));
            send_json(cfd, 200, out.dump());
            return;
        }

        const bool count_tokens = req_line.rfind("POST /v1/messages/count_tokens", 0) == 0 ||
                                  req_line.rfind("POST /messages/count_tokens", 0) == 0;
        const bool is_anthropic = (req_line.rfind("POST /v1/messages", 0) == 0 ||
                                   req_line.rfind("POST /messages", 0) == 0);
        const bool is_openai = (req_line.rfind("POST /v1/chat/completions", 0) == 0 ||
                                req_line.rfind("POST /chat/completions", 0) == 0);
        const bool is_responses = (req_line.rfind("POST /v1/responses", 0) == 0 ||
                                   req_line.rfind("POST /responses", 0) == 0);
        if (is_openai || is_anthropic || is_responses) {
            ChatRequest creq;
            creq.enable_thinking = cfg.default_thinking;
            bool parsed_ok = is_anthropic ? parse_anthropic_request(body, creq)
                : (is_responses ? parse_responses_request(body, creq) : parse_chat_request(body, creq));
            if (!parsed_ok) {
                if (!count_tokens) {
                    fprintf(stderr, "[req] 400 invalid %s request body (%zu bytes)\n",
                            is_anthropic ? "anthropic" : (is_responses ? "responses" : "openai"), body.size());
                }
                send_api_error(cfd, 400, is_anthropic, "invalid request body");
                return;
            }

            ChatFormatOptions fopts = build_format_options(creq);
            if (count_tokens) {
                EncodedChat encoded = engine.tokenizer().encode_chat(creq.messages, fopts);
                send_json(cfd, 200, "{\"input_tokens\":" + std::to_string(encoded.tokens.size()) + "}");
                return;
            }

            // Pre-encode outside the GPU lock when previous_response_id chaining is not used.
            EncodedChat encoded;
            if (!is_responses || creq.previous_response_id.empty()) {
                encoded = engine.tokenizer().encode_chat(creq.messages, fopts);
            }
            if (disconnected(cfd)) return;

            std::unique_lock<std::mutex> infer_lk(infer_mu);
            if (disconnected(cfd)) return;
            struct InferGuard {
                std::atomic<int>& active;
                InferGuard(std::atomic<int>& a) : active(a) { active.fetch_add(1, std::memory_order_relaxed); }
                ~InferGuard() { active.fetch_sub(1, std::memory_order_relaxed); }
            } iguard(active_infer);

            if (is_responses && !creq.previous_response_id.empty()) {
                if (const auto* prev = prev_responses.get(creq.previous_response_id)) {
                    std::vector<ChatMessage> merged;
                    merged.reserve(prev->size() + creq.messages.size());
                    const bool new_has_sys = !creq.messages.empty() && creq.messages.front().role == "system";
                    if (new_has_sys) merged.push_back(creq.messages.front());
                    for (size_t i = 0; i < prev->size(); ++i) {
                        if (new_has_sys && i == 0 && (*prev)[i].role == "system") continue;
                        merged.push_back((*prev)[i]);
                    }
                    for (size_t i = new_has_sys ? 1 : 0; i < creq.messages.size(); ++i) {
                        merged.push_back(creq.messages[i]);
                    }
                    creq.messages = std::move(merged);
                }
                encoded = engine.tokenizer().encode_chat(creq.messages, fopts);
            }
            const bool think_enabled = (fopts.reasoning_effort != "off");

            SamplingParams sp;
            sp.temp = creq.temperature;
            sp.top_p = creq.top_p;
            sp.min_p = creq.min_p;
            sp.think_temp = creq.think_temperature;
            sp.han_damp = creq.han_damp;
            sp.presence_penalty = creq.presence_penalty;
            sp.frequency_penalty = creq.frequency_penalty;
            sp.top_k = creq.top_k;
            sp.max_tokens = creq.max_tokens;
            sp.think_budget_tokens = creq.think_budget_tokens;
            if (sp.think_budget_tokens == 0 && think_enabled && fopts.reasoning_effort == "low") {
                sp.think_budget_tokens = 2048;
            }
            sp.mtp_draft = cfg.default_mtp_draft;
            sp.pinned_boundary = encoded.pinned_boundary;
            sp.cache_breakpoints = creq.cache_bp_msgs;
            if (cfg.lora_resolver) {
                size_t plus = creq.model.find('+');
                if (plus != std::string::npos && plus + 1 < creq.model.size()) {
                    std::string spec = creq.model.substr(plus + 1);
                    std::vector<std::pair<std::string, float>> ov;
                    if (!cfg.lora_resolver(spec, ov)) {
                        send_api_error(cfd, 400, is_anthropic, "unknown LoRA in model '" + creq.model + "'");
                        return;
                    }
                    sp.has_lora_overrides = true;
                    sp.lora_overrides = std::move(ov);
                }
            }
            if (!creq.prediction_text.empty()) {
                sp.prediction_tokens = engine.tokenizer().encode(creq.prediction_text, false);
            }
            sp.json_mode = creq.json_mode;
            sp.json_allowed_keys = creq.json_allowed_keys;

            uint64_t rnum = ++req_seq;
            auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
                std::chrono::system_clock::now().time_since_epoch()).count();
            std::string cid = (is_anthropic ? "msg_" : (is_responses ? "resp_" : "chatcmpl-"))
                + std::to_string(now_s) + "_" + std::to_string(rnum);
            std::string esc_model = JsonValue::escape_string(creq.model);

            fprintf(stderr, "[req #%llu %s] start: prompt=%zu tools=%zu temp=%.2f stream=%d\n",
                    (unsigned long long)rnum,
                    is_anthropic ? "anthropic" : (is_responses ? "responses" : "openai"),
                    encoded.tokens.size(), creq.tools_json.size(), sp.temp, creq.stream ? 1 : 0);

            auto pf_start = std::chrono::steady_clock::now();
            auto pf_last_log = pf_start;
            sp.on_prefill = [&](size_t done, size_t total) -> bool {
                if (disconnected(cfd)) {
                    fprintf(stderr, "[req #%llu] client disconnected during prefill (%zu/%zu)\n",
                            (unsigned long long)rnum, done, total);
                    return false;
                }
                auto now = std::chrono::steady_clock::now();
                double since_log = std::chrono::duration<double>(now - pf_last_log).count();
                if (total >= 1024 && since_log >= 2.0 && done < total) {
                    double elapsed = std::chrono::duration<double>(now - pf_start).count();
                    double pct = 100.0 * (double)done / (double)total;
                    double tps = elapsed > 0.0 ? ((double)done / elapsed) : 0.0;
                    fprintf(stderr, "[req #%llu] prefill: %zu/%zu (%.0f%%, %.0f tok/s)\n",
                            (unsigned long long)rnum, done, total, pct, tps);
                    pf_last_log = now;
                    if (creq.stream) {
                        const char* ka = ": prefill\n\n";
                        if (!send_all(cfd, ka, std::strlen(ka))) return false;
                    }
                }
                return true;
            };

            // Track generation parsing state for BOTH sync and streaming modes
            bool in_think = think_enabled;
            bool in_tool_call = (!think_enabled && !creq.forced_tool_name.empty());
            std::string tool_buf = in_tool_call ? ("\n<function=" + creq.forced_tool_name + ">\n") : "";
            std::string acc_reasoning;
            std::string acc_content;
            std::vector<ParsedToolCall> parsed_calls;
            bool hit_stop_seq = false;
            bool client_alive = true;

            const int32_t tok_think_start = engine.tokenizer().think_id();
            const int32_t tok_think_end   = engine.tokenizer().think_end_id();
            const int32_t tok_tc_start    = engine.tokenizer().tool_call_id();
            const int32_t tok_tc_end      = engine.tokenizer().tool_call_end_id();

            auto send_sse_chunk = [&](const std::string& choices_and_usage) -> bool {
                std::string chunk = "data: {\"id\":\"" + cid + "\",\"object\":\"chat.completion.chunk\",\"created\":"
                    + std::to_string(now_s) + ",\"model\":\"" + esc_model
                    + "\",\"choices\":" + choices_and_usage + "}\n\n";
                return send_all(cfd, chunk.data(), chunk.size());
            };
            auto send_sse_delta = [&](const std::string& delta_json, const char* finish_reason) {
                return send_sse_chunk("[{\"index\":0,\"delta\":" + delta_json + ",\"finish_reason\":"
                    + (finish_reason ? (std::string("\"") + finish_reason + "\"") : "null") + "}]");
            };

            // Anthropic SSE content-block state machine (0=none, 1=thinking, 2=text)
            int anth_block_idx = 0;
            int anth_open_kind = 0;
            auto send_anth_event = [&](const char* ev, const std::string& data_json) -> bool {
                std::string frame = std::string("event: ") + ev + "\ndata: " + data_json + "\n\n";
                return send_all(cfd, frame.data(), frame.size());
            };
            auto send_anth_block_start = [&](int index, const JsonValue& block) {
                return send_anth_event("content_block_start",
                    "{\"type\":\"content_block_start\",\"index\":" + std::to_string(index)
                    + ",\"content_block\":" + block.dump() + "}");
            };
            auto send_anth_block_stop = [&](int index) {
                return send_anth_event("content_block_stop",
                    "{\"type\":\"content_block_stop\",\"index\":" + std::to_string(index) + "}");
            };
            auto close_anth_block = [&]() -> bool {
                if (anth_open_kind == 0) return true;
                bool ok = send_anth_block_stop(anth_block_idx++);
                anth_open_kind = 0;
                return ok;
            };
            auto ensure_anth_block = [&](int kind) -> bool {
                if (anth_open_kind == kind) return true;
                if (!close_anth_block()) return false;
                anth_open_kind = kind;
                return send_anth_block_start(anth_block_idx, make_anth_content_block(kind == 1 ? "thinking" : "text", ""));
            };
            auto send_anth_delta = [&](int index, const char* type, const char* field, const std::string& value) {
                return send_anth_event("content_block_delta", make_anth_delta_event(index, type, field, value));
            };

            // OpenAI Responses API SSE state machine (0=none, 1=reasoning, 2=message)
            int resp_seq_num = 0;
            int resp_out_idx = 0;
            int resp_open_kind = 0;
            const std::string resp_rs_id = "rs_" + std::to_string(rnum);
            const std::string resp_msg_id = "msg_" + std::to_string(rnum);
            int reasoning_tokens = 0;

            auto send_resp_event = [&](const char* ev, JsonValue payload) -> bool {
                payload.set("type", JsonValue::make_string(ev));
                payload.set("sequence_number", JsonValue::make_number((double)(resp_seq_num++)));
                std::string frame = std::string("event: ") + ev + "\ndata: " + payload.dump() + "\n\n";
                return send_all(cfd, frame.data(), frame.size());
            };
            auto close_resp_item = [&]() -> bool {
                if (resp_open_kind == 0) return true;
                const int oi = resp_out_idx++;
                const int kind = resp_open_kind;
                resp_open_kind = 0;
                if (kind == 1) {
                    JsonValue td = JsonValue::make_object();
                    td.set("item_id", JsonValue::make_string(resp_rs_id));
                    td.set("output_index", JsonValue::make_number((double)oi));
                    td.set("content_index", JsonValue::make_number(0));
                    td.set("text", JsonValue::make_string(acc_reasoning));
                    if (!send_resp_event("response.reasoning_text.done", std::move(td))) return false;
                    JsonValue part = JsonValue::make_object();
                    part.set("type", JsonValue::make_string("reasoning_text"));
                    part.set("text", JsonValue::make_string(acc_reasoning));
                    JsonValue cpd = JsonValue::make_object();
                    cpd.set("item_id", JsonValue::make_string(resp_rs_id));
                    cpd.set("output_index", JsonValue::make_number((double)oi));
                    cpd.set("content_index", JsonValue::make_number(0));
                    cpd.set("part", std::move(part));
                    if (!send_resp_event("response.content_part.done", std::move(cpd))) return false;
                    JsonValue oid = JsonValue::make_object();
                    oid.set("output_index", JsonValue::make_number((double)oi));
                    oid.set("item", make_responses_reasoning_item(resp_rs_id, "completed", acc_reasoning));
                    return send_resp_event("response.output_item.done", std::move(oid));
                }
                JsonValue td = JsonValue::make_object();
                td.set("item_id", JsonValue::make_string(resp_msg_id));
                td.set("output_index", JsonValue::make_number((double)oi));
                td.set("content_index", JsonValue::make_number(0));
                td.set("text", JsonValue::make_string(acc_content));
                if (!send_resp_event("response.output_text.done", std::move(td))) return false;
                JsonValue part = JsonValue::make_object();
                part.set("type", JsonValue::make_string("output_text"));
                part.set("text", JsonValue::make_string(acc_content));
                part.set("annotations", JsonValue::make_array());
                JsonValue cpd = JsonValue::make_object();
                cpd.set("item_id", JsonValue::make_string(resp_msg_id));
                cpd.set("output_index", JsonValue::make_number((double)oi));
                cpd.set("content_index", JsonValue::make_number(0));
                cpd.set("part", std::move(part));
                if (!send_resp_event("response.content_part.done", std::move(cpd))) return false;
                JsonValue oid = JsonValue::make_object();
                oid.set("output_index", JsonValue::make_number((double)oi));
                oid.set("item", make_responses_message_item(resp_msg_id, "completed", acc_content));
                return send_resp_event("response.output_item.done", std::move(oid));
            };
            auto ensure_resp_item = [&](int kind) -> bool {
                if (resp_open_kind == kind) return true;
                if (!close_resp_item()) return false;
                resp_open_kind = kind;
                const std::string& iid = (kind == 1) ? resp_rs_id : resp_msg_id;
                JsonValue added = JsonValue::make_object();
                added.set("output_index", JsonValue::make_number((double)resp_out_idx));
                added.set("item", kind == 1
                    ? make_responses_reasoning_item(iid, "in_progress", "")
                    : make_responses_message_item(iid, "in_progress", ""));
                if (!send_resp_event("response.output_item.added", std::move(added))) return false;
                JsonValue part = JsonValue::make_object();
                part.set("type", JsonValue::make_string(kind == 1 ? "reasoning_text" : "output_text"));
                part.set("text", JsonValue::make_string(""));
                if (kind == 2) part.set("annotations", JsonValue::make_array());
                JsonValue cpa = JsonValue::make_object();
                cpa.set("item_id", JsonValue::make_string(iid));
                cpa.set("output_index", JsonValue::make_number((double)resp_out_idx));
                cpa.set("content_index", JsonValue::make_number(0));
                cpa.set("part", std::move(part));
                return send_resp_event("response.content_part.added", std::move(cpa));
            };

            auto emit_tool_call_sse = [&](size_t idx, const ParsedToolCall& tc) -> bool {
                if (is_anthropic) {
                    if (!close_anth_block()) return false;
                    int bi = anth_block_idx++;
                    return send_anth_block_start(bi, make_tool_use_json_anth(tc, true))
                        && send_anth_delta(bi, "input_json_delta", "partial_json", tc.arguments_json)
                        && send_anth_block_stop(bi);
                }
                if (is_responses) {
                    if (!close_resp_item()) return false;
                    int oi = resp_out_idx++;
                    std::string fc_id = "fc_" + std::to_string(rnum) + "_" + std::to_string(idx);
                    JsonValue add = JsonValue::make_object();
                    add.set("output_index", JsonValue::make_number((double)oi));
                    add.set("item", make_responses_func_call_item(fc_id, "in_progress", tc, true));
                    if (!send_resp_event("response.output_item.added", std::move(add))) return false;
                    JsonValue ad = JsonValue::make_object();
                    ad.set("item_id", JsonValue::make_string(fc_id));
                    ad.set("output_index", JsonValue::make_number((double)oi));
                    ad.set("delta", JsonValue::make_string(tc.arguments_json));
                    if (!send_resp_event("response.function_call_arguments.delta", std::move(ad))) return false;
                    JsonValue adone = JsonValue::make_object();
                    adone.set("item_id", JsonValue::make_string(fc_id));
                    adone.set("output_index", JsonValue::make_number((double)oi));
                    adone.set("arguments", JsonValue::make_string(tc.arguments_json));
                    if (!send_resp_event("response.function_call_arguments.done", std::move(adone))) return false;
                    JsonValue idn = JsonValue::make_object();
                    idn.set("output_index", JsonValue::make_number((double)oi));
                    idn.set("item", make_responses_func_call_item(fc_id, "completed", tc, false));
                    return send_resp_event("response.output_item.done", std::move(idn));
                }
                auto send_tool_delta = [&](bool arguments_only) {
                    return send_sse_delta("{\"tool_calls\":[" +
                        make_tool_call_json_openai(tc, idx, arguments_only).dump() + "]}", nullptr);
                };
                return send_tool_delta(false) && send_tool_delta(true);
            };

            // Incremental XML -> JSON tool-call streamer: opens tool_use block right when <function=NAME> closes
            // and streams string parameter values live (avoiding 10-25 s freezes during large file edits).
            struct LiveToolState {
                enum Phase { WaitFunc, WaitParam, StreamString, BufferValue, Done } phase = WaitFunc;
                bool started = false;
                size_t call_idx = 0;
                int anth_bi = -1;
                int resp_oi = -1;
                std::string resp_item_id;
                std::string call_id;
                std::string func_name;
                std::string param_name;
                std::string param_type;
                std::string pending;
                bool need_comma = false;
                bool skip_leading_nl = false;
                std::string streamed_json;
                void reset() {
                    phase = WaitFunc;
                    started = false;
                    anth_bi = -1;
                    resp_oi = -1;
                    resp_item_id.clear();
                    call_id.clear();
                    func_name.clear();
                    param_name.clear();
                    param_type.clear();
                    pending.clear();
                    need_comma = false;
                    skip_leading_nl = false;
                    streamed_json.clear();
                }
            } live_tc;

            auto send_live_arg_delta = [&](const std::string& json_frag) -> bool {
                if (json_frag.empty()) return true;
                live_tc.streamed_json += json_frag;
                if (!creq.stream) return true;
                if (is_anthropic) {
                    return send_anth_delta(live_tc.anth_bi, "input_json_delta", "partial_json", json_frag);
                }
                if (is_responses) {
                    JsonValue ad = JsonValue::make_object();
                    ad.set("item_id", JsonValue::make_string(live_tc.resp_item_id));
                    ad.set("output_index", JsonValue::make_number((double)live_tc.resp_oi));
                    ad.set("delta", JsonValue::make_string(json_frag));
                    return send_resp_event("response.function_call_arguments.delta", std::move(ad));
                }
                ParsedToolCall tmp;
                tmp.arguments_json = json_frag;
                return send_sse_delta("{\"tool_calls\":[" +
                    make_tool_call_json_openai(tmp, live_tc.call_idx, true).dump() + "]}", nullptr);
            };

            auto feed_live_tool_piece = [&](const std::string& piece) -> bool {
                if (!creq.stream) return true;
                live_tc.pending += piece;
                for (;;) {
                    if (live_tc.phase == LiveToolState::WaitFunc) {
                        size_t fn_pos = live_tc.pending.find("<function=");
                        if (fn_pos == std::string::npos) return true;
                        size_t gt = live_tc.pending.find('>', fn_pos + 10);
                        if (gt == std::string::npos) return true;
                        std::string nm = trim_ws(live_tc.pending.substr(fn_pos + 10, gt - (fn_pos + 10)));
                        if (nm.empty()) return true;
                        live_tc.func_name = nm;
                        live_tc.call_idx = parsed_calls.size();
                        live_tc.call_id = (is_anthropic ? "toolu_" : "call_")
                            + std::to_string(rnum) + "_" + std::to_string(live_tc.call_idx);
                        live_tc.started = true;
                        live_tc.pending.erase(0, gt + 1);
                        live_tc.phase = LiveToolState::WaitParam;

                        ParsedToolCall hdr;
                        hdr.id = live_tc.call_id;
                        hdr.name = live_tc.func_name;
                        hdr.arguments_json = "";
                        if (is_anthropic) {
                            if (!close_anth_block()) { client_alive = false; return false; }
                            live_tc.anth_bi = anth_block_idx++;
                            if (!send_anth_block_start(live_tc.anth_bi, make_tool_use_json_anth(hdr, true))) {
                                client_alive = false; return false;
                            }
                        } else if (is_responses) {
                            if (!close_resp_item()) { client_alive = false; return false; }
                            live_tc.resp_oi = resp_out_idx++;
                            live_tc.resp_item_id = "fc_" + std::to_string(rnum) + "_" + std::to_string(live_tc.call_idx);
                            JsonValue add = JsonValue::make_object();
                            add.set("output_index", JsonValue::make_number((double)live_tc.resp_oi));
                            add.set("item", make_responses_func_call_item(live_tc.resp_item_id, "in_progress", hdr, true));
                            if (!send_resp_event("response.output_item.added", std::move(add))) {
                                client_alive = false; return false;
                            }
                        } else {
                            if (!send_sse_delta("{\"tool_calls\":[" +
                                make_tool_call_json_openai(hdr, live_tc.call_idx, false).dump() + "]}", nullptr)) {
                                client_alive = false; return false;
                            }
                        }
                        if (!send_live_arg_delta("{")) { client_alive = false; return false; }
                    } else if (live_tc.phase == LiveToolState::WaitParam) {
                        size_t fn_end = live_tc.pending.find("</function>");
                        size_t p_pos = live_tc.pending.find("<parameter=");
                        if (fn_end != std::string::npos && (p_pos == std::string::npos || fn_end < p_pos)) {
                            live_tc.phase = LiveToolState::Done;
                            live_tc.pending.clear();
                            return true;
                        }
                        if (p_pos == std::string::npos) return true;
                        size_t gt = live_tc.pending.find('>', p_pos + 11);
                        if (gt == std::string::npos) return true;
                        live_tc.param_name = trim_ws(live_tc.pending.substr(p_pos + 11, gt - (p_pos + 11)));
                        live_tc.param_type.clear();
                        auto sit = creq.tool_schemas.find(live_tc.func_name);
                        if (sit != creq.tool_schemas.end()) {
                            auto pit = sit->second.find(live_tc.param_name);
                            if (pit != sit->second.end()) live_tc.param_type = pit->second;
                        }
                        live_tc.pending.erase(0, gt + 1);
                        live_tc.skip_leading_nl = true;
                        if (live_tc.param_type == "string") {
                            std::string key_open = (live_tc.need_comma ? "," : "")
                                + std::string("\"") + JsonValue::escape_string(live_tc.param_name) + "\":\"";
                            live_tc.need_comma = true;
                            if (!send_live_arg_delta(key_open)) { client_alive = false; return false; }
                            live_tc.phase = LiveToolState::StreamString;
                        } else {
                            live_tc.phase = LiveToolState::BufferValue;
                        }
                    } else if (live_tc.phase == LiveToolState::StreamString) {
                        if (live_tc.skip_leading_nl && !live_tc.pending.empty()) {
                            if (live_tc.pending.front() == '\n') live_tc.pending.erase(0, 1);
                            live_tc.skip_leading_nl = false;
                        }
                        size_t p_close = live_tc.pending.find("</parameter>");
                        if (p_close != std::string::npos) {
                            std::string tail = live_tc.pending.substr(0, p_close);
                            if (!tail.empty() && tail.back() == '\n') tail.pop_back();
                            live_tc.pending.erase(0, p_close + 12);
                            if (!send_live_arg_delta(JsonValue::escape_string(tail) + "\"")) {
                                client_alive = false; return false;
                            }
                            live_tc.phase = LiveToolState::WaitParam;
                        } else {
                            constexpr size_t kHold = 13; // sizeof("\n</parameter>") - 1 + 1
                            if (live_tc.pending.size() <= kHold) return true;
                            size_t safe_n = complete_utf8(live_tc.pending, live_tc.pending.size() - kHold);
                            if (!safe_n) return true;
                            std::string chunk = live_tc.pending.substr(0, safe_n);
                            live_tc.pending.erase(0, safe_n);
                            if (!send_live_arg_delta(JsonValue::escape_string(chunk))) {
                                client_alive = false; return false;
                            }
                            return true;
                        }
                    } else if (live_tc.phase == LiveToolState::BufferValue) {
                        size_t p_close = live_tc.pending.find("</parameter>");
                        if (p_close == std::string::npos) return true;
                        std::string raw = live_tc.pending.substr(0, p_close);
                        if (!raw.empty() && raw.front() == '\n') raw.erase(0, 1);
                        if (!raw.empty() && raw.back() == '\n') raw.pop_back();
                        live_tc.pending.erase(0, p_close + 12);
                        JsonValue coerced = coerce_param_value(raw, live_tc.param_type);
                        std::string kv = (live_tc.need_comma ? "," : "")
                            + std::string("\"") + JsonValue::escape_string(live_tc.param_name) + "\":" + coerced.dump();
                        live_tc.need_comma = true;
                        if (!send_live_arg_delta(kv)) { client_alive = false; return false; }
                        live_tc.phase = LiveToolState::WaitParam;
                    } else {
                        return true;
                    }
                }
            };

            auto flush_tool_buffer = [&]() -> bool {
                if (creq.stream && live_tc.started) {
                    if (live_tc.phase == LiveToolState::StreamString) {
                        std::string tail = live_tc.pending;
                        if (!tail.empty() && tail.back() == '\n') tail.pop_back();
                        if (!send_live_arg_delta(JsonValue::escape_string(tail) + "\"")) {
                            client_alive = false; live_tc.reset(); tool_buf.clear(); in_tool_call = false; return false;
                        }
                    } else if (live_tc.phase == LiveToolState::BufferValue && !live_tc.pending.empty()) {
                        std::string raw = live_tc.pending;
                        if (!raw.empty() && raw.front() == '\n') raw.erase(0, 1);
                        if (!raw.empty() && raw.back() == '\n') raw.pop_back();
                        JsonValue coerced = coerce_param_value(raw, live_tc.param_type);
                        std::string kv = (live_tc.need_comma ? "," : "")
                            + std::string("\"") + JsonValue::escape_string(live_tc.param_name) + "\":" + coerced.dump();
                        if (!send_live_arg_delta(kv)) {
                            client_alive = false; live_tc.reset(); tool_buf.clear(); in_tool_call = false; return false;
                        }
                    }
                    if (!send_live_arg_delta("}")) {
                        client_alive = false; live_tc.reset(); tool_buf.clear(); in_tool_call = false; return false;
                    }
                    ParsedToolCall tc;
                    tc.id = live_tc.call_id;
                    tc.name = live_tc.func_name;
                    tc.arguments_json = live_tc.streamed_json;
                    if (is_anthropic && !send_anth_block_stop(live_tc.anth_bi)) {
                        client_alive = false; live_tc.reset(); tool_buf.clear(); in_tool_call = false; return false;
                    }
                    if (is_responses) {
                        JsonValue adone = JsonValue::make_object();
                        adone.set("item_id", JsonValue::make_string(live_tc.resp_item_id));
                        adone.set("output_index", JsonValue::make_number((double)live_tc.resp_oi));
                        adone.set("arguments", JsonValue::make_string(tc.arguments_json));
                        JsonValue idn = JsonValue::make_object();
                        idn.set("output_index", JsonValue::make_number((double)live_tc.resp_oi));
                        idn.set("item", make_responses_func_call_item(live_tc.resp_item_id, "completed", tc, false));
                        if (!send_resp_event("response.function_call_arguments.done", std::move(adone)) ||
                            !send_resp_event("response.output_item.done", std::move(idn))) {
                            client_alive = false; live_tc.reset(); tool_buf.clear(); in_tool_call = false; return false;
                        }
                    }
                    parsed_calls.push_back(std::move(tc));
                    live_tc.reset();
                    tool_buf.clear();
                    in_tool_call = false;
                    return true;
                }
                ParsedToolCall tc;
                std::string call_id = (is_anthropic ? "toolu_" : "call_")
                    + std::to_string(rnum) + "_" + std::to_string(parsed_calls.size());
                if (parse_qwen4_tool_call(tool_buf, creq.tool_schemas, call_id, tc)) {
                    size_t idx = parsed_calls.size();
                    parsed_calls.push_back(tc);
                    if (creq.stream && !emit_tool_call_sse(idx, tc)) {
                        client_alive = false;
                        return false;
                    }
                }
                live_tc.reset();
                tool_buf.clear();
                in_tool_call = false;
                return true;
            };

            const int64_t est_cached = is_anthropic ? (int64_t)engine.estimate_cached_prefix(encoded.tokens) : 0;
            const int64_t est_uncached = std::max<int64_t>(0, (int64_t)encoded.tokens.size() - est_cached);
            const int64_t est_create = (creq.has_cache_control && encoded.tokens.size() >= 64) ? est_uncached : 0;
            const int64_t est_input = est_uncached - est_create;

            if (creq.stream) {
                const char* sse_hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream; charset=utf-8\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n"
                    "Connection: close\r\n\r\n";
                client_alive = send_all(cfd, sse_hdr, std::strlen(sse_hdr));
                if (client_alive) {
                    if (is_anthropic) {
                        std::string ms = "{\"type\":\"message_start\",\"message\":{\"id\":\"" + cid
                            + "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"" + esc_model
                            + "\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,"
                            + "\"usage\":" + make_anth_usage(0, est_input, est_cached, est_create) + "}}";
                        client_alive = send_anth_event("message_start", ms);
                    } else if (is_responses) {
                        JsonValue init_resp = make_responses_object(cid, now_s, creq.model, "in_progress",
                                                                    JsonValue::make_array(), "");
                        JsonValue ev1 = JsonValue::make_object();
                        ev1.set("response", init_resp);
                        JsonValue ev2 = JsonValue::make_object();
                        ev2.set("response", std::move(init_resp));
                        client_alive = send_resp_event("response.created", std::move(ev1)) &&
                                       send_resp_event("response.in_progress", std::move(ev2));
                    } else {
                        client_alive = send_sse_delta("{\"role\":\"assistant\",\"content\":\"\"}", nullptr);
                    }
                }
                if (client_alive && in_tool_call && !tool_buf.empty()) {
                    feed_live_tool_piece(tool_buf);
                }
            }

            // Hold-back buffer for user-supplied stop sequences (only active when stop_seqs is non-empty)
            size_t max_stop_len = 0;
            for (const auto& s : creq.stop_seqs) max_stop_len = std::max(max_stop_len, s.size());
            std::string pending_content;

            auto send_text_stream_piece = [&](const std::string& piece) -> bool {
                if (!creq.stream) return true;
                if (is_anthropic) {
                    return ensure_anth_block(2) && send_anth_delta(anth_block_idx, "text_delta", "text", piece);
                }
                if (is_responses) {
                    if (!ensure_resp_item(2)) return false;
                    JsonValue d = JsonValue::make_object();
                    d.set("item_id", JsonValue::make_string(resp_msg_id));
                    d.set("output_index", JsonValue::make_number((double)resp_out_idx));
                    d.set("content_index", JsonValue::make_number(0));
                    d.set("delta", JsonValue::make_string(piece));
                    return send_resp_event("response.output_text.delta", std::move(d));
                }
                return send_sse_delta("{\"content\":\"" + JsonValue::escape_string(piece) + "\"}", nullptr);
            };

            auto emit_content_piece = [&](const std::string& piece) -> bool {
                if (piece.empty()) return true;
                if (creq.stop_seqs.empty()) {
                    acc_content += piece;
                    if (!send_text_stream_piece(piece)) {
                        client_alive = false;
                        return false;
                    }
                    return true;
                }
                pending_content += piece;
                for (const auto& stop : creq.stop_seqs) {
                    size_t pos = pending_content.find(stop);
                    if (pos != std::string::npos) {
                        std::string safe = pending_content.substr(0, pos);
                        pending_content.clear();
                        if (!safe.empty()) {
                            acc_content += safe;
                            send_text_stream_piece(safe);
                        }
                        hit_stop_seq = true;
                        return false;
                    }
                }
                if (pending_content.size() >= max_stop_len) {
                    size_t flush_n = complete_utf8(pending_content, pending_content.size() - (max_stop_len - 1));
                    if (!flush_n) return true;
                    std::string safe = pending_content.substr(0, flush_n);
                    pending_content.erase(0, flush_n);
                    acc_content += safe;
                    if (!send_text_stream_piece(safe)) {
                        client_alive = false;
                        return false;
                    }
                }
                return true;
            };

            GenMetrics m{};
            if (client_alive) {
                generated_flag.store(true, std::memory_order_relaxed);
                unsigned decoded = 0;
                std::string partial;
                engine.generate(encoded.tokens, sp, [&](int32_t tok_id, const std::string& bytes) -> bool {
                    if ((decoded++ & 7u) == 0 && disconnected(cfd)) {
                        client_alive = false;
                        return false;
                    }
                    partial += bytes;
                    size_t count = complete_utf8(partial, partial.size());
                    if (!count) return true;
                    std::string piece = partial.substr(0, count);
                    partial.erase(0, count);
                    if (tok_id == tok_think_end || piece == "</think>") {
                        in_think = false;
                        return true;
                    }
                    if (tok_id == tok_think_start || piece == "<think>") {
                        in_think = true;
                        return true;
                    }
                    if (!in_think && (tok_id == tok_tc_start || piece == "<tool_call>")) {
                        if (in_tool_call && !tool_buf.empty()) {
                            if (!flush_tool_buffer()) return false;
                        }
                        in_tool_call = true;
                        tool_buf.clear();
                        return true;
                    }
                    if (in_tool_call && (tok_id == tok_tc_end || piece == "</tool_call>")) {
                        return flush_tool_buffer();
                    }

                    if (in_tool_call) {
                        tool_buf += piece;
                        return feed_live_tool_piece(piece);
                    }
                    if (in_think) {
                        ++reasoning_tokens;
                        acc_reasoning += piece;
                        if (creq.stream) {
                            bool ok = false;
                            if (is_anthropic) {
                                ok = ensure_anth_block(1) && send_anth_delta(anth_block_idx, "thinking_delta", "thinking", piece);
                            } else if (is_responses) {
                                ok = ensure_resp_item(1);
                                if (ok) {
                                    JsonValue d = JsonValue::make_object();
                                    d.set("item_id", JsonValue::make_string(resp_rs_id));
                                    d.set("output_index", JsonValue::make_number((double)resp_out_idx));
                                    d.set("content_index", JsonValue::make_number(0));
                                    d.set("delta", JsonValue::make_string(piece));
                                    ok = send_resp_event("response.reasoning_text.delta", std::move(d));
                                }
                            } else {
                                ok = send_sse_delta("{\"reasoning_content\":\"" + JsonValue::escape_string(piece) + "\"}", nullptr);
                            }
                            if (!ok) {
                                client_alive = false;
                                return false;
                            }
                        }
                        return true;
                    }
                    return emit_content_piece(piece);
                }, &m);
            }

            // Flush any remaining held-back content or completed </function> inside unclosed tool_buf
            if (client_alive && !pending_content.empty()) {
                acc_content += pending_content;
                send_text_stream_piece(pending_content);
                pending_content.clear();
            }
            if (client_alive && in_tool_call && tool_buf.find("</function>") != std::string::npos) {
                flush_tool_buffer();
            }

            if (is_responses && creq.store_response && !m.aborted) {
                std::vector<ChatMessage> stored = creq.messages;
                ChatMessage am;
                am.role = "assistant";
                am.content = acc_content;
                am.reasoning = acc_reasoning;
                for (const auto& tc : parsed_calls) {
                    ToolCallSpec spec;
                    spec.id = tc.id;
                    spec.name = tc.name;
                    spec.arguments_json = tc.arguments_json;
                    am.tool_calls.push_back(std::move(spec));
                }
                stored.push_back(std::move(am));
                prev_responses.put(cid, std::move(stored));
            }

            const bool hit_max = (!hit_stop_seq && parsed_calls.empty() && m.generated_tokens >= creq.max_tokens);
            const char* finish_reason = !parsed_calls.empty()
                ? "tool_calls"
                : (hit_max ? "length" : "stop");
            const char* anth_stop_reason = !parsed_calls.empty()
                ? "tool_use"
                : (hit_stop_seq ? "stop_sequence"
                    : ((m.generated_tokens >= creq.max_tokens) ? "max_tokens" : "end_turn"));

            auto build_responses_final = [&]() -> JsonValue {
                JsonValue output = JsonValue::make_array();
                if (!acc_reasoning.empty()) {
                    output.arr.push_back(make_responses_reasoning_item(resp_rs_id, "completed", acc_reasoning));
                }
                if (!acc_content.empty() || (acc_reasoning.empty() && parsed_calls.empty())) {
                    output.arr.push_back(make_responses_message_item(resp_msg_id, "completed", acc_content));
                }
                for (size_t i = 0; i < parsed_calls.size(); ++i) {
                    std::string fc_id = "fc_" + std::to_string(rnum) + "_" + std::to_string(i);
                    output.arr.push_back(make_responses_func_call_item(fc_id, "completed", parsed_calls[i], false));
                }
                return make_responses_object(cid, now_s, creq.model, hit_max ? "incomplete" : "completed",
                                             std::move(output), acc_content,
                                             make_responses_usage_json(m, reasoning_tokens), hit_max);
            };

            if (creq.stream) {
                if (client_alive) {
                    if (is_anthropic) {
                        close_anth_block();
                        const int64_t final_cached = (int64_t)m.cached_prefix_tokens;
                        const int64_t final_uncached = std::max<int64_t>(0, (int64_t)m.prompt_tokens - final_cached);
                        const int64_t final_create = (creq.has_cache_control && m.prompt_tokens >= 64) ? final_uncached : 0;
                        std::string md = "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\""
                            + std::string(anth_stop_reason) + "\",\"stop_sequence\":null},\"usage\":"
                            + make_anth_usage(m.generated_tokens, {}, final_cached, final_create) + "}";
                        send_anth_event("message_delta", md);
                        send_anth_event("message_stop", "{\"type\":\"message_stop\"}");
                    } else if (is_responses) {
                        close_resp_item();
                        JsonValue done_ev = JsonValue::make_object();
                        done_ev.set("response", build_responses_final());
                        send_resp_event("response.completed", std::move(done_ev));
                    } else {
                        send_sse_delta("{}", finish_reason);
                        if (creq.include_usage) {
                            send_sse_chunk("[],\"usage\":" + make_usage_json(m));
                        }
                        const char* done_frame = "data: [DONE]\n\n";
                        send_all(cfd, done_frame, std::strlen(done_frame));
                    }
                }
            } else if (is_anthropic) {
                JsonValue content_arr = JsonValue::make_array();
                if (!acc_reasoning.empty()) {
                    content_arr.arr.push_back(make_anth_content_block("thinking", acc_reasoning));
                }
                if (!acc_content.empty() || (acc_reasoning.empty() && parsed_calls.empty())) {
                    content_arr.arr.push_back(make_anth_content_block("text", acc_content));
                }
                for (const auto& tc : parsed_calls) {
                    content_arr.arr.push_back(make_tool_use_json_anth(tc));
                }
                const int64_t final_cached = (int64_t)m.cached_prefix_tokens;
                const int64_t final_uncached = std::max<int64_t>(0, (int64_t)m.prompt_tokens - final_cached);
                const int64_t final_create = (creq.has_cache_control && m.prompt_tokens >= 64) ? final_uncached : 0;
                const int64_t final_input = final_uncached - final_create;
                std::ostringstream oss;
                oss << "{\"id\":\"" << cid << "\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\""
                    << esc_model << "\",\"content\":" << content_arr.dump()
                    << ",\"stop_reason\":\"" << anth_stop_reason << "\",\"stop_sequence\":null,\"usage\":"
                    << make_anth_usage(m.generated_tokens, final_input, final_cached, final_create) << "}";
                send_json(cfd, 200, oss.str());
            } else if (is_responses) {
                send_json(cfd, 200, build_responses_final().dump());
            } else {
                JsonValue msg = JsonValue::make_object();
                msg.set("role", JsonValue::make_string("assistant"));
                if (acc_content.empty() && !parsed_calls.empty()) {
                    msg.set("content", JsonValue::make_null());
                } else {
                    msg.set("content", JsonValue::make_string(acc_content));
                }
                if (!acc_reasoning.empty()) {
                    msg.set("reasoning_content", JsonValue::make_string(acc_reasoning));
                }
                if (!parsed_calls.empty()) {
                    JsonValue tcs = JsonValue::make_array();
                    for (const auto& tc : parsed_calls) {
                        tcs.arr.push_back(make_tool_call_json_openai(tc));
                    }
                    msg.set("tool_calls", std::move(tcs));
                }

                std::ostringstream oss;
                oss << "{\"id\":\"" << cid << "\",\"object\":\"chat.completion\",\"created\":" << now_s
                    << ",\"model\":\"" << esc_model << "\",\"choices\":[{\"index\":0,\"message\":"
                    << msg.dump() << ",\"finish_reason\":\"" << finish_reason << "\"}],\"usage\":"
                    << make_usage_json(m) << "}";
                send_json(cfd, 200, oss.str());
            }

            double dec_tps = m.decode_ms > 0 ? (m.generated_tokens * 1000.0 / m.decode_ms) : 0.0;
            double pf_tps = m.prefill_ms > 0 ? ((m.prompt_tokens - m.cached_prefix_tokens) * 1000.0 / m.prefill_ms) : 0.0;
            double tok_step = m.mtp_steps > 0 ? ((double)m.generated_tokens / (double)m.mtp_steps) : 1.0;
            fprintf(stderr, "[req #%llu] prompt=%d (cached=%d%s, %.1f tok/s) gen=%d (%.1f tok/s, %.2f tok/step) tools=%zu finish=%s%s rss=%.0f MB\n",
                    (unsigned long long)rnum, m.prompt_tokens, m.cached_prefix_tokens, m.checkpoint_hit ? " ckpt" : "", pf_tps,
                    m.generated_tokens, dec_tps, tok_step, parsed_calls.size(), finish_reason,
                    m.aborted ? " aborted=1" : "", m.rss_mb);
            return;
        }

        send_api_error(cfd, 404, false, "not found");
    };

    const char* resident = std::getenv("QWEN4_KEEP_RESIDENT");
    const bool keep_warm = resident && std::strcmp(resident, "1") == 0;
    while (true) {
        if (keep_warm && active_infer.load(std::memory_order_relaxed) == 0 && generated_flag.exchange(false)) {
            pollfd listener{srv, POLLIN, 0};
            int tick = 0;
            for (; tick < 240; ++tick) {
                {
                    std::unique_lock<std::mutex> lk(infer_mu, std::try_to_lock);
                    if (!lk.owns_lock() || !engine.keep_weights_resident(true)) break;
                }
                if (poll(&listener, 1, 500) != 0) break;
            }
            if (tick == 240) {
                std::unique_lock<std::mutex> lk(infer_mu, std::try_to_lock);
                if (lk.owns_lock()) engine.keep_weights_resident(false);
            }
        } else if (keep_warm && active_infer.load(std::memory_order_relaxed) == 0) {
            std::unique_lock<std::mutex> lk(infer_mu, std::try_to_lock);
            if (lk.owns_lock()) engine.keep_weights_resident(false);
        }

        if (cfg.idle_exit_seconds > 0) {
            pollfd pfd{srv, POLLIN, 0};
            int pr = poll(&pfd, 1, 500);
            if (pr == 0) {
                if (active_infer.load(std::memory_order_relaxed) == 0 &&
                    active_workers.load(std::memory_order_relaxed) == 0) {
                    int64_t idle_ms = now_epoch_ms() - last_activity_ms.load(std::memory_order_relaxed);
                    if (idle_ms >= (int64_t)cfg.idle_exit_seconds * 1000) {
                        fprintf(stderr, "[server] Idle for %d s, exiting cleanly.\n", cfg.idle_exit_seconds);
                        break;
                    }
                }
                continue;
            }
            if (pr < 0) continue;
        }

        int cfd = accept(srv, nullptr, nullptr);
        if (cfd < 0) continue;
        last_activity_ms.store(now_epoch_ms(), std::memory_order_relaxed);
        if (active_workers.fetch_add(1, std::memory_order_relaxed) >= 64) {
            active_workers.fetch_sub(1, std::memory_order_relaxed);
            send_json(cfd, 503, "{\"error\":{\"message\":\"too many concurrent connections\"}}");
            close(cfd);
            continue;
        }
        std::thread([cfd, &handle_client]() { handle_client(cfd); }).detach();
    }

    close(srv);
    return 0;
}

} // namespace qwen4
