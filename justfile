set shell := ["bash", "-euo", "pipefail", "-c"]

cxx := "clang++"
cpu := env_var_or_default("QWEN4_CPU", "native")
cxxflags := "-std=c++17 -O3 -mcpu=" + cpu + " -Wall -Wextra -Wno-unused-parameter -fobjc-arc"
ldflags := "-framework Metal -framework Foundation"

# Build qwen4-metal (default)
default: build

# Incremental parallel build (Metal + Foundation only, zero external dependencies)
build:
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p build
    hdrs=(src/json.h src/gguf.h src/engram.h src/tokenizer.h src/grammar.h src/engine.h src/server.h src/cli_config.h)
    cpp_srcs=(gguf engram tokenizer server cli_config)
    mm_srcs=(engine main)
    objs=()
    pids=()
    rebuilt=0

    needs_build() {
        local obj="$1" src="$2"
        [[ ! -f "$obj" || "$src" -nt "$obj" ]] && return 0
        for h in "${hdrs[@]}"; do
            [[ "$h" -nt "$obj" ]] && return 0
        done
        return 1
    }

    for name in "${cpp_srcs[@]}"; do
        src="src/${name}.cpp"
        obj="build/${name}.o"
        objs+=("$obj")
        if needs_build "$obj" "$src"; then
            echo "{{cxx}} {{cxxflags}} -c $src -o $obj"
            {{cxx}} {{cxxflags}} -c "$src" -o "$obj" &
            pids+=($!)
            rebuilt=1
        fi
    done

    for name in "${mm_srcs[@]}"; do
        src="src/${name}.mm"
        obj="build/${name}.o"
        objs+=("$obj")
        if needs_build "$obj" "$src"; then
            echo "{{cxx}} {{cxxflags}} -ObjC++ -c $src -o $obj"
            {{cxx}} {{cxxflags}} -ObjC++ -c "$src" -o "$obj" &
            pids+=($!)
            rebuilt=1
        fi
    done

    for pid in "${pids[@]}"; do
        wait "$pid"
    done

    if [[ "$rebuilt" -eq 1 || ! -f qwen4-metal ]]; then
        echo "{{cxx}} {{cxxflags}} ${objs[*]} {{ldflags}} -o qwen4-metal"
        {{cxx}} {{cxxflags}} "${objs[@]}" {{ldflags}} -o qwen4-metal
    fi

# Remove build artifacts
clean:
    rm -rf build qwen4-metal

# Build and symlink ~/.local/bin/qwen4
install: build
    mkdir -p "$HOME/.local/bin"
    ln -sfn "$PWD/qwen4-metal" "$HOME/.local/bin/qwen4"
    @echo "Installed: $HOME/.local/bin/qwen4 -> $PWD/qwen4-metal"

# Run 24/24 greedy parity check (quant: q4_k_xl or iq4_xs)
verify quant="q4_k_xl": build
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{quant}}" in
        q4_k_xl|Q4_K_XL) model="models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" ;;
        iq4_xs|IQ4_XS)   model="models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ;;
        *) echo "Unknown quant '{{quant}}'. Expected: q4_k_xl or iq4_xs" >&2; exit 2 ;;
    esac
    ./qwen4-metal verify -m "$model" --kv-cache f16 --no-eco --no-dflash -n 24 -p "The capital of France is"

# Run prefix checkpoint parity test (look for EXACT MATCH)
test-cache quant="q4_k_xl": build
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{quant}}" in
        q4_k_xl|Q4_K_XL) model="models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" ;;
        iq4_xs|IQ4_XS)   model="models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ;;
        *) echo "Unknown quant '{{quant}}'. Expected: q4_k_xl or iq4_xs" >&2; exit 2 ;;
    esac
    ./qwen4-metal test-cache -m "$model" --kv-cache k8v4 --no-eco --no-dflash

# Run throughput benchmark (serial, --no-eco)
bench quant="q4_k_xl": build
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{quant}}" in
        q4_k_xl|Q4_K_XL) model="models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" ;;
        iq4_xs|IQ4_XS)   model="models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ;;
        *) echo "Unknown quant '{{quant}}'. Expected: q4_k_xl or iq4_xs" >&2; exit 2 ;;
    esac
    ./qwen4-metal bench -m "$model" --kv-cache k8v4 --no-eco --no-dflash

# Run GPU per-stage latency profile
profile quant="q4_k_xl": build
    #!/usr/bin/env bash
    set -euo pipefail
    case "{{quant}}" in
        q4_k_xl|Q4_K_XL) model="models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf" ;;
        iq4_xs|IQ4_XS)   model="models/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ;;
        *) echo "Unknown quant '{{quant}}'. Expected: q4_k_xl or iq4_xs" >&2; exit 2 ;;
    esac
    ./qwen4-metal profile -m "$model" --kv-cache k8v4 --no-eco --no-dflash

# Download Qwen4-35B-A3B GGUF split from Hugging Face (quant: q4_k_xl or iq4_xs)
download-model quant="q4_k_xl":
    #!/usr/bin/env bash
    set -euo pipefail
    mkdir -p models
    base="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main"
    case "{{quant}}" in
        q4_k_xl|Q4_K_XL)
            tag="UD-Q4_K_XL"
            other_split2="Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
            ;;
        iq4_xs|IQ4_XS)
            tag="UD-IQ4_XS"
            other_split2="Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf"
            ;;
        *) echo "Unknown quant '{{quant}}'. Expected: q4_k_xl or iq4_xs" >&2; exit 2 ;;
    esac
    f1="Qwen4-35B-A3B-${tag}-00001-of-00002.gguf"
    f2="Qwen4-35B-A3B-${tag}-00002-of-00002.gguf"
    echo "Downloading ${f1}..."
    curl -fL -C - "${base}/${tag}/${f1}" -o "models/${f1}"
    if [[ ! -e "models/${f2}" && -f "models/${other_split2}" ]]; then
        echo "Reusing identical Engram split: models/${f2} -> ${other_split2}"
        ln -s "${other_split2}" "models/${f2}"
    else
        echo "Downloading ${f2} (11.5 GB Engram table)..."
        curl -fL -C - "${base}/${tag}/${f2}" -o "models/${f2}"
    fi

# Download optional DFlash2-Agent block-diffusion drafter into models/Qwen4-35B-A3B-DFlash2-Agent
download-dflash:
    #!/usr/bin/env bash
    set -euo pipefail
    dir="models/Qwen4-35B-A3B-DFlash2-Agent"
    base="https://huggingface.co/dari-ai/Qwen4-35B-A3B-DFlash2-Agent/resolve/main"
    mkdir -p "$dir"
    curl -fL -C - "${base}/config.json" -o "${dir}/config.json"
    curl -fL -C - "${base}/model.safetensors" -o "${dir}/model.safetensors"
    echo "Downloaded DFlash2-Agent to ${dir}"

# Download optional LoRA adapter(s): opencode, bugfix, multilingual, cyber, or all
download-lora name="opencode":
    #!/usr/bin/env bash
    set -euo pipefail
    fetch_one() {
        case "$1" in
            opencode)
                mkdir -p loras/opencode-adapted
                base="https://huggingface.co/harness-hub/Qwen4-35B-A3B-opencode-adapted/resolve/main"
                curl -fL -C - "${base}/adapter_config.json" -o loras/opencode-adapted/adapter_config.json
                curl -fL -C - "${base}/adapter_model.safetensors" -o loras/opencode-adapted/adapter_model.safetensors
                ;;
            bugfix)
                curl -fL -C - "https://huggingface.co/krisclarkdev/qwen4-35b-a3b-harness-lora/resolve/main/adapter_model_fused_q8_0.gguf" -o harness-lora-q8_0.gguf
                ;;
            multilingual)
                mkdir -p loras
                curl -fL -C - "https://huggingface.co/LPFchan/Qwen4-35B-A3B-Multilingual-Fix-LoRA/resolve/main/qwen4-35b-a3b-multilingual-fix.gguf" -o loras/multilingual-fix-lora.gguf
                ;;
            cyber)
                mkdir -p loras
                curl -fL -C - "https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF/resolve/main/Qwen4-35B-A3B-Cyber-LoRA.gguf" -o loras/cyber-lora.gguf
                ;;
            *)
                echo "Unknown LoRA '$1'. Expected: opencode, bugfix, multilingual, cyber, or all" >&2
                exit 2
                ;;
        esac
    }
    if [[ "{{name}}" == "all" ]]; then
        for n in opencode bugfix multilingual cyber; do fetch_one "$n"; done
    else
        fetch_one "{{name}}"
    fi

# First-time setup: build, install CLI symlink, and download default UD-Q4_K_XL model
setup quant="q4_k_xl": install (download-model quant)
