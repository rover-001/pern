#!/usr/bin/env bash
set -euo pipefail
export CACTUS_TELEMETRY=0 DO_NOT_TRACK=1

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="$PROJECT_ROOT/gpui-app"
TOOLS_DIR="$APP_DIR/.tools"
UV="$TOOLS_DIR/uv"
MODEL_DIR="$APP_DIR/models"

mkdir -p "$TOOLS_DIR" "$MODEL_DIR"
if [[ ! -x "$UV" ]]; then
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$TOOLS_DIR" UV_NO_MODIFY_PATH=1 sh
fi

"$UV" python install 3.13
if [[ ! -x "$APP_DIR/.venv/bin/python" ]]; then
  "$UV" venv --python 3.13 "$APP_DIR/.venv"
fi
MODEL_PATH="$MODEL_DIR/needle3-2l.cact"
if [[ ! -f "$MODEL_PATH" ]] || (( $(wc -c < "$MODEL_PATH") > 16 * 1024 * 1024 )); then
  "$UV" pip install --python "$APP_DIR/.venv/bin/python" "cactus-compute[train]==4.4.0"
  "$APP_DIR/.venv/bin/cactus" download needle3.safetensors --out "$MODEL_DIR"
  rm -f "$MODEL_PATH"
  "$APP_DIR/.venv/bin/cactus" build "$MODEL_DIR/needle3.safetensors" \
    --layers 2 --out "$MODEL_PATH"
  rm -f "$MODEL_DIR/needle3.safetensors"
fi
MODEL_BYTES="$(wc -c < "$MODEL_PATH")"
if (( MODEL_BYTES > 16 * 1024 * 1024 )); then
  echo "Expected the smallest Needle 3 rung; got $((MODEL_BYTES / 1024 / 1024)) MiB" >&2
  exit 1
fi
echo "Needle 3 2-layer model installed: $((MODEL_BYTES / 1024 / 1024)) MiB"

case "$(uname -s)" in
  Darwin) PERN_DATA_DIR="$HOME/Library/Application Support/pern" ;;
  *) PERN_DATA_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/pern" ;;
esac
PERN_MODEL_DIR="$PERN_DATA_DIR/models"
QWEN_FILENAME="qwen1_5-1_8b-chat-q4_k_m.gguf"
QWEN_PATH="$PERN_MODEL_DIR/$QWEN_FILENAME"
QWEN_PART="$QWEN_PATH.part"
QWEN_URL="https://huggingface.co/Qwen/Qwen1.5-1.8B-Chat-GGUF/resolve/main/$QWEN_FILENAME"
QWEN_SHA256="702e983c77883426806a2af75d34ab3e462e1b822f9dc23b49e02280c24b2b18"
mkdir -p "$PERN_MODEL_DIR"

if [[ -f "$QWEN_PATH" ]] && [[ "$(sha256sum "$QWEN_PATH" | cut -d ' ' -f 1)" != "$QWEN_SHA256" ]]; then
  rm -f "$QWEN_PATH"
fi
if [[ ! -f "$QWEN_PATH" ]]; then
  curl --location --fail --retry 4 --retry-delay 2 --continue-at - \
    --output "$QWEN_PART" "$QWEN_URL"
  printf '%s  %s\n' "$QWEN_SHA256" "$QWEN_PART" | sha256sum --check -
  mv "$QWEN_PART" "$QWEN_PATH"
fi
echo "Pern's Qwen 1.5 1.8B Q4 model is ready: $QWEN_PATH"

LLAMA_CPP_SOURCE="${LLAMA_CPP_SOURCE:-$HOME/Projects/llama.cpp}"
CMAKE_BIN="${CMAKE_BIN:-$(command -v cmake || true)}"
if [[ -z "$CMAKE_BIN" && -x "$PERN_DATA_DIR/tools/cmake/bin/cmake" ]]; then
  CMAKE_BIN="$PERN_DATA_DIR/tools/cmake/bin/cmake"
fi
if [[ ! -x "$PERN_DATA_DIR/llama.cpp-build/bin/llama-server" && ! -x "$PERN_DATA_DIR/bin/llama-server" ]]; then
  if [[ -n "$CMAKE_BIN" && -f "$LLAMA_CPP_SOURCE/CMakeLists.txt" ]]; then
    BUILD_DIR="$PERN_DATA_DIR/llama.cpp-build"
    "$CMAKE_BIN" -S "$LLAMA_CPP_SOURCE" -B "$BUILD_DIR" \
      -DGGML_CUDA=OFF -DGGML_NATIVE=ON \
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=ON -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$PERN_DATA_DIR"
    "$CMAKE_BIN" --build "$BUILD_DIR" --target llama-server \
      --parallel "${PERN_BUILD_JOBS:-4}"
  else
    echo "llama-server is missing. Install CMake and set LLAMA_CPP_SOURCE to a llama.cpp checkout." >&2
    echo "The GPUI app also accepts PERN_LLAMA_SERVER=/absolute/path/to/llama-server." >&2
  fi
fi
