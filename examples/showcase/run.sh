#!/usr/bin/env bash
# Build the showcase gamelibs, install them into the gamedir, then build and
# start the deerpunk engine against them.
#
#   ./run.sh                 # debug build
#   PROFILE=release ./run.sh # release build
#
# The engine binary is run with explicit --gamedir / --cllib / --svlib
# (see deerpunk/src/main.rs).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

DEERPUNK="${DEERPUNK:-$ROOT/../..}"
DEERPUNK="$(cd "$DEERPUNK" && pwd)"
GAMEDIR="$ROOT/gamedir"

if ! command -v cmake >/dev/null 2>&1; then
  echo "ERROR: cmake is required for deerpunk RmlUi (engine-ui). Install it, e.g.:" >&2
  echo "  brew install cmake" >&2
  exit 1
fi

# Homebrew: put cmake (and other tools) on PATH. deerpunk-engine-client uses
# sdl2 `bundled` (builds real SDL2 — avoids Homebrew sdl2-compat / SDL3 shim).
if [[ "$(uname -s)" == "Darwin" ]] && [[ -d /opt/homebrew ]]; then
  export PATH="/opt/homebrew/bin:${PATH:-}"
fi

PROFILE="${PROFILE:-debug}"
if [[ "$PROFILE" == "release" ]]; then
  PROFILE_DIR="release"
  CARGO_RELEASE=(--release)
else
  PROFILE_DIR="debug"
  CARGO_RELEASE=()
fi

# Native library names differ by platform (Windows: no lib prefix).
case "$(uname -s)" in
Darwin)
  LIB_PREFIX="lib"
  LIB_SUFFIX=".dylib"
  ;;
Linux)
  LIB_PREFIX="lib"
  LIB_SUFFIX=".so"
  ;;
*)
  LIB_PREFIX=""
  LIB_SUFFIX=".dll"
  ;;
esac

SERVER_SRC="$DEERPUNK/target/$PROFILE_DIR/${LIB_PREFIX}showcase_amd64${LIB_SUFFIX}"
CLIENT_SRC="$DEERPUNK/target/$PROFILE_DIR/${LIB_PREFIX}client_amd64${LIB_SUFFIX}"
SERVER_DST="$GAMEDIR/dlls/server/showcase_amd64${LIB_SUFFIX}"
CLIENT_DST="$GAMEDIR/dlls/client/client_amd64${LIB_SUFFIX}"

echo "Building showcase server + client..."
cargo build -p showcase-server -p showcase-client \
  "${CARGO_RELEASE[@]+"${CARGO_RELEASE[@]}"}"

mkdir -p "$GAMEDIR/dlls/server" "$GAMEDIR/dlls/client"
cp -f "$SERVER_SRC" "$SERVER_DST"
cp -f "$CLIENT_SRC" "$CLIENT_DST"
echo "Copied -> $SERVER_DST"
echo "Copied -> $CLIENT_DST"

echo "Building deerpunk (--no-default-features --features full-kira)..."
(
  cd "$DEERPUNK"
  cargo build --no-default-features "${CARGO_RELEASE[@]+"${CARGO_RELEASE[@]}"}" --features full-kira
)

echo "Starting deerpunk (GAMEDIR=$GAMEDIR)..."
(
  cd "$DEERPUNK"
  cargo run --no-default-features "${CARGO_RELEASE[@]+"${CARGO_RELEASE[@]}"}" --features full-kira -- \
    --gamedir "$GAMEDIR" \
    --cllib "$CLIENT_DST" \
    --svlib "$SERVER_DST"
)
