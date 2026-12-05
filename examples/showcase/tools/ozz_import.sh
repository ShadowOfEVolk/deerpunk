#!/usr/bin/env bash
# Imports a glTF/GLB file into ozz .ozz archives: one skeleton archive and one
# clip archive per animation, plus a summary table of the output.
#
# Usage: tools/ozz_import.sh <input.glb|input.gltf> [output-dir]
#
# On first use the script fetches the ozz-animation release sources and builds
# the gltf2ozz importer with cmake into examples/showcase/.tools/ozz/ (git
# ignored). Later runs reuse the sources and the built binary.
#
# Overrides:
#   OZZ_VERSION   ozz-animation release tag to fetch (default 0.17.0)
#   OZZ_JOBS      parallel cmake build jobs (default: nproc)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TOOLS_DIR="$SCRIPT_DIR/../.tools/ozz"
SRC_DIR="$TOOLS_DIR/src"
BUILD_DIR="$TOOLS_DIR/build"
TABLE_TOOL="$BUILD_DIR/bin/ozz_table"

OZZ_VERSION="${OZZ_VERSION:-0.17.0}"
OZZ_JOBS="${OZZ_JOBS:-$(sysctl -n hw.ncpu 2>/dev/null || nproc)}"

if [ $# -lt 1 ]; then
    echo "usage: $0 <input.glb|input.gltf> [output-dir]" >&2
    exit 2
fi

INPUT="$1"
OUT_DIR="${2:-$(dirname "$INPUT")/ozz}"
NAME="$(basename "$INPUT")"
NAME="${NAME%.*}"

# --- Build the ozz tools once ------------------------------------------------

# gltf2ozz lands wherever ozz's CMake places it; resolve it after the build.
find_importer() {
    find "$BUILD_DIR" -type f -name gltf2ozz -perm -u+x 2>/dev/null | head -n 1
}

IMPORTER="$(find_importer)"

if [ ! -x "$IMPORTER" ]; then
    mkdir -p "$TOOLS_DIR"
    if [ ! -d "$SRC_DIR" ]; then
        echo "Fetching ozz-animation $OZZ_VERSION sources..."
        curl -sL "https://github.com/guillaumeblanc/ozz-animation/archive/refs/tags/$OZZ_VERSION.tar.gz" \
            | tar -xz -C "$TOOLS_DIR"
        mv "$TOOLS_DIR/ozz-animation-$OZZ_VERSION" "$SRC_DIR"
    fi

    echo "Building gltf2ozz ($OZZ_JOBS jobs)..."
    if ! cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
        -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_ARCHIVE_OUTPUT_DIRECTORY="$BUILD_DIR/lib" \
        -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$BUILD_DIR/lib" \
        -DBUILD_SHARED_LIBS=OFF -Dozz_build_postfix=OFF \
        -Dozz_build_fbx=OFF -Dozz_build_samples=OFF -Dozz_build_howtos=OFF \
        -Dozz_build_tests=OFF -Dozz_build_data=OFF >"$BUILD_DIR/cmake-config.log" 2>&1; then
        tail -40 "$BUILD_DIR/cmake-config.log" >&2
        exit 1
    fi
    cmake --build "$BUILD_DIR" --target gltf2ozz -j "$OZZ_JOBS" >/dev/null
    IMPORTER="$(find_importer)"
fi

# --- Build the table helper against the runtime libs -------------------------

# Reads every .ozz in the output directory and prints the clip table. Built
# from a generated 60-line main that links the same runtime the importer uses;
# regenerated whenever it is missing.
if [ ! -x "$TABLE_TOOL" ]; then
    cat > "$TOOLS_DIR/ozz_table.cpp" <<'EOF'
#include <dirent.h>
#include <cstring>
#include <iostream>
#include <string>

#include "ozz/animation/runtime/animation.h"
#include "ozz/animation/runtime/skeleton.h"
#include "ozz/base/io/archive.h"
#include "ozz/base/io/stream.h"

static void print_row(const std::string& file, const char* type, int items, float duration) {
    std::cout.width(32);
    std::cout << std::left << file;
    std::cout.width(10);
    std::cout << std::left << type;
    std::cout.width(10);
    std::cout << std::left << items;
    if (duration < 0.f) {
        std::cout << "-\n";
    } else {
        char buffer[32];
        std::snprintf(buffer, sizeof(buffer), "%.3f", duration);
        std::cout << buffer << "\n";
    }
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: ozz_table <dir>\n";
        return 2;
    }
    std::cout.width(32);
    std::cout << std::left << "archive";
    std::cout.width(10);
    std::cout << std::left << "type";
    std::cout.width(10);
    std::cout << std::left << "joints/tr.";
    std::cout << "duration\n";

    DIR* dir = opendir(argv[1]);
    if (!dir) {
        std::cerr << "cannot open " << argv[1] << "\n";
        return 1;
    }
    while (dirent* entry = readdir(dir)) {
        std::string name = entry->d_name;
        if (name.size() < 5 || name.compare(name.size() - 4, 4, ".ozz") != 0) {
            continue;
        }
        std::string path = std::string(argv[1]) + "/" + name;
        ozz::io::File file(path.c_str(), "rb");
        if (!file.opened()) {
            print_row(name, "unreadable", 0, -1.f);
            continue;
        }
        ozz::io::IArchive archive(&file);
        if (archive.TestTag<ozz::animation::Skeleton>()) {
            ozz::animation::Skeleton skeleton;
            archive >> skeleton;
            print_row(name, "skeleton", skeleton.num_joints(), -1.f);
        } else if (archive.TestTag<ozz::animation::Animation>()) {
            ozz::animation::Animation animation;
            archive >> animation;
            print_row(name, "clip", animation.num_tracks(), animation.duration());
        } else {
            print_row(name, "unknown", 0, -1.f);
        }
    }
    closedir(dir);
    return 0;
}
EOF
    echo "Building ozz_table..."
    mkdir -p "$BUILD_DIR/bin"
    clang++ -std=c++17 -O2 -DNDEBUG \
        -I "$SRC_DIR/include" -I "$SRC_DIR/src" \
        "$TOOLS_DIR/ozz_table.cpp" \
        -o "$TABLE_TOOL" \
        "$BUILD_DIR/lib/libozz_animation.a" \
        "$BUILD_DIR/lib/libozz_base.a"
fi

# --- Import -------------------------------------------------------------------

mkdir -p "$OUT_DIR"
CONFIG=$(cat <<EOF
{
  "skeleton": {"filename": "$OUT_DIR/${NAME}_skeleton.ozz", "import": {"enable": true}},
  "animations": [{"clip": "*", "filename": "$OUT_DIR/*.ozz"}]
}
EOF
)

echo "Importing $INPUT into $OUT_DIR ..."
"$IMPORTER" --file="$INPUT" --config="$CONFIG" --log_level=silent

"$TABLE_TOOL" "$OUT_DIR"
