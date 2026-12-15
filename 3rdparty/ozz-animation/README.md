# Vendored ozz-animation runtime

Subset of [ozz-animation](https://github.com/guillaumeblanc/ozz-animation)
vendored for `deerpunk-engine-animation` and compiled directly by that crate's
`build.rs` (no cmake, no dynamic linking).

| | |
| --- | --- |
| Version | `0.17.0` (release tag) |
| Commit | `744eb9d99f606eda849acb0b1204f7a3dc20bca1` |
| License | MIT, see `LICENSE.md` (unchanged upstream text) |

## Contents

- `include/ozz/base/` - base headers (io, maths, containers, memory, platform).
- `include/ozz/animation/runtime/` - runtime API headers.
- `src/base/` - base sources: io/stream + archive, group-varint decode, SIMD
  math, archives of math types, allocator, string archive, logging, platform.
- `src/animation/runtime/` - skeleton, animation, sampling, blending,
  local-to-model, IK, tracks, utilities.

Excluded on purpose: the offline toolchain (`src/animation/offline`,
`include/ozz/animation/offline`), geometry, options, samples, tests and the
tool `extern/` dependencies. Importing glTF stays a dev-machine step done by
`examples/showcase/tools/ozz_import.sh`, which builds the upstream cmake tools
from the same release tarball.

## Build notes

- Compiled with the `cc` crate: C++17, one static library, `NDEBUG` forced so
  ozz asserts cannot abort the process on malformed archives read through the
  FFI wrapper (`ozz_c.cpp` validates instead).
- `opt_level(2)` is forced in all cargo profiles: the scalar SIMD reference
  ozz uses outside x86 is unusably slow unoptimized.
- No SIMD instruction set is enabled: 0.17.0 ships only SSE and the scalar
  reference, and the reference is used on arm64 (NEON is commented out
  upstream). Consequence: every ozz SoA buffer requires 16-byte alignment
  (`SimdFloat4` is `alignas(16)` on all paths), which the Rust `Pose` type
  guarantees.
- MSVC/Windows: nothing here is clang-specific (`std()`, `NDEBUG`, plain C++17
  sources), but only the macOS/clang arm64 build has been verified.

## Upgrading

Re-download the release tarball, replace `include/` + `src/`, re-check that
`ozz_c.cpp` still compiles (archive payload formats are versioned: skeleton
archives were version 2 and animation archives version 7 in 0.17.0 - older
archives are rejected at load), and update this table plus the fixtures in
`crates/engine-animation/tests/data/`.
