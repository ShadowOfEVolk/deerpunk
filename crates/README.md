# Workspace crates

Folders are prefixed so engine vs gamelib SDK are easy to tell apart.

## `engine-*` / `deerpunk-*` — runtime

| Directory | Cargo package | Role |
|-----------|----------------|------|
| `engine-api` | `deerpunk-engine-api` | Safe Rust facades over MethodDB for game libraries |
| `engine-client` | `deerpunk-engine-client` | Window, input, client ECS, extract, audio backend trait |
| `engine-client-fmod` | `deerpunk-engine-client-fmod` | FMOD audio backend |
| `engine-client-kira` | `deerpunk-engine-client-kira` | Kira audio backend (default) |
| `engine-common` | `deerpunk-engine-common` | ECS world, components, materials, network RPC types, cvar defs |
| `deerpunk-physics` | `deerpunk-physics` | Rapier backend + voxel-volume collision, character controller |
| `engine-world` | `deerpunk-engine-world` | Flecs ECS wrapper, layout meta, prefabs |
| `engine-network` | `deerpunk-engine-network` (wire / session / LAN; rep stays in common) |
| `engine-resource` | `deerpunk-engine-resource` (registry, mesh, texture payloads; loaders in `src/loaders/`) |
| `engine-ffi` | `deerpunk-engine-ffi` | Raw `repr(C)` host ↔ gamelib contract (no engine logic) |
| `engine-host` | `deerpunk-engine-host` | Host process: subsystems, MethodDB, server sim thread, inspector |
| `engine-inspector-protocol` | `deerpunk-inspector-protocol` | JSON-RPC wire protocol for `deerpunk-inspector` |
| `engine-macro` | `deerpunk-engine-macro` | MethodDB proc-macros (`#[methoddb::namespace]` / `bind`) |
| `engine-renderer` | `deerpunk-engine-renderer` | wgpu renderer: GPU scene, frame graph, culling |
| `engine-particles` | `deerpunk-engine-particles` | Engine-side particle backend (effect JSON, sim, net spawn) |
| `engine-server` | `deerpunk-engine-server` | Server tick, game library loading on the sim thread |
| `engine-ui` | `deerpunk-ui` | RmlUi runtime, Lua data models, UI surfaces |
| `engine-gltf` | `deerpunk-engine-gltf` | glTF 2.0 scenes → client-world meshes |

## `sdk-*` — gamelib / mod SDK

| Directory | Cargo package | Rust crate name |
|-----------|----------------|-----------------|
| `sdk-common` | `deerpunk-sdk-common` | `deerpunk_engine_sdk` |
| `sdk-client` | `deerpunk-sdk-client` | empty placeholder lib (depends on `sdk-common`, unused yet) |
| `sdk-macro` | `deerpunk-sdk-macro` | `deerpunk_sdk_macro` (`#[game_component]`, `#[game_system]`) |

Gamelib crates should depend on `deerpunk-sdk-common` (and `deerpunk-engine-ffi`), not on `engine-host` or `engine-common` directly. In practice the showcase **client** also links `engine-common` (and `engine-gltf`) for shared component and `SceneSubmit` types; the showcase **server** stays SDK-only (`examples/showcase/*/Cargo.toml`).

Example games live outside `crates/`: `examples/showcase/client` (`showcase-client`) and `examples/showcase/server` (`showcase-server`).
