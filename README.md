<div align="center">

<img src="docs/src/assets/brand/logo-plate.svg" width="120" alt="The deerpunk mark: a pixel deer with one bone antler, one rust antler and an ice-blue eye">

# deerpunk

**Modular game engine: authoritative server simulation, client-side rendering,
MethodDB API for game libraries.**

[![Manual](https://img.shields.io/badge/manual-online-a8471a?logo=readthedocs&logoColor=white)][manual]
[![Manual build](https://img.shields.io/github/actions/workflow/status/ShadowOfEVolk/deerpunk/docs.yml?branch=main&label=manual%20build)][workflow]

<a href="https://shadowofevolk.github.io/deerpunk/guide/world/animation/">
  <img src="docs/guide/world/figures/fox-run-loop.webp" width="640"
       alt="The showcase's Fox, skinned and animated by the engine: a running cycle seen from the side.">
</a>

</div>

deerpunk is a game engine in the GoldSrc lineage, modern on the GPU. One engine binary, a
directory of game content, and the game itself as two dynamic libraries the host loads — an
authoritative server simulation and a client. Game code talks to the engine only through
**MethodDB**: stable string names (`v1:*`) resolved once at init into function pointers.

## Features

- 🌐 **Built-in multiplayer** — authoritative server simulation, client prediction and interpolation, and entity replication based on relevance to each client.
- 🧩 **Separate client and server game libraries** — one engine executable loads both; game code calls the engine through the versioned **MethodDB** C ABI.
- 🧱 **ECS worlds and data-driven prefabs** — build entities from JSON components and extend the engine with game-defined components and systems.
- 📦 **Asset and resource manager** — URI-based asset loading, resource caching, and custom loaders registered by game libraries.
- ⚡ **Persistent GPU scene** — keep mesh and instance data resident on the GPU and update what changes instead of rebuilding the scene every frame.
- 👁️ **GPU-driven rendering** — compute frustum and Hi-Z occlusion culling, batched indirect draws, and separate opaque and transparent streams.
- 🎥 **Stacked cameras** — per-camera visibility masks and depth targets for overlays such as first-person viewmodels.
- 💡 **HDR lighting and post-processing** — clustered lights, shadows, ambient occlusion, tonemapping, and configurable post effects.
- 🎨 **Data-driven materials** — material assets, custom WGSL shaders, shader variants, and explicit vertex layouts.
- 🦴 **Skeletal animation with ozz** — skinned meshes, clip playback, crossfades, bone-masked layers, and additive pose overrides.
- 🧊 **Rapier physics** — rigid bodies, colliders, sensors, raycasts, and character movement queries.
- ✨ **Data-driven particles** — burst and continuous emitters, sprite atlases, gravity and world collision, and server-triggered effects.
- 🖼️ **glTF scene loading** — bring meshes, materials, skins, and animation clips into the engine.
- 🖥️ **RmlUi with Lua** — styled documents, scripted interfaces, and data binding for menus and HUDs.
- 🔊 **Replaceable audio backend** — Kira by default, with a provider API for game integrations such as FMOD.
- 🔍 **Live inspection and headless automation** — WebSocket inspector, console commands and cvars, frame stepping, and scripted captures.

[deerpunk-gold](https://github.com/ShadowOfEVolk/deerpunk-gold) extends game libraries
with GoldSrc BSP, WAD, MDL, and SPR support outside the engine core.

## Quick start

1. Clone and fetch the third-party submodules (RmlUi, freetype, Lua; SDL2 and the rest
   compile from source, so a CMake and a C/C++ compiler must be on `PATH`):

   ```sh
   git clone --recurse-submodules https://github.com/ShadowOfEVolk/deerpunk
   cd deerpunk
   ```

2. Build the engine binary. The first build compiles SDL2, RmlUi, freetype and Lua;
   expect several minutes:

   ```sh
   cargo build
   ```

3. Build the showcase libraries and launch the game:

   ```sh
   ./examples/showcase/run.sh
   ```

   The showcase menu opens; `occlusion` needs no download. For the Bistro street
   scene, run `python3 prepare_bistro.py` inside `examples/showcase` first. The
   default build uses the Kira audio backend through the engine's own SDL output.

Details and troubleshooting: [Getting started][getting-started] in the manual.

## The manual

The full manual lives at **[shadowofevolk.github.io/deerpunk][manual]**: the game library
lifecycle, MethodDB, worlds and physics, networking, the renderer, materials and shaders,
assets, UI, tooling. Every page is also plain Markdown for LLM readers —
[`llms.txt`][llms] indexes the manual, each page has a `.md` twin, and
[`llms-full.txt`][llms-full] holds everything in one file. The sources live in
[`docs/`](docs/README.md).

## Building a game

- A game is two `cdylib`s the host loads at fixed points of every tick, frame and render:
  [Creating a project][creating-a-project] walks through the workspace, the gamedir and the
  exports.
- Engine services resolve through MethodDB names only: [MethodDB in depth][methoddb] and the
  [API reference][methoddb-api] list every namespace with its signature and scope.
- Content is a `gamedir`: configs, shaders, materials, datapacks —
  [The gamedir][gamedir] explains how every relative path resolves.

For a working example, see [deerpunk-quake](https://github.com/ShadowOfEVolk/deerpunk-quake).
It runs classic Quake as two game libraries using the original QuakeC simulation and `id1` data.

## Repository layout

```text
crates/
  engine-host          host: subsystems, game DLL loading, MethodDB
  engine-server        server simulation thread (tick, replication glue)
  engine-client        window, input, scene extract, audio hook
  engine-renderer      wgpu: snapshots → HDR frame → tonemap
  engine-common        ECS world, components, physics, material types
  engine-resource      files, meshes, shaders, texture loaders
  engine-gltf          glTF scenes → client-world meshes
  engine-animation     ozz skeletal animation runtime
  engine-particles     particle simulation, catalog, net spawn
  engine-ui            RmlUi runtime
  engine-network       packets, user commands, replication messages
  engine-api, sdk-*    the safe API game libraries build against
  engine-client-kira   Kira audio backend (default); a gamelib can replace it
                       at runtime via `v1:audio:set_provider`
```

The [crate map][architecture] adds the boundary rules: what each layer owns and what may
depend on what.

## Driving the engine from tools

The binary starts on its own: an `@executable_path` rpath finds the bundled SDL2 next to
it. **`--headless`** keeps the window hidden; the frame loop starts paused and renders
full frames while the console has work, so agents and CI run the engine without a display.
A check is a cfg file the engine executes at startup, and it ends itself with `quit` or
`quit <code>` — the exit code is the verdict:

```sh
# /tmp/check.cfg:
//   hook log "test 'bistro' loaded" "shot /tmp/bistro.png; quit" -once -timeout 6000 "quit 1"
//   test bistro
deerpunk --headless +exec /tmp/check.cfg \
  --gamedir examples/showcase/gamedir \
  --cllib examples/showcase/gamedir/dlls/client/client_amd64.dylib \
  --svlib examples/showcase/gamedir/dlls/server/showcase_amd64.dylib
echo $?   # 0 = passed, 1 = the log line did not appear within 6000 frames
```

Add **`-nosound`** (alias **`-noaudio`**) to skip audio output, game audio middleware, and microphone capture
for the launch. It does not require `--headless`.

For an interactive session there is the **inspector** — a WebSocket service over the live
engine (JSON-RPC 2.0, default `127.0.0.1:9000`) with collections, console, frame stepping
and captures — and `deerpunk-studio`'s `deerpunk-mcp` exposes it to AI agents as MCP tools.
See [Inspector and MCP][inspector] and [Headless mode and checks][headless].

[manual]: https://shadowofevolk.github.io/deerpunk/
[workflow]: https://github.com/ShadowOfEVolk/deerpunk/actions/workflows/docs.yml
[getting-started]: https://shadowofevolk.github.io/deerpunk/guide/intro/getting-started/
[llms]: https://shadowofevolk.github.io/deerpunk/llms.txt
[llms-full]: https://shadowofevolk.github.io/deerpunk/llms-full.txt
[creating-a-project]: https://shadowofevolk.github.io/deerpunk/guide/intro/creating-a-project/
[methoddb]: https://shadowofevolk.github.io/deerpunk/guide/gamelib/methoddb/
[methoddb-api]: https://shadowofevolk.github.io/deerpunk/guide/gamelib/methoddb-api/
[gamedir]: https://shadowofevolk.github.io/deerpunk/guide/assets/gamedir/
[architecture]: https://shadowofevolk.github.io/deerpunk/guide/intro/architecture/
[inspector]: https://shadowofevolk.github.io/deerpunk/guide/tooling/inspector-and-mcp/
[headless]: https://shadowofevolk.github.io/deerpunk/guide/tooling/headless-and-scripts/
