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
   default build uses the Kira audio backend; the FMOD variant needs the
   [FMOD SDK](https://shadowofevolk.github.io/deerpunk/guide/intro/getting-started/).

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
  engine-client-kira   Kira audio backend (default)
  engine-client-fmod   FMOD Studio backend (opt-in)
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
