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

[Run the showcase](#quick-start) · [Build a game](#building-a-game) · [Read the manual][manual]

## Features

### ⚙️ Game libraries and simulation

- **Runtime**
  - Load separate Rust client and server game libraries through the versioned [MethodDB C ABI][methoddb].
  - Run a listen server alongside the client, or build a `dedicated-server` binary without a window, GPU or audio device.
- **[Flecs worlds][components]**
  - Compose entities from JSON prefabs. Register game components for the server, the client or both.
  - Describe component fields once for prefab loading, live inspection and replication.
- **Server scheduling**
  - Run named systems in registration order on the simulation thread. Set `sv_tickrate` independently of the client's frame rate.
  - Run expensive work such as interaction traces at a lower frequency. Each invocation receives the time elapsed since the last run.
  - Use `sv_showsystems` to see how much of the tick each system consumes.
- **[Signal bus][signals]**
  - Broadcast events or target individual entities. The server drains signals after physics and before replication.
  - Deliver follow-up events in waves. A per-tick budget limits chain reactions and defers remaining work to the next tick.
- **[Rapier physics][physics]**
  - Simulate rigid bodies, colliders and sensors in fixed substeps and write the results back to ECS components.
  - Use raycasts, capsule casts and character controllers for movement and interaction.

### 🌐 Multiplayer

- **Transport**
  - Connect remote clients over UDP or use in-process loopback for a listen server. Both paths use the same packet format.
  - Send time-sensitive input over an unreliable channel so a lost command doesn't hold up newer input.
- **[Entity replication][replication]**
  - Give each networked entity a stable ID. Send its prefab definition once per client, then spawn instances by prefab ID.
  - Mark fields as cold for initial state or hot for subsequent changes. Mark static entities dormant to skip delta updates.
  - Stream entities in and out of each client's area of interest. Set `sv_aoi_radius` to `0` to disable distance filtering.
- **[Local prediction][prediction]**
  - Sample input into `UserCmd` packets and set the send rate with `cl_cmdrate`.
  - Run movement in the client game library and submit the predicted position to the engine for display smoothing.
- **[Snapshot interpolation][prediction]**
  - Buffer remote transforms and interpolate between snapshots. Tune the delay with `cl_interp` or snap across teleports instead of sliding through walls.
- **[User Messages][user-messages]**
  - Send reliable, ordered events such as chat, HUD updates and match results without adding fields to replicated entities.
  - Register up to 255 message names in the same order on both sides. Each message carries a one-byte ID and a payload whose format the game defines.
- **[Voice][voice]**
  - Capture microphone input and encode it with Opus. The server forwards compressed packets to listeners selected by the game, without decoding audio.
  - Reorder incoming packets and conceal losses before handing decoded PCM to the game for playback. Use the same transport for team radio or proximity chat.

### 🎨 Rendering

- **[Persistent GPU scene][gpu-scene]**
  - Keep mesh and instance data resident on the GPU. Reuse scene slots across frames and upload only changed ranges.
- **[Visibility][culling]**
  - Reject geometry outside the camera frustum in compute shaders. Test the remaining bounds against a hierarchical depth buffer (Hi-Z) to skip occluded geometry.
- **[Draw submission][draws]**
  - Batch visible geometry into indirect draws with separate opaque and transparent streams. Group mesh sections under one transform with `MultiMesh3D`.
- **[Cameras][cameras]**
  - Stack cameras with separate visibility masks and depth targets. A first-person weapon can draw over the world without clipping into walls.
- **[Lighting][lighting]**
  - Combine clustered point lights with a procedural sky, clouds and directional sunlight.
  - Spread cascaded shadow map updates across frames and add screen-space ambient occlusion with VBAO.
- **[Post-processing][lighting]**
  - Adapt exposure to changing scene brightness, add bloom and light shafts, then tonemap the HDR image.
  - Apply FXAA and dithering to the scene while keeping the HUD at output resolution.
- **[Materials][materials]**
  - Load material assets or create them at runtime. Share identical materials, choose linear or nearest sampling and update texture pixels in place.
- **[WGSL shaders][shaders]**
  - Declare vertex layouts and material properties in shader annotations. Bind shader variants to console variables to switch features without rebuilding entities.
  - Recompile shaders on demand with `reload_shaders`. A magenta fallback makes failed shaders visible in the scene.

### ✨ Assets, animation and effects

- **[Resource loading][resources]**
  - Load and cache assets by URI. Register custom loaders for game formats or expose generated content under virtual paths.
  - Select loaders by URI scheme, file extension or query parameters. Point multiple aliases at the same cached resource.
- **[Scenes and prefabs][prefabs]**
  - Import glTF scenes with meshes, materials, skins and animation clips.
  - Instantiate reusable JSON prefabs with per-instance component overrides.
- **[Skeletal animation][animation]**
  - Play ozz clips once, loop them or alternate playback direction. Crossfade between clips as movement changes.
  - Blend layers through bone masks to aim while running, or apply additive rotations to individual bones.
- **[Particles][particles]**
  - Define bursts and continuous emitters with sprite atlases, gravity and world collision. Align particles to the surface they hit.
  - Trigger effects from the server, extend simulation with custom affectors and limit each effect's share of the particle pool.

Game formats can live outside the engine. [deerpunk-gold](https://github.com/ShadowOfEVolk/deerpunk-gold)
adds GoldSrc BSP, WAD, MDL and SPR loaders to game libraries.

### 🎛️ UI and audio

- **[RmlUi and Lua][ui]**
  - Build menus and HUDs from styled documents with data binding and Lua scripts.
  - Render independent UI surfaces to textures and update them only when dirty.
- **[Sound events][audio]**
  - Define sound banks in JSON. Pick random clips, vary pitch and volume, or drive them from gameplay parameters such as engine speed.
  - Attach emitters to entities for distance attenuation and stereo panning. Stream long tracks and loop music.
- **[Audio providers][audio]**
  - Use Kira with the engine's SDL output by default, or register a game-provided backend such as FMOD through `v1:audio:set_provider`.

### 🔍 Inspection and automation

- **[Live inspector][inspector]**
  - Inspect client and server entities, component fields, signals and timing data over WebSocket JSON-RPC. Request only changes since a known revision.
  - Step individual frames and capture screenshots with or without the HUD.
- **[Console][console]**
  - Register game commands and cvars alongside engine controls. Run command sequences from configuration files or trigger them when a log line matches.
- **[MCP integration][inspector]**
  - Connect tools through `deerpunk-mcp` over HTTP or stdio. Read logs, query live state or capture a scene from a temporary camera position and restore the player's view.
- **[Headless checks][headless]**
  - Drive the full renderer offscreen with `--headless`. Wait for log events, capture a frame and return a pass or fail exit code to CI.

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
  engine-common        shared components, material types and engine services
  engine-world         Flecs worlds, component layouts and inspection
  deerpunk-physics     Rapier simulation, ECS synchronization and spatial queries
  engine-resource      files, meshes, shaders, texture loaders
  engine-gltf          glTF scenes → client-world meshes
  engine-animation     ozz skeletal animation runtime
  engine-particles     particle simulation, catalog, net spawn
  engine-ui            RmlUi runtime
  engine-network       packets, user commands, replication messages
  engine-voice         microphone capture, Opus and voice buffering
  engine-inspector-protocol  JSON-RPC types shared with inspector clients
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
[components]: https://shadowofevolk.github.io/deerpunk/guide/gamelib/components-and-systems/
[signals]: https://shadowofevolk.github.io/deerpunk/guide/signals/signals/
[physics]: https://shadowofevolk.github.io/deerpunk/guide/world/physics/
[replication]: https://shadowofevolk.github.io/deerpunk/guide/networking/replication/
[prediction]: https://shadowofevolk.github.io/deerpunk/guide/networking/prediction-and-interpolation/
[user-messages]: https://shadowofevolk.github.io/deerpunk/guide/networking/user-messages/
[prefabs]: https://shadowofevolk.github.io/deerpunk/guide/assets/prefabs-and-maps/
[culling]: https://shadowofevolk.github.io/deerpunk/guide/rendering/culling/
[draws]: https://shadowofevolk.github.io/deerpunk/guide/rendering/draw-submission/
[materials]: https://shadowofevolk.github.io/deerpunk/guide/materials/materials/
[console]: https://shadowofevolk.github.io/deerpunk/guide/tooling/console-reference/
[voice]: https://shadowofevolk.github.io/deerpunk/guide/networking/voice/
[gpu-scene]: https://shadowofevolk.github.io/deerpunk/guide/rendering/gpu-scene/
[cameras]: https://shadowofevolk.github.io/deerpunk/guide/rendering/cameras/
[lighting]: https://shadowofevolk.github.io/deerpunk/guide/rendering/lighting-and-post/
[shaders]: https://shadowofevolk.github.io/deerpunk/guide/materials/shader-authoring/
[resources]: https://shadowofevolk.github.io/deerpunk/guide/assets/resource-pipeline/
[animation]: https://shadowofevolk.github.io/deerpunk/guide/world/animation/
[particles]: https://shadowofevolk.github.io/deerpunk/guide/world/particles/
[ui]: https://shadowofevolk.github.io/deerpunk/guide/ui/ui-overview/
[audio]: https://shadowofevolk.github.io/deerpunk/guide/audio/audio/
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
