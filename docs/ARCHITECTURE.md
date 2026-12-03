# Architecture

deerpunk splits **simulation** (server), **presentation** (client), and **GPU** (renderer) into separate crates. A single **host** process loads your game libraries (client and server) and drives the frame loop.

## Crate map

```mermaid
flowchart TB
    subgraph bin [Executable]
        EXE[deerpunk]
    end
    subgraph host_layer [engine-host]
        HOST[Host]
        MDB[MethodDB]
        DLL[Game library loader]
    end
    subgraph sim [Simulation]
        SRV[engine-server]
        COM[engine-common ECS + physics]
    end
    subgraph present [Presentation]
        CL[engine-client]
        REN[engine-renderer]
    end
    subgraph wire [Networking]
        NET[engine-network]
    end
    EXE --> HOST
    HOST --> MDB
    HOST --> DLL
    HOST --> SRV
    HOST --> CL
    HOST --> NET
    CL --> REN
    SRV --> COM
    CL --> COM
    DLL -.->|v1:* calls| MDB
```

| Crate | Responsibility |
|-------|----------------|
| `engine-host` | Owns subsystems, loads game DLLs, exposes MethodDB |
| `engine-server` | Server sim thread: tick, networking glue, no window |
| `engine-client` | Window, input, scene extract, audio backend hook |
| `engine-renderer` | wgpu: snapshots → HDR frame → tonemap |
| `engine-common` | ECS world, components, physics, materials types |
| `engine-network` | Packets, user cmds, replication messages |
| `engine-resource` | Files, meshes, shaders, WAD loaders |
| `engine-particles` | Engine-side particle sim + catalog + net spawn |
| `engine-ui` | RmlUi runtime (`deerpunk-ui`) |
| `engine-gltf` | glTF scenes → client-world meshes |
| `engine-api` | Safe Rust API for game libraries |

The full workspace table lives in [crates/README.md](../crates/README.md).

### Dependency rules

- **Game libraries** link the SDK (`deerpunk-sdk-common`, `engine-api`, `engine-ffi`) — never `engine-host` or `engine-server`. The rule says no direct `engine-common` either; in practice the showcase **client** library does link it for shared component and `SceneSubmit` types (`examples/showcase/client/Cargo.toml`), while the showcase **server** stays SDK-only.
- **Renderer** consumes `RenderSnapshot` only; it does not query ECS.
- **Client** reads the world through extractors; it does not run authoritative gameplay.

Three contracts:

1. **MethodDB ABI** — string methods + opaque `ctx` ([api.md](api.md)).
2. **Internal Rust API** — `World`, schedules, physics inside the host.
3. **Render contract** — `RenderScene` / mesh draws / cameras ([renderer.md](renderer.md)).

---

## Startup sequence

```mermaid
sequenceDiagram
    participant EXE as Executable
    participant Host
    participant FS as gamedir / FS
    participant DLL as Game libraries
    participant Client as ClientEngine

    EXE->>Host: Host::new
    EXE->>Host: initialize(gamedir)
    Host->>FS: mount gamedir, init UI + audio
    Host->>DLL: load_client_dll → client_init(resolver) on main
    Host->>DLL: load_server_dll → server_init(resolver) on sim thread
    Host->>Host: exec {gamename}.rc, start inspector
    loop Host::run
        Host->>Host: frame(dt) + render_frame(dt)
    end
```

The client library loads first, on the main thread (`src/main.rs` calls `load_client_dll` before `load_server_dll`; `crates/engine-host/lib.rs` runs `client_init` immediately). The server library loads onto the **server sim thread**, which runs `server_init` and then every `server_frame`; the main thread only execs the game's `{gamename}.rc` and starts the inspector once the sim thread reports the library started. UI and audio backends initialize before either library so `v1:ui:*` works from `server_init`.

---

## Server vs client

| | Server | Client |
|---|--------|--------|
| **World** | Authoritative ECS + physics | Replica + `client_world` for local FX |
| **Code entry** | `server_frame` | `client_frame`, `client_pre_render`, … |
| **Input** | Reads `UserCmd` per player slot | Samples keyboard/mouse → sends `UserCmd` |
| **Rendering** | May call renderer for dedicated tools | Full window, cameras, UI |
| **Truth** | Decides gameplay outcomes | Predicts locally, accepts corrections |

In a **listen server**, host runs server and client in one process: server simulates, client draws and sends cmds to localhost.

```mermaid
flowchart LR
    subgraph server_side [Server side]
        UC[UserCmd in]
        SIM[server_frame + physics]
        REP[Replication out]
    end
    subgraph client_side [Client side]
        IN[Input]
        PRED[Prediction optional]
        EXT[Render extract]
        GPU[Renderer]
    end
    IN --> UC
    SIM --> REP
    REP --> PRED
    PRED --> EXT
    EXT --> GPU
```

The client **must not** treat local-only actions as authoritative for other players. Use server decisions delivered via replication or user messages.

---

## Frame loop

`Host::run` alternates a **game half** (`Host::frame`) and a **render half** (`Host::render_frame`); the server sim ticks on its own thread in parallel.

```mermaid
flowchart TD
    subgraph game [Game half — Host::frame]
        A[Console / UI commands] --> B[Apply incoming packets]
        B --> C[Replication sync client world]
        C --> D[client_frame dt]
        D --> E[client ecs_progress]
        E --> K[client_post_frame]
    end
    subgraph render [Render half — Host::render_frame]
        F[Pipelined submit wait] --> G[client_pre_render]
        G --> H[Extract: sync_world_transforms + RenderScene]
        H --> I[Snapshot / cull / encode frame graph]
        I --> J[Submit + present]
    end
    K -.next half.-> F
```

- **Extract** runs on the client: `sync_world_transforms` resolves the `TransformComponent` parent chains first (inside `ClientEngine::extract_scene_view`), then prepared queries and `SceneSync` diff entities with `Mesh3D`, `SkinnedMesh3D`, terrain splats, cameras and lights into the persistent GPU scene.
- **`client_post_frame` is part of the game half** — it runs right after the client ECS tick, not after render.
- **HDR pipeline**: lighting accumulates in linear space; tonemapping is a dedicated pass (exposure controlled via renderer cvars on the host).

The manual's [frame pipeline](guide/rendering/frame-pipeline.mdx) page walks the render half in detail.

---

## Game library (gamelib)

Your game ships as a **`cdylib`**:

- **Server exports** — init, frame, shutdown for rules, spawning, damage, etc.
- **Client exports** — rendering hooks, prediction, UI, local effects.

The engine does not embed game rules. It only provides systems through MethodDB.

Component types used in replication must match on server and client (same size, alignment, field order). Register components before spawn.

Exports, install macro and lifecycle details: the manual's [game library lifecycle](guide/gamelib/lifecycle.mdx) page.

---

## MethodDB (summary)

All cross-boundary calls use **`v1:namespace:method`** resolved at init. Implementations live in `engine-host` (see [api.md](api.md) for the full list).

Do not expose `Host` struct pointers to game code — only `ctx: *mut u8` passed into each callback.

---

## Related documents

- [api.md](api.md) — MethodDB namespaces and methods  
- [network.md](network.md) — packets, replication, user messages  
- [assets.md](assets.md) — materials, meshes, gamedir layout  
- Manual: [introduction](guide/intro/introduction.mdx) · [getting started](guide/intro/getting-started.mdx) — start here if you are new to the engine  
