# MethodDB API reference

Game libraries call the engine through **MethodDB**: each function is registered under a stable string `namespace:method` (for example `v1:world:spawn`). At init the host passes a **resolver**; the game library looks up names once and caches function pointers. The manual's [MethodDB in depth](guide/gamelib/methoddb.mdx) page walks through usage; this page is the reference list.

## How names are formed

```text
v1:<namespace>:<method>
```

| Part | Meaning |
|------|---------|
| `v1` | API generation (bump only on breaking ABI changes) |
| `namespace` | Subsystem (`world`, `net`, `audio`, …) |
| `method` | Operation within that namespace |

Bindings are declared in the host with `#[methoddb::namespace]` and `#[methoddb::bind]`. The **scope** attribute lists which DLLs may resolve the method: `"server"`, `"client"`, or both.

## Where implementations live

| Location | Role |
|----------|------|
| `crates/engine-host/engine_methoddb.rs` | Most namespaces (net, world, audio, mesh, …) |
| `crates/engine-host/engine_api/*.rs` | Renderer, materials, resources (colocated with subsystem) |
| `crates/engine-host/server_ctx.rs` | Same namespaces, bound to the server-thread world |
| `crates/engine-host/cmd.rs` | `v1:cmd` |
| `crates/engine-host/cvar.rs` | `v1:cvar` |
| `crates/engine-api` | Safe Rust facades that resolve the same names |

The host builds a **MethodDB** table at startup; the game library never links against `engine-host`.

## Bootstrap (game library exports)

The client game library loads first, on the main thread (`Host::load_client_dll` calls `client_init` immediately); the server library loads second, on the server sim thread (`src/main.rs` calls `load_client_dll` before `load_server_dll`). Both init exports receive:

- `version` — must match the engine API version
- `ctx` — opaque `*mut u8` pointing at the host (only passed into MethodDB callbacks)
- `resolver(name, len)` — returns a function pointer or null

Typical exports:

| Export | Called when |
|--------|-------------|
| `server_init` | Server (or listen-server) game logic starts |
| `server_frame(dt)` | Fixed or variable simulation step |
| `server_shutdown` | Tear down |
| `client_init` | Client-side game code starts |
| `client_frame(dt)` | Per-frame client logic (input, prediction, UI hooks) |
| `client_pre_render(dt)` | After network apply, before scene extract |
| `client_post_frame(dt)` | After render |
| `client_shutdown` | Tear down |

Use `deerpunk_engine_api::EngineApi` (or `deerpunk_engine_sdk`) to wrap the resolver; do not call raw function pointers from scattered code.

---

## `v1:engine`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `frame` | Host frame hook (internal scheduling) |
| `shutdown` | Request engine shutdown |

---

## `v1:world`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server and client (server-only methods on server DLL)

| Method | Purpose |
|--------|---------|
| `spawn` | Create empty entity |
| `spawn_child` | Create entity under a parent |
| `set_parent` | Reparent an entity |
| `destroy` | Destroy entity (server scope) |
| `destroy_deferred` | Queue destroy until after `ecs_progress` (use from Flecs OnUpdate systems) |
| `has` / `get` / `set` / `remove` | Component access on authoritative world |
| `clear` | Clear world (stub / limited) |
| `set_entity_name` | Set Flecs entity name |
| `free_value` | Companion for `get` lifetime |
| `spawn_prefab` | Instantiate prefab by name |
| `spawn_bundle` | Spawn from bundled description |
| `component_register` | Register component type (server) |
| `query` / `query_count` / `query_matches` | Entity queries |
| `query_prepare` / `query_execute` | Prepared queries |
| `system_register` | Gamelib Flecs OnUpdate system (`query`, callback, `user_data`, **`interval_secs`**) |
| `system_set_stage` | Move a registered system to another Flecs stage |
| `system_set_interval` | Update Flecs `interval` on an existing system id |

The authoritative world lives on the **server sim thread**; these methods marshal to it. Clients receive replicated state; see [network.md](network.md) and the manual's [worlds and scenes](guide/world/world-and-scenes.mdx) page.

---

## `v1:client_world`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client

Client-side ECS for presentation: extra meshes, particles, local-only entities. Same shape as world (`spawn`, `get`, `set`, `query`, …) but does not affect server authority.

| Method | Purpose |
|--------|---------|
| `spawn` / `destroy` / `remove` | Entity lifecycle on the client world |
| `has` / `get` / `set` | Component access |
| `is_alive` | Entity liveness |
| `get_parent` / `set_parent` | Hierarchy |
| `component_register` | Register component type |
| `query` | Entity queries |
| `system_register` | Flecs OnUpdate on client world (runs in host `client.tick_world` / `ecs_progress`) |
| `system_set_stage` / `system_set_interval` | Stage / throttle interval for a registered client system |
| `register_observer` | Flecs observer on the client world |

**Safe wrapper:** `crates/engine-api/src/client_world.rs`

---

## `v1:mesh`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** client, server

| Method | Purpose |
|--------|---------|
| `create` / `create_with` / `update` | **Retired unpacked upload** — kept for ABI stability, always reports failure (log + `0`). Meshes must arrive packed |
| `create_packed` | Insert a mesh from packed vertex bytes + caller AABB (`allocator_id` 0 = default slab) |
| `update_packed` | Replace a mesh's vertex/index storage from packed bytes, same handle |
| `get_buffer` | Resize a mesh's vertex/index storage; returns pointers for in-place writes |
| `mark_dirty` | CPU bytes changed — renderer re-uploads on the next extract |
| `register_allocator` / `allocator_id` | Custom mesh heap tags |
| `pin` / `unpin` | Keep a mesh's GPU upload alive while an owner holds it |
| `content_id` | Stable content id for GPU deduplication |
| `release` | Removed — **panics**. Mesh lifetime is owned by the MeshRegistry and reclaimed by its per-frame sweep; drop the `Mesh3D` component or destroy the entity instead |

Mesh lifetime is owned by the host **MeshRegistry**. The safe wrapper routes packed [`Mesh`]es through the packed binds (`MeshApi::create_from_mesh`, `update_from_mesh`); an unpacked mesh returns `INVALID` / `false`.

---

## `v1:bone_buffer`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** client

| Method | Purpose |
|--------|---------|
| `alloc` / `free` / `write` | GPU bone palette uploads for skinned meshes |

---

## `v1:net`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `client_cmd` | Run client console command string |
| `in_game` | Whether client finished join (`InitDone`) |
| `msg_register` / `msg_send` / `msg_hook` | **User messages** — named binary channels (see [network.md](network.md)) |
| `send_usercmd` | Client → server movement/input cmd |
| `send_client_command` | Client → server console command line (CLC) |
| `pop_client_command` | Server pops one queued client command (slot + line) |
| `player_net_id` | Local player network id |

User messages are the usual way to send game-specific payloads (inventory, chunks, HUD) without extending the core `SVC` enum.

---

## `v1:players`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `set_entity` / `local_entity` | Map slot ↔ entity |
| `get_usercmd` | Server reads buffered user cmd for slot |
| `set_simorg` / `clear_simorg` | Prediction / correction helpers |
| `usercmd_ack` / `usercmd_outgoing` / `usercmd_sent_time` | Cmd sequencing |
| `server_feet` | Authoritative feet position for slot |
| `prediction_correction` | Client-side correction hint |
| `usercmd_lookup` | Historical cmd lookup |

---

## `v1:move`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** client only

| Method | Purpose |
|--------|---------|
| `snapshot` | Movement prediction snapshot for local player |

---

## `v1:client`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** client

| Method | Purpose |
|--------|---------|
| `set_view_net_id` | Which entity drives the main camera |
| `scene_time` | Renderer scene time (seconds) |
| `view_ray` | Eye position + forward for traces / audio |
| `debug_aabb` | Debug draw AABB |

---

## `v1:scene`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** client

| Method | Purpose |
|--------|---------|
| `insert` | Persistent scene object from a `SceneSubmit`; returns the slot id |
| `update_aux` | Rewrite `material_data.y` of a slot |
| `update_material` | New material for a slot (shader + GPU row re-resolved from the handle) |
| `set_hidden` | Hide / show a slot without dropping it |
| `remove` | Drop a slot; its id is reused by later inserts |
| `epoch` | Scene clear epoch; drop cached slot ids when it changes |

Record layout: `crates/engine-common/scene_submit.rs` (`SceneSubmit`, `SceneSubmitBin`). Slots are persistent: slots with a non-zero `entity` are dropped by the engine when that client-world entity is destroyed, slots with `entity == 0` stay until the submitter removes them.

**Safe wrapper:** `crates/engine-api/src/scene.rs`

---

## `v1:server`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server

| Method | Purpose |
|--------|---------|
| `set_enabled` / `is_enabled` / `activated` | Server module toggles |
| `sim_time_secs` | Monotonic sim seconds while server enabled (read-only; host advances each tick) |

---

## `v1:audio`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server and client (`set_world_mesh` client-only block)

| Method | Purpose |
|--------|---------|
| `play_2d` | One-shot or looping 2D event; returns `sound_id` |
| `play_3d` | One-shot 3D at world origin |
| `start_attached` | Looping sound following entity |
| `stop_sound` | Stop by `sound_id` |
| `set_world_mesh` | Optional spatial audio scene mesh (client) |

Server-driven sounds are queued as `SVC::SoundPlay` packets; see [network.md](network.md) for today's delivery scope. Event definitions load from the game datapack (`sound_banks`, `sound_events`).

**Safe wrapper:** `crates/engine-api/src/audio.rs`

---

## `v1:renderer`

**Source:** `crates/engine-host/engine_methoddb.rs`, `crates/engine-host/engine_api/renderer.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `load_texture` | Legacy texture slot upload |
| `upload_texture_raw` | Raw RGBA upload |
| `set_scene_lighting` | Sun, ambient, point lights uniform |
| `set_scene_fog` | Scene fog parameters |
| `set_sky_palette` / `set_procedural_sky` / `set_gamelib_sky` | Sky pass data |
| `load_shader` / `reload_shaders` | Shader hot reload |
| `shader_vertex_size` | Stride of the `#@vertex` layout a loaded shader parsed (`0` if unknown) |
| `capture_request` / `capture_take` | One-shot clean-frame capture: request, then poll RGBA8 out |

Rendering uses **linear HDR** internally; tonemapping runs in the post pass. Albedo uploads should be **linear** unless the material marks sRGB sampling. Lightmaps are texture URIs on a material — there is no separate lightmap upload method.

---

## `v1:materials`

**Source:** `crates/engine-host/engine_api/materials.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `load` | Load `.mat.json` by path → asset id (0 = failed) |
| `load_with_defines` | Load `.mat.json` with extra comma-separated shader defines (dedup key `path#defines`) |
| `resolve` | Resolve a material asset id into a client `MaterialHandle` (GPU row) |
| `create` | Create material at runtime: shader path + defines + props JSON |
| `reload` | Hot-reload material file |
| `set_texture` | Update a texture property on an existing material |

---

## `v1:physics`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `trace_line` | Line trace against the server physics world: Rapier query pipeline merged with registered voxel volumes (DDA) |
| `create_shape` / `destroy_shape` | Collider shapes |
| `create_parts` / `destroy_parts` | Compound bodies |
| `set_body_linvel` | Set a body's linear velocity by entity |
| `cast_capsule` | Swept capsule (dynamic) |

Implemented against the server world's physics engine (`ServerThreadCtx`); the registered binds without a server thread are no-op fallbacks.

---

## `v1:input`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client (meaningful on client)

| Method | Purpose |
|--------|---------|
| `is_key_down` | Key state |
| `mouse_dx` / `mouse_dy` | Relative mouse delta |
| `take_mouse_wheel` | Wheel delta since last frame |
| `set_relative_mouse` | Capture mode |

---

## `v1:ui`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** registered for both DLLs, but every method runs on the **client engine** — without one it logs and returns `-1`

| Method | Purpose |
|--------|---------|
| `load` / `unload` | RmlUi document |
| `show` / `hide` | Visibility |
| `lua_eval` | Run Lua in document context |
| `data_model_set_bool` / `_number` / `_string` | Bind UI model fields |
| `data_model_apply` | Batch path writes (`rows.2.icon`) + array resize; negative return = `-(failed op index + 1)` |
| `screen_sprite` | Queue a screen-space sprite (texture + rect) drawn over the gamelib UI this frame |

**UI Surfaces** (engine-ui core, `UiRuntime` methods): offscreen RmlUi
contexts rendered into their own `UiFrame` stream for gamelib (first use —
inventory cursor item). `surface_create(id, w, h)` / `surface_destroy(id)` /
`surface_load_document(id, path)` / `surface_data_model_open(id, model,
lua_src_or_.lua_path)` / `surface_data_model_apply(id, ops)` /
`surface_frame(id) -> Option<UiFrame>`. `id` is a nonzero u32 chosen by the
caller (0 = main UI); mesh ids are per-surface, texture ids shared with
main; the main `dp_ratio` is inherited at creation (call `set_dp_ratio`
first on Retina/HiDPI); `surface_frame` is dirty-only and runs on its own
RmlUi cycle, independent of the main UI throttle.

---

## `v1:cmd` / `v1:cvar`

**Source:** `crates/engine-host/cmd.rs`, `crates/engine-host/cvar.rs`  
**Scope:** server, client

| Namespace | Methods |
|-----------|---------|
| `v1:cmd` | `register`, `execute` |
| `v1:cvar` | `set`, `get_f32` |

Console and config files (`autoexec.cfg`, `config.cfg`) run through the command system at init.

---

## `v1:log`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `write` | Log line from game library |

---

## `v1:resources`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `register` | Register resource loader type |
| `load_material` | Load a material asset by path → asset id |
| `is_loaded` | Poll whether an asset id finished loading |

**ResourceManager** details: [assets.md](assets.md) and the manual's [resources and loaders](guide/assets/resource-pipeline.mdx) page.

---

## `v1:schedule`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `add_system` / `clear` / `run` | ECS schedule systems (legacy path) |

---

## `v1:particles`

**Source:** `crates/engine-host/engine_methoddb.rs`, `crates/engine-host/server_ctx.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `spawn_burst` | Spawn a burst of an engine catalog effect on the client (position, velocity, serialized `SpawnPayload` JSON, `{}` = template defaults) |
| `set_world_collider` | Register the world raycast hook used by `collide_world` affectors (client particle tick) |
| `emit` | Server: emit a particle burst to all play-phase clients (`SVC` particles packet) |

Effects load from `<gamedir>/particles/*.json`; see the manual's [particles](guide/world/particles.mdx) page.

---

## `v1:profile`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** server, client

| Method | Purpose |
|--------|---------|
| `zone_begin` / `zone_end` | CPU profiling zone in the host's gamelib collector (tracy spans on tracy builds) |
| `frame_mark` | Profiling frame boundary |

---

## `v1:host`

**Source:** `crates/engine-host/engine_methoddb.rs`  
**Scope:** mixed (see each method)

| Method | Typical scope | Purpose |
|--------|---------------|---------|
| `register_main_console` | server | Kept no-op — gamelib commands register directly on the shared `CmdSystem` |
| `start_listen_map` | client | Start / switch the listen-server world (queues the map load on the sim thread) |
| `loader_queue_set` / `loader_queue_clear` | server, client | Drive the loading-screen queue (active, done/total, status, hint) |
| `flush_pending_albedos` | client | Kept legacy hook — near no-op; albedo/lightmap upload goes through material texture URIs |
| `refresh_stream_meshes` | client | Streaming mesh refresh |
| `client_track_static` | client | Static mesh tracking |
| `client_apply_mesh_uri` | client | Apply mesh from URI (`Mesh3D` on the client ECS) |

---

## Resolver flow (diagram)

```mermaid
sequenceDiagram
    participant Host
    participant MethodDB
    participant GameDLL
    participant EngineApi

    Host->>GameDLL: server_init(ctx, resolver)
    GameDLL->>MethodDB: resolve("v1:world:spawn")
    MethodDB-->>GameDLL: fn pointer
    GameDLL->>EngineApi: cache in EngineApi struct
    loop each frame
        Host->>GameDLL: server_frame(dt)
        GameDLL->>EngineApi: world.spawn()
        EngineApi->>MethodDB: v1:world:spawn(ctx, ...)
    end
```

---

## POD rules for components

Components exchanged through `world:get` / `world:set` must be `#[repr(C)]` plain data: no `String`, `Vec`, or Rust references in the layout. Register types with `component_register` or the SDK `#[game_component]` macro. Violations break FFI and replication.
