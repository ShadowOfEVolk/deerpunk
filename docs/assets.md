# Assets and content

All game content lives under **`gamedir`** — the directory passed to the host at startup (see the manual's [the gamedir](guide/assets/gamedir.mdx) page). Paths in JSON and scripts are relative to this root unless prefixed with `file://`.

### `internal://` (engine-embedded)

Some shared assets ship **inside the engine binary** (no gamedir copy). Use the `internal://` URI scheme:

| URI | Purpose |
|-----|---------|
| `internal://shaders/inc/dither.wgsl` | Bayer / blue / white screen dither helpers |
| `internal://shaders/inc/mesh_uniform_slot.wgsl` | `mesh_uniform_slots` + `mesh_mu_slot` for MDI batching |

In WGSL, `#include` accepts the same paths:

```wgsl
#include "internal://shaders/inc/dither.wgsl"
```

Add new files under `crates/engine-resource/assets/internal/` and register them in `internal_assets.rs` (`include_str!`).

Game files under `gamedir/shaders/inc/` still override nothing automatically — pick either gamedir copy or `internal://` explicitly.

## CPU billboard particles (`deerpunk-engine-particles`)

Generic sim + mesh build: `LiveParticle`, affectors, `integrate_live`, `push_billboard_quad`. ECS upload stays in gamelib (`BillboardParticleHost` in ohmyblock). Manual: [particles](guide/world/particles.mdx).

---

```text
gamedir/
  configs/          autoexec.cfg, config.cfg
  shaders/          .wgsl sources
  materials/        .mat.json
  maps/             map files / prefab spawns
  prefabs/          entity prefab JSON
  textures/         source art (also atlases)
  sound/            optional FMOD banks
  datapacks/        modular JSON + media packs
```

Datapacks add blocks, items, sound banks, particles, and UI without recompiling the engine.

---

## Resource pipeline

Full walkthrough in the manual: [resources and loaders](guide/assets/resource-pipeline.mdx).

```mermaid
flowchart LR
    GD[gamedir files]
    RM[ResourceManager]
    LOAD[Typed loaders]
    GPU[Renderer / materials]

    GD --> RM
    RM --> LOAD
    LOAD --> GPU
```

| Loader | Types |
|--------|--------|
| File | Raw bytes, text |
| Shader | `.wgsl` via `file://` |
| Internal | Embedded `internal://…` (WGSL text) |
| Texgen | Generated fallback textures (`texgen://`) |
| WAD | Legacy archive textures |

`AudioClip` loads through the File loader (`"audio"` type) for the Kira backend. Games register more loaders with `v1:resources:register` (glTF registers `gltf://` textures this way); mesh bytes arrive packed through the `v1:mesh` namespace, not a file loader.

---

## Materials

Materials are JSON descriptors (`materials/*.mat.json`) loaded through **`v1:materials:load`**: shader path, optional shader defines, and property values.

| Field (typical) | Role |
|-----------------|------|
| Shader path | WGSL entry |
| Shader defines | `shader_defines` variant selection |
| Texture slots | Albedo, normal, lightmap (texture URIs; `#lightmap:` URIs attach baked light) |
| Params | Colors, factors exposed to shader |

Pipeline state is **not** in the material file: blend mode, pass, sort queue, skinning and texture filtering are declared in the **`#@shader` header of the WGSL** (`pass=mesh_opaque|mesh_transparent`, `queue=N`, `blend=additive`, `filter=linear`, `skinned` — `crates/engine-common/material/shader_meta.rs`). Depth write follows the pass (`mesh_transparent` blends with depth write off).

**Color space:** use **linear RGB** for albedo tints and CPU-side color uploads unless the material marks the texture as sRGB. The renderer works in **HDR linear**; final display goes through tonemapping.

Methods:

- `v1:materials:load` — load from gamedir path  
- `v1:materials:load_with_defines` — load with extra shader defines  
- `v1:materials:resolve` — asset id → client `MaterialHandle`  
- `v1:materials:create` — runtime material from shader path + props  
- `v1:materials:set_texture` — bind atlas or upload slot  
- `v1:materials:reload` — hot reload after shader edits  

Details in the manual: [materials](guide/materials/materials.mdx), [textures](guide/materials/textures.mdx).

---

## Meshes

| API | Use |
|-----|-----|
| `v1:mesh:create_packed` / `update_packed` | Upload packed vertex bytes + caller AABB (the only live upload path) |
| `v1:mesh:get_buffer` / `mark_dirty` | Resize CPU storage in place / flag for re-upload |
| `v1:mesh:register_allocator` / `allocator_id` | Tagged allocators for streaming chunks |
| `v1:mesh:pin` / `unpin` | Keep GPU bytes alive while an owner holds them |
| ResourceManager mesh URI | Static assets from file |

The unpacked `v1:mesh:create` / `create_with` / `update` binds still exist but always report failure; `v1:mesh:release` is removed (panics) — mesh lifetime is owned by the `MeshRegistry` sweep, so drop the `Mesh3D` component instead.

Assign meshes on entities with **`Mesh3D`** (server world or **`client_world`** for local-only geometry).

Streaming worlds call host helpers:

- `v1:host:client_track_static`  
- `v1:host:client_apply_mesh_uri`  
- `v1:host:refresh_stream_meshes`  

Mesh layout details: the manual's [meshes](guide/assets/meshes.mdx) and [vertex layouts](guide/materials/vertex-layouts.mdx) pages.

---

## Textures and atlases

- **`v1:renderer:upload_texture_raw`** — direct RGBA upload.  
- **`v1:host:flush_pending_albedos`** — kept legacy hook, near no-op; albedo and lightmap uploads go through material texture URIs today.  

Block/voxel games often pack tiles into a single atlas; materials sample with atlas rect UVs in the vertex format. Lightmaps are texture URIs on the material (a `#lightmap:` URI property), not a separate upload.

---

## Shaders

Shaders live in `gamedir/shaders/`. The renderer loads them by URI; include files use `#include "inc/..."` relative to the shader directory (or `internal://shaders/inc/...` for the engine-embedded includes). Authoring details: the manual's [writing shaders](guide/materials/shader-authoring.mdx) page.

After editing WGSL on disk:

- `v1:renderer:reload_shaders` — refresh pipeline cache  
- Or restart the client during development  

Pass order (world, sky, tonemap, UI) is defined in the client render graph — game code influences passes through materials and `v1:renderer:set_scene_lighting` / sky methods.

---

## Sound events (datapack)

Kira backend reads:

- `datapacks/*/sound_banks/*.json` — event name → clip list, volume, pitch  
- `datapacks/*/sound_events/*.json` — single-event files  

Play by logical name from **`v1:audio:play_2d`** / **`play_3d`**. FMOD backend uses bank files under `gamedir/sound` when configured instead. See the manual's [audio](guide/audio/audio.mdx) page.

---

## Prefabs and maps

Prefabs describe default components for spawned entities. The server spawns with **`v1:world:spawn_prefab`**. Clients receive the prefab schema (**`SVC::PrefabDef`**) once per classname at join, then **`SVC::StreamIn`** per entity — see [network.md](network.md).

Maps reference prefab names and transforms; exact map format depends on your game layer. Details: the manual's [prefabs and maps](guide/assets/prefabs-and-maps.mdx) page.

---

## Related

- [api.md](api.md) — MethodDB for materials, mesh, renderer, audio  
- [ARCHITECTURE.md](ARCHITECTURE.md) — extract and render path  
- [network.md](network.md) — replicating entities that reference materials/meshes  


[You have received this identical output 3 times. Re-reading 'C:/Users/elekt/dev/deerpunk/docs/assets.md:raw' will not change it — use a narrower selector (path:A-B), or proceed with the edit.]