# Renderer

The GPU stack lives in **`crates/engine-renderer`**. The client (`crates/engine-client`) walks ECS entities and builds a **`RenderScene`**; the renderer turns per-camera **`RenderSnapshot`** data into wgpu command buffers. Game code never touches wgpu directly — only MethodDB renderer calls and components (`Mesh3D`, `DrawMaterial`, …).

## Technology stack

| Layer | Technology |
|-------|------------|
| GPU API | **wgpu** (Vulkan / DX12 / Metal backends) |
| Shaders | **WGSL**, compiled through **naga**; layouts reflected in [`ShaderRegistry`](../crates/engine-renderer/src/shader_registry.rs) |
| Math | **glam** (`Mat4`, frustum, transforms) |
| CPU ↔ GPU structs | **bytemuck** (`Pod` uniforms: `MeshUniform`, `LightsUniform`, …) |
| Color | **Linear HDR** scene color → tonemap → linear LDR → optional `post_fx` WGSL chain → swapchain (sRGB encodes gamma) |
| Scene source | Client **ECS extract** (Flecs queries prepared once in `RenderExtractor`) |
| Profiling | `RenderFrameProfile`, `r_speeds`, graph node timings |

---

## End-to-end pipeline

```mermaid
flowchart TB
    subgraph cpu_extract [CPU — client]
        ECS[Client ECS World]
        EX[RenderExtractor::extract]
        RS[RenderScene — cameras, palettes, lights, sky]
    end
    subgraph cpu_prep [CPU — prepare]
        BS[RenderScene::build_snapshots]
        SN[RenderSnapshot per camera]
    end
    subgraph gpu [GPU — engine-renderer]
        ENC[encode_frame / CommandEncoder]
        UP[upload_prep]
        RG[Forward render graph]
        TM[tonemap_ui → surface]
    end
    ECS --> EX --> RS
    RS --> BS --> SN
    SN --> ENC --> UP --> RG --> TM
```

### 1. Extract (client)

**Where:** `crates/engine-client/render_extractor.rs`  
**When:** Each frame before render, from `ClientEngine::extract_scene_view`.

1. **`sync_world_transforms`** — [`TransformComponent`] + the native flecs `(ChildOf, _)` parent chain → [`WorldTransformComponent`] (hierarchy is **not** render-specific; extract only reads world pose).
2. Extractor runs **prepared ECS queries** (cameras, lights) and hands the world to **`SceneSync`**, which diffs `Mesh3D` statics, `SkinnedMesh3D` and terrain splats into the persistent scene. It outputs:

- **`RenderScene`** — cameras, bone palettes of the frame's skinned slots, point lights, sky.
- `SceneSync` writes the persistent scene only where something actually changed (transform, mesh handle, material, hidden flag); a frame where nothing moved uploads no scene bytes. [`MeshDrawHidden`] is a gamelib visibility marker: the entity keeps its slot and the row only gains the hidden flag (the GPU cull drops it).
- Voxel chunk streams skip extract entirely: the gamelib keeps its slots live through the **`v1:scene:*`** MethodDB namespace (see [GPU scene](#gpu-scene-persistent-slots)) and touches them only on remesh / visibility change.

After extract, the client fills the bone palettes of the live skinned slots (`fill_bone_palettes`) and the procedural sky — the per-frame part of animation; slot rows themselves are diffed in place.

**GPU work during extract:** Uploading new mesh bytes via `Renderer::mesh_retain` / allocators, material resolve, and texture staging — tracked in **`SceneExtractGpuStats`**.

### 2. Prepare (client + renderer types)

**Where:** `ClientEngine` render path, `RenderScene::build_snapshots` in `snapshot.rs`.

| Step | What happens |
|------|----------------|
| **UI prep** | RmlUi → optional `UiFrame` queued on renderer |
| **`build_snapshots`** | For each camera: view/proj, frustum cull, **`CameraRenderSnapshot`** |
| **Audio** | Listener from primary camera view matrix |

Prepare time is split in the profile: `prep_ui_ms`, `prep_snapshot_ms`, `prep_cull_ms` (frustum vs assemble), `prep_cull_gather_ms`, `prep_audio_ms`.

### 3. Encode / frame graph (GPU)

**Pipelined submit (`cl_render_thread 1`):** full GPU encode and swapchain **present** on **main**; only `queue.submit` runs on **`deerpunk-submit`**. At the start of the next frame **`pipelined_submit_wait`** drains the previous job, then presents. **`0`** = sync submit/present on main after encode.

**Where:** `Renderer::encode_frame` → `frame/executor::run_frame_graph`.

One command encoder runs the typed forward passes **in declaration order** (`render_graph::FORWARD_PASSES`; a fixed pass list, not a DAG scheduler):

```mermaid
flowchart LR
    UP[upload_prep]
    SKY[sky]
    CLR[clear_hdr]
    SP[sprites_3d]
    TS[transparent_sort]
    CC[cull_compute]
    DP[depth_prepass]
    HZ[hiz_build]
    CO[cull_occlusion]
    M[mesh]
    PA[particles]
    DB[debug]
    HUD[hud]
    TT[tonemap_ui]
    PF[post_fx]
    UP --> SKY --> CLR --> SP --> TS --> CC --> DP --> HZ --> CO --> M --> PA --> DB --> HUD --> TT --> PF
```

| Node | Role |
|------|------|
| **upload_prep** | Scene upload prep: resolve new slots' meshes, upload dirty `scene_meta`/`scene_geo` rows, rebuild the scene bind groups after a buffer grew; sprite staging; **flush material SSBO** |
| **sky** | Procedural sky + clouds into HDR (skipped if no sky) |
| **clear_hdr** | Solid clear when sky pass absent |
| **sprites_3d** | Billboard / map / font quads (batched by texture) |
| **transparent_sort** | Transparent stream ordering: the `r_transparent_sort` strategy assigns every transparent persistent geo its command position, back-to-front, per camera (skipped when the transparent run is empty) |
| **cull_compute** | GPU cull dispatch: persistent scene → indirect draw commands (opaque stream, then transparent), frustum-only. The primary camera's opaque run is the provisional set the depth prepass draws |
| **depth_prepass** | Depth-only render of the opaque stream into the camera's depth (the camera's depth load semantics move here from the mesh pass); occluder depth first, so occlusion is decided before the mesh pass opens. Skipped when the opaque run is empty |
| **hiz_build** | HiZ depth pyramid of the primary camera's depth-prepass depth (fragment downsample passes storing the **maximum** depth per texel; consumed by the same frame's `cull_occlusion`, see [Culling](#culling)). Primary only |
| **cull_occlusion** | Re-dispatch of the primary camera's opaque run against this frame's pyramid: rewrites the arena's opaque commands with the occlusion verdict before the mesh pass opens. Primary only; skipped without a pyramid or an opaque run |
| **mesh** | The scene's draw streams (one `multi_draw_indexed_indirect` per batch group) — statics, skinned slots and terrain splats alike; the opaque pass loads the prepass depth |
| **particles** | Particle systems draw (instance data uploaded as dirty spans by `particle_arena`) |
| **debug** | Debug line primitives |
| **hud** | 2D HUD instances in HDR |
| **tonemap_ui** | Exposure + tonemap (god rays, FXAA). Writes the linear LDR intermediate when the post chain is active, otherwise **swapchain** |
| **post_fx** | LDR post chain (`gamedir/shaders/post_fx/chain.toml`): fullscreen WGSL passes ping-ponging between two `Rgba16Float` intermediates, last pass → **swapchain**; then one-shot capture copy + RmlUi composite (crisp UI on top of the post-processed scene). No manifest ⇒ pass only does capture + UI. The ohmyblock gamedir ships a 15-pass port of riteg's VHS.V9 filter (`step_00` tape mask … `step_14` final_rgb); `globals.frame` = `floor(elapsed_s * 30)` reproduces riteg's 30 fps `iFrame` authoring rate. No cvars: the chain is configured entirely by `chain.toml` |

Views live outside the pass list: **HDR color** and **surface** come from `FrameCtx`, **depth** from the per-target depth ring (`Renderer::ensure_depth`, one texture per frame-ring slot per `DepthTargetId`; the HiZ build samples the slot the depth prepass just wrote). The frame ring (`renderer/frame_ring.rs`) is one mechanism for every per-frame GPU resource — frame uniforms, depth, the HiZ pyramid, the cull command arenas — each in `FRAME_RING_SLOTS` instances indexed by `Renderer::frame_ring()`, so that under the pipelined submit the next frame never writes what the previous frame still reads.

---

## GPU scene (persistent slots)

**Where:** `crates/engine-renderer/src/gpu_scene.rs` (storage), `crates/engine-client/scene_sync.rs` (ECS diff), `crates/engine-host/engine_methoddb.rs` (`v1:scene:*` FFI).

Everything the mesh pass draws — statics, skinned meshes, terrain splats — lives in **`GpuScene`** as persistent slots:

- **`scene_meta` SSBO** — one [`SceneMetaGpu`] row per slot: model matrix, world bounds, material id + `aux`, layer mask, flags (`hidden` / `transparent` / `skinned`). Mesh shaders read it as `mesh_uniform_slots[slot]`; the `first_instance` of an indirect command **is** the slot index.
- **`scene_geo` SSBO** — one [`SceneGeoGpu`] entry per slot face bin: index range, base vertex, batch key, face. Resolved to GPU ranges once the slot's mesh uploads; rewritten only on remesh.

Slots live as long as their object. `GpuScene` tracks changed rows as dirty ranges and `GpuScene::sync_gpu` uploads exactly those once per frame — a frame where nothing moved writes nothing.

### Who writes slots

| Source | Path | Cadence |
|--------|------|---------|
| ECS entities (`Mesh3D`, `SkinnedMesh3D`, terrain splat) | `SceneSync` diff → slot upsert / in-place row rewrite | only on change |
| Gamelib bulk geometry (voxel chunks) | **`v1:scene:insert`** expands one `SceneSubmit` (mesh + material + bounds + face bins) into geos | once per remesh |
| Gamelib tweaks | `v1:scene:update_aux` / `update_material` / `set_hidden` / `remove` | on change |
| Scene reset (map change) | `v1:scene:epoch` — the epoch bumps; stale cached slot ids are dropped | on load |

`v1:scene:*` passes pointers through the MethodDB host without copies (`crates/engine-common/scene_submit.rs` defines the repr(C) records). ECS-side hidden state: a hidden entity keeps its slot, the row only gains the hidden flag.

### One-path rule

The scene has exactly one draw path and no CPU fallback: the old per-frame CPU submit (`MeshDraw` lists, `v1:client:submit*`), CPU frustum/octree culling and CPU MDI command building are deleted. Per frame the CPU only writes dirty slots, fills per-frame data that is genuinely per-frame (bone palettes, particles), dispatches the GPU cull once per camera and issues one `multi_draw_indexed_indirect` per batch group — a fixed number of encode calls that does not scale with the world (see [Culling](#culling)).

### Counters

`r_speeds 3` prints the set; the inspector `facts` collection (`crates/engine-host/inspector/facts.rs`) mirrors it row by row (`scene.*`, `render.*`):

| Counter | r_speeds | facts rows |
|---------|----------|------------|
| Live scene slots / geos | `scene slots: N upload X+Y B`, `extract … slots N` | `scene.persistent_slots`, `scene.geos` |
| Dirty bytes uploaded this frame | `upload meta+geo B` | `scene.upload_meta_bytes`, `scene.upload_geo_bytes` |
| Cull dispatch CPU time | `cull_compute` graph node (ms) | `render.node_cull_compute_ms` |
| Indirect batches / arena commands | `mesh: batches=N cmds=M` | `render.mesh_stats_indirect_batches`, `render.mesh_stats_indirect_commands` |
| Culled (zeroed) commands | `zero cmds` in the scene line | `render.scene_zero_cmds` |
| Scene candidates → visible | `scene total→visible v/c` | `render.scene_candidates`, `render.scene_visible` |
| HiZ occluded (dropped commands) | `hiz-occluded N` | `render.scene_occluded` |
| Transparent sort mode / geos / ms | `transparent sort cpu N geos X ms` | `render.transparent_sort_gpu` (bit), `render.transparent_sorted`, `render.transparent_sort_ms` |
| Particle upload bytes | `particles … upload N B` | `render.particle_upload_bytes` |

`scripts/perf/scene_bench.mjs` samples exactly these rows.

---

## Data structures

```mermaid
classDiagram
    class RenderScene {
        cameras
        bone_palettes
        point_lights
        sky
    }
    class CameraRenderSnapshot {
        view_proj
        layer_mask
    }
    class RenderSnapshot {
        layer_mask for the GPU cull
        uniforms inputs
    }
    class GpuScene {
        scene_meta SSBO (slots: statics, skinned, terrain)
        scene_geo SSBO (index ranges)
    }
    RenderScene ..> CameraRenderSnapshot : build_snapshots
    CameraRenderSnapshot ..> RenderSnapshot : pack_surface_camera
    GpuScene ..> RenderSnapshot : layers / matrices / palettes
```

- **`RenderSnapshot`**: flattened, camera-specific inputs the mesh passes draw with.
- The whole drawable scene — statics, skinned slots (`SCENE_FLAG_SKINNED`, palette in `aux`) and terrain splats (`SHADER_TERRAIN_SPLAT`, one bind family per splat material) — lives in **`GpuScene`** (persistent GPU slots + index ranges); the frame never rebuilds a CPU draw list.

---

## Culling

**Where:** `frustum.rs`, `aabb.rs` (Rust reference formulas), `renderer/features/gpu_cull.rs` + `shaders/gpu_scene/cull.wgsl` (the scene's GPU cull — statics, skinned and terrain slots alike).

### Static scene: GPU compute cull

Once per frame, `CommandGroups::build` plans the batch groups (`(stream, shader, buffer, family)`) over the geos; per camera, the `cull_compute` pass dispatches `cull.wgsl` (one invocation per geo): frustum test on bounds (camera-relative clip, the exact matrix the mesh vertex shaders use), layer mask, hidden flag and cardinal-face test, then writes each visible geo as a `DrawIndexedIndirectArgs` command (zeroed when culled). The mesh passes draw one `multi_draw_indexed_indirect` per group; the CPU issues exactly the command count the plan knows, so `MULTI_DRAW_INDIRECT_COUNT` is not needed. Stats read back one frame late (`scene visible/candidates` in `r_speeds`).

### Occlusion: same-frame depth prepass (primary camera)

Occlusion is Unreal-style: **occluder depth first, occlusion decided before the main pass**. After the frustum-only `cull_compute`, the `depth_prepass` pass renders the opaque stream depth-only into the camera's depth (the camera's depth load semantics move there from the mesh pass; pipelines are depth-only variants of the material pipelines — the fragment stage survives only where the shader `discard`s, so cutout texels never write depth — with a small positive depth bias, `constant: 8, slope_scale: 8.0`: the depth-only vertex paths compile to a slightly different z on Metal, and without the bias the main pass's coplanar fragments reject against the prepass in large-triangle blocks). `hiz_build` (`renderer/features/hiz.rs` + `shaders/gpu_scene/hiz_down.wgsl`) then rebuilds an `R32Float` **max-depth** mip chain from that depth, and `cull_occlusion` re-dispatches the opaque run against it, rewriting the arena's opaque commands before the mesh pass opens. No frame of latency, and the verdict uses the depth of the frame being drawn. Depth lives in a ring of two textures per `DepthTargetId` (`Renderer::ensure_depth`), the pyramid in a ring of two — the ring exists for the pipelined submit, so the next frame's build never overwrites a pyramid still being read.

The user rule: **never drop visible geometry; overdraw is fine.** The test in `cull.wgsl` (`hiz_occluded`) is exact for this frame: project the slot's world AABB with the same camera-relative clip matrix the frustum test uses, take its inclusive level-0 pixel rectangle (y flips: ndc +y is the top row; edges round outward), pick the smallest mip whose texel is at least as wide as the rectangle's **larger** edge (`ceil_log2`, clamped to the last level), then `textureLoad` the texels containing the rectangle's first and last pixels per axis — at most 2×2 taps, and their blocks cover the whole rectangle (a box smaller than the rectangle's covering texels is still conservatively covered). Each texel stores the **maximum** (farthest) depth of its block, so every tap nearer than the box's nearest corner (minus a float-rounding bias) means every pixel the rectangle covers is nearer than any point of the box — the box is truly hidden. A rectangle wider than a top-level texel skips its middle, which only ever **misses** an occlusion (a box that might be hidden stays drawn), never the reverse. A box straddling the near plane is never occluded (the projection is undefined). Other cameras keep the plain frustum cull (`CullParams.hiz_mips == 0`).

Only the opaque stream is occlusion-tested (it is what the prepass depths against; transparent draws after opaque regardless). The primary camera's opaque run is dispatched twice: the provisional `cull_compute` dispatch feeds the prepass and counts nothing, the `cull_occlusion` dispatch produces the final commands and the run's whole accounting (`scene candidates/visible/hiz-occluded` stay exact).

### Skinned and terrain slots: the same GPU cull

Skinned meshes are persistent scene slots (`SceneSync` diffs `SkinnedMesh3D` entities; the slot flags `SCENE_FLAG_SKINNED` and carries the bone palette handle in `aux`), so the same dispatch frustum-, layer-, hidden- and occlusion-tests them with everything else (the prepass draws them depth-only with the palette's bones bound). Bone palette matrices stay a per-frame upload (`fill_bone_palettes` + the skinned group 0 bind per family) — that is animation, not redundancy. Terrain splats are slots under the built-in `SHADER_TERRAIN_SPLAT` pass, one bind family per splat material (`renderer/features/terrain_splat.rs` interns the material's five textures; the mesh pass binds it as the family's group 1).

### Transparent stream: back-to-front sort

Transparency is ordered back-to-front per camera by a strategy selected in one place by the `r_transparent_sort` cvar (`cpu` default, `gpu`): `renderer/features/transparent.rs` owns a `TransparentSortStrategy` trait object — a dispatcher gathers the transparent geos of the frame's plan into items (geo, slot, group, plan position) and hands them to whichever strategy is active. Groups never interleave: a geo only takes a command position inside its own group's command range, so each `(shader, buffer)` group stays one `multi_draw_indexed_indirect`; water behind glass of another shader keeps the groups-in-shader-order behaviour.

The depth key is the view-space distance of the slot's world AABB centre, farthest first; ties keep arena order on both strategies.

**`cpu`** sorts the CPU mirror's items per group (stable sort) and uploads one `u32` per persistent geo — the command position inside the transparent run — into the camera ring slot's positions buffer with a single `write_buffer`.

**`gpu`** encodes three compute stages (`shaders/gpu_scene/transparent_sort.wgsl`) before the camera's cull dispatch: a key build (`u64` packed as the WGSL `vec2<u32>` pair: transparent group rank in the top 16 bits, inverted top-16 bits of the distance quantum next, geo index last — the group bits keep one global bitonic network from interleaving groups), a bitonic network over the power-of-two padded run (one dispatch per `(k, j)` of the classic pass sequence, params addressed by dynamic offset), and a scatter writing `positions[geo] = sorted index`. The cull reads the positions buffer (binding 8) for its transparent stream instead of `geo.cmd_index`; the opaque stream is untouched.

`r_speeds` 3 reports `transparent sort <mode> <geos> <ms>`; the inspector carries `render.transparent_sort_ms` / `render.transparent_sorted` / `cvars.r_transparent_sort`. The GPU path quantizes the distance key to its top 16 bits (HiZ-style), so near-equal distances can order differently than the CPU path; caps (group rank ≥ `0xFFFE`, run > 64 K geos) fall back to the plan order.

---

## Mesh GPU memory and allocators

The engine separates **who owns GPU bytes** from **who assigns sub-ranges**.

```mermaid
flowchart TB
    POOL[MeshBufferPool — wgpu VB/IB]
    A0[SlabMeshAllocator id 0]
    AN[Custom allocators id N]
    REG[MeshRegistry content_id]
    POOL --> A0
    POOL --> AN
    REG -->|mesh_retain| GPU[GpuMesh handle per content]
    A0 -->|offsets| H[MeshHandle buffer_id vert/idx offset]
    AN -->|offsets| H
```

### MeshBufferPool

- Engine-owned **large vertex/index buffers** (`buffer_id` ≥ 1; **0 = invalid**).
- One pool entry per **vertex stride** (each registered vertex layout uploads into the slab of its stride).
- Draw calls bind `vb.slice` / `ib.slice` using byte ranges from **`MeshHandle`**.

### SlabMeshAllocator (default, id 0)

- **Append-only** sub-allocator: packs many meshes into shared buffers.
- **`free` is a no-op** — suited to long-lived geometry (models, UI meshes).
- When a slab is full, the renderer grows the pool and calls **`add_buffer`** on the allocator.

### Custom allocators (streaming)

Games register **`v1:mesh:register_allocator`** with a **`MeshAllocatorVTable`** (`allocate`, `free`, `add_buffer`).

- Use for **voxel chunks** or any data with real **`free`** and reuse.
- Meshes created with **`v1:mesh:create_packed(…, allocator_id)`** (`MeshApi::create_from_mesh_with`) tag **`allocator_id`**.

### Upload path

1. Game creates mesh → **`MeshRegistry`** + **`content_id`**
2. Owner retains it → **`Renderer::mesh_retain(content_id, allocator_id)`** (`mesh_lifecycle.rs` ties the retain to client entities)
3. First draw: upload-prep resolves the slot's mesh via **`mesh_for_draw`** — vertices/indices upload into the allocator's slab for the slot's vertex layout
4. The scene slot stores the resolved **`MeshHandle`** (buffer id + byte ranges) in its `scene_geo` entries

Debug: **`r_showalloc`**, `mesh_alloc_debug` — side/top views of slab usage.

---

## Mesh pass: sort, group, indirect draw

**Where:** `crates/engine-renderer/src/passes/mesh.rs`.

### Per-slot rows

Per-slot data lives in the persistent `scene_meta` buffer (`mesh_uniform_slots[slot]`); the `first_instance` of an indirect command is the slot index. Only changed rows upload (dirty ranges, see `GpuScene`).

### Batch groups (bind-state batching)

The plan groups geos by `(stream, shader, buffer, family)`; the mesh pass draws one `multi_draw_indexed_indirect` per group. The **family** is what a draw needs bound per slot beyond the pass-constant groups:

| Family | Binds before the group's multi-draw |
|--------|--------------------------------------|
| static (`FAMILY_STATIC`, shared by every texture-set slot) | group 0 = scene globals, group 1 = the pass texture set |
| skinned (`FAMILY_SKINNED` per bone palette) | group 0 = that palette's scene globals + bones, group 1 = texture set |
| terrain splat (`FAMILY_TERRAIN` per splat material) | group 0 = scene globals, group 1 = the material's five splat textures |

Groups sort by the key, so binds change as little as possible. The GPU cull zeroes culled commands inside each group, so the CPU issues exactly the command count the plan knows.

### Other batching

- **Sprites / HUD:** instances sorted by **`TexSel`**; one draw per contiguous texture run (`draw_batched`).
- **Materials:** SSBO generation bump in **`upload_prep`** refreshes bind group 2 for all passes.

---

## Texture set and texture arrays

Mesh textures live in **three array pools per role** (`texture_array.rs`): albedo (sRGB — the sampler decodes it), normal and ORM (linear data). A pool groups its textures into at most `MAX_SIZE_CLASSES` (8) classes; a class is a **(format, size)** pair, so RGBA8 and block-compressed textures of one size occupy separate array entries. A material's texture slot packs `(class, layer)` in the low bits and the linear-filter flag in bit 15; the mesh pass binds one texture set (material SSBO + one array view per class + two samplers) for every draw.

Uploads come in two shapes:

- **RGBA8** (`upload_texture_for`): the CPU builds the mip chain (`build_rgba_mipmap_chain`) and every level is written per layer. This stays the path for generated and pixel-art textures (defaults included — class 0 layer 0 is the white / flat-normal default).
- **Block-compressed** (`upload_compressed_texture_for`): the payload arrives as pre-baked ASTC 4×4 / BC7 blocks (sRGB variant in the albedo pool, linear in the data pools — the same blocks serve either; the role decides). Validation happens before any GPU call: whole 4×4-block dimensions, the full mip chain, exact per-level block footprints — a bad payload is a typed `TextureArrayError` and degrades to the default slot with an error log, like any failed upload. Two platform facts shape this path: the device requests `TEXTURE_COMPRESSION_BC` / `TEXTURE_COMPRESSION_ASTC` when the adapter decodes them (`gpu.rs`; an asset from a machine of the other family degrades per-texture), and wgpu copies address whole blocks only, so an array carries the chain **down to the last block-aligned level** (a 1024² texture keeps 9 levels to 4×4; the sub-block tail stays in the file unused). Each level goes up with `Queue::write_texture` under wgpu's row rule: one block row takes no pitch, several rows need a 256-byte-multiple pitch — the level's own when it already is one (wide levels), else a 256-padded copy (small levels only).

The KTX2 files come from the loader: with `GltfLoadOptions::prefer_ktx2(true)` a texture URI with a sibling `<stem>.ktx2` loads its blocks instead of decoding the PNG (engine-gltf `ktx2.rs` parser; Basis / zstd supercompression and other `vkFormat`s are rejected by name). `examples/showcase/prepare_bistro.py` encodes the Bistro textures with KTX-Software: `toktx --t2 --genmipmap --encode astc --astc_blk_d 4x4 --astc_quality fast --assign_oetf srgb|linear` on macOS (ASTC 4×4, `*_BaseColor` sRGB, the rest linear) and UASTC + `ktx transcode --target bc7` on desktop GPUs; images without whole 4×4 dimensions get no sibling and keep their PNG decode. Uploaded slots appear in the asset inventory with their format; upload failures log with the format name.

---

## Shaders and bind layout (mesh)

Mesh pass pipelines:

| Group | Contents |
|-------|----------|
| 0 | `scene_meta` slots + view uniform (skinned: + bone palette of the family) |
| 1 | Texture set (material SSBO + albedo/normal/orm arrays + two samplers: nearest by default, trilinear with anisotropy for materials of a shader declaring `#@shader filter=linear`, kept as bit 15 of their texture slots); terrain splat families bind their five splat textures instead |
| 2 | **`LightsUniform`** (sun, ambient, zenith, point lights) |

Shaders load from **`gamedir/shaders/`**; reload via **`v1:renderer:reload_shaders`**.

---

## Related client modules

| Module | Role |
|--------|------|
| `render_extractor.rs` | ECS → `RenderScene` |
| `scene_sync.rs` | ECS → `GpuScene` persistent-slot diff (statics, skinned, terrain splat) |
| `draw_material_resolve.rs` | `DrawMaterial` → engine material ids |
| `mesh_lifecycle.rs` | Retain/release mesh GPU content with entities |
| `bone_buffer_pool.rs` | CPU bone matrices → GPU palette |

---

## Debugging and CVars

| Cvar | Effect |
|------|--------|
| `r_speeds` | Render HUD: 1=GPU+draw stats (adapter, VRAM bar, DIPs, vis), 2=+render-graph ASCII chain + CPU encode, 3=+extract/cull detail, 4=+shader diag |
| `r_vram_budget_mb` | Total video memory assumed for the `r_speeds` VRAM bar (MB, default 1024) |
| `r_showfps` | FPS overlay |
| `r_fullbright` | Lighting debug: skip mesh lighting, albedo only |
| `r_exposure`, `r_tonemap`, `r_bloom`, `r_grain` | Post FX |
| `r_drawtransparent` | Draw the alpha-blended mesh stream (default on; `0` = skip) |
| `r_occlusion` | HiZ cull after the depth prepass (default on; off = prepass only, for A/B checks) |
| `r_transparent_sort` | Transparent stream order: `cpu` = CPU depth sort of the scene mirror (default), `gpu` = compute bitonic sort (see [Culling](#culling)) |
| `r_showalloc` | Mesh allocator visualization |
| `r_drawentities` | Entity draw debug |

Console commands: `screenshot [name]` — save the next rendered frame (post-tonemap, before UI/HUD) as `{gamedir}/screenshots/<name>.png`; `name` is sanitized to `[A-Za-z0-9_-]` and defaults to a UTC timestamp (`2026-12-02_14-05-33`). A lost capture is dropped with a warning after 2 s.

---

## Related documents

- [ARCHITECTURE.md](ARCHITECTURE.md) — client vs server, extract in the frame loop  
- [assets.md](assets.md) — materials, shaders, gamedir  
- [api.md](api.md) — `v1:renderer:*`, `v1:mesh:*`, `v1:scene:*`, `v1:bone_buffer:*`  
