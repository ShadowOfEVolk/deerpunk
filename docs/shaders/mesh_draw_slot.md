# Mesh draw slot (`instance_index`) — required

Mesh shaders must read per-draw data from **`mesh_mu_slot(@builtin(instance_index))`**, not slot `0`.  
The scene draws exclusively through **`multi_draw_indexed_indirect`**: the GPU cull writes one command per visible scene geo (statics, skinned and terrain splat slots alike) with `first_instance` = scene slot, so a shader without the draw slot has no per-object data and gets no scene slots.

Reference implementation: the engine ships it — **`internal://shaders/inc/mesh_uniform_slot.wgsl`** (`crates/engine-resource/assets/internal/shaders/inc/mesh_uniform_slot.wgsl`, registered in `crates/engine-resource/src/internal_assets.rs`). Game shaders include it by URI; no gamedir copy is needed (ohmyblock includes the same file).

## Layout

Two bindings, declared by the include:

- `mesh_uniform_slots` — `array<MeshObjectUniform>` at `@group(0) @binding(0)`: the renderer's `scene_meta` buffer, one 128-byte row per scene slot. Shader-relevant fields: `model`, `material_data`; the rest (`bounds_min` / `bounds_max`, `aux`, face-bin range, `layer_mask`, `flags`) is what the GPU cull reads.
- `mesh_view` — uniform at `@group(0) @binding(2)`: the pass's `view_proj` and `camera_pos` (shared by all slots, so it is not stored per row).

`mesh_mu_slot(slot)` composes them into a flat `MeshUniform` with the field names shaders already read (`mu.view_proj`, `mu.model`, `mu.material_data`, `mu.camera_pos`).

## WGSL (vertex)

```wgsl
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let mu = mesh_mu_slot(draw_slot);
    let world_pos = mu.model * vec4(in.position, 1.0);
    // mu.view_proj, mu.material_data, mu.camera_pos …
}
```

Pass **`draw_slot`** to the fragment stage (`@location`, flat) if the FS reads `material_data`.

## Chunk world origin

- Vertices stay in **chunk-local** space.
- **`mu.model`** is the chunk transform (set on extract) — do **not** assume ECS transform is identity for batching.

## Fixing a shader that reads slot 0

1. Include `internal://shaders/inc/mesh_uniform_slot.wgsl` (adds `mesh_mu_slot` if missing).
2. Change `vs_main` to take `@builtin(instance_index) draw_slot: u32`.
3. Replace any `mesh_uniform_slots[0]` / fixed slot / model-only-at-origin with `mesh_mu_slot(draw_slot)`.

## Verification

After the shader fix, check `r_speeds` `scene visible/candidates` (GPU cull counters), `indirect_batches` / `indirect_commands` / `submitted(arena)` (one indirect call per `(stream, shader, buffer, family)` group) and lower DIP.
