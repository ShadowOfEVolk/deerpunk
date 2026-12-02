# Mesh draw slot (`instance_index`) — required

Mesh shaders must read per-draw data from **`mesh_uniform_slots[@builtin(instance_index)]`**, not slot `0`.  
The scene draws exclusively through **`multi_draw_indexed_indirect`**: the GPU cull writes one command per visible scene geo (statics, skinned and terrain splat slots alike) with `first_instance` = scene slot, so a shader without the draw slot has no per-object data and gets no scene slots.

Reference implementation: **ohmyblock** `gamedir/shaders/inc/mesh_uniform_slot.wgsl` (included from `voxel.wgsl`, `voxel_fluid.wgsl`, …).

## WGSL (vertex)

```wgsl
@group(0) @binding(0) var<storage, read> mesh_uniform_slots: array<MeshUniform>;

fn mesh_mu_slot(slot: u32) -> MeshUniform {
    return mesh_uniform_slots[slot];
}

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

## Voxel shaders (`gamedir/shaders/voxel.wgsl`, `voxel_fluid.wgsl`)

1. Add `mesh_mu_slot` if missing.
2. Change `vs_main` to take `@builtin(instance_index) draw_slot: u32`.
3. Replace any `mesh_uniform_slots[0]` / fixed slot / model-only-at-origin with `mesh_mu_slot(draw_slot)`.

## Verification

After the shader fix, check `r_speeds` `scene visible/candidates` (GPU cull counters), `indirect_batches` / `indirect_commands` / `submitted(arena)` (one indirect call per `(stream, shader, buffer, family)` group) and lower DIP.
