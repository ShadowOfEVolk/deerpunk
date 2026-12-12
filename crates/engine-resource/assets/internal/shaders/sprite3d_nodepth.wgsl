// World-space billboard sprite for the `Sprite3D` component (depth ignored): unlit textured
// quad, cylindrical Z-up billboard reoriented in the vertex stage (same math
// as the particle pass). Geometry comes from a quad mesh with UVs mapped by
// the sprite sync (sprite sheets sample their piece); the entity transform
// supplies position and size.
//
// Material properties:
//   _BaseMap      — texture URI (e.g. `sprite://cursor.spr`, albedo pool, sRGB)
//   _BaseColor    — linear RGBA tint
//   _SpriteScreen — 1.0 = constant on-screen size (the entity scale becomes
//                   a relative multiplier, not world units)

enable wgpu_binding_array;

#@shader pass=mesh_transparent blend=alpha depth=none
#@vertex position float3, normal float3, uv float2

#@prop _BaseColor color [1,1,1,1]
#@prop _SpriteScreen float 0
#@prop _BaseMap texture2d white
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/material_data.wgsl"
#include "internal://shaders/inc/texture_set.wgsl"

const SPRITE_ADDITIVE: bool = false;
#include "internal://shaders/inc/sprite3d_body.wgsl"
