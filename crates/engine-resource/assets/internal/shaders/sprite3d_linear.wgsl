// Soft, full-texture billboards. Sprite sheets keep nearest sampling to avoid bleeding.
enable wgpu_binding_array;

#@shader pass=mesh_transparent blend=alpha filter=linear
#@vertex position float3, normal float3, uv float2

#@prop _BaseColor color [1,1,1,1]
#@prop _SpriteScreen float 0
#@prop _BaseMap texture2d white
#include "internal://shaders/inc/mesh_uniform_slot.wgsl"
#include "internal://shaders/inc/material_data.wgsl"
#include "internal://shaders/inc/texture_set.wgsl"

const SPRITE_ADDITIVE: bool = false;
#include "internal://shaders/inc/sprite3d_body.wgsl"
