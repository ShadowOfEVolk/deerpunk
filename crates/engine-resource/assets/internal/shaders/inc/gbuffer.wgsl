// G-buffer outputs of the geometry prepass (`r_gbuffer 1`, primary camera):
// a mesh shader opts in by compiling its fragment under the engine's
// `DEERPUNK_GBUFFER` define and returning `gbuffer_out(...)` from `fs_main`.
// The engine then draws the shader's opaque stream into the two G-buffer
// colour targets beside the depth:
//
// - `normal`  (target 0): xyz = normalized world-space normal with the
//   normal map applied, flipped toward the viewer — the orientation the lit
//   path shades with (`gbuffer_surface_normal` in the showcase's
//   `inc/pbr_lighting.wgsl`), so screen-space passes and `r_gbuffer_debug`
//   read what the shading uses; w = roughness.
// - `albedo`  (target 1): rgb = linear base colour (material colour × map),
//   a = metallic.
// - `receiver` (target 2): decal receiver bits (zero unless opted in).
//
// Bindings/accessor only — no material logic: what a surface's albedo,
// normal and params are stays the including shader's business. The targets
// are cleared to zero every frame, so `rgb = 0` in the normal target marks
// "no G-buffer shader drew this pixel" for the screen-space passes. The
// depth needs no output: the rasterizer writes it from the vertex stage's
// clip position as always (and WGSL has no fragment-position output).

struct GbufferOut {
    @location(0) normal: vec4<f32>,
    @location(1) albedo: vec4<f32>,
    @location(2) receiver: u32,
}

/// Pack one fragment's geometry-prepass outputs.
fn gbuffer_out(
    world_normal: vec3<f32>,
    roughness: f32,
    albedo: vec3<f32>,
    metallic: f32,
) -> GbufferOut {
    var out: GbufferOut;
    out.normal = vec4<f32>(normalize(world_normal), roughness);
    out.albedo = vec4<f32>(albedo, metallic);
    out.receiver = 0u;
    return out;
}
