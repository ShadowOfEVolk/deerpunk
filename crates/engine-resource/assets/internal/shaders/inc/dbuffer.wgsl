// DBuffer read side: the projector-decal composite of the current camera
// (`renderer/features/decals.rs`, premultiplied linear RGBA8Unorm). The mesh
// pipeline layout carries the bindings below in its light-grid group; the texture-set
// group (group 1) provides `u_sampler_linear` (`texture_set.wgsl`).
//
// `FrameResources::decals` (`DecalSlot`) carries the view: bind it every
// frame, and bind `u_decal_present` = 1 only when `DecalSlot::present`
// (`0` = the 1x1 transparent dummy is bound, the shader skips the sample).

@group(3) @binding(1) var u_decal_buffer: texture_2d<f32>;
@group(3) @binding(2) var<uniform> u_decal_present: u32;

/// The premultiplied decal texel at the fragment position (0 alpha when the
/// frame has no decals).
fn decal_sample(frag_pos: vec4<f32>) -> vec4<f32> {
    if (u_decal_present == 0u) {
        return vec4<f32>(0.0);
    }
    let uv = frag_pos.xy / vec2<f32>(textureDimensions(u_decal_buffer));
    return textureSampleLevel(u_decal_buffer, u_sampler_linear, uv, 0.0);
}

/// Straight-colour albedo of a premultiplied decal texel.
fn decal_albedo(db: vec4<f32>) -> vec3<f32> {
    return db.rgb / max(db.a, 1.0e-4);
}

/// Coverage of a premultiplied decal texel (0 = no decal).
fn decal_alpha(db: vec4<f32>) -> f32 {
    return db.a;
}
