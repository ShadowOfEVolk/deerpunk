// World-space billboard shared by the `Sprite3D` entry shaders.

struct VsIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) @interpolate(flat) draw_slot: u32,
};

@vertex
fn vs_main(in: VsIn, @builtin(instance_index) draw_slot: u32) -> VsOut {
    let mu = mesh_uniform_slots[draw_slot];
    // Entity center (model matrix translation; the quad corners are laid out
    // around it in a camera basis).
    let center = (mu.model * vec4<f32>(vec3<f32>(0.0), 1.0)).xyz;
    let to_cam = mesh_view.camera_pos - center;
    let d2 = dot(to_cam, to_cam);
    let fwd = select(
        vec3<f32>(0.0, 1.0, 0.0),
        to_cam * inverseSqrt(max(d2, 1e-8)),
        d2 > 1e-8,
    );
    // Cylindrical Z-up billboard: right from the world up axis, up from fwd.
    var right = cross(vec3<f32>(0.0, 0.0, 1.0), fwd);
    if (dot(right, right) < 1e-6) {
        // Camera straight above/below — any horizontal basis works.
        right = vec3<f32>(1.0, 0.0, 0.0);
    }
    right = normalize(right);
    let up = cross(fwd, right);
    // Sprite size = entity scale (length of the model basis X).
    let scale = length(vec3<f32>(mu.model[0].x, mu.model[0].y, mu.model[0].z));
    // Constant on-screen size (`_SpriteScreen`): scale the world offset by
    // the view depth of the center — the NDC size becomes
    // distance-independent and the entity scale a relative multiplier.
    let clip_center = mesh_view.view_proj * vec4<f32>(center - mesh_view.camera_pos, 1.0);
    let screen_mode = materials[mu.material_data.x].params.z > 0.5;
    let size_mul = select(1.0, max(clip_center.w, 1e-3), screen_mode);
    let world = center + (right * in.position.x + up * in.position.y) * scale * size_mul;

    var out: VsOut;
    // Camera-relative projection (engine convention, see `mesh_clip.wgsl`):
    // `view_proj` is rotation-only, subtract the camera world eye first.
    out.pos = mesh_view.view_proj * vec4<f32>(world - mesh_view.camera_pos, 1.0);
    out.uv = in.uv;
    out.draw_slot = draw_slot;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let mu = mesh_mu_slot(in.draw_slot);
    let mat = materials[mu.material_data.x];
    let tex = sample_albedo(mat.albedo_idx, in.uv);
    // Unlit: linear HDR into the tonemap, like the rest of the mesh pipeline.
    let tint = mesh_apply_draw_fx(mu, mat.color.rgb, mat.color.a);
    let rgb = tint.rgb * tex.rgb;
    if SPRITE_ADDITIVE {
        // One + One blending needs tint opacity in RGB, without reweighting
        // the texture by its alpha or changing the destination alpha.
        return vec4<f32>(rgb * tint.a, 0.0);
    }
    return vec4<f32>(rgb, tint.a * tex.a);
}
