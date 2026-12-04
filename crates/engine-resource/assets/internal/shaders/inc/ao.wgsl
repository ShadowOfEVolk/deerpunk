// Screen-space ambient occlusion (`r_ao 1`) for gamedir mesh shaders: the
// primary camera's visibility from `gpu_scene/ao_vbao.wgsl` + denoise, as a
// scene-sized texture in the lights bind group (group 2, binding 4, next to
// `shadow.wgsl`). Opt in by including this file after the shader's other
// group-2 declarations and multiplying the ambient (indirect) term by
// `screen_ao(in.position)` — never the direct light, which shadows cover.
//
// While `r_ao 0` (the engine default) the binding holds a 1x1 white texture,
// so `screen_ao` reads 1 without a branch. `in.position` is the fragment's
// `@builtin(position)`: the AO texture is the scene target's size.

@group(2) @binding(4) var screen_ao_tex: texture_2d<f32>;

/// Ambient-light visibility of the fragment at `position` (`@builtin(position)`):
/// 1 = unoccluded.
fn screen_ao(position: vec4<f32>) -> f32 {
    let size = vec2<i32>(textureDimensions(screen_ao_tex));
    // Clamped, so the 1x1 stand-in reads as its single texel.
    let texel = min(vec2<i32>(position.xy), size - vec2<i32>(1i));
    return textureLoad(screen_ao_tex, texel, 0).r;
}

/// Approximates single-bounce ambient occlusion to multi-bounce ambient occlusion
/// (Jimenez et al., Activision, SIGGRAPH 2016 Adv. Real-Time Rendering Course).
/// https://blog.selfshadow.com/publications/s2016-shading-course/activision/s2016_pbs_activision_occlusion.pdf#page=78
fn ao_multibounce(visibility: f32, base_color: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * base_color - 0.3324;
    let b = -4.7951 * base_color + 0.6417;
    let c = 2.7552 * base_color + 0.6903;
    let x = vec3<f32>(visibility);
    return max(x, ((x * a + b) * x + c) * x);
}
