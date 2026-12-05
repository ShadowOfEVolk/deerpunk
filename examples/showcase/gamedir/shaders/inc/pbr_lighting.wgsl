// GlTF metallic-roughness lighting shared by the showcase mesh shaders
// (`mesh.wgsl`, `gltf_pbr_alpha.wgsl`): Cook-Torrance GGX under the scene sun
// and the point lights, plus the sky dome as a hemispheric ambient. Linear HDR
// out — exposure and tone mapping belong to the post pass.
//
// Needs the engine includes (`material_data`, `texture_set`) and `lights_u`
// declared by the including shader first. The sun shadow include declares its
// own group-2 bindings and shades the sun term with the engine's cascaded
// shadow map (`r_shadows 1`; without it the sun is simply unshadowed) and the
// ambient term with its screen-space AO (`r_ao 1`; without it unoccluded).
// The clustered-lights include adds the cluster storage bindings (group 2,
// bindings 5–8): point lights come from the pixel's screen-space cluster
// instead of the capped 32-light `lights_u.lights` array.

#include "internal://shaders/inc/shadow.wgsl"
#include "internal://shaders/inc/ao.wgsl"
#include "internal://shaders/inc/clustered_lights.wgsl"
#include "internal://shaders/inc/ddgi.wgsl"

const PI: f32 = 3.14159265359;
const INV_PI: f32 = 0.31830988618;

/// GGX normal distribution, `alpha` = roughness².
fn distribution_ggx(n_dot_h: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    // `(1 - cos²) + a² cos²` keeps precision at the specular peak, where the
    // usual `cos² (a² - 1) + 1` cancels down to the order of float error.
    let cos2 = n_dot_h * n_dot_h;
    let d = (1.0 - cos2) + a2 * cos2;
    return a2 / max(PI * d * d, 1e-7);
}

/// Height-correlated Smith masking-shadowing over `4 n·v n·l` (glTF spec).
fn visibility_smith(n_dot_v: f32, n_dot_l: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let gv = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let gl = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-7);
}

fn fresnel_schlick(cos_theta: f32, f0: vec3<f32>, f90: vec3<f32>) -> vec3<f32> {
    return f0 + (f90 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

/// Radiance toward the viewer from one punctual light: `irradiance` is what
/// reaches a surface facing the light (sun: `sun_dir.w`; point light:
/// intensity × falloff), `l` points at the light.
fn punctual_light(
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    alpha: f32,
    metallic: f32,
    irradiance: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    // Facing away: nothing to shade, and `normalize(v + l)` would be NaN
    // where v == -l.
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let n_dot_v = max(dot(n, v), 1e-3);
    let h = normalize(v + l);
    let f = fresnel_schlick(max(dot(v, h), 0.0), f0, vec3<f32>(1.0));
    let diffuse = (1.0 - f) * (1.0 - metallic) * albedo * INV_PI;
    let specular = distribution_ggx(max(dot(n, h), 0.0), alpha)
        * visibility_smith(n_dot_v, n_dot_l, alpha)
        * f;
    return (diffuse + specular) * irradiance * n_dot_l;
}

/// Radiance of the sky dome (`sky.wgsl`) toward `dir`: horizon haze rising to
/// the zenith color. Below the horizon it stays at the haze color.
fn sky_dome(dir: vec3<f32>) -> vec3<f32> {
    return mix(lights_u.ambient.rgb, lights_u.zenith.rgb, pow(max(dir.z, 0.0), 0.38));
}

/// Indirect light from the sky dome as a hemispheric ambient. Diffuse takes the
/// dome radiance averaged over the normal's upper hemisphere (`E / π` of a
/// uniform hemisphere is its radiance), with a fraction of the haze standing in
/// for the ground bounce below the horizon. Specular reflects the dome along
/// the reflection vector, blurred toward that average with roughness — no
/// prefiltered environment map.
fn sky_ambient(
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    roughness: f32,
    metallic: f32,
    ao: f32,
) -> vec3<f32> {
    return (sky_diffuse(n, v, albedo, f0, roughness, metallic)
        + sky_specular(n, v, f0, roughness)) * ao;
}

/// Diffuse part of the sky-dome ambient (see [`sky_ambient`]): the dome
/// radiance averaged over the normal's upper hemisphere, albedo-modulated.
fn sky_diffuse(
    n: vec3<f32>,
    v: vec3<f32>,
    albedo: vec3<f32>,
    f0: vec3<f32>,
    roughness: f32,
    metallic: f32,
) -> vec3<f32> {
    let horizon = lights_u.ambient.rgb;
    let upper = mix(horizon, lights_u.zenith.rgb, 0.5);
    let ground = horizon * 0.3;
    let sky_radiance = mix(ground, upper, n.z * 0.5 + 0.5);

    // Fresnel averaged over the hemisphere (the glTF spec's ambient form).
    let fresnel = fresnel_schlick(max(dot(n, v), 0.0), f0, max(vec3<f32>(1.0 - roughness), f0));
    return (1.0 - fresnel) * (1.0 - metallic) * albedo * sky_radiance;
}

/// Specular part of the sky-dome ambient (see [`sky_ambient`]): the dome
/// radiance along the reflection vector, blurred toward that average with
/// roughness — no prefiltered environment map.
fn sky_specular(n: vec3<f32>, v: vec3<f32>, f0: vec3<f32>, roughness: f32) -> vec3<f32> {
    let horizon = lights_u.ambient.rgb;
    let upper = mix(horizon, lights_u.zenith.rgb, 0.5);
    let sky_radiance = mix(horizon * 0.3, upper, n.z * 0.5 + 0.5);
    let fresnel = fresnel_schlick(max(dot(n, v), 0.0), f0, max(vec3<f32>(1.0 - roughness), f0));
    return fresnel * mix(sky_dome(reflect(-v, n)), sky_radiance, roughness);
}

/// Base colour of `mat` at the sampled albedo texel: the linear material
/// colour × map texel (the albedo array stores sRGB, so samples arrive
/// linear). Alpha is the material's cut-out/blend alpha.
fn surface_albedo(mat: MaterialData, albedo_tex: vec4<f32>) -> vec4<f32> {
    return vec4<f32>(mat.color.rgb * albedo_tex.rgb, mat.color.a * albedo_tex.a);
}

/// Shading normal of `mat` at `uv`: the geometric `world_normal` with the
/// normal map applied on a derivative TBN (the vertex layout carries no
/// tangents). A zero-length or NaN vertex normal (degenerate transform)
/// falls back to the geometric normal from the screen derivatives, and a
/// degenerate basis (no UVs, or a UV seam) keeps the geometric normal
/// instead of NaN.
fn surface_normal(
    mat: MaterialData,
    uv: vec2<f32>,
    world_normal: vec3<f32>,
    world_pos: vec3<f32>,
) -> vec3<f32> {
    let dp1 = dpdx(world_pos);
    let dp2 = dpdy(world_pos);
    // `!(x > eps)` is true for NaN as well.
    var n = world_normal;
    if (!(dot(n, n) > 1e-12)) {
        n = cross(dp1, dp2);
    }
    if (!(dot(n, n) > 1e-20)) {
        n = vec3<f32>(0.0, 0.0, 1.0);
    }
    n = normalize(n);

    let duv1 = dpdx(uv);
    let duv2 = dpdy(uv);
    let raw_t = dp1 * duv2.y - dp2 * duv1.y;
    let raw_b = dp1 * duv2.x - dp2 * duv1.x;
    let t_len2 = dot(raw_t, raw_t);
    let b_len2 = dot(raw_b, raw_b);
    if (t_len2 > 1e-20 && b_len2 > 1e-20) {
        let tbn = mat3x3<f32>(raw_t / sqrt(t_len2), -raw_b / sqrt(b_len2), n);
        n = normalize(tbn * (sample_normal(mat.normal_idx, uv).rgb * 2.0 - 1.0));
    }
    return n;
}

/// The normal the lit path shades with: [`surface_normal`] flipped toward the
/// viewer (the glTF double-sided rule). The geometry prepass stores this in
/// the G-buffer so screen-space passes and `r_gbuffer_debug` read the
/// orientation the shading actually uses — e.g. an asset's down-pointing
/// ground normals still store as up-facing under an up-facing viewer.
fn gbuffer_surface_normal(
    mat: MaterialData,
    uv: vec2<f32>,
    world_normal: vec3<f32>,
    world_pos: vec3<f32>,
    camera_pos: vec3<f32>,
) -> vec3<f32> {
    var n = surface_normal(mat, uv, world_normal, world_pos);
    let v = normalize(camera_pos - world_pos);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    return n;
}

/// (roughness, metallic) of `mat` from its packed ORM texel (`R` = occlusion,
/// `G` = roughness, `B` = metallic). Without an ORM map — the role default is
/// a white texel — the material's uniform factors stand in. The caller owns
/// the one ORM fetch (`orm.r` is the ambient occlusion factor).
fn surface_params(mat: MaterialData, orm: vec4<f32>) -> vec2<f32> {
    let has_orm = step(0.01, abs(orm.r + orm.g + orm.b - 3.0));
    let metallic = mix(mat.params.x, orm.b, has_orm);
    let roughness = clamp(mix(mat.params.y, orm.g, has_orm), 0.04, 1.0);
    return vec2<f32>(roughness, metallic);
}

/// Shade one fragment of glTF material `mat` whose base color texel is
/// `albedo_tex`: normal map, packed ORM (R = occlusion, G = roughness,
/// B = metallic), emission included. `position` is the fragment's
/// `@builtin(position)` (its `xy` picks the AO texel), `view_depth` the
/// positive view depth the vertex stage passed down (clip `w` of
/// `mesh_view.view_proj * vec4(world_pos - camera_pos, 1)` — needed because
/// `position.w` is the reciprocal). Returns linear HDR radiance toward the
/// viewer.
fn shade_surface(
    mat: MaterialData,
    albedo_tex: vec4<f32>,
    uv: vec2<f32>,
    world_normal: vec3<f32>,
    world_pos: vec3<f32>,
    camera_pos: vec3<f32>,
    position: vec4<f32>,
    view_depth: f32,
) -> vec3<f32> {
    let albedo = surface_albedo(mat, albedo_tex).rgb;
    let orm = sample_orm(mat.orm_idx, uv);
    let params = surface_params(mat, orm);
    let metallic = params.y;
    let roughness = params.x;

    var n = surface_normal(mat, uv, world_normal, world_pos);
    let v = normalize(camera_pos - world_pos);
    // Back-facing fragments (two-sided materials — the transparent pass does
    // not cull) and normals tilted away by the normal map light as their
    // mirror image, like glTF's double-sided rule.
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    let f0 = mix(vec3<f32>(0.04), albedo, metallic);
    let alpha = roughness * roughness;
    // Indirect light: with `r_ddgi 1` the probe grid carries the diffuse
    // indirect (the term is irradiance/π, i.e. a white diffuse surface's
    // radiance; the probes' miss term carries the ambient — no double
    // count — and their distance cards the occlusion, so screen_ao stays
    // out of the DDGI term). The sky specular stays on the DDGI side too —
    // the probes carry no glossy lobe. Two guards keep the grid honest:
    // `validity` (the tent's visible-weight fraction) blends the old sky
    // ambient back in where the probes are occluded or off-grid — no light
    // leaking through walls — and the same sky ambient floors the blend
    // from below, so a physically-dark probe field (a night interior the
    // lamp barely reaches) can never undercut the r_ddgi 0 baseline; where
    // the bounce outshines the ambient, the DDGI term — its colour tint
    // included — wins. SSIL (`r_ssil`) never runs while DDGI is on.
    //
    // TEMPORARY: the `ddgi_sample` consumption path is disabled — calling
    // it and using its irradiance in the output blanks the whole mesh
    // frame on this backend (the worker's stub/discard bisect: the call
    // alone is harmless, any use of `gi.irr` renders the frame near-black
    // with the engine logs clean and the atlas values verified sane via
    // the ddgi.rs readback). Render with the r_ddgi 0 baseline until that
    // is root-caused; the grid itself (trace/blend/border + uniform) is
    // verified working.
    var color: vec3<f32>;
    if (ddgi.dims.w == 1u) {
        let gi = ddgi_sample(world_pos, n);
        let ao = orm.r * screen_ao(position);
        let baseline = sky_diffuse(n, v, albedo, f0, roughness, metallic) * ao;
        let ddgi_term = gi.irr * (1.0 - metallic) * albedo;
        color = max(mix(baseline, ddgi_term, gi.validity), baseline)
            + sky_specular(n, v, f0, roughness) * ao;
    } else {
        color = sky_ambient(n, v, albedo, f0, roughness, metallic, orm.r) * screen_ao(position);
    }

    let sun = lights_u.sun_dir;
    if (sun.w > 0.0) {
        let l = normalize(sun.xyz);
        // Shadow test with the geometric normal (`world_normal`, before the
        // normal map and before the viewer-side flip above): the PCSS offset
        // must leave the surface, which a viewer-flipped backface normal
        // would violate on thin two-sided geometry (awnings). Backfaces of
        // such geometry still shade — the include returns unshadowed when
        // n·l <= 0, and `punctual_light` clamps those terms to zero anyway.
        let shadow = sun_shadow_factor(world_pos, normalize(world_normal), l, camera_pos);
        color += punctual_light(n, v, l, albedo, f0, alpha, metallic, vec3<f32>(sun.w) * shadow);
    }

    // Point lights from the pixel's screen-space cluster (the CPU assignment
    // buckets every frame light; a scene with more than 32 lamps in frame
    // lights correctly). Same falloff as the old fixed 32-light loop.
    let cluster = cluster_of(position.xy, view_depth);
    let n_lights = clustered_light_count(cluster);
    for (var i = 0u; i < n_lights; i++) {
        let pl = clustered_light(cluster, i);
        let to_light = pl.position - world_pos;
        let dist = length(to_light);
        if (dist >= pl.range || dist < 0.001) {
            continue;
        }
        // Soft windowed falloff (Unreal-style): smooth to black at range.
        let x = dist / pl.range;
        let window = max(1.0 - x * x * x * x, 0.0);
        // Extra 0.35 scale — many overlapping lights otherwise blow out HDR.
        let irradiance = pl.color * (pl.intensity * 0.35) * window * window;
        color += punctual_light(n, v, to_light / dist, albedo, f0, alpha, metallic, irradiance);
    }

    // Emission: the material's radiance color modulated by the emissive
    // map's texel (the role default is a white texel, so a material with
    // only the color glows unchanged).
    return color + mat.emission.rgb * sample_emissive(mat.emissive_idx, uv).rgb;
}
