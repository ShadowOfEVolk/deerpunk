// Integrate only the part of a camera ray inside each light's radius,
// stopping at opaque geometry. All positions except light origins are eye-relative.
struct Light {
    position_range: vec4<f32>,
    color_intensity: vec4<f32>,
    direction_outer: vec4<f32>,
    params: vec4<f32>, // inner cosine, volume-only flag, static depth, reserved
}
struct View {
    proj: mat4x4<f32>,
    inv_proj: mat4x4<f32>,
    camera_time: vec4<f32>,
    counts: vec4<u32>,
    lights: array<Light, 16>,
}
@group(0) @binding(0) var<uniform> view: View;
@group(0) @binding(1) var depth_tex: texture_depth_2d;
@group(0) @binding(2) var volume: texture_storage_2d<rgba16float, write>;
@group(0) @binding(3) var<uniform> distances: array<vec4<u32>, 1024>;

fn compare_depth(index: u32, texel: vec2<i32>, r: f32) -> f32 {
    let xy = vec2<u32>(clamp(texel, vec2(0), vec2(31)));
    let i = xy.y * 32u + xy.x;
    let word = distances[index * 64u + (i >> 4u)][(i >> 2u) & 3u];
    let depth = f32((word >> ((i & 3u) * 8u)) & 255u) / 255.0;
    return 1.0 - smoothstep(depth + 0.004, depth + 0.016, r);
}

// Compare before filtering: interpolating depth would open gaps at silhouettes.
fn radial_visibility(index: u32, delta: vec3<f32>, r: f32) -> f32 {
    var oct = delta.xy / max(dot(abs(delta), vec3(1.0)), 0.0001);
    if delta.z < 0.0 {
        oct = (1.0 - abs(oct.yx)) * select(vec2(-1.0), vec2(1.0), oct >= vec2(0.0));
    }
    let uv = oct * 16.0 + 15.5;
    let base = vec2<i32>(floor(uv));
    let f = fract(uv);
    return mix(mix(compare_depth(index, base, r), compare_depth(index, base + vec2(1,0), r), f.x),
               mix(compare_depth(index, base + vec2(0,1), r), compare_depth(index, base + vec2(1,1), r), f.x), f.y);
}

// Henyey-Greenstein relative to isotropic scattering; the source power absorbs 1/4pi.
fn phase(cosine: f32) -> f32 {
    let g = 0.44;
    let inv = inverseSqrt(1.0 + g*g - 2.0*g*clamp(cosine,-1.0,1.0));
    return (1.0-g*g)*inv*inv*inv;
}

fn noise3(p: vec3<f32>) -> f32 {
    let cell = floor(p);
    let f = smoothstep(vec3(0.0),vec3(1.0),fract(p));
    let n = dot(cell, vec3(1.0,57.0,113.0)) + vec4(0.0,1.0,57.0,58.0);
    let a = fract(n * 0.1031);
    let b = fract((n + 113.0) * 0.1031);
    let h = mix(fract(a * a * (a+33.33)*91.7), fract(b * b * (b+33.33)*91.7),f.z);
    let row = mix(h.xz,h.yw,f.x);
    return mix(row.x,row.y,f.y);
}

fn hash3(cell: vec3<f32>) -> vec3<f32> {
    var p = fract(cell * vec3<f32>(0.1031, 0.1030, 0.0973));
    p += dot(p, p.yxz + 33.33);
    return fract((p.xxy + p.yxx) * p.zyx);
}

// A sparse lattice of motes carried by a slow updraft. Project the centre
// onto the ray rather than trying to sample subpixel spheres with a long step.
fn dust(ray: vec3<f32>, p: vec3<f32>, distance: f32, stride: f32) -> f32 {
    let size = 6.0;
    let t = view.camera_time.w;
    let uv = (p + view.camera_time.xyz - vec3<f32>(1.35, -0.65, 1.65) * t) / size;
    let seed = hash3(floor(uv));
    let phase = abs(fract(seed.zxy + t * (0.12 + 0.11 * seed.yzx)) * 2.0 - 1.0);
    let wobble = phase * phase * (6.0 - 4.0 * phase) - 1.0;
    let delta = (0.15 + 0.7 * seed + 0.085 * wobble - fract(uv)) * size;
    let along = dot(delta, ray);
    let d = delta - along * ray;
    // Subpixel grains lose contrast with distance instead of growing into lights.
    let radius = clamp(distance * 0.002, 0.045, 0.32);
    let coverage = max(0.0, 1.0 - dot(d, d) / (radius * radius));
    let fade = 1.0 - smoothstep(90.0, 320.0, distance);
    return coverage * coverage * fade * (1.0 - smoothstep(0.0, 0.5, abs(along) / stride));
}

// Stagger one shadow tap per integration step. A foreground silhouette is
// a thin depth layer, not a solid extending all the way to the emitter.
fn visibility(p: vec3<f32>, source: vec3<f32>, step: i32, radius: f32) -> f32 {
    let fraction = fract(0.5 + f32(step) * 0.618034);
    let clip = view.proj * vec4<f32>(mix(p, source, fraction), 1.0);
    if (clip.w <= 0.0) { return 1.0; }
    let uv = clip.xy / clip.w * vec2<f32>(0.5, -0.5) + 0.5;
    let edge = min(uv, 1.0 - uv);
    if (min(edge.x, edge.y) <= 0.0) { return 1.0; }
    let xy = vec2<i32>(uv * vec2<f32>(textureDimensions(depth_tex)));
    let z = textureLoad(depth_tex, xy, 0);
    let scene = 1.0 / max(view.inv_proj[2].w * z + view.inv_proj[3].w, 0.00002);
    let gap = (clip.w - scene) / radius;
    let blocked = smoothstep(0.002, 0.03, gap) * (1.0 - smoothstep(0.05, 0.18, gap));
    return 1.0 - blocked * smoothstep(0.0, 0.05, min(edge.x, edge.y));
}

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) id: vec3<u32>) {
    let size = textureDimensions(volume);
    if (any(id.xy >= size)) { return; }
    let uv = (vec2<f32>(id.xy) + 0.5) / vec2<f32>(size);
    let xy = vec2<i32>(uv * vec2<f32>(textureDimensions(depth_tex)));
    let z = textureLoad(depth_tex, xy, 0);
    let eye = view.inv_proj * vec4<f32>(uv * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0), z, 1.0);
    let depth = 1.0 / max(eye.w, 0.00002);
    let ray = normalize(eye.xyz);
    let end = depth * length(eye.xyz);
    let time = view.camera_time.w;
    let drift = view.camera_time.xyz - time * vec3(3.8, -1.6, 1.9);
    // Bend the rising layers independently, without sampling another noise octave.
    let eddy = time * vec2(0.73, -0.54);
    let sigma = 0.00082;
    var sum = vec3<f32>(0.0);
    var optical_depth = 0.0;
    for (var i = 0u; i < view.counts.x; i++) {
        let light = view.lights[i];
        let source = light.position_range.xyz - view.camera_time.xyz;
        let radius = light.position_range.w;
        let center = dot(source, ray);
        let perpendicular = source - ray * center;
        let span2 = radius * radius - dot(perpendicular, perpendicular);
        if (span2 <= 0.0) { continue; }
        let half_span = sqrt(span2);
        let start = max(0.0, center - half_span);
        let stop = min(end, center + half_span);
        if (stop <= start) { continue; }
        // Concentrate integration steps near the emitter, where a cone
        // can be narrower than a uniform step. Clip before redistributing.
        let endpoints = vec2<f32>(start, stop) - center;
        let bounds = sign(endpoints) * sqrt(abs(endpoints));
        let step_size = (bounds.y - bounds.x) / 12.0;
        var previous = start;
        var scattered = 0.0;
        var column = 0.0;
        for (var j = 0; j < 12; j++) {
            let s = bounds.x + (f32(j) + 1.0) * step_size;
            let next = center + s * abs(s);
            let stride = max(next - previous, 0.00001);
            let t = (previous + next) * 0.5;
            previous = next;
            let p = ray * t;
            let offset = p - source;
            let r = sqrt(max(0.0001, dot(offset, offset)));
            let falloff = max(0.0, 1.0 - r / radius);
            let x = r / radius;
            var weight = falloff * falloff / (0.15 + 5.0*x*x);
            if (light.direction_outer.w > -1.0) {
                let cosine = dot(light.direction_outer.xyz, offset) / r;
                let outer = light.direction_outer.w;
                weight *= smoothstep(outer, max(outer + 0.0001, light.params.x), cosine);
            }
            if (weight < 0.001) { continue; }
            if light.params.z > 0.5 {
                // Baked radial occlusion (VolumeShadow): always full strength.
                weight *= radial_visibility(i, offset, x);
            } else {
                weight *= visibility(p, source, j, radius);
            }
            if weight < 0.001 { continue; }
            let q = (p + drift) * vec3(0.043, 0.043, 0.067);
            let curl = sin(q.zy + eddy) * vec2(0.44, 0.32);
            let density = 0.37 + 1.26 * noise3(q + vec3(curl.x, 0.0, curl.y));
            column += density * stride * min(1.0, weight * 2.0);
            let transmittance = exp(-sigma * (column + r));
            let local = weight * phase(-dot(ray,offset)/r) * transmittance;
            scattered += local * density * stride;
            if t < 320.0 && local > 0.09 {
                scattered += min(local, 3.0) * dust(ray, p, t, stride) * 27.0;
            }
        }
        if (scattered > 0.0) {
            // Overlapping lights illuminate the same medium; don't stack their extinction.
            optical_depth = max(optical_depth, column * sigma);
            let energy = mix(0.027, 0.235, light.params.y) * scattered / radius;
            sum += light.color_intensity.rgb * (light.color_intensity.a * energy);
        }
    }
    textureStore(volume, vec2<i32>(id.xy), vec4<f32>(sum, 1.0 - exp(-optical_depth)));
}
