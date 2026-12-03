// FXAA on LDR colors (caller tonemaps HDR taps). `strength` 0 = off, 1 = full.

fn fxaa_luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.299, 0.587, 0.114));
}

fn fxaa_from_neighbors(
    m: vec3<f32>,
    n: vec3<f32>,
    s: vec3<f32>,
    w: vec3<f32>,
    e: vec3<f32>,
    nw: vec3<f32>,
    ne: vec3<f32>,
    sw: vec3<f32>,
    se: vec3<f32>,
    strength: f32,
) -> vec3<f32> {
    if strength <= 0.001 {
        return m;
    }

    let luma_m = fxaa_luma(m);
    let luma_n = fxaa_luma(n);
    let luma_s = fxaa_luma(s);
    let luma_w = fxaa_luma(w);
    let luma_e = fxaa_luma(e);
    let luma_min = min(luma_m, min(min(luma_n, luma_s), min(luma_w, luma_e)));
    let luma_max = max(luma_m, max(max(luma_n, luma_s), max(luma_w, luma_e)));
    let contrast = luma_max - luma_min;

    let edge_threshold = mix(0.08, 0.035, strength);
    if contrast < max(edge_threshold, luma_max * 0.125) {
        return m;
    }

    let luma_nw = fxaa_luma(nw);
    let luma_ne = fxaa_luma(ne);
    let luma_sw = fxaa_luma(sw);
    let luma_se = fxaa_luma(se);

    var dir = vec2<f32>(
        -((luma_nw + luma_n + luma_ne) - (luma_sw + luma_s + luma_se)),
        ((luma_nw + luma_w + luma_sw) - (luma_ne + luma_e + luma_se)),
    );
    let dir_reduce = max(
        (luma_nw + luma_n + luma_ne + luma_sw + luma_s + luma_se) * 0.083333,
        0.001,
    );
    let dir_abs = abs(dir) / (abs(dir.x) + abs(dir.y) + dir_reduce);
    dir = dir_abs - 0.5;

    // Sub-pixel blend along edge normal (diagonal tap approximation).
    let blend = mix(m, (n + s + w + e) * 0.25, 0.35);
    let along = mix(m, (ne + sw) * 0.5, 0.5 * abs(dir.x * dir.y));
    let sm = mix(blend, along, 0.45);
    let t = clamp(contrast / edge_threshold, 0.0, 1.0) * strength;
    return mix(m, sm, t * 0.72);
}
