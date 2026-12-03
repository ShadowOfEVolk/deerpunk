#@vertex none
@group(0) @binding(0) var hdr_tex: texture_2d<f32>;

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    return vec4<f32>(pos[vid], 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
    let tex_size = textureDimensions(hdr_tex);
    let out_size = vec2<i32>(64, 64);
    // Map this output pixel to the corresponding HDR region center
    let scale = vec2<f32>(tex_size) / vec2<f32>(out_size);
    let center = vec2<i32>((pos.xy + 0.5) * scale);
    let c = textureLoad(hdr_tex, clamp(center, vec2<i32>(0), vec2<i32>(tex_size) - 1), 0).rgb;
    let lum = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    return vec4<f32>(log(lum + 0.001), 0.0, 0.0, 1.0);
}
