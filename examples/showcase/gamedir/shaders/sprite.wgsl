#@vertex none
struct Globals {
    screen: vec2<f32>,
    _pad: vec2<f32>,
    view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> globals: Globals;

struct Inst {
    x: f32,
    y: f32,
    rot: f32,
    hw: f32,
    hh: f32,
    uv: vec4<f32>,
    color: vec4<f32>,
    shape: u32,
    _pad: u32,
    _pad2: u32,
    _pad3: u32,
};

@group(0) @binding(1) var<storage, read> instances: array<Inst>;

@group(1) @binding(0) var u_tex: texture_2d<f32>;
@group(1) @binding(1) var u_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) @interpolate(flat) shape: u32,
    @location(3) local: vec2<f32>,
};

const CORNERS: array<vec2<f32>, 4> = array<vec2<f32>, 4>(
    vec2(-1.0, -1.0),
    vec2(1.0, -1.0),
    vec2(-1.0, 1.0),
    vec2(1.0, 1.0),
);

@vertex
fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {
    let inst = instances[ii];
    let corner = CORNERS[vi];
    let a = inst.rot;
    let c = cos(a);
    let s = sin(a);
    let local = vec2(inst.hw * corner.x, inst.hh * corner.y);
    let rx = c * local.x - s * local.y;
    let ry = s * local.x + c * local.y;
    let wx = inst.x + rx;
    let wy = inst.y + ry;
    var out: VsOut;
    let world_pos = vec4(wx, wy, 0.0, 1.0);
    out.pos = globals.view_proj * world_pos;
    out.uv = vec2(
        inst.uv.x + (inst.uv.z - inst.uv.x) * (corner.x * 0.5 + 0.5),
        inst.uv.y + (inst.uv.w - inst.uv.y) * (corner.y * 0.5 + 0.5),
    );
    out.color = inst.color;
    out.shape = inst.shape;
    out.local = corner;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    if in.shape == 2u {
        let d = length(in.local) - 1.0;
        let aa = fwidth(d);
        let cov = 1.0 - smoothstep(0.0, aa, d);
        return vec4(in.color.rgb * in.color.a * cov, in.color.a * cov);
    }
    if in.shape == 1u {
        return vec4(in.color.rgb * in.color.a, in.color.a);
    }
    let t = textureSample(u_tex, u_sampler, in.uv);
    let a = in.color.a * t.a;
    return vec4(t.rgb * in.color.rgb * a, a);
}
