// Client light grid: one compute invocation per submitted request.
//
// The client's CPU `LightGrid` compresses each chunk+slot into an adaptive
// octree (uniform regions collapse to one node, non-uniform detail bottoms out
// in small dense bricks). `LightGridGpu` flattens the changed chunks of that
// octree into the buffers bound here and this pass reproduces the CPU sampler
// (`engine-client/lightgrid/sample.rs`) exactly, once per request — never per
// vertex or particle:
//
//   * probe lattice: chunk `c` owns global probe indices `[c*n, (c+1)*n)`, probe
//     `g` sits at world `(g + 0.5) * spacing` (cell center, origin zero);
//   * a sample needs the position's *containing* chunk to exist, else it is a
//     miss (`valid = 0`); a present chunk with no layers contributes black;
//   * trilinear over the eight surrounding probes; a corner in an absent chunk
//     drops out and the remaining weights renormalize so seams never darken;
//   * a summed probe is every layer's octree color times that slot's live
//     multiplier (slot 0 is the reserved white unit multiplier), summed;
//   * output `vec4(rgb, valid)`: `valid = 0` = miss (consumer falls back),
//     `valid = 1` with `rgb = 0` = a real black sample.
//
// `requests[i].xyz` is the world position and `w` is the slot's live flag:
// per-frame requests are resampled every frame and cleared after the pass,
// while a reserved persistent slot is sampled once on reserve (its `w` then
// drops back to 0) and frozen until it is re-reserved — an inactive slot is
// left untouched. The Rust mirror is `LightGridGpu` in
// `engine-renderer/src/lightgrid_gpu.rs`.

struct GridUniform {
    chunk_size: f32,
    probe_spacing: f32,
    probes_per_axis: u32,
    chunk_count: u32,
    request_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

struct ChunkEntry {
    coord: array<i32, 3>,
    layer_start: u32,
    layer_count: u32,
};

struct LayerEntry {
    slot: u32,
    root: u32,
    node_offset: u32,
    probe_offset: u32,
    constant_offset: u32,
};

// Mirrors `deerpunk_engine_common::lightgrid_gpu::LightGridGpuNode`.
struct GpuNode {
    // 0 = constant (`data` = index into `constants`), 1 = dense (`data` =
    // offset into `probes`), 2 = branch (`children` = eight child indices in
    // `ox + 2*oy + 4*oz` order).
    kind: u32,
    data: u32,
    children: array<u32, 8>,
};

@group(0) @binding(0) var<uniform> grid: GridUniform;
@group(0) @binding(1) var<storage, read> chunks: array<ChunkEntry>;
@group(0) @binding(2) var<storage, read> layers: array<LayerEntry>;
@group(0) @binding(3) var<storage, read> nodes: array<GpuNode>;
@group(0) @binding(4) var<storage, read> probes: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read> constants: array<vec4<f32>>;
@group(0) @binding(6) var<storage, read> slots: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> requests: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read_write> results: array<vec4<f32>>;

/// `ceil(n/2)`, the CPU `split_axis` first half.
fn split_half(n: u32) -> u32 {
    return (n + 1u) / 2u;
}

/// Mirror of `Node::get`: descend the flattened octree to the color at the
/// chunk-local probe coordinate `(lx0, ly0, lz0)` of a region `(nx0, ny0,
/// nz0)` probes per axis.
fn layer_color(
    layer: LayerEntry,
    lx0: u32,
    ly0: u32,
    lz0: u32,
    nx0: u32,
    ny0: u32,
    nz0: u32,
) -> vec3<f32> {
    var idx = layer.root;
    var lx = lx0;
    var ly = ly0;
    var lz = lz0;
    var sx = nx0;
    var sy = ny0;
    var sz = nz0;
    loop {
        let node = nodes[layer.node_offset + idx];
        if (node.kind == 0u) {
            return constants[layer.constant_offset + node.data].rgb;
        }
        if (node.kind == 1u) {
            return probes[layer.probe_offset + node.data + lx + ly * sx + lz * sx * sy].rgb;
        }
        let hx = split_half(sx);
        let hy = split_half(sy);
        let hz = split_half(sz);
        let ox = select(0u, 1u, lx >= hx);
        let oy = select(0u, 1u, ly >= hy);
        let oz = select(0u, 1u, lz >= hz);
        let child = node.children[ox + 2u * oy + 4u * oz];
        lx = select(lx, lx - hx, ox == 1u);
        ly = select(ly, ly - hy, oy == 1u);
        lz = select(lz, lz - hz, oz == 1u);
        sx = select(hx, sx - hx, ox == 1u);
        sy = select(hy, sy - hy, oy == 1u);
        sz = select(hz, sz - hz, oz == 1u);
        idx = child;
    }
    // Unreachable: the loop always returns at a leaf.
    return vec3<f32>(0.0);
}

/// Binary search of the coord-sorted chunk table; `-1` when absent.
fn find_chunk(c: vec3<i32>) -> i32 {
    var lo = 0u;
    var hi = grid.chunk_count;
    loop {
        if (lo >= hi) {
            break;
        }
        let mid = (lo + hi) / 2u;
        let cc = chunks[mid].coord;
        if (cc[0] == c.x && cc[1] == c.y && cc[2] == c.z) {
            return i32(mid);
        }
        let less = (cc[0] < c.x)
            || (cc[0] == c.x && (cc[1] < c.y || (cc[1] == c.y && cc[2] < c.z)));
        if (less) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return -1;
}

/// Euclidean division / remainder for `n > 0` (WGSL `%` keeps the dividend
/// sign), matching `split` in the CPU sampler.
fn div_euclid(a: i32, n: i32) -> i32 {
    let r = ((a % n) + n) % n;
    return (a - r) / n;
}

fn rem_euclid(a: i32, n: i32) -> i32 {
    return ((a % n) + n) % n;
}

/// Mirror of `LightGrid::summed_probe_rgb` at a chunk-local `(x, y, z)`:
/// every layer color times its slot's live multiplier, summed.
fn chunk_rgb(ci: i32, x: u32, y: u32, z: u32, n: u32) -> vec3<f32> {
    let c = chunks[u32(ci)];
    var sum = vec3<f32>(0.0);
    var i = 0u;
    loop {
        if (i >= c.layer_count) {
            break;
        }
        let layer = layers[c.layer_start + i];
        let col = layer_color(layer, x, y, z, n, n, n);
        sum = sum + col * slots[layer.slot].rgb;
        i = i + 1u;
    }
    return sum;
}

/// `LightGrid::sample(pos, TRILINEAR)`, returning `vec4(rgb, valid)`.
fn sample_grid(pos: vec3<f32>) -> vec4<f32> {
    let n = grid.probes_per_axis;
    let spacing = grid.probe_spacing;
    if (n == 0u || !(spacing > 0.0)) {
        return vec4<f32>(0.0);
    }
    // The containing chunk must exist; neighbors only fill seams.
    let cx = i32(floor(pos.x / grid.chunk_size));
    let cy = i32(floor(pos.y / grid.chunk_size));
    let cz = i32(floor(pos.z / grid.chunk_size));
    if (find_chunk(vec3<i32>(cx, cy, cz)) < 0) {
        return vec4<f32>(0.0);
    }
    let u = pos / spacing - vec3<f32>(0.5);
    // A non-finite coordinate is a miss (`v - v` is NaN for inf and NaN).
    if (!(u.x - u.x == 0.0) || !(u.y - u.y == 0.0) || !(u.z - u.z == 0.0)) {
        return vec4<f32>(0.0);
    }
    let base_f = floor(u);
    let f = u - base_f;
    let base = vec3<i32>(i32(base_f.x), i32(base_f.y), i32(base_f.z));
    let ni = i32(n);
    var total = vec3<f32>(0.0);
    var wsum = 0.0;
    for (var dz = 0; dz < 2; dz = dz + 1) {
        for (var dy = 0; dy < 2; dy = dy + 1) {
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let w = select(1.0 - f.x, f.x, dx == 1)
                    * select(1.0 - f.y, f.y, dy == 1)
                    * select(1.0 - f.z, f.z, dz == 1);
                if (w <= 0.0) {
                    continue;
                }
                let g = base + vec3<i32>(dx, dy, dz);
                let qx = div_euclid(g.x, ni);
                let qy = div_euclid(g.y, ni);
                let qz = div_euclid(g.z, ni);
                let ci = find_chunk(vec3<i32>(qx, qy, qz));
                // A corner in an absent neighbor drops out; the remaining
                // weights renormalize so the seam never darkens.
                if (ci < 0) {
                    continue;
                }
                let ix = u32(rem_euclid(g.x, ni));
                let iy = u32(rem_euclid(g.y, ni));
                let iz = u32(rem_euclid(g.z, ni));
                let rgb = chunk_rgb(ci, ix, iy, iz, n);
                total = total + rgb * w;
                wsum = wsum + w;
            }
        }
    }
    if (wsum <= 0.0) {
        return vec4<f32>(0.0);
    }
    return vec4<f32>(total / wsum, 1.0);
}

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= grid.request_count) {
        return;
    }
    let req = requests[i];
    // `w < 0.5` = an inactive slot (a frozen persistent result, or one never
    // reserved): leave its result untouched instead of clearing it.
    if (req.w < 0.5) {
        return;
    }
    results[i] = sample_grid(req.xyz);
}
