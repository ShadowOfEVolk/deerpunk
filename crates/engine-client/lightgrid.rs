//! CPU light grid storage — renderer-independent.
//!
//! A sparse map of uniform **chunks** (SVO leaf nodes), keyed by integer
//! coordinate and aligned to origin zero. Each chunk holds one **adaptive
//! octree per slot**: regions of one color collapse to a single constant node
//! (lossless), and non-uniform detail bottoms out in small dense bricks. Slot 0
//! is the reserved constant layer; every other slot must be registered with
//! [`LightGrid::set_slot`].
//!
//! Probe colors are stored exactly (`f32`, the lossless default) or, when
//! `r_lightgrid_quantize` is on, as bf16 (the upper 16 bits of each `f32`), so
//! HDR multipliers above 1 stay in range with a reduced mantissa. `chunk_size`
//! and `probe_spacing` are read by [`LightGrid::apply_config`] at init and scene
//! reset; `probes_per_axis` is derived from them.

use std::collections::{BTreeMap, HashMap};

use deerpunk_engine_common::cvar::CvarSystem;
use deerpunk_engine_common::lightgrid_gpu::{
    LightGridGpuChunk, LightGridGpuExport, LightGridGpuLayer, LightGridGpuNode,
};
use deerpunk_engine_ffi::lightgrid::{
    LightGridChunkCoord, LightGridConfig, LightGridLayer, LightGridRgb, LightGridSample,
    LightGridSlotUpdate,
};

mod sample;

/// Upper bound on `probes_per_axis`, keeping `probes_per_axis^3` allocations
/// bounded for untrusted gamelib input.
pub const MAX_PROBES_PER_AXIS: u32 = 256;

/// Largest non-uniform region kept as one dense brick before the octree splits.
const DENSE_MAX_PROBES: usize = 64;

/// A stored probe color: exact or bf16-quantized.
#[derive(Clone, Copy, PartialEq)]
enum ProbeColor {
    Exact(LightGridRgb),
    Quantized([u16; 3]),
}

impl ProbeColor {
    fn to_rgb(self) -> LightGridRgb {
        match self {
            ProbeColor::Exact(c) => c,
            ProbeColor::Quantized(q) => LightGridRgb {
                r: unquantize(q[0]),
                g: unquantize(q[1]),
                b: unquantize(q[2]),
            },
        }
    }
}

fn quantize(value: f32) -> u16 {
    (value.to_bits() >> 16) as u16
}

fn unquantize(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

/// One adaptive-octree node. `Constant` collapses a whole region to one color;
/// `Dense` stores a small non-uniform region inline; `Branch` splits all three
/// axes (unevenly when a side is odd, so non-power-of-two grids still work).
enum Node {
    Constant(ProbeColor),
    Dense(Vec<ProbeColor>),
    Branch(Box<[Node; 8]>),
}

impl Node {
    /// Probe color at `index` in a `(nx, ny, nz)` X-fastest block.
    fn get(&self, index: usize, nx: usize, ny: usize, nz: usize) -> ProbeColor {
        match self {
            Node::Constant(c) => *c,
            Node::Dense(v) => v[index],
            Node::Branch(children) => {
                let x = index % nx;
                let y = (index / nx) % ny;
                let z = index / (nx * ny);
                let (ax, _) = split_axis(nx);
                let (ay, _) = split_axis(ny);
                let (az, _) = split_axis(nz);
                let (ox, sx, lx) = halve(x, ax);
                let (oy, sy, ly) = halve(y, ay);
                let (oz, sz, lz) = halve(z, az);
                let sub = lx + ly * sx + lz * sx * sy;
                children[ox + 2 * oy + 4 * oz].get(sub, sx, sy, sz)
            }
        }
    }

    fn count(&self, stats: &mut LightGridStats) {
        stats.nodes += 1;
        match self {
            Node::Constant(_) => stats.constant_nodes += 1,
            Node::Dense(_) => stats.dense_nodes += 1,
            Node::Branch(children) => {
                for child in children.iter() {
                    child.count(stats);
                }
            }
        }
    }

    /// Heap bytes owned below this node (its own inline storage is counted by
    /// the parent branch or by [`Layer`]).
    fn heap_bytes(&self) -> usize {
        match self {
            Node::Constant(_) => 0,
            Node::Dense(v) => v.len() * std::mem::size_of::<ProbeColor>(),
            Node::Branch(children) => {
                std::mem::size_of::<[Node; 8]>()
                    + children.iter().map(Node::heap_bytes).sum::<usize>()
            }
        }
    }
}

/// Split `n` into `(ceil(n/2), floor(n/2))`; both halves are `>= 1` for `n > 1`.
fn split_axis(n: usize) -> (usize, usize) {
    let a = n.div_ceil(2);
    (a, n - a)
}

/// Map a coordinate to `(octant_half, half_size, local_offset)`.
fn halve(value: usize, half: usize) -> (usize, usize, usize) {
    if value < half {
        (0, half, value)
    } else {
        (1, half, value - half)
    }
}

fn gather(
    colors: &[ProbeColor],
    nx: usize,
    ny: usize,
    nz: usize,
    ox: usize,
    oy: usize,
    oz: usize,
    sx: usize,
    sy: usize,
    sz: usize,
) -> Vec<ProbeColor> {
    let (ax, _) = split_axis(nx);
    let (ay, _) = split_axis(ny);
    let (az, _) = split_axis(nz);
    let off_x = if ox == 0 { 0 } else { ax };
    let off_y = if oy == 0 { 0 } else { ay };
    let off_z = if oz == 0 { 0 } else { az };
    let mut out = Vec::with_capacity(sx * sy * sz);
    for z in 0..sz {
        for y in 0..sy {
            for x in 0..sx {
                out.push(colors[(off_x + x) + (off_y + y) * nx + (off_z + z) * nx * ny]);
            }
        }
    }
    out
}

fn build_node(colors: &[ProbeColor], nx: usize, ny: usize, nz: usize) -> Node {
    let first = colors[0];
    if colors.iter().all(|c| *c == first) {
        return Node::Constant(first);
    }
    if nx <= 1 || ny <= 1 || nz <= 1 || colors.len() <= DENSE_MAX_PROBES {
        return Node::Dense(colors.to_vec());
    }
    let (ax, bx) = split_axis(nx);
    let (ay, by) = split_axis(ny);
    let (az, bz) = split_axis(nz);
    let mut children: [Node; 8] = std::array::from_fn(|_| Node::Constant(first));
    let mut i = 0;
    for oz in 0..2 {
        for oy in 0..2 {
            for ox in 0..2 {
                let sx = if ox == 0 { ax } else { bx };
                let sy = if oy == 0 { ay } else { by };
                let sz = if oz == 0 { az } else { bz };
                let sub = gather(colors, nx, ny, nz, ox, oy, oz, sx, sy, sz);
                children[i] = build_node(&sub, sx, sy, sz);
                i += 1;
            }
        }
    }
    Node::Branch(Box::new(children))
}

struct Layer {
    root: Node,
}

impl Layer {
    fn get(&self, index: usize, n: usize) -> LightGridRgb {
        self.root.get(index, n, n, n).to_rgb()
    }

    fn bytes(&self) -> usize {
        std::mem::size_of::<Node>() + self.root.heap_bytes()
    }
}

#[derive(Default)]
struct Chunk {
    /// Slot id → adaptive-octree layer. Sorted for deterministic diagnostics.
    layers: BTreeMap<u32, Layer>,
}

/// A snapshot of grid storage for diagnostics (`r_lightgridspeeds`, mem report).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LightGridStats {
    pub chunks: usize,
    pub layers: usize,
    /// Logical probe count (`probes_per_axis^3` per layer).
    pub probes: usize,
    /// Octree nodes across all layers.
    pub nodes: usize,
    pub constant_nodes: usize,
    pub dense_nodes: usize,
    /// Bytes held by exact (`f32`) layers.
    pub exact_bytes: usize,
    /// Bytes held by quantized (bf16) layers.
    pub quantized_bytes: usize,
    pub quantized_layers: usize,
    /// Registered slots.
    pub slots: usize,
    /// Times the grid was cleared (config change, lifecycle reset).
    pub resets: u64,
}

impl LightGridStats {
    pub fn total_bytes(&self) -> usize {
        self.exact_bytes + self.quantized_bytes
    }
}

/// The client CPU light grid.
pub struct LightGrid {
    config: LightGridConfig,
    quantize: bool,
    chunks: HashMap<LightGridChunkCoord, Chunk>,
    slots: HashMap<u32, LightGridRgb>,
    resets: u64,
    /// GPU export dirty tracking: chunks created/updated since the last
    /// `take_gpu_export`, chunks dropped since then, and whether the slot
    /// table or all chunks changed. Keeps unchanged probe data off the wire.
    gpu_dirty: HashMap<LightGridChunkCoord, ()>,
    gpu_removed: HashMap<LightGridChunkCoord, ()>,
    gpu_slots_dirty: bool,
    gpu_full_reset: bool,
}

impl Default for LightGrid {
    fn default() -> Self {
        Self {
            config: LightGridConfig {
                chunk_size: 64.0,
                probe_spacing: 8.0,
                probes_per_axis: 8,
            },
            quantize: false,
            chunks: HashMap::new(),
            slots: HashMap::new(),
            resets: 0,
            gpu_dirty: HashMap::new(),
            gpu_removed: HashMap::new(),
            gpu_slots_dirty: false,
            gpu_full_reset: false,
        }
    }
}

impl LightGrid {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn get_config(&self) -> LightGridConfig {
        self.config
    }

    pub fn is_quantized(&self) -> bool {
        self.quantize
    }

    /// Read `r_lightgrid_chunk_size` / `r_lightgrid_probe_spacing` /
    /// `r_lightgrid_quantize`, deriving `probes_per_axis = chunk_size /
    /// probe_spacing`. Called at client init and scene reset (not per frame).
    /// Geometry/storage changes drop all chunks (slots stay registered);
    /// invalid cvar values are ignored. Returns whether the grid was reset.
    pub fn apply_config(&mut self, cvar: &CvarSystem) -> bool {
        let chunk_size = cvar.get_f32_or("r_lightgrid_chunk_size", self.config.chunk_size);
        let probe_spacing = cvar.get_f32_or("r_lightgrid_probe_spacing", self.config.probe_spacing);
        let quantize = cvar.get_bool_or("r_lightgrid_quantize", self.quantize);
        if !(chunk_size.is_finite()
            && chunk_size > 0.0
            && probe_spacing.is_finite()
            && probe_spacing > 0.0)
        {
            return false;
        }
        let config = LightGridConfig {
            chunk_size,
            probe_spacing,
            probes_per_axis: derive_probes_per_axis(chunk_size, probe_spacing),
        };
        if config == self.config && quantize == self.quantize {
            return false;
        }
        self.config = config;
        self.quantize = quantize;
        self.chunks.clear();
        self.mark_gpu_reset();
        self.resets += 1;
        true
    }

    /// Register (or update) a slot's color. Slot 0 is reserved and rejected
    /// here; upload it as an ordinary layer instead. An existing slot updates
    /// in place (no allocation, no chunk work); a new slot allocates. Colors
    /// must be finite and non-negative.
    pub fn set_slot(&mut self, slot: u32, rgb: LightGridRgb) -> bool {
        if slot == 0 || !valid_rgb(rgb) {
            return false;
        }
        match self.slots.get_mut(&slot) {
            Some(existing) => *existing = rgb,
            None => {
                self.slots.insert(slot, rgb);
            }
        }
        self.gpu_slots_dirty = true;
        true
    }

    /// Update the colors of already-registered slots in one batch, in place.
    /// Validates the whole batch first: a reserved (slot 0), unregistered, or
    /// invalid-RGB entry rejects the entire batch. Duplicate ids are last-write
    /// wins. An empty batch succeeds. Never allocates and never touches chunks.
    pub fn set_slots(&mut self, updates: &[LightGridSlotUpdate]) -> bool {
        for update in updates {
            if update.slot == 0 || !valid_rgb(update.rgb) || !self.slots.contains_key(&update.slot)
            {
                return false;
            }
        }
        for update in updates {
            if let Some(existing) = self.slots.get_mut(&update.slot) {
                *existing = update.rgb;
            }
        }
        self.gpu_slots_dirty = true;
        true
    }

    /// A registered slot's color, or `None`.
    pub fn slot_rgb(&self, slot: u32) -> Option<LightGridRgb> {
        self.slots.get(&slot).copied()
    }

    /// Create the chunk at `coord` (create-only: a duplicate upload is
    /// rejected). Layers with `probe_count == 0` are skipped; a chunk with no
    /// stored layer stays present as black. Slot 0 is always accepted; every
    /// other non-empty layer's slot must be registered. Validates everything
    /// before mutating.
    pub fn upload_chunk(&mut self, coord: LightGridChunkCoord, layers: &[LightGridLayer]) -> bool {
        if self.chunks.contains_key(&coord) {
            return false;
        }
        let built = match self.build_layers(layers) {
            Some(built) => built,
            None => return false,
        };
        self.chunks.insert(coord, chunk_from(built));
        self.mark_gpu_chunk_changed(coord);
        true
    }

    /// Replace the chunk at `coord` entirely (omitted layers are removed); the
    /// chunk must already exist. Accepts any globally registered slot. Same
    /// validation and black-chunk rule as [`Self::upload_chunk`].
    pub fn update_chunk(&mut self, coord: LightGridChunkCoord, layers: &[LightGridLayer]) -> bool {
        if !self.chunks.contains_key(&coord) {
            return false;
        }
        let built = match self.build_layers(layers) {
            Some(built) => built,
            None => return false,
        };
        self.chunks.insert(coord, chunk_from(built));
        self.mark_gpu_chunk_changed(coord);
        true
    }

    /// Drop the chunk at `coord`. Returns whether it existed.
    pub fn remove_chunk(&mut self, coord: LightGridChunkCoord) -> bool {
        let existed = self.chunks.remove(&coord).is_some();
        if existed {
            self.gpu_dirty.remove(&coord);
            self.gpu_removed.insert(coord, ());
        }
        existed
    }

    /// Drop every chunk and slot registration.
    pub fn clear(&mut self) -> bool {
        self.chunks.clear();
        self.slots.clear();
        self.mark_gpu_reset();
        self.resets += 1;
        true
    }

    /// Read one probe color, or `None` if the chunk/layer/index is absent.
    pub fn probe(
        &self,
        coord: LightGridChunkCoord,
        slot: u32,
        index: usize,
    ) -> Option<LightGridRgb> {
        let chunk = self.chunks.get(&coord)?;
        let layer = chunk.layers.get(&slot)?;
        let n = self.config.probes_per_axis as usize;
        (index < n * n * n).then(|| layer.get(index, n))
    }

    /// Summed live-slot RGB at an exact probe index: the real color the engine
    /// samples, Σ over the chunk's layers of `layer.get(index) × slot color`,
    /// where a non-zero slot's color is its registered live coefficient (a
    /// lightstyle value; see `LightGrid::set_slots`) and the reserved slot 0
    /// uses white. `None` when the chunk is absent or `index` is out of range;
    /// a stored `(0,0,0)` is a valid black, not missing.
    ///
    /// This is the direct probe-sample primitive the studio/sample path and the
    /// probe overlay share; it reads chunk data without touching it.
    pub fn summed_probe_rgb(
        &self,
        coord: LightGridChunkCoord,
        index: usize,
    ) -> Option<LightGridRgb> {
        let chunk = self.chunks.get(&coord)?;
        let n = self.config.probes_per_axis as usize;
        if index >= n * n * n {
            return None;
        }
        let mut sum = LightGridRgb {
            r: 0.0,
            g: 0.0,
            b: 0.0,
        };
        for (&slot, layer) in &chunk.layers {
            let coeff = if slot == 0 {
                LightGridRgb {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                }
            } else {
                // A stored layer always belongs to a registered slot (uploads
                // reject the rest); default to white if a slot was cleared.
                self.slots.get(&slot).copied().unwrap_or(LightGridRgb {
                    r: 1.0,
                    g: 1.0,
                    b: 1.0,
                })
            };
            let sample = layer.get(index, n);
            sum.r += sample.r * coeff.r;
            sum.g += sample.g * coeff.g;
            sum.b += sample.b * coeff.b;
        }
        Some(sum)
    }

    /// CPU-sample the resulting light grid RGB at a world position: the
    /// interpolated [`Self::summed_probe_rgb`] (every slot layer times its live
    /// multiplier, slot 0 white). `filter` is
    /// [`deerpunk_engine_ffi::lightgrid::LIGHTGRID_FILTER_NEAREST`] (0) or
    /// `..._TRILINEAR` (1); any other value reads nearest. `valid == false`
    /// means the containing chunk is absent — a valid black is not a miss.
    pub fn sample(&self, pos: [f32; 3], filter: u32) -> LightGridSample {
        sample::sample(self, pos, filter)
    }

    /// Chunk coordinate containing a world-space point (origin zero, floor).
    pub fn chunk_at(&self, position: [f32; 3]) -> LightGridChunkCoord {
        let cs = self.config.chunk_size;
        LightGridChunkCoord {
            x: (position[0] / cs).floor() as i32,
            y: (position[1] / cs).floor() as i32,
            z: (position[2] / cs).floor() as i32,
        }
    }

    pub fn has_chunk(&self, coord: LightGridChunkCoord) -> bool {
        self.chunks.contains_key(&coord)
    }

    /// Slots present in a chunk (empty when the chunk is absent).
    pub fn chunk_slots(&self, coord: LightGridChunkCoord) -> Vec<u32> {
        self.chunks
            .get(&coord)
            .map(|c| c.layers.keys().copied().collect())
            .unwrap_or_default()
    }

    pub fn stats(&self) -> LightGridStats {
        let n = self.config.probes_per_axis as usize;
        let per_layer = n * n * n;
        let mut stats = LightGridStats {
            chunks: self.chunks.len(),
            slots: self.slots.len(),
            resets: self.resets,
            ..Default::default()
        };
        for chunk in self.chunks.values() {
            for layer in chunk.layers.values() {
                stats.layers += 1;
                stats.probes += per_layer;
                let bytes = layer.bytes();
                if self.quantize {
                    stats.quantized_layers += 1;
                    stats.quantized_bytes += bytes;
                } else {
                    stats.exact_bytes += bytes;
                }
                layer.root.count(&mut stats);
            }
        }
        stats
    }

    /// Visit every stored octree node of ONE chunk for diagnostics (probe
    /// visualization), looked up directly — no scan of the whole grid.
    ///
    /// Yields each node as a [`StoredNode`]; `visit` returns `false` to stop the
    /// traversal early (e.g. a draw budget ran out). An absent chunk visits
    /// nothing. Read-only and allocation-free.
    pub fn for_each_stored_chunk(
        &self,
        coord: LightGridChunkCoord,
        mut visit: impl FnMut(StoredNode) -> bool,
    ) {
        let Some(chunk) = self.chunks.get(&coord) else {
            return;
        };
        let cs = self.config.chunk_size;
        let sp = self.config.probe_spacing;
        let n = self.config.probes_per_axis as usize;
        if n == 0 {
            return;
        }
        let chunk_min = [
            coord.x as f32 * cs,
            coord.y as f32 * cs,
            coord.z as f32 * cs,
        ];
        // Whether any layer in this chunk kept non-uniform detail: a uniform
        // layer in a mixed chunk is folded into the summed colors of the
        // neighbors, so the overlay can skip its coarse box.
        let chunk_mixed = chunk
            .layers
            .values()
            .any(|l| matches!(l.root, Node::Branch(_)));
        for (&slot, layer) in &chunk.layers {
            let layer_uniform = matches!(layer.root, Node::Constant(_));
            if !emit_stored_node(
                &layer.root,
                [n as u32, n as u32, n as u32],
                chunk_min,
                [0, 0, 0],
                sp,
                coord,
                slot,
                layer_uniform,
                chunk_mixed,
                &mut visit,
            ) {
                return;
            }
        }
    }

    /// Validate every non-empty layer, returning the octree layers to store, or
    /// `None` on the first invalid layer (so callers mutate atomically).
    fn build_layers(&self, layers: &[LightGridLayer]) -> Option<Vec<(u32, Layer)>> {
        let n = self.config.probes_per_axis as usize;
        let expected = n * n * n;
        let mut built: Vec<(u32, Layer)> = Vec::new();
        for layer in layers {
            if layer.probe_count == 0 {
                continue;
            }
            if layer.slot != 0 && !self.slots.contains_key(&layer.slot) {
                return None;
            }
            if layer.probes.is_null() || layer.probe_count != expected {
                return None;
            }
            // SAFETY: the methoddb contract requires `probes` to point at
            // `probe_count` valid `LightGridRgb` values for the duration of the call.
            let input = unsafe { std::slice::from_raw_parts(layer.probes, layer.probe_count) };
            if !input.iter().all(|c| valid_rgb(*c)) {
                return None;
            }
            let colors: Vec<ProbeColor> = input.iter().map(|c| self.probe_color(*c)).collect();
            let root = build_node(&colors, n, n, n);
            built.push((layer.slot, Layer { root }));
        }
        Some(built)
    }

    fn probe_color(&self, rgb: LightGridRgb) -> ProbeColor {
        if self.quantize {
            ProbeColor::Quantized([quantize(rgb.r), quantize(rgb.g), quantize(rgb.b)])
        } else {
            ProbeColor::Exact(rgb)
        }
    }

    /// A chunk was created or replaced: mark it for the next GPU export.
    fn mark_gpu_chunk_changed(&mut self, coord: LightGridChunkCoord) {
        self.gpu_removed.remove(&coord);
        self.gpu_dirty.insert(coord, ());
    }

    /// A reset (clear or geometry/config change) drops every GPU chunk; the
    /// full slot table is resent alongside.
    fn mark_gpu_reset(&mut self) {
        self.gpu_dirty.clear();
        self.gpu_removed.clear();
        self.gpu_slots_dirty = true;
        self.gpu_full_reset = true;
    }

    /// Take the pending GPU export, or `None` when nothing changed since the
    /// last call.
    ///
    /// This is the client half of the GPU light grid: the renderer mirrors the
    /// octree on the GPU from these sparse, per-change exports, so unchanged
    /// probe data is never reuploaded and a slot color change never touches
    /// probe data. Drains the dirty sets, so a `Some` result must be applied;
    /// a `None` result leaves the sets empty.
    pub fn take_gpu_export(&mut self) -> Option<LightGridGpuExport> {
        if !self.gpu_full_reset
            && self.gpu_dirty.is_empty()
            && self.gpu_removed.is_empty()
            && !self.gpu_slots_dirty
        {
            return None;
        }
        let mut export = LightGridGpuExport {
            config: self.config,
            full_reset: self.gpu_full_reset,
            slots_changed: self.gpu_slots_dirty || self.gpu_full_reset,
            ..Default::default()
        };
        if export.slots_changed {
            export.slots = self
                .slots
                .iter()
                .map(|(&slot, c)| (slot, [c.r, c.g, c.b]))
                .collect();
        }
        let mut coords: Vec<LightGridChunkCoord> = self.gpu_dirty.keys().copied().collect();
        coords.sort_by_key(|c| (c.x, c.y, c.z));
        for coord in coords {
            if let Some(chunk) = self.chunks.get(&coord) {
                export.chunks.push(self.export_chunk(coord, chunk));
            }
        }
        let mut removed: Vec<LightGridChunkCoord> = self.gpu_removed.keys().copied().collect();
        removed.sort_by_key(|c| (c.x, c.y, c.z));
        for coord in removed {
            if !self.chunks.contains_key(&coord) {
                export.removed.push(coord);
            }
        }
        self.gpu_dirty.clear();
        self.gpu_removed.clear();
        self.gpu_slots_dirty = false;
        self.gpu_full_reset = false;
        Some(export)
    }

    /// Flatten one chunk's layers into the GPU octree representation.
    fn export_chunk(&self, coord: LightGridChunkCoord, chunk: &Chunk) -> LightGridGpuChunk {
        LightGridGpuChunk {
            coord,
            layers: chunk
                .layers
                .iter()
                .map(|(&slot, layer)| {
                    let mut gpu = LightGridGpuLayer {
                        slot,
                        ..Default::default()
                    };
                    gpu.root = flatten_octree(
                        &layer.root,
                        &mut gpu.nodes,
                        &mut gpu.probes,
                        &mut gpu.constants,
                    );
                    gpu
                })
                .collect(),
        }
    }
}

/// Flatten one CPU octree into the GPU node/probe/constant arrays, returning
/// the root node index. Mirrors the CPU `Node::get` traversal the WGSL repeats.
fn flatten_octree(
    node: &Node,
    nodes: &mut Vec<LightGridGpuNode>,
    probes: &mut Vec<[f32; 3]>,
    constants: &mut Vec<[f32; 3]>,
) -> u32 {
    match node {
        Node::Constant(color) => {
            let c = color.to_rgb();
            let data = constants.len() as u32;
            constants.push([c.r, c.g, c.b]);
            nodes.push(LightGridGpuNode {
                kind: 0,
                data,
                children: [0; 8],
            });
            nodes.len() as u32 - 1
        }
        Node::Dense(colors) => {
            let data = probes.len() as u32;
            probes.extend(colors.iter().map(|c| {
                let c = c.to_rgb();
                [c.r, c.g, c.b]
            }));
            nodes.push(LightGridGpuNode {
                kind: 1,
                data,
                children: [0; 8],
            });
            nodes.len() as u32 - 1
        }
        Node::Branch(children) => {
            let idx = nodes.len();
            nodes.push(LightGridGpuNode {
                kind: 2,
                data: 0,
                children: [0; 8],
            });
            let child_index: [u32; 8] =
                std::array::from_fn(|i| flatten_octree(&children[i], nodes, probes, constants));
            nodes[idx].children = child_index;
            idx as u32
        }
    }
}

/// One stored octree node reported by [`LightGrid::for_each_stored_chunk`].
///
/// `origin` is the chunk-local X-fastest probe coordinate of the node's first
/// probe (add `(i, j, k)` within `extent` for the node's other probes); flatten
/// with the chunk's `probes_per_axis` to address [`LightGrid::probe`]. `min`/`max`
/// are the world AABB of the node's probe cell centers. `collapsed` is true when
/// the node is a uniform region collapsed to one constant (its box means "this
/// layer has no detail here"), false for a stored dense brick of individual probes.
#[derive(Clone, Copy, Debug)]
pub struct StoredNode {
    pub coord: LightGridChunkCoord,
    pub slot: u32,
    pub origin: [u32; 3],
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub extent: [u32; 3],
    pub layer_uniform: bool,
    pub chunk_mixed: bool,
    pub collapsed: bool,
}

/// Recursively report one octree node to a visitor; `false` stops the traversal.
///
/// `extent[x,y,z]` is the node's probe count on each axis; `off` is the
/// chunk-local probe coordinate of its first probe (X fastest). Probe cell
/// centers land on the global probe lattice, so the AABB is `chunk_min +
/// off * probe_spacing` grown by `extent * probe_spacing`.
#[allow(clippy::too_many_arguments)]
fn emit_stored_node(
    node: &Node,
    extent: [u32; 3],
    chunk_min: [f32; 3],
    off: [u32; 3],
    spacing: f32,
    coord: LightGridChunkCoord,
    slot: u32,
    layer_uniform: bool,
    chunk_mixed: bool,
    visit: &mut impl FnMut(StoredNode) -> bool,
) -> bool {
    let count = extent[0] as usize * extent[1] as usize * extent[2] as usize;
    if count == 0 {
        return true;
    }
    let min = [
        chunk_min[0] + off[0] as f32 * spacing,
        chunk_min[1] + off[1] as f32 * spacing,
        chunk_min[2] + off[2] as f32 * spacing,
    ];
    let max = [
        min[0] + extent[0] as f32 * spacing,
        min[1] + extent[1] as f32 * spacing,
        min[2] + extent[2] as f32 * spacing,
    ];
    match node {
        Node::Constant(_) => visit(StoredNode {
            coord,
            slot,
            origin: off,
            min,
            max,
            extent,
            layer_uniform,
            chunk_mixed,
            collapsed: true,
        }),
        Node::Dense(_) => visit(StoredNode {
            coord,
            slot,
            origin: off,
            min,
            max,
            extent,
            layer_uniform,
            chunk_mixed,
            collapsed: false,
        }),
        Node::Branch(children) => {
            let (ax, bx) = split_axis(extent[0] as usize);
            let (ay, by) = split_axis(extent[1] as usize);
            let (az, bz) = split_axis(extent[2] as usize);
            let mut i = 0;
            for oz in 0..2 {
                for oy in 0..2 {
                    for ox in 0..2 {
                        let sx = if ox == 0 { ax } else { bx };
                        let sy = if oy == 0 { ay } else { by };
                        let sz = if oz == 0 { az } else { bz };
                        let child_off = [
                            off[0] + (ox * ax) as u32,
                            off[1] + (oy * ay) as u32,
                            off[2] + (oz * az) as u32,
                        ];
                        if !emit_stored_node(
                            &children[i],
                            [sx as u32, sy as u32, sz as u32],
                            chunk_min,
                            child_off,
                            spacing,
                            coord,
                            slot,
                            layer_uniform,
                            chunk_mixed,
                            visit,
                        ) {
                            return false;
                        }
                        i += 1;
                    }
                }
            }
            true
        }
    }
}

fn chunk_from(layers: Vec<(u32, Layer)>) -> Chunk {
    let mut chunk = Chunk::default();
    for (slot, layer) in layers {
        chunk.layers.insert(slot, layer);
    }
    chunk
}

fn derive_probes_per_axis(chunk_size: f32, probe_spacing: f32) -> u32 {
    let n = (chunk_size / probe_spacing).round();
    if !n.is_finite() || n < 1.0 {
        1
    } else if n >= MAX_PROBES_PER_AXIS as f32 {
        MAX_PROBES_PER_AXIS
    } else {
        n as u32
    }
}

/// Finite, non-negative components; values above 1 are allowed (HDR).
fn valid_rgb(c: LightGridRgb) -> bool {
    c.r.is_finite() && c.g.is_finite() && c.b.is_finite() && c.r >= 0.0 && c.g >= 0.0 && c.b >= 0.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::cvar_def::RENDERINFO;

    deerpunk_engine_common::cvar_def!("r_lightgrid_test_chunk", "32", "test", RENDERINFO);

    fn coord(x: i32, y: i32, z: i32) -> LightGridChunkCoord {
        LightGridChunkCoord { x, y, z }
    }

    fn rgb(r: f32, g: f32, b: f32) -> LightGridRgb {
        LightGridRgb { r, g, b }
    }

    /// `n^3` distinct colors (X fastest).
    fn brick(n: u32) -> Vec<LightGridRgb> {
        let count = (n * n * n) as usize;
        (0..count)
            .map(|i| rgb(i as f32, (i * 2) as f32, (i * 3) as f32))
            .collect()
    }

    fn layer(slot: u32, probes: &[LightGridRgb]) -> LightGridLayer {
        LightGridLayer {
            slot,
            probes: probes.as_ptr(),
            probe_count: probes.len(),
        }
    }

    fn uploaded(probes: &[LightGridRgb]) -> LightGrid {
        let mut grid = LightGrid::new();
        assert!(grid.upload_chunk(coord(0, 0, 0), &[layer(0, probes)]));
        grid
    }

    #[test]
    fn exact_roundtrip_is_lossless() {
        let probes = brick(8);
        let grid = uploaded(&probes);
        for (i, expected) in probes.iter().enumerate() {
            assert_eq!(grid.probe(coord(0, 0, 0), 0, i), Some(*expected));
        }
    }

    #[test]
    fn uniform_layer_collapses_to_one_node() {
        let grid = uploaded(&vec![rgb(0.3, 0.4, 0.5); 512]);
        let stats = grid.stats();
        assert_eq!(stats.nodes, 1);
        assert_eq!(stats.constant_nodes, 1);
        assert_eq!(stats.dense_nodes, 0);
        // Still lossless: every probe reads the collapsed color.
        assert_eq!(grid.probe(coord(0, 0, 0), 0, 511), Some(rgb(0.3, 0.4, 0.5)));
    }

    #[test]
    fn constant_regions_collapse_losslessly() {
        // z = 0..3 one color, z = 4..7 another: each half is a uniform region,
        // so the octree keeps one constant node per octant (root + 8 leaves).
        let mut probes = vec![rgb(1.0, 0.0, 0.0); 512];
        for p in probes.iter_mut().skip(256) {
            *p = rgb(0.0, 0.0, 1.0);
        }
        let grid = uploaded(&probes);
        let stats = grid.stats();
        assert_eq!(stats.nodes, 9);
        assert_eq!(stats.constant_nodes, 8);
        for (i, expected) in probes.iter().enumerate() {
            assert_eq!(grid.probe(coord(0, 0, 0), 0, i), Some(*expected));
        }
    }

    #[test]
    fn non_power_of_two_roundtrips_and_collapses() {
        let mut grid = LightGrid::new();
        grid.config.probes_per_axis = 6;
        let probes = brick(6);
        assert!(grid.upload_chunk(coord(0, 0, 0), &[layer(0, &probes)]));
        for (i, expected) in probes.iter().enumerate() {
            assert_eq!(grid.probe(coord(0, 0, 0), 0, i), Some(*expected));
        }
        // A uniform non-power-of-two layer still collapses to one node.
        let mut grid = LightGrid::new();
        grid.config.probes_per_axis = 5;
        assert!(grid.upload_chunk(coord(0, 0, 0), &[layer(0, &vec![rgb(2.0, 2.0, 2.0); 125])]));
        assert_eq!(grid.stats().nodes, 1);
    }

    #[test]
    fn quantization_keeps_hdr_range() {
        let mut grid = LightGrid::new();
        grid.quantize = true;
        let mut probes = vec![rgb(2.0, 0.25, 12345.0); 512];
        probes[0] = rgb(0.0, 0.5, 1000.0);
        assert!(grid.upload_chunk(coord(0, 0, 0), &[layer(0, &probes)]));
        for (i, expected) in probes.iter().enumerate() {
            let got = grid.probe(coord(0, 0, 0), 0, i).unwrap();
            let rel = |a: f32, b: f32| (a - b).abs() / b.max(1e-6);
            assert!(rel(got.r, expected.r) < 0.01, "{got:?} vs {expected:?}");
            assert!(rel(got.g, expected.g) < 0.01, "{got:?} vs {expected:?}");
            assert!(rel(got.b, expected.b) < 0.01, "{got:?} vs {expected:?}");
        }
        assert_eq!(grid.stats().quantized_layers, 1);
    }

    #[test]
    fn slot_zero_is_settable_only_as_a_layer() {
        let mut grid = LightGrid::new();
        assert!(!grid.set_slot(0, rgb(1.0, 1.0, 1.0)));
        let probes = brick(8);
        assert!(grid.upload_chunk(coord(0, 0, 0), &[layer(0, &probes)]));
        assert_eq!(grid.probe(coord(0, 0, 0), 0, 3), Some(probes[3]));
    }

    #[test]
    fn duplicate_upload_is_rejected() {
        let mut grid = LightGrid::new();
        let probes = brick(8);
        assert!(grid.upload_chunk(coord(0, 0, 0), &[layer(0, &probes)]));
        assert!(!grid.upload_chunk(coord(0, 0, 0), &[layer(0, &probes)]));
        assert_eq!(grid.stats().chunks, 1);
    }

    #[test]
    fn update_replaces_entire_chunk() {
        let mut grid = LightGrid::new();
        grid.set_slot(1, rgb(0.0, 0.0, 0.0));
        grid.set_slot(2, rgb(0.0, 0.0, 0.0));
        let a = brick(8);
        let b = vec![rgb(3.0, 3.0, 3.0); 512];
        assert!(grid.upload_chunk(coord(0, 0, 0), &[layer(0, &a), layer(1, &a)]));
        assert_eq!(grid.chunk_slots(coord(0, 0, 0)), vec![0, 1]);
        // Replace with slot 2 only: slot 0 and 1 are gone, 2 is new to the chunk.
        assert!(grid.update_chunk(coord(0, 0, 0), &[layer(2, &b)]));
        assert_eq!(grid.chunk_slots(coord(0, 0, 0)), vec![2]);
        assert_eq!(grid.probe(coord(0, 0, 0), 2, 0), Some(rgb(3.0, 3.0, 3.0)));
        // Update on a missing chunk is rejected.
        assert!(!grid.update_chunk(coord(9, 9, 9), &[layer(2, &b)]));
    }

    #[test]
    fn unregistered_slot_is_rejected() {
        let mut grid = LightGrid::new();
        let probes = brick(8);
        assert!(!grid.upload_chunk(coord(0, 0, 0), &[layer(1, &probes)]));
        assert!(!grid.has_chunk(coord(0, 0, 0)));
    }

    #[test]
    fn black_empty_chunk_stays_present() {
        let mut grid = LightGrid::new();
        let empty = LightGridLayer {
            slot: 0,
            probes: std::ptr::null(),
            probe_count: 0,
        };
        assert!(grid.upload_chunk(coord(0, 0, 0), &[empty]));
        assert!(grid.has_chunk(coord(0, 0, 0)));
        let stats = grid.stats();
        assert_eq!(stats.chunks, 1);
        assert_eq!(stats.layers, 0);
    }

    #[test]
    fn invalid_rgb_and_count_rejected() {
        let mut grid = LightGrid::new();
        for bad in [
            rgb(-1.0, 0.0, 0.0),
            rgb(f32::NAN, 0.0, 0.0),
            rgb(0.0, f32::INFINITY, 0.0),
        ] {
            let probes = vec![bad; 512];
            assert!(!grid.upload_chunk(coord(0, 0, 0), &[layer(0, &probes)]));
        }
        // Wrong probe count (expected 8^3 = 512).
        let probes = vec![rgb(1.0, 1.0, 1.0); 8];
        assert!(!grid.upload_chunk(coord(0, 0, 0), &[layer(0, &probes)]));
        assert!(!grid.has_chunk(coord(0, 0, 0)));
    }

    #[test]
    fn remove_and_clear() {
        let mut grid = LightGrid::new();
        let probes = brick(8);
        assert!(grid.upload_chunk(coord(1, 0, 0), &[layer(0, &probes)]));
        assert!(grid.remove_chunk(coord(1, 0, 0)));
        assert!(!grid.remove_chunk(coord(1, 0, 0)));
        grid.upload_chunk(coord(2, 0, 0), &[layer(0, &probes)]);
        grid.set_slot(4, rgb(1.0, 1.0, 1.0));
        assert!(grid.clear());
        assert_eq!(grid.stats().chunks, 0);
        assert_eq!(grid.stats().slots, 0);
    }

    #[test]
    fn set_slot_updates_in_place_without_touching_chunks() {
        let mut grid = LightGrid::new();
        grid.set_slot(1, rgb(0.0, 0.0, 0.0));
        let probes = brick(8);
        assert!(grid.upload_chunk(coord(0, 0, 0), &[layer(1, &probes)]));
        assert!(grid.set_slot(1, rgb(9.0, 9.0, 9.0)));
        // Slot table and chunk data are independent.
        assert_eq!(grid.stats().chunks, 1);
        assert_eq!(grid.probe(coord(0, 0, 0), 1, 0), Some(probes[0]));
        assert!(!grid.set_slot(1, rgb(f32::NAN, 0.0, 0.0)));
    }

    #[test]
    fn batch_set_slots_rejects_atomically() {
        let mut grid = LightGrid::new();
        grid.set_slot(1, rgb(1.0, 1.0, 1.0));
        grid.set_slot(2, rgb(2.0, 2.0, 2.0));
        let updates = [
            LightGridSlotUpdate {
                slot: 1,
                rgb: rgb(9.0, 9.0, 9.0),
            },
            // Slot 3 was never registered → the whole batch fails.
            LightGridSlotUpdate {
                slot: 3,
                rgb: rgb(9.0, 9.0, 9.0),
            },
        ];
        assert!(!grid.set_slots(&updates));
        assert_eq!(grid.slot_rgb(1), Some(rgb(1.0, 1.0, 1.0)));
        // Reserved and invalid entries also reject the batch.
        assert!(!grid.set_slots(&[LightGridSlotUpdate {
            slot: 0,
            rgb: rgb(0.0, 0.0, 0.0)
        }]));
        assert!(!grid.set_slots(&[LightGridSlotUpdate {
            slot: 1,
            rgb: rgb(-1.0, 0.0, 0.0),
        }]));
        assert_eq!(grid.slot_rgb(1), Some(rgb(1.0, 1.0, 1.0)));
    }

    #[test]
    fn batch_set_slots_duplicates_last_wins_and_skips_chunks() {
        let mut grid = LightGrid::new();
        grid.set_slot(1, rgb(0.0, 0.0, 0.0));
        let probes = brick(8);
        assert!(grid.upload_chunk(coord(0, 0, 0), &[layer(1, &probes)]));
        assert!(grid.set_slots(&[
            LightGridSlotUpdate {
                slot: 1,
                rgb: rgb(3.0, 3.0, 3.0)
            },
            LightGridSlotUpdate {
                slot: 1,
                rgb: rgb(7.0, 7.0, 7.0)
            },
        ]));
        assert_eq!(grid.slot_rgb(1), Some(rgb(7.0, 7.0, 7.0)));
        // Chunk data and slot table stay independent.
        assert_eq!(grid.stats().chunks, 1);
        assert_eq!(grid.probe(coord(0, 0, 0), 1, 0), Some(probes[0]));
        // Empty batch is a successful no-op.
        assert!(grid.set_slots(&[]));
    }

    #[test]
    fn chunk_at_floors_toward_negative() {
        let grid = LightGrid::new();
        assert_eq!(grid.chunk_at([0.0, 0.0, 0.0]), coord(0, 0, 0));
        assert_eq!(grid.chunk_at([64.0, 1.0, -0.5]), coord(1, 0, -1));
    }

    #[test]
    fn apply_config_derives_probes_per_axis_and_resets() {
        let cvar = CvarSystem::new();
        cvar.ensure_initialized();
        let mut grid = LightGrid::new();
        assert!(!grid.apply_config(&cvar), "defaults match, no reset");
        assert_eq!(grid.get_config().probes_per_axis, 8);
        cvar.set("r_lightgrid_test_chunk", "16");
        assert!(!grid.apply_config(&cvar), "unrelated cvar");
        // 48 / 8 = 6 probes per axis.
        cvar.set("r_lightgrid_chunk_size", "48");
        assert!(grid.apply_config(&cvar));
        assert_eq!(grid.get_config().probes_per_axis, 6);
        assert_eq!(grid.stats().resets, 1);
    }
}
