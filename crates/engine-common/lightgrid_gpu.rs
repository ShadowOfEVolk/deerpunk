//! GPU contract for the client light grid.
//!
//! The client CPU storage ([`deerpunk_engine_client`]'s `LightGrid`) compresses
//! each chunk+slot into an adaptive octree. This module is the renderer-facing,
//! renderer-independent flattening of the changed parts of that storage: the
//! client hands the renderer one [`LightGridGpuExport`] per change, and the
//! renderer's `LightGridGpu` mirrors the octree on the GPU and samples it in a
//! compute pass. The same layout is what the parity test compares against the
//! CPU sampler, so it must stay a faithful copy of the CPU octree — the WGSL
//! traversal in `gpu_scene/lightgrid_sample.wgsl` mirrors `Node::get`.

use deerpunk_engine_ffi::lightgrid::{LightGridChunkCoord, LightGridConfig};

/// One flattened octree node, matching `GpuNode` in
/// `gpu_scene/lightgrid_sample.wgsl` (40 bytes, no implicit padding).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightGridGpuNode {
    /// 0 = constant (a whole region is one color), 1 = dense (a small block of
    /// inline probes), 2 = branch (eight children).
    pub kind: u32,
    /// Constant: index into `constants`. Dense: offset into `probes`. Branch:
    /// unused (`children` carries the eight child indices).
    pub data: u32,
    /// Branch child node indices, in the CPU octree's `ox + 2*oy + 4*oz` order.
    pub children: [u32; 8],
}

/// One flattened chunk-slot layer.
#[derive(Clone, Debug, Default)]
pub struct LightGridGpuLayer {
    pub slot: u32,
    /// Root node index within `LightGridGpuChunk::nodes`.
    pub root: u32,
    pub nodes: Vec<LightGridGpuNode>,
    /// Dense-brick colors, X-fastest within each node's block.
    pub probes: Vec<[f32; 3]>,
    /// Constant-node colors.
    pub constants: Vec<[f32; 3]>,
}

/// One new or changed chunk.
#[derive(Clone, Debug)]
pub struct LightGridGpuChunk {
    pub coord: LightGridChunkCoord,
    pub layers: Vec<LightGridGpuLayer>,
}

/// A sparse, per-change export of the client light grid (client → renderer).
///
/// Only chunks that were created or updated since the last export appear in
/// [`Self::chunks`]; only chunks that were dropped appear in [`Self::removed`].
/// The renderer therefore never reuploads unchanged probe data, and a slot
/// color change never touches probe data at all. `full_reset` drops every GPU
/// chunk before the lists are applied (a clear or a geometry/config change).
#[derive(Clone, Debug)]
pub struct LightGridGpuExport {
    pub config: LightGridConfig,
    /// Drop every GPU chunk before applying `chunks`/`removed` and `slots`.
    pub full_reset: bool,
    /// The complete live slot table `(slot id, rgb)`; slot 0 (white) is
    /// implicit and never listed. Applied only when `slots_changed`.
    pub slots: Vec<(u32, [f32; 3])>,
    pub slots_changed: bool,
    pub chunks: Vec<LightGridGpuChunk>,
    pub removed: Vec<LightGridChunkCoord>,
}

impl Default for LightGridGpuExport {
    fn default() -> Self {
        Self {
            config: LightGridConfig {
                chunk_size: 64.0,
                probe_spacing: 8.0,
                probes_per_axis: 8,
            },
            full_reset: false,
            slots: Vec::new(),
            slots_changed: false,
            chunks: Vec::new(),
            removed: Vec::new(),
        }
    }
}
