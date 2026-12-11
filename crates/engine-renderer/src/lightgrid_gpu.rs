//! GPU storage + batched compute for the client light grid.
//!
//! The client CPU storage ([`deerpunk_engine_client::lightgrid::LightGrid`])
//! compresses every chunk+slot into an adaptive octree and, once a frame when
//! something changed, hands the renderer a sparse [`LightGridGpuExport`]
//! (changed chunks only, dropped chunks, the slot table). This module mirrors
//! that octree on the GPU and answers consumer *requests* — one sample per
//! studio model or emitter, never per vertex or particle — with one compute
//! pass that reproduces the CPU sampler's trilinear RGB/valid semantics
//! (`engine-client/lightgrid/sample.rs`), including negative coordinates,
//! absent chunks, seam renormalization and valid black.
//!
//! Consumers submit world positions and read the result by index:
//! [`LightGridGpu::submit`] for per-frame requests (studio slots; cleared after
//! the pass) and [`LightGridGpu::reserve`]/[`LightGridGpu::release`] for
//! persistent slots (particles keep one result index per spawn event for the
//! particle's whole life). Both share one fixed-capacity result buffer with a
//! stable bind group ([`LightGridGpu::result_bind_group`]); the compute pass
//! and the bind group exist once per renderer, so slot color edits never touch
//! probe data (`sync` rewrites only the small slot table) and unchanged chunks
//! are never reuploaded.
//!
//! Residency is bounded: the node/probe/constant/chunk pools have fixed
//! capacities and a chunk that does not fit is rejected (logged) rather than
//! growing the buffers. `shortcut: no pool coalescing, so steady add/remove of
//! large chunks can fragment the pools before the cap is reached; upgrade to a
//! coalescing allocator if that shows up in practice.` Zero work when the grid
//! is disabled, empty, or has no live requests.

use std::collections::HashMap;

use deerpunk_engine_common::lightgrid_gpu::{
    LightGridGpuChunk, LightGridGpuExport, LightGridGpuNode,
};
use deerpunk_engine_ffi::lightgrid::{LightGridChunkCoord, LightGridConfig};

use crate::renderer::{per_slot, FRAME_RING_SLOTS};

/// Embedded compute shader (`gpu_scene/lightgrid_sample.wgsl`).
pub(crate) const LIGHTGRID_SAMPLE_WGSL: &str = include_str!(
    "../../engine-resource/assets/internal/shaders/gpu_scene/lightgrid_sample.wgsl"
);

/// Persistent (particle) result slots: one per spawn event, reused.
pub const PERSIST_CAP: u32 = 16384;
/// Per-frame (studio) request slots, appended after the persistent range.
pub const TRANS_CAP: u32 = 65536;
/// Total request/result capacity.
const REQUEST_CAP: u32 = PERSIST_CAP + TRANS_CAP;

const MAX_CHUNKS: u32 = 65536;
const MAX_LAYERS: u32 = 131072;
const MAX_NODES: u32 = 262144;
const MAX_PROBES: u32 = 1 << 20;
const MAX_CONSTANTS: u32 = 16384;
const MAX_SLOTS: u32 = 256;

const BYTES_PER_VEC4: u64 = 16;
const NODE_BYTES: u64 = std::mem::size_of::<LightGridGpuNode>() as u64;

/// Mirrors `GridUniform` in `lightgrid_sample.wgsl` (32 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct GridUniform {
    chunk_size: f32,
    probe_spacing: f32,
    probes_per_axis: u32,
    chunk_count: u32,
    request_count: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

/// Mirrors `ChunkEntry` in the WGSL (20 bytes, `array<i32, 3>` + two `u32`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct ChunkEntry {
    coord: [i32; 3],
    layer_start: u32,
    layer_count: u32,
}

/// Mirrors `LayerEntry` in the WGSL (20 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct LayerEntry {
    slot: u32,
    root: u32,
    node_offset: u32,
    probe_offset: u32,
    constant_offset: u32,
}

/// Bump allocator with a first-fit free list over a fixed capacity, in
/// elements. `shortcut: no coalescing` (see the module docs).
#[derive(Default)]
struct RangePool {
    cap: u32,
    next: u32,
    free: Vec<(u32, u32)>,
}

impl RangePool {
    fn new(cap: u32) -> Self {
        Self {
            cap,
            next: 0,
            free: Vec::new(),
        }
    }

    fn alloc(&mut self, len: u32) -> Option<u32> {
        if len == 0 {
            return Some(0);
        }
        for i in 0..self.free.len() {
            let (off, free_len) = self.free[i];
            if free_len >= len {
                if free_len == len {
                    self.free.swap_remove(i);
                } else {
                    self.free[i] = (off + len, free_len - len);
                }
                return Some(off);
            }
        }
        if self.next + len > self.cap {
            return None;
        }
        let off = self.next;
        self.next += len;
        Some(off)
    }

    fn free(&mut self, off: u32, len: u32) {
        if len == 0 {
            return;
        }
        // Coalesce with adjacent free ranges so recurring mixed-size updates
        // and removals reuse space instead of permanently exhausting `cap`.
        self.free.push((off, len));
        self.free.sort_unstable_by_key(|(o, _)| *o);
        let mut merged: Vec<(u32, u32)> = Vec::with_capacity(self.free.len());
        for (o, l) in self.free.drain(..) {
            match merged.last_mut() {
                Some(last) if last.0 + last.1 == o => last.1 += l,
                _ => merged.push((o, l)),
            }
        }
        self.free = merged;
    }

    fn reset(&mut self) {
        self.free.clear();
        self.next = 0;
    }
}

/// One uploaded layer's GPU ranges (all offsets within the shared buffers).
struct LayerMeta {
    slot: u32,
    root: u32,
    node_offset: u32,
    node_len: u32,
    probe_offset: u32,
    probe_len: u32,
    constant_offset: u32,
    constant_len: u32,
}

/// One uploaded chunk.
struct ChunkMeta {
    layers: Vec<LayerMeta>,
}

struct Pipelines {
    pipeline: wgpu::ComputePipeline,
}

impl Pipelines {
    fn new(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("lightgrid_sample"),
            source: wgpu::ShaderSource::Wgsl(LIGHTGRID_SAMPLE_WGSL.into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("lightgrid_sample_layout"),
            bind_group_layouts: &[Some(bgl)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("lightgrid_sample_pipeline"),
            layout: Some(&layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self { pipeline }
    }
}

/// GPU storage and compute for the client light grid. Owned by [`crate::Renderer`].
///
/// Every buffer starts as a one-element dummy; [`Self::grow`] replaces them
/// with full-capacity storage on the first non-empty sync, so a renderer with
/// `r_lightgrid` off (or before any bake) pays only a few hundred bytes. The
/// consumer-facing result bind group is rebuilt at that point, so consumers
/// must fetch [`Self::result_bind_group`] at bind time, not cache it across
/// frames.
pub struct LightGridGpu {
    device: wgpu::Device,
    enabled: bool,
    sample_bgl: wgpu::BindGroupLayout,
    result_bgl: wgpu::BindGroupLayout,
    nodes: wgpu::Buffer,
    probes: wgpu::Buffer,
    constants: wgpu::Buffer,
    chunks_buf: wgpu::Buffer,
    layers_buf: wgpu::Buffer,
    slots_buf: wgpu::Buffer,
    requests: wgpu::Buffer,
    results: wgpu::Buffer,
    uniforms: [wgpu::Buffer; FRAME_RING_SLOTS],
    compute_bgs: [wgpu::BindGroup; FRAME_RING_SLOTS],
    result_bg: wgpu::BindGroup,
    pipelines: Pipelines,
    /// Full-capacity buffers allocated on the first activation.
    grown: bool,

    config: LightGridConfig,
    chunk_metas: HashMap<LightGridChunkCoord, ChunkMeta>,
    node_pool: RangePool,
    probe_pool: RangePool,
    constant_pool: RangePool,
    chunk_table_dirty: bool,

    /// Dense slot palette: index 0 is the reserved white slot 0.
    slots: Vec<[f32; 4]>,
    slot_index: HashMap<u32, u32>,

    /// Persistent slots: CPU shadow of the request buffer + a free list.
    persist_pos: Vec<[f32; 4]>,
    persist_free: Vec<u32>,
    persist_high_water: u32,
    /// Persistent indices whose positions changed and need a buffer write.
    pending_upload: Vec<u32>,
    /// Persistent indices reserved this frame: sampled once, then frozen.
    pending_sample: Vec<u32>,
    /// Per-frame transient requests, cleared after the pass.
    trans_pos: Vec<[f32; 4]>,
    trans_dedup: HashMap<[u32; 3], u32>,
    trans_count: u32,
    /// One-shot: clear the result buffer before the next dispatch (disabled).
    clear_results: bool,
}

impl LightGridGpu {
    pub fn new(device: &wgpu::Device) -> Self {
        let sample_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lightgrid_sample_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: wgpu::BufferSize::new(
                            std::mem::size_of::<GridUniform>() as u64,
                        ),
                    },
                    count: None,
                },
                storage_entry(1, true),
                storage_entry(2, true),
                storage_entry(3, true),
                storage_entry(4, true),
                storage_entry(5, true),
                storage_entry(6, true),
                storage_entry(7, true),
                storage_entry(8, false),
            ],
        });
        let pipelines = Pipelines::new(device, &sample_bgl);

        let result_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("lightgrid_result_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        // One-element dummies; `grow` replaces them with the full-capacity
        // storage on first activation.
        let nodes = create_buffer(device, "lightgrid_nodes", NODE_BYTES, storage);
        let probes = create_buffer(device, "lightgrid_probes", BYTES_PER_VEC4, storage);
        let constants = create_buffer(device, "lightgrid_constants", BYTES_PER_VEC4, storage);
        let chunks_buf = create_buffer(
            device,
            "lightgrid_chunks",
            std::mem::size_of::<ChunkEntry>() as u64,
            storage,
        );
        let layers_buf = create_buffer(
            device,
            "lightgrid_layers",
            std::mem::size_of::<LayerEntry>() as u64,
            storage,
        );
        let slots_buf = create_buffer(device, "lightgrid_slots", BYTES_PER_VEC4, storage);
        let requests = create_buffer(device, "lightgrid_requests", BYTES_PER_VEC4, storage);
        let results = create_buffer(
            device,
            "lightgrid_results",
            BYTES_PER_VEC4,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let uniforms = per_slot(|_| {
            create_buffer(
                device,
                "lightgrid_uniform",
                std::mem::size_of::<GridUniform>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            )
        });
        let compute_bgs = per_slot(|ring| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lightgrid_sample_bg"),
                layout: &sample_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: uniforms[ring].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: chunks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: layers_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: probes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: constants.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: slots_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: requests.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: results.as_entire_binding(),
                    },
                ],
            })
        });
        let result_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lightgrid_result_bg"),
            layout: &result_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: results.as_entire_binding(),
            }],
        });

        Self {
            device: device.clone(),
            enabled: false,
            sample_bgl,
            result_bgl,
            nodes,
            probes,
            constants,
            chunks_buf,
            layers_buf,
            slots_buf,
            requests,
            results,
            uniforms,
            compute_bgs,
            result_bg,
            pipelines,
            grown: false,
            config: LightGridConfig {
                chunk_size: 64.0,
                probe_spacing: 8.0,
                probes_per_axis: 8,
            },
            chunk_metas: HashMap::new(),
            node_pool: RangePool::new(MAX_NODES),
            probe_pool: RangePool::new(MAX_PROBES),
            constant_pool: RangePool::new(MAX_CONSTANTS),
            chunk_table_dirty: false,
            slots: Vec::new(),
            slot_index: HashMap::new(),
            persist_pos: vec![[0.0; 4]; PERSIST_CAP as usize],
            persist_free: Vec::new(),
            persist_high_water: 0,
            pending_upload: Vec::new(),
            pending_sample: Vec::new(),
            trans_pos: Vec::new(),
            trans_dedup: HashMap::new(),
            trans_count: 0,
            clear_results: false,
        }
    }

    /// Replace the dummy buffers with full-capacity storage, once. Called on
    /// the first export that carries data; an idle grid never reaches here, so
    /// it holds only the one-element dummies.
    fn grow(&mut self) {
        if self.grown {
            return;
        }
        let device = self.device.clone();
        let storage = wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST;
        self.nodes = create_buffer(
            &device,
            "lightgrid_nodes",
            MAX_NODES as u64 * NODE_BYTES,
            storage,
        );
        self.probes = create_buffer(
            &device,
            "lightgrid_probes",
            MAX_PROBES as u64 * BYTES_PER_VEC4,
            storage,
        );
        self.constants = create_buffer(
            &device,
            "lightgrid_constants",
            MAX_CONSTANTS as u64 * BYTES_PER_VEC4,
            storage,
        );
        self.chunks_buf = create_buffer(
            &device,
            "lightgrid_chunks",
            MAX_CHUNKS as u64 * std::mem::size_of::<ChunkEntry>() as u64,
            storage,
        );
        self.layers_buf = create_buffer(
            &device,
            "lightgrid_layers",
            MAX_LAYERS as u64 * std::mem::size_of::<LayerEntry>() as u64,
            storage,
        );
        self.slots_buf = create_buffer(
            &device,
            "lightgrid_slots",
            MAX_SLOTS as u64 * BYTES_PER_VEC4,
            storage,
        );
        self.requests = create_buffer(
            &device,
            "lightgrid_requests",
            REQUEST_CAP as u64 * BYTES_PER_VEC4,
            storage,
        );
        self.results = create_buffer(
            &device,
            "lightgrid_results",
            REQUEST_CAP as u64 * BYTES_PER_VEC4,
            storage | wgpu::BufferUsages::COPY_SRC,
        );
        let compute_bgs = per_slot(|ring| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("lightgrid_sample_bg"),
                layout: &self.sample_bgl,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: self.uniforms[ring].as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: self.chunks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: self.layers_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: self.nodes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: self.probes.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: self.constants.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: self.slots_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: self.requests.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: self.results.as_entire_binding(),
                    },
                ],
            })
        });
        self.compute_bgs = compute_bgs;
        self.result_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("lightgrid_result_bg"),
            layout: &self.result_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: self.results.as_entire_binding(),
            }],
        });
        self.grown = true;
    }

    /// `r_lightgrid`: false disables all submission and dispatches.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Enabled and holding at least one chunk: consumers may bind results
    /// (an in-grid position then reads a valid sample).
    pub fn active(&self) -> bool {
        self.enabled && !self.chunk_metas.is_empty()
    }

    /// Apply a client export and the `r_lightgrid` gate. Returns
    /// [`Self::active`].
    pub fn sync(
        &mut self,
        queue: &wgpu::Queue,
        export: Option<&LightGridGpuExport>,
        enabled: bool,
    ) -> bool {
        let was_enabled = self.enabled;
        self.enabled = enabled;
        if !enabled && was_enabled {
            self.clear_results = true;
        }
        if let Some(export) = export {
            self.apply(queue, export);
        }
        self.active()
    }

    /// One trilinear request at an absolute world position. Identity-deduped
    /// within the frame, so a repeated position shares an index. `None` when
    /// the grid is disabled or the per-frame capacity is full.
    pub fn submit(&mut self, pos: [f32; 3]) -> Option<u32> {
        if !self.enabled {
            return None;
        }
        let key = [pos[0].to_bits(), pos[1].to_bits(), pos[2].to_bits()];
        if let Some(&index) = self.trans_dedup.get(&key) {
            return Some(index);
        }
        if self.trans_count >= TRANS_CAP {
            return None;
        }
        let index = PERSIST_CAP + self.trans_count;
        self.trans_count += 1;
        self.trans_pos.push([pos[0], pos[1], pos[2], 1.0]);
        self.trans_dedup.insert(key, index);
        Some(index)
    }

    /// Allocate a persistent result slot at `pos`, sampled once on reserve and
    /// then frozen (like the client's spawn bake) until re-reserved. `None`
    /// when the grid is disabled or the persistent capacity is full.
    pub fn reserve(&mut self, pos: [f32; 3]) -> Option<u32> {
        if !self.enabled {
            return None;
        }
        let index = if let Some(index) = self.persist_free.pop() {
            index
        } else if self.persist_high_water < PERSIST_CAP {
            let index = self.persist_high_water;
            self.persist_high_water += 1;
            index
        } else {
            return None;
        };
        self.persist_pos[index as usize] = [pos[0], pos[1], pos[2], 1.0];
        self.pending_upload.push(index);
        self.pending_sample.push(index);
        Some(index)
    }

    /// Free a persistent slot from [`Self::reserve`]; its frozen result is
    /// ignored until the index is re-reserved.
    pub fn release(&mut self, index: u32) {
        if index >= PERSIST_CAP {
            return;
        }
        self.persist_pos[index as usize][3] = 0.0;
        self.pending_upload.push(index);
        self.persist_free.push(index);
    }

    /// Result storage buffer (`vec4(rgb, valid)` per request index).
    pub fn result_buffer(&self) -> &wgpu::Buffer {
        &self.results
    }

    /// Consumer bind group for the result buffer (binding 0, read-only storage).
    pub fn result_bind_group(&self) -> &wgpu::BindGroup {
        &self.result_bg
    }

    /// Layout of [`Self::result_bind_group`].
    pub fn result_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.result_bgl
    }

    /// Upload pending requests and dispatch the sampling pass. No-op (beyond
    /// clearing a populated result buffer) while disabled, empty, or without
    /// live requests. `ring` is the frame ring slot of the encoder.
    pub fn encode(&mut self, queue: &wgpu::Queue, encoder: &mut wgpu::CommandEncoder, ring: usize) {
        if !self.grown {
            // No storage yet: nothing can be sampled. Drop the frame's
            // requests without touching the dummy buffers.
            self.finish_pass();
            return;
        }
        if self.clear_results {
            encoder.clear_buffer(&self.results, 0, None);
            self.clear_results = false;
        }
        self.upload_pending_requests(queue);
        // Only run when something is live this frame: a request to (re)sample.
        // A frame with no live slot leaves every frozen result untouched.
        let live = self.trans_count > 0 || !self.pending_sample.is_empty();
        if !self.enabled || self.chunk_metas.is_empty() || !live {
            self.finish_pass();
            return;
        }
        // The dispatch covers every index up to the high-water mark; inactive
        // slots are skipped in the shader via their `w` flag.
        let request_count = self
            .persist_high_water
            .max(PERSIST_CAP + self.trans_count);
        let uniform = GridUniform {
            chunk_size: self.config.chunk_size,
            probe_spacing: self.config.probe_spacing,
            probes_per_axis: self.config.probes_per_axis,
            chunk_count: self.chunk_metas.len() as u32,
            request_count,
            ..Default::default()
        };
        queue.write_buffer(&self.uniforms[ring], 0, bytemuck::bytes_of(&uniform));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("lightgrid_sample"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipelines.pipeline);
        pass.set_bind_group(0, &self.compute_bgs[ring], &[]);
        pass.dispatch_workgroups(request_count.div_ceil(64), 1, 1);
        drop(pass);
        self.finish_pass();
    }

    /// Clear the per-frame transient requests. A persistent slot sampled this
    /// frame is frozen: its `w` flag drops to 0 (uploaded next frame) so later
    /// dispatches leave its result untouched.
    fn finish_pass(&mut self) {
        self.trans_count = 0;
        self.trans_pos.clear();
        self.trans_dedup.clear();
        let sampled = std::mem::take(&mut self.pending_sample);
        for index in sampled {
            self.persist_pos[index as usize][3] = 0.0;
            self.pending_upload.push(index);
        }
    }

    fn apply(&mut self, queue: &wgpu::Queue, export: &LightGridGpuExport) {
        // Allocate the real storage the first time the export carries probes
        // or a registered slot; an idle/empty grid never reaches here.
        if !export.chunks.is_empty() || !export.slots.is_empty() {
            self.grow();
        }
        if export.full_reset {
            self.chunk_metas.clear();
            self.node_pool.reset();
            self.probe_pool.reset();
            self.constant_pool.reset();
            self.slot_index.clear();
            self.slots.clear();
            self.chunk_table_dirty = true;
            self.clear_results = true;
        }
        self.config = export.config;
        // The slot palette must exist before any chunk layer maps onto it; on
        // the first sync it is built even when no slot changed, so slot 0
        // (white) is never read from the zeroed buffer.
        if export.slots_changed || export.full_reset || self.slot_index.is_empty() {
            self.rebuild_slots(queue, export);
        }
        for coord in &export.removed {
            if let Some(meta) = self.chunk_metas.remove(coord) {
                self.free_chunk(&meta);
                self.chunk_table_dirty = true;
            }
        }
        for chunk in &export.chunks {
            if let Some(old) = self.chunk_metas.remove(&chunk.coord) {
                self.free_chunk(&old);
                self.chunk_table_dirty = true;
            }
            if self.apply_chunk(queue, chunk) {
                self.chunk_table_dirty = true;
            }
        }
        if self.chunk_table_dirty {
            self.upload_chunk_table(queue);
            self.chunk_table_dirty = false;
        }
    }

    fn rebuild_slots(&mut self, queue: &wgpu::Queue, export: &LightGridGpuExport) {
        self.slot_index.clear();
        self.slots.clear();
        // Index 0 is the reserved white slot 0.
        self.slot_index.insert(0, 0);
        self.slots.push([1.0, 1.0, 1.0, 0.0]);
        let mut list: Vec<(u32, [f32; 3])> = export.slots.clone();
        list.sort_by_key(|(slot, _)| *slot);
        for (slot, rgb) in list {
            if self.slots.len() as u32 >= MAX_SLOTS {
                log::warn!(
                    "[lightgrid] slot table full ({MAX_SLOTS}); slot {slot} dropped from the GPU grid"
                );
                break;
            }
            let index = self.slots.len() as u32;
            self.slot_index.insert(slot, index);
            self.slots.push([rgb[0], rgb[1], rgb[2], 0.0]);
        }
        queue.write_buffer(&self.slots_buf, 0, bytemuck::cast_slice(&self.slots));
        crate::render_profile::note_upload(self.slots.len() as u64 * BYTES_PER_VEC4);
    }

    fn apply_chunk(&mut self, queue: &wgpu::Queue, chunk: &LightGridGpuChunk) -> bool {
        if self.chunk_metas.len() as u32 >= MAX_CHUNKS {
            log::warn!("[lightgrid] chunk table full ({MAX_CHUNKS}); chunk dropped");
            return false;
        }
        let node_total: u32 = chunk.layers.iter().map(|l| l.nodes.len() as u32).sum();
        let probe_total: u32 = chunk.layers.iter().map(|l| l.probes.len() as u32).sum();
        let constant_total: u32 = chunk.layers.iter().map(|l| l.constants.len() as u32).sum();
        let Some(node_base) = self.node_pool.alloc(node_total) else {
            log::warn!("[lightgrid] node pool full; chunk {:?} dropped", chunk.coord);
            return false;
        };
        let Some(probe_base) = self.probe_pool.alloc(probe_total) else {
            self.node_pool.free(node_base, node_total);
            log::warn!("[lightgrid] probe pool full; chunk {:?} dropped", chunk.coord);
            return false;
        };
        let Some(constant_base) = self.constant_pool.alloc(constant_total) else {
            self.node_pool.free(node_base, node_total);
            self.probe_pool.free(probe_base, probe_total);
            log::warn!(
                "[lightgrid] constant pool full; chunk {:?} dropped",
                chunk.coord
            );
            return false;
        };

        let mut node_off = node_base;
        let mut probe_off = probe_base;
        let mut constant_off = constant_base;
        let mut metas = Vec::with_capacity(chunk.layers.len());
        for layer in &chunk.layers {
            let node_len = layer.nodes.len() as u32;
            if node_len > 0 {
                queue.write_buffer(
                    &self.nodes,
                    node_off as u64 * NODE_BYTES,
                    bytemuck::cast_slice(&layer.nodes),
                );
                crate::render_profile::note_upload(node_len as u64 * NODE_BYTES);
            }
            let padded = |colors: &[[f32; 3]]| -> Vec<[f32; 4]> {
                colors
                    .iter()
                    .map(|c| [c[0], c[1], c[2], 0.0])
                    .collect()
            };
            let probe_len = layer.probes.len() as u32;
            if probe_len > 0 {
                queue.write_buffer(
                    &self.probes,
                    probe_off as u64 * BYTES_PER_VEC4,
                    bytemuck::cast_slice(&padded(&layer.probes)),
                );
                crate::render_profile::note_upload(probe_len as u64 * BYTES_PER_VEC4);
            }
            let constant_len = layer.constants.len() as u32;
            if constant_len > 0 {
                queue.write_buffer(
                    &self.constants,
                    constant_off as u64 * BYTES_PER_VEC4,
                    bytemuck::cast_slice(&padded(&layer.constants)),
                );
                crate::render_profile::note_upload(constant_len as u64 * BYTES_PER_VEC4);
            }
            metas.push(LayerMeta {
                slot: self.slot_index.get(&layer.slot).copied().unwrap_or(0),
                root: layer.root,
                node_offset: node_off,
                node_len,
                probe_offset: probe_off,
                probe_len,
                constant_offset: constant_off,
                constant_len,
            });
            node_off += node_len;
            probe_off += probe_len;
            constant_off += constant_len;
        }
        self.chunk_metas
            .insert(chunk.coord, ChunkMeta { layers: metas });
        true
    }

    fn free_chunk(&mut self, meta: &ChunkMeta) {
        for layer in &meta.layers {
            self.node_pool.free(layer.node_offset, layer.node_len);
            self.probe_pool.free(layer.probe_offset, layer.probe_len);
            self.constant_pool
                .free(layer.constant_offset, layer.constant_len);
        }
    }

    fn upload_chunk_table(&mut self, queue: &wgpu::Queue) {
        let mut coords: Vec<LightGridChunkCoord> = self.chunk_metas.keys().copied().collect();
        coords.sort_by_key(|c| (c.x, c.y, c.z));
        let mut chunks = Vec::with_capacity(coords.len());
        let mut layers: Vec<LayerEntry> = Vec::new();
        for coord in coords {
            let meta = &self.chunk_metas[&coord];
            let layer_start = layers.len() as u32;
            for layer in &meta.layers {
                layers.push(LayerEntry {
                    slot: layer.slot,
                    root: layer.root,
                    node_offset: layer.node_offset,
                    probe_offset: layer.probe_offset,
                    constant_offset: layer.constant_offset,
                });
            }
            chunks.push(ChunkEntry {
                coord: [coord.x, coord.y, coord.z],
                layer_start,
                layer_count: meta.layers.len() as u32,
            });
        }
        if !chunks.is_empty() {
            queue.write_buffer(&self.chunks_buf, 0, bytemuck::cast_slice(&chunks));
            crate::render_profile::note_upload(std::mem::size_of_val(chunks.as_slice()) as u64);
        }
        if !layers.is_empty() {
            queue.write_buffer(&self.layers_buf, 0, bytemuck::cast_slice(&layers));
            crate::render_profile::note_upload(std::mem::size_of_val(layers.as_slice()) as u64);
        }
    }

    fn upload_pending_requests(&mut self, queue: &wgpu::Queue) {
        if !self.pending_upload.is_empty() {
            self.pending_upload.sort_unstable();
            self.pending_upload.dedup();
            let mut start = self.pending_upload[0] as usize;
            let mut end = start + 1;
            for &index in &self.pending_upload[1..] {
                let slot = index as usize;
                if slot == end {
                    end += 1;
                } else {
                    self.write_persist_run(queue, start, end);
                    start = slot;
                    end = slot + 1;
                }
            }
            self.write_persist_run(queue, start, end);
            self.pending_upload.clear();
        }
        if self.trans_count > 0 {
            queue.write_buffer(
                &self.requests,
                PERSIST_CAP as u64 * BYTES_PER_VEC4,
                bytemuck::cast_slice(&self.trans_pos),
            );
        }
    }

    fn write_persist_run(&self, queue: &wgpu::Queue, start: usize, end: usize) {
        queue.write_buffer(
            &self.requests,
            start as u64 * BYTES_PER_VEC4,
            bytemuck::cast_slice(&self.persist_pos[start..end]),
        );
    }
}

fn storage_entry(binding: u32, read_only: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn create_buffer(
    device: &wgpu::Device,
    label: &str,
    size: u64,
    usage: wgpu::BufferUsages,
) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage,
        mapped_at_creation: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The embedded compute shader must parse and validate (the GPU parity
    /// test exercises it end to end; this catches WGSL typos without a device).
    #[test]
    fn sample_shader_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(LIGHTGRID_SAMPLE_WGSL)
            .unwrap_or_else(|e| panic!("lightgrid_sample.wgsl parse: {e:?}"));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("lightgrid_sample.wgsl validate: {e:?}"));
    }

    #[test]
    fn range_pool_coalesces_adjacent_free_ranges() {
        let mut pool = RangePool::new(64);
        let a = pool.alloc(10).unwrap();
        let b = pool.alloc(10).unwrap();
        let c = pool.alloc(10).unwrap();
        assert_eq!((a, b, c), (0, 10, 20));
        pool.free(b, 10);
        pool.free(c, 10);
        // b + c coalesced into one 20-element hole, reused in place.
        assert_eq!(pool.alloc(20).unwrap(), 10);
        assert_eq!(pool.next, 30);
    }

    #[test]
    fn range_pool_mixed_sizes_do_not_grow_without_bound() {
        let mut pool = RangePool::new(100);
        pool.alloc(50).unwrap();
        for _ in 0..100 {
            let x = pool.alloc(10).unwrap();
            let y = pool.alloc(10).unwrap();
            pool.free(x, 10);
            pool.free(y, 10);
        }
        // The recurring 20-element hole is reused every iteration.
        assert!(pool.next <= 70, "next grew to {}", pool.next);
    }
}
