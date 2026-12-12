//! Transparent stream ordering: back-to-front command positions per camera.
//!
//! One strategy (`r_transparent_sort`, selected in exactly one place —
//! [`TransparentSort::set_mode`]) assigns every transparent persistent geo
//! its command position inside its group's run of the camera's arena, and
//! lands the per-geo table in the slot's positions buffer (`u32` per geo,
//! one per (camera, ring) slot — the cull reads it at binding 8 for the
//! transparent stream). Back-to-front order applies within each
//! `(shader, buffer, family)` group. If that group spans texture pages, the
//! CPU makes one indirect batch for each consecutive run of the same page
//! in depth order, rather than sorting the pages independently.
//!
//! The depth key is the view-space distance of the slot's world AABB centre
//! ([`depth_bits`]), farthest first; ties keep arena order (the geo index
//! breaks them deterministically on both strategies).
//!
//! - [`CpuDepthSort`] (default) sorts the CPU mirror's items on the CPU and
//!   uploads the table with one `write_buffer`.
//! - [`GpuBitonicSort`] encodes compute passes before the cull dispatch:
//!   key build over `u64 = group | ~depth16 | geo` (WGSL carries the key as
//!   the `vec2<u32>` pair), a bitonic network over the power-of-two padded
//!   transparent run, then a scatter writing `positions[geo] = sorted index`.
//!   The group rank rides in the key's top bits, so one global network keeps
//!   the groups contiguous in sorted order — the plan lays the groups out in
//!   the same order, which makes the sorted index directly the command
//!   position. The CPU strategy handles split pages in either mode because
//!   the draw loop needs their bind order before submission.
//!
//! `ForwardPass::TransparentSort` runs this pass per camera, before
//! `CullCompute`; a camera with an empty transparent run skips it entirely.

use std::cmp::Reverse;
use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::gpu_scene::{GpuScene, SceneSlot, SCENE_FLAG_TRANSPARENT};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::PassDecl;
use crate::renderer::feature::RenderFeature;
use crate::renderer::features::gpu_cull::{
    ring_index, CommandGroup, CommandGroups, INDIRECT_CMD_SIZE, MAX_CAMERAS, STREAM_TRANSPARENT,
};
use crate::renderer::{Renderer, FRAME_RING_SLOTS};

/// `internal://shaders/gpu_scene/transparent_sort.wgsl`, embedded for the
/// pipelines and the parse test.
pub(crate) const TRANSPARENT_SORT_WGSL: &str = include_str!(
    "../../../../engine-resource/assets/internal/shaders/gpu_scene/transparent_sort.wgsl"
);

/// Invocations per sort workgroup; one invocation per geo / key slot.
const SORT_WORKGROUP_SIZE: u32 = 64;

/// Largest transparent run the GPU strategy sorts; beyond it (and past
/// [`MAX_SORT_GROUPS`]) the GPU strategy falls back to the plan's order —
/// the CPU strategy has no such cap.
const MAX_SORT_RUN: u32 = 1 << 16;
/// Largest transparent group rank the sort key can hold; `0xFFFF` is the pad
/// group and must stay unreachable.
const MAX_SORT_GROUPS: u32 = 0xFFFE;
/// Key-scratch capacity the strategy starts with (`u64` keys), doubling on
/// growth.
const MIN_SORT_COMMANDS: u32 = 1024;
/// Largest bitonic network depth (`log2(MAX_SORT_RUN)`) → pass count
/// `m * (m + 1) / 2`.
const MAX_SORT_PASSES: usize = 16 * 17 / 2;

/// One transparent persistent geo to order. Dispatched-gathered from the CPU
/// mirror and the frame's plan; strategies permute them and write the
/// per-geo positions.
#[derive(Clone, Copy, Debug)]
pub struct TransparentItem {
    /// Persistent geo index (`scene_geo[i]`, the cull's walk index).
    pub geo: u32,
    /// Scene slot the geo draws (`first_instance`); its meta row holds the
    /// bounds the depth key is measured on.
    pub slot: SceneSlot,
    /// Index into the transparent run's groups (`SortArgs::groups`).
    pub group: u32,
    /// Run-relative command position the plan assigned (arena order) — the
    /// fallback order and the stable-sort tie input.
    pub position: u32,
    /// [`depth_bits`] of the slot's bounds centre; filled by the CPU
    /// strategy (the GPU build recomputes it on the GPU).
    pub depth: u32,
}

/// The depth key: view-space distance of the slot's world AABB centre as
/// IEEE bits (non-negative f32 bits order like the distance). The WGSL
/// build quantizes the same bits to their top 16.
fn depth_bits(bounds_min: [f32; 3], bounds_max: [f32; 3], camera_pos: [f32; 3]) -> u32 {
    let center = (glam::Vec3::from_array(bounds_min) + glam::Vec3::from_array(bounds_max)) * 0.5;
    center
        .distance(glam::Vec3::from_array(camera_pos))
        .to_bits()
}

/// The WGSL `sort_key` packing as a `u64`: transparent group rank (bits
/// 48..64) | inverted distance quantum (32..48) | geo (0..32). Ascending key
/// order = group order, then farthest-first distance, then arena order —
/// exactly what the CPU strategy's comparator produces. Test-side reference
/// of the packing `gpu_scene/transparent_sort.wgsl` implements.
#[cfg(test)]
fn sort_key(group: u32, depth_bits: u32, geo: u32) -> u64 {
    debug_assert!(group < MAX_SORT_GROUPS);
    let inv16 = u64::from((!depth_bits) >> 16);
    (u64::from(group) << 48) | (inv16 << 32) | u64::from(geo)
}

/// The bitonic network's `(k, j_mask)` dispatch sequence over a power-of-two
/// `padded` run (ascending overall): stage `k = 2, 4, …, padded`, sub-stages
/// `j = k/2 … 1`. Shared by the GPU encoder and the CPU reference test.
fn bitonic_passes(padded: u32) -> Vec<(u32, u32)> {
    let mut passes = Vec::new();
    let Some(stages) = padded.checked_ilog2() else {
        return passes;
    };
    for stage in 1..=stages {
        let k = 1u32 << stage;
        let mut j = k >> 1;
        while j > 0 {
            passes.push((k, j));
            j >>= 1;
        }
    }
    passes
}

/// Inputs of one sort: one camera's transparent run for one (camera, ring)
/// slot. `items` arrives dispatcher-gathered in arena order; a strategy
/// permutes it and lands the per-geo positions in `positions`. Constructed
/// by [`TransparentSort::run`].
pub struct SortArgs<'a> {
    /// One entry per transparent persistent geo.
    pub items: &'a mut [TransparentItem],
    /// CPU mirror (`entry(slot).meta.bounds_*` depths).
    pub scene: &'a GpuScene,
    /// Camera the depth is measured from.
    pub camera_pos: [f32; 3],
    /// Transparent groups in plan order; item group `g` is `groups[g]`.
    pub groups: &'a [CommandGroup],
    /// First command index of the run (`CommandGroups::run_base`).
    pub run_base: u32,
    /// Persistent geo count (the positions table's length).
    pub geo_count: u32,
    /// Flat (camera, ring) slot owning `positions`.
    pub ring_slot: usize,
    /// Version of the slot's buffers (positions buffer recreation).
    pub arena_generation: u64,
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub encoder: &'a mut wgpu::CommandEncoder,
    /// Per-geo positions buffer of the slot: `positions[geo]` = the geo's
    /// command position inside the transparent run.
    pub positions: &'a wgpu::Buffer,
}

/// A transparent sort strategy: assign one (camera, ring) slot's transparent
/// geos their command positions, back-to-front, inside their logical groups.
pub trait TransparentSortStrategy: Send {
    fn sort(&mut self, args: &mut SortArgs<'_>);
}

/// The default strategy: sort the CPU mirror's items on the CPU, upload the
/// positions with one `write_buffer`.
#[derive(Default)]
pub struct CpuDepthSort {
    /// Positions table scratch (`geo_count` entries).
    table: Vec<u32>,
    /// Draw groups in depth order, needed only when a logical group spans pages.
    page_runs: Vec<CommandGroup>,
}

impl CpuDepthSort {
    /// Sort back-to-front per logical group (ties by arena order), then
    /// build the positions table and, if needed, its page-aligned draw runs.
    fn order(
        &mut self,
        items: &mut [TransparentItem],
        scene: &GpuScene,
        camera_pos: [f32; 3],
        groups: &[CommandGroup],
        run_base: u32,
        geo_count: u32,
    ) -> &[u32] {
        for item in items.iter_mut() {
            let meta = &scene.entry(item.slot).meta;
            item.depth = depth_bits(meta.bounds_min, meta.bounds_max, camera_pos);
        }
        items.sort_unstable_by_key(|item| {
            (
                logical_group(&groups[item.group as usize]),
                Reverse(item.depth),
                item.geo,
            )
        });
        self.table.clear();
        self.table.resize(geo_count as usize, 0);
        for (pos, item) in items.iter().enumerate() {
            self.table[item.geo as usize] = pos as u32;
        }

        self.page_runs.clear();
        if has_split_pages(groups) {
            let mut previous_group = None;
            for (pos, item) in items.iter().enumerate() {
                if previous_group != Some(item.group) {
                    let cmd_offset = run_base + pos as u32;
                    self.page_runs.push(CommandGroup {
                        cmd_offset,
                        cmd_count: 0,
                        index_count: 0,
                        byte_offset: u64::from(cmd_offset) * INDIRECT_CMD_SIZE,
                        ..groups[item.group as usize]
                    });
                    previous_group = Some(item.group);
                }
                let run = self.page_runs.last_mut().expect("first item starts a run");
                run.cmd_count += 1;
                run.index_count +=
                    u64::from(scene.persistent_geos()[item.geo as usize].gpu.index_count);
            }
        }
        &self.table
    }
}

fn logical_group(group: &CommandGroup) -> (u32, u32, u32) {
    (group.shader, group.buffer_id, group.family)
}

fn has_split_pages(groups: &[CommandGroup]) -> bool {
    groups
        .windows(2)
        .any(|pair| logical_group(&pair[0]) == logical_group(&pair[1]))
}

impl TransparentSortStrategy for CpuDepthSort {
    fn sort(&mut self, args: &mut SortArgs<'_>) {
        let table = self.order(
            args.items,
            args.scene,
            args.camera_pos,
            args.groups,
            args.run_base,
            args.geo_count,
        );
        args.queue
            .write_buffer(args.positions, 0, bytemuck::cast_slice(table));
    }
}

/// Uniform of the sort shader, one dynamic-offset entry per dispatch (build,
/// every bitonic pass, scatter). Mirrors `SortParams` in
/// `gpu_scene/transparent_sort.wgsl` (48 bytes, uniform-aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
struct SortParams {
    camera_pos: [f32; 3],
    geo_count: u32,
    run_len: u32,
    padded: u32,
    /// Bitonic network step (`k`, `j_mask`); unused elsewhere.
    k: u32,
    j_mask: u32,
    /// The WGSL struct rounds to the uniform alignment of 16; carry the same
    /// 48-byte footprint here.
    _pad: [u32; 4],
}

const _: () = assert!(std::mem::size_of::<SortParams>() == 48);

/// The three sort pipelines over [`TRANSPARENT_SORT_WGSL`]; one bind group
/// layout per pipeline (each binds only its entry point's bindings).
struct SortPipelines {
    build: wgpu::ComputePipeline,
    bitonic: wgpu::ComputePipeline,
    scatter: wgpu::ComputePipeline,
    build_layout: wgpu::BindGroupLayout,
    bitonic_layout: wgpu::BindGroupLayout,
    scatter_layout: wgpu::BindGroupLayout,
}

impl SortPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_scene_transparent_sort"),
            source: wgpu::ShaderSource::Wgsl(TRANSPARENT_SORT_WGSL.into()),
        });
        let storage = |binding: u32, read_only: bool| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only },
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        // The module declares `positions` / `keys` read_write (the scatter
        // writes them); read-only consumers bind them read_write too.
        let positions = storage(2, false);
        let keys = storage(3, false);
        let uniform = wgpu::BindGroupLayoutEntry {
            binding: 4,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: Some(
                    wgpu::BufferSize::new(std::mem::size_of::<SortParams>() as u64)
                        .expect("non-zero binding size"),
                ),
            },
            count: None,
        };
        let build_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_sort_build_layout"),
            entries: &[storage(0, true), storage(1, true), positions, keys, uniform],
        });
        let bitonic_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_sort_bitonic_layout"),
            entries: &[keys, uniform],
        });
        let scatter_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_sort_scatter_layout"),
            entries: &[positions, keys, uniform],
        });
        let pipeline = |entry_point: &'static str,
                        layout: &wgpu::BindGroupLayout,
                        label: &'static str,
                        layout_label: &'static str| {
            let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(layout_label),
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(&pipeline_layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let build = pipeline(
            "build",
            &build_layout,
            "gpu_scene_sort_build",
            "gpu_scene_sort_build_pipe_layout",
        );
        let bitonic = pipeline(
            "bitonic_pass",
            &bitonic_layout,
            "gpu_scene_sort_bitonic",
            "gpu_scene_sort_bitonic_pipe_layout",
        );
        let scatter = pipeline(
            "scatter",
            &scatter_layout,
            "gpu_scene_sort_scatter",
            "gpu_scene_sort_scatter_pipe_layout",
        );
        Self {
            build,
            bitonic,
            scatter,
            build_layout,
            bitonic_layout,
            scatter_layout,
        }
    }
}

/// The GPU strategy: key build → bitonic network → scatter, before the cull
/// dispatch of the same (camera, ring) slot. Key scratch is one buffer (the
/// encoder is in-order, so every camera's passes reuse it); the params
/// uniforms are ringed like every per-frame-written buffer.
pub struct GpuBitonicSort {
    pipelines: SortPipelines,
    /// `u64` keys as `vec2<u32>` pairs, `keys_capacity` entries.
    keys: wgpu::Buffer,
    keys_capacity: u32,
    /// Bumped on key-scratch recreation; part of the bind group cache keys.
    keys_generation: u64,
    /// Dynamic-offset alignment of the params buffers.
    params_align: u32,
    /// One params buffer per (camera, ring) slot: build entry at offset 0,
    /// bitonic pass `i` at `(i + 1) * params_align`.
    params: Vec<wgpu::Buffer>,
    params_scratch: Vec<u8>,
    /// `(slot, scene generation, arena generation, keys generation)`.
    build_bgs: HashMap<(usize, u64, u64, u64), wgpu::BindGroup>,
    /// `(slot, keys generation)`.
    bitonic_bgs: HashMap<(usize, u64), wgpu::BindGroup>,
    /// `(slot, arena generation, keys generation)`.
    scatter_bgs: HashMap<(usize, u64, u64), wgpu::BindGroup>,
    /// Positions table scratch (`geo_count` entries).
    table: Vec<u32>,
}

impl GpuBitonicSort {
    fn new(device: &wgpu::Device) -> Self {
        // Dynamic offsets address whole params entries: keep the stride a
        // power of two at least one struct wide.
        let params_align = device
            .limits()
            .min_uniform_buffer_offset_alignment
            .max(std::mem::size_of::<SortParams>() as u32)
            .next_power_of_two();
        let entries = (MAX_SORT_PASSES + 1) as u64;
        let params = (0..MAX_CAMERAS * FRAME_RING_SLOTS)
            .map(|_| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("gpu_scene_sort_params"),
                    size: entries * u64::from(params_align),
                    usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            })
            .collect();
        Self {
            pipelines: SortPipelines::new(device),
            keys: Self::create_keys(device, MIN_SORT_COMMANDS),
            keys_capacity: MIN_SORT_COMMANDS,
            keys_generation: 1,
            params_align,
            params,
            params_scratch: Vec::new(),
            build_bgs: HashMap::new(),
            bitonic_bgs: HashMap::new(),
            scatter_bgs: HashMap::new(),
            table: Vec::new(),
        }
    }

    fn create_keys(device: &wgpu::Device, commands: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_scene_sort_keys"),
            size: u64::from(commands) * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        })
    }

    /// Recreate a key scratch that no longer fits, dropping the bind groups
    /// that held the old buffer.
    fn ensure_keys(&mut self, device: &wgpu::Device, padded: u32) {
        if self.keys_capacity >= padded {
            return;
        }
        let commands = padded.max(MIN_SORT_COMMANDS).next_power_of_two();
        self.keys = Self::create_keys(device, commands);
        self.keys_capacity = commands;
        self.keys_generation += 1;
        self.build_bgs.clear();
        self.bitonic_bgs.clear();
        self.scatter_bgs.clear();
    }

    /// One params buffer per frame: the build entry, then one entry per
    /// bitonic pass. One `write_buffer` for the whole span.
    fn write_params(
        &mut self,
        queue: &wgpu::Queue,
        ring_slot: usize,
        camera_pos: [f32; 3],
        geo_count: u32,
        run_len: u32,
        padded: u32,
        passes: &[(u32, u32)],
    ) {
        let align = self.params_align as usize;
        let bytes = (passes.len() + 1) * align;
        self.params_scratch.clear();
        self.params_scratch.resize(bytes, 0);
        let mut write = |index: usize, params: SortParams| {
            let offset = index * align;
            self.params_scratch[offset..offset + std::mem::size_of::<SortParams>()]
                .copy_from_slice(bytemuck::bytes_of(&params));
        };
        write(
            0,
            SortParams {
                camera_pos,
                geo_count,
                run_len,
                padded,
                k: 0,
                j_mask: 0,
                _pad: [0; 4],
            },
        );
        for (index, &(k, j_mask)) in passes.iter().enumerate() {
            write(
                index + 1,
                SortParams {
                    camera_pos,
                    geo_count,
                    run_len,
                    padded,
                    k,
                    j_mask,
                    _pad: [0; 4],
                },
            );
        }
        queue.write_buffer(&self.params[ring_slot], 0, &self.params_scratch);
    }

    fn build_bg(
        &mut self,
        device: &wgpu::Device,
        ring_slot: usize,
        scene_generation: u64,
        arena_generation: u64,
        scene: &GpuScene,
        positions: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let key = (
            ring_slot,
            scene_generation,
            arena_generation,
            self.keys_generation,
        );
        if let Some(bind_group) = self.build_bgs.get(&key) {
            return bind_group.clone();
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_sort_build_bg"),
            layout: &self.pipelines.build_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: scene.meta_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: scene.geo_buffer().as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.keys.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.params[ring_slot],
                        offset: 0,
                        size: Some(
                            wgpu::BufferSize::new(std::mem::size_of::<SortParams>() as u64)
                                .expect("non-zero binding size"),
                        ),
                    }),
                },
            ],
        });
        self.build_bgs.insert(key, bind_group.clone());
        bind_group
    }

    fn bitonic_bg(&mut self, device: &wgpu::Device, ring_slot: usize) -> wgpu::BindGroup {
        let key = (ring_slot, self.keys_generation);
        if let Some(bind_group) = self.bitonic_bgs.get(&key) {
            return bind_group.clone();
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_sort_bitonic_bg"),
            layout: &self.pipelines.bitonic_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.keys.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.params[ring_slot],
                        offset: 0,
                        size: Some(
                            wgpu::BufferSize::new(std::mem::size_of::<SortParams>() as u64)
                                .expect("non-zero binding size"),
                        ),
                    }),
                },
            ],
        });
        self.bitonic_bgs.insert(key, bind_group.clone());
        bind_group
    }

    fn scatter_bg(
        &mut self,
        device: &wgpu::Device,
        ring_slot: usize,
        arena_generation: u64,
        positions: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        let key = (ring_slot, arena_generation, self.keys_generation);
        if let Some(bind_group) = self.scatter_bgs.get(&key) {
            return bind_group.clone();
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_sort_scatter_bg"),
            layout: &self.pipelines.scatter_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: positions.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: self.keys.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &self.params[ring_slot],
                        offset: 0,
                        size: Some(
                            wgpu::BufferSize::new(std::mem::size_of::<SortParams>() as u64)
                                .expect("non-zero binding size"),
                        ),
                    }),
                },
            ],
        });
        self.scatter_bgs.insert(key, bind_group.clone());
        bind_group
    }
}

impl TransparentSortStrategy for GpuBitonicSort {
    fn sort(&mut self, args: &mut SortArgs<'_>) {
        let run_len = args.items.len() as u32;
        if run_len == 0 {
            return;
        }
        // Beyond the key packing's caps the GPU cannot order the run: keep
        // the plan's order instead (identical to the unsorted behaviour).
        if run_len > MAX_SORT_RUN || args.groups.len() as u32 >= MAX_SORT_GROUPS {
            self.write_plan_order(args);
            return;
        }
        let padded = run_len.next_power_of_two();

        // Prime the positions buffer with the group rank per geo: what the
        // key build reads. The scatter overwrites it with final positions.
        self.table.clear();
        self.table.resize(args.geo_count as usize, 0);
        for item in args.items.iter() {
            self.table[item.geo as usize] = item.group;
        }
        args.queue
            .write_buffer(args.positions, 0, bytemuck::cast_slice(&self.table));

        self.ensure_keys(args.device, padded);
        let passes = bitonic_passes(padded);
        self.write_params(
            args.queue,
            args.ring_slot,
            args.camera_pos,
            args.geo_count,
            run_len,
            padded,
            &passes,
        );
        let build_bg = self.build_bg(
            args.device,
            args.ring_slot,
            args.scene.generation(),
            args.arena_generation,
            args.scene,
            args.positions,
        );
        // The bitonic bind group shares the params buffer (dynamic offsets
        // address the pass entries); the scatter reuses the build entry's
        // params (it reads only `padded`).
        let bitonic_bg = self.bitonic_bg(args.device, args.ring_slot);
        let scatter_bg = self.scatter_bg(
            args.device,
            args.ring_slot,
            args.arena_generation,
            args.positions,
        );
        let align = self.params_align;
        {
            let mut pass = args
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("transparent_sort_build"),
                    ..Default::default()
                });
            pass.set_pipeline(&self.pipelines.build);
            // The params binding carries a dynamic offset; the build reads
            // entry 0.
            pass.set_bind_group(0, &build_bg, &[0]);
            // Geos and pads in one dispatch: every key slot of the padded
            // run is written (keys at `geo.cmd_index`, pads at `i >= run_len`).
            let dispatches = args.geo_count.max(padded).div_ceil(SORT_WORKGROUP_SIZE);
            pass.dispatch_workgroups(dispatches, 1, 1);
        }
        for (index, _) in passes.iter().enumerate() {
            let mut pass = args
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("transparent_sort_bitonic"),
                    ..Default::default()
                });
            pass.set_pipeline(&self.pipelines.bitonic);
            pass.set_bind_group(0, &bitonic_bg, &[(index + 1) as u32 * align]);
            pass.dispatch_workgroups(padded.div_ceil(SORT_WORKGROUP_SIZE), 1, 1);
        }
        {
            let mut pass = args
                .encoder
                .begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("transparent_sort_scatter"),
                    ..Default::default()
                });
            pass.set_pipeline(&self.pipelines.scatter);
            // The scatter reuses the build entry's params (it reads only
            // `padded`), so its dynamic offset addresses entry 0 too.
            pass.set_bind_group(0, &scatter_bg, &[0]);
            pass.dispatch_workgroups(padded.div_ceil(SORT_WORKGROUP_SIZE), 1, 1);
        }
    }
}

impl GpuBitonicSort {
    /// Keep the plan's order: one upload, no encode (cap fallback).
    fn write_plan_order(&mut self, args: &mut SortArgs<'_>) {
        self.table.clear();
        self.table.resize(args.geo_count as usize, 0);
        for item in args.items.iter() {
            self.table[item.geo as usize] = item.position;
        }
        args.queue
            .write_buffer(args.positions, 0, bytemuck::cast_slice(&self.table));
    }
}

/// `r_transparent_sort` values: `cpu` (default) or `gpu`; anything else is
/// the default. The one mapping the cvar string to a strategy kind.
fn normalize_mode(value: &str) -> &'static str {
    match value.trim() {
        "gpu" => "gpu",
        _ => "cpu",
    }
}

/// The dispatcher: owns the strategy ([`TransparentSortStrategy`]), the item
/// scratch and the CPU timings. `Renderer::pass_transparent_sort` feeds it
/// once per camera per frame, before the cull dispatch.
pub struct TransparentSort {
    device: wgpu::Device,
    /// Requested mode (`normalize_mode` of the cvar). GPU pipelines are lazy.
    mode: &'static str,
    gpu: Option<GpuBitonicSort>,
    cpu: CpuDepthSort,
    /// Gathered items of the current sort (arena order).
    items: Vec<TransparentItem>,
}

impl TransparentSort {
    pub fn new(device: &wgpu::Device) -> Self {
        Self {
            device: device.clone(),
            mode: normalize_mode("cpu"),
            gpu: None,
            cpu: CpuDepthSort::default(),
            items: Vec::new(),
        }
    }

    /// The one place `r_transparent_sort` selects a strategy.
    pub fn set_mode(&mut self, value: &str) {
        let mode = normalize_mode(value);
        if mode == self.mode {
            return;
        }
        self.mode = mode;
        self.gpu = None;
    }

    /// Active strategy name (mirror of the cvar, for `r_speeds`).
    pub fn mode(&self) -> &'static str {
        self.mode
    }

    /// Page runs for the current camera, or empty if it can draw the static plan.
    pub(super) fn page_runs(&self) -> &[CommandGroup] {
        &self.cpu.page_runs
    }

    /// Order the transparent run of one (camera, ring) slot. Returns
    /// `(cpu ms, geos sorted)`; the ms covers the gather and whichever
    /// strategy ran (CPU sort + upload encode, or the GPU passes' encode).
    pub fn run(
        &mut self,
        scene: &GpuScene,
        plan: &CommandGroups,
        camera_pos: [f32; 3],
        ring_slot: usize,
        arena_generation: u64,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        positions: &wgpu::Buffer,
        geo_count: u32,
    ) -> (f32, u32) {
        let start = std::time::Instant::now();
        let run = plan.run(STREAM_TRANSPARENT);
        let run_base = plan.run_base(STREAM_TRANSPARENT);
        gather_items(scene, plan, &mut self.items);
        let sorted = self.items.len() as u32;
        self.cpu.page_runs.clear();
        if sorted > 0 {
            // GPU positions alone cannot tell the CPU where to change bind pages.
            let strategy: &mut dyn TransparentSortStrategy =
                if self.mode == "gpu" && !has_split_pages(run) {
                    self.gpu
                        .get_or_insert_with(|| GpuBitonicSort::new(&self.device))
                } else {
                    &mut self.cpu
                };
            let mut args = SortArgs {
                items: &mut self.items,
                scene,
                camera_pos,
                groups: run,
                run_base,
                geo_count,
                ring_slot,
                arena_generation,
                device: &self.device,
                queue,
                encoder,
                positions,
            };
            strategy.sort(&mut args);
        }
        (start.elapsed().as_secs_f32() * 1000.0, sorted)
    }
}

/// The plan's transparent geos as items, in arena order: identity, group
/// rank (the group whose command range holds the geo's plan position) and
/// that position. Split out so tests gather without a GPU.
fn gather_items(scene: &GpuScene, plan: &CommandGroups, out: &mut Vec<TransparentItem>) {
    out.clear();
    let run = plan.run(STREAM_TRANSPARENT);
    if run.is_empty() {
        return;
    }
    let run_base = plan.run_base(STREAM_TRANSPARENT);
    for (gi, geo) in scene.persistent_geos().iter().enumerate() {
        // Unresolved or emptied rows hold no command (freed ranges are zeroed).
        if geo.gpu.index_count == 0 {
            continue;
        }
        let slot = geo.gpu.slot;
        if scene.entry(slot).meta.flags & SCENE_FLAG_TRANSPARENT == 0 {
            continue;
        }
        let position = plan.cmd_indices()[gi];
        // The run's groups tile it in order: the owning group is the last one
        // starting at or before `position`.
        let group = run.partition_point(|group| group.cmd_offset - run_base <= position) - 1;
        out.push(TransparentItem {
            geo: gi as u32,
            slot,
            group: group as u32,
            position,
            depth: 0,
        });
    }
}

impl Renderer {
    /// Frame-graph pass `transparent_sort`: order this camera's transparent
    /// run back-to-front (strategy per `r_transparent_sort`) before
    /// `cull_compute` reads the positions buffer. The GPU strategy encodes
    /// its compute passes here; the CPU strategy uploads the table.
    /// Frame-graph pass `transparent_sort` (camera phase, `cam_pass::MESH`).
    fn transparent_sort_pass(&mut self, ctx: &mut FrameCtx<'_>, encoder: &mut PassEncoder<'_>) {
        let geo_count = self.scene.persistent_geo_count() as u32;
        let ring_slot = ring_index(ctx.camera.min(MAX_CAMERAS - 1), self.frame_ring());
        // Size the slot before anything writes its positions buffer (the
        // cull encode below would size it too late).
        self.gpu_cull.ensure_slot(ring_slot, geo_count);
        let arena_generation = self.gpu_cull.arena_generation(ring_slot);
        let positions = self.gpu_cull.positions_buffer(ring_slot);
        let (ms, sorted) = self.transparent_sort.run(
            &self.scene,
            self.gpu_cull.plan(),
            ctx.snapshot.camera_pos,
            ring_slot,
            arena_generation,
            &self.gpu.queue,
            encoder,
            positions,
            geo_count,
        );
        ctx.prof.transparent_sort_ms += ms;
        ctx.prof.transparent_sorted = sorted;
        ctx.prof.transparent_sort_mode = if self.transparent_sort.page_runs().is_empty() {
            self.transparent_sort.mode()
        } else {
            "cpu"
        };
    }

    /// `r_transparent_sort` — transparent sort strategy (`cpu` / `gpu`).
    pub fn set_transparent_sort_mode(&mut self, mode: &str) {
        self.transparent_sort.set_mode(mode);
    }

    /// Active strategy for the `r_speeds` line (mirror of the cvar).
    pub fn transparent_sort_mode(&self) -> &'static str {
        self.transparent_sort.mode()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_scene::{SceneBin, SceneRecord};
    use crate::mesh_allocator::MeshHandle as GpuMeshHandle;
    use deerpunk_engine_common::resource::mesh_handle::MeshHandle;

    fn record(shader: u32, flags: u32, at: [f32; 3], bins: &[SceneBin]) -> SceneRecord<'_> {
        SceneRecord {
            mesh: MeshHandle::from_parts(1, 1),
            shader_id: shader,
            material_id: 3,
            uniform_aux: 0,
            grid_eligible: false,
            layer_mask: 1,
            model: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [at[0], at[1], at[2], 1.0],
            ],
            bounds: crate::aabb::Aabb::from_min_max(
                glam::Vec3::from_array(at) - glam::Vec3::splat(1.0),
                glam::Vec3::from_array(at) + glam::Vec3::splat(1.0),
            ),
            entity_id: 42,
            flags,
            family: 0,
            bins,
        }
    }

    fn handle(buffer_id: u32, idx_offset: u32, idx_count: u32) -> GpuMeshHandle {
        GpuMeshHandle {
            buffer_id,
            vert_offset: 100,
            vert_count: 8,
            idx_offset,
            idx_count,
            stride: 20,
        }
    }

    fn one_bin() -> [SceneBin; 1] {
        [SceneBin {
            first_index: 0,
            index_count: 0,
            face: 0,
        }]
    }

    /// Resolve a slot and return its geo count contribution (one per bin).
    fn insert(
        scene: &mut GpuScene,
        shader: u32,
        flags: u32,
        at: [f32; 3],
        buffer_id: u32,
    ) -> crate::gpu_scene::SceneSlot {
        let slot = scene.insert(record(shader, flags, at, &one_bin())).unwrap();
        scene.resolve(slot, handle(buffer_id, 0, 100));
        slot
    }

    /// Items of the scene's plan, as the dispatcher gathers them.
    fn items_of(scene: &GpuScene, plan: &CommandGroups) -> Vec<TransparentItem> {
        let mut items = Vec::new();
        gather_items(scene, plan, &mut items);
        items
    }

    /// `sort_key` orders by group, then farthest-first distance, then geo.
    #[test]
    fn sort_key_orders_group_then_distance_then_geo() {
        let d1000 = 1000.0f32.to_bits();
        let d2000 = 2000.0f32.to_bits();
        // Groups dominate distance and geo.
        assert!(sort_key(0, d1000, u32::MAX) < sort_key(1, d2000, 0));
        // Within a group: farther (larger distance bits) sorts first.
        assert!(sort_key(1, d2000, 7) < sort_key(1, d1000, 9));
        // Ties fall to the geo index: lower geo first (stable arena order).
        assert!(sort_key(1, d1000, 5) < sort_key(1, d1000, 6));
        // Equal keys only for identical geos.
        assert_eq!(sort_key(2, d2000, 9), sort_key(2, d2000, 9));
    }

    /// The pass sequence of the classic network.
    #[test]
    fn bitonic_pass_sequence_is_the_classic_network() {
        assert!(bitonic_passes(0).is_empty());
        assert!(bitonic_passes(1).is_empty());
        assert_eq!(bitonic_passes(2), vec![(2, 1)]);
        assert_eq!(bitonic_passes(4), vec![(2, 1), (4, 2), (4, 1)]);
        assert_eq!(
            bitonic_passes(8),
            vec![(2, 1), (4, 2), (4, 1), (8, 4), (8, 2), (8, 1)]
        );
        // m stages of m..1 sub-stages.
        assert_eq!(bitonic_passes(1 << 16).len(), MAX_SORT_PASSES);
    }

    /// Simulating the network's passes with the WGSL comparator sorts every
    /// size 1..=64 exactly like `sort`, pads trailing the real keys.
    #[test]
    fn bitonic_network_matches_cpu_sort_for_sizes_1_to_64() {
        let mut rng = 0x2545F491u32;
        let mut next = move || {
            rng ^= rng << 13;
            rng ^= rng >> 17;
            rng ^= rng << 5;
            rng
        };
        for n in 1..=64u32 {
            let padded = n.next_power_of_two();
            // Real-shaped keys (group | depth quantum | geo) plus sentinel pads.
            let mut keys: Vec<u64> = (0..n)
                .map(|_| {
                    let r = next();
                    let group = r % 4;
                    let depth = 1000.0 + f32::from_bits((r >> 8) & 0xFF);
                    sort_key(group, depth.to_bits(), r)
                })
                .collect();
            let originals = keys.clone();
            keys.extend(std::iter::repeat(u64::MAX).take((padded - n) as usize));
            for &(k, j) in &bitonic_passes(padded) {
                for i in 0..padded {
                    let l = i ^ j;
                    if l <= i || l >= padded {
                        continue;
                    }
                    let ascending = (i & k) == 0;
                    let (a, b) = (keys[i as usize], keys[l as usize]);
                    let swap = if ascending { b < a } else { a < b };
                    if swap {
                        keys.swap(i as usize, l as usize);
                    }
                }
            }
            let mut expected = originals;
            expected.sort_unstable();
            assert_eq!(&keys[..n as usize], &expected[..], "n = {n}");
            assert!(
                keys[n as usize..].iter().all(|&k| k == u64::MAX),
                "pads sort past the real keys (n = {n})"
            );
        }
    }

    /// The CPU strategy orders one group far-to-near while the opaque geo
    /// keeps the run base (and the opaque table entries untouched).
    #[test]
    fn cpu_strategy_orders_far_to_near_inside_a_group() {
        let mut scene = GpuScene::new();
        // Opaque run of one: the transparent run base is 1.
        insert(&mut scene, 7, 0, [0.0, 0.0, 1.0], 2);
        let far = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, 30.0], 2);
        let near = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, 10.0], 2);
        let mid = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, 20.0], 2);

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);
        assert_eq!(plan.run(STREAM_TRANSPARENT).len(), 1);
        assert_eq!(plan.run_base(STREAM_TRANSPARENT), 1);

        let mut items = items_of(&scene, &plan);
        assert_eq!(items.len(), 3);
        let mut sort = CpuDepthSort::default();
        let table = sort.order(
            &mut items,
            &scene,
            [0.0, 0.0, 0.0],
            plan.run(STREAM_TRANSPARENT),
            plan.run_base(STREAM_TRANSPARENT),
            scene.persistent_geo_count() as u32,
        );
        // Far → mid → near, positions run-relative inside the group's range.
        // The table is indexed by geo (face_geo_start), not by run position.
        let geo_of = |slot| scene.entry(slot).meta.face_geo_start as usize;
        let (far_geo, mid_geo, near_geo) = (geo_of(far), geo_of(mid), geo_of(near));
        assert_eq!((table[far_geo], table[mid_geo], table[near_geo]), (0, 1, 2));
        // The opaque geo's entry is never part of the sorted assignment.
        assert_eq!(items.iter().map(|item| item.geo).max(), Some(3));
        // Items were reordered back-to-front: depth descending.
        assert!(items[0].depth > items[1].depth && items[1].depth > items[2].depth);
    }

    /// Groups sort independently: another group's depths do not leak into a
    /// group's positions, and the ranges stay disjoint.
    #[test]
    fn groups_sort_independently() {
        let mut scene = GpuScene::new();
        // Group 0 (buffer 2): everything nearer than group 1's slots — the
        // per-group order must not care.
        let g0_near = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, 1.0], 2);
        let g0_far = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, 5.0], 2);
        // Group 1 (buffer 3).
        let g1_near = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, 2.0], 3);
        let g1_far = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, 50.0], 3);

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);
        let run = plan.run(STREAM_TRANSPARENT);
        assert_eq!(run.len(), 2);
        assert_eq!(plan.run_base(STREAM_TRANSPARENT), 0);

        let mut items = items_of(&scene, &plan);
        let mut sort = CpuDepthSort::default();
        let table = sort.order(
            &mut items,
            &scene,
            [0.0, 0.0, 0.0],
            run,
            plan.run_base(STREAM_TRANSPARENT),
            scene.persistent_geo_count() as u32,
        );
        let pos = |slot| scene.entry(slot).meta.face_geo_start as usize;
        // Group 0's range [0, 2): far first, near second.
        assert_eq!((table[pos(g0_far)], table[pos(g0_near)]), (0, 1));
        // Group 1's range [2, 4): same rule, own range — group 0's depths
        // (all nearer than group 1's) changed nothing inside it.
        assert_eq!((table[pos(g1_far)], table[pos(g1_near)]), (2, 3));
    }

    #[test]
    fn depth_order_interleaves_page_runs_within_the_original_group() {
        let mut scene = GpuScene::new();
        insert(&mut scene, 7, 0, [0.0; 3], 2);
        for (row, depth) in [(2, 10.0), (1, 30.0), (1, 40.0), (2, 20.0), (1, 10.0)] {
            let bins = one_bin();
            let mut rec = record(7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, depth], &bins);
            rec.material_id = row;
            let slot = scene.insert(rec).unwrap();
            scene.resolve(slot, handle(2, 0, 100));
        }

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |row| row);
        let run = plan.run(STREAM_TRANSPARENT);
        let mut items = items_of(&scene, &plan);
        let mut sort = CpuDepthSort::default();
        let positions = sort.order(
            &mut items,
            &scene,
            [0.0; 3],
            run,
            plan.run_base(STREAM_TRANSPARENT),
            scene.persistent_geo_count() as u32,
        );
        // Relative to the transparent base: far-to-near, with the tied
        // page-2 draw before the later page-1 draw in scene order.
        assert_eq!(&positions[1..], &[3, 1, 0, 2, 4]);
        assert_eq!(
            sort.page_runs
                .iter()
                .map(|group| (
                    group.page,
                    group.cmd_offset,
                    group.cmd_count,
                    group.index_count,
                ))
                .collect::<Vec<_>>(),
            [(1, 1, 2, 200), (2, 3, 2, 200), (1, 5, 1, 100)]
        );
    }

    /// Equal depths keep arena order: the lower geo takes the lower position.
    #[test]
    fn ties_keep_arena_order() {
        let mut scene = GpuScene::new();
        let first = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, 10.0], 2);
        let second = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [10.0, 0.0, 0.0], 2);
        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);

        let mut items = items_of(&scene, &plan);
        assert_eq!(items.len(), 2);
        let mut sort = CpuDepthSort::default();
        let table = sort.order(
            &mut items,
            &scene,
            [0.0, 0.0, 0.0],
            plan.run(STREAM_TRANSPARENT),
            plan.run_base(STREAM_TRANSPARENT),
            scene.persistent_geo_count() as u32,
        );
        // Both slots are exactly 10 away (different axes): the depths tie and
        // the stable comparator keeps arena order — first geo wins pos 0.
        assert_eq!(items[0].depth, items[1].depth);
        assert_eq!(table[scene.entry(first).meta.face_geo_start as usize], 0);
        assert_eq!(table[scene.entry(second).meta.face_geo_start as usize], 1);
    }

    /// The gather keeps only non-empty transparent geos, with their group
    /// rank and plan position.
    #[test]
    fn gather_skips_empty_and_opaque_geos() {
        let mut scene = GpuScene::new();
        insert(&mut scene, 7, 0, [0.0, 0.0, 1.0], 2); // opaque
        let _empty = scene
            .insert(record(7, SCENE_FLAG_TRANSPARENT, [0.0; 3], &one_bin()))
            .unwrap();
        // Never resolved: no GPU range, no command.
        let transparent = insert(&mut scene, 7, SCENE_FLAG_TRANSPARENT, [0.0, 0.0, 4.0], 3);
        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);

        let mut items = Vec::new();
        gather_items(&scene, &plan, &mut items);
        assert_eq!(items.len(), 1);
        assert_eq!(items[0].slot, transparent);
        assert_eq!(items[0].group, 0);
        let geo = scene.entry(transparent).meta.face_geo_start as usize;
        assert_eq!(items[0].geo, geo as u32);
        assert_eq!(items[0].position, plan.cmd_indices()[geo]);
    }

    #[test]
    fn transparent_sort_wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(TRANSPARENT_SORT_WGSL)
            .expect("parse transparent_sort.wgsl");
        let _ = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate transparent_sort.wgsl");
    }

    #[test]
    fn cvar_values_map_to_strategies() {
        assert_eq!(normalize_mode("cpu"), "cpu");
        assert_eq!(normalize_mode("gpu"), "gpu");
        assert_eq!(normalize_mode(" cpu "), "cpu");
        assert_eq!(normalize_mode(""), "cpu");
        assert_eq!(normalize_mode("whatever"), "cpu");
    }
}

impl crate::renderer::feature::RenderFeature for TransparentSort {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::TRANSPARENT;

    fn enabled(_pass: ForwardPass, r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // Zero transparent geos: no strategy run, no passes, no upload.
        !r.gpu_cull.plan().run(STREAM_TRANSPARENT).is_empty()
    }

    fn encode(
        pass: ForwardPass,
        r: &mut Renderer,
        ctx: &mut FrameCtx<'_>,
        enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        debug_assert_eq!(pass, ForwardPass::TransparentSort);
        r.transparent_sort_pass(ctx, enc);
    }
}
