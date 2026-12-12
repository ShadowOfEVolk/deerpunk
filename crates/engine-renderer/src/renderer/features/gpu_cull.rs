//! GPU-driven scene cull: one compute dispatch per camera stream turns the
//! persistent scene into indirect draw commands.
//!
//! The frame flow (wired by the mesh pass):
//!
//! 1. [`CommandGroups::build`] groups the persistent geos of the CPU mirror by
//!    `(stream, shader, buffer, family, page)`, assigns every geo its command index and
//!    queues moved mirror rows through [`GpuScene::set_geo_cmd_index`].
//! 2. `GpuScene::sync_gpu` uploads the dirty rows, so the GPU `scene_geo`
//!    array carries the same `slot` / `cmd_index` the plan assigned.
//! 3. [`GpuCull::encode`] fills one run of the camera's [`CullArena`]: one
//!    dispatch over the persistent geos writes every command of the run —
//!    the draw's arguments for visible geos, zeros for culled ones. The
//!    primary camera's opaque run is dispatched twice: frustum-only first
//!    (its commands feed the depth prepass, see `renderer::features::hiz`),
//!    then re-culled with HiZ occlusion before the mesh pass.
//! 4. The mesh pass draws each group with `multi_draw_indexed_indirect` at
//!    `CommandGroup::byte_offset`; zero commands are skipped by the GPU.
//!
//! The sun shadow caster pass reuses the same machinery with
//! [`GpuCull::encode_shadow`]: one frustum-only dispatch per cascade under
//! the light view into dedicated shadow arenas (`shadow_ring_index`), both
//! streams as candidates, commands in arena order. Camera arenas and their
//! `r_speeds` readback are untouched.
//!
//! The CPU issues exactly the command count the plan knows, so
//! `MULTI_DRAW_INDIRECT_COUNT` is never needed. Nothing in the arena survives
//! a frame: every command of a run is rewritten by its dispatch.

use std::collections::HashMap;
use std::sync::mpsc;

use bytemuck::{Pod, Zeroable};

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::gpu_scene::{
    family_kind, GpuScene, SceneGeoGpu, SceneMetaGpu, FAMILY_TERRAIN, SCENE_FLAG_TRANSPARENT,
};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::features::shadow::MAX_SHADOW_CASCADES;
use crate::renderer::Renderer;
use crate::renderer::FRAME_RING_SLOTS;

/// `internal://shaders/gpu_scene/cull.wgsl`, embedded for the pipeline and the
/// parse test.
const CULL_WGSL: &str =
    include_str!("../../../../engine-resource/assets/internal/shaders/gpu_scene/cull.wgsl");

/// Invocations per cull workgroup; one invocation handles one persistent geo.
pub const CULL_WORKGROUP_SIZE: u32 = 64;

/// Cameras the cull keeps arenas for; a camera beyond this shares slot `0`.
pub const MAX_CAMERAS: usize = 4;
/// Arenas of the camera slots (`MAX_CAMERAS * FRAME_RING_SLOTS`); the shadow
/// caster arenas live above them — one per (ring slot, cascade), never a
/// camera slot. Also the flat-slot count of the per-camera mesh uniforms.
pub const CAMERA_ARENAS: usize = MAX_CAMERAS * FRAME_RING_SLOTS;

/// Flat shadow-caster arena slot:
/// [`CAMERA_ARENAS`] `+ (cascade * FRAME_RING_SLOTS + frame_ring)`.
pub const fn shadow_ring_index(ring: usize, cascade: usize) -> usize {
    CAMERA_ARENAS + cascade * FRAME_RING_SLOTS + ring
}

/// Shadow group-0 resource slot (light view uniform buffer / bind group)
/// matching the flat shadow arena slot `slot`: the same (ring, cascade)
/// layout minus the camera arenas.
pub(crate) fn shadow_view_slot_of(slot: usize) -> usize {
    debug_assert!(slot >= CAMERA_ARENAS, "not a shadow arena slot");
    slot - CAMERA_ARENAS
}

/// `0` = opaque stream, `1` = transparent (`SCENE_FLAG_TRANSPARENT`).
pub const STREAM_OPAQUE: u32 = 0;
pub const STREAM_TRANSPARENT: u32 = 1;

/// Initial command capacity of an arena; doubles (as a power of two) on growth.
const MIN_ARENA_COMMANDS: u32 = 1024;
/// Stride of one `DrawIndexedIndirectArgs` command in an arena.
pub(super) const INDIRECT_CMD_SIZE: u64 =
    std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>() as u64;
/// Bytes of the four atomic counters the cull accumulates into
/// (candidates, visible, hiz-occluded, provisional frustum-visible).
const STATS_BYTES: u64 = 16;

const _: () = assert!(std::mem::size_of::<SceneGeoGpu>() == 32);
const _: () = assert!(std::mem::size_of::<SceneMetaGpu>() == 128);
const _: () = assert!(std::mem::size_of::<wgpu::util::DrawIndexedIndirectArgs>() == 20);

/// Uniform of the cull shader: the camera, the run this dispatch fills, and
/// the HiZ occlusion inputs.
///
/// Mirrors `CullParams` in `gpu_scene/cull.wgsl`; the trailing pad covers the
/// WGSL struct rounding to the uniform alignment of 16.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct CullParams {
    /// Camera-rotation-only clip matrix (`view_proj_world_mesh_clip`): the
    /// same matrix mesh shaders clip with, positions camera-relative.
    pub view_proj: [[f32; 4]; 4],
    pub camera_pos: [f32; 3],
    /// Camera render-layer mask, tested against the slot's.
    pub layer_mask: u32,
    /// [`STREAM_OPAQUE`] or [`STREAM_TRANSPARENT`].
    pub stream: u32,
    /// Persistent geo count the dispatch walks (`scene_geo[i]`, `i < geo_count`).
    pub geo_count: u32,
    /// First command index of the run this dispatch fills.
    pub group_base: u32,
    /// HiZ pyramid level-0 size — the viewport the bound depth was rendered
    /// at. Level-0 pyramid texels are depth pixels.
    pub viewport_w: f32,
    pub viewport_h: f32,
    /// Pyramid level count; `0` disables the HiZ test (frustum-only
    /// dispatch: non-primary cameras, the provisional prepass feed, or
    /// before the first pyramid exists).
    pub hiz_mips: u32,
    /// `!= 0` with `hiz_mips == 0`: the provisional dispatch feeding the
    /// depth prepass. Visible commands are written but not counted — the
    /// occlusion re-check dispatches the run again and does the accounting.
    pub recheck: u32,
    /// `1` = shadow-caster dispatch (see [`GpuCull::encode_shadow`]): both
    /// streams are candidates, commands keep arena order (no transparent
    /// sort) and are addressed by each geo's own stream run base. `0` =
    /// camera dispatch.
    pub shadow: u32,
}

const _: () = assert!(std::mem::size_of::<CullParams>() == 112);
const _: () = assert!(std::mem::offset_of!(CullParams, viewport_w) == 92);
const _: () = assert!(std::mem::offset_of!(CullParams, hiz_mips) == 100);
const _: () = assert!(std::mem::offset_of!(CullParams, recheck) == 104);

/// Params dynamic-offset slots of an arena's params buffer.
pub const PARAM_SLOT_OPAQUE: usize = 0;
pub const PARAM_SLOT_TRANSPARENT: usize = 1;
/// The occlusion re-check dispatch of the primary camera's opaque run.
pub const PARAM_SLOT_OPAQUE_RECHECK: usize = 2;
pub const PARAM_SLOTS: usize = 3;

/// One `(stream, shader, buffer, family, page)` batch of the plan: a contiguous
/// command run in the arena the mesh pass draws with one
/// `multi_draw_indexed_indirect`. The family and page select that draw's
/// group 0 and group 1 bindings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommandGroup {
    /// Shader id the group's geos batch under (`SceneGeoGpu::batch_key`).
    pub shader: u32,
    /// GPU slab the group's geos draw from.
    pub buffer_id: u32,
    /// Packed per-slot bind family (palette / splat material).
    pub family: u32,
    /// Texture page bound at group 1 (ignored by terrain splats).
    pub page: u32,
    /// First command index of the group in the arena.
    pub cmd_offset: u32,
    /// Commands of the group; the GPU zeroes the culled ones.
    pub cmd_count: u32,
    /// Sum of the group's geos' index ranges — every index the commands may
    /// draw before the GPU cull zeroes any of them (`r_speeds` candidate
    /// count; an upper bound, the CPU never knows the visible subset).
    pub index_count: u64,
    /// `cmd_offset * INDIRECT_CMD_SIZE`: the `multi_draw_indexed_indirect`
    /// byte offset.
    pub byte_offset: u64,
}

/// Per-frame draw plan over the persistent geos of the CPU mirror.
///
/// Groups are sorted by `(stream, shader, buffer, family, page)`: the opaque groups
/// are one contiguous prefix (a run), the transparent groups the suffix run.
/// A geo's command index is its offset inside its stream's run, assigned in
/// the geo's arena order — stable while group membership is. Rebuilt only
/// when the scene's [`GpuScene::epoch`] or the texture pages generation moved;
/// every frame otherwise reuses the plan with no allocation.
#[derive(Debug, Default)]
pub struct CommandGroups {
    /// Sorted by `(stream, shader, buffer, family, page)`; see [`Self::run`].
    groups: Vec<CommandGroup>,
    /// Groups before the transparent run.
    opaque_groups: usize,
    /// Command index per persistent geo, arena-indexed; `u32::MAX` = no command.
    cmd_indices: Vec<u32>,
    /// `(stream, shader, buffer, family, page)` → first-touch group index (build scratch).
    keys: HashMap<GroupKey, u32>,
    /// Group records in first-touch order; `order` holds their sorted view
    /// (build scratch).
    scratch: Vec<GroupScratch>,
    /// Sorted order of `scratch` by key (build scratch).
    order: Vec<usize>,
    /// Per-geo first-touch group index (build scratch).
    per_geo_group: Vec<u32>,
    /// `(scene epoch, texture pages generation)` of the current plan.
    built_for: Option<(u64, u64)>,
}

type GroupKey = (u32, u32, u32, u32, u32);

#[derive(Debug)]
struct GroupScratch {
    key: GroupKey,
    cmd_count: u32,
    /// Sum of the group's geos' index ranges (candidate indices).
    index_count: u64,
    assigned: u32,
    /// The group's first command relative to its stream's run base.
    run_offset: u32,
}

impl CommandGroups {
    /// Build the plan from the persistent geos of `scene`, writing each geo's
    /// command index back into the mirror (queued rows upload with the next
    /// [`GpuScene::sync_gpu`]). A no-op while the scene and pages are unchanged.
    pub fn build(
        &mut self,
        scene: &mut GpuScene,
        pages_generation: u64,
        page_for: impl Fn(u32) -> u32,
    ) {
        let revision = (scene.epoch(), pages_generation);
        if self.built_for == Some(revision) {
            return;
        }
        self.built_for = Some(revision);

        // Pass 1: group membership and counts, geos in arena order — the
        // assignment order the command indices keep.
        self.keys.clear();
        self.scratch.clear();
        self.cmd_indices.clear();
        self.per_geo_group.clear();
        for (gi, geo) in scene.persistent_geos().iter().enumerate() {
            self.cmd_indices.push(u32::MAX);
            self.per_geo_group.push(u32::MAX);
            // Unresolved or emptied rows (freed ranges are zeroed) draw nothing.
            if geo.gpu.index_count == 0 {
                continue;
            }
            let entry = scene.entry(geo.gpu.slot);
            let stream = u32::from(entry.meta.flags & SCENE_FLAG_TRANSPARENT != 0);
            let page = if family_kind(entry.family) == family_kind(FAMILY_TERRAIN) {
                0
            } else {
                page_for(entry.meta.material_data[0])
            };
            let key = (
                stream,
                geo.gpu.batch_key,
                geo.gpu.buffer_id,
                entry.family,
                page,
            );
            let next = self.scratch.len() as u32;
            let group = *self.keys.entry(key).or_insert(next);
            if group == next {
                self.scratch.push(GroupScratch {
                    key,
                    cmd_count: 0,
                    index_count: 0,
                    assigned: 0,
                    run_offset: 0,
                });
            }
            self.scratch[group as usize].cmd_count += 1;
            self.scratch[group as usize].index_count += u64::from(geo.gpu.index_count);
            self.per_geo_group[gi] = group;
        }

        // The runs sort by group key; offsets are prefix sums.
        self.order.clear();
        self.order.extend(0..self.scratch.len());
        self.order.sort_unstable_by_key(|&i| self.scratch[i].key);
        // A geo's command index is relative to its stream's run base: the
        // dispatch writes `arena[run_base + cmd_index]`. Both the opaque
        // command total and the run boundary read the SORTED order
        // (`self.order`): `scratch` is first-touch, and `take_while` /
        // `partition_point` over it silently produce wrong runs when a
        // transparent group is touched first — the shadow pass then
        // addressed both streams at base 0 and the two runs' commands
        // collided in the arena (frame-to-frame shadow flicker).
        let opaque_commands: u32 = self
            .order
            .iter()
            .map(|&i| &self.scratch[i])
            .take_while(|group| group.key.0 == STREAM_OPAQUE)
            .map(|group| group.cmd_count)
            .sum();
        self.groups.clear();
        let mut cmd_offset = 0u32;
        for &old in self.order.iter() {
            let key = self.scratch[old].key;
            let cmd_count = self.scratch[old].cmd_count;
            let index_count = self.scratch[old].index_count;
            let run_offset = if key.0 == STREAM_OPAQUE {
                cmd_offset
            } else {
                cmd_offset - opaque_commands
            };
            self.groups.push(CommandGroup {
                shader: key.1,
                buffer_id: key.2,
                family: key.3,
                page: key.4,
                cmd_offset,
                cmd_count,
                index_count,
                byte_offset: u64::from(cmd_offset) * INDIRECT_CMD_SIZE,
            });
            self.scratch[old].run_offset = run_offset;
            cmd_offset += cmd_count;
        }
        // Opaque sorts first: the transparent run starts here. Counted from
        // the sorted `order` — `scratch` is first-touch and interleaves
        // streams, so a `partition_point` over it is a binary search on
        // unsorted data and can land anywhere.
        self.opaque_groups = self
            .order
            .iter()
            .take_while(|&&i| self.scratch[i].key.0 == STREAM_OPAQUE)
            .count();

        // Pass 2: command indices in arena order, per group counters. Only a
        // moved index queues its mirror row.
        for (gi, &group) in self.per_geo_group.iter().enumerate() {
            if group == u32::MAX {
                continue;
            }
            let scratch = &mut self.scratch[group as usize];
            let cmd = scratch.run_offset + scratch.assigned;
            scratch.assigned += 1;
            self.cmd_indices[gi] = cmd;
            scene.set_geo_cmd_index(gi as u32, cmd);
        }
    }

    /// The full plan, sorted by `(stream, shader, buffer, family, page)`.
    pub fn groups(&self) -> &[CommandGroup] {
        &self.groups
    }

    /// Groups of one stream: a contiguous run of the plan.
    pub fn run(&self, stream: u32) -> &[CommandGroup] {
        if stream == STREAM_OPAQUE {
            &self.groups[..self.opaque_groups]
        } else {
            &self.groups[self.opaque_groups..]
        }
    }

    /// First command index of a stream's run; `0` when the run is empty.
    pub fn run_base(&self, stream: u32) -> u32 {
        self.run(stream).first().map_or(0, |group| group.cmd_offset)
    }

    /// Command index per persistent geo (arena-indexed); `u32::MAX` where the
    /// geo holds no command (unresolved, empty, or the wrong stream's slot).
    pub fn cmd_indices(&self) -> &[u32] {
        &self.cmd_indices
    }
}

/// The command arena of one (camera, ring) slot with the side buffers the
/// cull dispatch reads and the stats readback copies into.
pub struct CullArena {
    /// `DrawIndexedIndirectArgs` commands; the mesh pass draws from this.
    buffer: wgpu::Buffer,
    /// Command capacity of `buffer`.
    commands: u32,
    /// One `u32` per persistent geo: the transparent command position the
    /// active sort strategy wrote for this (camera, ring) slot (see
    /// `renderer/features/transparent.rs`). The cull reads it for the
    /// transparent stream; opaque commands keep `geo.cmd_index`.
    positions: wgpu::Buffer,
    /// Base command index per stream run (one `u32` per group run).
    group_bases: wgpu::Buffer,
    /// `atomic<u32> x3` counters: candidates, visible, hiz-occluded. Zeroed
    /// by every dispatch, so a frame's dispatches accumulate in one value.
    stats: wgpu::Buffer,
    /// `stats` readback staging (`map_async` after submit, polled next frame).
    staging: wgpu::Buffer,
    /// Camera arenas only: copy of the arena's command array for the drawn
    /// counters (`map_async` after submit, polled next frame; the same
    /// one-frame-late pattern as `staging`).
    commands_staging: wgpu::Buffer,
    /// Commands the pending `commands_staging` copy covers.
    commands_copy_commands: u32,
    /// `index_count` of each copied command, valid after a completed
    /// `commands_staging` map (stride `INDIRECT_CMD_SIZE / 4` words).
    drawn_image: Vec<u32>,
    /// Plan revision the pending command copy was produced under.
    drawn_plan_revision: Option<(u64, u64)>,
    /// Camera-specific transparent page runs, if the sort changed the ranges.
    drawn_transparent_runs: Vec<CommandGroup>,
    /// Uniforms for the frame's dispatches (`PARAM_SLOT_*`), addressed by
    /// dynamic offset.
    params: wgpu::Buffer,
    /// Alignment the params uniform buffer was carved up by.
    params_align: u32,
    /// Bumped on recreation; half of the bind group cache key.
    generation: u64,
    /// A stats copy is recorded and not yet mapped.
    copy_pending: bool,
    map_rx: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    /// A commands copy is recorded and not yet mapped.
    commands_copy_pending: bool,
    commands_map_rx: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

/// The cull compute pipeline and its bind group layout, with one bind group
/// per (scene generation, arena generation, HiZ generation).
pub struct CullPipelines {
    pipeline: wgpu::ComputePipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    /// `(arena slot, scene generation, arena generation, hiz generation)` —
    /// a slot's buffers are unique to it, the generations to the bound
    /// resources' versions.
    bind_groups: HashMap<(usize, u64, u64, u64), wgpu::BindGroup>,
}

fn min_binding_size<T>() -> wgpu::BufferSize {
    wgpu::BufferSize::new(std::mem::size_of::<T>() as u64).expect("non-zero binding size")
}

impl CullPipelines {
    fn new(device: &wgpu::Device) -> Self {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpu_scene_cull"),
            source: wgpu::ShaderSource::Wgsl(CULL_WGSL.into()),
        });
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpu_scene_cull_layout"),
            entries: &[
                // 0 scene_meta (read-only storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: Some(min_binding_size::<SceneMetaGpu>()),
                    },
                    count: None,
                },
                // 1 scene_geo (read-only storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: Some(min_binding_size::<SceneGeoGpu>()),
                    },
                    count: None,
                },
                // 2 arena (storage, read-write; the mesh pass reads it as indirect)
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: Some(min_binding_size::<
                            wgpu::util::DrawIndexedIndirectArgs,
                        >()),
                    },
                    count: None,
                },
                // 3 group_bases (read-only storage)
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: Some(
                            wgpu::BufferSize::new(4).expect("non-zero binding size"),
                        ),
                    },
                    count: None,
                },
                // 4 stats (storage, read-write atomics)
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: Some(
                            wgpu::BufferSize::new(STATS_BYTES).expect("non-zero binding size"),
                        ),
                    },
                    count: None,
                },
                // 5 HiZ occlusion pyramid: R32Float max-depth mip chain of
                // this frame's depth prepass (see `renderer::features::hiz`)
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 8 transparent command positions, one `u32` per persistent
                // geo (see `renderer/features/transparent.rs`); the opaque
                // stream never reads it
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: Some(
                            wgpu::BufferSize::new(4).expect("non-zero binding size"),
                        ),
                    },
                    count: None,
                },
                // 6 params (uniform)
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: true,
                        min_binding_size: Some(min_binding_size::<CullParams>()),
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpu_scene_cull_pipe_layout"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("gpu_scene_cull_pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        Self {
            pipeline,
            bind_group_layout,
            bind_groups: HashMap::new(),
        }
    }

    /// Bind group for the given arena slot and scene / arena / HiZ versions,
    /// creating it when any changed. `params_align` matches the arena's
    /// params buffer. The flat slot is part of the key: each slot binds its
    /// own arena / group_bases / stats / params buffers.
    fn bind_group(
        &mut self,
        device: &wgpu::Device,
        slot: usize,
        scene_generation: u64,
        arena_generation: u64,
        hiz_generation: u64,
        meta: &wgpu::Buffer,
        geo: &wgpu::Buffer,
        hiz_view: &wgpu::TextureView,
        arena: &CullArena,
    ) -> wgpu::BindGroup {
        let key = (slot, scene_generation, arena_generation, hiz_generation);
        if let Some(bind_group) = self.bind_groups.get(&key) {
            return bind_group.clone();
        }
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpu_scene_cull_bind"),
            layout: &self.bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: meta.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: geo.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: arena.buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: arena.group_bases.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: arena.stats.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(hiz_view),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &arena.params,
                        offset: 0,
                        size: Some(min_binding_size::<CullParams>()),
                    }),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: arena.positions.as_entire_binding(),
                },
            ],
        });
        self.bind_groups.insert(key, bind_group.clone());
        bind_group
    }
}

/// The HiZ pyramid binding for a cull dispatch (see
/// `renderer::features::hiz`): this frame's occluder pyramid, built from the
/// depth prepass earlier in the same frame.
#[derive(Clone, Copy)]
pub struct CullHiz<'a> {
    /// Full-chain `R32Float` view; the shader loads explicit mips.
    pub view: &'a wgpu::TextureView,
    /// Bumped whenever the pyramid was recreated (resize): part of the bind
    /// group cache key.
    pub generation: u64,
}

/// Post-cull counters computed from a camera arena's command readback
/// against the plan the copy was produced under. What the GPU actually
/// emitted last frame — the drawn counterparts of the plan-level
/// `CommandGroup::index_count` / batch counts.
#[derive(Clone, Copy, Debug, Default)]
pub struct DrawnFrame {
    /// Commands with `index_count != 0` in the arena (= drawn instances).
    pub commands: u32,
    /// Their index sum (÷3 = drawn triangles).
    pub indices: u64,
    /// Batches that emitted ≥ 1 command (= drawn `multi_draw` calls and
    /// drawn shader/bins: one batch is one indirect draw and one bind).
    pub groups: u32,
}

/// Count the emitted commands of every plan group over the arena's
/// `index_count` column (the cull zeroes culled commands completely).
/// `image` holds one `index_count` per copied command slot, arena order.
fn drawn_frame(image: &[u32], plan: &CommandGroups, transparent_runs: &[CommandGroup]) -> DrawnFrame {
    let mut frame = DrawnFrame::default();
    let transparent = if transparent_runs.is_empty() {
        plan.run(STREAM_TRANSPARENT)
    } else {
        transparent_runs
    };
    for group in plan.run(STREAM_OPAQUE).iter().chain(transparent) {
        let start = group.cmd_offset as usize;
        let end = (start + group.cmd_count as usize).min(image.len());
        let mut emitted = 0u32;
        let mut indices = 0u64;
        for &index_count in image.get(start..end).into_iter().flatten() {
            if index_count != 0 {
                emitted += 1;
                indices += u64::from(index_count);
            }
        }
        if emitted > 0 {
            frame.groups += 1;
            frame.commands += emitted;
            frame.indices += indices;
        }
    }
    frame
}

/// GPU cull: command arenas per camera ring slot, the compute pipeline, and
/// the per-frame draw plan over the persistent geos
/// ([`CommandGroups`], rebuilt by this provider's `prepare`).
pub struct GpuCull {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipelines: CullPipelines,
    arenas: Vec<CullArena>,
    /// Monotonic across all arenas, so an arena generation identifies exactly
    /// one arena version and binds the bind group cache key.
    arena_generation: u64,
    /// Placeholder pyramid bound at binding 5 until the first HiZ pyramid
    /// exists (the params gate the test off with `hiz_mips == 0`).
    dummy_hiz_view: wgpu::TextureView,
    /// Counters of the most recent completed readback of the primary camera's
    /// arena (stacking cameras' readbacks are not consumed).
    last_stats: Option<(u32, u32, u32)>,
    /// Post-cull truth of the most recent completed command readback of the
    /// primary camera's arena (one frame of delay): what the GPU cull actually
    /// emitted last frame, counted against the plan the copy was produced
    /// under.
    last_drawn: Option<DrawnFrame>,
    /// Same, per shadow cascade (`shadow_ring_index` slots): cascades
    /// overwrite each other otherwise, and `r_speeds` sums them.
    last_shadow_stats: [Option<(u32, u32, u32)>; MAX_SHADOW_CASCADES],
    /// Draw plan over the persistent geos (consumed by the transparent sort
    /// and every mesh pass).
    plan: CommandGroups,
    /// Consecutive camera-arena readbacks with candidates but zero visible and
    /// zero occluded — the cull-everything signature of the render-death bug.
    death_frames: u32,
    /// The current death episode was already reported (re-arms on recovery).
    death_reported: bool,
    /// Latched when a death episode is first reported, holding the arena slot
    /// whose stats tripped it; the renderer consumes it to trigger the
    /// one-shot post-mortem dump of exactly that arena.
    death_alarm: Option<usize>,
    /// Post-mortem dump in flight (one-shot): staging copies of the arena, the
    /// scene arrays and the side buffers, with the CPU mirror images to
    /// compare against.
    dump: Option<DumpState>,
}

/// One-shot post-mortem: byte ranges of every copied buffer inside one staging
/// buffer, the CPU mirror images, and the map receiver.
struct DumpState {
    staging: wgpu::Buffer,
    /// Copied byte ranges in staging order: `(source label, offset, bytes)`.
    ranges: Vec<(&'static str, u64, u64)>,
    map_rx: Option<mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
    /// CPU mirror of `scene_meta` rows `[0, high_water)`.
    cpu_meta: Vec<u8>,
    /// CPU mirror of `scene_geo` rows `[0, geos.len())`.
    cpu_geo: Vec<u8>,
    /// Camera-arena slot the arena copies came from.
    slot: usize,
}

/// Flat arena slot: `camera * FRAME_RING_SLOTS + frame_ring`.
pub const fn ring_index(camera: usize, ring: usize) -> usize {
    camera * FRAME_RING_SLOTS + ring
}

impl GpuCull {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Self {
        let params_align = device.limits().min_uniform_buffer_offset_alignment;
        // Each slot starts with its own generation id: the bind group cache
        // keys on it, and two slots sharing one id would make every dispatch
        // but the first write the first slot's buffers (empty draws, zeroed
        // stats readback). `ensure_arena` keeps handing out fresh ids.
        let mut arena_generation = 0u64;
        let arenas = (0..CAMERA_ARENAS + FRAME_RING_SLOTS * MAX_SHADOW_CASCADES)
            .map(|_| {
                arena_generation += 1;
                CullArena {
                    buffer: Self::create_arena_buffer(device, MIN_ARENA_COMMANDS),
                    commands: MIN_ARENA_COMMANDS,
                    positions: Self::create_positions_buffer(device, MIN_ARENA_COMMANDS),
                    group_bases: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gpu_scene_cull_group_bases"),
                        size: 8,
                        // COPY_SRC: readbacks must not poison the copy
                        // encoder — a buffer without it fails the copy and
                        // drops every later command in the encoder.
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    stats: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gpu_scene_cull_stats"),
                        size: STATS_BYTES,
                        usage: wgpu::BufferUsages::STORAGE
                            | wgpu::BufferUsages::COPY_SRC
                            | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    staging: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gpu_scene_cull_stats_staging"),
                        size: STATS_BYTES,
                        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                        mapped_at_creation: false,
                    }),
                    commands_staging: Self::create_commands_staging(device, MIN_ARENA_COMMANDS),
                    commands_copy_commands: 0,
                    drawn_image: Vec::new(),
                    drawn_plan_revision: None,
                    drawn_transparent_runs: Vec::new(),
                    params: device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some("gpu_scene_cull_params"),
                        size: u64::from(params_align) * PARAM_SLOTS as u64,
                        // COPY_SRC: readbacks must not poison the copy
                        // encoder — a buffer without it fails the copy and
                        // drops every later command in the encoder.
                        usage: wgpu::BufferUsages::UNIFORM
                            | wgpu::BufferUsages::COPY_DST
                            | wgpu::BufferUsages::COPY_SRC,
                        mapped_at_creation: false,
                    }),
                    params_align,
                    generation: arena_generation,
                    copy_pending: false,
                    map_rx: None,
                    commands_copy_pending: false,
                    commands_map_rx: None,
                }
            })
            .collect();
        // Placeholder pyramid for binding 5 until the real one exists: a 1x1
        // R32Float texture no dispatch reads (`hiz_mips == 0` gates the test).
        let dummy_hiz = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("gpu_scene_cull_hiz_dummy"),
            size: wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        Self {
            device: device.clone(),
            queue: queue.clone(),
            pipelines: CullPipelines::new(device),
            arenas,
            arena_generation,
            dummy_hiz_view: dummy_hiz.create_view(&Default::default()),
            last_stats: None,
            last_drawn: None,
            last_shadow_stats: std::array::from_fn(|_| None),
            plan: CommandGroups::default(),
            death_frames: 0,
            death_reported: false,
            death_alarm: None,
            dump: None,
        }
    }

    /// The per-frame draw plan (read by the transparent sort and every mesh
    /// pass; rebuilt by this provider's `prepare`).
    pub(crate) fn plan(&self) -> &CommandGroups {
        &self.plan
    }

    fn create_arena_buffer(device: &wgpu::Device, commands: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_scene_cull_arena"),
            size: u64::from(commands) * INDIRECT_CMD_SIZE,
            // COPY_SRC: arena debugging copies the commands out.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::INDIRECT
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Readback staging for a camera arena's command array (drawn counters).
    fn create_commands_staging(device: &wgpu::Device, commands: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_scene_cull_commands_staging"),
            size: u64::from(commands) * INDIRECT_CMD_SIZE,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Transparent command positions, one `u32` per persistent geo; written
    /// by the active sort strategy (CPU `write_buffer` or GPU scatter), read
    /// by the cull's transparent stream.
    fn create_positions_buffer(device: &wgpu::Device, commands: u32) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_scene_cull_positions"),
            size: u64::from(commands) * 4,
            // COPY_SRC: readbacks must not poison the copy encoder — a
            // buffer without it fails the copy and drops every later
            // command in the encoder.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    /// Indirect command buffer of an arena slot; the mesh pass draws from it.
    pub fn arena_buffer(&self, ring_index: usize) -> &wgpu::Buffer {
        &self.arenas[ring_index].buffer
    }

    /// Version of an arena slot's buffers (bumped on recreation); part of the
    /// transparent sort's bind group cache keys.
    pub(crate) fn arena_generation(&self, ring_index: usize) -> u64 {
        self.arenas[ring_index].generation
    }

    /// Transparent command positions of an arena slot (see
    /// `renderer/features/transparent.rs`).
    pub(crate) fn positions_buffer(&self, ring_index: usize) -> &wgpu::Buffer {
        &self.arenas[ring_index].positions
    }

    /// Grow an arena slot to fit `commands` before anything writes its side
    /// buffers; the transparent sort runs before the cull encode, which
    /// would otherwise be the first to size the slot.
    pub(crate) fn ensure_slot(&mut self, ring_index: usize, commands: u32) {
        self.ensure_arena(ring_index, commands);
    }

    /// Record the cull of one stream run: fill `group_bases` and `params`
    /// at `param_slot` for the run, zero the stats, dispatch once over the
    /// persistent geos. If depth order interleaves pages, `transparent_runs`
    /// supplies the actual group ranges for stats. The caller supplies a flat
    /// slot ([`ring_index`]); `scene` must have had [`GpuScene::sync_gpu`].
    /// `param_slot` selects the params
    /// dynamic offset — dispatches of the same run that must not share a
    /// params slot (the opaque run's provisional and re-check dispatches)
    /// pass different slots. `hiz` binds this frame's pyramid when the
    /// dispatch should run the occlusion test (`params.hiz_mips != 0`);
    /// `None` binds the dummy texture the test never reads.
    ///
    /// No-op when the run or the scene is empty (`dispatch_workgroups(0)` is
    /// invalid).
    #[allow(clippy::too_many_arguments)]
    pub fn encode(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        transparent_runs: &[CommandGroup],
        stream: u32,
        params: &CullParams,
        scene: &mut GpuScene,
        ring_index: usize,
        hiz: Option<CullHiz<'_>>,
        param_slot: usize,
    ) {
        debug_assert_eq!(params.shadow, 0, "camera dispatch must not set shadow mode");
        let group_base = params.group_base;
        self.dispatch(
            encoder,
            transparent_runs,
            stream,
            params,
            scene,
            ring_index,
            hiz,
            param_slot,
            [group_base, group_base],
        );
    }

    /// Shadow-caster dispatch (`params.shadow != 0`): one dispatch over every
    /// persistent geo — opaque and transparent geos are both candidates —
    /// writing commands in arena order (the transparent sort is not applied)
    /// at `bases[geo_stream]`. Runs into the shadow arena at `ring_index`
    /// ([`shadow_ring_index`]), so the camera arenas' commands and stats are
    /// untouched; its stats read back separately ([`Self::last_shadow_stats`]).
    ///
    /// `bases` are the first command index of each stream run (opaque first).
    /// No-op when the plan or the scene is empty.
    pub fn encode_shadow(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        params: &CullParams,
        scene: &mut GpuScene,
        ring_index: usize,
        bases: [u32; 2],
    ) {
        let mut params = *params;
        params.shadow = 1;
        debug_assert_eq!(params.hiz_mips, 0, "shadow casters run frustum-only");
        self.dispatch(
            encoder,
            &[],
            STREAM_OPAQUE,
            &params,
            scene,
            ring_index,
            None,
            PARAM_SLOT_OPAQUE,
            bases,
        );
    }

    /// Shared body of [`Self::encode`] / [`Self::encode_shadow`]. `bases`
    /// holds each stream run's first command index; the camera path writes
    /// only its own stream's entry, the shadow path both.
    #[allow(clippy::too_many_arguments)]
    fn dispatch(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        transparent_runs: &[CommandGroup],
        stream: u32,
        params: &CullParams,
        scene: &mut GpuScene,
        ring_index: usize,
        hiz: Option<CullHiz<'_>>,
        param_slot: usize,
        bases: [u32; 2],
    ) {
        assert!(stream <= STREAM_TRANSPARENT, "stream is 0 or 1");
        assert!(
            ring_index < CAMERA_ARENAS + FRAME_RING_SLOTS * MAX_SHADOW_CASCADES,
            "ring_index = camera * FRAME_RING_SLOTS + frame ring (shadow slots follow)"
        );
        assert!(
            param_slot < PARAM_SLOTS,
            "params buffer holds {PARAM_SLOTS} slots"
        );
        debug_assert_eq!(params.stream, stream);
        let groups = if params.shadow != 0 {
            self.plan.groups()
        } else {
            self.plan.run(stream)
        };
        if groups.is_empty() || params.geo_count == 0 {
            return;
        }
        self.ensure_arena(ring_index, params.geo_count);

        let Self {
            device,
            queue,
            pipelines,
            arenas,
            dummy_hiz_view,
            plan,
            ..
        } = self;
        let arena = &mut arenas[ring_index];

        // Queue writes are ordered before the submitted encoder runs, so the
        // dispatch reads exactly these values. Dispatches of a frame write
        // disjoint params slots, group_bases entries per stream run, and zero
        // the same stats, so they accumulate into one counter set. The
        // opaque run's provisional and re-check dispatches both write the
        // opaque group base — same value, idempotent.
        queue.write_buffer(
            &arena.params,
            param_slot as u64 * u64::from(arena.params_align),
            bytemuck::bytes_of(params),
        );
        let (group_bases_offset, group_bases_bytes) = if params.shadow != 0 {
            // Both runs: the shadow dispatch addresses commands by each geo's
            // own stream base.
            (0, bytemuck::bytes_of(&bases))
        } else {
            (
                u64::from(stream) * 4,
                bytemuck::bytes_of(&bases[stream as usize]),
            )
        };
        queue.write_buffer(&arena.group_bases, group_bases_offset, group_bases_bytes);
        queue.write_buffer(&arena.stats, 0, bytemuck::bytes_of(&[0u32; 4]));

        let hiz_generation = hiz.as_ref().map_or(0, |h| h.generation);
        let hiz_view = hiz.map_or(&*dummy_hiz_view, |h| h.view);
        let bind_group = pipelines.bind_group(
            device,
            ring_index,
            scene.generation(),
            arena.generation,
            hiz_generation,
            scene.meta_buffer(),
            scene.geo_buffer(),
            hiz_view,
            arena,
        );
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("gpu_scene_cull"),
                ..Default::default()
            });
            pass.set_pipeline(&pipelines.pipeline);
            pass.set_bind_group(0, &bind_group, &[(param_slot as u32) * arena.params_align]);
            pass.dispatch_workgroups(params.geo_count.div_ceil(CULL_WORKGROUP_SIZE), 1, 1);
        }
        // Readback copy for the next poll. Skipped while a previous frame's
        // staging is still mapped (copying into a mapped buffer is invalid);
        // the next dispatch re-copies, one frame of stats is dropped.
        if arena.map_rx.is_none() {
            encoder.copy_buffer_to_buffer(&arena.stats, 0, &arena.staging, 0, STATS_BYTES);
            arena.copy_pending = true;
        }
        // Camera dispatches also copy the command array for the drawn
        // counters (`r_speeds` post-cull truth). The opaque run's provisional
        // and re-check dispatches both copy — the later one captures the run's
        // final state. Shadow arenas skip it: their commands feed no HUD
        // counter.
        if params.shadow == 0 && arena.commands_map_rx.is_none() {
            let copy_commands = params.geo_count.min(arena.commands);
            encoder.copy_buffer_to_buffer(
                &arena.buffer,
                0,
                &arena.commands_staging,
                0,
                u64::from(copy_commands) * INDIRECT_CMD_SIZE,
            );
            arena.commands_copy_commands = copy_commands;
            arena.drawn_plan_revision = plan.built_for;
            // The opaque re-check copies the same arena after the transparent
            // dispatch; keep the transparent ranges recorded by that dispatch.
            if param_slot != PARAM_SLOT_OPAQUE_RECHECK {
                arena.drawn_transparent_runs.clear();
                arena.drawn_transparent_runs.extend_from_slice(transparent_runs);
            }
            arena.commands_copy_pending = true;
        }
    }

    /// Recreate an arena that no longer fits, bumping its generation and
    /// dropping the bind groups that held the old buffer.
    fn ensure_arena(&mut self, ring_index: usize, commands: u32) {
        let arena = &mut self.arenas[ring_index];
        if arena.commands >= commands {
            return;
        }
        log::info!(
            "[gpu-cull] arena {ring_index} grow: {} -> {commands} cmds (gen {})",
            arena.commands,
            self.arena_generation + 1,
        );
        let commands = commands.max(MIN_ARENA_COMMANDS).next_power_of_two();
        arena.buffer = Self::create_arena_buffer(&self.device, commands);
        arena.positions = Self::create_positions_buffer(&self.device, commands);
        // A pending commands map belongs to the old staging buffer — drop it
        // (one drawn readback lost, the counters keep the previous frame's).
        arena.commands_map_rx = None;
        arena.commands_copy_pending = false;
        arena.drawn_image.clear();
        arena.drawn_plan_revision = None;
        arena.drawn_transparent_runs.clear();
        arena.commands_staging = Self::create_commands_staging(&self.device, commands);
        arena.commands = commands;
        let old_generation = arena.generation;
        self.arena_generation += 1;
        arena.generation = self.arena_generation;
        self.pipelines
            .bind_groups
            .retain(|&(_, _, _, generation), _| generation != old_generation);
    }

    /// Map the stats staging of arenas with a recorded copy and collect what
    /// finished (one-frame delay; call once per frame, after the submit).
    /// Camera arenas feed [`Self::last_stats`], shadow cascades
    /// [`Self::last_shadow_stats`] — the two must not clobber each other's
    /// `r_speeds` numbers. Also runs the render-death detector and the
    /// one-shot post-mortem dump pump.
    pub fn poll_stats(&mut self) {
        self.poll_dump();
        let camera_words = Self::pump_stats_arenas(
            &self.device,
            &mut self.arenas,
            &mut self.last_stats,
            &mut self.last_shadow_stats,
        );
        if let Some((slot, words)) = camera_words {
            self.note_camera_stats(words, slot);
        }
        // Drawn counters: the camera arena whose command copy completed this
        // call, counted against the plan the copy was produced under.
        let plan_revision = self.plan.built_for;
        let arena_idx = Self::pump_commands_arenas(&self.device, &mut self.arenas);
        if let Some(idx) = arena_idx {
            let arena = &self.arenas[idx];
            if arena.drawn_plan_revision.is_some() && arena.drawn_plan_revision == plan_revision {
                self.last_drawn = Some(drawn_frame(
                    &arena.drawn_image,
                    &self.plan,
                    &arena.drawn_transparent_runs,
                ));
            }
        }
    }

    /// Map/poll every arena's pending commands copy; returns the primary
    /// camera arena (slot `0`'s ring) that completed this call, if any. Shadow
    /// arenas copy nothing; stacking cameras' copies are unmapped and dropped.
    fn pump_commands_arenas(device: &wgpu::Device, arenas: &mut [CullArena]) -> Option<usize> {
        let mut mapped = false;
        for arena in arenas.iter_mut() {
            if !arena.commands_copy_pending || arena.commands_map_rx.is_some() {
                continue;
            }
            let (tx, rx) = mpsc::channel();
            arena
                .commands_staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send(result);
                });
            arena.commands_map_rx = Some(rx);
            mapped = true;
        }
        if mapped {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        let mut completed = None;
        for (i, arena) in arenas.iter_mut().enumerate() {
            let Some(rx) = arena.commands_map_rx.as_ref() else {
                continue;
            };
            match rx.try_recv() {
                Ok(Ok(())) => {
                    let words_per_cmd = (INDIRECT_CMD_SIZE / 4) as usize;
                    let data = arena
                        .commands_staging
                        .slice(..)
                        .get_mapped_range()
                        .expect("commands readback map");
                    let words: &[u32] = bytemuck::cast_slice(&data);
                    arena.drawn_image.clear();
                    arena.drawn_image.extend(
                        words
                            .chunks_exact(words_per_cmd)
                            .take(arena.commands_copy_commands as usize)
                            .map(|cmd| cmd[0]), // index_count
                    );
                    drop(data);
                    arena.commands_staging.unmap();
                    arena.commands_map_rx = None;
                    arena.commands_copy_pending = false;
                    // Only the primary camera's arena (slot 0's ring) feeds the
                    // HUD counters; a stacking camera's readback (the overlay
                    // viewmodel) must not overwrite the world's numbers.
                    if i < FRAME_RING_SLOTS {
                        completed = Some(i);
                    }
                }
                Ok(Err(e)) => {
                    log::error!("[gpu_cull] commands readback failed: {e}");
                    arena.commands_staging.unmap();
                    arena.commands_map_rx = None;
                    arena.commands_copy_pending = false;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    arena.commands_staging.unmap();
                    arena.commands_map_rx = None;
                    arena.commands_copy_pending = false;
                }
            }
        }
        completed
    }

    /// Map/poll every arena's pending stats copy; returns the primary camera
    /// arena's triple if one completed this call, and stores it in
    /// `last_stats`. Shadow cascades feed `last_shadow_stats`; stacking
    /// cameras' arenas are unmapped but not reported — their visibility says
    /// nothing about the world frame (an empty overlay layer is a healthy
    /// zero), while the render-death detector and `r_speeds` read here.
    fn pump_stats_arenas(
        device: &wgpu::Device,
        arenas: &mut [CullArena],
        last_stats: &mut Option<(u32, u32, u32)>,
        last_shadow_stats: &mut [Option<(u32, u32, u32)>; MAX_SHADOW_CASCADES],
    ) -> Option<(usize, [u32; 4])> {
        let mut mapped = false;
        for arena in arenas.iter_mut() {
            if !arena.copy_pending || arena.map_rx.is_some() {
                continue;
            }
            let (tx, rx) = mpsc::channel();
            arena
                .staging
                .slice(..)
                .map_async(wgpu::MapMode::Read, move |result| {
                    let _ = tx.send(result);
                });
            arena.map_rx = Some(rx);
            mapped = true;
        }
        if mapped {
            let _ = device.poll(wgpu::PollType::Poll);
        }
        let mut camera_words = None;
        for (i, arena) in arenas.iter_mut().enumerate() {
            let Some(rx) = arena.map_rx.as_ref() else {
                continue;
            };
            match rx.try_recv() {
                Ok(Ok(())) => {
                    let data = arena
                        .staging
                        .slice(..)
                        .get_mapped_range()
                        .expect("stats readback map");
                    let words: [u32; 4] = *bytemuck::from_bytes(&data);
                    drop(data);
                    arena.staging.unmap();
                    arena.map_rx = None;
                    arena.copy_pending = false;
                    if let Some(cascade) = i.checked_sub(CAMERA_ARENAS) {
                        last_shadow_stats[cascade / FRAME_RING_SLOTS] =
                            Some((words[0], words[1], words[2]));
                    } else if i < FRAME_RING_SLOTS {
                        // Primary camera only: a stacking camera's episode of
                        // zero visible is not the world cull dying.
                        *last_stats = Some((words[0], words[1], words[2]));
                        camera_words = Some((i, words));
                    }
                }
                Ok(Err(e)) => {
                    log::error!("[gpu_cull] stats readback failed: {e}");
                    arena.staging.unmap();
                    arena.map_rx = None;
                    arena.copy_pending = false;
                }
                Err(mpsc::TryRecvError::Empty) => {}
                Err(mpsc::TryRecvError::Disconnected) => {
                    arena.staging.unmap();
                    arena.map_rx = None;
                    arena.copy_pending = false;
                }
            }
        }
        camera_words
    }

    /// Render-death detector over the primary camera's arena readback. The
    /// provisional prepass dispatch reports the frustum-visible geos it drew
    /// (`stats[3]`); the occlusion re-check re-runs the same frustum test into
    /// the same run, so a healthy frame keeps at least that many commands
    /// (`visible + occluded >= stats[3]`, with the transparent run adding
    /// more). A re-check that writes nothing while the prepass found drawable
    /// geometry is the cull-everything signature of the black-frame bug.
    ///
    /// The pre-frustum `candidates` count alone cannot tell a broken re-check
    /// from a camera whose whole frustum is empty (a sky-facing frame), which
    /// is why the detector keys on `stats[3]` and not on `candidates > 0`.
    fn note_camera_stats(&mut self, words: [u32; 4], arena_slot: usize) {
        let (candidates, visible, occluded, prepass_visible) =
            (words[0], words[1], words[2], words[3]);
        if visible.saturating_add(occluded) > candidates {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, std::sync::atomic::Ordering::Relaxed) {
                log::error!(
                    "[gpu-cull] stats impossible: candidates {candidates} visible {visible} occluded {occluded} \
                     (visible + occluded exceeded candidates — counters or readback corrupted)"
                );
            }
        }
        if cull_death_signature(prepass_visible, visible, occluded) {
            self.death_frames = self.death_frames.saturating_add(1);
            if self.death_frames >= 90 && !self.death_reported {
                self.death_reported = true;
                self.death_alarm = Some(arena_slot);
                log::error!(
                    "[gpu-cull] render death: {0} consecutive readbacks culled everything \
                     (candidates {candidates}, visible 0, occluded 0, prepass {prepass_visible}, arena {arena_slot})",
                    self.death_frames,
                );
            }
        } else {
            if self.death_reported {
                log::info!(
                    "[gpu-cull] cull recovered after {} dead readbacks (candidates {candidates}, \
                     visible {visible}, occluded {occluded}, prepass {prepass_visible})",
                    self.death_frames
                );
            }
            self.death_frames = 0;
            self.death_reported = false;
        }
    }

    /// Consume the death alarm (set once per death episode); returns the arena
    /// slot whose readback tripped it.
    pub fn take_death_alarm(&mut self) -> Option<usize> {
        self.death_alarm.take()
    }

    /// One-shot post-mortem for the render-death bug: copy the camera arena,
    /// its side buffers and the scene arrays into a staging buffer, map it,
    /// and log a summary (with a CPU-mirror comparison for the scene arrays)
    /// on the next [`Self::poll_stats`]. Runs its own submit, so the copies
    /// land before the frame's own commands.
    pub fn debug_dump(&mut self, scene: &GpuScene, slot: usize, label: &str) {
        if self.dump.is_some() || slot >= self.arenas.len() {
            return;
        }
        let arena = &self.arenas[slot];
        let meta = scene.meta_buffer();
        let geo = scene.geo_buffer();
        let cpu_meta = cpu_meta_image(scene);
        let cpu_geo = cpu_geo_image(scene);

        let mut ranges: Vec<(&'static str, u64, u64)> = Vec::new();
        let mut offset = 0u64;
        let mut push = |label: &'static str, bytes: u64| {
            ranges.push((label, offset, bytes));
            offset += bytes;
        };
        push("stats", STATS_BYTES);
        push("group_bases", arena.group_bases.size());
        push("params", arena.params.size());
        push("positions", arena.positions.size());
        push("arena", arena.buffer.size());
        push("meta", cpu_meta.len() as u64);
        push("geo", cpu_geo.len() as u64);
        let total = offset;

        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpu_scene_cull_dump_staging"),
            size: total,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("gpu_scene_cull_dump"),
            });
        for &(label, dst, bytes) in &ranges {
            let source = match label {
                "stats" => &arena.stats,
                "group_bases" => &arena.group_bases,
                "params" => &arena.params,
                "positions" => &arena.positions,
                "arena" => &arena.buffer,
                "meta" => meta,
                _ => geo,
            };
            encoder.copy_buffer_to_buffer(source, 0, &staging, dst, bytes);
        }
        self.queue.submit([encoder.finish()]);
        let (tx, rx) = mpsc::channel();
        staging
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
        // Pump the copies now: the dump reflects the state the previous
        // frame's passes read, and the log lands next frame regardless.
        let _ = self.device.poll(wgpu::PollType::Poll);
        self.dump = Some(DumpState {
            staging,
            ranges,
            map_rx: Some(rx),
            cpu_meta,
            cpu_geo,
            slot,
        });
        log::error!(
            "[cull-dump] post-mortem ({label}): slot {slot}, geos {}, slots {}, plan groups {}, \
             arena gen {}, scene gen {}",
            scene.persistent_geo_count(),
            scene.slot_count(),
            self.plan.groups().len(),
            arena.generation,
            scene.generation(),
        );
        dump_plan_summary(&self.plan);
    }

    /// Map-poll the post-mortem dump; logs and drops it once complete.
    fn poll_dump(&mut self) {
        enum Verdict {
            Pending,
            Ready,
            Failed,
        }
        let verdict = {
            let Some(dump) = self.dump.as_mut() else {
                return;
            };
            let Some(rx) = dump.map_rx.as_ref() else {
                return;
            };
            match rx.try_recv() {
                Ok(Ok(())) => Verdict::Ready,
                Ok(Err(e)) => {
                    log::error!("[cull-dump] staging map failed: {e}");
                    Verdict::Failed
                }
                Err(mpsc::TryRecvError::Empty) => Verdict::Pending,
                Err(mpsc::TryRecvError::Disconnected) => Verdict::Failed,
            }
        };
        match verdict {
            Verdict::Pending => {
                let _ = self.device.poll(wgpu::PollType::Poll);
            }
            Verdict::Ready => {
                let dump = self.dump.take().expect("checked above");
                log_dump(&dump);
            }
            Verdict::Failed => {
                let dump = self.dump.take().expect("checked above");
                let _ = dump.staging.unmap();
            }
        }
    }

    /// `(candidates, visible, hiz-occluded)` of the primary camera's most
    /// recent completed stats readback. `occluded` counts the commands the HiZ occlusion test
    /// dropped this frame.
    pub fn last_stats(&self) -> Option<(u32, u32, u32)> {
        self.last_stats
    }

    /// Post-cull truth of the primary camera's most recent completed command
    /// readback (one frame of delay): the commands the GPU cull actually emitted last
    /// frame, their index sum and the `(shader, buffer)` batches that
    /// emitted ≥ 1 command. `None` until the first readback completes.
    /// NOT consumed yet — the infobox wiring is the next change (keep
    /// `scene_visible` as-is).
    pub fn last_drawn(&self) -> Option<DrawnFrame> {
        self.last_drawn
    }

    /// Visible sun-shadow caster commands summed over the cascades
    /// (`r_speeds`; one frame of readback delay).
    pub fn last_shadow_visible_total(&self) -> u32 {
        self.last_shadow_stats
            .iter()
            .filter_map(|s| s.map(|(_, visible, _)| visible))
            .sum()
    }
}

/// CPU mirror of `scene_meta` rows `[0, high_water)` — exactly the bytes
/// [`crate::gpu_scene::GpuScene::sync_gpu`] uploads (dead slots zeroed).
fn cpu_meta_image(scene: &GpuScene) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(scene.slot_high_water() as usize * std::mem::size_of::<SceneMetaGpu>());
    for slot in 0..scene.slot_high_water() {
        let row = if scene.is_live(slot) {
            scene.entry(slot).meta
        } else {
            SceneMetaGpu::zeroed()
        };
        out.extend_from_slice(bytemuck::bytes_of(&row));
    }
    out
}

/// CPU mirror of the `scene_geo` rows.
fn cpu_geo_image(scene: &GpuScene) -> Vec<u8> {
    let mut out =
        Vec::with_capacity(scene.persistent_geos().len() * std::mem::size_of::<SceneGeoGpu>());
    for geo in scene.persistent_geos() {
        out.extend_from_slice(bytemuck::bytes_of(&geo.gpu));
    }
    out
}

/// Render-death signature: the provisional prepass dispatch found at least one
/// frustum-visible geo, but the occlusion re-check that re-ran the same run
/// wrote none. A frame whose frustum is empty (`prepass_visible == 0` — the
/// camera faces the sky) is healthy, not dead.
fn cull_death_signature(prepass_visible: u32, visible: u32, occluded: u32) -> bool {
    prepass_visible > 0 && visible == 0 && occluded == 0
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Log the post-mortem dump: stats, params, positions, arena contents and the
/// GPU-vs-CPU comparison of the scene arrays.
fn log_dump(dump: &DumpState) {
    let data = dump
        .staging
        .slice(..)
        .get_mapped_range()
        .expect("dump staging map");
    let at = |label: &str| -> &[u8] {
        dump.ranges
            .iter()
            .find(|(name, _, _)| *name == label)
            .map(|&(_, off, len)| &data[off as usize..(off + len) as usize])
            .unwrap_or(&[])
    };
    let words = |label: &str| -> Vec<u32> {
        at(label)
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    };

    let stats = words("stats");
    log::error!(
        "[cull-dump] slot {}: stats [candidates {}, visible {}, occluded {}, prepass {}], group_bases {:?}",
        dump.slot,
        stats.first().copied().unwrap_or(0),
        stats.get(1).copied().unwrap_or(0),
        stats.get(2).copied().unwrap_or(0),
        stats.get(3).copied().unwrap_or(0),
        &words("group_bases")[..2.min(words("group_bases").len())],
    );

    let params_bytes = at("params");
    let params_stride = params_bytes.len() / PARAM_SLOTS.max(1);
    for slot in 0..PARAM_SLOTS {
        let Some(bytes) = params_bytes.get(slot * params_stride..(slot + 1) * params_stride) else {
            continue;
        };
        let f = |off: usize| -> f32 {
            f32::from_le_bytes(bytes[off..off + 4].try_into().expect("params slice"))
        };
        let u = |off: usize| -> u32 {
            u32::from_le_bytes(bytes[off..off + 4].try_into().expect("params slice"))
        };
        let rows = view_proj_rows(bytes);
        log::error!(
            "[cull-dump] params[{slot}]: view_proj rows {:.3?} {:.3?} {:.3?} {:.3?}, camera {:.2?}, \
             stream {}, geo_count {}, group_base {}, hiz_mips {}, recheck {}, shadow {}",
            rows[0],
            rows[1],
            rows[2],
            rows[3],
            [f(64), f(68), f(72)],
            u(80),
            u(84),
            u(88),
            u(100),
            u(104),
            u(108),
        );
    }

    let positions = words("positions");
    let geo_words = words("geo");
    let geo_count = geo_words.len() / 8;
    let out_of_range = positions.iter().filter(|&&p| p >= geo_count as u32).count();
    log::error!(
        "[cull-dump] positions: {} entries, out-of-range {}, first {:?}",
        positions.len(),
        out_of_range,
        &positions[..16.min(positions.len())],
    );

    let arena_words = words("arena");
    let commands = arena_words.chunks_exact(5).count();
    let nonzero = arena_words
        .chunks_exact(5)
        .filter(|cmd| cmd[0] != 0 || cmd[1] != 0)
        .count();
    let first_nonzero: Vec<[u32; 5]> = arena_words
        .chunks_exact(5)
        .filter(|cmd| cmd[0] != 0 || cmd[1] != 0)
        .take(6)
        .map(|cmd| [cmd[0], cmd[1], cmd[2], cmd[3], cmd[4]])
        .collect();
    log::error!(
        "[cull-dump] arena: {nonzero}/{commands} commands nonzero (index_count, instance_count, \
         first_index, base_vertex, first_instance), first: {:?}",
        first_nonzero,
    );

    compare_gpu_rows("scene_meta", at("meta"), &dump.cpu_meta, 128, |row| {
        let f = |off: usize| -> f32 {
            f32::from_le_bytes(row[off..off + 4].try_into().expect("meta row"))
        };
        let u = |off: usize| -> u32 { u32::from_le_bytes(row[off..off + 4].try_into().unwrap()) };
        // SceneMetaGpu: model 0..64, material_data 64..80, bounds_min 80..92,
        // aux 92..96, bounds_max 96..108, face_geo_start 108, count 112,
        // layer_mask 116, flags 120.
        format!(
            "bounds [{:.2} {:.2} {:.2}]-[{:.2} {:.2} {:.2}], flags {:#x}, layer {:#x}, geos {}..+{}",
            f(80),
            f(84),
            f(88),
            f(96),
            f(100),
            f(104),
            u(120),
            u(116),
            u(108),
            u(112),
        )
    });
    compare_gpu_rows("scene_geo", at("geo"), &dump.cpu_geo, 32, |row| {
        let u = |off: usize| -> u32 { u32::from_le_bytes(row[off..off + 4].try_into().unwrap()) };
        // SceneGeoGpu: first_index 0, index_count 4, base_vertex 8 (i32),
        // buffer_id 12, batch_key 16, face 20, slot 24, cmd_index 28.
        format!(
            "first_index {}, index_count {}, base_vertex {}, buffer {}, batch {}, slot {}, cmd {}",
            u(0),
            u(4),
            u(8) as i32,
            u(12),
            u(16),
            u(24),
            u(28),
        )
    });

    drop(data);
    dump.staging.unmap();
}

/// Compare one GPU row array against its CPU mirror; on a mismatch log the
/// hash, the first differing row and both decoded versions.
fn compare_gpu_rows(
    label: &str,
    gpu: &[u8],
    cpu: &[u8],
    row_size: usize,
    decode: impl Fn(&[u8]) -> String,
) {
    let match_msg = || format!("{label}: gpu {:016x}, cpu {:016x}", fnv1a(gpu), fnv1a(cpu));
    if gpu.len() != cpu.len() {
        log::error!("[cull-dump] {label}: LENGTH differs — {}", match_msg());
        return;
    }
    if gpu == cpu {
        log::error!("[cull-dump] {label}: MATCH {}", match_msg());
        return;
    }
    let first = gpu
        .chunks_exact(row_size)
        .zip(cpu.chunks_exact(row_size))
        .position(|(g, c)| g != c)
        .unwrap_or(0);
    let (g, c) = (
        &gpu[first * row_size..(first + 1) * row_size],
        &cpu[first * row_size..(first + 1) * row_size],
    );
    log::error!(
        "[cull-dump] {label}: DIFFER {} — first differing row {first}: gpu {}, cpu {}",
        match_msg(),
        decode(g),
        decode(c),
    );
}

/// Decode the first 64 bytes of a params slot — `CullParams::view_proj`,
/// stored column-major like glam's `to_cols_array_2d` — into rows for
/// logging. Reading columns as if they were rows printed a matrix mixing
/// viewport fields and camera position into the last elements.
fn view_proj_rows(bytes: &[u8]) -> [[f32; 4]; 4] {
    let f = |r: usize, c: usize| -> f32 {
        let off = (c * 4 + r) * 4;
        f32::from_le_bytes(bytes[off..off + 4].try_into().expect("view_proj slice"))
    };
    [
        [f(0, 0), f(0, 1), f(0, 2), f(0, 3)],
        [f(1, 0), f(1, 1), f(1, 2), f(1, 3)],
        [f(2, 0), f(2, 1), f(2, 2), f(2, 3)],
        [f(3, 0), f(3, 1), f(3, 2), f(3, 3)],
    ]
}

/// One-line plan summary for the dump context.
fn dump_plan_summary(plan: &CommandGroups) {
    for (i, group) in plan.groups().iter().enumerate() {
        log::error!(
            "[cull-dump] plan group[{i}]: stream {} shader {} buffer {} family {:#x} page {} cmds {}..+{}",
            u32::from(i >= plan.opaque_groups),
            group.shader,
            group.buffer_id,
            group.family,
            group.page,
            group.cmd_offset,
            group.cmd_count,
        );
    }
}

/// Per-frame CPU-mirror sanity: finite bounds, geo/slot wiring intact, every
/// drawable geo holding a command index, the plan's runs covering exactly the
/// drawable geos. Cheap (a few hundred rows); logs only when a violation
/// appears or changes. Catching the mirror-side corruption of the black-frame
/// bug on the frame it happens.
fn validate_scene_mirror(scene: &GpuScene, plan: &CommandGroups) {
    let mut problems: Vec<String> = Vec::new();
    let geos = scene.persistent_geos();
    for slot in scene.live_slots() {
        let entry = scene.entry(slot);
        let meta = &entry.meta;
        let finite = meta
            .bounds_min
            .iter()
            .chain(meta.bounds_max.iter())
            .all(|v| v.is_finite());
        if !finite {
            problems.push(format!("slot {slot}: non-finite bounds {meta:?}"));
            continue;
        }
        let start = meta.face_geo_start as usize;
        let count = meta.face_geo_count as usize;
        if start + count > geos.len() {
            problems.push(format!(
                "slot {slot}: geo range {start}..+{count} exceeds {} geos",
                geos.len()
            ));
        }
    }
    let mut drawable = 0usize;
    for (gi, geo) in geos.iter().enumerate() {
        if geo.gpu.index_count == 0 {
            continue;
        }
        drawable += 1;
        if geo.gpu.cmd_index == u32::MAX {
            problems.push(format!("geo {gi}: drawable but cmd_index unset"));
        }
        if !scene.is_live(geo.gpu.slot) {
            problems.push(format!(
                "geo {gi}: index_count {} on dead slot {}",
                geo.gpu.index_count, geo.gpu.slot
            ));
        }
    }
    let planned: usize = plan
        .groups()
        .iter()
        .map(|group| group.cmd_count as usize)
        .sum();
    if planned != drawable {
        problems.push(format!(
            "plan holds {planned} commands for {drawable} drawable geos"
        ));
    }
    static LAST: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);
    let key = (!problems.is_empty()).then(|| problems.join("; "));
    let mut last = LAST.lock().expect("validate mirror lock");
    if *last != key {
        if let Some(key) = &key {
            log::error!("[gpu-cull] scene mirror invalid: {key}");
        }
        *last = key;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu_scene::{SceneBin, SceneRecord};
    use crate::mesh_allocator::MeshHandle as GpuMeshHandle;
    use deerpunk_engine_common::resource::mesh_handle::MeshHandle;

    fn record(shader: u32, flags: u32, bins: &[SceneBin]) -> SceneRecord<'_> {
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
                [5.0, 6.0, 7.0, 1.0],
            ],
            bounds: crate::aabb::Aabb::from_min_max(
                glam::Vec3::splat(-1.0),
                glam::Vec3::splat(1.0),
            ),
            entity_id: 42,
            flags,
            family: crate::gpu_scene::FAMILY_STATIC,
            bins,
        }
    }

    /// Record in a non-static family (skinned palette / terrain splat id).
    fn family_record(shader: u32, flags: u32, family: u32, bins: &[SceneBin]) -> SceneRecord<'_> {
        let mut rec = record(shader, flags, bins);
        rec.family = family;
        rec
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

    fn two_bins() -> [SceneBin; 2] {
        [
            SceneBin {
                first_index: 0,
                index_count: 0,
                face: 0,
            },
            SceneBin {
                first_index: 6,
                index_count: 30,
                face: 1,
            },
        ]
    }

    fn one_bin() -> [SceneBin; 1] {
        [SceneBin {
            first_index: 0,
            index_count: 0,
            face: 0,
        }]
    }

    #[test]
    fn cull_params_match_the_wgsl_struct() {
        assert_eq!(std::mem::size_of::<CullParams>(), 112);
        // The uniform dynamic offsets address whole params structs.
        assert_eq!(std::mem::size_of::<CullParams>() % 16, 0);
    }

    #[test]
    fn dump_decodes_view_proj_rows_from_columns() {
        // Columns are stored consecutively (glam `to_cols_array_2d`); the
        // dump must transpose them into rows, or the last element of a row
        // reads the next column's first element (in the live dump that mixed
        // viewport fields and camera x into the matrix).
        let cols: [[f32; 4]; 4] = [
            [1.0, 2.0, 3.0, 4.0],
            [5.0, 6.0, 7.0, 8.0],
            [9.0, 10.0, 11.0, 12.0],
            [13.0, 14.0, 15.0, 16.0],
        ];
        let mut bytes = [0u8; 64];
        for (c, col) in cols.iter().enumerate() {
            for (r, v) in col.iter().enumerate() {
                bytes[(c * 4 + r) * 4..(c * 4 + r + 1) * 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        assert_eq!(
            view_proj_rows(&bytes),
            [
                [1.0, 5.0, 9.0, 13.0],
                [2.0, 6.0, 10.0, 14.0],
                [3.0, 7.0, 11.0, 15.0],
                [4.0, 8.0, 12.0, 16.0],
            ]
        );
    }

    #[test]
    fn cull_wgsl_parses_and_validates() {
        let module = naga::front::wgsl::parse_str(CULL_WGSL).expect("parse cull.wgsl");
        let _ = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .expect("validate cull.wgsl");
    }

    /// The false render-death this keys on: a healthy camera whose frustum
    /// holds no drawable geo (sky-facing) still reads `candidates > 0` from
    /// the pre-frustum counter, so the detector must not treat that as death.
    /// Only a re-check that drops geometry the prepass drew is the bug.
    #[test]
    fn death_signature_needs_a_drawn_prepass() {
        // Sky-facing: pre-frustum candidates exist, the prepass drew none.
        assert!(!cull_death_signature(0, 0, 0));
        // Healthy: the prepass drew and the re-check kept (or HiZ-dropped) them.
        assert!(!cull_death_signature(190, 190, 0));
        assert!(!cull_death_signature(190, 150, 40));
        // Death: the prepass drew, the re-check wrote nothing.
        assert!(cull_death_signature(190, 0, 0));
    }

    /// Opaque groups sort before the transparent one; a group's commands are
    /// contiguous and a geo's command index is its offset inside its run.
    #[test]
    fn groups_sort_by_stream_shader_buffer() {
        let mut scene = GpuScene::new();
        let a = scene.insert(record(7, 0, &two_bins())).unwrap();
        scene.resolve(a, handle(2, 0, 100));
        let b = scene.insert(record(7, 0, &one_bin())).unwrap();
        scene.resolve(b, handle(3, 0, 100));
        let c = scene
            .insert(record(7, SCENE_FLAG_TRANSPARENT, &one_bin()))
            .unwrap();
        scene.resolve(c, handle(2, 0, 100));

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);

        assert_eq!(
            plan.groups(),
            &[
                CommandGroup {
                    shader: 7,
                    buffer_id: 2,
                    family: 0,
                    page: 0,
                    cmd_offset: 0,
                    cmd_count: 2,
                    index_count: 130,
                    byte_offset: 0,
                },
                CommandGroup {
                    shader: 7,
                    buffer_id: 3,
                    family: 0,
                    page: 0,
                    cmd_offset: 2,
                    cmd_count: 1,
                    index_count: 100,
                    byte_offset: 2 * INDIRECT_CMD_SIZE,
                },
                CommandGroup {
                    shader: 7,
                    buffer_id: 2,
                    family: 0,
                    page: 0,
                    cmd_offset: 3,
                    cmd_count: 1,
                    index_count: 100,
                    byte_offset: 3 * INDIRECT_CMD_SIZE,
                },
            ]
        );
        assert_eq!(plan.run(STREAM_OPAQUE).len(), 2);
        assert_eq!(plan.run(STREAM_TRANSPARENT).len(), 1);
        assert_eq!(plan.run_base(STREAM_OPAQUE), 0);
        assert_eq!(plan.run_base(STREAM_TRANSPARENT), 3);
        // Arena order a(2 geos), b, c: opaque run fills 0..3, c is the first
        // command of the transparent run.
        assert_eq!(plan.cmd_indices(), &[0, 1, 2, 0]);
        // The c commands' arena index is `group_base + cmd_index = 3 + 0`.
        // The first build's marks covered the same rows; a stable rebuild
        // queues nothing new.
        let dirty_after_first_build = scene.dirty_bytes();
        plan.build(&mut scene, 0, |_| 0);
        assert_eq!(scene.dirty_bytes(), dirty_after_first_build);
    }

    #[test]
    fn material_pages_partition_commands_and_invalidate_the_plan() {
        let mut scene = GpuScene::new();
        let bins = one_bin();
        let mut rec = record(7, 0, &bins);
        rec.material_id = 2;
        let a = scene.insert(rec).unwrap();
        rec.material_id = 1;
        let b = scene.insert(rec).unwrap();
        let c = scene.insert(rec).unwrap();
        for slot in [a, b, c] {
            scene.resolve(slot, handle(2, 0, 100));
        }

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 1, |row| row);
        let page_ranges = |plan: &CommandGroups| {
            plan.run(STREAM_OPAQUE)
                .iter()
                .map(|group| (group.page, group.cmd_offset, group.cmd_count))
                .collect::<Vec<_>>()
        };
        assert_eq!(page_ranges(&plan), [(1, 0, 2), (2, 2, 1)]);
        assert_eq!(plan.cmd_indices(), &[2, 0, 1]);

        // Assigning another row of the same shader can change the bind page.
        assert!(scene.update_material(c, 2, 7, false));
        plan.build(&mut scene, 1, |row| row);
        assert_eq!(page_ranges(&plan), [(1, 0, 1), (2, 1, 2)]);
        assert_eq!(plan.cmd_indices(), &[1, 0, 2]);

        // A new page mapping must invalidate the cache even at the same scene epoch.
        plan.build(&mut scene, 2, |row| 3 - row);
        assert_eq!(page_ranges(&plan), [(1, 0, 2), (2, 2, 1)]);
        assert_eq!(plan.cmd_indices(), &[0, 2, 1]);
    }

    /// A transparent group touched FIRST (scratch order interleaves the
    /// streams): the run boundary and the opaque command total must come
    /// from the sorted order. With them read from the first-touch scratch,
    /// the transparent run looked empty (base 0) and both streams wrote the
    /// same arena positions — the shadow-map flicker.
    #[test]
    fn transparent_first_touch_keeps_run_boundary_sorted() {
        let mut scene = GpuScene::new();
        let c = scene
            .insert(record(7, SCENE_FLAG_TRANSPARENT, &one_bin()))
            .unwrap();
        scene.resolve(c, handle(4, 0, 100));
        let a = scene.insert(record(7, 0, &two_bins())).unwrap();
        scene.resolve(a, handle(2, 0, 100));
        let b = scene.insert(record(7, 0, &one_bin())).unwrap();
        scene.resolve(b, handle(3, 0, 100));

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);

        // Sorted groups: a (opaque, 2 cmds), b (opaque, 1), c (transparent, 1).
        assert_eq!(plan.run(STREAM_OPAQUE).len(), 2);
        assert_eq!(plan.run(STREAM_TRANSPARENT).len(), 1);
        assert_eq!(plan.run_base(STREAM_OPAQUE), 0);
        assert_eq!(plan.run_base(STREAM_TRANSPARENT), 3);
        // Arena order c(1 geo), a(2 geos), b(1 geo): the transparent run
        // starts at 0, the opaque run fills 0..3.
        assert_eq!(plan.cmd_indices(), &[0, 0, 1, 2]);
    }

    /// A stable scene rebuilds to the same plan and queues no row.
    #[test]
    fn rebuilds_are_stable_and_queue_nothing() {
        let mut scene = GpuScene::new();
        let a = scene.insert(record(7, 0, &two_bins())).unwrap();
        scene.resolve(a, handle(2, 0, 100));
        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);
        let first = plan.cmd_indices().to_vec();
        let dirty_after_first = scene.dirty_bytes();

        plan.build(&mut scene, 0, |_| 0);
        assert_eq!(plan.cmd_indices(), &first);
        assert_eq!(scene.dirty_bytes(), dirty_after_first);
        // Same epoch: the plan is not rebuilt at all.
        plan.build(&mut scene, 0, |_| 0);
        assert_eq!(scene.dirty_bytes(), dirty_after_first);
    }

    /// Growing one group shifts only the groups after it, and only their
    /// moved geos queue rows.
    #[test]
    fn membership_changes_dirty_only_moved_geos() {
        let mut scene = GpuScene::new();
        let a = scene.insert(record(7, 0, &two_bins())).unwrap();
        scene.resolve(a, handle(2, 0, 100));
        let b = scene.insert(record(7, 0, &one_bin())).unwrap();
        scene.resolve(b, handle(3, 0, 100));
        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);
        assert_eq!(plan.cmd_indices(), &[0, 1, 2]);

        // Same group as a, later in the arena: takes commands 2 and 3, b's
        // single command moves to 4.
        let d = scene.insert(record(7, 0, &two_bins())).unwrap();
        scene.resolve(d, handle(2, 200, 100));
        // d's meta row joins a and b's pending inserts: meta rows [0,3); geo
        // rows 0..5 — resolve queued every row, build's marks add none.
        let dirty_from_insert = scene.dirty_bytes();
        assert_eq!(
            dirty_from_insert,
            (
                3 * std::mem::size_of::<SceneMetaGpu>(),
                5 * std::mem::size_of::<SceneGeoGpu>()
            )
        );
        plan.build(&mut scene, 0, |_| 0);

        assert_eq!(plan.cmd_indices(), &[0, 1, 4, 2, 3]);
        // No transparent slot in this scene: an empty run has base 0.
        assert_eq!(plan.run_base(STREAM_TRANSPARENT), 0);
        // b's move and d's assignments fall inside the range insert/resolve
        // already queued: nothing new is queued.
        assert_eq!(scene.dirty_bytes(), dirty_from_insert);
    }

    /// Unresolved geos and resolved-but-empty meshes hold no command and no
    /// group; hidden slots keep their commands (the GPU cull drops them).
    #[test]
    fn groups_without_resolved_geos_are_absent() {
        let mut scene = GpuScene::new();
        let unresolved = scene.insert(record(9, 0, &one_bin())).unwrap();
        let empty = scene.insert(record(9, 0, &one_bin())).unwrap();
        scene.resolve(empty, handle(4, 0, 0));
        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);

        assert!(plan.groups().is_empty());
        assert!(plan.cmd_indices().iter().all(|&cmd| cmd == u32::MAX));
        let unresolved_start = scene.entry(unresolved).meta.face_geo_start as usize;
        assert_eq!(plan.cmd_indices()[unresolved_start], u32::MAX);
        // Visibility changes rebuild the plan but keep the (empty) membership.
        let dirty_before = scene.dirty_bytes();
        scene.set_hidden(empty, true);
        plan.build(&mut scene, 0, |_| 0);
        assert!(plan.groups().is_empty());
        assert_eq!(scene.dirty_bytes(), dirty_before);
    }

    /// Families join the group key: statics share family 0, a skinned palette
    /// and a terrain splat material are groups of their own — sorted after the
    /// same `(stream, shader, buffer)` prefix, so binds change as little as
    /// possible. A family change re-keys the slot into another group.
    #[test]
    fn families_group_skinned_and_terrain_slots() {
        use crate::gpu_scene::{
            FAMILY_SKINNED, FAMILY_STATIC, FAMILY_TERRAIN, SHADER_TERRAIN_SPLAT,
        };

        let mut scene = GpuScene::new();
        // Two statics (family 0) and one skinned slot on the same shader and
        // slab, then a terrain splat slot under the built-in shader sentinel.
        let a = scene.insert(record(7, 0, &one_bin())).unwrap();
        scene.resolve(a, handle(2, 0, 100));
        let b = scene.insert(record(7, 0, &one_bin())).unwrap();
        scene.resolve(b, handle(2, 100, 100));
        let mob = scene
            .insert(family_record(
                7,
                crate::gpu_scene::SCENE_FLAG_SKINNED,
                FAMILY_SKINNED | 3,
                &one_bin(),
            ))
            .unwrap();
        scene.resolve(mob, handle(2, 200, 100));
        let other_palette = scene
            .insert(family_record(7, 0, FAMILY_SKINNED | 4, &one_bin()))
            .unwrap();
        scene.resolve(other_palette, handle(2, 300, 100));
        let ground = scene
            .insert(family_record(
                SHADER_TERRAIN_SPLAT,
                0,
                FAMILY_TERRAIN | 1,
                &one_bin(),
            ))
            .unwrap();
        scene.resolve(ground, handle(2, 400, 100));

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);

        // Arena order a, b, mob, other_palette, ground; all opaque. Families
        // sort last: the shared statics take commands 0..2, each palette its
        // own group, the terrain splat its own (shader differs anyway).
        let groups = plan.groups();
        assert_eq!(groups.len(), 4);
        assert_eq!(
            groups
                .iter()
                .map(|g| (g.shader, g.family))
                .collect::<Vec<_>>(),
            &[
                (7, FAMILY_STATIC),
                (7, FAMILY_SKINNED | 3),
                (7, FAMILY_SKINNED | 4),
                (SHADER_TERRAIN_SPLAT, FAMILY_TERRAIN | 1),
            ]
        );
        assert_eq!(
            groups.iter().map(|g| g.cmd_count).collect::<Vec<_>>(),
            &[2, 1, 1, 1]
        );
        // All groups here are in the opaque run (run base 0): a geo's command
        // index is its offset inside the run, in arena order.
        assert_eq!(plan.cmd_indices(), &[0, 1, 2, 3, 4]);

        // Stable rebuild: same plan, nothing queued.
        let dirty = scene.dirty_bytes();
        plan.build(&mut scene, 0, |_| 0);
        assert_eq!(scene.dirty_bytes(), dirty);

        // A palette change re-keys the slot into the other palette's group.
        let epoch_before = scene.epoch();
        assert!(scene.update_family(mob, FAMILY_SKINNED | 4));
        assert!(scene.epoch() > epoch_before);
        plan.build(&mut scene, 0, |_| 0);
        let groups = plan.groups();
        assert_eq!(groups.len(), 3, "palettes 3 and 4 merged with 3 gone");
        assert_eq!(
            groups.iter().map(|g| g.family).collect::<Vec<_>>(),
            &[FAMILY_STATIC, FAMILY_SKINNED | 4, FAMILY_TERRAIN | 1]
        );
        // mob's geo moved into the palette-4 group: a, b, other_palette, mob,
        // ground in arena order, still one opaque run.
        assert_eq!(plan.cmd_indices(), &[0, 1, 2, 3, 4]);
    }

    #[test]
    fn flat_ring_index_separates_cameras_and_rings() {
        assert_eq!(ring_index(0, 0), 0);
        assert_eq!(ring_index(0, 1), 1);
        assert_eq!(ring_index(1, 0), FRAME_RING_SLOTS);
        assert_eq!(
            ring_index(MAX_CAMERAS - 1, FRAME_RING_SLOTS - 1),
            MAX_CAMERAS * FRAME_RING_SLOTS - 1
        );
    }

    /// A camera draws exactly the groups of `run(stream)`: opaque groups in
    /// the opaque pass, transparent ones in the transparent pass. A stream
    /// with no groups has an empty run and encodes nothing.
    #[test]
    fn camera_streams_select_their_groups() {
        let mut scene = GpuScene::new();
        let opaque = scene.insert(record(7, 0, &one_bin())).unwrap();
        scene.resolve(opaque, handle(2, 0, 100));
        let transparent = scene
            .insert(record(7, SCENE_FLAG_TRANSPARENT, &one_bin()))
            .unwrap();
        scene.resolve(transparent, handle(3, 0, 100));

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);

        let opaque_run = plan.run(STREAM_OPAQUE);
        let transparent_run = plan.run(STREAM_TRANSPARENT);
        assert_eq!(opaque_run.len(), 1);
        assert_eq!(opaque_run[0].buffer_id, 2);
        assert_eq!(transparent_run.len(), 1);
        assert_eq!(transparent_run[0].buffer_id, 3);
        // The runs tile the plan: no group is drawn twice or skipped.
        assert_eq!(
            opaque_run.len() + transparent_run.len(),
            plan.groups().len()
        );
        // Disjoint command ranges, one indirect call per group.
        assert_eq!(
            opaque_run[0].cmd_offset + opaque_run[0].cmd_count,
            transparent_run[0].cmd_offset
        );

        // A scene with no transparent slot: the transparent run is empty, so
        // the transparent dispatch and pass are skipped entirely.
        let mut scene = GpuScene::new();
        let only = scene.insert(record(7, 0, &one_bin())).unwrap();
        scene.resolve(only, handle(2, 0, 100));
        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);
        assert!(plan.run(STREAM_TRANSPARENT).is_empty());
        assert_eq!(plan.run_base(STREAM_TRANSPARENT), 0);
        // ... and an empty scene encodes nothing at all.
        let mut scene = GpuScene::new();
        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);
        assert!(plan.run(STREAM_OPAQUE).is_empty() && plan.run(STREAM_TRANSPARENT).is_empty());
    }
}

impl RenderFeature for GpuCull {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::GPU_CULL;

    fn prepare(r: &mut Renderer, _ctx: &mut FrameCtx<'_>) {
        // Per-frame draw plan over the geos. A rebuild writes each geo's
        // command index into the mirror; sync it so the GPU `scene_geo`
        // array matches the plan before this camera's cull dispatch. Stable
        // scenes reuse the plan and queue nothing (the sync is then a no-op).
        let materials = &r.material_allocator;
        r.gpu_cull.plan.build(
            &mut r.scene,
            materials.pages_generation(),
            |row| materials.page_for(row),
        );
        {
            static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = r.gpu_cull.plan.run(STREAM_OPAQUE).len() as u32;
            let t = r.gpu_cull.plan.run(STREAM_TRANSPARENT).len() as u32;
            let key = u64::from(n)
                | (u64::from(t) << 16)
                | (u64::from(r.scene.persistent_geo_count() as u32) << 32);
            let prev = LAST.swap(key, std::sync::atomic::Ordering::Relaxed);
            if prev != key {
                log::info!(
                    "[gpu-cull] plan changed: opaque {n} groups, transparent {t} groups, geos {}",
                    r.scene.persistent_geo_count(),
                );
            }
        }
        validate_scene_mirror(&r.scene, &r.gpu_cull.plan);
        r.scene_sync_and_bind();
    }

    fn enabled(_pass: ForwardPass, _r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // No passes: the executor never asks.
        false
    }

    fn encode(
        _pass: ForwardPass,
        _r: &mut Renderer,
        _ctx: &mut FrameCtx<'_>,
        _enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        // No passes: nothing to encode (the token proves the executor called).
    }
}
