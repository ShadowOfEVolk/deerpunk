//! GPU scene: persistent slots for everything the mesh pass draws.
//!
//! One slot is one scene object. Its [`SceneMetaGpu`] row — model, material,
//! world bounds, layer mask, flags — lives in the `scene_meta` storage buffer
//! that mesh shaders read as `mesh_uniform_slots[slot]`: the `first_instance` of
//! a draw is the slot index, so a frame where nothing moves rewrites no
//! per-draw data. The index ranges a slot draws (one per mesh face bin) are its
//! geos in `scene_geo`, resolved to GPU ranges once the mesh is uploaded.
//!
//! [`GpuScene`] keeps the CPU mirror the cull / batch / upload helpers read and
//! tracks changed rows as dirty ranges; [`GpuScene::sync_gpu`] uploads only
//! those. Slots live as long as their object does — statics, skinned meshes
//! (`SCENE_FLAG_SKINNED`, palette in `aux`) and terrain splats alike.

use std::borrow::Cow;
use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
use deerpunk_engine_common::components::draw_fx::{DrawFx, BATCH_KEY_SHADER_MASK};
#[cfg(test)]
use deerpunk_engine_common::components::draw_fx::{BATCH_KEY_ADDITIVE, BATCH_KEY_BLENDED};
use deerpunk_engine_common::material::ShaderId;
use deerpunk_engine_common::resource::mesh_handle::MeshHandle;

use crate::aabb::Aabb;
use crate::mesh_allocator::MeshHandle as GpuMeshHandle;

/// Id of a scene slot: its index in `scene_meta` and the `first_instance` of its draws.
pub type SceneSlot = u32;

/// Slot is not drawn.
pub const SCENE_FLAG_HIDDEN: u32 = 1 << 0;
/// Slot draws in the transparent stream (depth write off).
pub const SCENE_FLAG_TRANSPARENT: u32 = 1 << 1;
/// Slot is a skinned mesh: skinned vertex layout, bone palette in `aux`,
/// one bind family per palette.
pub const SCENE_FLAG_SKINNED: u32 = 1 << 2;
/// Per-draw `DrawFx` override present (`draw_fx` word, bit 31 of the packed
/// value): the shaders multiply the slot's `draw_fx` RGBA over the output and
/// the batch key carries the blended bit.
pub const SCENE_FLAG_DRAW_FX: u32 = 1 << 3;

/// Scene slot shader sentinel: the built-in terrain splat pass
/// (`ShaderSources.terrain_splat`, private group 1 per splat material).
/// Registry shader ids are small indices, so the top of the range is free.
pub const SHADER_TERRAIN_SPLAT: ShaderId = u32::MAX;

/// Kind bits of a packed [`SceneRecord::family`]: what a group's draws need
/// bound per slot beyond the pass-constant groups.
pub const FAMILY_KIND_SHIFT: u32 = 30;
/// Static family: uses the shared scene globals and the draw's texture page.
pub const FAMILY_STATIC: u32 = 0;
/// Skinned family: key = bone palette handle; the mesh pass binds that
/// palette's skinned group 0 before the group's multi-draw.
pub const FAMILY_SKINNED: u32 = 1 << FAMILY_KIND_SHIFT;
/// Terrain splat family: key = interned splat material id (`renderer/features/terrain_splat.rs`);
/// the mesh pass binds the material's five splat textures as group 1.
pub const FAMILY_TERRAIN: u32 = 2 << FAMILY_KIND_SHIFT;

/// Kind of a packed family: `0` static, `1` skinned, `2` terrain splat.
#[inline]
pub fn family_kind(family: u32) -> u32 {
    family >> FAMILY_KIND_SHIFT
}

/// Key below the kind bits: palette handle / splat material id.
#[inline]
pub fn family_key(family: u32) -> u32 {
    family & !(3u32 << FAMILY_KIND_SHIFT)
}

/// Whether a packed family is the skinned kind (bone-palette group 0).
#[inline]
fn is_skinned(family: u32) -> bool {
    family_kind(family) == family_kind(FAMILY_SKINNED)
}

/// `SCENE_FLAG_SKINNED` when the family is skinned, else 0 (meta flags).
#[inline]
fn skinned_flag(family: u32) -> u32 {
    if is_skinned(family) {
        SCENE_FLAG_SKINNED
    } else {
        0
    }
}

/// The palette key a skinned family stores in `meta.aux` (`update_family`
/// semantics: the row's aux payload follows the family key); statics carry 0.
#[inline]
fn family_key_if_skinned(family: u32) -> u32 {
    if is_skinned(family) {
        family_key(family)
    } else {
        0
    }
}

/// Initial `scene_meta` capacity in slots; doubles when full.
const META_INITIAL: u32 = 1024;
/// Initial `scene_geo` capacity in records; doubles when full.
const GEO_INITIAL: u32 = 4096;

/// No GPU light grid result index (`material_data.w`).
pub const GRID_INDEX_NONE: u32 = u32::MAX;

const WHOLE_MESH: [SceneBin; 1] = [SceneBin {
    first_index: 0,
    index_count: 0,
    face: 0,
}];

/// One `scene_meta` row. Layout is `MeshObjectUniform` in
/// `internal://shaders/inc/mesh_uniform_slot.wgsl` (WGSL struct size 128).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SceneMetaGpu {
    /// Column-major world matrix.
    pub model: [[f32; 4]; 4],
    /// `x` = material row, `y` = submitter data (mining crack stage), `z` =
    /// `r_fullbright`, `w` reserved: the `MeshUniform.material_data` shaders read.
    pub material_data: [u32; 4],
    /// World-space AABB; what the cull tests.
    pub bounds_min: [f32; 3],
    /// Family payload: skinned slots carry the bone palette handle here;
    /// `0` for statics.
    pub aux: u32,
    pub bounds_max: [f32; 3],
    /// Geos of this slot: `scene_geo[face_geo_start..face_geo_start + face_geo_count]`.
    pub face_geo_start: u32,
    pub face_geo_count: u32,
    /// `render_layer` mask: which cameras may draw the slot.
    pub layer_mask: u32,
    /// `SCENE_FLAG_*` bits.
    pub flags: u32,
    /// Per-draw [`deerpunk_engine_common::components::DrawFx`] word (packed
    /// RGBA; bit 31 = present). `0` = no override — the shaders draw as if
    /// the component were absent.
    pub draw_fx: u32,
}

const _: () = assert!(std::mem::size_of::<SceneMetaGpu>() == 128);

/// One `scene_geo` record: an index range of one GPU mesh, ready for an
/// indirect command (`index_count, 1, first_index, base_vertex, first_instance = slot`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct SceneGeoGpu {
    /// Pool-absolute first index.
    pub first_index: u32,
    pub index_count: u32,
    pub base_vertex: i32,
    /// GPU slab (vertex / index buffer) the range lives in.
    pub buffer_id: u32,
    /// Shader the range draws with; indirect commands are grouped by it.
    pub batch_key: u32,
    /// Cardinal face `1..=6`; `0` is always drawn (see the mesh pass).
    pub face: u32,
    /// Scene slot the range belongs to: the `first_instance` of its command.
    pub slot: u32,
    /// Command index of this geo inside its stream's run, assigned each frame
    /// by [`crate::renderer::features::gpu_cull::CommandGroups`]; persistent
    /// geos only. The GPU cull writes its command to
    /// `arena[run_base + cmd_index]`.
    pub cmd_index: u32,
}

const _: () = assert!(std::mem::size_of::<SceneGeoGpu>() == 32);

/// A geo before and after its mesh is on the GPU.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SceneGeo {
    /// Mesh-relative first index.
    pub first_index: u32,
    /// Mesh-relative index count; `0` means the whole mesh.
    pub index_count: u32,
    /// Cardinal face; `0` is always drawn.
    pub face: u8,
    /// Stream metadata of the group this geo was filled from (multimesh
    /// only; `0` for plain records): the vertex byte offset within the mesh
    /// and the group's shader stride. Re-resolves ([`GpuScene::resolve`])
    /// recompute `base_vertex` from these, so a mask rewrite that refills the
    /// row from the stored group never loses them.
    pub vertex_offset: u32,
    /// Explicit shader stride; `0` = standard homogeneous (mesh vertex_size).
    pub vertex_stride: u32,
    /// GPU range; meaningful once the slot was resolved against a GPU handle.
    pub gpu: SceneGeoGpu,
}

/// Mesh-relative index range of one geo.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneBin {
    pub first_index: u32,
    /// `0` = whole mesh.
    pub index_count: u32,
    /// Cardinal face; `0` is always drawn.
    pub face: u8,
}

/// Merge adjacent bins that draw the same face and whose index ranges touch
/// or overlap, so one slot's draw list costs fewer indirect commands.
///
/// The merged range is `[a.first_index, max(end_a, end_b))`: with touching
/// ranges it covers exactly the two originals and nothing else; with
/// overlapping ranges it draws the overlap once instead of twice (same
/// triangles, so the image is unchanged for opaque draws; the overlap was
/// already double-submitted by whoever produced the bins).
///
/// Bins never merge across a gap (the skipped indices belong to another bin or
/// are deliberately skipped) or a face change, and `index_count == 0` (whole
/// mesh) never merges — its real range is only known at resolve time.
///
/// This runs at insert and is safe there: the cull tests each geo against its
/// slot's rows, so two same-face bins of one slot have identical per-frame
/// visibility (frustum/HiZ/face read the slot's box and the bin's face) and
/// merging them never changes what is drawn or culled — only the command
/// count. Multimesh groups are the opposite case (own visibility bit and box
/// each) and merge per frame instead; see [`GpuScene::write_multimesh_rows`].
///
/// `enabled == false` returns the input untouched, without allocating.
fn merge_bins(bins: &[SceneBin], enabled: bool) -> Cow<'_, [SceneBin]> {
    if !enabled || bins.len() < 2 {
        return Cow::Borrowed(bins);
    }
    let mut out: Vec<SceneBin> = Vec::with_capacity(bins.len());
    for &bin in bins {
        if let Some(prev) = out.last_mut() {
            let prev_end = prev.first_index + prev.index_count;
            let merges = prev.face == bin.face
                && prev.index_count != 0
                && bin.index_count != 0
                && bin.first_index >= prev.first_index
                && bin.first_index <= prev_end;
            if merges {
                let end = prev_end.max(bin.first_index + bin.index_count);
                prev.index_count = end - prev.first_index;
                continue;
            }
        }
        out.push(bin);
    }
    if out.len() == bins.len() {
        return Cow::Borrowed(bins);
    }
    Cow::Owned(out)
}

/// Everything a slot is created from.
#[derive(Clone, Copy)]
pub struct SceneRecord<'a> {
    pub mesh: MeshHandle,
    pub shader_id: ShaderId,
    /// Material row in the texture set's `materials` buffer.
    pub material_id: u32,
    /// Copied to `material_data.y`.
    pub uniform_aux: u32,
    /// The entity carries game-provided baked light (`MeshUniformAux`): the
    /// engine submits one GPU light grid sample at the slot transform each
    /// frame and writes the result index into `material_data.w`.
    pub grid_eligible: bool,
    pub layer_mask: u32,
    /// Column-major world matrix.
    pub model: [[f32; 4]; 4],
    /// World-space bounds.
    pub bounds: Aabb,
    /// Opaque id for consumers that keep state per object (game systems, logs).
    pub entity_id: u64,
    /// `SCENE_FLAG_*` bits other than `HIDDEN`.
    pub flags: u32,
    /// Packed per-slot bind family ([`FAMILY_STATIC`] / [`FAMILY_SKINNED`] /
    /// [`FAMILY_TERRAIN`]); part of the mesh pass's group key.
    pub family: u32,
    /// Index ranges the slot draws. Empty = the whole mesh, face 0.
    pub bins: &'a [SceneBin],
}

/// CPU mirror of one slot.
#[derive(Clone, Debug)]
pub struct SceneEntry {
    pub meta: SceneMetaGpu,
    /// Registry mesh: source of the vertex / index bytes.
    pub mesh: MeshHandle,
    pub shader_id: ShaderId,
    /// Packed per-slot bind family (see [`SceneRecord::family`]).
    pub family: u32,
    /// Request a GPU light grid sample at the slot transform.
    pub grid_eligible: bool,
    pub entity_id: u64,
    /// GPU handle the geos were resolved with. `None` until the first resolve,
    /// so the mesh pass re-resolves when a mesh is re-uploaded elsewhere.
    pub gpu_handle: Option<GpuMeshHandle>,
    /// `Some(owner)` = engine-managed row of multimesh slot `owner` (a
    /// material-carrier row). These rows are not logical slots: `entity_id`
    /// is `0` (the owner sweep removes them).
    pub group_of: Option<SceneSlot>,
    /// Multimesh slot only (see [`MultimeshState`]).
    pub multimesh: Option<MultimeshState>,
    /// The slot's shader draws blended WITHOUT the per-draw `DrawFx` (the
    /// shader's own transparent metadata). `DrawFx` ORs into this: the
    /// transparent stream flag is
    /// `base_transparent || DrawFx::is_blended(draw_fx)`, and clearing the fx
    /// restores the material's own routing.
    pub base_transparent: bool,
}

/// Bookkeeping of ONE multimesh slot: its per-group material-carrier rows and
/// the mask words the draw list was last built from.
///
/// The slot's draw list is its geo range (`face_geo_start..+face_geo_count`),
/// pre-reserved to one row per group at insert: row `g` holds group `g`'s
/// index range when its mask bit is set, a zeroed row when it is not. A mask
/// change rewrites that list in place ([`GpuScene::update_mask`]) — no rows
/// are created or removed, nothing is allocated.
///
/// With `r_merge_bins` on, [`GpuScene::update_mask`] coalesces the *visible*
/// runs into the run's head row and zeroes the rest (see
/// [`GpuScene::write_multimesh_rows`]). The reserved range and the row
/// positions stay the group's — only the non-empty rows change, so the cull
/// plan draws fewer commands. A coalesced row's head carrier culls on the
/// union of the run's boxes; an unmerged row keeps its group's own box.
#[derive(Clone, Debug)]
pub struct MultimeshState {
    /// The resolved groups, in group order — pre-reserved at insert
    /// (capacity = group count) and read-only afterwards;
    /// [`GpuScene::update_mask`] reads them to rewrite the draw list in place.
    pub groups: Vec<MultimeshGroup>,
    /// Material-carrier row slot per group, in group order (the carrier
    /// carries the group's material row for the mesh shaders AND its bbox as
    /// the cull target; its model mirrors the slot's).
    pub group_carriers: Vec<SceneSlot>,
    /// The mask words the list was last built from (u64, bit `g` = group `g`).
    pub mask: Vec<u64>,
    /// Revision of `mesh` a mixed-layout stream was rejected at (see
    /// `Renderer::resolve_multimesh_slot`). Lives on this ONE slot's state —
    /// dropped with it on removal and reset on a fresh insert — so a rejected
    /// group plan on a reveal/settle slot never poisons another slot that
    /// inserts the same content+revision. `None` = not rejected, or the
    /// revision moved (a repaired mesh re-validates once, then is rejected
    /// again).
    pub rejected_revision: Option<u64>,
}

/// One resolved submesh of a multimesh slot: index range + material. The
/// caller (scene sync) resolves materials once per group-array identity.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultimeshGroup {
    /// Mesh-relative index range (`index_count == 0` = to the end of the
    /// mesh); drawn with face `0` — submeshes carry no cardinal face.
    pub bin: SceneBin,
    /// Resolved GPU material row (`material_data.x` of the carrier row).
    pub material_row: u32,
    /// Resolved shader (the submesh's batch key and vertex layout).
    pub shader_id: ShaderId,
    /// The submesh's shader draws in the transparent stream (depth write off).
    pub transparent: bool,
    /// The submesh's world-space bbox: its carrier row culls against this,
    /// not the slot's union (each group is frustum- and HiZ-tested on its
    /// own box; see [`GpuScene::insert_multimesh`]).
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// Byte offset of the group's vertices within the mesh's vertex stream,
    /// aligned to the group stride. `0` for a standard homogeneous mesh.
    pub vertex_offset: u32,
    /// Bytes per vertex this group's shader reads (`#@vertex` stride). `0`
    /// means the standard homogeneous layout — the mesh's own vertex_size
    /// (and `vertex_offset` is then `0`); nonzero is an explicit shader
    /// stride for one group of a mixed-layout mesh.
    pub vertex_stride: u32,
}

/// One multimesh slot: `groups` are submeshes (index ranges into `mesh`, one
/// material each); `mask_words` gates them (`bit g` = group `g`). ONE slot id
/// comes back — one transform, one union-bounds broad phase, one draw list —
/// internally backed by `1 + groups.len()` meta rows (the identity row plus
/// one engine-managed carrier row per group, carrying the group's material
/// and bbox) and `groups.len()` pre-reserved geo rows (the draw list). Mask
/// changes rewrite the list in place ([`GpuScene::update_mask`]); the cull,
/// the mesh pass and the shadow pass treat the slot like any other
/// multi-geo slot, each geo culled through its group's bbox.
#[derive(Clone, Copy)]
pub struct MultimeshRecord<'a> {
    pub mesh: MeshHandle,
    /// Column-major world matrix (the entity's transform). Also bakes the
    /// groups' model-space bounds into world space (carrier rows and the
    /// slot's union) and is re-applied on every [`Self::update_transform`].
    pub model: [[f32; 4]; 4],
    /// Packed per-slot bind family: `FAMILY_STATIC`, or
    /// `FAMILY_SKINNED | palette` when the entity skins its vertices (a
    /// `SkinnedMesh3D` on the same entity carries the bone palette). The
    /// cull plan keys each draw on its carrier's family — the mesh pass
    /// picks the skinned vertex pipeline and binds the palette from it.
    pub family: u32,
    /// Uniform aux (`material_data.y`) on the parent and every carrier row
    /// (the game's baked-light probe value; 0 when the shader ignores it).
    pub aux: u32,
    /// Every row of this slot gets a GPU light grid result index
    /// (`material_data.w`) from the slot transform.
    pub grid_eligible: bool,
    pub layer_mask: u32,
    /// Opaque id for consumers that keep state per object (game systems, logs).
    pub entity_id: u64,
    /// Submeshes with MODEL-space bounds (transformed to world by `model`).
    pub groups: &'a [MultimeshGroup],
    /// One bit per submesh, little-endian words (`bit g` = word `g / 64`, bit
    /// `g % 64`). Words past the end of a submesh's bit read as not visible.
    pub mask_words: &'a [u64],
}

/// Conservative world-space AABB of a model-space box under `model`
/// (transform the 8 corners, take the min/max — a rotated box is not a box,
/// but this only has to not clip).
fn transform_aabb(min: [f32; 3], max: [f32; 3], model: &glam::Mat4) -> Aabb {
    Aabb::from_min_max(glam::Vec3::from_array(min), glam::Vec3::from_array(max)).transform(*model)
}

/// Stable ids with a free list: a freed id is handed out again, other ids never move.
#[derive(Debug, Default)]
pub struct SlotAllocator {
    free: Vec<u32>,
    /// One past the highest id ever handed out.
    high_water: u32,
}

impl SlotAllocator {
    pub fn alloc(&mut self) -> u32 {
        match self.free.pop() {
            Some(slot) => slot,
            None => {
                self.high_water += 1;
                self.high_water - 1
            }
        }
    }

    pub fn free(&mut self, slot: u32) {
        debug_assert!(
            slot < self.high_water,
            "freeing a slot that was never allocated"
        );
        self.free.push(slot);
    }

    /// One past the highest id ever handed out.
    pub fn high_water(&self) -> u32 {
        self.high_water
    }
}

/// Changed rows of one GPU array as sorted, disjoint `[start, end)` ranges.
/// Touching ranges are one range: one upload.
#[derive(Debug, Default)]
pub struct DirtyRanges {
    ranges: Vec<(u32, u32)>,
}

impl DirtyRanges {
    pub fn mark(&mut self, start: u32, len: u32) {
        if len == 0 {
            return;
        }
        let end = start.saturating_add(len);
        // Ranges before `first` end before `start`; ranges from `last` on start after `end`.
        let first = self
            .ranges
            .partition_point(|&(_, range_end)| range_end < start);
        let last = self
            .ranges
            .partition_point(|&(range_start, _)| range_start <= end);
        let merged_start = self.ranges.get(first).map_or(start, |&(s, _)| s.min(start));
        let merged_end = self.ranges[first..last]
            .iter()
            .map(|&(_, e)| e)
            .max()
            .unwrap_or(end)
            .max(end);
        self.ranges
            .splice(first..last, [(merged_start, merged_end)]);
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// The merged `[start, end)` ranges, sorted and disjoint.
    pub fn ranges_snapshot(&self) -> Vec<(u32, u32)> {
        self.ranges.clone()
    }

    pub fn clear(&mut self) {
        self.ranges.clear();
    }

    fn rows(&self) -> usize {
        self.ranges.iter().map(|&(s, e)| (e - s) as usize).sum()
    }
}

impl<'a> IntoIterator for &'a DirtyRanges {
    type Item = (u32, u32);
    type IntoIter = std::iter::Copied<std::slice::Iter<'a, (u32, u32)>>;

    fn into_iter(self) -> Self::IntoIter {
        self.ranges.iter().copied()
    }
}

/// Counters of the scene, for `r_speeds` and the inspector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SceneStats {
    pub persistent_slots: u32,
    /// Index ranges of the arena.
    pub geos: u32,
    /// Rows the GPU arrays hold; they double when full.
    pub meta_capacity: u32,
    pub geo_capacity: u32,
    pub clear_epoch: u64,
}

/// GPU arrays of the scene.
struct SceneGpu {
    meta: wgpu::Buffer,
    geo: wgpu::Buffer,
    meta_capacity: u32,
    geo_capacity: u32,
}

/// Change set accumulated since the last [`GpuScene::consume_sync_changes`]:
/// what the syncs uploaded that the sun shadow schedule must react to
/// (`renderer/features/shadow.rs`). Empty on a quiet scene — `scene_sync`
/// diffs rows before marking them, so unchanged frames accumulate nothing.
#[derive(Debug, Default)]
pub struct SyncChanges {
    /// The scene epoch moved: an insert, remove, transform/material/family/
    /// hidden update, or a geo re-key. Anything the shadow casters could
    /// read changed shape, position or membership.
    pub epoch_changed: bool,
    /// Dirty `scene_meta` slot ranges `[start, end)`, sorted and disjoint —
    /// the rows to test per cascade (`bounds_min`/`bounds_max`).
    pub meta_ranges: Vec<(u32, u32)>,
}

/// The scene: CPU mirror, dirty tracking and the GPU arrays.
#[derive(Default)]
pub struct GpuScene {
    /// Slots by id; `None` = freed.
    slots: Vec<Option<SceneEntry>>,
    /// Geos; a slot's `face_geo_start` indexes here.
    geos: Vec<SceneGeo>,
    /// Freed geo ranges by record count, reused by later inserts.
    free_geo: HashMap<u32, Vec<u32>>,
    allocator: SlotAllocator,
    /// Removed ids stay dead until upload, after extraction drops its stale slot references.
    retired_slots: Vec<SceneSlot>,
    dirty_meta: DirtyRanges,
    dirty_geo: DirtyRanges,
    /// Changes whenever anything the cull reads (bounds, layers, geos, slot set) moved.
    epoch: u64,
    /// Bumped by `clear()`: every id handed out before it is gone.
    clear_epoch: u64,
    /// `material_data.z` of every slot (`r_fullbright`).
    fullbright: u32,
    /// `r_merge_bins`: merge touching same-face index ranges into one indirect
    /// draw — mesh bins at insert ([`merge_bins`]), multimesh groups on the
    /// visible run each mask ([`GpuScene::write_multimesh_rows`]).
    merge_bins: bool,
    /// Bumped whenever a GPU array is recreated; bind groups holding it must be rebuilt.
    generation: u64,
    gpu: Option<SceneGpu>,
    upload_scratch: Vec<u8>,
    /// Live skinned slots; the shadow schedule treats these as casters that
    /// may move without an epoch bump (palette content changes are invisible
    /// to the scene rows).
    skinned_live: u32,
    /// Change set since the last [`Self::consume_sync_changes`].
    pending_changes: SyncChanges,
    /// Epoch at the end of the previous [`Self::sync_gpu`]: what changed
    /// since is what that sync uploads.
    epoch_at_last_sync: u64,
}

impl GpuScene {
    pub fn new() -> Self {
        Self::default()
    }

    /// Changes whenever cull inputs moved; replaces the per-frame draw-list hash.
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    /// Changes whenever `clear()` dropped every slot: a submitter's ids from
    /// before it are stale, whatever they compare against now.
    pub fn clear_epoch(&self) -> u64 {
        self.clear_epoch
    }

    pub fn stats(&self) -> SceneStats {
        SceneStats {
            persistent_slots: self.slot_count() as u32,
            geos: self.geos.len() as u32,
            meta_capacity: self.gpu.as_ref().map_or(0, |gpu| gpu.meta_capacity),
            geo_capacity: self.gpu.as_ref().map_or(0, |gpu| gpu.geo_capacity),
            clear_epoch: self.clear_epoch,
        }
    }

    /// Bumped whenever `scene_meta` / `scene_geo` were recreated.
    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Live logical slots: everything the scene was asked to draw, one per
    /// object. A multimesh slot counts once; its engine-managed group rows
    /// don't.
    pub fn slot_count(&self) -> usize {
        self.slots
            .iter()
            .filter(|slot| slot.as_ref().is_some_and(|entry| entry.group_of.is_none()))
            .count()
    }

    /// Alive slot ids.
    pub fn live_slots(&self) -> impl Iterator<Item = SceneSlot> + '_ {
        (0..self.allocator.high_water()).filter(|&slot| self.slots[slot as usize].is_some())
    }

    /// One past the highest slot id ever handed out (freed ids included).
    pub fn slot_high_water(&self) -> u32 {
        self.allocator.high_water()
    }

    /// `(meta bytes, geo bytes)` of persistent rows waiting for the next [`Self::sync_gpu`].
    pub fn dirty_bytes(&self) -> (usize, usize) {
        (
            self.dirty_meta.rows() * std::mem::size_of::<SceneMetaGpu>(),
            self.dirty_geo.rows() * std::mem::size_of::<SceneGeoGpu>(),
        )
    }

    /// The geo arena: its indices double as GPU `scene_geo` array indices.
    pub fn persistent_geos(&self) -> &[SceneGeo] {
        &self.geos
    }

    /// Geo count; the GPU cull dispatch covers exactly this many.
    pub fn persistent_geo_count(&self) -> usize {
        self.geos.len()
    }

    /// Record the command index the cull plan assigned to a persistent geo and
    /// queue the row when it moved (part of [`Self::sync_gpu`]'s next upload).
    /// `false` when the index is unchanged or out of range.
    pub fn set_geo_cmd_index(&mut self, geo_index: u32, cmd_index: u32) -> bool {
        let Some(geo) = self.geos.get_mut(geo_index as usize) else {
            return false;
        };
        if geo.gpu.cmd_index == cmd_index {
            return false;
        }
        geo.gpu.cmd_index = cmd_index;
        self.dirty_geo.mark(geo_index, 1);
        true
    }

    pub fn is_live(&self, slot: SceneSlot) -> bool {
        self.slots
            .get(slot as usize)
            .is_some_and(|entry| entry.is_some())
    }

    /// Mirror of a live slot. Panics on a slot that was never created or was removed.
    pub fn entry(&self, slot: SceneSlot) -> &SceneEntry {
        assert!(self.is_live(slot), "scene slot {slot} is not live");
        self.slots[slot as usize]
            .as_ref()
            .expect("checked by is_live")
    }

    pub fn entry_mut(&mut self, slot: SceneSlot) -> &mut SceneEntry {
        assert!(self.is_live(slot), "scene slot {slot} is not live");
        self.slots[slot as usize]
            .as_mut()
            .expect("checked by is_live")
    }

    /// The revision a live multimesh slot's mixed stream was rejected at
    /// (per-slot marker; see [`MultimeshState::rejected_revision`]).
    pub fn multimesh_rejected_revision(&self, slot: SceneSlot) -> Option<u64> {
        self.entry(slot)
            .multimesh
            .as_ref()
            .and_then(|s| s.rejected_revision)
    }

    /// Set (or clear with `None`) the per-slot mixed-stream rejection marker.
    pub fn set_multimesh_rejected_revision(&mut self, slot: SceneSlot, revision: Option<u64>) {
        if let Some(state) = self
            .entry_mut(slot)
            .multimesh
            .as_mut()
        {
            state.rejected_revision = revision;
        }
    }

    /// Geos of a live slot, one per face bin.
    pub fn geos(&self, slot: SceneSlot) -> &[SceneGeo] {
        let entry = self.entry(slot);
        let start = entry.meta.face_geo_start as usize;
        let count = entry.meta.face_geo_count as usize;
        &self.geos[start..start + count]
    }

    fn build_entry(&self, rec: SceneRecord<'_>, geo_start: u32, geo_count: u32) -> SceneEntry {
        SceneEntry {
            meta: SceneMetaGpu {
                model: rec.model,
                material_data: [
                    rec.material_id,
                    rec.uniform_aux,
                    self.fullbright,
                    GRID_INDEX_NONE,
                ],
                bounds_min: rec.bounds.min.to_array(),
                aux: family_key(rec.family),
                bounds_max: rec.bounds.max.to_array(),
                face_geo_start: geo_start,
                face_geo_count: geo_count,
                layer_mask: rec.layer_mask,
                flags: rec.flags & !SCENE_FLAG_HIDDEN,
                draw_fx: 0,
            },
            mesh: rec.mesh,
            shader_id: rec.shader_id,
            family: rec.family,
            grid_eligible: rec.grid_eligible,
            entity_id: rec.entity_id,
            gpu_handle: None,
            group_of: None,
            multimesh: None,
            base_transparent: rec.flags & SCENE_FLAG_TRANSPARENT != 0,
        }
    }

    /// One engine-managed material-carrier row of a multimesh slot: the
    /// group's material row in its own meta row (the mesh shaders read the
    /// row each command's `first_instance` addresses), mirroring the slot's
    /// transform — with the GROUP's WORLD bbox (model-space box baked by the
    /// slot's matrix; the cull target). Carriers own no geos — the slot's
    /// draw list lives in the slot's own geo range. The carrier carries the
    /// slot's bind family (the cull plan keys each draw on its carrier's
    /// family — a skinned slot's carriers pick the skinned vertex pipeline
    /// and the palette).
    fn build_carrier_entry(
        &self,
        rec: &MultimeshRecord<'_>,
        group: &MultimeshGroup,
        owner: SceneSlot,
        bounds_min: [f32; 3],
        bounds_max: [f32; 3],
    ) -> SceneEntry {
        SceneEntry {
            meta: SceneMetaGpu {
                model: rec.model,
                material_data: [
                    group.material_row,
                    rec.aux,
                    self.fullbright,
                    GRID_INDEX_NONE,
                ],
                bounds_min,
                aux: family_key_if_skinned(rec.family),
                bounds_max,
                face_geo_start: 0,
                face_geo_count: 0,
                layer_mask: rec.layer_mask,
                flags: skinned_flag(rec.family)
                    | if group.transparent {
                        SCENE_FLAG_TRANSPARENT
                    } else {
                        0
                    },
                draw_fx: 0,
            },
            mesh: rec.mesh,
            shader_id: group.shader_id,
            family: rec.family,
            grid_eligible: rec.grid_eligible,
            // Carriers are swept with their owner; the sweep's alive check
            // must not fire on them.
            entity_id: 0,
            gpu_handle: None,
            group_of: Some(owner),
            multimesh: None,
            // Carriers own no geos and no fx of their own — `update_draw_fx`
            // mirrors the owner's word here.
            base_transparent: group.transparent,
        }
    }

    fn geo_of(bin: &SceneBin, shader_id: ShaderId, slot: SceneSlot) -> SceneGeo {
        SceneGeo {
            first_index: bin.first_index,
            index_count: bin.index_count,
            face: bin.face,
            vertex_offset: 0,
            vertex_stride: 0,
            gpu: SceneGeoGpu {
                batch_key: shader_id,
                face: u32::from(bin.face),
                slot,
                cmd_index: 0,
                ..SceneGeoGpu::zeroed()
            },
        }
    }

    fn bins_of<'a>(rec: &'a SceneRecord<'a>) -> &'a [SceneBin] {
        if rec.bins.is_empty() {
            &WHOLE_MESH
        } else {
            rec.bins
        }
    }

    /// Allocate a contiguous geo range of `count` records (freed ranges by
    /// count can be reused immediately; submitters don't hold geo indices).
    fn alloc_geo_range(&mut self, count: u32) -> u32 {
        match self.free_geo.get_mut(&count).and_then(Vec::pop) {
            Some(start) => start,
            None => {
                let start = self.geos.len() as u32;
                self.geos.resize((start + count) as usize, empty_geo());
                start
            }
        }
    }

    /// Add a slot. Its geos stay unresolved until the mesh pass resolves them.
    /// `None` (after an error log) for an invalid mesh handle.
    pub fn insert(&mut self, rec: SceneRecord<'_>) -> Option<SceneSlot> {
        if !rec.mesh.is_valid() {
            log::error!(
                "[scene] insert refused: invalid mesh handle (entity {:#x})",
                rec.entity_id
            );
            return None;
        }
        let bins = merge_bins(Self::bins_of(&rec), self.merge_bins);
        let bins: &[SceneBin] = &bins;
        let count = bins.len() as u32;
        let start = self.alloc_geo_range(count);
        let slot = self.allocator.alloc();
        if self.slots.len() <= slot as usize {
            self.slots.resize_with(slot as usize + 1, || None);
        }
        for (geo, bin) in self.geos[start as usize..].iter_mut().zip(bins) {
            *geo = Self::geo_of(bin, rec.shader_id, slot);
        }

        self.slots[slot as usize] = Some(self.build_entry(rec, start, count));
        if is_skinned(rec.family) {
            self.skinned_live += 1;
        }
        self.dirty_meta.mark(slot, 1);
        self.dirty_geo.mark(start, count);
        self.epoch += 1;
        Some(slot)
    }

    /// Add one multimesh slot (see [`MultimeshRecord`]). `None` (after an
    /// error log) for an invalid mesh handle, empty groups, or a mask too
    /// short to cover the groups.
    pub fn insert_multimesh(&mut self, rec: MultimeshRecord<'_>) -> Option<SceneSlot> {
        if !rec.mesh.is_valid() {
            log::error!(
                "[scene] multimesh insert refused: invalid mesh handle (entity {:#x})",
                rec.entity_id
            );
            return None;
        }
        if rec.groups.is_empty() {
            log::error!(
                "[scene] multimesh insert refused: no groups (entity {:#x})",
                rec.entity_id
            );
            return None;
        }
        // Group g reads mask bit g; a word range that ends early reads every
        // group past it as not visible, which is never what an insert meant.
        let bits_needed = rec.groups.len() as u64;
        if rec.mask_words.len() as u64 * 64 < bits_needed {
            log::error!(
                "[scene] multimesh insert refused: {} group(s) need {} mask words, got {} (entity {:#x})",
                rec.groups.len(),
                bits_needed.div_ceil(64),
                rec.mask_words.len(),
                rec.entity_id
            );
            return None;
        }

        // The draw list: one pre-reserved geo row per group, in group order —
        // row g = group g when its bit is set, zeroed when not. The list is
        // rewritten in place by [`Self::update_mask`] and never resized, so
        // `face_geo_count` is the RESERVED row count, not the draw count.
        let list_start = self.alloc_geo_range(rec.groups.len() as u32);
        let slot = self.allocator.alloc();
        if self.slots.len() <= slot as usize {
            self.slots.resize_with(slot as usize + 1, || None);
        }
        // The groups' model-space boxes baked to world space by the slot's
        // matrix; the union is the slot's ONE broad-phase bbox.
        let model = glam::Mat4::from_cols_array_2d(&rec.model);
        let mut union = Aabb::EMPTY;
        let mut world_bounds = Vec::with_capacity(rec.groups.len());
        for group in rec.groups {
            let bounds = transform_aabb(group.bounds_min, group.bounds_max, &model);
            union = union.merge(bounds);
            world_bounds.push(bounds);
        }
        let base_transparent = rec.groups.iter().any(|g| g.transparent);
        let parent = SceneEntry {
            meta: SceneMetaGpu {
                model: rec.model,
                material_data: [0, rec.aux, self.fullbright, GRID_INDEX_NONE],
                bounds_min: union.min.to_array(),
                aux: family_key_if_skinned(rec.family),
                bounds_max: union.max.to_array(),
                face_geo_start: list_start,
                face_geo_count: rec.groups.len() as u32,
                layer_mask: rec.layer_mask,
                flags: skinned_flag(rec.family)
                    | if base_transparent {
                        SCENE_FLAG_TRANSPARENT
                    } else {
                        0
                    },
                draw_fx: 0,
            },
            mesh: rec.mesh,
            // Keys the vertex layout the mesh pass resolves the list's rows
            // with; all submeshes share the one mesh, so any group's shader
            // declares the same stride.
            shader_id: rec.groups[0].shader_id,
            family: rec.family,
            grid_eligible: rec.grid_eligible,
            entity_id: rec.entity_id,
            gpu_handle: None,
            group_of: None,
            multimesh: Some(MultimeshState {
                groups: rec.groups.to_vec(),
                group_carriers: Vec::with_capacity(rec.groups.len()),
                mask: rec.mask_words.to_vec(),
                rejected_revision: None,
            }),
            // The draw list's geos batch under the groups' shaders; any
            // transparent group routes the slot blended even without fx.
            base_transparent,
        };
        self.slots[slot as usize] = Some(parent);
        if is_skinned(rec.family) {
            self.skinned_live += 1;
        }

        // Material-carrier rows: ONE PER GROUP. The mesh shaders read the
        // carrier row each command's `first_instance` addresses, so a carrier
        // carries its group's material row — and its group's world bbox: the
        // GPU cull (frustum, HiZ, shadows) tests each geo against
        // `scene_meta[geo.slot]`, i.e. the carrier's bounds. Per-group bounds
        // keep PVS-visible groups that are off-frustum from drawing (a union
        // bbox spans the whole map and never culls anything).
        let parent_slot = slot;
        let mut group_carriers = Vec::with_capacity(rec.groups.len());
        for (group, bounds) in rec.groups.iter().zip(&world_bounds) {
            let carrier = self.allocator.alloc();
            if self.slots.len() <= carrier as usize {
                self.slots.resize_with(carrier as usize + 1, || None);
            }
            self.slots[carrier as usize] = Some(self.build_carrier_entry(
                &rec,
                group,
                parent_slot,
                bounds.min.to_array(),
                bounds.max.to_array(),
            ));
            if is_skinned(rec.family) {
                self.skinned_live += 1;
            }
            self.dirty_meta.mark(carrier, 1);
            group_carriers.push(carrier);
        }
        if let Some(entry) = self.slots[slot as usize].as_mut() {
            let state = entry.multimesh.as_mut().expect("set above");
            state.group_carriers = group_carriers;
        }

        // Fill the list from the initial mask — the same rule a later mask
        // change runs ([`Self::write_multimesh_rows`]): one row per group when
        // `r_merge_bins` is off, the visible runs coalesced when on.
        self.write_multimesh_rows(slot, None);
        self.dirty_geo.mark(list_start, rec.groups.len() as u32);
        self.dirty_meta.mark(slot, 1);
        self.epoch += 1;
        Some(slot)
    }

    /// Fill one row of a multimesh slot's draw list from a resolved submesh:
    /// the CPU range (mesh-relative; the source of truth for re-resolves)
    /// plus the GPU form — pool-absolute once the mesh is resolved, a
    /// `slot`/`batch_key`-only row before that (index_count 0 = not drawable
    /// until the mesh pass resolves).
    fn fill_group_row(
        row: &mut SceneGeo,
        group: &MultimeshGroup,
        carrier: SceneSlot,
        shader_id: ShaderId,
        handle: Option<GpuMeshHandle>,
    ) {
        row.first_index = group.bin.first_index;
        row.index_count = group.bin.index_count;
        row.face = 0;
        // The CPU row is the source of truth for a later re-resolve
        // (`[Self::resolve]` recomputes base_vertex from these two).
        row.vertex_offset = group.vertex_offset;
        row.vertex_stride = group.vertex_stride;
        row.gpu = match handle {
            None => SceneGeoGpu {
                batch_key: shader_id,
                slot: carrier,
                cmd_index: 0,
                ..SceneGeoGpu::zeroed()
            },
            Some(handle) => {
                let mut resolved = resolve_geo(
                    group.bin.first_index,
                    group.bin.index_count,
                    0,
                    shader_id,
                    handle,
                    carrier,
                    group.vertex_offset,
                    group.vertex_stride,
                );
                resolved.cmd_index = row.gpu.cmd_index;
                resolved
            }
        };
    }

    /// New visibility mask for a multimesh slot: rewrites the slot's draw
    /// list IN PLACE — row `g` = group `g` when the bit is set, zeroed when
    /// not — marks exactly that slot's list dirty, and moves the epoch (the
    /// plan's group membership changed). No rows are created or removed, no
    /// meta row is touched, nothing is allocated — the list, the resolved
    /// groups and the mask words were pre-reserved at insert. Identical words
    /// are a no-op (the steady state of visibility writes).
    ///
    /// With `r_merge_bins` the *visible* runs coalesce into one row per run
    /// ([`Self::write_multimesh_rows`]); off writes the unmerged list, the
    /// pre-merge layout. A shorter slice zero-fills the stored mask tail; a
    /// longer one is rejected — masks are sized at insert.
    pub fn update_mask(&mut self, slot: SceneSlot, mask_words: &[u64]) -> bool {
        let (handle, geo_start, geo_count) = {
            let Some(entry) = self.slots.get(slot as usize).and_then(|e| e.as_ref()) else {
                return false;
            };
            let Some(state) = entry.multimesh.as_ref() else {
                return false;
            };
            if mask_words.len() > state.mask.len() {
                log::error!(
                    "[scene] mask update for slot {slot} needs {} words, the slot owns {}",
                    mask_words.len(),
                    state.mask.len()
                );
                return false;
            }
            // The steady state: an unchanged mask costs a slice compare.
            if mask_words == state.mask.as_slice() {
                return true;
            }
            (
                entry.gpu_handle,
                entry.meta.face_geo_start,
                entry.meta.face_geo_count,
            )
        };
        {
            let state = self.slots[slot as usize]
                .as_mut()
                .expect("checked live above")
                .multimesh
                .as_mut()
                .expect("checked above");
            state.mask[..mask_words.len()].copy_from_slice(mask_words);
            state.mask[mask_words.len()..].fill(0);
        }
        self.write_multimesh_rows(slot, handle);
        self.dirty_geo.mark(geo_start, geo_count);
        self.epoch += 1;
        true
    }

    /// Rewrite the multimesh slot's draw list from its stored groups and
    /// mask. `handle` is the slot's resolved GPU handle, or `None` while it
    /// is unresolved (rows then carry only the CPU range + carrier and the
    /// mesh pass fills the pool-absolute form in).
    ///
    /// Without `r_merge_bins` this is exactly the pre-merge layout: row `g` =
    /// group `g` when its bit is set, zeroed when not.
    ///
    /// With `r_merge_bins` the *visible* runs of consecutive groups that share
    /// face/material/shader/stream and whose index ranges touch collapse into
    /// the run's head row; the rest of the run's rows are zeroed. Row
    /// positions and the reserved range never change, so an invisible group
    /// never draws and a later mask change re-splits the run from the same
    /// stored groups. A coalesced run's head carrier takes the union of the
    /// run's boxes as its cull target (the row draws when any of its groups
    /// is); a solo run keeps its group's own box, resetting a carrier a
    /// previous mask had widened. Bounds are only rewritten when they change.
    fn write_multimesh_rows(&mut self, slot: SceneSlot, handle: Option<GpuMeshHandle>) {
        let state = self.slots[slot as usize]
            .as_mut()
            .expect("live multimesh slot")
            .multimesh
            .take()
            .expect("multimesh");
        let (model, geo_start, fx_flags) = {
            let entry = self.slots[slot as usize]
                .as_ref()
                .expect("live multimesh slot");
            (
                glam::Mat4::from_cols_array_2d(&entry.meta.model),
                entry.meta.face_geo_start as usize,
                DrawFx::batch_flags(entry.meta.draw_fx),
            )
        };
        let merge = self.merge_bins;
        let group_count = state.groups.len();
        let mut g = 0usize;
        while g < group_count {
            if !mask_visible(&state.mask, g) {
                self.geos[geo_start + g] = empty_geo();
                g += 1;
                continue;
            }
            let head = state.groups[g];
            let carrier = state.group_carriers[g];
            let shader_id = self.slots[carrier as usize]
                .as_ref()
                .expect("carrier set at insert")
                .shader_id;
            let mut bin = head.bin;
            let mut end = bin.first_index + bin.index_count;
            let mut bounds = transform_aabb(head.bounds_min, head.bounds_max, &model);
            let mut next = g + 1;
            if merge {
                while next < group_count && mask_visible(&state.mask, next) {
                    let cand = state.groups[next];
                    let merges = bin.face == cand.bin.face
                        && bin.index_count != 0
                        && cand.bin.index_count != 0
                        && cand.bin.first_index >= bin.first_index
                        && cand.bin.first_index <= end
                        // One carrier serves the draw, so its material (and page) must match.
                        && head.material_row == cand.material_row
                        && head.shader_id == cand.shader_id
                        && head.transparent == cand.transparent
                        // One stream (vertex layout/offset) per command: different
                        // strides share no base_vertex, so never coalesce them.
                        && head.vertex_offset == cand.vertex_offset
                        && head.vertex_stride == cand.vertex_stride;
                    if !merges {
                        break;
                    }
                    end = end.max(cand.bin.first_index + cand.bin.index_count);
                    bounds = bounds.merge(transform_aabb(cand.bounds_min, cand.bounds_max, &model));
                    next += 1;
                }
            }
            bin.index_count = end - bin.first_index;
            let mut merged = head;
            merged.bin = bin;
            Self::fill_group_row(
                &mut self.geos[geo_start + g],
                &merged,
                carrier,
                shader_id | fx_flags,
                handle,
            );
            for r in (g + 1)..next {
                self.geos[geo_start + r] = empty_geo();
            }
            if merge {
                let changed = {
                    let entry = self.slots[carrier as usize]
                        .as_mut()
                        .expect("carrier set at insert");
                    let (min, max) = (bounds.min.to_array(), bounds.max.to_array());
                    if entry.meta.bounds_min == min && entry.meta.bounds_max == max {
                        false
                    } else {
                        entry.meta.bounds_min = min;
                        entry.meta.bounds_max = max;
                        true
                    }
                };
                if changed {
                    self.dirty_meta.mark(carrier, 1);
                }
            }
            g = next;
        }
        self.slots[slot as usize]
            .as_mut()
            .expect("live multimesh slot")
            .multimesh = Some(state);
    }

    /// Move a persistent slot: new world matrix and bounds. Multimesh slots
    /// propagate the matrix to their material-carrier rows AND re-derive
    /// every row's world bbox from the groups' model-space boxes under the
    /// new matrix (the `bounds` argument is ignored for them — the union
    /// follows the group boxes, so a moving multimesh entity culls with
    /// fresh bounds and no per-frame rebuild).
    pub fn update_transform(
        &mut self,
        slot: SceneSlot,
        model: [[f32; 4]; 4],
        bounds: Aabb,
    ) -> bool {
        if !self.is_live(slot) {
            return false;
        }
        if let Some(state) = self.entry(slot).multimesh.clone() {
            let m = glam::Mat4::from_cols_array_2d(&model);
            let mut union = Aabb::EMPTY;
            for (group, &carrier) in state.groups.iter().zip(&state.group_carriers) {
                let b = transform_aabb(group.bounds_min, group.bounds_max, &m);
                union = union.merge(b);
                self.edit_persistent(carrier, |entry| {
                    entry.meta.model = model;
                    entry.meta.bounds_min = b.min.to_array();
                    entry.meta.bounds_max = b.max.to_array();
                });
            }
            self.edit_persistent(slot, |entry| {
                entry.meta.model = model;
                entry.meta.bounds_min = union.min.to_array();
                entry.meta.bounds_max = union.max.to_array();
            });
            // With `r_merge_bins` a coalesced run's head carrier culls on the
            // union of its boxes (not one group's): rewrite the list so those
            // cull targets follow the new matrix.
            if self.merge_bins {
                let handle = self.entry(slot).gpu_handle;
                self.write_multimesh_rows(slot, handle);
            }
            self.epoch += 1;
            return true;
        }
        self.edit_persistent(slot, |entry| {
            entry.meta.model = model;
            entry.meta.bounds_min = bounds.min.to_array();
            entry.meta.bounds_max = bounds.max.to_array();
        });
        self.epoch += 1;
        true
    }

    /// New submitter data (`material_data.y`). Multimesh slots mirror it
    /// onto their carrier rows (each command reads its carrier's row).
    pub fn update_aux(&mut self, slot: SceneSlot, aux: u32) -> bool {
        if !self.is_live(slot) {
            return false;
        }
        let carriers = self
            .entry(slot)
            .multimesh
            .as_ref()
            .map(|state| state.group_carriers.clone());
        let changed = self
            .edit_persistent(slot, |entry| entry.meta.material_data[1] = aux)
            .is_some();
        for carrier in carriers.into_iter().flatten() {
            self.edit_persistent(carrier, |entry| entry.meta.material_data[1] = aux);
        }
        changed
    }

    /// Per-draw [`DrawFx`] word for the slot and its multimesh carrier rows.
    ///
    /// A blend override routes the slot into the transparent stream and keys
    /// its geos by the requested pipeline. Clearing it restores the material's
    /// routing and plain shader keys.
    ///
    /// Returns whether any row changed, even when the batch and stream did not.
    pub fn update_draw_fx(&mut self, slot: SceneSlot, fx: u32) -> bool {
        if !self.is_live(slot) {
            return false;
        }
        let mut changed = self.apply_draw_fx(slot, fx);
        let mut i = 0;
        while let Some(&carrier) = self
            .entry(slot)
            .multimesh
            .as_ref()
            .and_then(|state| state.group_carriers.get(i))
        {
            changed |= self.apply_draw_fx(carrier, fx);
            i += 1;
        }
        changed
    }

    /// One row's fx word: flags follow presence/blended, the row's geos
    /// re-key when the blended state changed (the plan rebuilds on the epoch
    /// bump). Carriers own no geos, so their re-key walk is empty.
    fn apply_draw_fx(&mut self, slot: SceneSlot, fx: u32) -> bool {
        let entry = self.entry(slot);
        let old_fx = entry.meta.draw_fx;
        if old_fx == fx {
            return false;
        }
        let is_multimesh = entry.multimesh.is_some();
        let fx_flags = DrawFx::batch_flags(fx);
        let blended = fx_flags != 0;
        let present = DrawFx::is_present(fx);
        let Some((was_transparent, now_transparent, start, count)) =
            self.edit_persistent(slot, |entry| {
                let was_transparent = entry.meta.flags & SCENE_FLAG_TRANSPARENT != 0;
                if present {
                    entry.meta.flags |= SCENE_FLAG_DRAW_FX;
                } else {
                    entry.meta.flags &= !SCENE_FLAG_DRAW_FX;
                }
                entry.meta.flags = if entry.base_transparent || blended {
                    entry.meta.flags | SCENE_FLAG_TRANSPARENT
                } else {
                    entry.meta.flags & !SCENE_FLAG_TRANSPARENT
                };
                let now_transparent = entry.meta.flags & SCENE_FLAG_TRANSPARENT != 0;
                entry.meta.draw_fx = fx;
                (
                    was_transparent,
                    now_transparent,
                    entry.meta.face_geo_start,
                    entry.meta.face_geo_count,
                )
            })
        else {
            return false;
        };
        let transparent_changed = was_transparent != now_transparent;
        let mut rekeyed = false;
        if fx_flags != DrawFx::batch_flags(old_fx) {
            for geo in &mut self.geos[start as usize..(start + count) as usize] {
                if is_multimesh && *geo == empty_geo() {
                    continue;
                }
                geo.gpu.batch_key = (geo.gpu.batch_key & BATCH_KEY_SHADER_MASK) | fx_flags;
                rekeyed = true;
            }
            if rekeyed {
                self.dirty_geo.mark(start, count);
            }
        }
        if rekeyed || transparent_changed {
            // The epoch bump re-groups re-keyed geos and rebuilds the plan's
            // stream runs (stream membership is read from the flags).
            self.epoch += 1;
        }
        true
    }

    /// GPU light grid result index (`material_data.w`) for the slot and its
    /// multimesh carrier rows. Multimesh carriers share the owner's transform,
    /// so they inherit the owner's index; [`GRID_INDEX_NONE`] = no result.
    pub fn update_grid_index(&mut self, slot: SceneSlot, index: u32) -> bool {
        if !self.is_live(slot) {
            return false;
        }
        let carriers = self
            .entry(slot)
            .multimesh
            .as_ref()
            .map(|state| state.group_carriers.clone());
        let mut changed = false;
        {
            let entry = self.entry_mut(slot);
            if entry.meta.material_data[3] != index {
                entry.meta.material_data[3] = index;
                changed = true;
            }
        }
        if changed {
            self.dirty_meta.mark(slot, 1);
        }
        for carrier in carriers.into_iter().flatten() {
            let entry = self.entry_mut(carrier);
            if entry.meta.material_data[3] != index {
                entry.meta.material_data[3] = index;
                self.dirty_meta.mark(carrier, 1);
                changed = true;
            }
        }
        changed
    }

    /// One GPU light grid sample request per eligible model (the slot's world
    /// translation; identity positions dedup inside `submit`) into
    /// `material_data.w`, ready for the frame's upload prep. Multimesh carrier
    /// rows inherit the owner's index. Inactive grid → every index cleared.
    pub fn sync_grid(&mut self, grid: &mut crate::lightgrid_gpu::LightGridGpu) {
        let active = grid.active();
        for i in 0..self.slots.len() {
            let Some(entry) = self.slots[i].as_ref() else {
                continue;
            };
            if !entry.grid_eligible || entry.group_of.is_some() {
                continue;
            }
            let index = if active {
                let m = &entry.meta.model;
                grid.submit([m[3][0], m[3][1], m[3][2]])
                    .unwrap_or(GRID_INDEX_NONE)
            } else {
                GRID_INDEX_NONE
            };
            self.update_grid_index(i as u32, index);
        }
    }

    /// New material row (`material_data.x`). A row change can move the draw
    /// to another texture page. A shader change also re-keys its geos,
    /// preserving the draw-fx blend override.
    pub fn update_material(
        &mut self,
        slot: SceneSlot,
        material_id: u32,
        shader_id: ShaderId,
        transparent: bool,
    ) -> bool {
        if !self.is_live(slot) {
            return false;
        }
        let entry = self.entry_mut(slot);
        let material_changed = entry.meta.material_data[0] != material_id;
        entry.meta.material_data[0] = material_id;
        entry.base_transparent = transparent;
        let fx_flags = DrawFx::batch_flags(entry.meta.draw_fx);
        let was_transparent = entry.meta.flags & SCENE_FLAG_TRANSPARENT != 0;
        let now_transparent = transparent || fx_flags != 0;
        entry.meta.flags = (entry.meta.flags & !SCENE_FLAG_TRANSPARENT)
            | if now_transparent {
                SCENE_FLAG_TRANSPARENT
            } else {
                0
            };
        let rekeyed = entry.shader_id != shader_id;
        if rekeyed {
            entry.shader_id = shader_id;
            let (start, count) = (entry.meta.face_geo_start, entry.meta.face_geo_count);
            for geo in &mut self.geos[start as usize..(start + count) as usize] {
                geo.gpu.batch_key = shader_id | fx_flags;
            }
            self.dirty_geo.mark(start, count);
        }
        if material_changed || rekeyed || was_transparent != now_transparent {
            self.epoch += 1;
        }
        self.dirty_meta.mark(slot, 1);
        true
    }

    /// New per-slot bind family (skinned palette / splat material). The cull
    /// plan re-keys the slot's geos on the epoch bump; the row's `aux` payload
    /// follows the family key. Multimesh slots mirror the family onto their
    /// carrier rows (the plan keys each draw on its carrier's family).
    pub fn update_family(&mut self, slot: SceneSlot, family: u32) -> bool {
        if !self.is_live(slot) {
            return false;
        }
        let carriers: Vec<SceneSlot> = self
            .entry(slot)
            .multimesh
            .as_ref()
            .map(|state| state.group_carriers.clone())
            .unwrap_or_default();
        // skinned_live counts the parent AND every skinned carrier row
        // (insert/remove bookkeeping counts them the same way).
        let before = self.skinned_rows(slot, &carriers);
        let changed = self
            .edit_persistent(slot, |entry| {
                entry.family = family;
                entry.meta.aux = family_key(family);
            })
            .is_some();
        for &carrier in &carriers {
            self.edit_persistent(carrier, |entry| {
                entry.family = family;
                entry.meta.aux = family_key(family);
            });
        }
        if changed {
            let after = self.skinned_rows(slot, &carriers);
            self.skinned_live = self.skinned_live.saturating_sub(before) + after;
            self.epoch += 1;
        }
        changed
    }

    /// How many of the slot's rows (identity + carriers) are skinned.
    fn skinned_rows(&self, slot: SceneSlot, carriers: &[SceneSlot]) -> u32 {
        let mut n = u32::from(self.is_live(slot) && is_skinned(self.entry(slot).family));
        for &carrier in carriers {
            n += u32::from(self.is_live(carrier) && is_skinned(self.entry(carrier).family));
        }
        n
    }

    /// Hidden slots are never listed as visible, so this moves the cull epoch.
    /// A multimesh slot's hidden bit mirrors onto its carrier rows (the cull
    /// reads each command's own meta row).
    pub fn set_hidden(&mut self, slot: SceneSlot, hidden: bool) -> bool {
        if !self.is_live(slot) {
            return false;
        }
        let carriers = self
            .entry(slot)
            .multimesh
            .as_ref()
            .map(|state| state.group_carriers.clone());
        self.edit_persistent(slot, |entry| {
            entry.meta.flags = if hidden {
                entry.meta.flags | SCENE_FLAG_HIDDEN
            } else {
                entry.meta.flags & !SCENE_FLAG_HIDDEN
            }
        });
        for carrier in carriers.into_iter().flatten() {
            self.edit_persistent(carrier, |entry| {
                entry.meta.flags = if hidden {
                    entry.meta.flags | SCENE_FLAG_HIDDEN
                } else {
                    entry.meta.flags & !SCENE_FLAG_HIDDEN
                }
            });
        }
        self.epoch += 1;
        true
    }

    /// `r_merge_bins`: merge touching same-face index ranges into one
    /// indirect draw. Mesh bins merge at insert ([`merge_bins`]: same-face bins
    /// of one slot have identical per-frame visibility, so the insert-time
    /// merge loses nothing); multimesh groups merge per frame on the *visible*
    /// run ([`Self::write_multimesh_rows`]) — each group has its own visibility
    /// bit and box, so an insert-time merge would coarsen the PVS. Live slots
    /// keep their layout until their next mask change (multimesh) or
    /// re-insert (mesh bins).
    pub fn set_merge_bins(&mut self, on: bool) {
        self.merge_bins = on;
    }

    /// `r_fullbright`: rewrites `material_data.z` of every slot. The cvar is
    /// applied every frame, so an unchanged value queues nothing.
    pub fn set_fullbright(&mut self, on: bool) {
        let fullbright = u32::from(on);
        if self.fullbright == fullbright {
            return;
        }
        self.fullbright = fullbright;
        let high_water = self.allocator.high_water();
        for slot in 0..high_water {
            if let Some(entry) = self.slots[slot as usize].as_mut() {
                entry.meta.material_data[2] = self.fullbright;
            }
        }
        self.dirty_meta.mark(0, high_water);
    }

    /// Remove a slot. Its id can be reused after the next upload. Its geo
    /// rows are emptied immediately (and queued for the GPU): the cull walks
    /// the arena by index, so a dead range must hold no command until a later
    /// insert refills it. A multimesh slot's carriers and draw list go with it.
    pub fn remove(&mut self, slot: SceneSlot) -> bool {
        if !self.is_live(slot) {
            return false;
        }
        let entry = self.slots[slot as usize]
            .take()
            .expect("checked by is_live");
        if is_skinned(entry.family) {
            self.skinned_live -= 1;
        }
        let (start, count) = (entry.meta.face_geo_start, entry.meta.face_geo_count);
        if count > 0 {
            for geo in &mut self.geos[start as usize..(start + count) as usize] {
                geo.gpu = SceneGeoGpu::zeroed();
            }
            self.free_geo.entry(count).or_default().push(start);
            self.dirty_geo.mark(start, count);
        }
        if let Some(state) = entry.multimesh {
            for carrier in state.group_carriers {
                // Carriers own no geos; drop their rows and ids only.
                if let Some(carrier_entry) = self.slots[carrier as usize].take() {
                    if is_skinned(carrier_entry.family) {
                        self.skinned_live = self.skinned_live.saturating_sub(1);
                    }
                    self.dirty_meta.mark(carrier, 1);
                    self.retired_slots.push(carrier);
                }
            }
        }
        // The GPU meta row is zeroed by the upload (the slot is `None`); the
        // shadow schedule reads dirty meta ranges to attribute changes and
        // must see the removal.
        self.dirty_meta.mark(slot, 1);
        self.retired_slots.push(slot);
        self.epoch += 1;
        true
    }

    /// Drop every slot (scene teardown).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.geos.clear();
        self.free_geo.clear();
        self.allocator = SlotAllocator::default();
        self.retired_slots.clear();
        self.dirty_meta.clear();
        self.dirty_geo.clear();
        self.skinned_live = 0;
        self.epoch += 1;
        self.clear_epoch += 1;
    }

    /// Take the change set accumulated since the last call. The sun shadow
    /// pass consumes it once per frame — including frames whose map ends up
    /// invalid, so a skipped frame cannot lose track of caster changes.
    pub fn consume_sync_changes(&mut self) -> SyncChanges {
        std::mem::take(&mut self.pending_changes)
    }

    /// Live skinned slots (`0` on fully static scenes — the common case).
    /// Their palette content can change every frame without an epoch bump,
    /// so the shadow schedule cannot verify them and treats them as moving
    /// casters.
    pub fn skinned_slot_count(&self) -> u32 {
        self.skinned_live
    }

    /// Meta rows of the live skinned slots, for the schedule's bounds tests.
    pub fn skinned_slot_metas(&self) -> impl Iterator<Item = &SceneMetaGpu> + '_ {
        self.slots.iter().filter_map(|slot| {
            let entry = slot.as_ref()?;
            is_skinned(entry.family).then_some(&entry.meta)
        })
    }

    /// Meta rows of `ranges` (dirty `scene_meta` slot ranges from
    /// [`SyncChanges`]), for the schedule's per-cascade reach tests.
    pub fn dirty_slot_metas<'a>(
        &'a self,
        ranges: &'a [(u32, u32)],
    ) -> impl Iterator<Item = &'a SceneMetaGpu> + 'a {
        ranges
            .iter()
            .flat_map(|&(start, end)| self.slots[start as usize..end as usize].iter())
            .filter_map(|slot| slot.as_ref().map(|entry| &entry.meta))
    }

    /// Whether any dirty `scene_meta` row in `ranges` is dead (removed): its
    /// bounds are gone, so a consumer that attributes changes by bounds must
    /// treat the change set as unattributable.
    pub fn dirty_ranges_touch_dead_slots(&self, ranges: &[(u32, u32)]) -> bool {
        ranges.iter().any(|&(start, end)| {
            self.slots[start as usize..end as usize]
                .iter()
                .any(|slot| slot.is_none())
        })
    }

    /// The renderer's upload prep writes each group's REAL shader stride
    /// (scene sync ships `vertex_stride` 0) so a later [`Self::resolve`]
    /// computes group-correct `base_vertex` before the mesh is on the GPU.
    /// Patches the persisted groups and rewrites the slot's draw list from
    /// them — the same rewrite a mask update runs — so future mask changes
    /// keep the derived strides. Returns `false` for a non-multimesh slot or
    /// a mis-sized `strides` slice.
    pub(crate) fn set_multimesh_group_strides(&mut self, slot: SceneSlot, strides: &[u32]) -> bool {
        let (list_start, list_count) = {
            let entry = match self.slots.get_mut(slot as usize).and_then(|e| e.as_mut()) {
                Some(entry) => entry,
                None => return false,
            };
            let Some(state) = entry.multimesh.as_mut() else {
                return false;
            };
            if state.groups.len() != strides.len() {
                return false;
            }
            for (group, &stride) in state.groups.iter_mut().zip(strides) {
                group.vertex_stride = stride;
            }
            (entry.meta.face_geo_start, entry.meta.face_geo_count)
        };
        let handle = self
            .slots
            .get(slot as usize)
            .and_then(|e| e.as_ref())
            .and_then(|e| e.gpu_handle);
        self.write_multimesh_rows(slot, handle);
        self.dirty_geo.mark(list_start, list_count);
        true
    }

    /// Fill the geos of `slot` from the GPU `handle`. A no-op when they were
    /// already resolved with it, so callers may resolve every frame.
    ///
    /// The cull plan (`CommandGroups::build`) assigns each drawable geo its
    /// `cmd_index` and re-keys groups from the rows' `buffer_id` /
    /// `batch_key`. Between rebuilds the plan owns those fields, so this
    /// preserves `cmd_index` across a re-resolve (same shader and index
    /// counts: same group, same arena order) and bumps the epoch when a
    /// drawable geo lands in another slab (`buffer_id`), forcing the next
    /// plan build to re-key the groups the re-upload moved.
    pub fn resolve(&mut self, slot: SceneSlot, handle: GpuMeshHandle) {
        let entry = self.entry_mut(slot);
        if entry.gpu_handle == Some(handle) {
            return;
        }
        entry.gpu_handle = Some(handle);
        let start = entry.meta.face_geo_start as usize;
        let count = entry.meta.face_geo_count as usize;
        let is_multimesh = entry.multimesh.is_some();

        // A zero ↔ non-zero count transition adds or drops a draw, and a
        // slab move re-keys the group: either moves the cull's slot set, so
        // the epoch follows.
        let mut drawable_changed = false;
        let mut buffer_moved = false;
        for geo in &mut self.geos[start..start + count] {
            // A masked-out row's zero count would resolve as a whole-mesh draw.
            if is_multimesh && *geo == empty_geo() {
                continue;
            }
            let was_drawable = geo.gpu.index_count != 0;
            let mut resolved = resolve_geo(
                geo.first_index,
                geo.index_count,
                geo.face,
                geo.gpu.batch_key,
                handle,
                geo.gpu.slot,
                geo.vertex_offset,
                geo.vertex_stride,
            );
            drawable_changed |= was_drawable != (resolved.index_count != 0);
            buffer_moved |= was_drawable && resolved.buffer_id != geo.gpu.buffer_id;
            resolved.cmd_index = geo.gpu.cmd_index;
            geo.gpu = resolved;
        }
        // Mark both arrays: the geo rows carry the new ranges; the meta mark
        // tells the shadow schedule a caster's bytes moved even when the
        // epoch did not (same slab, same counts).
        self.dirty_geo.mark(start as u32, count as u32);
        self.dirty_meta.mark(slot, 1);
        if drawable_changed || buffer_moved {
            self.epoch += 1;
        }
    }

    /// Upload dirty rows, recreating the GPU arrays (and re-uploading the whole
    /// mirror into them) when they are full.
    pub fn sync_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let need_meta = self.slot_high_water().max(1);
        let need_geo = (self.geos.len() as u32).max(1);
        let full = self
            .gpu
            .as_ref()
            .is_none_or(|gpu| gpu.meta_capacity < need_meta || gpu.geo_capacity < need_geo);
        if full {
            let meta_capacity = need_meta.max(META_INITIAL).next_power_of_two();
            let geo_capacity = need_geo.max(GEO_INITIAL).next_power_of_two();
            self.gpu = Some(SceneGpu {
                meta: Self::create_buffer(
                    device,
                    "scene_meta",
                    meta_capacity,
                    std::mem::size_of::<SceneMetaGpu>(),
                ),
                geo: Self::create_buffer(
                    device,
                    "scene_geo",
                    geo_capacity,
                    std::mem::size_of::<SceneGeoGpu>(),
                ),
                meta_capacity,
                geo_capacity,
            });
            self.generation += 1;
            self.dirty_meta.mark(0, self.slot_high_water());
            self.dirty_geo.mark(0, self.geos.len() as u32);
        }
        let gpu = self.gpu.as_ref().expect("ensured above");

        for (start, end) in &self.dirty_meta {
            let rows = self.slots[start as usize..end as usize].iter().map(|slot| {
                slot.as_ref()
                    .map_or_else(SceneMetaGpu::zeroed, |entry| entry.meta)
            });
            Self::write_rows(queue, &gpu.meta, start, rows, &mut self.upload_scratch);
        }
        for (start, end) in &self.dirty_geo {
            let rows = self.geos[start as usize..end as usize]
                .iter()
                .map(|geo| geo.gpu);
            Self::write_rows(queue, &gpu.geo, start, rows, &mut self.upload_scratch);
        }
        // Fold what this sync uploaded into the pending change set: the
        // shadow schedule consumes it once per frame, even across several
        // syncs. Meta ranges only matter with an epoch change (the consumer
        // keys attribution on it), so a quiet scene accumulates nothing.
        self.fold_sync_changes();
        self.allocator.free.append(&mut self.retired_slots);
        self.dirty_meta.clear();
        self.dirty_geo.clear();
    }

    /// Accumulate the dirty ranges of a sync into [`Self::pending_changes`],
    /// then move the epoch baseline: the epoch moves between syncs (inserts
    /// and updates), never during one.
    fn fold_sync_changes(&mut self) {
        if self.epoch != self.epoch_at_last_sync {
            self.pending_changes.epoch_changed = true;
            self.pending_changes
                .meta_ranges
                .extend(self.dirty_meta.ranges_snapshot());
        }
        self.epoch_at_last_sync = self.epoch;
    }

    /// `scene_meta`, bound as `mesh_uniform_slots` (group 0, binding 0). Empty
    /// until the first [`Self::sync_gpu`].
    pub fn meta_buffer(&self) -> &wgpu::Buffer {
        &self
            .gpu
            .as_ref()
            .expect("sync_gpu before binding the scene")
            .meta
    }

    /// `scene_geo`; bound by the cull dispatch of a later stage. Empty until
    /// the first [`Self::sync_gpu`].
    pub fn geo_buffer(&self) -> &wgpu::Buffer {
        &self
            .gpu
            .as_ref()
            .expect("sync_gpu before binding the scene")
            .geo
    }

    /// Apply `edit` to a row and queue it for the next [`Self::sync_gpu`].
    /// `None` for a slot that is not live.
    fn edit_persistent<T>(
        &mut self,
        slot: SceneSlot,
        edit: impl FnOnce(&mut SceneEntry) -> T,
    ) -> Option<T> {
        if !self.is_live(slot) {
            return None;
        }
        let out = edit(self.entry_mut(slot));
        self.dirty_meta.mark(slot, 1);
        Some(out)
    }

    fn create_buffer(
        device: &wgpu::Device,
        label: &str,
        rows: u32,
        row_size: usize,
    ) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size: u64::from(rows) * row_size as u64,
            // COPY_SRC: debugging code compares the GPU rows against the
            // CPU mirror by copying them out.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        })
    }

    fn write_rows<T: Pod>(
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        first_row: u32,
        rows: impl ExactSizeIterator<Item = T>,
        scratch: &mut Vec<u8>,
    ) {
        scratch.clear();
        for row in rows {
            scratch.extend_from_slice(bytemuck::bytes_of(&row));
        }
        queue.write_buffer(
            buffer,
            u64::from(first_row) * std::mem::size_of::<T>() as u64,
            scratch,
        );
        crate::render_profile::note_upload(scratch.len() as u64);
    }
}

/// `true` when bit `g` of a little-endian mask is set; words past the end
/// read as not visible (an unhidden group never sits past its mask).
fn mask_visible(mask: &[u64], g: usize) -> bool {
    mask.get(g / 64)
        .is_some_and(|w| w & (1u64 << (g % 64)) != 0)
}

fn empty_geo() -> SceneGeo {
    SceneGeo {
        first_index: 0,
        index_count: 0,
        face: 0,
        vertex_offset: 0,
        vertex_stride: 0,
        gpu: SceneGeoGpu::zeroed(),
    }
}

/// `index_count == 0` spans from `first_index` to the end of the mesh; a count
/// past the end is clamped to it.
fn mesh_index_span(first_index: u32, index_count: u32, mesh_indices: u32) -> u32 {
    let rest = mesh_indices.saturating_sub(first_index);
    if index_count == 0 {
        rest
    } else {
        index_count.min(rest)
    }
}

/// GPU range of one mesh-relative bin.
fn resolve_geo(
    first_index: u32,
    index_count: u32,
    face: u8,
    shader_id: ShaderId,
    handle: GpuMeshHandle,
    slot: SceneSlot,
    vertex_offset: u32,
    vertex_stride: u32,
) -> SceneGeoGpu {
    // `base_vertex` is a vertex index in the pipeline's stride units, so it
    // is the group's pool byte address divided by the stride the shader reads
    // at. For a standard homogeneous mesh (`vertex_stride == 0`, offset 0)
    // that collapses to `vert_offset`. Mixed meshes pool every group at a
    // storage quantum (handle.stride = LCM), so the mesh base byte
    // `vert_offset * handle.stride` plus the group's `vertex_offset` is
    // divisible by each group's stride and the quotient is integral.
    let base_byte =
        i64::from(handle.vert_offset) * i64::from(handle.stride) + i64::from(vertex_offset);
    let stride = if vertex_stride != 0 {
        vertex_stride
    } else {
        handle.stride
    };
    SceneGeoGpu {
        first_index: handle.idx_offset.saturating_add(first_index),
        index_count: mesh_index_span(first_index, index_count, handle.idx_count),
        base_vertex: (base_byte / i64::from(stride)) as i32,
        buffer_id: handle.buffer_id,
        batch_key: shader_id,
        face: u32::from(face),
        slot,
        cmd_index: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODEL: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [5.0, 6.0, 7.0, 1.0],
    ];

    fn record(bins: &[SceneBin]) -> SceneRecord<'_> {
        SceneRecord {
            mesh: MeshHandle::from_parts(1, 1),
            shader_id: 7,
            material_id: 3,
            uniform_aux: 0,
            grid_eligible: false,
            layer_mask: 1,
            model: MODEL,
            bounds: Aabb::from_min_max(glam::Vec3::splat(-1.0), glam::Vec3::splat(1.0)),
            entity_id: 42,
            flags: 0,
            family: FAMILY_STATIC,
            bins,
        }
    }

    /// A skinned mob record: palette handle 5 in a skinned family.
    fn skinned_record(bins: &[SceneBin]) -> SceneRecord<'_> {
        let mut rec = record(bins);
        rec.flags = SCENE_FLAG_SKINNED;
        rec.family = FAMILY_SKINNED | 5;
        rec
    }

    fn gpu_handle(idx_offset: u32, idx_count: u32) -> GpuMeshHandle {
        GpuMeshHandle {
            buffer_id: 2,
            vert_offset: 100,
            vert_count: 8,
            idx_offset,
            idx_count,
            stride: 20,
        }
    }

    fn three_bins() -> [SceneBin; 3] {
        [SceneBin {
            first_index: 0,
            index_count: 0,
            face: 0,
        }; 3]
    }

    #[test]
    fn freed_slot_ids_are_reused_and_never_move() {
        let mut alloc = SlotAllocator::default();
        assert_eq!((alloc.alloc(), alloc.alloc(), alloc.alloc()), (0, 1, 2));
        assert_eq!(alloc.high_water(), 3);
        alloc.free(1);
        assert_eq!(alloc.alloc(), 1);
        assert_eq!(alloc.alloc(), 3);
        assert_eq!(alloc.high_water(), 4);
    }

    #[test]
    fn dirty_ranges_merge_what_touches() {
        let mut dirty = DirtyRanges::default();
        dirty.mark(10, 2);
        dirty.mark(0, 3);
        dirty.mark(5, 1);
        let ranges: Vec<_> = (&dirty).into_iter().collect();
        assert_eq!(ranges, vec![(0, 3), (5, 6), (10, 12)]);
        // Touches [0, 3) and [5, 6): one range.
        dirty.mark(3, 2);
        // Covers part of [10, 12) and continues past its end.
        dirty.mark(11, 3);
        let ranges: Vec<_> = (&dirty).into_iter().collect();
        assert_eq!(ranges, vec![(0, 6), (10, 14)]);
        dirty.mark(7, 2);
        dirty.mark(100, 0);
        let ranges: Vec<_> = (&dirty).into_iter().collect();
        assert_eq!(ranges, vec![(0, 6), (7, 9), (10, 14)]);
        assert_eq!(dirty.rows(), 12);
        dirty.clear();
        assert!(dirty.is_empty());
    }

    #[test]
    fn slots_track_updates_removal_and_reuse() {
        let mut scene = GpuScene::new();
        let a = scene.insert(record(&[])).unwrap();
        let b = scene.insert(record(&[])).unwrap();
        assert_eq!((a, b), (0, 1));
        assert_eq!(scene.slot_high_water(), 2);
        let epoch = scene.epoch();
        assert_eq!(scene.slot_count(), 2);
        // Only the edits below are measured, not the inserts.
        scene.dirty_meta.clear();
        scene.dirty_geo.clear();

        let moved = Aabb::from_min_max(glam::Vec3::ZERO, glam::Vec3::splat(2.0));
        assert!(scene.update_transform(a, MODEL, moved));
        assert!(scene.epoch() > epoch);
        assert_eq!(scene.entry(a).meta.bounds_max, [2.0, 2.0, 2.0]);

        assert!(scene.update_aux(a, 4));
        assert!(scene.update_material(a, 9, 7, false));
        assert_eq!(
            scene.entry(a).meta.material_data,
            [9, 4, 0, GRID_INDEX_NONE]
        );
        assert!(scene.set_hidden(a, true));
        assert_ne!(scene.entry(a).meta.flags & SCENE_FLAG_HIDDEN, 0);
        assert!(scene.set_hidden(a, false));
        assert_eq!(scene.entry(a).meta.flags & SCENE_FLAG_HIDDEN, 0);
        // All three edits of row `a` are one queued range.
        assert_eq!(scene.dirty_bytes(), (128, 0));

        assert!(scene.remove(b));
        assert!(!scene.is_live(b));
        assert!(!scene.update_aux(b, 1));
        assert!(!scene.remove(b));
        assert_eq!(scene.slot_count(), 1);
        assert_ne!(scene.insert(record(&[])), Some(b));

        let before = scene.clear_epoch();
        scene.clear();
        assert_eq!(scene.clear_epoch(), before + 1);
        assert_eq!(scene.slot_count(), 0);
        assert_eq!(scene.live_slots().count(), 0);
        assert!(!scene.is_live(a));
    }

    #[test]
    fn invalid_meshes_are_refused() {
        let mut scene = GpuScene::new();
        let mut bad = record(&[]);
        bad.mesh = MeshHandle::INVALID;
        assert!(scene.insert(bad).is_none());
        assert_eq!(scene.slot_count(), 0);
    }

    /// The change set the shadow schedule consumes accumulates per sync and
    /// resets on consume: inserts and transform updates report their meta
    /// ranges, a quiet scene reports nothing.
    #[test]
    fn sync_changes_accumulate_until_consumed() {
        let mut scene = GpuScene::new();
        let a = scene.insert(record(&[])).unwrap();
        scene.fold_sync_changes();
        let changes = scene.consume_sync_changes();
        assert!(changes.epoch_changed);
        assert_eq!(changes.meta_ranges, vec![(a, a + 1)]);

        // A sync without changes reports nothing (and consumes stay empty).
        scene.fold_sync_changes();
        let changes = scene.consume_sync_changes();
        assert!(!changes.epoch_changed);
        assert!(changes.meta_ranges.is_empty());

        // A transform update reports its row; consume resets.
        let moved = Aabb::from_min_max(glam::Vec3::ZERO, glam::Vec3::splat(2.0));
        assert!(scene.update_transform(a, MODEL, moved));
        scene.fold_sync_changes();
        assert!(scene.consume_sync_changes().epoch_changed);
        assert!(scene.consume_sync_changes().meta_ranges.is_empty());
    }

    /// Live skinned slots are counted for the shadow schedule's conservative
    /// rule: inserts add, family moves and removes subtract, `clear` zeroes.
    #[test]
    fn skinned_slot_count_tracks_the_family() {
        let mut scene = GpuScene::new();
        let skin = scene.insert(skinned_record(&[])).unwrap();
        let stat = scene.insert(record(&[])).unwrap();
        assert_eq!(scene.skinned_slot_count(), 1);
        assert_eq!(scene.skinned_slot_metas().count(), 1);

        // Palette move within the skinned family keeps the count.
        assert!(scene.update_family(skin, FAMILY_SKINNED | 9));
        assert_eq!(scene.skinned_slot_count(), 1);
        // Skinned → static drops it.
        assert!(scene.update_family(skin, FAMILY_STATIC));
        assert_eq!(scene.skinned_slot_count(), 0);
        // Static → skinned raises it.
        assert!(scene.update_family(stat, FAMILY_SKINNED | 3));
        assert_eq!(scene.skinned_slot_count(), 1);

        assert!(scene.remove(stat));
        assert_eq!(scene.skinned_slot_count(), 0);
        scene.insert(skinned_record(&[])).unwrap();
        scene.clear();
        assert_eq!(scene.skinned_slot_count(), 0);
    }

    /// A skinned slot carries its flag and palette (`aux`); a palette change
    /// re-keys the family and queues the row.
    #[test]
    fn skinned_family_tracks_the_palette() {
        let mut scene = GpuScene::new();
        let slot = scene.insert(skinned_record(&three_bins())).unwrap();
        assert_ne!(scene.entry(slot).meta.flags & SCENE_FLAG_SKINNED, 0);
        assert_eq!(scene.entry(slot).family, FAMILY_SKINNED | 5);
        assert_eq!(scene.entry(slot).meta.aux, 5);
        scene.dirty_meta.clear();
        scene.dirty_geo.clear();
        let epoch = scene.epoch();

        // Palette change: family + aux move, the plan rebuilds on the epoch.
        assert!(scene.update_family(slot, FAMILY_SKINNED | 9));
        assert_eq!(scene.entry(slot).family, FAMILY_SKINNED | 9);
        assert_eq!(scene.entry(slot).meta.aux, 9);
        assert!(scene.epoch() > epoch);
        assert_eq!(scene.dirty_bytes(), (128, 0), "the meta row is queued");

        // Back to the shared static family: aux clears with it.
        assert!(scene.update_family(slot, FAMILY_STATIC));
        assert_eq!(scene.entry(slot).meta.aux, 0);
    }

    #[test]
    fn fullbright_rewrite_queues_every_persistent_row() {
        let mut scene = GpuScene::new();
        for _ in 0..3 {
            scene.insert(record(&[])).unwrap();
        }
        scene.dirty_meta.clear();
        scene.set_fullbright(true);
        for slot in scene.live_slots() {
            assert_eq!(scene.entry(slot).meta.material_data[2], 1);
        }
        assert_eq!(scene.dirty_bytes().0, 3 * 128);
        // Applied every frame: the same value again queues nothing.
        scene.dirty_meta.clear();
        scene.set_fullbright(true);
        assert!(scene.dirty_meta.is_empty());
        // A slot created afterwards picks the flag up too.
        let late = scene.insert(record(&[])).unwrap();
        assert_eq!(scene.entry(late).meta.material_data[2], 1);
        scene.dirty_meta.clear();
        scene.set_fullbright(false);
        assert_eq!(scene.dirty_bytes().0, 4 * 128);
    }

    #[test]
    fn geos_resolve_against_the_gpu_handle_once() {
        let bins = [
            SceneBin {
                first_index: 0,
                index_count: 0,
                face: 1,
            },
            SceneBin {
                first_index: 6,
                index_count: 30,
                face: 5,
            },
        ];
        let mut scene = GpuScene::new();
        let slot = scene.insert(record(&bins)).unwrap();
        assert_eq!(scene.entry(slot).meta.face_geo_count, 2);
        scene.dirty_meta.clear();
        scene.dirty_geo.clear();
        let handle = gpu_handle(200, 12);
        scene.resolve(slot, handle);
        let geos = scene.geos(slot);
        assert_eq!(geos[0].gpu.first_index, 200);
        assert_eq!(geos[0].gpu.base_vertex, 100);
        assert_eq!(geos[0].gpu.buffer_id, 2);
        assert_eq!(geos[0].gpu.batch_key, 7);
        assert_eq!(geos[0].gpu.face, 1);
        // `index_count == 0` spans from the first index to the end of the mesh.
        assert_eq!(geos[0].gpu.index_count, 12);
        // The second bin asks for 30 of the 6 remaining indices: clamped to the mesh.
        assert_eq!(geos[1].gpu.first_index, 206);
        assert_eq!(geos[1].gpu.index_count, 6);
        assert_eq!(scene.dirty_bytes(), (128, 2 * 32));
        scene.dirty_geo.clear();
        scene.dirty_meta.clear();
        // Same handle: nothing changed, nothing queued.
        scene.resolve(slot, handle);
        assert_eq!(scene.dirty_bytes(), (0, 0));
        // Another upload of the same mesh moves every geo.
        scene.resolve(slot, gpu_handle(400, 12));
        assert_eq!(scene.geos(slot)[0].gpu.first_index, 400);
    }

    #[test]
    fn removed_geo_ranges_are_reused_by_same_sized_inserts() {
        let mut scene = GpuScene::new();
        let a = scene.insert(record(&three_bins())).unwrap();
        let start = scene.entry(a).meta.face_geo_start;
        let b = scene.insert(record(&three_bins())).unwrap();
        assert_eq!(scene.entry(b).meta.face_geo_start, start + 3);
        assert!(scene.remove(a));
        // The freed rows carry no command while dead: the GPU cull walks the
        // arena by index and must not draw them against a reused slot id.
        assert!(scene.persistent_geos()[start as usize..start as usize + 3]
            .iter()
            .all(|geo| geo.gpu.index_count == 0 && geo.gpu.slot == 0));
        // Three records: takes the freed range instead of growing the arena.
        let c = scene.insert(record(&three_bins())).unwrap();
        assert_eq!(scene.entry(c).meta.face_geo_start, start);
        assert!(!scene.is_live(a));
        assert_eq!(scene.persistent_geos()[start as usize].gpu.slot, c);
        assert_eq!(scene.persistent_geo_count(), 6);
    }

    #[test]
    fn geo_cmd_index_updates_queue_only_moved_rows() {
        let mut scene = GpuScene::new();
        let a = scene.insert(record(&three_bins())).unwrap();
        let start = scene.entry(a).meta.face_geo_start;
        scene.dirty_meta.clear();
        scene.dirty_geo.clear();
        // Same value: no row is queued.
        assert!(!scene.set_geo_cmd_index(start, 0));
        assert_eq!(scene.dirty_bytes(), (0, 0));
        // A move queues exactly one row.
        assert!(scene.set_geo_cmd_index(start + 1, 7));
        assert_eq!(scene.persistent_geos()[start as usize + 1].gpu.cmd_index, 7);
        assert_eq!(scene.dirty_bytes(), (0, 32));
        assert!(scene.set_geo_cmd_index(start + 2, 9));
        assert_eq!(scene.dirty_bytes(), (0, 64));
        // Out of range: refused.
        assert!(!scene.set_geo_cmd_index(scene.persistent_geo_count() as u32, 0));
    }

    #[test]
    fn command_groups_queue_only_moved_rows() {
        use crate::renderer::features::gpu_cull::CommandGroups;

        let mut scene = GpuScene::new();
        let a = scene.insert(record(&three_bins())).unwrap();
        let b = scene.insert(record(&one_bin_record())).unwrap();
        scene.resolve(a, gpu_handle(200, 30));
        scene.resolve(b, gpu_handle(300, 30));
        scene.dirty_meta.clear();
        scene.dirty_geo.clear();

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);
        // Only rows whose command index moved queue: a's first geo keeps
        // command 0 and queues nothing; a's other two geos and b's geo move.
        assert_eq!(scene.dirty_bytes(), (0, 3 * 32));

        // Same epoch: the plan is reused and queues nothing at all.
        plan.build(&mut scene, 0, |_| 0);
        assert_eq!(scene.dirty_bytes(), (0, 3 * 32));

        // A remove empties its rows and queues them for the GPU.
        assert!(scene.remove(a));
        scene.dirty_geo.clear();
        scene.dirty_meta.clear();
        assert!(
            scene
                .persistent_geos()
                .iter()
                .any(|geo| geo.gpu.index_count == 0),
            "removed rows carry no command"
        );
        plan.build(&mut scene, 0, |_| 0);
        assert_eq!(plan.groups().len(), 1, "only b's group is left");
    }

    fn one_bin_record() -> [SceneBin; 1] {
        [SceneBin {
            first_index: 0,
            index_count: 0,
            face: 0,
        }]
    }

    #[test]
    fn update_material_only_rewrites_geos_for_another_shader() {
        let mut scene = GpuScene::new();
        let slot = scene.insert(record(&three_bins())).unwrap();
        scene.resolve(slot, gpu_handle(200, 12));
        scene.dirty_meta.clear();
        scene.dirty_geo.clear();
        // Same shader: the row alone changes, no geo is queued.
        assert!(scene.update_material(slot, 5, 7, false));
        assert_eq!(scene.entry(slot).meta.material_data[0], 5);
        assert_eq!(scene.dirty_bytes(), (128, 0));
        // Another shader: the geos join its batch and keep their GPU ranges.
        assert!(scene.update_material(slot, 6, 11, true));
        assert_eq!(scene.entry(slot).shader_id, 11);
        assert_ne!(scene.entry(slot).meta.flags & SCENE_FLAG_TRANSPARENT, 0);
        assert!(scene
            .geos(slot)
            .iter()
            .all(|geo| geo.gpu.batch_key == 11 && geo.gpu.first_index == 200));
        assert_eq!(scene.dirty_bytes(), (128, 3 * 32));
        // A third shader, an opaque one: the flag follows it.
        assert!(scene.update_material(slot, 6, 12, false));
        assert_eq!(scene.entry(slot).meta.flags & SCENE_FLAG_TRANSPARENT, 0);
        // The family is untouched by a material update.
        assert_eq!(scene.entry(slot).family, FAMILY_STATIC);
    }

    /// `DrawFx` application and removal: presence stores the word, alpha <
    /// 255 routes the slot transparent and re-keys its geos with the blended
    /// bit (valid `alpha = 0` stays blended); clearing the fx restores the
    /// material's base routing and plain keys.
    #[test]
    fn draw_fx_update_and_removal_follow_base_routing() {
        let mut scene = GpuScene::new();
        let slot = scene.insert(record(&three_bins())).unwrap();
        scene.dirty_meta.clear();
        scene.dirty_geo.clear();

        // Opaque tint (alpha 255): present, no routing change.
        let epoch = scene.epoch();
        let tint = DrawFx::pack([255, 128, 0, 255]);
        assert!(scene.update_draw_fx(slot, tint.packed));
        assert_eq!(scene.entry(slot).meta.draw_fx, tint.packed);
        assert_ne!(scene.entry(slot).meta.flags & SCENE_FLAG_DRAW_FX, 0);
        assert_eq!(scene.entry(slot).meta.flags & SCENE_FLAG_TRANSPARENT, 0);
        assert_eq!(scene.dirty_bytes(), (128, 0));
        assert_eq!(scene.epoch(), epoch);
        scene.dirty_meta.clear();
        assert!(!scene.update_draw_fx(slot, tint.packed));
        assert_eq!(scene.dirty_bytes(), (0, 0));

        // Explicit alpha blending still applies at full opacity.
        let blended = DrawFx::pack([255, 255, 255, 255]).with_blend();
        assert!(scene.update_draw_fx(slot, blended.packed));
        assert_ne!(scene.entry(slot).meta.flags & SCENE_FLAG_TRANSPARENT, 0);
        assert!(scene
            .geos(slot)
            .iter()
            .all(|geo| geo.gpu.batch_key & BATCH_KEY_BLENDED != 0));

        assert_eq!(scene.dirty_bytes(), (128, 3 * 32));
        assert!(scene.epoch() > epoch);

        // Resolving and replacing the material must retain the active override.
        scene.resolve(slot, gpu_handle(200, 12));
        assert!(scene
            .geos(slot)
            .iter()
            .all(|geo| geo.gpu.batch_key == (7 | BATCH_KEY_BLENDED)));
        assert!(scene.update_material(slot, 6, 11, false));
        assert_eq!(
            scene.entry(slot).meta.flags & (SCENE_FLAG_DRAW_FX | SCENE_FLAG_TRANSPARENT),
            SCENE_FLAG_DRAW_FX | SCENE_FLAG_TRANSPARENT
        );
        assert!(scene
            .geos(slot)
            .iter()
            .all(|geo| geo.gpu.batch_key == (11 | BATCH_KEY_BLENDED)));

        scene.dirty_meta.clear();
        scene.dirty_geo.clear();
        let previous_epoch = scene.epoch();
        let additive = blended.with_additive();
        assert!(scene.update_draw_fx(slot, additive.packed));
        assert!(
            scene.epoch() > previous_epoch,
            "alpha to additive must rebuild batch groups"
        );
        assert!(scene
            .geos(slot)
            .iter()
            .all(|geo| { geo.gpu.batch_key == (11 | BATCH_KEY_BLENDED | BATCH_KEY_ADDITIVE) }));
        assert!(scene.update_draw_fx(slot, blended.packed));

        scene.dirty_meta.clear();
        scene.dirty_geo.clear();
        let epoch = scene.epoch();
        // A valid alpha = 0 stays present and blended (fully invisible).
        let invisible = DrawFx::pack([255, 255, 255, 0]);
        assert!(scene.update_draw_fx(slot, invisible.packed));
        assert_ne!(scene.entry(slot).meta.flags & SCENE_FLAG_TRANSPARENT, 0);
        assert_eq!(scene.entry(slot).meta.draw_fx, invisible.packed);
        assert_eq!(scene.dirty_bytes(), (128, 0));
        assert_eq!(scene.epoch(), epoch);

        // Removal: back to the opaque base routing, plain keys.
        assert!(scene.update_draw_fx(slot, 0));
        assert_eq!(scene.entry(slot).meta.draw_fx, 0);
        assert_eq!(
            scene.entry(slot).meta.flags & (SCENE_FLAG_DRAW_FX | SCENE_FLAG_TRANSPARENT),
            0
        );
        assert!(scene
            .geos(slot)
            .iter()
            .all(|geo| geo.gpu.batch_key & BATCH_KEY_BLENDED == 0));
    }

    #[test]
    #[should_panic(expected = "scene slot 0 is not live")]
    fn reading_a_dead_slot_panics() {
        let scene = GpuScene::new();
        let _ = scene.entry(0);
    }

    /// Between plan builds the plan owns `cmd_index` and re-keys groups from
    /// `buffer_id`. A mesh re-uploaded into another slab re-resolves its
    /// slots; the rows must keep their command index (else the geo writes
    /// another geo's arena slot) and an epoch must force the next plan build
    /// to re-key the moved group. The pre-fix behaviour (wipe `cmd_index`
    /// to 0, keep the epoch on a slab move) displaced the command into the
    /// first arena slot: two geos raced writing one command and the loser's
    /// draw came out as stretched triangles in the shadow maps.
    #[test]
    fn re_resolve_keeps_plan_assignment_consistent() {
        use crate::renderer::features::gpu_cull::CommandGroups;

        let mut scene = GpuScene::new();
        let a = scene.insert(record(&three_bins())).unwrap();
        let b = scene.insert(record(&one_bin_record())).unwrap();
        scene.resolve(a, gpu_handle(200, 30));
        scene.resolve(b, gpu_handle(300, 30));

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);
        scene.dirty_geo.clear();
        scene.dirty_meta.clear();
        // Arena order: a's three geos, then b's — one contiguous command run.
        let indices: Vec<u32> = scene
            .persistent_geos()
            .iter()
            .map(|geo| geo.gpu.cmd_index)
            .collect();
        assert_eq!(indices, [0, 1, 2, 3]);

        // Re-upload the same mesh at a different offset in the same slab:
        // membership is unchanged, so the epoch stays and every geo keeps
        // its plan-assigned command index (a wiped index would land the geo
        // on arena slot 0).
        let epoch = scene.epoch();
        scene.resolve(a, gpu_handle(500, 30));
        assert_eq!(scene.epoch(), epoch, "same-slab re-resolve keeps the plan");
        let after: Vec<u32> = scene
            .persistent_geos()
            .iter()
            .map(|geo| geo.gpu.cmd_index)
            .collect();
        assert_eq!(after, indices, "re-resolve must keep cmd_index");

        // Re-upload into ANOTHER slab: the geo's group membership moves
        // (the group key carries buffer_id), so the epoch must move the
        // plan to a rebuild — the stale plan would keep drawing the geo
        // with the old slab's buffers.
        let mut moved = gpu_handle(500, 30);
        moved.buffer_id = 9;
        scene.resolve(a, moved);
        assert!(
            scene.epoch() > epoch,
            "a slab move re-keys groups: the epoch must advance"
        );
        plan.build(&mut scene, 0, |_| 0);
        let (b_group, a_group) = (
            plan.groups().iter().position(|g| g.buffer_id == 2).unwrap(),
            plan.groups().iter().position(|g| g.buffer_id == 9).unwrap(),
        );
        assert_ne!(b_group, a_group, "the moved geo sits in its own group");
        // The rebuilt plan's indices are disjoint per stream: no two
        // drawable geos share an arena slot.
        let mut seen = std::collections::HashSet::new();
        for (gi, geo) in scene.persistent_geos().iter().enumerate() {
            if geo.gpu.index_count == 0 {
                continue;
            }
            assert_eq!(
                geo.gpu.cmd_index,
                plan.cmd_indices()[gi],
                "plan and mirror agree"
            );
            assert!(seen.insert(geo.gpu.cmd_index), "no duplicate command slot");
        }
    }

    // ── Multimesh slots ─────────────────────────────────────────────────────

    fn multimesh_group(first: u32, count: u32, material_row: u32, shader: u32) -> MultimeshGroup {
        MultimeshGroup {
            bin: SceneBin {
                first_index: first,
                index_count: count,
                face: 0,
            },
            material_row,
            shader_id: shader,
            transparent: false,
            // Distinct per-group boxes (the cull target per carrier row).
            bounds_min: [-10.0 + first as f32, -10.0, -10.0],
            bounds_max: [first as f32, 10.0, 10.0],
            vertex_offset: 0,
            vertex_stride: 0,
        }
    }

    /// A mixed-layout variant: the group's vertices live at `vertex_offset`
    /// bytes into the mesh's vertex stream and the shader reads them at
    /// `vertex_stride` bytes per vertex.
    fn mixed_group(
        first: u32,
        count: u32,
        vertex_offset: u32,
        vertex_stride: u32,
    ) -> MultimeshGroup {
        let mut g = multimesh_group(first, count, 3, 7);
        g.vertex_offset = vertex_offset;
        g.vertex_stride = vertex_stride;
        g
    }

    fn multimesh_record<'a>(
        groups: &'a [MultimeshGroup],
        mask_words: &'a [u64],
    ) -> MultimeshRecord<'a> {
        MultimeshRecord {
            mesh: MeshHandle::from_parts(1, 1),
            model: MODEL,
            family: FAMILY_STATIC,
            aux: 0,
            grid_eligible: false,
            layer_mask: 1,
            entity_id: 42,
            groups,
            mask_words,
        }
    }

    #[test]
    fn extraction_cannot_remove_a_replacement_multimesh_carrier() {
        use crate::renderer::features::gpu_cull::CommandGroups;

        let mut scene = GpuScene::new();
        let old = scene.insert(record(&[])).unwrap();
        let submitted = scene.insert(record(&[])).unwrap();
        scene.remove(old); // Pre-extract sweep; the ECS cache still remembers `old`.
        scene.remove(submitted); // An explicit submission with no ECS cache.

        let groups = [multimesh_group(0, 10, 3, 7)];
        let replacement = scene
            .insert_multimesh(multimesh_record(&groups, &[1]))
            .unwrap();
        // With immediate reuse, `old` would now be the replacement's carrier.
        scene.remove(old); // Final ECS cache prune.
        scene.resolve(replacement, gpu_handle(500, 30));

        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |_| 0);
        assert_eq!(plan.groups()[0].cmd_count, 1);
        let carrier = scene.geos(replacement)[0].gpu.slot;
        assert_eq!(scene.entry(carrier).group_of, Some(replacement));
    }

    /// The slot: ONE logical slot (union bounds, no meta material of its own)
    /// whose draw list is its geo range — row `g` = group `g` when visible,
    /// zeroed when not — plus one carrier row per group (the group's material
    /// and the group's bbox for the cull).
    #[test]
    fn multimesh_slot_draw_list_and_carriers() {
        let mut scene = GpuScene::new();
        let groups = [
            multimesh_group(0, 10, 3, 7),
            multimesh_group(10, 10, 4, 9),
            multimesh_group(20, 10, 3, 7), // same material as group 0
        ];
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b010]))
            .unwrap();
        assert_eq!(scene.slot_count(), 1);

        let entry = scene.entry(slot);
        assert_eq!(entry.meta.face_geo_count, 3, "the list is pre-reserved");
        // Union of the group boxes, baked to world by MODEL (translation).
        let model = glam::Mat4::from_cols_array_2d(&MODEL);
        let union = Aabb::EMPTY
            .merge(transform_aabb(
                groups[0].bounds_min,
                groups[0].bounds_max,
                &model,
            ))
            .merge(transform_aabb(
                groups[2].bounds_min,
                groups[2].bounds_max,
                &model,
            ));
        assert_eq!(entry.meta.bounds_min, union.min.to_array());
        assert_eq!(entry.meta.bounds_max, union.max.to_array());
        let state = entry.multimesh.as_ref().unwrap();
        // One carrier per group, each carrying its group's material AND bbox
        // (the per-row cull target, baked to world by MODEL).
        let carriers = &state.group_carriers;
        assert_ne!(carriers[0], carriers[2], "one carrier row per group");
        assert_ne!(carriers[0], carriers[1]);
        assert_eq!(
            scene.entry(carriers[0]).meta.material_data[0],
            3,
            "the carrier carries the submesh's material row"
        );
        assert_eq!(scene.entry(carriers[0]).meta.model, MODEL);
        let b0 = transform_aabb(groups[0].bounds_min, groups[0].bounds_max, &model);
        assert_eq!(scene.entry(carriers[0]).meta.bounds_min, b0.min.to_array());
        assert_eq!(scene.entry(carriers[0]).meta.bounds_max, b0.max.to_array());
        assert_eq!(scene.entry(carriers[1]).meta.material_data[0], 4);
        let b1 = transform_aabb(groups[1].bounds_min, groups[1].bounds_max, &model);
        assert_eq!(scene.entry(carriers[1]).meta.bounds_min, b1.min.to_array());
        assert_eq!(scene.entry(carriers[1]).meta.bounds_max, b1.max.to_array());
        let rows = &scene.persistent_geos()
            [entry.meta.face_geo_start as usize..(entry.meta.face_geo_start + 3) as usize];
        assert_eq!(rows[0].index_count, 0);
        assert_eq!(rows[1].index_count, 10);
        assert_eq!(rows[1].first_index, 10);
        assert_eq!(rows[2].index_count, 0);
        assert_eq!(
            rows[1].gpu.slot, carriers[1],
            "commands address the carrier"
        );
    }

    /// Mask change semantics: identical words are a no-op; changed words
    /// rewrite the list IN PLACE (no allocation, no meta row touched, only
    /// that slot's list dirty) and move the epoch once.
    #[test]
    fn mask_change_rewrites_the_list_in_place() {
        let mut scene = GpuScene::new();
        let groups = [multimesh_group(0, 10, 3, 7), multimesh_group(10, 10, 4, 7)];
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b11]))
            .unwrap();
        // Resolve the list like the mesh pass would.
        scene.resolve(slot, gpu_handle(500, 40));
        scene.dirty_meta.clear();
        scene.dirty_geo.clear();

        let state = scene.entry(slot).multimesh.as_ref().unwrap();
        let (groups_cap, carriers_cap, mask_cap) = (
            state.groups.capacity(),
            state.group_carriers.capacity(),
            state.mask.capacity(),
        );
        let (slots_len, geos_len) = (scene.slots.len(), scene.geos.len());
        let epoch = scene.epoch();

        // Same words: the steady state — a visibility write that changes
        // nothing costs one slice compare.
        assert!(scene.update_mask(slot, &[0b11]));
        assert!(scene.dirty_geo.is_empty() && scene.dirty_meta.is_empty());
        assert_eq!(scene.epoch(), epoch);

        // Group 1 drops out: the list rewrites in place — no rows created or
        // removed (nothing reallocated), no meta row touched, only that
        // slot's list dirty, one epoch move.
        assert!(scene.update_mask(slot, &[0b01]));
        let list_start = scene.entry(slot).meta.face_geo_start;
        assert_eq!(
            (&scene.dirty_geo).into_iter().collect::<Vec<_>>(),
            vec![(list_start, 2)]
        );
        assert!(scene.dirty_meta.is_empty());
        assert_eq!(scene.epoch(), epoch + 1);
        let state = scene.entry(slot).multimesh.as_ref().unwrap();
        assert_eq!(
            (
                state.groups.capacity(),
                state.group_carriers.capacity(),
                state.mask.capacity()
            ),
            (groups_cap, carriers_cap, mask_cap),
            "nothing reallocated on a mask change"
        );
        assert_eq!((scene.slots.len(), scene.geos.len()), (slots_len, geos_len));
        let rows = &scene.persistent_geos()[list_start as usize..(list_start + 2) as usize];
        // Group 0 still visible: its row resolves pool-absolute through the
        // material carrier; group 1's row is zeroed.
        assert_eq!(rows[0].index_count, 10);
        assert_eq!(
            rows[0].gpu.first_index,
            500 + 0,
            "resolved rows are pool-absolute (CPU field stays mesh-relative)"
        );
        assert_eq!(rows[0].gpu.slot, state.group_carriers[0]);
        assert_eq!(rows[1].index_count, 0);
        assert_eq!(rows[1].gpu, SceneGeoGpu::zeroed());
        // The stored mask tracks the write (the next identical write is a
        // no-op again — the sync consumed the range above).
        scene.dirty_geo.clear();
        assert!(scene.update_mask(slot, &[0b01]));
        assert!(scene.dirty_geo.is_empty() && scene.dirty_meta.is_empty());

        // A shorter slice zero-fills the stored tail; a longer one is
        // rejected — masks are sized at insert.
        assert!(scene.update_mask(slot, &[]));
        let state = scene.entry(slot).multimesh.as_ref().unwrap();
        assert!(state.mask.iter().all(|&w| w == 0));
        let rows = &scene.persistent_geos()[list_start as usize..(list_start + 2) as usize];
        assert!(rows.iter().all(|row| row.index_count == 0));
        assert!(!scene.update_mask(slot, &[1, 1]));
    }

    /// Resolving the draw list must leave mask-hidden rows zeroed. A hidden
    /// row's CPU span reads `index_count == 0`, which `mesh_index_span`
    /// expands to "rest of the mesh" — resolving it used to turn every
    /// masked-out group into a whole-mesh command addressed at slot 0,
    /// exploding the cull plan's triangle count.
    #[test]
    fn resolve_leaves_hidden_multimesh_rows_zeroed() {
        let mut scene = GpuScene::new();
        // Group 0 visible, group 1 hidden: the whole-mesh bait is group 1
        // starting at index 0.
        let groups = [multimesh_group(0, 10, 3, 7), multimesh_group(0, 10, 4, 7)];
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b01]))
            .unwrap();
        scene.resolve(slot, gpu_handle(500, 1000));

        let state = scene.entry(slot).multimesh.as_ref().unwrap();
        let start = scene.entry(slot).meta.face_geo_start as usize;
        let rows = &scene.persistent_geos()[start..start + 2];
        assert_eq!(rows[0].index_count, 10);
        assert_eq!(rows[0].gpu.index_count, 10, "visible row resolves normally");
        assert_eq!(rows[0].gpu.slot, state.group_carriers[0]);
        assert_eq!(
            rows[1].gpu,
            SceneGeoGpu::zeroed(),
            "hidden row must stay zeroed, not resolve to the rest of the mesh"
        );
    }

    /// Mixed vertex layouts in one buffer: each group carries its own byte
    /// offset into the mesh vertex stream and shader stride; `base_vertex`
    /// is their pool byte address ÷ their stride, survives a mask rewrite,
    /// and groups of different strides never coalesce.
    #[test]
    fn mixed_stride_base_vertex_resolves_at_pool_offset_and_survives_mask() {
        let mut scene = GpuScene::new();
        scene.set_merge_bins(true);
        // One mixed mesh pooled at the storage quantum (LCM 20, 40) = 40.
        let handle = GpuMeshHandle {
            buffer_id: 2,
            vert_offset: 100, // nonzero pool offset: byte base = 100 * 40 = 4000
            vert_count: 200,
            idx_offset: 500,
            idx_count: 2000,
            stride: 40,
        };
        let groups = [
            mixed_group(0, 8, 0, 20),   // base_vertex = (4000 + 0) / 20 = 200
            mixed_group(8, 4, 320, 40), // base_vertex = (4000 + 320) / 40 = 108
        ];
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b11]))
            .unwrap();
        // Same material/shader/touch but different strides: never one command.
        assert_eq!(commands(&scene, slot), 2);
        scene.resolve(slot, handle);

        let geos = scene.geos(slot);
        assert_eq!(geos[0].gpu.base_vertex, 200);
        assert_eq!(geos[1].gpu.base_vertex, 108);
        assert_eq!(geos[0].gpu.first_index, 500);
        assert_eq!(
            geos[1].gpu.first_index, 508,
            "stream index stays 0-based, pool-absolute after resolve"
        );

        // Mask rewrite refills the rows from the stored groups and re-resolves
        // them with the same stream metadata (no leaked old base_vertex).
        assert!(scene.update_mask(slot, &[0b01]));
        assert_eq!(scene.geos(slot)[1].index_count, 0, "hidden group drops");
        assert_eq!(scene.geos(slot)[0].gpu.base_vertex, 200);
        assert!(scene.update_mask(slot, &[0b11]));
        assert_eq!(scene.geos(slot)[1].gpu.base_vertex, 108);
        assert_eq!(scene.geos(slot)[0].gpu.base_vertex, 200);
        // The stored groups expose the layout a mixed upload must bind with.
        let state = scene.entry(slot).multimesh.as_ref().unwrap();
        assert_eq!(
            (state.groups[0].vertex_offset, state.groups[0].vertex_stride),
            (0, 20)
        );
        assert_eq!(
            (state.groups[1].vertex_offset, state.groups[1].vertex_stride),
            (320, 40)
        );
    }

    #[test]
    fn draw_fx_survives_multimesh_mask_rebatch() {
        let mut scene = GpuScene::new();
        let mut groups = [multimesh_group(0, 6, 3, 7), multimesh_group(6, 6, 4, 11)];
        groups[1].transparent = true;
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b01]))
            .unwrap();
        let fx = DrawFx::pack([255, 255, 255, 255]).with_additive();
        assert!(scene.update_draw_fx(slot, fx.packed));
        assert_eq!(scene.geos(slot)[1], empty_geo());
        scene.resolve(slot, gpu_handle(200, 12));
        scene.dirty_meta.clear();
        scene.dirty_geo.clear();

        assert!(scene.update_mask(slot, &[0b11]));
        assert_eq!(scene.dirty_bytes(), (0, 2 * 32));
        for (geo, group) in scene.geos(slot).iter().zip(groups) {
            assert_eq!(
                geo.gpu.batch_key,
                group.shader_id | BATCH_KEY_BLENDED | BATCH_KEY_ADDITIVE
            );
            assert_eq!(scene.entry(geo.gpu.slot).meta.draw_fx, fx.packed);
        }

        assert!(scene.update_draw_fx(slot, 0));
        assert_ne!(scene.entry(slot).meta.flags & SCENE_FLAG_TRANSPARENT, 0);
        for (geo, group) in scene.geos(slot).iter().zip(groups) {
            assert_eq!(geo.gpu.batch_key, group.shader_id);
            assert_eq!(
                scene.entry(geo.gpu.slot).meta.flags
                    & (SCENE_FLAG_DRAW_FX | SCENE_FLAG_TRANSPARENT),
                if group.transparent {
                    SCENE_FLAG_TRANSPARENT
                } else {
                    0
                }
            );
        }
    }

    /// The whole slot removes as one: carrier rows, the draw list and the
    /// identity row go together; `set_hidden` and the transform reach the
    /// carriers.
    #[test]
    fn multimesh_remove_cascades() {
        let mut scene = GpuScene::new();
        let groups = [multimesh_group(0, 10, 3, 7), multimesh_group(10, 10, 4, 7)];
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[1]))
            .unwrap();
        let carriers: Vec<_> = scene
            .entry(slot)
            .multimesh
            .as_ref()
            .unwrap()
            .group_carriers
            .clone();
        let geos_before = scene.geos.len();

        assert!(scene.set_hidden(slot, true));
        assert_ne!(scene.entry(slot).meta.flags & SCENE_FLAG_HIDDEN, 0);
        for &carrier in &carriers {
            assert_ne!(scene.entry(carrier).meta.flags & SCENE_FLAG_HIDDEN, 0);
        }
        let moved = Aabb::from_min_max(glam::Vec3::ZERO, glam::Vec3::splat(2.0));
        assert!(scene.update_transform(slot, MODEL, moved));
        let model = glam::Mat4::from_cols_array_2d(&MODEL);
        for (g, &carrier) in carriers.iter().enumerate() {
            assert_eq!(scene.entry(carrier).meta.model, MODEL);
            // The carrier's world bbox is re-derived from its group's
            // model-space box under the new matrix (a moving multimesh
            // entity keeps fresh cull bounds; `bounds` arg is ignored).
            let b = transform_aabb(groups[g].bounds_min, groups[g].bounds_max, &model);
            assert_eq!(scene.entry(carrier).meta.bounds_min, b.min.to_array());
            assert_eq!(scene.entry(carrier).meta.bounds_max, b.max.to_array());
        }

        assert!(scene.remove(slot));
        assert_eq!(scene.slot_count(), 0);
        assert!(!scene.is_live(slot));
        for &carrier in &carriers {
            assert!(!scene.is_live(carrier));
        }
        assert_eq!(scene.geos.len(), geos_before, "the list range frees back");
    }

    /// Insert input is validated: no groups, a mask that does not cover the
    /// groups, or an invalid mesh are refused.
    #[test]
    fn multimesh_insert_refuses_bad_input() {
        let mut scene = GpuScene::new();
        let groups = [multimesh_group(0, 10, 3, 7)];
        assert!(scene
            .insert_multimesh(multimesh_record(&groups, &[]))
            .is_none());
        assert!(scene
            .insert_multimesh(multimesh_record(&groups, &[0]))
            .is_some());
        let mut rec = multimesh_record(&groups, &[1]);
        rec.mesh = MeshHandle::INVALID;
        assert!(scene.insert_multimesh(rec).is_none());
    }

    /// Group bounds are MODEL-space: insert bakes them to world with the
    /// record's matrix, and a transform update re-derives every carrier's
    /// world bbox (plus the union) from the stored model-space boxes — a
    /// moving multimesh entity keeps fresh cull bounds with no rebuild.
    #[test]
    fn multimesh_bounds_follow_the_transform() {
        let mut scene = GpuScene::new();
        let groups = [multimesh_group(0, 10, 3, 7), multimesh_group(10, 10, 4, 7)];
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[1]))
            .unwrap();
        let carriers: Vec<_> = scene
            .entry(slot)
            .multimesh
            .as_ref()
            .unwrap()
            .group_carriers
            .clone();
        // Insert baked the group boxes with MODEL (translation 5,6,7).
        let base = glam::Mat4::from_cols_array_2d(&MODEL);
        let b = transform_aabb(groups[0].bounds_min, groups[0].bounds_max, &base);
        assert_eq!(scene.entry(slot).meta.bounds_min, b.min.to_array());

        // Move +10 on x, double y: group boxes and the union follow.
        let moved = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [10.0, 0.0, 0.0, 1.0],
        ];
        let ignored = Aabb::from_min_max(glam::Vec3::splat(7.0), glam::Vec3::splat(8.0));
        assert!(scene.update_transform(slot, moved, ignored));
        // Column-major Mat4: translation lives in column 3, rows are rows.
        let model = glam::Mat4::from_cols_array_2d(&moved);
        for (g, &carrier) in carriers.iter().enumerate() {
            let b = transform_aabb(groups[g].bounds_min, groups[g].bounds_max, &model);
            assert_eq!(scene.entry(carrier).meta.bounds_min, b.min.to_array());
            assert_eq!(scene.entry(carrier).meta.bounds_max, b.max.to_array());
        }
        let mut union = Aabb::EMPTY;
        for g in &groups {
            union = union.merge(transform_aabb(g.bounds_min, g.bounds_max, &model));
        }
        assert_eq!(scene.entry(slot).meta.bounds_min, union.min.to_array());
        assert_eq!(scene.entry(slot).meta.bounds_max, union.max.to_array());
    }

    /// A skinned family flags the parent and every carrier row, feeds
    /// skinned_live, and update_family re-keys all rows on a palette change
    /// (bookkeeping stays exact through insert → re-family → remove).
    #[test]
    fn multimesh_skinned_family_flags_rows_and_tracks_live_count() {
        let mut scene = GpuScene::new();
        let groups = [multimesh_group(0, 10, 3, 7)];
        let mut rec = multimesh_record(&groups, &[1]);
        rec.family = FAMILY_SKINNED | 5;
        rec.aux = 0x1234;
        let slot = scene.insert_multimesh(rec).unwrap();
        let carrier = scene.entry(slot).multimesh.as_ref().unwrap().group_carriers[0];
        assert_eq!(scene.skinned_slot_count(), 2, "parent + one carrier");
        for row in [slot, carrier] {
            assert_ne!(scene.entry(row).meta.flags & SCENE_FLAG_SKINNED, 0);
            assert_eq!(scene.entry(row).family, FAMILY_SKINNED | 5);
            assert_eq!(scene.entry(row).meta.aux, 5, "palette key in meta.aux");
        }
        assert_eq!(scene.entry(slot).meta.material_data[1], 0x1234);
        assert_eq!(
            scene.entry(carrier).meta.material_data,
            [3, 0x1234, 0, GRID_INDEX_NONE]
        );

        // Palette change: every row re-keys, the live count stays 2.
        assert!(scene.update_family(slot, FAMILY_SKINNED | 9));
        assert_eq!(scene.skinned_slot_count(), 2);
        for row in [slot, carrier] {
            assert_eq!(scene.entry(row).family, FAMILY_SKINNED | 9);
            assert_eq!(scene.entry(row).meta.aux, 9);
        }

        // Aux change mirrors onto the carrier; removal drops both rows.
        assert!(scene.update_aux(slot, 77));
        assert_eq!(scene.entry(carrier).meta.material_data[1], 77);
        assert!(scene.remove(slot));
        assert_eq!(scene.skinned_slot_count(), 0);
    }

    fn bin(first_index: u32, index_count: u32, face: u8) -> SceneBin {
        SceneBin {
            first_index,
            index_count,
            face,
        }
    }

    /// Every `(face, index)` a bin list draws, sorted — the union a merge must
    /// preserve for non-overlapping inputs.
    fn drawn(bins: &[SceneBin]) -> Vec<(u8, u32)> {
        let mut out: Vec<(u8, u32)> = bins
            .iter()
            .flat_map(|b| (b.first_index..b.first_index + b.index_count).map(move |i| (b.face, i)))
            .collect();
        out.sort_unstable();
        out
    }

    /// xorshift32: deterministic pseudo-random bins without a dev-dependency.
    fn next_u32(state: &mut u32) -> u32 {
        *state ^= *state << 13;
        *state ^= *state >> 17;
        *state ^= *state << 5;
        *state
    }

    #[test]
    fn merge_preserves_drawn_indices_per_face() {
        let mut seed = 0x1234_5678u32;
        for _ in 0..2000 {
            let count = (next_u32(&mut seed) % 6) as usize;
            let mut bins = Vec::with_capacity(count);
            let mut cursor = 0u32;
            for _ in 0..count {
                // A gap of 0..=3 indices (0 = touching), a run of 1..=6, face 0..=6.
                cursor += next_u32(&mut seed) % 4;
                let len = 1 + next_u32(&mut seed) % 6;
                let face = (next_u32(&mut seed) % 7) as u8;
                bins.push(bin(cursor, len, face));
                cursor += len;
            }
            let merged = merge_bins(&bins, true);
            assert!(merged.len() <= bins.len());
            assert_eq!(drawn(&bins), drawn(&merged), "{bins:?} -> {merged:?}");
            // Idempotent, and off is the identity.
            assert_eq!(&*merge_bins(&merged, true), &*merged);
            assert_eq!(&*merge_bins(&bins, false), &bins[..]);
        }
    }

    #[test]
    fn merge_stops_at_gaps_face_changes_and_whole_mesh_bins() {
        // A 3-bin touching chain (per face) collapses to one.
        let chain = [bin(0, 4, 0), bin(4, 4, 0), bin(8, 4, 0)];
        assert_eq!(&*merge_bins(&chain, true), &[bin(0, 12, 0)][..]);
        // A gap stays a gap: the skipped indices are not drawn.
        let gap = [bin(0, 4, 0), bin(6, 2, 0)];
        assert_eq!(&*merge_bins(&gap, true), &gap[..]);
        // Different faces never merge; the same-face run still does.
        let faces = [bin(0, 4, 0), bin(4, 4, 1), bin(8, 4, 1)];
        assert_eq!(
            &*merge_bins(&faces, true),
            &[bin(0, 4, 0), bin(4, 8, 1)][..]
        );
        // `index_count == 0` is "whole mesh": its end is only known at resolve.
        let whole = [bin(0, 0, 0), bin(4, 4, 0)];
        assert_eq!(&*merge_bins(&whole, true), &whole[..]);
    }

    #[test]
    fn merge_cvar_collapses_a_slot_geo_range() {
        let bins = [bin(0, 4, 3), bin(4, 4, 3), bin(8, 4, 3)];
        let mut off = GpuScene::new();
        let off_slot = off.insert(record(&bins)).unwrap();
        assert_eq!(off.entry(off_slot).meta.face_geo_count, 3);

        let mut on = GpuScene::new();
        on.set_merge_bins(true);
        let on_slot = on.insert(record(&bins)).unwrap();
        assert_eq!(on.entry(on_slot).meta.face_geo_count, 1);
        let geos = on.geos(on_slot);
        assert_eq!(
            (geos[0].first_index, geos[0].index_count, geos[0].face),
            (0, 12, 3)
        );
    }

    /// The slot's indirect commands: the rows that still carry an index
    /// range. Hidden groups' rows are zeroed, so this is the command count
    /// the cull plan builds (off = one per visible group, on = one per
    /// coalesced visible run).
    fn commands(scene: &GpuScene, slot: SceneSlot) -> usize {
        scene
            .geos(slot)
            .iter()
            .filter(|geo| geo.index_count != 0)
            .count()
    }

    /// `r_merge_bins` on the multimesh path merges the VISIBLE run a mask
    /// leaves: a hidden group splits it (its geometry is never in a merged
    /// range), an all-visible run collapses to one command. The merged range
    /// is the union of the run's ranges.
    #[test]
    fn merge_cvar_coalesces_visible_multimesh_runs() {
        let groups: Vec<MultimeshGroup> =
            (0..5).map(|g| multimesh_group(g * 10, 10, 3, 7)).collect();
        let mut scene = GpuScene::new();
        scene.set_merge_bins(true);
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b1_1111]))
            .unwrap();
        // All visible, touching, same material: one command over 0..50.
        assert_eq!(commands(&scene, slot), 1);
        assert_eq!(
            (
                scene.geos(slot)[0].first_index,
                scene.geos(slot)[0].index_count
            ),
            (0, 50)
        );

        // Group 1 hidden: a 3-long visible run after it plus the single group
        // before it -> exactly two commands, and the hidden row is zeroed.
        assert!(scene.update_mask(slot, &[0b1_1101]));
        assert_eq!(commands(&scene, slot), 2);
        assert_eq!(
            (
                scene.geos(slot)[0].first_index,
                scene.geos(slot)[0].index_count
            ),
            (0, 10)
        );
        assert_eq!(
            (
                scene.geos(slot)[2].first_index,
                scene.geos(slot)[2].index_count
            ),
            (20, 30)
        );
        assert_eq!(scene.geos(slot)[1].index_count, 0);
        assert_eq!(scene.geos(slot)[3].index_count, 0);
    }

    /// A material change and a hole in the index range both break a run, so
    /// the merge never draws geometry the groups did not submit.
    #[test]
    fn merge_cvar_keeps_material_and_gap_breaks() {
        use crate::renderer::features::gpu_cull::CommandGroups;

        let groups = [
            multimesh_group(0, 10, 3, 7),
            multimesh_group(10, 10, 4, 7), // other material: breaks the run
            multimesh_group(20, 10, 3, 7),
            multimesh_group(40, 10, 3, 7), // 30..40 skipped: a gap breaks it
        ];
        let mut scene = GpuScene::new();
        scene.set_merge_bins(true);
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b1111]))
            .unwrap();
        scene.resolve(slot, gpu_handle(200, 50));
        let mut plan = CommandGroups::default();
        plan.build(&mut scene, 0, |row| row - 3);
        assert_eq!(
            plan.groups()
                .iter()
                .map(|group| (group.page, group.cmd_count, group.index_count))
                .collect::<Vec<_>>(),
            [(0, 3, 30), (1, 1, 10)]
        );
    }

    /// Re-running with a flipped mask recomputes the runs from scratch: a
    /// merged pair splits when one side drops out, and re-merges when both
    /// come back.
    #[test]
    fn merge_cvar_recomputes_on_a_mask_flip() {
        let groups = [multimesh_group(0, 10, 3, 7), multimesh_group(10, 10, 3, 7)];
        let mut scene = GpuScene::new();
        scene.set_merge_bins(true);
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b11]))
            .unwrap();
        assert_eq!(commands(&scene, slot), 1);

        // The head drops: only the tail group survives, on its own row.
        assert!(scene.update_mask(slot, &[0b10]));
        assert_eq!(commands(&scene, slot), 1);
        assert_eq!(scene.geos(slot)[0].index_count, 0);
        assert_eq!(
            (
                scene.geos(slot)[1].first_index,
                scene.geos(slot)[1].index_count
            ),
            (10, 10)
        );

        // And back: the pair merges again over the union range.
        assert!(scene.update_mask(slot, &[0b11]));
        assert_eq!(commands(&scene, slot), 1);
        assert_eq!(
            (
                scene.geos(slot)[0].first_index,
                scene.geos(slot)[0].index_count
            ),
            (0, 20)
        );

        // Nothing visible: no command at all.
        assert!(scene.update_mask(slot, &[0b00]));
        assert_eq!(commands(&scene, slot), 0);
    }

    /// Off is the pre-merge layout byte for byte: one command per visible
    /// group, none of them widened.
    #[test]
    fn merge_cvar_off_leaves_one_command_per_visible_group() {
        let groups = [
            multimesh_group(0, 10, 3, 7),
            multimesh_group(10, 10, 3, 7),
            multimesh_group(20, 10, 3, 7),
        ];
        let mut scene = GpuScene::new();
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b111]))
            .unwrap();
        assert_eq!(commands(&scene, slot), 3);
        assert_eq!(
            (
                scene.geos(slot)[0].first_index,
                scene.geos(slot)[0].index_count
            ),
            (0, 10)
        );
        assert!(scene.update_mask(slot, &[0b101]));
        assert_eq!(commands(&scene, slot), 2);
    }

    /// A coalesced run's head carrier culls on the union of the run's boxes
    /// (so the merged row is never culled while one of its groups is in
    /// view); an unmerged row keeps its group's own box.
    #[test]
    fn merge_cvar_widens_the_run_head_carrier_box() {
        let groups = [multimesh_group(0, 10, 3, 7), multimesh_group(10, 10, 3, 7)];
        let mut scene = GpuScene::new();
        scene.set_merge_bins(true);
        let slot = scene
            .insert_multimesh(multimesh_record(&groups, &[0b11]))
            .unwrap();
        let model = glam::Mat4::from_cols_array_2d(&MODEL);
        let union = transform_aabb(groups[0].bounds_min, groups[0].bounds_max, &model).merge(
            transform_aabb(groups[1].bounds_min, groups[1].bounds_max, &model),
        );
        let carrier = scene.entry(slot).multimesh.as_ref().unwrap().group_carriers[0];
        let entry = scene.entry(carrier);
        assert_eq!(entry.meta.bounds_min, union.min.to_array());
        assert_eq!(entry.meta.bounds_max, union.max.to_array());
    }
}
