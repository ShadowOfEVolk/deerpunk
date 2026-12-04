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

use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};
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

/// Scene slot shader sentinel: the built-in terrain splat pass
/// (`ShaderSources.terrain_splat`, private group 1 per splat material).
/// Registry shader ids are small indices, so the top of the range is free.
pub const SHADER_TERRAIN_SPLAT: ShaderId = u32::MAX;

/// Kind bits of a packed [`SceneRecord::family`]: what a group's draws need
/// bound per slot beyond the pass-constant groups.
pub const FAMILY_KIND_SHIFT: u32 = 30;
/// Shared texture-set family: group 1/2 are pass-constant, nothing per slot.
/// All static slots share it.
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

/// Initial `scene_meta` capacity in slots; doubles when full.
const META_INITIAL: u32 = 1024;
/// Initial `scene_geo` capacity in records; doubles when full.
const GEO_INITIAL: u32 = 4096;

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
    pub _pad: u32,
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

/// Everything a slot is created from.
#[derive(Clone, Copy)]
pub struct SceneRecord<'a> {
    pub mesh: MeshHandle,
    pub shader_id: ShaderId,
    /// Material row in the texture set's `materials` buffer.
    pub material_id: u32,
    /// Copied to `material_data.y`.
    pub uniform_aux: u32,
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
    pub entity_id: u64,
    /// GPU handle the geos were resolved with. `None` until the first resolve,
    /// so the mesh pass re-resolves when a mesh is re-uploaded elsewhere.
    pub gpu_handle: Option<GpuMeshHandle>,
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
    dirty_meta: DirtyRanges,
    dirty_geo: DirtyRanges,
    /// Changes whenever anything the cull reads (bounds, layers, geos, slot set) moved.
    epoch: u64,
    /// Bumped by `clear()`: every id handed out before it is gone.
    clear_epoch: u64,
    /// `material_data.z` of every slot (`r_fullbright`).
    fullbright: u32,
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

    /// Persistent slots currently alive.
    pub fn slot_count(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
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
                material_data: [rec.material_id, rec.uniform_aux, self.fullbright, 0],
                bounds_min: rec.bounds.min.to_array(),
                aux: family_key(rec.family),
                bounds_max: rec.bounds.max.to_array(),
                face_geo_start: geo_start,
                face_geo_count: geo_count,
                layer_mask: rec.layer_mask,
                flags: rec.flags & !SCENE_FLAG_HIDDEN,
                _pad: 0,
            },
            mesh: rec.mesh,
            shader_id: rec.shader_id,
            family: rec.family,
            entity_id: rec.entity_id,
            gpu_handle: None,
        }
    }

    fn geo_of(bin: &SceneBin, shader_id: ShaderId, slot: SceneSlot) -> SceneGeo {
        SceneGeo {
            first_index: bin.first_index,
            index_count: bin.index_count,
            face: bin.face,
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
        let bins = Self::bins_of(&rec);
        let count = bins.len() as u32;
        let start = match self.free_geo.get_mut(&count).and_then(Vec::pop) {
            Some(start) => start,
            None => {
                let start = self.geos.len() as u32;
                self.geos.resize((start + count) as usize, empty_geo());
                start
            }
        };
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

    /// Move a persistent slot: new world matrix and bounds.
    pub fn update_transform(
        &mut self,
        slot: SceneSlot,
        model: [[f32; 4]; 4],
        bounds: Aabb,
    ) -> bool {
        self.edit_persistent(slot, |entry| {
            entry.meta.model = model;
            entry.meta.bounds_min = bounds.min.to_array();
            entry.meta.bounds_max = bounds.max.to_array();
        })
        .map(|_| self.epoch += 1)
        .is_some()
    }

    /// New submitter data (`material_data.y`).
    pub fn update_aux(&mut self, slot: SceneSlot, aux: u32) -> bool {
        self.edit_persistent(slot, |entry| entry.meta.material_data[1] = aux)
            .is_some()
    }

    /// New material row (`material_data.x`). A different shader re-keys the geos
    /// into that shader's batch and replaces the transparent flag with `transparent`.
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
        entry.meta.material_data[0] = material_id;
        if entry.shader_id != shader_id {
            entry.shader_id = shader_id;
            entry.meta.flags = if transparent {
                entry.meta.flags | SCENE_FLAG_TRANSPARENT
            } else {
                entry.meta.flags & !SCENE_FLAG_TRANSPARENT
            };
            let (start, count) = (entry.meta.face_geo_start, entry.meta.face_geo_count);
            for geo in &mut self.geos[start as usize..(start + count) as usize] {
                geo.gpu.batch_key = shader_id;
            }
            // The geos joined another batch: the cull's group membership moved.
            self.epoch += 1;
            self.dirty_geo.mark(start, count);
        }
        self.dirty_meta.mark(slot, 1);
        true
    }

    /// New per-slot bind family (skinned palette / splat material). The cull
    /// plan re-keys the slot's geos on the epoch bump; the row's `aux` payload
    /// follows the family key.
    pub fn update_family(&mut self, slot: SceneSlot, family: u32) -> bool {
        let was_skinned = self.is_live(slot) && is_skinned(self.entry(slot).family);
        let changed = self
            .edit_persistent(slot, |entry| {
                entry.family = family;
                entry.meta.aux = family_key(family);
            })
            .map(|_| self.epoch += 1)
            .is_some();
        if changed {
            match (is_skinned(family), was_skinned) {
                (true, false) => self.skinned_live += 1,
                (false, true) => self.skinned_live -= 1,
                _ => {}
            }
        }
        changed
    }

    /// Hidden slots are never listed as visible, so this moves the cull epoch.
    pub fn set_hidden(&mut self, slot: SceneSlot, hidden: bool) -> bool {
        self.edit_persistent(slot, |entry| {
            entry.meta.flags = if hidden {
                entry.meta.flags | SCENE_FLAG_HIDDEN
            } else {
                entry.meta.flags & !SCENE_FLAG_HIDDEN
            }
        })
        .map(|_| self.epoch += 1)
        .is_some()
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

    /// Remove a slot. Its id and geo range are reused by later inserts. The
    /// mirror's geo rows are emptied right away (and queued for the GPU): the
    /// GPU cull walks the arena by index, so a dead range must hold no command
    /// until a later insert refills it.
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
        // The GPU meta row is zeroed by the upload (the slot is `None`); the
        // shadow schedule reads dirty meta ranges to attribute changes and
        // must see the removal.
        self.dirty_meta.mark(slot, 1);
        self.allocator.free(slot);
        self.epoch += 1;
        true
    }

    /// Drop every slot (scene teardown).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.geos.clear();
        self.free_geo.clear();
        self.allocator = SlotAllocator::default();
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
        let shader_id = entry.shader_id;

        // A zero ↔ non-zero count transition adds or drops a draw, and a
        // slab move re-keys the group: either moves the cull's slot set, so
        // the epoch follows.
        let mut drawable_changed = false;
        let mut buffer_moved = false;
        for geo in &mut self.geos[start..start + count] {
            let cmd_index = geo.gpu.cmd_index;
            let old_buffer_id = geo.gpu.buffer_id;
            let was_drawable = geo.gpu.index_count != 0;
            let resolved = resolve_geo(
                geo.first_index,
                geo.index_count,
                geo.face,
                shader_id,
                handle,
                slot,
            );
            drawable_changed |= was_drawable != (resolved.index_count != 0);
            buffer_moved |= was_drawable && resolved.buffer_id != old_buffer_id;
            let mut resolved = resolved;
            resolved.cmd_index = cmd_index;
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
    }
}

fn empty_geo() -> SceneGeo {
    SceneGeo {
        first_index: 0,
        index_count: 0,
        face: 0,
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
) -> SceneGeoGpu {
    SceneGeoGpu {
        first_index: handle.idx_offset.saturating_add(first_index),
        index_count: mesh_index_span(first_index, index_count, handle.idx_count),
        base_vertex: handle.vert_offset as i32,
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
        assert_eq!(scene.entry(a).meta.material_data, [9, 4, 0, 0]);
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
        // Freed ids come back before new ones are handed out.
        assert_eq!(scene.insert(record(&[])), Some(b));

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
        assert!(
            scene.persistent_geos()[start as usize..start as usize + 3]
                .iter()
                .all(|geo| geo.gpu.index_count == 0 && geo.gpu.slot == 0)
        );
        // Three records: takes the freed range instead of growing the arena.
        let c = scene.insert(record(&three_bins())).unwrap();
        assert_eq!(scene.entry(c).meta.face_geo_start, start);
        assert_eq!(c, a);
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
        plan.build(&mut scene);
        // Only rows whose command index moved queue: a's first geo keeps
        // command 0 and queues nothing; a's other two geos and b's geo move.
        assert_eq!(scene.dirty_bytes(), (0, 3 * 32));

        // Same epoch: the plan is reused and queues nothing at all.
        plan.build(&mut scene);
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
        plan.build(&mut scene);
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
    fn update_material_rekeys_only_for_another_shader() {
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
        assert!(
            scene
                .geos(slot)
                .iter()
                .all(|geo| geo.gpu.batch_key == 11 && geo.gpu.first_index == 200)
        );
        assert_eq!(scene.dirty_bytes(), (128, 3 * 32));
        // A third shader, an opaque one: the flag follows it.
        assert!(scene.update_material(slot, 6, 12, false));
        assert_eq!(scene.entry(slot).meta.flags & SCENE_FLAG_TRANSPARENT, 0);
        // The family is untouched by a material update.
        assert_eq!(scene.entry(slot).family, FAMILY_STATIC);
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
        plan.build(&mut scene);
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
        plan.build(&mut scene);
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
}
