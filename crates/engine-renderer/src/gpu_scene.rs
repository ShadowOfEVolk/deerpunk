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
//! those. Persistent slots live as long as their object does. Transient slots
//! live one frame: the skinned draws, pushed once the cull ran.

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
    /// Submitter data reserved for a later stage (bone palette index).
    pub aux: u32,
    pub bounds_max: [f32; 3],
    /// Geos of this slot: `scene_geo[face_geo_start..face_geo_start + face_geo_count]`.
    /// Mirror rows of transient slots keep an index into their own arena;
    /// [`GpuScene::sync_gpu`] writes them with this global one.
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

    /// One past the highest persistent id; transient slots start here.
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
    pub transient_slots: u32,
    /// Index ranges of the persistent arena.
    pub geos: u32,
    pub transient_geos: u32,
    /// Rows the GPU arrays hold; they double when full.
    pub meta_capacity: u32,
    pub geo_capacity: u32,
    pub clear_epoch: u64,
}

/// GPU arrays of the scene.
struct SceneGpu {
    meta: wgpu::Buffer,
    geo: wgpu::Buffer,
    /// HiZ hysteresis state, one `u32` per slot (see [`GpuScene::hiz_state_buffer`]);
    /// never written by the CPU, so no `COPY_DST`.
    hiz_state: wgpu::Buffer,
    meta_capacity: u32,
    geo_capacity: u32,
}

/// The scene: CPU mirror, dirty tracking and the GPU arrays.
#[derive(Default)]
pub struct GpuScene {
    /// Persistent slots by id; `None` = freed.
    slots: Vec<Option<SceneEntry>>,
    /// Persistent geos; a persistent entry's `face_geo_start` indexes here.
    geos: Vec<SceneGeo>,
    /// Freed geo ranges by record count, reused by later inserts.
    free_geo: HashMap<u32, Vec<u32>>,
    allocator: SlotAllocator,
    /// Per-frame slots, ids right above the persistent ones.
    transient: Vec<SceneEntry>,
    /// Geos of the transient entries, one each. Indexed by the transient
    /// entries' local `face_geo_start`, whatever the persistent arena holds.
    transient_geos: Vec<SceneGeo>,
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
            transient_slots: self.transient.len() as u32,
            geos: self.geos.len() as u32,
            transient_geos: self.transient_geos.len() as u32,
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

    /// Alive persistent slot ids.
    pub fn live_slots(&self) -> impl Iterator<Item = SceneSlot> + '_ {
        (0..self.allocator.high_water()).filter(|&slot| self.slots[slot as usize].is_some())
    }

    /// Transient slot ids of this frame.
    pub fn transient_slots(&self) -> std::ops::Range<SceneSlot> {
        self.transient_base()..self.slot_high_water()
    }

    /// One past the highest slot id a frame may reference.
    pub fn slot_high_water(&self) -> u32 {
        self.transient_base() + self.transient.len() as u32
    }

    /// `(meta bytes, geo bytes)` of persistent rows waiting for the next [`Self::sync_gpu`].
    pub fn dirty_bytes(&self) -> (usize, usize) {
        (
            self.dirty_meta.rows() * std::mem::size_of::<SceneMetaGpu>(),
            self.dirty_geo.rows() * std::mem::size_of::<SceneGeoGpu>(),
        )
    }

    /// The persistent geo arena: persistent geos are the head of the GPU
    /// `scene_geo` array, so its indices double as GPU array indices.
    pub fn persistent_geos(&self) -> &[SceneGeo] {
        &self.geos
    }

    /// Persistent geo count; the GPU cull dispatch covers exactly this many.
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
        if slot >= self.transient_base() {
            return ((slot - self.transient_base()) as usize) < self.transient.len();
        }
        self.slots
            .get(slot as usize)
            .is_some_and(|entry| entry.is_some())
    }

    /// Mirror of a live slot. Panics on a slot that was never created or was removed.
    pub fn entry(&self, slot: SceneSlot) -> &SceneEntry {
        assert!(self.is_live(slot), "scene slot {slot} is not live");
        self.entry_unchecked(slot)
    }

    pub fn entry_mut(&mut self, slot: SceneSlot) -> &mut SceneEntry {
        assert!(self.is_live(slot), "scene slot {slot} is not live");
        self.entry_unchecked_mut(slot)
    }

    /// Geos of a live slot, one per face bin.
    pub fn geos(&self, slot: SceneSlot) -> &[SceneGeo] {
        let entry = self.entry(slot);
        let start = entry.meta.face_geo_start as usize;
        let count = entry.meta.face_geo_count as usize;
        let arena = if slot < self.transient_base() {
            &self.geos
        } else {
            &self.transient_geos
        };
        &arena[start..start + count]
    }

    /// First persistent slot id; transient ids start here.
    pub fn transient_base(&self) -> u32 {
        self.allocator.high_water()
    }

    fn entry_unchecked(&self, slot: SceneSlot) -> &SceneEntry {
        if slot >= self.transient_base() {
            return &self.transient[(slot - self.transient_base()) as usize];
        }
        self.slots[slot as usize]
            .as_ref()
            .expect("checked by is_live")
    }

    fn entry_unchecked_mut(&mut self, slot: SceneSlot) -> &mut SceneEntry {
        let base = self.transient_base();
        if slot >= base {
            return &mut self.transient[(slot - base) as usize];
        }
        self.slots[slot as usize]
            .as_mut()
            .expect("checked by is_live")
    }

    fn build_entry(&self, rec: SceneRecord<'_>, geo_start: u32, geo_count: u32) -> SceneEntry {
        SceneEntry {
            meta: SceneMetaGpu {
                model: rec.model,
                material_data: [rec.material_id, rec.uniform_aux, self.fullbright, 0],
                bounds_min: rec.bounds.min.to_array(),
                aux: 0,
                bounds_max: rec.bounds.max.to_array(),
                face_geo_start: geo_start,
                face_geo_count: geo_count,
                layer_mask: rec.layer_mask,
                flags: rec.flags & !SCENE_FLAG_HIDDEN,
                _pad: 0,
            },
            mesh: rec.mesh,
            shader_id: rec.shader_id,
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

    /// Add a persistent slot. Its geos stay unresolved until the mesh pass
    /// resolves them. `None` (after an error log) for an invalid mesh handle.
    ///
    /// Comes before a frame's transients: a new id moves the base they are
    /// numbered from.
    pub fn insert(&mut self, rec: SceneRecord<'_>) -> Option<SceneSlot> {
        if !rec.mesh.is_valid() {
            log::error!(
                "[scene] insert refused: invalid mesh handle (entity {:#x})",
                rec.entity_id
            );
            return None;
        }
        debug_assert!(
            self.transient.is_empty(),
            "persistent inserts come before a frame's transients"
        );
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
        if slot >= self.transient_base() || !self.is_live(slot) {
            return false;
        }
        let entry = self.entry_unchecked_mut(slot);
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
        for slot in 0..self.transient_base() {
            if let Some(entry) = self.slots[slot as usize].as_mut() {
                entry.meta.material_data[2] = self.fullbright;
            }
        }
        // Transients go up whole every frame: no dirty range for them.
        for entry in &mut self.transient {
            entry.meta.material_data[2] = self.fullbright;
        }
        self.dirty_meta.mark(0, self.transient_base());
    }

    /// Remove a persistent slot. Its id and geo range are reused by later
    /// inserts. The mirror's geo rows are emptied right away (and queued for
    /// the GPU): the GPU cull walks the arena by index, so a dead range must
    /// hold no command until a later insert refills it.
    pub fn remove(&mut self, slot: SceneSlot) -> bool {
        if slot >= self.transient_base() || !self.is_live(slot) {
            return false;
        }
        let entry = self.slots[slot as usize]
            .take()
            .expect("checked by is_live");
        let (start, count) = (entry.meta.face_geo_start, entry.meta.face_geo_count);
        if count > 0 {
            for geo in &mut self.geos[start as usize..(start + count) as usize] {
                geo.gpu = SceneGeoGpu::zeroed();
            }
            self.free_geo.entry(count).or_default().push(start);
            self.dirty_geo.mark(start, count);
        }
        self.allocator.free(slot);
        self.epoch += 1;
        true
    }

    /// Drop every persistent slot (scene teardown).
    pub fn clear(&mut self) {
        self.slots.clear();
        self.geos.clear();
        self.free_geo.clear();
        self.allocator = SlotAllocator::default();
        self.transient.clear();
        self.transient_geos.clear();
        self.dirty_meta.clear();
        self.dirty_geo.clear();
        self.epoch += 1;
        self.clear_epoch += 1;
    }

    /// Forget last frame's transient slots.
    pub fn begin_frame(&mut self) {
        self.transient.clear();
        self.transient_geos.clear();
    }

    /// Add a slot that lives until the next [`Self::begin_frame`]; it draws
    /// exactly one index range (`bins` empty or one bin). `None` for an invalid
    /// mesh handle. Transients come from render-stage draws, once the cull ran:
    /// they are no cull input and leave [`Self::epoch`] alone.
    pub fn push_transient(&mut self, rec: SceneRecord<'_>) -> Option<SceneSlot> {
        if !rec.mesh.is_valid() {
            log::error!(
                "[scene] transient refused: invalid mesh handle (entity {:#x})",
                rec.entity_id
            );
            return None;
        }
        let bins = Self::bins_of(&rec);
        assert_eq!(
            bins.len(),
            1,
            "a transient slot draws exactly one index range"
        );
        let slot = self.slot_high_water();
        // Mirror rows index their own arena; `sync_gpu` writes the GPU row
        // with its index into the one `scene_geo` array.
        let geo_start = self.transient_geos.len() as u32;
        self.transient_geos
            .push(Self::geo_of(&bins[0], rec.shader_id, slot));
        self.transient.push(self.build_entry(rec, geo_start, 1));
        Some(slot)
    }

    /// Fill the geos of `slot` from the GPU `handle`. A no-op when they were
    /// already resolved with it, so callers may resolve every frame.
    pub fn resolve(&mut self, slot: SceneSlot, handle: GpuMeshHandle) {
        let persistent = slot < self.transient_base();
        let entry = self.entry_unchecked_mut(slot);
        if entry.gpu_handle == Some(handle) {
            return;
        }
        entry.gpu_handle = Some(handle);
        let start = entry.meta.face_geo_start as usize;
        let count = entry.meta.face_geo_count as usize;
        let shader_id = entry.shader_id;

        let arena = if persistent {
            &mut self.geos
        } else {
            &mut self.transient_geos
        };
        // A zero ↔ non-zero count transition adds or drops a draw: the cull's
        // slot set moved, so its epoch does too.
        let mut drawable_changed = false;
        for geo in &mut arena[start..start + count] {
            let resolved = resolve_geo(
                geo.first_index,
                geo.index_count,
                geo.face,
                shader_id,
                handle,
                slot,
            );
            drawable_changed |= (geo.gpu.index_count == 0) != (resolved.index_count == 0);
            geo.gpu = resolved;
        }
        if persistent {
            self.dirty_geo.mark(start as u32, count as u32);
            if drawable_changed {
                self.epoch += 1;
            }
        }
    }

    /// Upload dirty persistent rows and all transient rows, recreating the GPU
    /// arrays (and re-uploading the whole mirror into them) when they are full.
    pub fn sync_gpu(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let need_meta = self.slot_high_water().max(1);
        let need_geo = (self.geos.len() + self.transient_geos.len()).max(1) as u32;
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
                hiz_state: Self::create_buffer(
                    device,
                    "scene_hiz_state",
                    meta_capacity,
                    std::mem::size_of::<u32>(),
                ),
                meta_capacity,
                geo_capacity,
            });
            self.generation += 1;
            self.dirty_meta.mark(0, self.transient_base());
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
        self.dirty_meta.clear();
        self.dirty_geo.clear();

        if !self.transient.is_empty() {
            let base = self.transient_base();
            let rows = self.transient.iter().map(|entry| SceneMetaGpu {
                face_geo_start: entry.meta.face_geo_start + self.geos.len() as u32,
                ..entry.meta
            });
            Self::write_rows(queue, &gpu.meta, base, rows, &mut self.upload_scratch);
            let rows = self.transient_geos.iter().map(|geo| geo.gpu);
            Self::write_rows(
                queue,
                &gpu.geo,
                self.geos.len() as u32,
                rows,
                &mut self.upload_scratch,
            );
        }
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

    /// HiZ hysteresis state, one `u32` per slot: `1` = the slot's previous
    /// HiZ test said occluded (`gpu_scene/cull.wgsl`). Owned by the GPU cull —
    /// the CPU never writes it, zero on creation means "not occluded" — and
    /// recreated with the meta array (grow resets it: a reset slot may draw
    /// one extra frame before re-hiding).
    pub fn hiz_state_buffer(&self) -> &wgpu::Buffer {
        &self
            .gpu
            .as_ref()
            .expect("sync_gpu before binding the scene")
            .hiz_state
    }

    /// Apply `edit` to a persistent row and queue it. `None` for any other slot:
    /// transients are immutable after submission.
    fn edit_persistent<T>(
        &mut self,
        slot: SceneSlot,
        edit: impl FnOnce(&mut SceneEntry) -> T,
    ) -> Option<T> {
        if slot >= self.transient_base() || !self.is_live(slot) {
            return None;
        }
        let out = edit(self.entry_unchecked_mut(slot));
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
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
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
            bins,
        }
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

        // Transients sit above every persistent id and vanish with the frame.
        let t = scene.push_transient(record(&[])).unwrap();
        assert_eq!(t, scene.transient_base());
        assert_eq!(scene.slot_high_water(), t + 1);
        assert_eq!(scene.transient_slots(), t..t + 1);
        assert!(scene.is_live(t));
        scene.begin_frame();
        assert!(!scene.is_live(t));
        assert_eq!(scene.slot_high_water(), scene.transient_base());

        let before = scene.clear_epoch();
        scene.clear();
        assert_eq!(scene.clear_epoch(), before + 1);
        assert_eq!(scene.slot_count(), 0);
        assert_eq!(scene.live_slots().count(), 0);
        assert!(!scene.is_live(a));
    }

    #[test]
    fn transient_slots_are_immutable_and_invalid_meshes_are_refused() {
        let mut scene = GpuScene::new();
        let t = scene.push_transient(record(&[])).unwrap();
        assert!(!scene.update_aux(t, 1));
        assert!(!scene.set_hidden(t, true));
        assert!(!scene.remove(t));
        let mut bad = record(&[]);
        bad.mesh = MeshHandle::INVALID;
        assert!(scene.insert(bad).is_none());
        assert!(scene.push_transient(bad).is_none());
        assert_eq!(scene.slot_count(), 0);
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
        // A transient picks it up as well, and is never a queued persistent row.
        let transient = scene.push_transient(record(&[])).unwrap();
        assert_eq!(scene.entry(transient).meta.material_data[2], 1);
        scene.dirty_meta.clear();
        scene.set_fullbright(false);
        assert_eq!(scene.entry(transient).meta.material_data[2], 0);
        // The four persistent meta rows; the transient row is not among them.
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
        assert_eq!(scene.dirty_bytes(), (0, 2 * 32));
        scene.dirty_geo.clear();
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
        // Transient geos live in their own arena, never in `set_geo_cmd_index`.
        let t = scene.push_transient(record(&[])).unwrap();
        assert_eq!(scene.geos(t)[0].gpu.slot, t);
        assert_eq!(scene.geos(t)[0].gpu.cmd_index, 0);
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
        assert!(scene
            .geos(slot)
            .iter()
            .all(|geo| geo.gpu.batch_key == 11 && geo.gpu.first_index == 200));
        assert_eq!(scene.dirty_bytes(), (128, 3 * 32));
        // A third shader, an opaque one: the flag follows it.
        assert!(scene.update_material(slot, 6, 12, false));
        assert_eq!(scene.entry(slot).meta.flags & SCENE_FLAG_TRANSPARENT, 0);
        let transient = scene.push_transient(record(&[])).unwrap();
        assert!(!scene.update_material(transient, 6, 12, false));
    }

    #[test]
    #[should_panic(expected = "scene slot 0 is not live")]
    fn reading_a_dead_slot_panics() {
        let scene = GpuScene::new();
        let _ = scene.entry(0);
    }

    /// Regression: transient rows once stored a global `scene_geo` index while
    /// the mirror indexed `transient_geos` with it, so the last N transients
    /// overran the arena whenever N persistent geos existed.
    #[test]
    fn transient_geos_index_their_own_arena() {
        let mut scene = GpuScene::new();
        let persistent = scene.insert(record(&three_bins())).unwrap();
        // Two persistent slots: six geos ahead of the transients in the GPU array.
        let _late = scene.insert(record(&three_bins())).unwrap();
        let t0 = scene.push_transient(record(&[])).unwrap();
        let t1 = scene.push_transient(record(&[])).unwrap();

        scene.resolve(persistent, gpu_handle(200, 12));
        scene.resolve(t0, gpu_handle(500, 12));
        scene.resolve(t1, gpu_handle(700, 12));
        assert_eq!(scene.geos(t0)[0].gpu.first_index, 500);
        assert_eq!(scene.geos(t1)[0].gpu.first_index, 700);
        assert_eq!(scene.entry(t0).meta.face_geo_start, 0);
        assert_eq!(scene.entry(t1).meta.face_geo_start, 1);
        // Persistent rows are the head of the GPU array: their index is as-is.
        assert_eq!(scene.entry(persistent).meta.face_geo_start, 0);
    }

    #[test]
    #[should_panic(expected = "persistent inserts come before a frame's transients")]
    fn persistent_insert_under_live_transients_panics() {
        let mut scene = GpuScene::new();
        let _ = scene.push_transient(record(&[])).unwrap();
        let _ = scene.insert(record(&[]));
    }

    /// Transients come from render-stage draws, after the cull ran. They must
    /// not keep the visibility cache from hitting on a frame where nothing moved.
    #[test]
    fn transients_are_no_cull_input() {
        let mut scene = GpuScene::new();
        let epoch = scene.epoch();
        let transient = scene.push_transient(record(&[])).unwrap();
        assert!(scene.is_live(transient));
        assert_eq!(scene.epoch(), epoch);
        scene.begin_frame();
        assert!(!scene.is_live(transient));
        assert_eq!(scene.epoch(), epoch);
    }
}
