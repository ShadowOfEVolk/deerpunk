use std::collections::HashMap;

use deerpunk_engine_common::MeshTexture;

use crate::gpu::{texture_page_size, COOKIE_SLOTS};
use crate::texture_pool::{slot_index, DEFAULT_EMISSIVE, DEFAULT_NORMAL, DEFAULT_ORM};

const DEFAULT_SLOTS: [u32; 4] = [
    MeshTexture::WHITE.0,
    DEFAULT_EMISSIVE.0,
    DEFAULT_NORMAL.0,
    DEFAULT_ORM.0,
];
const SLOT_FLAGS: u32 = u16::MAX as u32;

/// Material GPU data array — SSBO backing storage.
const INITIAL_CAP: usize = 64;

/// GPU-side material data matching WGSL MaterialData layout.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialGpuEntry {
    pub color: [f32; 4],
    pub params: [f32; 4],
    pub albedo_idx: u32,
    pub normal_idx: u32,
    pub orm_idx: u32,
    pub emissive_idx: u32,
    pub emission: [f32; 4],
    pub sun_dir: [f32; 4],
    pub ambient: [f32; 4],
    /// Free-form custom parameters (see `material_data.wgsl` `custom0..2`).
    pub custom0: [f32; 4],
    pub custom1: [f32; 4],
    pub custom2: [f32; 4],
    /// Extra linear data maps (`_DataMap0..2`), page-local packed slots.
    /// `w` is spare.
    pub data_maps: [u32; 4],
}

// Row layout is fixed by `internal://shaders/inc/material_data.wgsl`.
const _: () = assert!(std::mem::size_of::<MaterialGpuEntry>() == 160);

/// Invalid material ID sentinel.
pub const MATERIAL_WHITE_ID: u32 = 0;

impl MaterialGpuEntry {
    fn texture_slots(&self) -> [u32; 7] {
        [
            self.albedo_idx,
            self.normal_idx,
            self.orm_idx,
            self.emissive_idx,
            self.data_maps[0],
            self.data_maps[1],
            self.data_maps[2],
        ]
    }

    fn set_texture_slots(&mut self, slots: [u32; 7]) {
        [
            self.albedo_idx,
            self.normal_idx,
            self.orm_idx,
            self.emissive_idx,
            self.data_maps[0],
            self.data_maps[1],
            self.data_maps[2],
        ] = slots;
    }
}

struct TexturePage {
    slots: Vec<u32>,
    // Global packed slot -> (local index, number of references).
    dynamic: HashMap<u32, (usize, usize)>,
    free: Vec<usize>,
    rows: usize,
}

impl TexturePage {
    fn new() -> Self {
        Self {
            slots: DEFAULT_SLOTS.to_vec(),
            dynamic: HashMap::new(),
            free: Vec::new(),
            rows: 0,
        }
    }

    fn retain(&mut self, slot: u32, changed: &mut bool) -> usize {
        let index = slot_index(slot) as usize;
        if index < DEFAULT_SLOTS.len() {
            return index;
        }
        if let Some((local, refs)) = self.dynamic.get_mut(&slot) {
            *refs += 1;
            return *local;
        }
        let local = if let Some(local) = self.free.pop() {
            self.slots[local] = slot;
            local
        } else {
            let local = self.slots.len();
            self.slots.push(slot);
            local
        };
        self.dynamic.insert(slot, (local, 1));
        *changed = true;
        local
    }

    fn release(&mut self, local: usize, changed: &mut bool) {
        if local < DEFAULT_SLOTS.len() {
            return;
        }
        let slot = self.slots[local];
        let (_, refs) = self.dynamic.get_mut(&slot).expect("live texture page slot");
        *refs -= 1;
        if *refs == 0 {
            self.dynamic.remove(&slot);
            self.slots[local] = MeshTexture::WHITE.0;
            self.free.push(local);
            *changed = true;
        }
    }
}

struct MaterialRows {
    entries: Vec<MaterialGpuEntry>,
    row_pages: Vec<Option<u32>>,
    free: Vec<u32>,
    pages: Vec<TexturePage>,
    dynamic_capacity: usize,
    pages_generation: u64,
}

impl MaterialRows {
    fn new(page_size: u32) -> Self {
        let reserved = COOKIE_SLOTS as usize + DEFAULT_SLOTS.len();
        assert!(
            page_size as usize >= reserved + 4,
            "texture page cannot fit one material"
        );
        let mut rows = Self {
            entries: Vec::with_capacity(INITIAL_CAP),
            row_pages: Vec::with_capacity(INITIAL_CAP),
            free: Vec::new(),
            pages: vec![TexturePage::new()],
            dynamic_capacity: page_size as usize - reserved,
            pages_generation: 0,
        };

        // Row 0 is the permanent default material and always uses page 0.
        rows.insert(MaterialGpuEntry {
            color: [1.0, 1.0, 1.0, 1.0],
            params: [0.0, 0.5, 0.0, 0.0],
            albedo_idx: MeshTexture::WHITE.0,
            normal_idx: DEFAULT_NORMAL.0,
            orm_idx: DEFAULT_ORM.0,
            emissive_idx: DEFAULT_EMISSIVE.0,
            emission: [0.0; 4],
            sun_dir: [0.0, 0.0, 1.0, 0.0],
            ambient: [0.0; 4],
            custom0: [0.0; 4],
            custom1: [0.0; 4],
            custom2: [0.0; 4],
            data_maps: [0; 4],
        });
        rows
    }

    fn page_occupancy(&self) -> (u32, u32, u32) {
        let pages = self.pages.len() as u32;
        let used = self
            .pages
            .iter()
            .map(|page| page.dynamic.len() as u32)
            .sum();
        (pages, used, pages * self.dynamic_capacity as u32)
    }

    fn insert(&mut self, mut entry: MaterialGpuEntry) -> u32 {
        let packed = entry.texture_slots();
        let raw = packed.map(|slot| slot & !SLOT_FLAGS);
        let mut distinct = [0; 7];
        let mut count = 0;
        for slot in raw {
            if slot_index(slot) as usize >= DEFAULT_SLOTS.len()
                && !distinct[..count].contains(&slot)
            {
                distinct[count] = slot;
                count += 1;
            }
        }

        let mut best = None;
        let mut fewest_missing = count + 1;
        for (index, page) in self.pages.iter().enumerate() {
            let room = self.dynamic_capacity - page.dynamic.len();
            let missing = distinct[..count]
                .iter()
                .filter(|slot| !page.dynamic.contains_key(*slot))
                .take(room + 1)
                .count();
            if missing <= room && missing < fewest_missing {
                best = Some(index);
                fewest_missing = missing;
                if missing == 0 {
                    break;
                }
            }
        }
        let mut changed = best.is_none();
        let page_index = best.unwrap_or_else(|| {
            let index = self.pages.len();
            self.pages.push(TexturePage::new());
            index
        });
        let page = &mut self.pages[page_index];
        page.rows += 1;

        let local = std::array::from_fn(|i| {
            let index = page.retain(raw[i], &mut changed) as u32;
            (index << u16::BITS) | (packed[i] & SLOT_FLAGS)
        });
        entry.set_texture_slots(local);
        if changed {
            self.pages_generation += 1;
        }

        if let Some(id) = self.free.pop() {
            self.entries[id as usize] = entry;
            self.row_pages[id as usize] = Some(page_index as u32);
            return id;
        }
        let id = self.entries.len() as u32;
        self.entries.push(entry);
        self.row_pages.push(Some(page_index as u32));
        id
    }

    fn release(&mut self, id: u32) {
        if id == MATERIAL_WHITE_ID {
            return;
        }
        let Some(page_id) = self.row_pages.get_mut(id as usize) else {
            return;
        };
        let page_index = page_id.take();
        debug_assert!(
            page_index.is_some(),
            "material allocator: double free of row {id}"
        );
        let Some(page_index) = page_index else {
            return;
        };

        let mut changed = false;
        let page = &mut self.pages[page_index as usize];
        for slot in self.entries[id as usize].texture_slots() {
            page.release(slot_index(slot) as usize, &mut changed);
        }
        page.rows -= 1;
        self.free.push(id);

        // Interior page IDs stay fixed while later pages still have live rows.
        while self.pages.len() > 1 && self.pages.last().is_some_and(|page| page.rows == 0) {
            self.pages.pop();
            changed = true;
        }
        if changed {
            self.pages_generation += 1;
        }
    }
}

pub struct MaterialAllocator {
    rows: MaterialRows,
    gpu_buf: wgpu::Buffer,
    dirty: bool,
    pub generation: u64,
    /// Upload accounting since construction: single-row writes, whole-table
    /// writes and buffer regrowths. Test/diagnostics only.
    pub upload_stats: UploadStats,
}

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub struct UploadStats {
    pub row_writes: u64,
    pub full_writes: u64,
    pub growths: u64,
}

impl MaterialAllocator {
    pub fn new(device: &wgpu::Device) -> Self {
        let cap = (INITIAL_CAP * std::mem::size_of::<MaterialGpuEntry>()) as u64;
        let gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("material_ssbo"),
            size: cap,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        Self {
            rows: MaterialRows::new(texture_page_size(device)),
            gpu_buf,
            dirty: true,
            generation: 0,
            upload_stats: UploadStats::default(),
        }
    }

    /// Upload a material whose texture fields contain packed global slots.
    /// Texture indices are translated only in the SSBO row. The caller
    /// deduplicates materials; a released row ([`Self::free_row`]) is reused.
    pub fn ensure_uploaded_raw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entry: &MaterialGpuEntry,
    ) -> u32 {
        let id = self.rows.insert(*entry);

        let entry_size = std::mem::size_of::<MaterialGpuEntry>() as u64;
        let needed = self.rows.entries.len() as u64 * entry_size;
        if needed > self.gpu_buf.size() {
            self.gpu_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("material_ssbo"),
                // Double on growth, but never smaller than the live table.
                size: (self.gpu_buf.size() * 2).max(needed),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.generation += 1;
            self.upload_stats.growths += 1;
            self.dirty = true;
            self.flush(queue);
        } else {
            // One coherent strategy: both fresh appends and reused rows are
            // written in place — the whole table is uploaded only on growth
            // (or once for row 0 at construction, via `dirty`).
            queue.write_buffer(
                &self.gpu_buf,
                u64::from(id) * entry_size,
                bytemuck::bytes_of(&self.rows.entries[id as usize]),
            );
            self.upload_stats.row_writes += 1;
            crate::render_profile::note_upload(entry_size);
        }
        id
    }

    /// Release a row and its page references for reuse. Row 0 (white) and
    /// unknown ids are refused; a double release is a caller bug.
    pub fn free_row(&mut self, id: u32) {
        self.rows.release(id);
    }

    /// Released rows waiting for reuse.
    pub fn free_row_count(&self) -> usize {
        self.rows.free.len()
    }

    /// Live rows (allocated minus released).
    pub fn live_len(&self) -> usize {
        self.rows.entries.len() - self.rows.free.len()
    }

    /// Texture page for a live row. Missing rows use the default page.
    pub(crate) fn page_for(&self, row: u32) -> u32 {
        self.rows
            .row_pages
            .get(row as usize)
            .copied()
            .flatten()
            .unwrap_or(0)
    }

    /// Global packed slots in page-local order, excluding the reserved tail.
    /// Unoccupied slots contain white.
    pub(crate) fn page_slots(&self) -> impl Iterator<Item = &[u32]> {
        self.rows.pages.iter().map(|page| page.slots.as_slice())
    }

    /// Allocated pages, occupied material slots, and material slot capacity.
    pub(crate) fn page_occupancy(&self) -> (u32, u32, u32) {
        self.rows.page_occupancy()
    }

    /// Changes only when the slot contents or the set of pages changes.
    pub(crate) fn pages_generation(&self) -> u64 {
        self.rows.pages_generation
    }

    pub fn flush(&mut self, queue: &wgpu::Queue) {
        if self.dirty {
            let bytes = bytemuck::cast_slice(&self.rows.entries);
            queue.write_buffer(&self.gpu_buf, 0, bytes);
            self.upload_stats.full_writes += 1;
            crate::render_profile::note_upload(bytes.len() as u64);
            self.dirty = false;
        }
    }

    pub fn gpu_buffer(&self) -> &wgpu::Buffer {
        &self.gpu_buf
    }

    pub fn len(&self) -> usize {
        self.rows.entries.len()
    }

    /// Backing SSBO size in bytes (`r_speeds` VRAM accounting).
    pub fn buffer_bytes(&self) -> u64 {
        self.gpu_buf.size()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::texture_pool::FILTER_LINEAR_BIT;

    const PAGE_SIZE: u32 = COOKIE_SLOTS + DEFAULT_SLOTS.len() as u32 + 4;

    fn material(indices: [u32; 4]) -> MaterialGpuEntry {
        let mut entry = <MaterialGpuEntry as bytemuck::Zeroable>::zeroed();
        entry.set_texture_slots([
            indices[0] << u16::BITS,
            indices[1] << u16::BITS,
            indices[2] << u16::BITS,
            indices[3] << u16::BITS,
            0,
            0,
            0,
        ]);
        entry
    }

    fn page_of(rows: &MaterialRows, row: u32) -> usize {
        rows.row_pages[row as usize].unwrap() as usize
    }

    #[test]
    fn materials_stay_whole_across_pages_and_out_of_cookie_slots() {
        let mut rows = MaterialRows::new(PAGE_SIZE);
        for i in 0..256 {
            let entry = material([4, 3 * i + 5, 3 * i + 6, u16::MAX as u32 - i]);
            let id = rows.insert(entry);
            let slots = &rows.pages[page_of(&rows, id)].slots;
            assert_eq!(&slots[..DEFAULT_SLOTS.len()], &DEFAULT_SLOTS);
            assert_eq!(slots.len() as u32, PAGE_SIZE - COOKIE_SLOTS);
            assert_eq!(
                rows.entries[id as usize]
                    .texture_slots()
                    .map(|local| slots[slot_index(local) as usize]),
                entry.texture_slots()
            );
        }
        assert_eq!(rows.pages.len(), 256);
    }

    #[test]
    fn flags_do_not_duplicate_slots_or_invalidate_pages() {
        let mut rows = MaterialRows::new(PAGE_SIZE);
        let entry = material([4, 4, 4, 4]);
        let first = rows.insert(entry);
        let generation = rows.pages_generation;
        let mut filtered = entry;
        filtered.albedo_idx |= FILTER_LINEAR_BIT | 1;
        filtered.emissive_idx |= FILTER_LINEAR_BIT;
        let second = rows.insert(filtered);
        let page = &rows.pages[page_of(&rows, second)];
        assert_eq!(&page.slots[DEFAULT_SLOTS.len()..], &[entry.albedo_idx]);
        let remapped = rows.entries[second as usize].texture_slots();
        for (local, global) in remapped.into_iter().zip(filtered.texture_slots()) {
            assert_eq!(local & SLOT_FLAGS, global & SLOT_FLAGS);
            assert_eq!(page.slots[slot_index(local) as usize], global & !SLOT_FLAGS);
        }
        rows.release(first);
        assert_eq!(rows.pages_generation, generation);
        rows.release(second);
        assert_ne!(rows.pages_generation, generation);
    }

    #[test]
    fn reuses_rows_and_holes_without_moving_later_pages() {
        let mut rows = MaterialRows::new(PAGE_SIZE);
        assert_eq!(rows.page_occupancy(), (1, 0, 4));
        let first = rows.insert(material([4, 5, 6, 7]));
        let middle = rows.insert(material([8, 9, 10, 11]));
        let last = rows.insert(material([12, 13, 14, 15]));
        assert_eq!(page_of(&rows, middle), 1);
        assert_eq!(page_of(&rows, last), 2);
        assert_eq!(rows.page_occupancy(), (3, 12, 12));

        rows.release(middle);
        assert_eq!(rows.page_occupancy(), (3, 8, 12));
        assert_eq!(page_of(&rows, last), 2);
        assert!(rows.pages[1].slots[DEFAULT_SLOTS.len()..]
            .iter()
            .all(|&slot| slot == MeshTexture::WHITE.0));

        let entry = material([16, 17, 18, 19]);
        let reused = rows.insert(entry);
        assert_eq!(rows.page_occupancy(), (3, 12, 12));
        assert_eq!(reused, middle);
        assert_eq!(page_of(&rows, reused), 1);
        assert_eq!(
            rows.entries[reused as usize]
                .texture_slots()
                .map(|local| rows.pages[1].slots[slot_index(local) as usize]),
            entry.texture_slots()
        );

        rows.release(reused);
        rows.release(last);
        assert_eq!(rows.page_occupancy(), (1, 4, 4));
        assert_eq!(page_of(&rows, first), 0);

        let shared = rows.insert(material([5, 0, 2, 1]));
        let local = slot_index(rows.entries[shared as usize].albedo_idx) as usize;
        rows.release(first);
        assert_eq!(rows.insert(material([5, 20, 21, 22])), first);
        assert_eq!(page_of(&rows, first), 0);
        assert_eq!(rows.pages[0].slots[local], 5 << u16::BITS);
    }

    /// `_DataMap0..2` slots are page-packed, remapped with their filter flag,
    /// refcounted and freed like the four convenience slots.
    #[test]
    fn data_map_slots_page_pack_and_release() {
        let mut rows = MaterialRows::new(PAGE_SIZE);
        let mut entry = material([4, 0, 0, 0]);
        entry.data_maps = [
            30 << u16::BITS,
            31 << u16::BITS,
            32 << u16::BITS | FILTER_LINEAR_BIT,
            0,
        ];
        let id = rows.insert(entry);
        let page_id = page_of(&rows, id);
        let stored = rows.entries[id as usize];
        assert_eq!(
            &rows.pages[page_id].slots[DEFAULT_SLOTS.len() + 1..DEFAULT_SLOTS.len() + 4],
            &[30 << u16::BITS, 31 << u16::BITS, 32 << u16::BITS],
            "data map slots land in the page in order"
        );
        assert_ne!(stored.data_maps[2] & SLOT_FLAGS, 0, "filter flag survives");
        assert_eq!(
            rows.pages[page_id].slots[slot_index(stored.data_maps[2]) as usize],
            32 << u16::BITS
        );
        assert_eq!(
            rows.pages[page_id].dynamic.len(),
            4,
            "albedo and three distinct data maps"
        );

        // Releasing the row frees the data map slots for reuse.
        rows.release(id);
        assert!(rows.pages[page_id].dynamic.is_empty());
        assert!(rows.pages[page_id].slots[DEFAULT_SLOTS.len()..]
            .iter()
            .all(|&slot| slot == MeshTexture::WHITE.0));
    }
}
