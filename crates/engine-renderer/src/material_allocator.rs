use deerpunk_engine_common::MeshTexture;

use crate::texture_pool::{DEFAULT_EMISSIVE, DEFAULT_NORMAL, DEFAULT_ORM};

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
}

// Row layout is fixed by `internal://shaders/inc/material_data.wgsl`: six
// scalar words between `params` and `emission` keep the row a whole number of
// 16-byte WGSL uniforms; `custom0..2` extend the row without changing any
// field position before them.
const _: () = assert!(std::mem::size_of::<MaterialGpuEntry>() == 144);

/// Invalid material ID sentinel.
pub const MATERIAL_WHITE_ID: u32 = 0;

pub struct MaterialAllocator {
    entries: Vec<MaterialGpuEntry>,
    gpu_buf: wgpu::Buffer,
    dirty: bool,
    pub generation: u64,
    /// Released row ids ([`Self::free_row`]) reused by the next upload.
    /// Row 0 (the white default) is never in this list.
    free: Vec<u32>,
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

        let mut allocator = Self {
            entries: Vec::with_capacity(INITIAL_CAP),
            gpu_buf,
            dirty: false,
            generation: 0,
            free: Vec::new(),
        };

        // Index 0 = white/default material (material_id 0 always valid). The
        // texture slots point at the pool's fixed defaults for their property
        // (white sRGB albedo, flat normal, white ORM, white emissive).
        let default = MaterialGpuEntry {
            color: [1.0, 1.0, 1.0, 1.0],
            params: [0.0, 0.5, 0.0, 0.0],
            albedo_idx: MeshTexture::WHITE.0,
            normal_idx: DEFAULT_NORMAL.0,
            orm_idx: DEFAULT_ORM.0,
            emissive_idx: DEFAULT_EMISSIVE.0,
            emission: [0.0, 0.0, 0.0, 0.0],
            sun_dir: [0.0, 0.0, 1.0, 0.0],
            ambient: [0.0, 0.0, 0.0, 0.0],
            custom0: [0.0; 4],
            custom1: [0.0; 4],
            custom2: [0.0; 4],
        };
        allocator.entries.push(default);
        allocator.dirty = true;

        allocator
    }

    /// Upload a raw GPU entry (used by MaterialStore).
    /// No dedup — caller is responsible for dedup. A released row
    /// ([`Self::free_row`]) is reused in place.
    pub fn ensure_uploaded_raw(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entry: &MaterialGpuEntry,
    ) -> u32 {
        if let Some(id) = self.free.pop() {
            self.entries[id as usize] = *entry;
            self.dirty = true;
            return id;
        }
        self.upload_append(device, queue, entry)
    }

    /// Release a row for reuse. Row 0 (white) and unknown ids are refused;
    /// a double release is a caller bug (`debug_assert`).
    pub fn free_row(&mut self, id: u32) {
        if id == MATERIAL_WHITE_ID || id as usize >= self.entries.len() {
            return;
        }
        debug_assert!(
            !self.free.contains(&id),
            "material allocator: double free of row {id}"
        );
        if self.free.contains(&id) {
            return;
        }
        self.free.push(id);
    }

    /// Released rows waiting for reuse.
    pub fn free_row_count(&self) -> usize {
        self.free.len()
    }

    /// Live rows (allocated minus released).
    pub fn live_len(&self) -> usize {
        self.entries.len() - self.free.len()
    }

    /// Append-only path of [`Self::ensure_uploaded_raw`] (grows the buffer,
    /// pushes a new row).
    fn upload_append(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        entry: &MaterialGpuEntry,
    ) -> u32 {
        let id = self.entries.len() as u32;
        self.upload_entry(device, queue, id, *entry)
    }

    /// Internal: grow buffer if needed, push entry, write to GPU.
    fn upload_entry(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        id: u32,
        entry: MaterialGpuEntry,
    ) -> u32 {
        // Grow buffer if needed.
        let needed = self.entries.len() + 1;
        let cap = self.gpu_buf.size() as usize / std::mem::size_of::<MaterialGpuEntry>();
        if needed > cap {
            let new_cap = (cap * 2).max(needed);
            let new_size = (new_cap * std::mem::size_of::<MaterialGpuEntry>()) as u64;
            let new_buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("material_ssbo"),
                size: new_size,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            // Copy old data.
            let _old_size = self.entries.len() * std::mem::size_of::<MaterialGpuEntry>();
            queue.write_buffer(&new_buf, 0, bytemuck::cast_slice(&self.entries));
            crate::render_profile::note_upload(
                (self.entries.len() * std::mem::size_of::<MaterialGpuEntry>()) as u64,
            );
            self.gpu_buf = new_buf;
            self.generation += 1;
        }

        self.entries.push(entry);
        self.dirty = true;

        // Write just the new entry.
        let offset = (id as usize * std::mem::size_of::<MaterialGpuEntry>()) as u64;
        queue.write_buffer(&self.gpu_buf, offset, bytemuck::cast_slice(&[entry]));
        crate::render_profile::note_upload(std::mem::size_of::<MaterialGpuEntry>() as u64);

        id
    }

    pub fn flush(&mut self, queue: &wgpu::Queue) {
        if self.dirty {
            queue.write_buffer(&self.gpu_buf, 0, bytemuck::cast_slice(&self.entries));
            crate::render_profile::note_upload(
                (self.entries.len() * std::mem::size_of::<MaterialGpuEntry>()) as u64,
            );
            self.dirty = false;
        }
    }

    pub fn gpu_buffer(&self) -> &wgpu::Buffer {
        &self.gpu_buf
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Backing SSBO size in bytes (`r_speeds` VRAM accounting).
    pub fn buffer_bytes(&self) -> u64 {
        self.gpu_buf.size()
    }
}
