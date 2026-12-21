//! Renderer-wide pool of independent `texture_2d` resources.
//!
//! [`MeshTexture`] packs the global pool index in its high 16 bits. Materials
//! translate these handles to page-local shader indices when writing GPU rows;
//! GPU binding limits do not constrain the pool.
//!
//! The pool is format-agnostic: a texture is `(gpu format, size, pixels)` and
//! its format travels with it, declared by whoever uploads it. sRGB colour
//! ([`COLOR_TEX_FORMAT`]), linear data ([`DATA_TEX_FORMAT`]) and
//! block-compressed textures coexist in one pool — wgpu allows mixed-format
//! float-filterable views in one binding array and the hardware decodes sRGB
//! per view, so no shader-side decode is needed. Texture semantics (which
//! material property is albedo, normal or ORM) stay in the material store.
//!
//! Slot lifetimes: a slot stays valid for the renderer's lifetime unless its
//! owner releases it ([`TexturePool::release`]); a released slot is reused by
//! the next upload. Materials own their slots only while their refcount is
//! alive ([`crate::material_store::MaterialStore`]), so a freed slot is never
//! referenced by a live material.
//!
//! Mip chains: RGBA8 uploads generate the full chain unless the payload
//! ([`deerpunk_engine_common::texture_image::RgbaImage::max_mips`])
//! declares a cap — for textures whose shaders sample at an explicit LOD
//! (the BSP lightmap atlas), where unsampled levels are pure VRAM.

use std::collections::HashMap;

use deerpunk_engine_common::texture_image::{CompressedFormat, CompressedImage};
use deerpunk_engine_common::MeshTexture;

/// Uncompressed colour format of the pool: sRGB storage, decoded by the
/// sampler (albedo, emissive and any other colour map).
pub const COLOR_TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;
/// Uncompressed data format of the pool: linear storage, the sampler returns
/// the stored bytes (normal, ORM and any other data map).
pub const DATA_TEX_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

/// Linear HDR storage shared by camera rendering and material camera outputs.
pub(crate) const CAMERA_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const MAX_CAMERA_TEXTURE_DIMENSION: u32 = 2048;

/// Texture-index bits of a slot. The top 16 bits name the pool entry; bit 15
/// of the low half is the filter flag ([`FILTER_LINEAR_BIT`]) and bits
/// 0..14 are unused (always 0 in a pool-issued slot).
const INDEX_BITS: u32 = 16;
const LOW_BITS_MASK: u32 = (1 << INDEX_BITS) - 1;
const MAX_POOL_ENTRIES: u32 = 1 << INDEX_BITS;

/// Bit 15 of a material's texture slot: sampled with the filtered sampler
/// (trilinear, anisotropic) instead of the nearest one. Set per material by
/// the shader's `#@shader filter=linear`; the index stays readable.
pub const FILTER_LINEAR_BIT: u32 = 1 << (INDEX_BITS - 1);

/// Number of fixed default textures created at pool init, at indices 0..4.
const DEFAULT_ENTRY_COUNT: u32 = 4;

/// Fixed default slots created at pool init: white sRGB colour (albedo,
/// emissive) and 1×1 linear data (flat normal, white ORM).
/// [`MeshTexture::WHITE`] is the albedo default; which unspecified material
/// property resolves to which slot is material-schema knowledge
/// ([`crate::material_store`]).
pub const DEFAULT_ALBEDO: MeshTexture = MeshTexture(0 << INDEX_BITS);
pub const DEFAULT_EMISSIVE: MeshTexture = MeshTexture(1 << INDEX_BITS);
pub const DEFAULT_NORMAL: MeshTexture = MeshTexture(2 << INDEX_BITS);
pub const DEFAULT_ORM: MeshTexture = MeshTexture(3 << INDEX_BITS);

/// Whether a raw (filter-flag-stripped) slot is one of the fixed default
/// slots: never released, never rewritten, never refcounted. Indices 0..4
/// are created by [`TexturePool::new`] and can never be anything else
/// (uploads append or reuse released slots only).
pub fn is_default_slot(raw: u32) -> bool {
    raw & LOW_BITS_MASK == 0 && raw >> INDEX_BITS < DEFAULT_ENTRY_COUNT
}

/// Global pool index of a slot, ignoring its filter flag.
#[inline]
pub fn slot_index(slot: u32) -> u32 {
    slot >> INDEX_BITS
}

fn pack_slot(index: u32) -> MeshTexture {
    MeshTexture(index << INDEX_BITS)
}

/// Mark a material's texture slot as linearly filtered.
pub fn with_linear_filter(slot: MeshTexture) -> MeshTexture {
    MeshTexture(slot.0 | FILTER_LINEAR_BIT)
}

/// Why a texture could not be uploaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TexturePoolError {
    /// All 65,536 global slots are in use, including the fixed defaults.
    PoolFull { width: u32, height: u32 },
    /// A compressed payload's mip chain is not the full chain down to 1×1.
    LevelCount {
        width: u32,
        height: u32,
        expected: u32,
        got: u32,
    },
    /// A compressed mip level is not the exact 4×4-block footprint of its
    /// size (`ceil(level_w / 4) * ceil(level_h / 4) * 16` bytes).
    LevelSize {
        level: u32,
        expected: usize,
        got: usize,
    },
    /// The adapter does not decode this compression family (e.g. an ASTC
    /// asset on a BC-only desktop GPU); the texture degrades to white.
    UnsupportedFormat { format: CompressedFormat },
    /// Compressed dimensions must be whole 4×4 blocks (wgpu copies address
    /// whole blocks only); resize the source texture.
    BlockAlignment { width: u32, height: u32 },
    /// The slot is not an uploaded texture (default, camera output, unknown,
    /// or already released): there is nothing to rewrite.
    UnknownSlot { slot: u32 },
    /// The slot stores block-compressed data; in-place RGBA rewrites are not
    /// supported for it.
    CompressedSlot { slot: u32 },
}

impl std::fmt::Display for TexturePoolError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::PoolFull { width, height } => write!(
                f,
                "{width}x{height}: all {MAX_POOL_ENTRIES} texture slots are in use"
            ),
            Self::LevelCount {
                width,
                height,
                expected,
                got,
            } => write!(
                f,
                "{width}x{height}: mip chain needs {expected} levels, got {got}"
            ),
            Self::LevelSize {
                level,
                expected,
                got,
            } => write!(
                f,
                "mip level {level} holds {got} bytes, expected {expected} (4×4 blocks)"
            ),
            Self::UnsupportedFormat { format } => {
                write!(f, "adapter does not decode {format:?} blocks")
            }
            Self::BlockAlignment { width, height } => write!(
                f,
                "{width}x{height} is not a multiple of the 4×4 block size; resize the texture"
            ),
            Self::UnknownSlot { slot } => {
                write!(f, "slot {slot:#x} is not an uploaded texture")
            }
            Self::CompressedSlot { slot } => write!(
                f,
                "slot {slot:#x} stores block-compressed data; in-place RGBA updates are not supported"
            ),
        }
    }
}

/// One pooled texture: an independent D2 texture with its own mip chain and
/// the view bound into the texture set.
struct TextureEntry {
    /// `None` for uncompressed textures (including camera targets); `Some`
    /// for the block-compressed family.
    compressed: Option<CompressedFormat>,
    /// wgpu format of the texture.
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    /// Mip levels the texture carries. Less than the full chain when the
    /// upload declared a payload mip cap ([`TexturePool::upload`]).
    mips: u32,
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    released: bool,
}

impl TextureEntry {
    fn bytes(&self) -> u64 {
        if self.format == CAMERA_TEXTURE_FORMAT {
            u64::from(self.width) * u64::from(self.height) * 8
        } else {
            chain_bytes(self.compressed, self.width, self.height, self.mips)
        }
    }
}

/// One row of `memreport`'s per-texture VRAM table: a pooled allocation
/// (including released uploads still reserved for reuse), or a renderer-owned
/// texture outside the pool.
pub struct TextureInfoRow {
    /// Pool slot index; `None` for renderer-owned textures outside the pool.
    pub slot: Option<u32>,
    /// Released slot awaiting reuse: no live material references it, but its
    /// bytes still count toward [`TexturePool::allocated_bytes`].
    pub released: bool,
    /// Short tag for textures without a resource URI (e.g. `sprite atlas`).
    pub tag: Option<&'static str>,
    /// Debug name of the texture's wgpu format (e.g. `Rgba8UnormSrgb`).
    pub format: String,
    pub width: u32,
    pub height: u32,
    /// Mip levels the texture carries on the GPU.
    pub mips: u32,
    /// Full mip chain in this texture's storage (RGBA texels or compressed
    /// blocks) — the same math as [`TexturePool::allocated_bytes`].
    pub bytes: u64,
}

/// Every texture of the renderer: one flat set of independent `texture_2d`s.
///
/// Uncompressed (RGBA8) and block-compressed textures coexist in one pool:
/// the compressed texture's colour space is declared at upload, so ASTC/BC7
/// colour blocks are stored in the sRGB variants of their family (decoded by
/// the sampler, like sRGB colour textures) while data blocks keep the linear
/// variants.
pub struct TexturePool {
    label: &'static str,
    /// Textures by global slot index. Released camera allocations drop their
    /// backing texture; ordinary uploads retain their backing until reuse.
    entries: Vec<Option<TextureEntry>>,
    /// Released slot indices, reused by the next upload (any size or format
    /// — entries are independent textures and are retargeted on reuse).
    free: Vec<u32>,
    /// Pool indices minted as camera outputs and their last submitted revision.
    camera_revisions: HashMap<u32, Option<u32>>,
    /// Bumped when an available view changes or a slot becomes unavailable.
    generation: u64,
}

impl TexturePool {
    /// Pool with the fixed default slots ([`DEFAULT_ALBEDO`],
    /// [`DEFAULT_EMISSIVE`], [`DEFAULT_NORMAL`], [`DEFAULT_ORM`]): white sRGB
    /// colour (albedo, emissive) and 1×1 linear data (flat normal, white
    /// ORM), at indices 0..4.
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, label: &'static str) -> Self {
        let mut pool = Self {
            label,
            entries: Vec::new(),
            free: Vec::new(),
            camera_revisions: HashMap::new(),
            generation: 0,
        };
        // The four default slots in index order — the packing below is the
        // pool's contract with the material store.
        let slot = pool
            .upload(device, queue, COLOR_TEX_FORMAT, 1, 1, &[255; 4], None)
            .expect("default textures cannot exhaust the pool");
        debug_assert_eq!(slot, DEFAULT_ALBEDO);
        let slot = pool
            .upload(device, queue, COLOR_TEX_FORMAT, 1, 1, &[255; 4], None)
            .expect("default textures cannot exhaust the pool");
        debug_assert_eq!(slot, DEFAULT_EMISSIVE);
        let slot = pool
            .upload(
                device,
                queue,
                DATA_TEX_FORMAT,
                1,
                1,
                &[128, 128, 255, 255],
                None,
            )
            .expect("default textures cannot exhaust the pool");
        debug_assert_eq!(slot, DEFAULT_NORMAL);
        let slot = pool
            .upload(device, queue, DATA_TEX_FORMAT, 1, 1, &[255; 4], None)
            .expect("default textures cannot exhaust the pool");
        debug_assert_eq!(slot, DEFAULT_ORM);
        pool
    }

    pub(crate) fn alloc_camera_texture(
        &mut self,
        device: &wgpu::Device,
        width: u32,
        height: u32,
    ) -> Option<MeshTexture> {
        let limit = MAX_CAMERA_TEXTURE_DIMENSION.min(device.limits().max_texture_dimension_2d);
        if !(1..=limit).contains(&width) || !(1..=limit).contains(&height) {
            log::warn!(target: "renderer", "camera texture {width}x{height} is outside 1..={limit}");
            return None;
        }
        // Do not mint the same camera slot twice. A late snapshot for a freed
        // target must not alias a new target, even when their sizes match.
        let index = self.entries.len() as u32;
        if index >= MAX_POOL_ENTRIES {
            log::warn!(target: "renderer", "no new texture slot for camera texture {width}x{height}");
            return None;
        }

        let scope = device.push_error_scope(wgpu::ErrorFilter::OutOfMemory);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("material camera texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: CAMERA_TEXTURE_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        if let Some(err) = pollster::block_on(scope.pop()) {
            log::warn!(target: "renderer", "camera texture {width}x{height} allocation failed: {err}");
            return None;
        }
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.entries.push(Some(TextureEntry {
            compressed: None,
            format: CAMERA_TEXTURE_FORMAT,
            width,
            height,
            mips: 1,
            texture,
            view,
            released: false,
        }));
        self.camera_revisions.insert(index, None);
        self.generation += 1;
        Some(pack_slot(index))
    }

    pub(crate) fn camera_texture_to_update(
        &self,
        slot: u32,
        width: u32,
        height: u32,
        revision: u32,
    ) -> Option<&wgpu::Texture> {
        if slot & LOW_BITS_MASK != 0 {
            return None;
        }
        let index = slot_index(slot);
        if *self.camera_revisions.get(&index)? == Some(revision) {
            return None;
        }
        let entry = self.entries[index as usize].as_ref()?;
        (entry.width == width && entry.height == height).then_some(&entry.texture)
    }

    pub(crate) fn set_camera_revision(&mut self, slot: u32, revision: u32) {
        if let Some(last_revision) = self.camera_revisions.get_mut(&slot_index(slot)) {
            *last_revision = Some(revision);
        }
    }

    pub(crate) fn has_camera_textures(&self) -> bool {
        !self.camera_revisions.is_empty()
    }

    pub(crate) fn flush_camera_textures(&mut self) {
        for (index, _) in self.camera_revisions.drain() {
            self.entries[index as usize] = None;
            self.free.push(index);
            self.generation += 1;
        }
    }

    /// Add `pixels` (RGBA8, `width * height * 4` bytes) as a new pool
    /// texture. The format is the texture's own property (one of
    /// [`COLOR_TEX_FORMAT`] / [`DATA_TEX_FORMAT`]): it decides how the
    /// sampler reads the bytes back. The mip chain is generated on the CPU.
    ///
    /// `max_mips` caps the chain the texture carries (base level included,
    /// always ≥ 1) — for payloads whose consumer samples at an explicit LOD,
    /// where the never-selected tail of a full chain is pure VRAM. `None`
    /// keeps the historical full chain. A later
    /// [`TexturePool::rewrite_rgba`] of the slot rebuilds the full chain
    /// again (rewrites have no payload descriptor).
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        pixels: &[u8],
        max_mips: Option<u32>,
    ) -> Result<MeshTexture, TexturePoolError> {
        assert!(
            width > 0 && height > 0,
            "{}: texture size {width}x{height} is empty",
            self.label
        );
        assert_eq!(
            pixels.len(),
            (width as usize) * (height as usize) * 4,
            "{}: {width}x{height} texture needs {} bytes, got {}",
            self.label,
            (width as usize) * (height as usize) * 4,
            pixels.len()
        );
        assert!(
            matches!(
                format,
                wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb
            ),
            "{}: unsupported pool format {format:?} (uncompressed textures are RGBA8)",
            self.label
        );
        let mips = mip_level_count(None, width, height).min(max_mips.unwrap_or(u32::MAX));
        let index = self.acquire_slot(device, None, format, width, height, mips)?;
        let texture = &self.entries[index as usize].as_ref().unwrap().texture;
        let chain = crate::renderer::build_rgba_mipmap_chain(pixels, width, height, mips);
        for (mip_level, (w, h, data)) in chain.into_iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * w),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            crate::render_profile::note_upload(data.len() as u64);
        }
        Ok(pack_slot(index))
    }

    /// Add a pre-baked block-compressed mip chain (`levels`, level 0 first)
    /// as a new pool texture. `srgb` is the texture's colour space, declared
    /// by the uploader: colour blocks go into the sRGB variant of the family
    /// (the sampler decodes them) and data blocks into the linear variant.
    /// The chain is validated against the dimensions here — a wrong payload
    /// is a typed error, not a wgpu validation panic.
    pub fn upload_compressed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: CompressedFormat,
        srgb: bool,
        width: u32,
        height: u32,
        levels: &[Vec<u8>],
    ) -> Result<MeshTexture, TexturePoolError> {
        assert!(
            width > 0 && height > 0,
            "{}: texture size {width}x{height} is empty",
            self.label
        );
        validate_compressed_levels(format, width, height, levels)?;
        // A scene prepared for another GPU family (ASTC vs BC7) must degrade
        // to the white slot with a logged error, not hit a wgpu panic.
        if !device
            .features()
            .contains(Self::compression_feature(format))
        {
            return Err(TexturePoolError::UnsupportedFormat { format });
        }
        let pool_format = compressed_pool_format(format, srgb);
        let index = self.acquire_slot(
            device,
            Some(format),
            pool_format,
            width,
            height,
            compressed_mip_levels(width, height),
        )?;
        let texture = &self.entries[index as usize].as_ref().unwrap().texture;
        // Only the block-aligned prefix of the chain is writable (see
        // `compressed_mip_levels`); the file keeps the full chain.
        let uploadable = compressed_mip_levels(width, height) as usize;
        for (mip_level, data) in levels.iter().take(uploadable).enumerate() {
            let level_width = (width >> mip_level).max(1);
            let level_height = (height >> mip_level).max(1);
            let blocks_x = (level_width / CompressedFormat::BLOCK_TEXELS) as usize;
            let blocks_y = (level_height / CompressedFormat::BLOCK_TEXELS) as usize;
            // KTX2 levels are tightly packed. wgpu takes a single block row
            // without a pitch; more rows need a 256-byte multiple pitch — the
            // tight one when it already is aligned, otherwise a padded copy.
            let tight_pitch = blocks_x * format.block_bytes();
            let mut padded = Vec::new();
            let (bytes, bytes_per_row) = if blocks_y == 1 {
                (data.as_slice(), None)
            } else if tight_pitch.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize) {
                (data.as_slice(), Some(tight_pitch as u32))
            } else {
                let pitch =
                    tight_pitch.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
                padded.resize(pitch * blocks_y, 0);
                for (row, src) in data.chunks_exact(tight_pitch).enumerate() {
                    padded[row * pitch..row * pitch + tight_pitch].copy_from_slice(src);
                }
                (padded.as_slice(), Some(pitch as u32))
            };
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row,
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: level_width,
                    height: level_height,
                    depth_or_array_layers: 1,
                },
            );
            crate::render_profile::note_upload(bytes.len() as u64);
        }
        Ok(pack_slot(index))
    }

    /// Pool slots, including defaults and released slots awaiting reuse.
    pub fn texture_count(&self) -> usize {
        self.entries.len()
    }

    /// Released slots waiting for reuse.
    pub fn free_count(&self) -> usize {
        self.free.len()
    }

    /// Bytes reserved by the textures (every mip level, compressed textures
    /// in their block footprint).
    pub fn allocated_bytes(&self) -> u64 {
        self.entries
            .iter()
            .flatten()
            .map(TextureEntry::bytes)
            .sum()
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Every allocated pool texture as a [`TextureInfoRow`], in slot order.
    pub fn info_rows(&self) -> Vec<TextureInfoRow> {
        self.entries
            .iter()
            .enumerate()
            .filter_map(|(index, entry)| entry.as_ref().map(|entry| (index, entry)))
            .map(|(index, entry)| TextureInfoRow {
                slot: Some(index as u32),
                released: entry.released,
                tag: (entry.format == CAMERA_TEXTURE_FORMAT).then_some("material camera"),
                format: format!("{:?}", entry.texture.format()),
                width: entry.texture.width(),
                height: entry.texture.height(),
                mips: entry.texture.mip_level_count(),
                bytes: entry.bytes(),
            })
            .collect()
    }

    /// View for a global slot. `None` for invalid, unknown or released slots.
    pub fn texture_view(&self, slot: u32) -> Option<&wgpu::TextureView> {
        let raw = slot & !FILTER_LINEAR_BIT;
        if raw & LOW_BITS_MASK != 0 {
            return None;
        }
        let entry = self.entries.get(slot_index(raw) as usize)?.as_ref()?;
        (!entry.released).then_some(&entry.view)
    }

    /// Release a slot for reuse once no live owner references it. Returns
    /// `false` for default, invalid, unknown or already-released slots.
    pub fn release(&mut self, slot: MeshTexture) -> bool {
        let raw = slot.0 & !FILTER_LINEAR_BIT;
        // Pool-issued slots carry nothing in the low bits; anything else was
        // never minted here (defaults included) and is refused.
        if raw & LOW_BITS_MASK != 0 || is_default_slot(raw) {
            return false;
        }
        let index = slot_index(raw);
        let Some(cell) = self.entries.get_mut(index as usize) else {
            return false;
        };
        let Some(entry) = cell.as_mut() else {
            return false;
        };
        if entry.released {
            return false;
        }
        if self.camera_revisions.remove(&index).is_some() {
            *cell = None;
        } else {
            entry.released = true;
        }
        self.free.push(index);
        self.generation += 1;
        true
    }

    /// Overwrite an uploaded slot's pixels in place: same slot, full mip
    /// chain regenerated on the CPU. The slot keeps its identity — materials
    /// keep sampling the same texture with the same filter flag, only the
    /// bytes change. A size change retargets the slot's texture (new mip
    /// chain depth; the generation bumps so bind groups holding the old view
    /// rebuild). RGBA8 slots only; compressed payloads have no CPU-side
    /// decode to rebuild the chain from.
    pub fn rewrite_rgba(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: MeshTexture,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<(), TexturePoolError> {
        let raw = slot.0 & !FILTER_LINEAR_BIT;
        if raw & LOW_BITS_MASK != 0 || is_default_slot(raw) {
            return Err(TexturePoolError::UnknownSlot { slot: raw });
        }
        let index = slot_index(raw);
        let Some(entry) = self.entries.get(index as usize).and_then(Option::as_ref) else {
            return Err(TexturePoolError::UnknownSlot { slot: raw });
        };
        if entry.released || self.camera_revisions.contains_key(&index) {
            return Err(TexturePoolError::UnknownSlot { slot: raw });
        }
        if entry.compressed.is_some() {
            return Err(TexturePoolError::CompressedSlot { slot: raw });
        }
        assert_eq!(
            pixels.len(),
            (width as usize) * (height as usize) * 4,
            "{}: {width}x{height} rewrite needs {} bytes, got {}",
            self.label,
            (width as usize) * (height as usize) * 4,
            pixels.len()
        );
        let format = entry.format;
        // Rewrites have no payload descriptor: the slot comes back with the
        // full chain (an upload-declared mip cap does not survive a rewrite).
        let mips = mip_level_count(None, width, height);
        self.retarget(device, index, None, format, width, height, mips);
        let texture = &self.entries[index as usize].as_ref().unwrap().texture;
        let chain = crate::renderer::build_rgba_mipmap_chain(pixels, width, height, mips);
        for (mip_level, (w, h, data)) in chain.into_iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * w),
                    rows_per_image: Some(h),
                },
                wgpu::Extent3d {
                    width: w,
                    height: h,
                    depth_or_array_layers: 1,
                },
            );
            crate::render_profile::note_upload(data.len() as u64);
        }
        Ok(())
    }

    /// Overwrite a compressed slot's blocks in place: re-compressed RGBA in,
    /// same slot and compressed family, full mip chain regenerated from
    /// `pixels` on the CPU. The slot keeps its identity; a size change
    /// retargets the slot's texture (generation bumps, bind groups rebuild).
    /// Fails for slots that are not live compressed textures.
    pub fn rewrite_compressed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        slot: MeshTexture,
        format: CompressedFormat,
        srgb: bool,
        width: u32,
        height: u32,
        levels: &[Vec<u8>],
    ) -> Result<(), TexturePoolError> {
        validate_compressed_levels(format, width, height, levels)?;
        if !device
            .features()
            .contains(Self::compression_feature(format))
        {
            return Err(TexturePoolError::UnsupportedFormat { format });
        }
        let raw = slot.0 & !FILTER_LINEAR_BIT;
        if raw & LOW_BITS_MASK != 0 || is_default_slot(raw) {
            return Err(TexturePoolError::UnknownSlot { slot: raw });
        }
        let index = slot_index(raw);
        if self.camera_revisions.contains_key(&index)
            || self
                .entries
                .get(index as usize)
                .and_then(Option::as_ref)
                .is_none_or(|entry| entry.released)
        {
            return Err(TexturePoolError::UnknownSlot { slot: raw });
        }
        let pool_format = compressed_pool_format(format, srgb);
        self.retarget(
            device,
            index,
            Some(format),
            pool_format,
            width,
            height,
            compressed_mip_levels(width, height),
        );
        let texture = &self.entries[index as usize].as_ref().unwrap().texture;
        let uploadable = compressed_mip_levels(width, height) as usize;
        for (mip_level, data) in levels.iter().take(uploadable).enumerate() {
            let level_width = (width >> mip_level).max(1);
            let level_height = (height >> mip_level).max(1);
            let blocks_x = (level_width / CompressedFormat::BLOCK_TEXELS) as usize;
            let blocks_y = (level_height / CompressedFormat::BLOCK_TEXELS) as usize;
            let tight_pitch = blocks_x * format.block_bytes();
            let mut padded = Vec::new();
            let (bytes, bytes_per_row) = if blocks_y == 1 {
                (data.as_slice(), None)
            } else if tight_pitch.is_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize) {
                (data.as_slice(), Some(tight_pitch as u32))
            } else {
                let pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize;
                padded.resize(pitch * blocks_y, 0);
                for (row, src) in data.chunks_exact(tight_pitch).enumerate() {
                    padded[row * pitch..row * pitch + tight_pitch].copy_from_slice(src);
                }
                (padded.as_slice(), Some(pitch as u32))
            };
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                bytes,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row,
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: level_width,
                    height: level_height,
                    depth_or_array_layers: 1,
                },
            );
            crate::render_profile::note_upload(bytes.len() as u64);
        }
        Ok(())
    }

    /// The compressed family a slot stores (`None` for uncompressed, default
    /// and unknown slots). The caller uses it to route re-uploads of the
    /// same URI to the compressed rewrite.
    pub fn slot_compressed(&self, slot: MeshTexture) -> Option<CompressedFormat> {
        let raw = slot.0 & !FILTER_LINEAR_BIT;
        if raw & LOW_BITS_MASK != 0 || is_default_slot(raw) {
            return None;
        }
        let entry = self.entries.get(slot_index(raw) as usize)?.as_ref()?;
        if entry.released {
            return None;
        }
        entry.compressed
    }

    /// Slot for the next upload of `(compressed, format, size)`: a released
    /// slot (retargeted when its shape differs), else a new entry; `Err`
    /// when the pool is full. `mips` is the texture's mip level count.
    fn acquire_slot(
        &mut self,
        device: &wgpu::Device,
        compressed: Option<CompressedFormat>,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        mips: u32,
    ) -> Result<u32, TexturePoolError> {
        if let Some(index) = self.free.pop() {
            self.retarget(device, index, compressed, format, width, height, mips);
            return Ok(index);
        }
        if self.entries.len() >= MAX_POOL_ENTRIES as usize {
            return Err(TexturePoolError::PoolFull { width, height });
        }
        let (texture, view) = Self::create_texture(device, self.label, format, width, height, mips);
        self.entries.push(Some(TextureEntry {
            compressed,
            format,
            width,
            height,
            mips,
            texture,
            view,
            released: false,
        }));
        self.generation += 1;
        log::debug!(
            "[tex-pool] {} NEW TEXTURE {format:?} {width}x{height} at slot {}",
            self.label,
            self.entries.len() - 1
        );
        Ok((self.entries.len() - 1) as u32)
    }

    /// Make a slot live with the requested shape, preserving its global index.
    /// A matching allocation can be reused without recreating the view.
    fn retarget(
        &mut self,
        device: &wgpu::Device,
        index: u32,
        compressed: Option<CompressedFormat>,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        mips: u32,
    ) {
        let cell = &mut self.entries[index as usize];
        if let Some(entry) = cell.as_mut().filter(|entry| {
            entry.compressed == compressed
                && entry.format == format
                && entry.width == width
                && entry.height == height
                && entry.mips == mips
        }) {
            if entry.released {
                entry.released = false;
                self.generation += 1;
            }
            return;
        }
        let (texture, view) = Self::create_texture(device, self.label, format, width, height, mips);
        *cell = Some(TextureEntry {
            compressed,
            format,
            width,
            height,
            mips,
            texture,
            view,
            released: false,
        });
        self.generation += 1;
    }

    /// One D2 texture with `mip_level_count` levels and its whole-texture view.
    fn create_texture(
        device: &wgpu::Device,
        label: &str,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        mip_level_count: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_DST
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2),
            ..Default::default()
        });
        (texture, view)
    }

    /// Device feature a compressed texture format needs.
    fn compression_feature(compressed: CompressedFormat) -> wgpu::Features {
        match compressed {
            CompressedFormat::Bc1 | CompressedFormat::Bc3 | CompressedFormat::Bc7 => {
                wgpu::Features::TEXTURE_COMPRESSION_BC
            }
            CompressedFormat::Astc4x4 => wgpu::Features::TEXTURE_COMPRESSION_ASTC,
        }
    }
}

/// Mip levels a pool texture carries: RGBA8 textures take the full chain;
/// wgpu texture copies address whole 4×4 blocks only, so compressed chains
/// are truncated where a level's dimensions stop being block-aligned (a
/// 1024² chain keeps 9 levels, down to 4×4; the sub-block tail stays in the
/// file, unused). Always ≥ 1.
fn mip_level_count(compressed: Option<CompressedFormat>, width: u32, height: u32) -> u32 {
    match compressed {
        None => crate::renderer::texture_mip_levels(width, height),
        Some(_) => compressed_mip_levels(width, height),
    }
}

/// wgpu format of a block-compressed pool texture: colour data goes into the
/// sRGB variants of the family (the sampler decodes it, like sRGB colour
/// textures) and data into the linear variants.
fn compressed_pool_format(compressed: CompressedFormat, srgb: bool) -> wgpu::TextureFormat {
    match (compressed, srgb) {
        (CompressedFormat::Astc4x4, false) => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B4x4,
            channel: wgpu::AstcChannel::Unorm,
        },
        (CompressedFormat::Astc4x4, true) => wgpu::TextureFormat::Astc {
            block: wgpu::AstcBlock::B4x4,
            channel: wgpu::AstcChannel::UnormSrgb,
        },
        (CompressedFormat::Bc1, false) => wgpu::TextureFormat::Bc1RgbaUnorm,
        (CompressedFormat::Bc1, true) => wgpu::TextureFormat::Bc1RgbaUnormSrgb,
        (CompressedFormat::Bc3, false) => wgpu::TextureFormat::Bc3RgbaUnorm,
        (CompressedFormat::Bc3, true) => wgpu::TextureFormat::Bc3RgbaUnormSrgb,
        (CompressedFormat::Bc7, false) => wgpu::TextureFormat::Bc7RgbaUnorm,
        (CompressedFormat::Bc7, true) => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
    }
}

/// Mip levels a compressed texture can carry: wgpu texture copies address
/// whole 4×4 blocks only, so the chain is truncated where a level's
/// dimensions stop being block-aligned (a 1024² chain keeps 9 levels, down
/// to 4×4; the sub-block tail stays in the file, unused). Always ≥ 1.
fn compressed_mip_levels(width: u32, height: u32) -> u32 {
    let levels = (0..crate::renderer::texture_mip_levels(width, height))
        .take_while(|level| {
            (width >> level).is_multiple_of(CompressedFormat::BLOCK_TEXELS)
                && (height >> level).is_multiple_of(CompressedFormat::BLOCK_TEXELS)
        })
        .count();
    levels.max(1) as u32
}

/// Mip-chain shape check of a compressed payload: whole 4×4-block dimensions
/// (wgpu copies address whole blocks only), one level per halving step down
/// to 1×1, each the exact block footprint of its size.
fn validate_compressed_levels(
    format: CompressedFormat,
    width: u32,
    height: u32,
    levels: &[Vec<u8>],
) -> Result<(), TexturePoolError> {
    if !width.is_multiple_of(CompressedFormat::BLOCK_TEXELS)
        || !height.is_multiple_of(CompressedFormat::BLOCK_TEXELS)
    {
        return Err(TexturePoolError::BlockAlignment { width, height });
    }
    let expected_levels = crate::renderer::texture_mip_levels(width, height);
    if levels.len() as u32 != expected_levels {
        return Err(TexturePoolError::LevelCount {
            width,
            height,
            expected: expected_levels,
            got: levels.len() as u32,
        });
    }
    for (level, data) in levels.iter().enumerate() {
        let expected = CompressedImage::level_bytes(format, width, height, level as u32);
        if data.len() != expected {
            return Err(TexturePoolError::LevelSize {
                level: level as u32,
                expected,
                got: data.len(),
            });
        }
    }
    Ok(())
}

/// Bytes of one pooled texture including its mip chain (`mips` levels),
/// RGBA8 texels or 4×4 compressed blocks, whichever the texture stores.
fn chain_bytes(compressed: Option<CompressedFormat>, width: u32, height: u32, mips: u32) -> u64 {
    // One halving step of the chain: RGBA8 texels, or 4×4 blocks covering
    // the ceil-rounded texel rectangle.
    let Some(format) = compressed else {
        return uncompressed_chain_bytes(width, height, mips);
    };
    let step_bytes = |w: u32, h: u32| -> u64 {
        u64::from(w.div_ceil(CompressedFormat::BLOCK_TEXELS))
            * u64::from(h.div_ceil(CompressedFormat::BLOCK_TEXELS))
            * format.block_bytes() as u64
    };
    let keep_level = |w: u32, h: u32| -> bool {
        w.is_multiple_of(CompressedFormat::BLOCK_TEXELS)
            && h.is_multiple_of(CompressedFormat::BLOCK_TEXELS)
    };
    let mut bytes = 0u64;
    let (mut w, mut h) = (width, height);
    for _ in 0..mips {
        if !keep_level(w, h) {
            return bytes;
        }
        bytes += step_bytes(w, h);
        if w == 1 && h == 1 {
            return bytes;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    bytes
}

/// Bytes of one RGBA8 pooled texture including its first `mips` mip levels.
fn uncompressed_chain_bytes(width: u32, height: u32, mips: u32) -> u64 {
    let mut bytes = 0u64;
    let (mut w, mut h) = (width, height);
    for _ in 0..mips {
        bytes += u64::from(w * h) * 4;
        if w == 1 && h == 1 {
            return bytes;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::{
        chain_bytes, compressed_mip_levels, is_default_slot, pack_slot, slot_index,
        validate_compressed_levels, with_linear_filter, TexturePool, TexturePoolError,
        COLOR_TEX_FORMAT, DATA_TEX_FORMAT, DEFAULT_ALBEDO, DEFAULT_EMISSIVE, DEFAULT_ENTRY_COUNT,
        DEFAULT_NORMAL, DEFAULT_ORM, FILTER_LINEAR_BIT, MAX_POOL_ENTRIES,
    };
    use deerpunk_engine_common::texture_image::{CompressedFormat, CompressedImage};
    use deerpunk_engine_common::MeshTexture;

    #[test]
    fn slot_round_trips_index_and_filter() {
        for index in 0..MAX_POOL_ENTRIES {
            let slot = pack_slot(index).0;
            assert_eq!(slot_index(slot), index);

            // The filter flag rides in bit 15 and leaves the index readable.
            let slot = with_linear_filter(pack_slot(index)).0;
            assert_ne!(slot & FILTER_LINEAR_BIT, 0);
            assert_eq!(slot_index(slot), index);
        }
    }

    /// Slot 0 is the pool default: the white albedo texture.
    #[test]
    fn white_slot_is_the_first_default_slot() {
        assert_eq!(deerpunk_engine_common::MeshTexture::WHITE, DEFAULT_ALBEDO);
        assert_eq!(slot_index(deerpunk_engine_common::MeshTexture::WHITE.0), 0);
    }

    /// The four default slots are the pool's first four indices, with the
    /// material store's expected packing.
    #[test]
    fn default_slots_are_the_first_four_indices() {
        assert_eq!(DEFAULT_ALBEDO, MeshTexture::WHITE);
        assert_eq!(slot_index(DEFAULT_ALBEDO.0), 0);
        assert_eq!(slot_index(DEFAULT_EMISSIVE.0), 1);
        assert_eq!(slot_index(DEFAULT_NORMAL.0), 2);
        assert_eq!(slot_index(DEFAULT_ORM.0), 3);
        for slot in [
            DEFAULT_ALBEDO.0,
            DEFAULT_EMISSIVE.0,
            DEFAULT_NORMAL.0,
            DEFAULT_ORM.0,
        ] {
            assert!(is_default_slot(slot));
            // Callers strip the filter flag before asking (`raw_slot`); the
            // flag itself hides nothing on the packed value.
            assert!(is_default_slot(
                with_linear_filter(MeshTexture(slot)).0 & !FILTER_LINEAR_BIT
            ));
        }
        assert!(!is_default_slot(pack_slot(4).0), "first upload slot");
        // Low-bit payload is not a pool-issued slot.
        assert!(!is_default_slot(0xbeef));
    }

    #[test]
    fn chain_bytes_sums_every_level() {
        assert_eq!(chain_bytes(None, 1, 1, 1), 4);
        // 4x4 + 2x2 + 1x1 = 21 texels.
        assert_eq!(chain_bytes(None, 4, 4, 3), 21 * 4);
        // Non-square levels clamp each axis separately: 2x1 then 1x1.
        assert_eq!(chain_bytes(None, 2, 1, 2), (2 + 1) * 4);
        // The mip cap stops the sum: one level of 4×4 is just the base.
        assert_eq!(chain_bytes(None, 4, 4, 1), 4 * 4 * 4);
        // Compressed: blocks per level; the chain stops at the last
        // block-aligned level (4×4 keeps only mip 0).
        assert_eq!(chain_bytes(Some(CompressedFormat::Astc4x4), 4, 4, 3), 16);
        // 1024²: nine block-aligned levels (1024² … 4×4), 87381 blocks total.
        assert_eq!(
            chain_bytes(Some(CompressedFormat::Bc7), 1024, 1024, 9),
            87381 * 16
        );
        // BC1 blocks are half the bytes.
        assert_eq!(
            chain_bytes(Some(CompressedFormat::Bc1), 1024, 1024, 9),
            87381 * 8
        );
    }

    /// A compressed payload must be the full chain with exact 4×4-block
    /// level sizes; the typed errors name the expectation.
    #[test]
    fn compressed_levels_validate_against_the_chain() {
        let level = |w: u32, h: u32| {
            vec![0u8; CompressedImage::level_bytes(CompressedFormat::Bc7, w, h, 0)]
        };
        // Full chain of a 4×4 image: three 16-byte levels.
        let chain = vec![level(4, 4), level(2, 2), level(1, 1)];
        validate_compressed_levels(CompressedFormat::Bc7, 4, 4, &chain)
            .expect("full chain is valid");

        let short: Vec<Vec<u8>> = chain[..2].to_vec();
        assert_eq!(
            validate_compressed_levels(CompressedFormat::Bc7, 4, 4, &short),
            Err(TexturePoolError::LevelCount {
                width: 4,
                height: 4,
                expected: 3,
                got: 2
            })
        );

        let mut truncated = chain.clone();
        truncated[1].pop();
        assert!(matches!(
            validate_compressed_levels(CompressedFormat::Bc7, 4, 4, &truncated),
            Err(TexturePoolError::LevelSize { level: 1, .. })
        ));

        // A BC1 level is 8 bytes per block: a 16-byte level is wrong.
        let bc1_level = || vec![0u8; CompressedImage::level_bytes(CompressedFormat::Bc1, 4, 4, 0)];
        let bc1_chain = vec![bc1_level(), bc1_level(), bc1_level()];
        validate_compressed_levels(CompressedFormat::Bc1, 4, 4, &bc1_chain)
            .expect("bc1 chain is valid");
        let mut too_big = bc1_chain.clone();
        too_big[0] = vec![0u8; 16];
        assert!(matches!(
            validate_compressed_levels(CompressedFormat::Bc1, 4, 4, &too_big),
            Err(TexturePoolError::LevelSize { level: 0, .. })
        ));

        // The upload path rejects sizes that are not whole blocks before any
        // GPU call (wgpu copies address whole blocks only).
        assert_eq!(
            validate_compressed_levels(CompressedFormat::Bc7, 1024, 683, &[level(1024, 683)]),
            Err(TexturePoolError::BlockAlignment {
                width: 1024,
                height: 683
            })
        );
    }

    /// A headless adapter for GPU tests; `None` on machines without one.
    fn headless_device() -> Option<(wgpu::Device, wgpu::Queue)> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::LowPower,
            compatible_surface: None,
            ..Default::default()
        }))
        .ok()?;
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).ok()
    }

    #[test]
    fn camera_target_rejects_stale_slots_and_preserves_other_textures() {
        let Some((device, queue)) = headless_device() else {
            return;
        };
        let mut pool = TexturePool::new(&device, &queue, "test");
        let camera = pool.alloc_camera_texture(&device, 4, 3).unwrap();
        assert!(pool.camera_texture_to_update(camera.0, 3, 4, 1).is_none());
        assert!(pool.camera_texture_to_update(camera.0, 4, 3, 1).is_some());

        pool.set_camera_revision(camera.0, 1);
        assert!(pool.camera_texture_to_update(camera.0, 4, 3, 1).is_none());
        assert!(pool.camera_texture_to_update(camera.0, 4, 3, 2).is_some());
        assert!(pool.rewrite_rgba(&device, &queue, camera, 1, 1, &[255; 4]).is_err());

        assert!(pool.release(camera));
        let replacement = pool.alloc_camera_texture(&device, 4, 3).unwrap();
        assert_ne!(camera, replacement, "a stale camera must not alias a new camera");
        let image = pool
            .upload(&device, &queue, DATA_TEX_FORMAT, 4, 3, &[255; 4 * 4 * 3], Some(1))
            .unwrap();
        assert_eq!(image, camera, "ordinary uploads can re-use freed camera indices");
        assert!(pool.camera_texture_to_update(camera.0, 4, 3, 2).is_none());

        pool.flush_camera_textures();
        assert!(pool.texture_view(image.0).is_some());
        assert!(pool.texture_view(replacement.0).is_none());
    }

    /// wgpu format a compressed texture of `srgb` colour space uses (mirror
    /// of `compressed_pool_format` for assertions).
    fn pool_compressed_format(format: CompressedFormat, srgb: bool) -> wgpu::TextureFormat {
        match (format, srgb) {
            (CompressedFormat::Astc4x4, false) => wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::Unorm,
            },
            (CompressedFormat::Astc4x4, true) => wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::UnormSrgb,
            },
            (CompressedFormat::Bc1, false) => wgpu::TextureFormat::Bc1RgbaUnorm,
            (CompressedFormat::Bc1, true) => wgpu::TextureFormat::Bc1RgbaUnormSrgb,
            (CompressedFormat::Bc3, false) => wgpu::TextureFormat::Bc3RgbaUnorm,
            (CompressedFormat::Bc3, true) => wgpu::TextureFormat::Bc3RgbaUnormSrgb,
            (CompressedFormat::Bc7, false) => wgpu::TextureFormat::Bc7RgbaUnorm,
            (CompressedFormat::Bc7, true) => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
        }
    }

    /// Pool init creates exactly the four fixed default slots; they are
    /// refused for release and rewrite, and the first real uploads land
    /// beside them without moving them.
    #[test]
    fn defaults_are_the_first_four_slots() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("texture_pool::defaults_are_the_first_four_slots: no GPU adapter, skipped");
            return;
        };
        let mut pool = TexturePool::new(&device, &queue, "test");
        assert_eq!(pool.texture_count(), 4);
        assert_eq!(pool.free_count(), 0);

        // The default slots are not releasable or rewritable.
        for slot in [
            DEFAULT_ALBEDO,
            DEFAULT_EMISSIVE,
            DEFAULT_NORMAL,
            DEFAULT_ORM,
        ] {
            assert!(!pool.release(slot), "default slot {:#x} is fixed", slot.0);
            assert!(matches!(
                pool.rewrite_rgba(&device, &queue, slot, 1, 1, &[255; 4]),
                Err(TexturePoolError::UnknownSlot { .. })
            ));
        }

        // The next uploads land at indices 4 and 5, any format.
        let slot = pool
            .upload(&device, &queue, COLOR_TEX_FORMAT, 1, 1, &[9; 4], None)
            .expect("upload");
        assert_eq!(slot_index(slot.0), 4);
        let data_slot = pool
            .upload(&device, &queue, DATA_TEX_FORMAT, 1, 1, &[9; 4], None)
            .expect("upload");
        assert_eq!(slot_index(data_slot.0), 5);
        // The default slots are untouched and still releasable-refused.
        assert!(pool.release(slot));
        assert!(!pool.release(DEFAULT_ORM));
    }

    /// Textures of different sizes share one pool with free-list reuse: a
    /// released slot keeps its index when reused, retargeting to the new
    /// shape only when the upload differs from what the slot stores.
    #[test]
    fn uploads_of_any_size_share_one_pool() {
        let Some((device, queue)) = headless_device() else {
            eprintln!("texture_pool::uploads_of_any_size_share_one_pool: no GPU adapter, skipped");
            return;
        };
        let mut pool = TexturePool::new(&device, &queue, "test");
        let a = pool
            .upload(
                &device,
                &queue,
                COLOR_TEX_FORMAT,
                4,
                4,
                &[1; 4 * 4 * 4],
                None,
            )
            .expect("upload");
        let b = pool
            .upload(
                &device,
                &queue,
                DATA_TEX_FORMAT,
                16,
                8,
                &[2; 16 * 8 * 4],
                None,
            )
            .expect("upload");
        let c = pool
            .upload(
                &device,
                &queue,
                COLOR_TEX_FORMAT,
                7,
                7,
                &[3; 7 * 7 * 4],
                None,
            )
            .expect("upload");
        assert_eq!(
            (slot_index(a.0), slot_index(b.0), slot_index(c.0)),
            (4, 5, 6),
            "distinct textures take distinct slots, any size"
        );

        // Reuse with the same shape restores the same view.
        let original_view = pool.texture_view(b.0).expect("live view").clone();
        assert!(pool.release(b));
        let b2 = pool
            .upload(
                &device,
                &queue,
                DATA_TEX_FORMAT,
                16,
                8,
                &[4; 16 * 8 * 4],
                None,
            )
            .expect("reuse");
        assert_eq!(b2, pack_slot(5), "released slot index is reused");
        assert_eq!(pool.texture_view(b2.0), Some(&original_view));

        // Reuse with a different shape: slot identity, rebuilt texture.
        assert!(pool.release(a));
        let generation = pool.generation();
        let a2 = pool
            .upload(
                &device,
                &queue,
                COLOR_TEX_FORMAT,
                2,
                3,
                &[5; 2 * 3 * 4],
                None,
            )
            .expect("reuse with a new size");
        assert_eq!(a2, pack_slot(4), "released slot index is reused");
        assert_ne!(
            pool.generation(),
            generation,
            "a retargeted slot enters the binding array anew"
        );
        assert_eq!(pool.texture_count(), 7, "reuse does not allocate");
    }

    #[test]
    fn global_slot_release_and_reuse_above_96() {
        let Some((device, queue)) = headless_device() else {
            log::warn!("[tex-pool] no GPU adapter; skipping global slot reuse test");
            return;
        };
        let mut pool = TexturePool::new(&device, &queue, "global slot reuse");
        for _ in 0..96 {
            pool.upload(&device, &queue, COLOR_TEX_FORMAT, 1, 1, &[7; 4], None)
                .expect("upload into a fresh slot");
        }
        let slot = pool
            .upload(&device, &queue, COLOR_TEX_FORMAT, 1, 1, &[7; 4], None)
            .expect("global slot above the old array limit");
        assert_eq!(slot_index(slot.0), DEFAULT_ENTRY_COUNT + 96);
        let flagged = with_linear_filter(slot);
        assert!(pool.texture_view(flagged.0).is_some());
        assert!(pool.texture_view(u32::MAX).is_none());
        assert!(!pool.release(MeshTexture(u32::MAX)));

        let generation = pool.generation();
        assert!(pool.release(flagged));
        assert!(!pool.release(slot));
        assert!(pool.texture_view(slot.0).is_none());
        assert!(matches!(
            pool.rewrite_rgba(&device, &queue, slot, 1, 1, &[7; 4]),
            Err(TexturePoolError::UnknownSlot { .. })
        ));
        assert_ne!(pool.generation(), generation);

        let generation = pool.generation();
        let reused = pool
            .upload(&device, &queue, COLOR_TEX_FORMAT, 1, 1, &[8; 4], None)
            .expect("reuse released global slot");
        assert_eq!(reused, slot);
        assert!(pool.texture_view(slot.0).is_some());
        assert_ne!(pool.generation(), generation);

        let generation = pool.generation();
        pool.rewrite_rgba(&device, &queue, flagged, 2, 2, &[9; 16])
            .expect("resize the reused global slot");
        assert!(pool.texture_view(flagged.0).is_some());
        assert_ne!(pool.generation(), generation);
        queue.submit([]);
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .expect("drain texture uploads");
    }

    /// A capped upload carries exactly `max_mips` levels and its memory
    /// accounting stops at the cap; the same payload without a cap keeps
    /// the full chain. Skipped without a GPU adapter.
    #[test]
    fn upload_mip_cap_limits_chain_and_bytes() {
        let Some((device, queue)) = headless_device() else {
            eprintln!(
                "texture_pool::upload_mip_cap_limits_chain_and_bytes: no GPU adapter, skipped"
            );
            return;
        };
        let mut pool = TexturePool::new(&device, &queue, "test");
        let (w, h) = (8u32, 8u32);
        let pixels = vec![200; (w * h * 4) as usize];

        let capped = pool
            .upload(&device, &queue, DATA_TEX_FORMAT, w, h, &pixels, Some(1))
            .expect("capped upload");
        let capped_index = slot_index(capped.0) as usize;
        assert_eq!(
            pool.entries[capped_index].as_ref().unwrap().texture.mip_level_count(),
            1,
            "the cap includes the base level only"
        );
        assert_eq!(
            chain_bytes(None, w, h, 1),
            u64::from(w * h * 4),
            "one level = base bytes"
        );

        let full = pool
            .upload(&device, &queue, DATA_TEX_FORMAT, w, h, &pixels, None)
            .expect("full-chain upload");
        let full_index = slot_index(full.0) as usize;
        assert_eq!(
            pool.entries[full_index].as_ref().unwrap().texture.mip_level_count(),
            crate::renderer::texture_mip_levels(w, h)
        );
        assert_eq!(
            pool.entries[full_index].as_ref().unwrap().texture.mip_level_count(),
            4,
            "8×8 full chain = 4 levels"
        );
        // Memory accounting matches the actual chain shape.
        assert_eq!(
            pool.allocated_bytes(),
            pool.entries
                .iter()
                .flatten()
                .map(|e| chain_bytes(e.compressed, e.width, e.height, e.mips))
                .sum::<u64>()
        );
    }

    /// A compressed upload lands in its own pool texture next to the
    /// uncompressed ones, with the declared colour space applied (sRGB → the
    /// sRGB compressed format), and the tightly packed level writes pass
    /// wgpu validation. Skipped without an adapter that supports BC7 or
    /// ASTC 4×4.
    #[test]
    fn compressed_upload_gets_its_own_texture() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                ..Default::default()
            }))
            .ok()
        else {
            eprintln!(
                "texture_pool::compressed_upload_gets_its_own_texture: no GPU adapter, skipped"
            );
            return;
        };
        // Only create textures for formats the adapter actually binds.
        let format = [CompressedFormat::Bc7, CompressedFormat::Astc4x4]
            .into_iter()
            .find(|f| {
                let wanted = wgpu::TextureUsages::TEXTURE_BINDING;
                adapter
                    .get_texture_format_features(pool_compressed_format(*f, true))
                    .allowed_usages
                    .contains(wanted)
            });
        let Some(format) = format else {
            eprintln!(
                "compressed_upload_gets_its_own_texture: adapter supports neither BC7 nor ASTC 4×4, skipped"
            );
            return;
        };
        // The device must enable the compression feature, like the renderer
        // does (`gpu.rs`); `upload_compressed` checks `device.features()`.
        let features = TexturePool::compression_feature(format);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            ..Default::default()
        }))
        .expect("test device");
        let mut pool = TexturePool::new(&device, &queue, "test");
        let chain = |size: u32| {
            (0..CompressedImage::level_count(size, size))
                .map(|level| vec![0xABu8; CompressedImage::level_bytes(format, size, size, level)])
                .collect::<Vec<_>>()
        };
        let mut slots = Vec::new();
        for _ in 0..3u32 {
            slots.push(
                pool.upload_compressed(&device, &queue, format, true, 4, 4, &chain(4))
                    .expect("compressed upload"),
            );
        }
        let rgba = vec![7u8; 8 * 8 * 4];
        let rgba_slot = pool
            .upload(&device, &queue, COLOR_TEX_FORMAT, 8, 8, &rgba, None)
            .expect("rgba upload");

        // The compressed texture keeps its own format (the sRGB variant) and
        // only mip 0 (the sub-block tail of a 4×4 chain is not writable).
        let compressed_index = slot_index(slots[0].0) as usize;
        let compressed_entry = pool.entries[compressed_index].as_ref().unwrap();
        assert_eq!(compressed_entry.compressed, Some(format));
        assert_eq!(
            compressed_entry.format,
            pool_compressed_format(format, true),
            "the sRGB colour space stores compressed colour blocks in the sRGB format"
        );
        assert_eq!(compressed_entry.texture.mip_level_count(), 1);
        assert!(pool.entries[slot_index(rgba_slot.0) as usize]
            .as_ref()
            .unwrap()
            .compressed
            .is_none());
        // Slots stay stable: compressed uploads pack in upload order.
        for (i, slot) in slots.iter().enumerate() {
            assert_eq!(slot_index(slot.0), 4 + i as u32);
        }
        // Allocated bytes account for the compressed block footprint.
        assert!(
            pool.allocated_bytes() >= 3 * 16,
            "compressed bytes counted: {} >= {}",
            pool.allocated_bytes(),
            3 * 16
        );
    }

    /// Every mip level of a compressed chain lands byte-exact in its slot:
    /// the 64² chain covers all three write layouts (tight 256-multiple
    /// rows, 256-padded rows, a single block row). Each level is copied back
    /// and compared with its source.
    #[test]
    fn compressed_mip_chain_roundtrips() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                ..Default::default()
            }))
            .ok()
        else {
            eprintln!("texture_pool::compressed_mip_chain_roundtrips: no GPU adapter, skipped");
            return;
        };
        let format = [CompressedFormat::Bc7, CompressedFormat::Astc4x4]
            .into_iter()
            .find(|f| {
                let wanted = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC;
                adapter
                    .get_texture_format_features(pool_compressed_format(*f, false))
                    .allowed_usages
                    .contains(wanted)
            });
        let Some(format) = format else {
            eprintln!(
                "compressed_mip_chain_roundtrips: adapter supports neither BC7 nor ASTC 4×4, skipped"
            );
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: TexturePool::compression_feature(format),
            ..Default::default()
        }))
        .expect("test device");
        let mut pool = TexturePool::new(&device, &queue, "test");
        const SIZE: u32 = 64;
        // Distinct bytes per level and row, so a wrong pitch or offset shows.
        let levels: Vec<Vec<u8>> = (0..CompressedImage::level_count(SIZE, SIZE))
            .map(|level| {
                let bytes = CompressedImage::level_bytes(format, SIZE, SIZE, level);
                (0..bytes)
                    .map(|i| (level as u8 * 37 + (i / 16) as u8) | 0x01)
                    .collect()
            })
            .collect();
        let slot = pool
            .upload_compressed(&device, &queue, format, false, SIZE, SIZE, &levels)
            .expect("compressed upload");
        let entry = pool.entries[slot_index(slot.0) as usize].as_ref().unwrap();
        let mip_levels = entry.texture.mip_level_count();
        assert_eq!(
            mip_levels as usize,
            compressed_mip_levels(SIZE, SIZE) as usize
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compressed roundtrip"),
        });
        let pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback: Vec<wgpu::Buffer> = levels[..mip_levels as usize]
            .iter()
            .enumerate()
            .map(|(level, _data)| {
                let blocks_y = ((SIZE >> level) / CompressedFormat::BLOCK_TEXELS) as u64;
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("roundback"),
                    size: u64::from(pitch) * blocks_y,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &entry.texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(pitch),
                            rows_per_image: Some(blocks_y as u32),
                        },
                    },
                    wgpu::Extent3d {
                        width: (SIZE >> level).max(1),
                        height: (SIZE >> level).max(1),
                        depth_or_array_layers: 1,
                    },
                );
                buffer
            })
            .collect();
        queue.submit([encoder.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        for (level, (buffer, data)) in readback.iter().zip(&levels).enumerate() {
            let slice = buffer.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.try_recv().expect("map done").expect("map ok");
            let bytes = slice.get_mapped_range().expect("mapped");
            let tight_pitch =
                ((SIZE >> level) / CompressedFormat::BLOCK_TEXELS) as usize * format.block_bytes();
            for (row, source) in data.chunks_exact(tight_pitch).enumerate() {
                let got = &bytes[row * pitch as usize..row * pitch as usize + tight_pitch];
                assert_eq!(got, source, "level {level} row {row}");
            }
        }
    }

    /// `rewrite_rgba` lands the new pixels byte-exact in every mip level of
    /// the same slot, keeps the slot identity through same-size and resize
    /// rewrites, and refuses the default slots, unknown slots and released
    /// slots.
    #[test]
    fn rewrite_rgba_updates_texture_in_place() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                ..Default::default()
            }))
            .ok()
        else {
            eprintln!(
                "texture_pool::rewrite_rgba_updates_texture_in_place: no GPU adapter, skipped"
            );
            return;
        };
        let (device, queue) =
            pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
                .expect("test device");
        let mut pool = TexturePool::new(&device, &queue, "test");
        const SIZE: u32 = 8;
        let initial: Vec<u8> = (0..(SIZE * SIZE * 4) as usize)
            .map(|i| (i * 7 + 3) as u8)
            .collect();
        let slot = pool
            .upload(&device, &queue, DATA_TEX_FORMAT, SIZE, SIZE, &initial, None)
            .expect("upload");
        let index = slot_index(slot.0);

        let updated: Vec<u8> = (0..(SIZE * SIZE * 4) as usize)
            .map(|i| (i * 13 + 200) as u8)
            .collect();
        pool.rewrite_rgba(&device, &queue, slot, SIZE, SIZE, &updated)
            .expect("rewrite");
        // The slot identity is untouched.
        assert_eq!(slot_index(slot.0), index);

        // Every mip level holds the rewritten chain, byte-exact.
        let expected = crate::renderer::build_rgba_mipmap_chain(
            &updated,
            SIZE,
            SIZE,
            crate::renderer::texture_mip_levels(SIZE, SIZE),
        );
        let pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("rewrite readback"),
        });
        let readback: Vec<wgpu::Buffer> = expected
            .iter()
            .enumerate()
            .map(|(level, (_, h, _))| {
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("rewrite roundback"),
                    size: u64::from(pitch) * u64::from(*h),
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &pool.entries[index as usize].as_ref().unwrap().texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d::ZERO,
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyBufferInfo {
                        buffer: &buffer,
                        layout: wgpu::TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(pitch),
                            rows_per_image: Some(*h),
                        },
                    },
                    wgpu::Extent3d {
                        width: (SIZE >> level).max(1),
                        height: *h,
                        depth_or_array_layers: 1,
                    },
                );
                buffer
            })
            .collect();
        queue.submit([encoder.finish()]);
        let _ = device.poll(wgpu::PollType::wait_indefinitely());
        for (level, (w, _h, data)) in expected.iter().enumerate() {
            let slice = readback[level].slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(wgpu::MapMode::Read, move |result| {
                let _ = tx.send(result);
            });
            let _ = device.poll(wgpu::PollType::wait_indefinitely());
            rx.try_recv().expect("map done").expect("map ok");
            let bytes = slice.get_mapped_range().expect("mapped");
            for (row, source) in data.chunks_exact((*w as usize) * 4).enumerate() {
                let got = &bytes[row * pitch as usize..row * pitch as usize + source.len()];
                assert_eq!(got, source, "mip {level} row {row}");
            }
        }

        // A size change retargets the slot's texture: new mip depth, new
        // generation, same slot identity.
        let generation = pool.generation();
        let resized: Vec<u8> = vec![9; 4 * 4 * 4];
        pool.rewrite_rgba(&device, &queue, slot, 4, 4, &resized)
            .expect("resize rewrite");
        assert_eq!(slot_index(slot.0), index, "the slot keeps its identity");
        assert_ne!(pool.generation(), generation, "a new view entered the set");
        let entry = pool.entries[index as usize].as_ref().unwrap();
        assert_eq!((entry.width, entry.height), (4, 4));
        assert_eq!(
            entry.texture.mip_level_count(),
            3,
            "4×4 carries the full chain (4, 2, 1)"
        );

        // Refusals: the default slots, unknown slots, released slots…
        assert!(matches!(
            pool.rewrite_rgba(&device, &queue, DEFAULT_NORMAL, SIZE, SIZE, &updated),
            Err(TexturePoolError::UnknownSlot { .. })
        ));
        assert!(matches!(
            pool.rewrite_rgba(&device, &queue, MeshTexture(0xbeef), SIZE, SIZE, &updated),
            Err(TexturePoolError::UnknownSlot { .. })
        ));
        // …and a released slot is no longer rewritable.
        assert!(pool.release(slot));
        assert!(matches!(
            pool.rewrite_rgba(&device, &queue, slot, 4, 4, &resized),
            Err(TexturePoolError::UnknownSlot { .. })
        ));
    }
}
