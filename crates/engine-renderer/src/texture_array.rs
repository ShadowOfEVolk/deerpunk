//! Texture arrays: every mesh texture is one layer of a `texture_2d_array`.
//!
//! Textures of equal size form a *size class*; each class is one array texture.
//! A [`MeshTexture`] slot packs the class (index into the shader's
//! `binding_array` of classes) and the array layer, so a material row alone
//! tells the shader which layer to sample — the mesh pass binds one texture
//! set for the whole pass instead of one bind group per material.
//!
//! Layer lifetimes: a slot stays valid for the renderer's lifetime unless its
//! owner releases it ([`TextureArrayPool::release_layer`]); a released layer
//! is reused by the next upload of the same size class. Materials own their
//! slots only while their refcount is alive ([`crate::material_store::MaterialStore`]),
//! so a freed layer is never referenced by a live material.

use std::collections::HashMap;

use deerpunk_engine_common::texture_image::{CompressedFormat, CompressedImage};
use deerpunk_engine_common::MeshTexture;

/// Size classes one pool can hold. Mirrors the `binding_array` lengths in
/// `internal://shaders/inc/texture_set.wgsl` and in the engine error shader;
/// `size_classes_match_shader_sources` keeps them in sync.
pub const MAX_SIZE_CLASSES: u32 = 8;

/// Layers a class starts with. A full class is recreated with twice as many.
const INITIAL_LAYERS: u32 = 16;

/// Array-layer bits of a slot below the class id. The top one is the filter
/// flag ([`FILTER_LINEAR_BIT`]), so a class holds at most 32767 layers.
const LAYER_BITS: u32 = 16;
const LAYER_MASK: u32 = (1 << (LAYER_BITS - 1)) - 1;

/// Bit 15 of a material's texture slot: sampled with the filtered sampler
/// (trilinear, anisotropic) instead of the nearest one. Set per material by
/// the shader's `#@shader filter=linear`; the class and layer stay readable.
pub const FILTER_LINEAR_BIT: u32 = 1 << (LAYER_BITS - 1);

/// Class 0 holds 1×1 textures; its layer 0 is the pool default ([`MeshTexture::WHITE`]).
const DEFAULT_CLASS: u32 = 0;
const DEFAULT_SIZE: u32 = 1;

/// Texture set a material texture belongs to.
///
/// Albedo and emissive maps are color (sRGB storage, decoded by the sampler).
/// Normal and ORM maps are data and live in linear arrays so the sampler
/// returns the stored bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureRole {
    Albedo,
    Normal,
    Orm,
    Emissive,
}

impl TextureRole {
    /// Every texture set pool, in slot-array order.
    pub const ALL: [TextureRole; 4] = [
        TextureRole::Albedo,
        TextureRole::Normal,
        TextureRole::Orm,
        TextureRole::Emissive,
    ];

    /// Array a material texture property uploads into, by PBR convention:
    /// `_NormalMap` and `_ORMMap` are data arrays, `_EmissionMap` is the
    /// emissive color array; `_BaseMap` and any other property name are
    /// color data.
    pub fn from_prop_name(name: &str) -> Self {
        match name {
            "_NormalMap" => Self::Normal,
            "_ORMMap" => Self::Orm,
            "_EmissionMap" => Self::Emissive,
            _ => Self::Albedo,
        }
    }
}

/// Size class of a slot: index into the pool's classes and the shader binding array.
#[inline]
pub fn slot_class(slot: u32) -> u32 {
    slot >> LAYER_BITS
}

/// Array layer of a slot inside its size class.
#[inline]
pub fn slot_layer(slot: u32) -> u32 {
    slot & LAYER_MASK
}

fn pack_slot(class: u32, layer: u32) -> MeshTexture {
    MeshTexture((class << LAYER_BITS) | layer)
}

/// Mark a material's texture slot as linearly filtered.
pub fn with_linear_filter(slot: MeshTexture) -> MeshTexture {
    MeshTexture(slot.0 | FILTER_LINEAR_BIT)
}

/// Why a texture could not be uploaded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextureArrayError {
    /// Every [`MAX_SIZE_CLASSES`] size class is taken by another texture size.
    SizeClassLimit { width: u32, height: u32 },
    /// The size class reached the device's `max_texture_array_layers`.
    LayerLimit {
        width: u32,
        height: u32,
        layers: u32,
    },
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
    /// The slot is not an uploaded layer (default texture, unknown, or
    /// already released): there is nothing to rewrite.
    UnknownSlot { slot: u32 },
    /// The new dimensions differ from the uploaded slot's size class;
    /// in-place updates cannot move a texture between classes.
    SizeMismatch { slot: u32, width: u32, height: u32 },
    /// The slot's class stores block-compressed data; in-place RGBA
    /// rewrites are not supported for it.
    CompressedSlot { slot: u32 },
}

impl std::fmt::Display for TextureArrayError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match *self {
            Self::SizeClassLimit { width, height } => write!(
                f,
                "{width}x{height}: all {MAX_SIZE_CLASSES} texture size classes are in use"
            ),
            Self::LayerLimit {
                width,
                height,
                layers,
            } => write!(
                f,
                "{width}x{height}: size class is full at {layers} array layers"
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
                write!(f, "slot {slot:#x} is not an uploaded texture layer")
            }
            Self::SizeMismatch {
                slot,
                width,
                height,
            } => write!(
                f,
                "slot {slot:#x} was uploaded at another size; {width}x{height} does not fit in place"
            ),
            Self::CompressedSlot { slot } => write!(
                f,
                "slot {slot:#x} stores block-compressed data; in-place RGBA updates are not supported"
            ),
        }
    }
}

/// One array texture: every layer has the same size and mip chain.
struct TextureClass {
    /// `None` → the pool's uncompressed (RGBA8) format; `Some` → the
    /// block-compressed class format (sRGB-ness follows the pool).
    compressed: Option<CompressedFormat>,
    /// wgpu format of the array texture (derived from `compressed`).
    format: wgpu::TextureFormat,
    width: u32,
    height: u32,
    mip_level_count: u32,
    /// Array layers of `texture`; grows by doubling.
    capacity: u32,
    /// High-water mark of allocated layers. `[0, used)` minus `free` hold an
    /// uploaded texture.
    used: u32,
    /// Released layers available to the next upload of this class
    /// ([`TextureArrayPool::release_layer`]). A layer here is physically
    /// allocated but holds no live texture; an upload overwrites it.
    free: Vec<u32>,
    texture: wgpu::Texture,
    /// Whole array; bound into the texture set.
    array_view: wgpu::TextureView,
    /// Single-layer `texture_2d` views by slot, for consumers outside the
    /// texture set (particles). Cleared when the array is recreated.
    layer_views: HashMap<u32, wgpu::TextureView>,
}

/// All textures of one [`TextureRole`], grouped by (format, size) class.
///
/// Uncompressed (RGBA8) and block-compressed classes coexist in one pool:
/// the compressed class's sRGB-ness follows the pool's base format, so an
/// sRGB pool (albedo, emissive) stores ASTC/BC7 colour blocks decoded by the
/// sampler while the linear normal / ORM pools store the same block layouts
/// as data.
pub struct TextureArrayPool {
    /// Base format of the uncompressed classes (decides sRGB-ness).
    rgba_format: wgpu::TextureFormat,
    /// `rgba_format` is an sRGB format.
    srgb: bool,
    label: &'static str,
    max_array_layers: u32,
    classes: Vec<TextureClass>,
    /// Bumped whenever an array texture is created or recreated: bind groups
    /// holding the old views must be rebuilt.
    generation: u64,
}

impl TextureArrayPool {
    /// Empty pool with its default 1×1 texel at [`MeshTexture::WHITE`].
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: wgpu::TextureFormat,
        label: &'static str,
        default_rgba: [u8; 4],
    ) -> Self {
        let srgb = matches!(
            format,
            wgpu::TextureFormat::Rgba8UnormSrgb | wgpu::TextureFormat::Bgra8UnormSrgb
        );
        let mut pool = Self {
            rgba_format: format,
            srgb,
            label,
            max_array_layers: device.limits().max_texture_array_layers,
            classes: Vec::new(),
            generation: 0,
        };
        let layers = INITIAL_LAYERS.min(pool.max_array_layers);
        let default = pool.create_class(device, None, DEFAULT_SIZE, DEFAULT_SIZE, layers);
        pool.classes.push(default);
        pool.generation += 1;
        let slot = pool
            .write_rgba_layer(
                device,
                queue,
                DEFAULT_CLASS as usize,
                DEFAULT_SIZE,
                DEFAULT_SIZE,
                &default_rgba,
            )
            .expect("default texture class cannot be full");
        debug_assert_eq!(slot, MeshTexture::WHITE);
        pool
    }

    /// wgpu format of a class of this pool. Compressed colour data goes into
    /// the sRGB variants of an sRGB pool (the sampler decodes it, like the
    /// RGBA8 albedo base) and into the linear variants of a data pool.
    fn class_format(&self, compressed: Option<CompressedFormat>) -> wgpu::TextureFormat {
        match (compressed, self.srgb) {
            (None, _) => self.rgba_format,
            (Some(CompressedFormat::Astc4x4), false) => wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::Unorm,
            },
            (Some(CompressedFormat::Astc4x4), true) => wgpu::TextureFormat::Astc {
                block: wgpu::AstcBlock::B4x4,
                channel: wgpu::AstcChannel::UnormSrgb,
            },
            (Some(CompressedFormat::Bc7), false) => wgpu::TextureFormat::Bc7RgbaUnorm,
            (Some(CompressedFormat::Bc7), true) => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
        }
    }

    /// Device feature a compressed class format needs; `None` for RGBA8.
    fn compression_feature(compressed: CompressedFormat) -> wgpu::Features {
        match compressed {
            CompressedFormat::Astc4x4 => wgpu::Features::TEXTURE_COMPRESSION_ASTC,
            CompressedFormat::Bc7 => wgpu::Features::TEXTURE_COMPRESSION_BC,
        }
    }

    /// Add `pixels` (RGBA8, `width * height * 4` bytes) as a new layer.
    pub fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<MeshTexture, TextureArrayError> {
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
        let class = match self.class_index(None, width, height) {
            Some(index) => index,
            None => {
                if self.classes.len() >= MAX_SIZE_CLASSES as usize {
                    return Err(TextureArrayError::SizeClassLimit { width, height });
                }
                self.classes.push(self.create_class(
                    device,
                    None,
                    width,
                    height,
                    INITIAL_LAYERS.min(self.max_array_layers),
                ));
                self.generation += 1;
                self.classes.len() - 1
            }
        };
        self.write_rgba_layer(device, queue, class, width, height, pixels)
    }

    /// Add a pre-baked block-compressed mip chain (`levels`, level 0 first)
    /// as a new layer of its `(format, size)` class. The chain is validated
    /// against the dimensions here — a wrong payload is a typed error, not a
    /// wgpu validation panic.
    pub fn upload_compressed(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        format: CompressedFormat,
        width: u32,
        height: u32,
        levels: &[Vec<u8>],
    ) -> Result<MeshTexture, TextureArrayError> {
        assert!(
            width > 0 && height > 0,
            "{}: texture size {width}x{height} is empty",
            self.label
        );
        validate_compressed_levels(width, height, levels)?;
        // A scene prepared for another GPU family (ASTC vs BC7) must degrade
        // to the white slot with a logged error, not hit a wgpu panic.
        if !device
            .features()
            .contains(Self::compression_feature(format))
        {
            return Err(TextureArrayError::UnsupportedFormat { format });
        }
        let compressed = Some(format);
        let class = match self.class_index(compressed, width, height) {
            Some(index) => index,
            None => {
                if self.classes.len() >= MAX_SIZE_CLASSES as usize {
                    return Err(TextureArrayError::SizeClassLimit { width, height });
                }
                self.classes.push(self.create_class(
                    device,
                    compressed,
                    width,
                    height,
                    INITIAL_LAYERS.min(self.max_array_layers),
                ));
                self.generation += 1;
                self.classes.len() - 1
            }
        };
        let layer = self.acquire_layer(device, queue, class)?;
        let class_state = &self.classes[class];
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
            // tight one when it already is (wide levels), else a padded copy
            // (small levels only).
            let tight_pitch = blocks_x * CompressedFormat::BLOCK_BYTES;
            let mut padded = Vec::new();
            let (bytes, bytes_per_row) = if blocks_y == 1 {
                (data.as_slice(), None)
            } else if tight_pitch % wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize == 0 {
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
                    texture: &class_state.texture,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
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
        }
        Ok(pack_slot(class as u32, layer))
    }

    /// Classes in use (each one entry of the shader binding array).
    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    /// Allocated layers across all classes (live + released), defaults included.
    pub fn layer_count(&self) -> usize {
        self.classes.iter().map(|c| c.used as usize).sum()
    }

    /// Live layers (allocated minus released) across all classes.
    pub fn live_layer_count(&self) -> usize {
        self.classes
            .iter()
            .map(|c| (c.used - c.free.len() as u32) as usize)
            .sum()
    }

    /// Released layers waiting for reuse.
    pub fn released_layer_count(&self) -> usize {
        self.classes.iter().map(|c| c.free.len()).sum()
    }

    /// Bytes reserved by the array textures (every layer and mip level,
    /// compressed classes in their block footprint).
    pub fn allocated_bytes(&self) -> u64 {
        self.classes
            .iter()
            .map(|c| u64::from(c.capacity) * layer_chain_bytes(c.compressed, c.width, c.height))
            .sum()
    }

    pub fn generation(&self) -> u64 {
        self.generation
    }

    /// Array views in class order. Classes beyond [`Self::class_count`] yield
    /// `unused`, so a binding array is always filled to [`MAX_SIZE_CLASSES`].
    pub fn array_views<'a>(
        &'a self,
        unused: &'a wgpu::TextureView,
    ) -> impl Iterator<Item = &'a wgpu::TextureView> + 'a {
        (0..MAX_SIZE_CLASSES).map(move |class| {
            self.classes
                .get(class as usize)
                .map(|c| &c.array_view)
                .unwrap_or(unused)
        })
    }

    /// `texture_2d` view of one slot's layer, for pipelines that sample a
    /// single texture (particles). `None` when the slot was never uploaded.
    pub fn layer_view(&mut self, slot: u32) -> Option<&wgpu::TextureView> {
        let class = self.classes.get_mut(slot_class(slot) as usize)?;
        let layer = slot_layer(slot);
        if layer >= class.used {
            return None;
        }
        if !class.layer_views.contains_key(&slot) {
            let view = class.texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("texture array layer"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            });
            class.layer_views.insert(slot, view);
        }
        class.layer_views.get(&slot)
    }

    /// [`Self::layer_view`] without creating: for taking several views at
    /// once (pre-create them with `layer_view` first).
    pub fn peek_layer_view(&self, slot: u32) -> Option<&wgpu::TextureView> {
        let class = self.classes.get(slot_class(slot) as usize)?;
        if slot_layer(slot) >= class.used {
            return None;
        }
        class.layer_views.get(&slot)
    }

    fn class_index(
        &self,
        compressed: Option<CompressedFormat>,
        width: u32,
        height: u32,
    ) -> Option<usize> {
        self.classes
            .iter()
            .position(|c| c.compressed == compressed && c.width == width && c.height == height)
    }

    /// A new, empty class: an array texture of `layers` layers, every layer
    /// with the same size and mip chain.
    fn create_class(
        &self,
        device: &wgpu::Device,
        compressed: Option<CompressedFormat>,
        width: u32,
        height: u32,
        layers: u32,
    ) -> TextureClass {
        let mip_level_count = match compressed {
            None => crate::renderer::texture_mip_levels(width, height),
            // Block-aligned prefix only (wgpu copies address whole blocks).
            Some(_) => compressed_mip_levels(width, height),
        };
        let format = self.class_format(compressed);
        let (texture, array_view) = Self::create_array(
            device,
            self.label,
            format,
            width,
            height,
            mip_level_count,
            layers,
        );
        TextureClass {
            compressed,
            format,
            width,
            height,
            mip_level_count,
            capacity: layers,
            used: 0,
            free: Vec::new(),
            texture,
            array_view,
            layer_views: HashMap::new(),
        }
    }

    /// One array texture of `layers` layers and its whole-array view.
    fn create_array(
        device: &wgpu::Device,
        label: &str,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
        mip_level_count: u32,
        layers: u32,
    ) -> (wgpu::Texture, wgpu::TextureView) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: layers,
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
        // Explicit: a single-layer class still exposes a `D2Array` view.
        let array_view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        (texture, array_view)
    }

    /// Layer to write next: a released layer when one is free, else the next
    /// high-water slot (growing the array when full).
    fn acquire_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        class: usize,
    ) -> Result<u32, TextureArrayError> {
        if let Some(layer) = self.classes[class].free.pop() {
            return Ok(layer);
        }
        if self.classes[class].used == self.classes[class].capacity {
            self.grow_class(device, queue, class)?;
        }
        let layer = self.classes[class].used;
        self.classes[class].used += 1;
        Ok(layer)
    }

    /// Release one slot's layer for reuse. `MeshTexture::WHITE` (the pool
    /// default) and unknown/stale slots are refused; a double release is a
    /// caller bug (`debug_assert`).
    pub fn release_layer(&mut self, slot: MeshTexture) -> bool {
        let raw = slot.0 & !FILTER_LINEAR_BIT;
        if raw == MeshTexture::WHITE.0 {
            return false;
        }
        let Some(class) = self.classes.get_mut(slot_class(raw) as usize) else {
            return false;
        };
        let layer = slot_layer(raw);
        if layer >= class.used {
            return false;
        }
        debug_assert!(
            !class.free.contains(&layer),
            "{}: double release of layer {layer} in class {}",
            self.label,
            slot_class(raw)
        );
        if class.free.contains(&layer) {
            return false;
        }
        // A cached single-layer view would outlive its texture content;
        // consumers re-create it on next use.
        class.layer_views.remove(&raw);
        class.free.push(layer);
        true
    }

    /// Upload into the next free layer of `class` (a released layer when one
    /// exists), growing the array when full. The RGBA8 mip chain is generated
    /// on the CPU.
    fn write_rgba_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        class: usize,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<MeshTexture, TextureArrayError> {
        let layer = self.acquire_layer(device, queue, class)?;
        let class_state = &self.classes[class];
        for (mip_level, (w, h, data)) in
            crate::renderer::build_rgba_mipmap_chain(pixels, width, height)
                .into_iter()
                .enumerate()
        {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &class_state.texture,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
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
        }
        Ok(pack_slot(class as u32, layer))
    }

    /// Overwrite an uploaded slot's pixels in place: same size class, same
    /// layer, full mip chain regenerated on the CPU. The slot keeps its
    /// identity — materials keep sampling the same layer with the same
    /// filter flag, only the bytes change. RGBA8 classes only; compressed
    /// payloads have no CPU-side decode to rebuild the chain from.
    pub fn rewrite_rgba(
        &mut self,
        queue: &wgpu::Queue,
        slot: MeshTexture,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<(), TextureArrayError> {
        let raw = slot.0 & !FILTER_LINEAR_BIT;
        if raw == MeshTexture::WHITE.0 {
            return Err(TextureArrayError::UnknownSlot { slot: raw });
        }
        let class = self
            .classes
            .get_mut(slot_class(raw) as usize)
            .ok_or(TextureArrayError::UnknownSlot { slot: raw })?;
        let layer = slot_layer(raw);
        if layer >= class.used || class.free.contains(&layer) {
            return Err(TextureArrayError::UnknownSlot { slot: raw });
        }
        if class.compressed.is_some() {
            return Err(TextureArrayError::CompressedSlot { slot: raw });
        }
        if class.width != width || class.height != height {
            return Err(TextureArrayError::SizeMismatch {
                slot: raw,
                width,
                height,
            });
        }
        assert_eq!(
            pixels.len(),
            (width as usize) * (height as usize) * 4,
            "{}: {width}x{height} rewrite needs {} bytes, got {}",
            self.label,
            (width as usize) * (height as usize) * 4,
            pixels.len()
        );
        for (mip_level, (w, h, data)) in
            crate::renderer::build_rgba_mipmap_chain(pixels, width, height)
                .into_iter()
                .enumerate()
        {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &class.texture,
                    mip_level: mip_level as u32,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: layer,
                    },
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
        }
        Ok(())
    }

    /// Grow the class array to twice the layers and copy every live layer
    /// (all mip levels) over on the GPU. No CPU copy of the pixels is kept.
    /// The class itself stays in place: live layers keep their numbers, and
    /// the next upload continues after them instead of overwriting them.
    fn grow_class(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        index: usize,
    ) -> Result<(), TextureArrayError> {
        let old = &self.classes[index];
        if old.capacity >= self.max_array_layers {
            return Err(TextureArrayError::LayerLimit {
                width: old.width,
                height: old.height,
                layers: old.capacity,
            });
        }
        let capacity = (old.capacity * 2).min(self.max_array_layers);
        let (texture, array_view) = Self::create_array(
            device,
            self.label,
            old.format,
            old.width,
            old.height,
            old.mip_level_count,
            capacity,
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("texture array grow"),
        });
        for layer in 0..old.used {
            for mip_level in 0..old.mip_level_count {
                encoder.copy_texture_to_texture(
                    wgpu::TexelCopyTextureInfo {
                        texture: &old.texture,
                        mip_level,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::TexelCopyTextureInfo {
                        texture: &texture,
                        mip_level,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer,
                        },
                        aspect: wgpu::TextureAspect::All,
                    },
                    wgpu::Extent3d {
                        width: (old.width >> mip_level).max(1),
                        height: (old.height >> mip_level).max(1),
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
        // Ordered after everything already queued; frames still reading the old
        // array keep it alive through their bind groups.
        queue.submit([encoder.finish()]);
        let old = &mut self.classes[index];
        old.texture = texture;
        old.array_view = array_view;
        old.capacity = capacity;
        old.layer_views.clear();
        self.generation += 1;
        Ok(())
    }
}

/// Mip levels a compressed class can carry: wgpu texture copies address
/// whole 4×4 blocks only, so the chain is truncated where a level's
/// dimensions stop being block-aligned (a 1024² chain keeps 9 levels, down
/// to 4×4; the sub-block tail stays in the file, unused). Always ≥ 1.
pub(crate) fn compressed_mip_levels(width: u32, height: u32) -> u32 {
    let levels = (0..crate::renderer::texture_mip_levels(width, height))
        .take_while(|level| {
            (width >> level) % CompressedFormat::BLOCK_TEXELS == 0
                && (height >> level) % CompressedFormat::BLOCK_TEXELS == 0
        })
        .count();
    levels.max(1) as u32
}

/// Mip-chain shape check of a compressed payload: whole 4×4-block dimensions
/// (wgpu copies address whole blocks only), one level per halving step down
/// to 1×1, each the exact 4×4-block footprint of its size.
fn validate_compressed_levels(
    width: u32,
    height: u32,
    levels: &[Vec<u8>],
) -> Result<(), TextureArrayError> {
    if width % CompressedFormat::BLOCK_TEXELS != 0 || height % CompressedFormat::BLOCK_TEXELS != 0 {
        return Err(TextureArrayError::BlockAlignment { width, height });
    }
    let expected_levels = crate::renderer::texture_mip_levels(width, height);
    if levels.len() as u32 != expected_levels {
        return Err(TextureArrayError::LevelCount {
            width,
            height,
            expected: expected_levels,
            got: levels.len() as u32,
        });
    }
    for (level, data) in levels.iter().enumerate() {
        let expected = CompressedImage::level_bytes(width, height, level as u32);
        if data.len() != expected {
            return Err(TextureArrayError::LevelSize {
                level: level as u32,
                expected,
                got: data.len(),
            });
        }
    }
    Ok(())
}

/// Bytes of one layer of a class including its full mip chain: RGBA8 texels
/// or 4×4 compressed blocks, whichever the class stores.
fn layer_chain_bytes(compressed: Option<CompressedFormat>, width: u32, height: u32) -> u64 {
    // One halving step of the chain: RGBA8 texels, or 4×4 blocks covering
    // the ceil-rounded texel rectangle, 16 bytes each.
    let step_bytes = |w: u32, h: u32| -> u64 {
        match compressed {
            None => u64::from(w * h) * 4,
            Some(_) => {
                u64::from(w.div_ceil(CompressedFormat::BLOCK_TEXELS))
                    * u64::from(h.div_ceil(CompressedFormat::BLOCK_TEXELS))
                    * CompressedFormat::BLOCK_BYTES as u64
            }
        }
    };
    // Compressed arrays stop at the last block-aligned level (the sub-block
    // tail cannot be uploaded; `compressed_mip_levels`).
    let keep_level = |w: u32, h: u32| match compressed {
        None => true,
        Some(_) => {
            w % CompressedFormat::BLOCK_TEXELS == 0 && h % CompressedFormat::BLOCK_TEXELS == 0
        }
    };
    let mut bytes = 0u64;
    let (mut w, mut h) = (width, height);
    loop {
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
}

#[cfg(test)]
mod tests {
    use super::{
        layer_chain_bytes, pack_slot, slot_class, slot_layer, validate_compressed_levels,
        with_linear_filter, TextureArrayError, TextureArrayPool, FILTER_LINEAR_BIT, LAYER_MASK,
        MAX_SIZE_CLASSES,
    };
    use deerpunk_engine_common::MeshTexture;
    use deerpunk_engine_common::texture_image::{CompressedFormat, CompressedImage};

    #[test]
    fn slot_round_trips_class_and_layer() {
        for class in 0..MAX_SIZE_CLASSES {
            for layer in [0, 1, 15, LAYER_MASK] {
                let slot = pack_slot(class, layer).0;
                assert_eq!(slot_class(slot), class);
                assert_eq!(slot_layer(slot), layer);
            }
        }

        // The filter flag rides in bit 15 and leaves class and layer readable.
        for class in 0..MAX_SIZE_CLASSES {
            for layer in [0, 1, LAYER_MASK] {
                let slot = with_linear_filter(pack_slot(class, layer)).0;
                assert_ne!(slot & FILTER_LINEAR_BIT, 0);
                assert_eq!(slot_class(slot), class);
                assert_eq!(slot_layer(slot), layer);
            }
        }
    }

    /// Slot 0 is the pool default: class 0, layer 0.
    #[test]
    fn white_slot_is_the_first_default_layer() {
        assert_eq!(slot_class(deerpunk_engine_common::MeshTexture::WHITE.0), 0);
        assert_eq!(slot_layer(deerpunk_engine_common::MeshTexture::WHITE.0), 0);
    }

    #[test]
    fn layer_chain_bytes_sums_every_level() {
        assert_eq!(layer_chain_bytes(None, 1, 1), 4);
        // 4x4 + 2x2 + 1x1 = 21 texels.
        assert_eq!(layer_chain_bytes(None, 4, 4), 21 * 4);
        // Non-square levels clamp each axis separately: 2x1 then 1x1.
        assert_eq!(layer_chain_bytes(None, 2, 1), (2 + 1) * 4);
        // Compressed: blocks per level; the chain stops at the last
        // block-aligned level (4×4 keeps only mip 0).
        assert_eq!(layer_chain_bytes(Some(CompressedFormat::Astc4x4), 4, 4), 16);
        // 1024²: nine block-aligned levels (1024² … 4×4), 87381 blocks total.
        assert_eq!(
            layer_chain_bytes(Some(CompressedFormat::Bc7), 1024, 1024),
            87381 * 16
        );
    }

    /// A compressed payload must be the full chain with exact 4×4-block
    /// level sizes; the typed errors name the expectation.
    #[test]
    fn compressed_levels_validate_against_the_chain() {
        let level = |w: u32, h: u32| vec![0u8; CompressedImage::level_bytes(w, h, 0)];
        // Full chain of a 4×4 image: three 16-byte levels.
        let chain = vec![level(4, 4), level(2, 2), level(1, 1)];
        validate_compressed_levels(4, 4, &chain).expect("full chain is valid");

        let short: Vec<Vec<u8>> = chain[..2].to_vec();
        assert_eq!(
            validate_compressed_levels(4, 4, &short),
            Err(super::TextureArrayError::LevelCount {
                width: 4,
                height: 4,
                expected: 3,
                got: 2
            })
        );

        let mut truncated = chain.clone();
        truncated[1].pop();
        assert!(matches!(
            validate_compressed_levels(4, 4, &truncated),
            Err(super::TextureArrayError::LevelSize { level: 1, .. })
        ));

        // The upload path rejects sizes that are not whole blocks before any
        // GPU call (wgpu copies address whole blocks only).
        assert_eq!(
            validate_compressed_levels(1024, 683, &[level(1024, 683)]),
            Err(super::TextureArrayError::BlockAlignment {
                width: 1024,
                height: 683
            })
        );
    }

    /// The property-name → role mapping decides which GPU array a material
    /// samples; a wrong role is a visible bug.
    #[test]
    fn prop_name_maps_to_role_array() {
        use super::TextureRole;
        assert_eq!(TextureRole::from_prop_name("_BaseMap"), TextureRole::Albedo);
        assert_eq!(
            TextureRole::from_prop_name("_NormalMap"),
            TextureRole::Normal
        );
        assert_eq!(TextureRole::from_prop_name("_ORMMap"), TextureRole::Orm);
        assert_eq!(
            TextureRole::from_prop_name("_EmissionMap"),
            TextureRole::Emissive
        );
        // Unknown property names fall back to albedo.
        assert_eq!(
            TextureRole::from_prop_name("_Emission"),
            TextureRole::Albedo
        );
        assert_eq!(TextureRole::from_prop_name(""), TextureRole::Albedo);
    }

    /// Shaders index the binding arrays with the packed class id: their length
    /// must be the pool's class capacity.
    #[test]
    fn size_classes_match_shader_sources() {
        let include =
            deerpunk_engine_common::resource::internal_asset("shaders/inc/texture_set.wgsl")
                .expect("texture set include is embedded");
        let lengths: Vec<u32> = include
            .lines()
            .filter(|line| line.contains("binding_array<"))
            .filter_map(|line| line.split(',').nth(1))
            .map(|size| {
                let digits: String = size.chars().filter(char::is_ascii_digit).collect();
                digits
                    .parse()
                    .expect("binding array length is an integer literal")
            })
            .collect();
        assert_eq!(lengths, vec![MAX_SIZE_CLASSES; 4], "{include}");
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

    /// wgpu format a pool with `srgb` storage uses for a compressed class
    /// (mirror of `TextureArrayPool::class_format` for assertions).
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
            (CompressedFormat::Bc7, false) => wgpu::TextureFormat::Bc7RgbaUnorm,
            (CompressedFormat::Bc7, true) => wgpu::TextureFormat::Bc7RgbaUnormSrgb,
        }
    }

    /// A compressed upload lands in its own `(format, size)` class next to
    /// the RGBA8 classes of the same pool, with the pool's sRGB-ness applied
    /// (sRGB pool → the sRGB compressed format), and the tightly packed
    /// level writes pass wgpu validation — including class growth. Skipped
    /// without an adapter that supports BC7 or ASTC 4×4.
    #[test]
    fn compressed_upload_gets_its_own_class() {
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
                "texture_array::compressed_upload_gets_its_own_class: no GPU adapter, skipped"
            );
            return;
        };
        // Only create arrays for formats the adapter actually binds.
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
            eprintln!("compressed_upload_gets_its_own_class: adapter supports neither BC7 nor ASTC 4×4, skipped");
            return;
        };
        // The device must enable the compression feature, like the renderer
        // does (`gpu.rs`); `upload_compressed` checks `device.features()`.
        let features = TextureArrayPool::compression_feature(format);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: features,
            ..Default::default()
        }))
        .expect("test device");
        // The pool keeps its RGBA8 base; the compressed class derives its
        // sRGB-ness from it.
        let mut pool = TextureArrayPool::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8UnormSrgb,
            "test",
            [255; 4],
        );
        let chain = |size: u32| {
            (0..CompressedImage::level_count(size, size))
                .map(|level| vec![0xABu8; CompressedImage::level_bytes(size, size, level)])
                .collect::<Vec<_>>()
        };
        // Fill the 4×4 compressed class beyond its initial capacity so the
        // growth path is exercised for compressed classes too.
        let mut slots = Vec::new();
        for _ in 0..20u32 {
            slots.push(
                pool.upload_compressed(&device, &queue, format, 4, 4, &chain(4))
                    .expect("compressed upload"),
            );
        }
        let rgba = vec![7u8; 8 * 8 * 4];
        let rgba_slot = pool
            .upload(&device, &queue, 8, 8, &rgba)
            .expect("rgba upload");

        // Compressed class next to the default and the RGBA class.
        let compressed_class = slot_class(slots[0].0) as usize;
        assert_eq!(pool.classes.len(), 3);
        assert_eq!(pool.classes[compressed_class].compressed, Some(format));
        assert_eq!(
            pool.classes[compressed_class].format,
            pool_compressed_format(format, true),
            "the sRGB pool stores compressed colour blocks in the sRGB format"
        );
        assert!(pool.classes[compressed_class].capacity >= 20, "class grew");
        assert_eq!(
            pool.classes[slot_class(rgba_slot.0) as usize].compressed,
            None
        );
        // Slots stay stable: compressed layers pack in upload order.
        for (i, slot) in slots.iter().enumerate() {
            assert_eq!(slot_class(slot.0), compressed_class as u32);
            assert_eq!(slot_layer(slot.0), i as u32);
        }
        // Allocated bytes account for the compressed block footprint (the
        // 4×4 class carries only mip 0; the sub-block tail is not writable).
        let expected = u64::from(pool.classes[compressed_class].capacity) * 16;
        assert!(
            pool.allocated_bytes() >= expected,
            "compressed bytes counted: {} >= {expected}",
            pool.allocated_bytes()
        );
    }

    /// Every mip level of a compressed chain lands byte-exact in its array
    /// layer: the 64² chain covers all three write layouts (tight 256-multiple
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
            eprintln!("texture_array::compressed_mip_chain_roundtrips: no GPU adapter, skipped");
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
            eprintln!("compressed_mip_chain_roundtrips: adapter supports neither BC7 nor ASTC 4×4, skipped");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: TextureArrayPool::compression_feature(format),
            ..Default::default()
        }))
        .expect("test device");
        let mut pool = TextureArrayPool::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            "test",
            [255; 4],
        );
        const SIZE: u32 = 64;
        // Distinct bytes per level and row, so a wrong pitch or offset shows.
        let levels: Vec<Vec<u8>> = (0..CompressedImage::level_count(SIZE, SIZE))
            .map(|level| {
                let bytes = CompressedImage::level_bytes(SIZE, SIZE, level);
                (0..bytes)
                    .map(|i| (level as u8 * 37 + (i / 16) as u8) | 0x01)
                    .collect()
            })
            .collect();
        let slot = pool
            .upload_compressed(&device, &queue, format, SIZE, SIZE, &levels)
            .expect("compressed upload");
        let class = slot_class(slot.0) as usize;
        let class = &pool.classes[class];
        assert_eq!(
            class.mip_level_count as usize,
            super::compressed_mip_levels(SIZE, SIZE) as usize
        );
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("compressed roundtrip"),
        });
        let pitch = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
        let readback: Vec<wgpu::Buffer> = levels[..class.mip_level_count as usize]
            .iter()
            .enumerate()
            .map(|(level, data)| {
                let blocks_y = ((SIZE >> level) / CompressedFormat::BLOCK_TEXELS) as u64;
                let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("roundback"),
                    size: u64::from(pitch) * blocks_y,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                encoder.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo {
                        texture: &class.texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: slot_layer(slot.0),
                        },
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
            let tight_pitch = ((SIZE >> level) / CompressedFormat::BLOCK_TEXELS) as usize
                * CompressedFormat::BLOCK_BYTES;
            for (row, source) in data.chunks_exact(tight_pitch).enumerate() {
                let got = &bytes[row * pitch as usize..row * pitch as usize + tight_pitch];
                assert_eq!(got, source, "level {level} row {row}");
            }
        }
    }

    /// `rewrite_rgba` lands the new pixels byte-exact in every mip level of
    /// the same layer, keeps the slot identity, and refuses the default
    /// slot, unknown slots, size changes and released layers.
    #[test]
    fn rewrite_rgba_updates_layer_in_place() {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
        let Some(adapter) =
            pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::LowPower,
                compatible_surface: None,
                ..Default::default()
            }))
            .ok()
        else {
            eprintln!("texture_array::rewrite_rgba_updates_layer_in_place: no GPU adapter, skipped");
            return;
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default()))
            .expect("test device");
        let mut pool = TextureArrayPool::new(
            &device,
            &queue,
            wgpu::TextureFormat::Rgba8Unorm,
            "test",
            [255; 4],
        );
        const SIZE: u32 = 8;
        let initial: Vec<u8> = (0..(SIZE * SIZE * 4) as usize).map(|i| (i * 7 + 3) as u8).collect();
        let slot = pool
            .upload(&device, &queue, SIZE, SIZE, &initial)
            .expect("upload");
        let (class, layer) = (slot_class(slot.0), slot_layer(slot.0));

        let updated: Vec<u8> = (0..(SIZE * SIZE * 4) as usize)
            .map(|i| (i * 13 + 200) as u8)
            .collect();
        pool.rewrite_rgba(&queue, slot, SIZE, SIZE, &updated)
            .expect("rewrite");
        // The slot identity is untouched: same class, same layer.
        assert_eq!(slot_class(slot.0), class);
        assert_eq!(slot_layer(slot.0), layer);

        // Every mip level of the layer holds the rewritten chain, byte-exact.
        let expected = crate::renderer::build_rgba_mipmap_chain(&updated, SIZE, SIZE);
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
                        texture: &pool.classes[class as usize].texture,
                        mip_level: level as u32,
                        origin: wgpu::Origin3d {
                            x: 0,
                            y: 0,
                            z: layer,
                        },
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
        for (level, (w, h, data)) in expected.iter().enumerate() {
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

        // Refusals: the default slot, unknown slots, size changes…
        assert!(matches!(
            pool.rewrite_rgba(&queue, MeshTexture::WHITE, SIZE, SIZE, &updated),
            Err(TextureArrayError::UnknownSlot { .. })
        ));
        assert!(matches!(
            pool.rewrite_rgba(&queue, MeshTexture(0xbeef), SIZE, SIZE, &updated),
            Err(TextureArrayError::UnknownSlot { .. })
        ));
        assert!(matches!(
            pool.rewrite_rgba(&queue, slot, SIZE, SIZE + 1, &updated),
            Err(TextureArrayError::SizeMismatch { .. })
        ));
        // …and a released layer is no longer rewritable.
        assert!(pool.release_layer(slot));
        assert!(matches!(
            pool.rewrite_rgba(&queue, slot, SIZE, SIZE, &updated),
            Err(TextureArrayError::UnknownSlot { .. })
        ));
    }
}
