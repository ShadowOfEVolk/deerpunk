//! Texture arrays: every mesh texture is one layer of a `texture_2d_array`.
//!
//! Textures of equal size form a *size class*; each class is one array texture.
//! A [`MeshTexture`] slot packs the class (index into the shader's
//! `binding_array` of classes) and the array layer, so a material row alone
//! tells the shader which layer to sample — the mesh pass binds one texture
//! set for the whole pass instead of one bind group per material.
//!
//! Layers are never released: a slot stays valid for the renderer's lifetime.

use std::collections::HashMap;

use deerpunk_engine_common::MeshTexture;

/// Size classes one pool can hold. Mirrors the `binding_array` lengths in
/// `internal://shaders/inc/texture_set.wgsl` and in the engine error shader;
/// `size_classes_match_shader_sources` keeps the three in sync.
pub const MAX_SIZE_CLASSES: u32 = 8;

/// Layers a class starts with. A full class is recreated with twice as many.
const INITIAL_LAYERS: u32 = 16;

/// Array-layer bits of a slot; the class id takes the bits above.
const LAYER_BITS: u32 = 16;
const LAYER_MASK: u32 = (1 << LAYER_BITS) - 1;

/// Class 0 holds 1×1 textures; its layer 0 is the pool default ([`MeshTexture::WHITE`]).
const DEFAULT_CLASS: u32 = 0;
const DEFAULT_SIZE: u32 = 1;

/// Texture set a material texture belongs to.
///
/// Albedo is color (sRGB storage, decoded by the sampler). Normal and ORM maps
/// are data and live in linear arrays so the sampler returns the stored bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureRole {
    Albedo,
    Normal,
    Orm,
}

impl TextureRole {
    /// Array a material texture property uploads into, by PBR convention:
    /// `_NormalMap` and `_ORMMap` are data arrays; `_BaseMap` and any other
    /// property name are color data.
    pub fn from_prop_name(name: &str) -> Self {
        match name {
            "_NormalMap" => Self::Normal,
            "_ORMMap" => Self::Orm,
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
        }
    }
}

/// One array texture: every layer has the same size and mip chain.
struct TextureClass {
    width: u32,
    height: u32,
    mip_level_count: u32,
    /// Array layers of `texture`; grows by doubling.
    capacity: u32,
    /// Layers `[0, used)` hold an uploaded texture. Never shrinks.
    used: u32,
    texture: wgpu::Texture,
    /// Whole array; bound into the texture set.
    array_view: wgpu::TextureView,
    /// Single-layer `texture_2d` views by slot, for consumers outside the
    /// texture set (particles). Cleared when the array is recreated.
    layer_views: HashMap<u32, wgpu::TextureView>,
}

/// All textures of one [`TextureRole`], grouped by size.
pub struct TextureArrayPool {
    format: wgpu::TextureFormat,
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
        let mut pool = Self {
            format,
            label,
            max_array_layers: device.limits().max_texture_array_layers,
            classes: Vec::new(),
            generation: 0,
        };
        let default = pool.create_class(device, DEFAULT_SIZE, DEFAULT_SIZE);
        pool.classes.push(default);
        pool.generation += 1;
        let slot = pool
            .write_layer(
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
        let class = match self.class_index(width, height) {
            Some(index) => index,
            None => {
                if self.classes.len() >= MAX_SIZE_CLASSES as usize {
                    return Err(TextureArrayError::SizeClassLimit { width, height });
                }
                self.classes.push(self.create_class(device, width, height));
                self.generation += 1;
                self.classes.len() - 1
            }
        };
        self.write_layer(device, queue, class, width, height, pixels)
    }

    /// Classes in use (each one entry of the shader binding array).
    pub fn class_count(&self) -> usize {
        self.classes.len()
    }

    /// Uploaded layers across all classes, defaults included.
    pub fn layer_count(&self) -> usize {
        self.classes.iter().map(|c| c.used as usize).sum()
    }

    /// Bytes reserved by the array textures (every layer and mip level).
    pub fn allocated_bytes(&self) -> u64 {
        self.classes
            .iter()
            .map(|c| u64::from(c.capacity) * mip_chain_bytes(c.width, c.height))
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

    fn class_index(&self, width: u32, height: u32) -> Option<usize> {
        self.classes
            .iter()
            .position(|c| c.width == width && c.height == height)
    }

    fn create_class(&self, device: &wgpu::Device, width: u32, height: u32) -> TextureClass {
        let mip_level_count = crate::renderer::texture_mip_levels(width, height);
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(self.label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: INITIAL_LAYERS.min(self.max_array_layers),
            },
            mip_level_count,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.format,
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
        TextureClass {
            width,
            height,
            mip_level_count,
            capacity: INITIAL_LAYERS.min(self.max_array_layers),
            used: 0,
            texture,
            array_view,
            layer_views: HashMap::new(),
        }
    }

    /// Upload into the next free layer of `class`, growing the array when full.
    fn write_layer(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        class: usize,
        width: u32,
        height: u32,
        pixels: &[u8],
    ) -> Result<MeshTexture, TextureArrayError> {
        if self.classes[class].used == self.classes[class].capacity {
            self.grow_class(device, queue, class)?;
        }
        let class_index = class;
        let class = &mut self.classes[class];
        let layer = class.used;
        class.used += 1;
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
        Ok(pack_slot(class_index as u32, layer))
    }

    /// Recreate the class array with twice the layers and copy every live
    /// layer (all mip levels) over on the GPU. No CPU copy of the pixels is kept.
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
        let grown = TextureClass {
            capacity: (old.capacity * 2).min(self.max_array_layers),
            ..self.create_class(device, old.width, old.height)
        };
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
                        texture: &grown.texture,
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
        self.generation += 1;
        self.classes[index] = grown;
        Ok(())
    }
}

/// Bytes of one RGBA8 layer including its full mip chain.
fn mip_chain_bytes(width: u32, height: u32) -> u64 {
    let mut bytes = 0u64;
    let (mut w, mut h) = (width, height);
    loop {
        bytes += u64::from(w) * u64::from(h) * 4;
        if w == 1 && h == 1 {
            return bytes;
        }
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
}

#[cfg(test)]
mod tests {
    use super::{mip_chain_bytes, pack_slot, slot_class, slot_layer, LAYER_MASK, MAX_SIZE_CLASSES};

    #[test]
    fn slot_round_trips_class_and_layer() {
        for class in 0..MAX_SIZE_CLASSES {
            for layer in [0, 1, 15, LAYER_MASK] {
                let slot = pack_slot(class, layer).0;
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
    fn mip_chain_bytes_sums_every_level() {
        assert_eq!(mip_chain_bytes(1, 1), 4);
        // 4x4 + 2x2 + 1x1 = 21 texels.
        assert_eq!(mip_chain_bytes(4, 4), 21 * 4);
        // Non-square levels clamp each axis separately: 2x1 then 1x1.
        assert_eq!(mip_chain_bytes(2, 1), (2 + 1) * 4);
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
        assert_eq!(lengths, vec![MAX_SIZE_CLASSES; 3], "{include}");
    }
}
