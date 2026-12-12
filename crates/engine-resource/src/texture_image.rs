//! Texture payload types the resource layer serves to the renderer: CPU
//! pixels, GPU-compressed blocks, and either of the two.

#[derive(Clone)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
    /// Upper bound on the mip chain the GPU upload may generate: the texture
    /// carries at most this many levels (always including the base level).
    /// `None` = the full chain down to 1×1.
    ///
    /// Set by producers whose consumer samples at an explicit LOD (e.g. the
    /// BSP lightmap atlas, sampled at LOD 0 by the brush shader): levels the
    /// sampler can never select are pure VRAM and upload-time waste. The
    /// colour space declared by the `TextureImage` variant is unaffected.
    pub max_mips: Option<u32>,
}

/// GPU block-compressed pixel format of a [`CompressedImage`].
///
/// Colour interpretation (sRGB vs linear) is the consumer's decision — the
/// same blocks upload into an sRGB albedo array or a linear data array — so
/// it is not part of the file format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompressedFormat {
    /// BC1 / DXT1 (desktop): RGB with 1-bit punch-through alpha, 8 bytes
    /// per 4×4 block — half the bytes of BC7. The runtime choice for
    /// fully opaque textures.
    Bc1,
    /// BC3 / DXT5 (desktop): RGB plus interpolated alpha, 16 bytes per
    /// 4×4 block. The runtime choice for textures with alpha.
    Bc3,
    /// ASTC 4×4 (Metal / Apple GPUs and most mobile GPUs).
    Astc4x4,
    /// BC7 (desktop DX12 / Vulkan GPUs).
    Bc7,
}

impl CompressedFormat {
    /// Every supported format compresses 4×4-texel blocks.
    pub const BLOCK_TEXELS: u32 = 4;

    /// Bytes of one compressed 4×4 block (BC1 is the odd one out with 8).
    pub fn block_bytes(self) -> usize {
        match self {
            Self::Bc1 => 8,
            Self::Bc3 | Self::Astc4x4 | Self::Bc7 => 16,
        }
    }

    /// Short name for logs and asset listings.
    pub fn name(self) -> &'static str {
        match self {
            Self::Bc1 => "bc1",
            Self::Bc3 => "bc3",
            Self::Astc4x4 => "astc4x4",
            Self::Bc7 => "bc7",
        }
    }
}

/// Block-compressed image with a pre-baked mip chain: uploads to a GPU
/// texture without any CPU decode. Produced by the KTX2 reader
/// (`engine-gltf/src/ktx2.rs`) and consumed by the texture pool
/// (`engine-renderer/src/texture_pool.rs`).
#[derive(Clone, Debug)]
pub struct CompressedImage {
    pub format: CompressedFormat,
    pub width: u32,
    pub height: u32,
    /// Full mip chain, level 0 first, down to 1×1: level `i` holds exactly
    /// [`CompressedImage::level_bytes`]`(width, height, i)` bytes.
    pub levels: Vec<Vec<u8>>,
}

impl CompressedImage {
    /// Bytes of mip level `i` of a `width`×`height` compressed image
    /// (levels halve each axis, clamped at 1; every format is 4×4 blocks).
    pub fn level_bytes(format: CompressedFormat, width: u32, height: u32, level: u32) -> usize {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        (w.div_ceil(CompressedFormat::BLOCK_TEXELS) as usize)
            * (h.div_ceil(CompressedFormat::BLOCK_TEXELS) as usize)
            * format.block_bytes()
    }

    /// Levels of the full mip chain down to 1×1.
    pub fn level_count(width: u32, height: u32) -> u32 {
        width.max(height).max(1).ilog2() + 1
    }

    /// Check the mip chain against the declared dimensions: one level per
    /// step down to 1×1, each the exact 4×4-block footprint of its size.
    pub fn validate(&self) -> Result<(), String> {
        if self.width == 0 || self.height == 0 {
            return Err(format!("empty dimensions {}x{}", self.width, self.height));
        }
        let expected_levels = Self::level_count(self.width, self.height);
        if self.levels.len() as u32 != expected_levels {
            return Err(format!(
                "{}x{} needs {expected_levels} mip levels, got {}",
                self.width,
                self.height,
                self.levels.len()
            ));
        }
        for (level, data) in self.levels.iter().enumerate() {
            let expected = Self::level_bytes(self.format, self.width, self.height, level as u32);
            if data.len() != expected {
                return Err(format!(
                    "mip level {level} holds {} bytes, expected {expected}",
                    data.len()
                ));
            }
        }
        Ok(())
    }

    /// Total payload bytes across the chain (for logs and asset listings).
    pub fn payload_bytes(&self) -> usize {
        self.levels.iter().map(|level| level.len()).sum()
    }
}

/// Texture payload the engine's resource layer serves: decoded RGBA8 or
/// GPU-ready compressed blocks. One type for every texture-producing
/// loader, so the renderer's texture resolver handles a single resource
/// type instead of one per pixel format.
#[derive(Clone)]
pub enum TextureImage {
    /// RGBA8 colour: uploads into the sRGB pool class (the consumer may
    /// still decide otherwise — the property it is referenced under wins
    /// for payloads that do not declare, mirroring [`CompressedImage`]).
    Rgba(RgbaImage),
    /// RGBA8 declared as **linear data** (lightmap atlases, style tables,
    /// masks): uploads into the linear pool class regardless of the
    /// material property it is referenced under.
    RgbaLinear(RgbaImage),
    Compressed(CompressedImage),
}

impl TextureImage {
    pub fn width(&self) -> u32 {
        match self {
            Self::Rgba(img) | Self::RgbaLinear(img) => img.width,
            Self::Compressed(img) => img.width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            Self::Rgba(img) | Self::RgbaLinear(img) => img.height,
            Self::Compressed(img) => img.height,
        }
    }

    /// Source payload bytes (for upload logs).
    pub fn payload_bytes(&self) -> usize {
        match self {
            Self::Rgba(img) | Self::RgbaLinear(img) => img.pixels.len(),
            Self::Compressed(img) => img.payload_bytes(),
        }
    }
}

impl RgbaImage {
    /// `(width, height)`.
    pub fn dims(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// 1×1 solid color (cached well via `texgen://` presets).
    pub fn solid(rgba: [u8; 4]) -> Self {
        Self {
            width: 1,
            height: 1,
            pixels: rgba.to_vec(),
            max_mips: None,
        }
    }

    pub fn magenta(w: u32, h: u32) -> Self {
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for i in 0..(w * h) as usize {
            pixels[i * 4] = 255;
            pixels[i * 4 + 1] = 0;
            pixels[i * 4 + 2] = 255;
            pixels[i * 4 + 3] = 255;
        }
        Self {
            width: w,
            height: h,
            pixels,
            max_mips: None,
        }
    }

    pub fn checker(w: u32, h: u32) -> Self {
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let c = if ((x / 8) ^ (y / 8)) & 1 == 0 {
                    200
                } else {
                    40
                };
                let i = ((y * w + x) * 4) as usize;
                pixels[i] = c;
                pixels[i + 1] = 40;
                pixels[i + 2] = c;
                pixels[i + 3] = 255;
            }
        }
        Self {
            width: w,
            height: h,
            pixels,
            max_mips: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{CompressedFormat, CompressedImage};

    /// Level sizes follow the halving chain; 4×4 blocks quantize small
    /// levels up to one block. BC1 blocks are half the bytes of the others.
    #[test]
    fn level_bytes_follow_the_block_chain() {
        // 1024²: level 0 is 256×256 blocks, level 10 is one 1×1 block.
        assert_eq!(
            CompressedImage::level_bytes(CompressedFormat::Astc4x4, 1024, 1024, 0),
            256 * 256 * 16
        );
        assert_eq!(
            CompressedImage::level_bytes(CompressedFormat::Astc4x4, 1024, 1024, 10),
            16
        );
        // Non-multiple-of-4 dimensions ceil to whole blocks.
        assert_eq!(
            CompressedImage::level_bytes(CompressedFormat::Bc7, 1024, 683, 0),
            256 * 171 * 16
        );
        // BC1 is 8 bytes per block.
        assert_eq!(
            CompressedImage::level_bytes(CompressedFormat::Bc1, 512, 512, 0),
            128 * 128 * 8
        );
        assert_eq!(
            CompressedImage::level_bytes(CompressedFormat::Bc1, 4, 4, 2),
            8
        );
    }

    /// The chain is full down to 1×1 and matches the renderer's mip count
    /// formula (`texture_mip_levels`: `max(w, h).ilog2() + 1`); a drift
    /// between the two would make every compressed upload fail validation.
    #[test]
    fn level_count_matches_the_renderer_mip_count() {
        for size in [1u32, 2, 3, 4, 5, 8, 16, 1024, 1023, 2048] {
            let (w, h) = (size, (size / 2).max(1));
            assert_eq!(
                CompressedImage::level_count(w, h),
                w.max(h).max(1).ilog2() + 1,
                "{w}x{h}"
            );
        }
    }

    /// A correct chain validates; wrong counts and truncated levels don't.
    #[test]
    fn validate_checks_chain_shape() {
        let image = |width, height| CompressedImage {
            format: CompressedFormat::Astc4x4,
            width,
            height,
            levels: (0..CompressedImage::level_count(width, height))
                .map(|level| {
                    vec![
                        0u8;
                        CompressedImage::level_bytes(
                            CompressedFormat::Astc4x4,
                            width,
                            height,
                            level,
                        )
                    ]
                })
                .collect(),
        };
        image(8, 8).validate().expect("full chain is valid");
        image(1024, 683).validate().expect("odd height is valid");

        let mut short = image(8, 8);
        short.levels.truncate(2);
        assert!(short.validate().is_err(), "truncated chain fails");

        let mut bad_level = image(8, 8);
        bad_level.levels[1].pop();
        assert!(bad_level.validate().is_err(), "short level fails");
    }
}
