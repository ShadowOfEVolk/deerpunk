//! GoldSrc WAD3 + embedded BSP miptex → RGBA8, plus the texture payload
//! types the resource layer serves to the renderer.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Clone)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

/// GPU block-compressed pixel format of a [`CompressedImage`].
///
/// Colour interpretation (sRGB vs linear) is the consumer's decision — the
/// same blocks upload into an sRGB albedo array or a linear data array — so
/// it is not part of the file format.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CompressedFormat {
    /// ASTC 4×4 (Metal / Apple GPUs and most mobile GPUs).
    Astc4x4,
    /// BC7 (desktop DX12 / Vulkan GPUs).
    Bc7,
}

impl CompressedFormat {
    /// Every supported format compresses 4×4-texel blocks.
    pub const BLOCK_TEXELS: u32 = 4;
    /// Bytes of one compressed block (all supported formats).
    pub const BLOCK_BYTES: usize = 16;

    /// Short name for logs and asset listings.
    pub fn name(self) -> &'static str {
        match self {
            Self::Astc4x4 => "astc4x4",
            Self::Bc7 => "bc7",
        }
    }
}

/// Block-compressed image with a pre-baked mip chain: uploads to a GPU
/// texture without any CPU decode. Produced by the KTX2 reader
/// (`engine-gltf/src/ktx2.rs`) and consumed by the texture arrays
/// (`engine-renderer/src/texture_array.rs`).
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
    pub fn level_bytes(width: u32, height: u32, level: u32) -> usize {
        let w = (width >> level).max(1);
        let h = (height >> level).max(1);
        (w.div_ceil(CompressedFormat::BLOCK_TEXELS) as usize)
            * (h.div_ceil(CompressedFormat::BLOCK_TEXELS) as usize)
            * CompressedFormat::BLOCK_BYTES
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
            let expected = Self::level_bytes(self.width, self.height, level as u32);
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
    Rgba(RgbaImage),
    Compressed(CompressedImage),
}

impl TextureImage {
    pub fn width(&self) -> u32 {
        match self {
            Self::Rgba(img) => img.width,
            Self::Compressed(img) => img.width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            Self::Rgba(img) => img.height,
            Self::Compressed(img) => img.height,
        }
    }

    /// Source payload bytes (for upload logs).
    pub fn payload_bytes(&self) -> usize {
        match self {
            Self::Rgba(img) => img.pixels.len(),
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
        }
    }
}

/// In-memory WAD3 texture directory (name → RGBA mip0).
pub struct WadArchive {
    textures: HashMap<String, RgbaImage>,
}

impl WadArchive {
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let data = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        Self::from_bytes(&data).map_err(|e| format!("{}: {e}", path.display()))
    }

    pub fn from_bytes(data: &[u8]) -> Result<Self, String> {
        if data.len() < 12 {
            return Err("WAD too small".into());
        }
        let magic = &data[0..4];
        if magic != b"WAD2" && magic != b"WAD3" {
            return Err(format!("bad WAD magic {:?}", magic));
        }
        let numlumps = i32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let infotableofs = i32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let mut textures = HashMap::new();
        for i in 0..numlumps {
            let off = infotableofs + i * 32;
            if off + 32 > data.len() {
                break;
            }
            let filepos = i32::from_le_bytes(data[off..off + 4].try_into().unwrap()) as usize;
            let disksize = i32::from_le_bytes(data[off + 4..off + 8].try_into().unwrap()) as usize;
            let typ = data[off + 12];
            // 0x43 = miptex ('C'), 0x42 = qpic — we only want miptex
            if typ != b'C' {
                continue;
            }
            let name = cstr16(&data[off + 16..off + 32]);
            if name.is_empty() {
                continue;
            }
            let end = filepos.saturating_add(disksize).min(data.len());
            if filepos >= end {
                continue;
            }
            match decode_miptex(&data[filepos..end]) {
                Ok(img) => {
                    textures.insert(normalize_tex_name(&name), img);
                }
                Err(e) => log::debug!("[wad] skip '{name}': {e}"),
            }
        }
        Ok(Self { textures })
    }

    pub fn get(&self, name: &str) -> Option<&RgbaImage> {
        self.textures.get(&normalize_tex_name(name))
    }

    pub fn len(&self) -> usize {
        self.textures.len()
    }

    pub fn is_empty(&self) -> bool {
        self.textures.is_empty()
    }
}

/// Search gamedir (and optional explicit wad list from worldspawn) for textures.
pub struct WadSet {
    archives: Vec<WadArchive>,
}

impl WadSet {
    pub fn from_gamedir(gamedir: &Path, wad_names: &[String]) -> Self {
        let mut paths: Vec<PathBuf> = Vec::new();
        for w in wad_names {
            let w = w.trim().trim_end_matches(';');
            if w.is_empty() {
                continue;
            }
            let name = Path::new(w)
                .file_name()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| w.to_string());
            let p = gamedir.join(&name);
            if p.is_file() {
                paths.push(p);
            }
        }
        // Always try common gamedir wads.
        for name in ["darkdemo.wad", "gfx.wad", "decals.wad", "halflife.wad"] {
            let p = gamedir.join(name);
            if p.is_file() && !paths.iter().any(|x| x == &p) {
                paths.push(p);
            }
        }
        if let Ok(rd) = std::fs::read_dir(gamedir) {
            for e in rd.flatten() {
                let p = e.path();
                if p.extension()
                    .and_then(|x| x.to_str())
                    .map(|x| x.eq_ignore_ascii_case("wad"))
                    == Some(true)
                    && !paths.iter().any(|x| x == &p)
                {
                    paths.push(p);
                }
            }
        }
        let mut archives = Vec::new();
        for p in &paths {
            match WadArchive::load_file(p) {
                Ok(a) => {
                    log::info!("[wad] loaded {} ({} textures)", p.display(), a.len());
                    archives.push(a);
                }
                Err(e) => log::warn!("[wad] {e}"),
            }
        }
        Self { archives }
    }

    pub fn get(&self, name: &str) -> Option<&RgbaImage> {
        for a in &self.archives {
            if let Some(img) = a.get(name) {
                return Some(img);
            }
        }
        None
    }
}

pub fn normalize_tex_name(name: &str) -> String {
    name.split('\0')
        .next()
        .unwrap_or(name)
        .trim()
        .to_ascii_lowercase()
}

fn cstr16(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

/// Decode a HL miptex blob (embedded in BSP or WAD lump) to RGBA8 mip0.
pub fn decode_miptex(data: &[u8]) -> Result<RgbaImage, String> {
    if data.len() < 40 {
        return Err("miptex header too small".into());
    }
    let name = cstr16(&data[0..16]);
    let width = u32::from_le_bytes(data[16..20].try_into().unwrap());
    let height = u32::from_le_bytes(data[20..24].try_into().unwrap());
    let offset0 = u32::from_le_bytes(data[24..28].try_into().unwrap()) as usize;
    if width == 0 || height == 0 || width > 2048 || height > 2048 {
        return Err(format!("bad size {width}x{height}"));
    }
    if offset0 == 0 {
        return Err("external miptex (no pixels)".into());
    }
    let mip0_len = (width * height) as usize;
    let mip0_end = offset0.checked_add(mip0_len).ok_or("mip0 overflow")?;
    if mip0_end > data.len() {
        return Err("mip0 out of range".into());
    }
    let indices = &data[offset0..mip0_end];

    // Palette sits after all 4 mips.
    let mut pal_off = offset0;
    let mut w = width;
    let mut h = height;
    for _ in 0..4 {
        pal_off += (w * h) as usize;
        w = (w / 2).max(1);
        h = (h / 2).max(1);
    }
    if pal_off + 2 + 768 > data.len() {
        // Some WADs store only 256*3 without count — try that.
        if pal_off + 768 <= data.len() {
            return indices_to_rgba(indices, width, height, &data[pal_off..pal_off + 768], &name);
        }
        return Err("palette missing".into());
    }
    let ncolors = u16::from_le_bytes(data[pal_off..pal_off + 2].try_into().unwrap()) as usize;
    let pal_bytes = ncolors
        .saturating_mul(3)
        .max(768)
        .min(data.len() - (pal_off + 2));
    let palette = &data[pal_off + 2..pal_off + 2 + pal_bytes];
    indices_to_rgba(indices, width, height, palette, &name)
}

fn indices_to_rgba(
    indices: &[u8],
    width: u32,
    height: u32,
    palette: &[u8],
    name: &str,
) -> Result<RgbaImage, String> {
    let chromakey = name.starts_with('{');
    let mut pixels = vec![0u8; indices.len() * 4];
    for (i, &idx) in indices.iter().enumerate() {
        let pi = idx as usize * 3;
        let (r, g, b, a) = if chromakey && idx == 255 {
            (0, 0, 0, 0)
        } else if pi + 2 < palette.len() {
            (palette[pi], palette[pi + 1], palette[pi + 2], 255)
        } else {
            (255, 0, 255, 255)
        };
        pixels[i * 4] = r;
        pixels[i * 4 + 1] = g;
        pixels[i * 4 + 2] = b;
        pixels[i * 4 + 3] = a;
    }
    Ok(RgbaImage {
        width,
        height,
        pixels,
    })
}

/// Parse `"wad" "a.wad;b.wad;"` from BSP entities lump.
pub fn parse_wad_list_from_entities(entities: &str) -> Vec<String> {
    for block in entities.split('{') {
        if !block.to_ascii_lowercase().contains("worldspawn") {
            continue;
        }
        // crude key scan
        let mut keys = block.split('"').filter(|s| !s.trim().is_empty());
        while let Some(k) = keys.next() {
            let k = k.trim();
            if k.eq_ignore_ascii_case("wad") {
                if let Some(v) = keys.next() {
                    return v
                        .split([';', ':'])
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                }
            }
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::{CompressedFormat, CompressedImage};

    /// Level sizes follow the halving chain; 4×4 blocks quantize small
    /// levels up to one block.
    #[test]
    fn level_bytes_follow_the_block_chain() {
        // 1024²: level 0 is 256×256 blocks, level 10 is one 1×1 block.
        assert_eq!(CompressedImage::level_bytes(1024, 1024, 0), 256 * 256 * 16);
        assert_eq!(CompressedImage::level_bytes(1024, 1024, 10), 16);
        // Non-multiple-of-4 dimensions ceil to whole blocks.
        assert_eq!(CompressedImage::level_bytes(1024, 683, 0), 256 * 171 * 16);
        // Below 4×4 every level is one block.
        assert_eq!(CompressedImage::level_bytes(4, 4, 2), 16);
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
                .map(|level| vec![0u8; CompressedImage::level_bytes(width, height, level)])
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
