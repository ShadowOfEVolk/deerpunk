//! Minimal KTX2 container reader for GPU block-compressed textures.
//!
//! Accepts the subset the asset pipeline produces
//! (`examples/showcase/prepare_bistro.py` encodes with KTX-Software's
//! `toktx`): plain (no Basis / zstd supercompression) ASTC 4×4 or BC7
//! payloads with a full mip chain. Every other `vkFormat` or supercompression
//! scheme is a clear error naming what the file carries — transcoding Basis
//! payloads is out of scope; scenes that need it keep decoding the PNG.
//!
//! KTX 2.0 spec: https://registry.khronos.org/KTX/specs/2.0/ktxspec.v2.html

use deerpunk_engine_common::texture_image::{CompressedFormat, CompressedImage};
use std::path::{Path, PathBuf};

/// KTX2 identifier: `«KTX 20»\r\n\x1A\n`.
const IDENTIFIER: [u8; 12] = [
    0xAB, b'K', b'T', b'X', b' ', b'2', b'0', 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];

/// Size of the fixed header before the level index: 12-byte identifier, 9
/// u32 fields (format/size/counts/scheme), 4 u32 index offsets/lengths and
/// 2 u64 supercompression-global-data offsets (the KTX2 spec's `sgd` fields
/// are UInt64, unlike the rest of the index).
const HEADER_BYTES: usize = 80;
/// One level-index entry: `byteOffset`, `byteLength`, `uncompressedByteLength` (u64 each).
const LEVEL_INDEX_ENTRY_BYTES: u64 = 24;

/// `VK_FORMAT_ASTC_4x4_UNORM_BLOCK` / `..._SRGB_BLOCK`.
const VK_FORMAT_ASTC_4X4_UNORM: u32 = 157;
const VK_FORMAT_ASTC_4X4_SRGB: u32 = 158;
/// `VK_FORMAT_BC7_UNORM_BLOCK` / `..._SRGB_BLOCK`.
const VK_FORMAT_BC7_UNORM: u32 = 145;
const VK_FORMAT_BC7_SRGB: u32 = 146;

/// `KTX_SS_NONE` — payload stored as-is, no Basis / zstd layer.
const SUPERCOMPRESSION_NONE: u32 = 0;

/// Name a `vkFormat` for error messages (the ones that matter most).
fn vk_format_name(vk_format: u32) -> String {
    match vk_format {
        143 => "VK_FORMAT_BC1_RGB_UNORM_BLOCK".into(),
        145 => "VK_FORMAT_BC7_UNORM_BLOCK".into(),
        146 => "VK_FORMAT_BC7_SRGB_BLOCK".into(),
        157 => "VK_FORMAT_ASTC_4x4_UNORM_BLOCK".into(),
        158 => "VK_FORMAT_ASTC_4x4_SRGB_BLOCK".into(),
        166..=186 => format!("an ETC2/EAC format (vkFormat {vk_format})"),
        147..=156 => format!("a BC compressed format (vkFormat {vk_format})"),
        _ => format!("vkFormat {vk_format}"),
    }
}

/// Map an accepted `vkFormat` to the engine format (sRGB-ness is the
/// consuming role's decision, so both transfers collapse into one variant).
fn compressed_format(vk_format: u32) -> Option<CompressedFormat> {
    match vk_format {
        VK_FORMAT_ASTC_4X4_UNORM | VK_FORMAT_ASTC_4X4_SRGB => Some(CompressedFormat::Astc4x4),
        VK_FORMAT_BC7_UNORM | VK_FORMAT_BC7_SRGB => Some(CompressedFormat::Bc7),
        _ => None,
    }
}

fn u32_at(data: &[u8], offset: usize) -> Result<u32, String> {
    let end = offset + 4;
    data.get(offset..end)
        .map(|bytes| u32::from_le_bytes(bytes.try_into().expect("4 bytes")))
        .ok_or_else(|| format!("truncated header (need bytes {offset}..{end})"))
}

fn u64_at(data: &[u8], offset: usize) -> Result<u64, String> {
    let end = offset + 8;
    data.get(offset..end)
        .map(|bytes| u64::from_le_bytes(bytes.try_into().expect("8 bytes")))
        .ok_or_else(|| format!("truncated level index (need bytes {offset}..{end})"))
}

/// Parse a KTX2 file into a [`CompressedImage`]: header, level index, and
/// one tightly packed 4×4-block span per mip level. Errors name the file's
/// format and the violated expectation; the payload itself is validated by
/// [`CompressedImage::validate`].
pub fn parse(data: &[u8]) -> Result<CompressedImage, String> {
    if data.len() < IDENTIFIER.len() || data[..IDENTIFIER.len()] != IDENTIFIER {
        return Err("not a KTX2 file (bad identifier)".into());
    }
    let vk_format = u32_at(data, 12)?;
    let type_size = u32_at(data, 16)?;
    let width = u32_at(data, 20)?;
    let height = u32_at(data, 24)?;
    let depth = u32_at(data, 28)?;
    let layer_count = u32_at(data, 32)?;
    let face_count = u32_at(data, 36)?;
    let level_count = u32_at(data, 40)?;
    let supercompression = u32_at(data, 44)?;

    let Some(format) = compressed_format(vk_format) else {
        return Err(format!(
            "vkFormat {} ({}): only ASTC 4×4 / BC7 (UNORM or SRGB) are supported; \
             transcode the file with KTX-Software's `toktx --encode astc` / `ktx transcode --target bc7`",
            vk_format,
            vk_format_name(vk_format)
        ));
    };
    if supercompression != SUPERCOMPRESSION_NONE {
        return Err(format!(
            "supercompressionScheme {supercompression} (Basis LZ / zstd); only plain \
             (KTX_SS_NONE) payloads are supported"
        ));
    }
    if type_size != 1 {
        return Err(format!(
            "typeSize {type_size}, expected 1 for block formats"
        ));
    }
    if depth != 0 {
        return Err(format!("pixelDepth {depth}: 3D textures are not supported"));
    }
    if layer_count != 0 {
        return Err(format!(
            "layerCount {layer_count}: array textures are not supported"
        ));
    }
    if face_count != 1 {
        return Err(format!(
            "faceCount {face_count}: cubemaps are not supported"
        ));
    }
    if width == 0 || height == 0 {
        return Err(format!(
            "empty dimensions {width}x{height} (pixelHeight 0 is a 1D texture: toktx writes \
             1-pixel-high images as 1D; resize to whole 4×4 blocks)"
        ));
    }
    let expected_levels = CompressedImage::level_count(width, height);
    if level_count != expected_levels {
        return Err(format!(
            "{width}x{height} needs {expected_levels} mip levels, file has {level_count} \
             (encode with --genmipmap)"
        ));
    }

    let mut levels = Vec::with_capacity(level_count as usize);
    for level in 0..level_count as usize {
        let entry = HEADER_BYTES + level * LEVEL_INDEX_ENTRY_BYTES as usize;
        let offset = u64_at(data, entry)?;
        let byte_length = u64_at(data, entry + 8)?;
        let expected = CompressedImage::level_bytes(format, width, height, level as u32);
        if byte_length != expected as u64 {
            return Err(format!(
                "mip level {level} holds {byte_length} bytes, expected {expected} \
                 (4×4-block footprint of {}x{})",
                (width >> level).max(1),
                (height >> level).max(1)
            ));
        }
        let start = offset as usize;
        let end = start
            .checked_add(byte_length as usize)
            .ok_or_else(|| format!("mip level {level} byte offset {offset} overflows the file"))?;
        let payload = data
            .get(start..end)
            .ok_or_else(|| format!("mip level {level} bytes {start}..{end} out of range"))?;
        levels.push(payload.to_vec());
    }

    let image = CompressedImage {
        format,
        width,
        height,
        levels,
    };
    image
        .validate()
        .map_err(|error| format!("invalid mip chain: {error}"))?;
    Ok(image)
}

/// The KTX2 sibling of a texture URI (`…/tex.png` → `…/tex.ktx2`) when the
/// file exists. Only plain path URIs resolve; data URIs and embedded
/// buffer views return `None`.
pub(crate) fn sibling_path(base: &Path, uri: &str) -> Option<PathBuf> {
    let is_image_file = uri.ends_with(".png") || uri.ends_with(".jpg") || uri.ends_with(".jpeg");
    if !is_image_file {
        return None;
    }
    let path = base.join(uri);
    let sibling = path.with_extension("ktx2");
    sibling.is_file().then_some(sibling)
}

/// Load the KTX2 sibling of a glTF image source when [`sibling_path`]
/// resolves one. A missing sibling is `Ok(None)` (the caller decodes the
/// image); a present but unreadable or malformed file is an error naming
/// the file — a silently wrong texture would be worse than a failed load.
pub(crate) fn load_sibling(
    base: &Path,
    source: gltf::image::Source<'_>,
) -> Result<Option<CompressedImage>, String> {
    let gltf::image::Source::Uri { uri, .. } = source else {
        return Ok(None);
    };
    let Some(path) = sibling_path(base, uri) else {
        return Ok(None);
    };
    let bytes = std::fs::read(&path).map_err(|error| format!("{}: {error}", path.display()))?;
    parse(&bytes)
        .map_err(|error| format!("{}: {error}", path.display()))
        .map(Some)
}

/// Test helper building a minimal KTX2 file: header + level index + payload
/// spans of the given byte lengths (one per level).
#[cfg(test)]
pub(crate) fn build_ktx2(
    vk_format: u32,
    width: u32,
    height: u32,
    level_lengths: &[usize],
    supercompression: u32,
) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&IDENTIFIER);
    out.extend_from_slice(&vk_format.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // typeSize
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // pixelDepth
    out.extend_from_slice(&0u32.to_le_bytes()); // layerCount
    out.extend_from_slice(&1u32.to_le_bytes()); // faceCount
    out.extend_from_slice(&(level_lengths.len() as u32).to_le_bytes());
    out.extend_from_slice(&supercompression.to_le_bytes());
    // DFD / KVD offsets and lengths (u32, unused by this parser).
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    // SGD offset and length are UInt64 in the spec.
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    // Level index: offsets follow the header contiguously.
    let mut offset = out.len() as u64 + (level_lengths.len() as u64) * LEVEL_INDEX_ENTRY_BYTES;
    for length in level_lengths {
        out.extend_from_slice(&offset.to_le_bytes());
        out.extend_from_slice(&(*length as u64).to_le_bytes());
        out.extend_from_slice(&(*length as u64).to_le_bytes()); // uncompressed
        offset += *length as u64;
    }
    for length in level_lengths {
        out.extend(std::iter::repeat_n(0u8, *length));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The real-world files `prepare_bistro.py` produces: ASTC 4×4 sRGB,
    /// 1024², eleven levels, no supercompression.
    #[test]
    fn parses_astc_srgb_chain() {
        let lengths: Vec<usize> = (0..11u32)
            .map(|level| CompressedImage::level_bytes(CompressedFormat::Astc4x4, 1024, 1024, level))
            .collect();
        let file = build_ktx2(VK_FORMAT_ASTC_4X4_SRGB, 1024, 1024, &lengths, 0);
        let image = parse(&file).expect("valid file parses");
        assert_eq!(image.format, CompressedFormat::Astc4x4);
        assert_eq!((image.width, image.height), (1024, 1024));
        assert_eq!(image.levels.len(), 11);
        assert_eq!(image.levels[0].len(), 256 * 256 * 16);
        assert_eq!(image.levels[10].len(), 16);
    }

    /// BC7 UNORM parses to the same engine format family.
    #[test]
    fn parses_bc7_unorm() {
        let lengths: Vec<usize> = (0..4u32)
            .map(|level| CompressedImage::level_bytes(CompressedFormat::Bc7, 8, 8, level))
            .collect();
        let file = build_ktx2(VK_FORMAT_BC7_UNORM, 8, 8, &lengths, 0);
        let image = parse(&file).expect("valid file parses");
        assert_eq!(image.format, CompressedFormat::Bc7);
        assert_eq!(image.levels.len(), 4);
    }

    /// UNORM and SRGB transfer functions collapse into one engine format:
    /// the consuming role decides colour space.
    #[test]
    fn transfer_functions_collapse_into_one_format() {
        let lengths = [16usize; 3];
        for vk_format in [VK_FORMAT_ASTC_4X4_UNORM, VK_FORMAT_ASTC_4X4_SRGB] {
            let file = build_ktx2(vk_format, 4, 4, &lengths, 0);
            assert_eq!(
                parse(&file).expect("parses").format,
                CompressedFormat::Astc4x4
            );
        }
        for vk_format in [VK_FORMAT_BC7_UNORM, VK_FORMAT_BC7_SRGB] {
            let file = build_ktx2(vk_format, 4, 4, &lengths, 0);
            assert_eq!(parse(&file).expect("parses").format, CompressedFormat::Bc7);
        }
    }

    /// Everything outside the accepted subset fails with a message naming
    /// the format / scheme.
    #[test]
    fn rejects_other_formats_and_schemes() {
        let lengths = [16usize; 3];

        // Basis LZ supercompression (scheme 1) on an otherwise valid file.
        let file = build_ktx2(VK_FORMAT_ASTC_4X4_UNORM, 4, 4, &lengths, 1);
        let error = parse(&file).expect_err("supercompressed file rejected");
        assert!(error.contains("supercompressionScheme 1"), "{error}");

        // ETC2 (vkFormat 171) — a format the engine cannot sample directly.
        let file = build_ktx2(171, 4, 4, &lengths, 0);
        let error = parse(&file).expect_err("ETC2 rejected");
        assert!(error.contains("vkFormat 171"), "{error}");

        // RGBA8 plain (vkFormat 37) — decodable but out of scope.
        let file = build_ktx2(37, 4, 4, &[16usize], 0);
        let error = parse(&file).expect_err("RGBA8 rejected");
        assert!(error.contains("vkFormat 37"), "{error}");

        // Bad identifier.
        let mut file = build_ktx2(VK_FORMAT_ASTC_4X4_UNORM, 4, 4, &lengths, 0);
        file[0] = 0;
        assert!(parse(&file).is_err(), "bad identifier rejected");

        // Truncated payload.
        let file = build_ktx2(VK_FORMAT_ASTC_4X4_UNORM, 4, 4, &lengths, 0);
        assert!(
            parse(&file[..file.len() - 4]).is_err(),
            "truncation rejected"
        );

        // Wrong level count (a 4×4 file with only two of three levels).
        let file = build_ktx2(VK_FORMAT_ASTC_4X4_UNORM, 4, 4, &lengths[..2], 0);
        let error = parse(&file).expect_err("short chain rejected");
        assert!(error.contains("needs 3 mip levels"), "{error}");

        // Wrong level size (level 0 truncated to 15 bytes).
        let file = build_ktx2(VK_FORMAT_ASTC_4X4_UNORM, 4, 4, &[15, 16, 16], 0);
        let error = parse(&file).expect_err("bad level size rejected");
        assert!(error.contains("mip level 0"), "{error}");

        // Array textures / cubemaps / 3D are out of scope.
        let mut file = build_ktx2(VK_FORMAT_ASTC_4X4_UNORM, 4, 4, &lengths, 0);
        file[32..36].copy_from_slice(&4u32.to_le_bytes()); // layerCount
        let error = parse(&file).expect_err("layers rejected");
        assert!(error.contains("layerCount 4"), "{error}");
    }

    /// `sibling_resolution_on_temp_fixture`-adjacent sanity for the real
    /// asset: every KTX2 `prepare_bistro.py` produced parses and carries a
    /// block-aligned size. Ignored by default (reads the ~400-file Bistro
    /// folder); run with
    /// `cargo test -p deerpunk-engine-gltf bistro_ktx2 -- --ignored`.
    #[test]
    #[ignore = "reads the real Bistro texture folder (~400 files)"]
    fn bistro_ktx2_files_parse() {
        let textures = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/showcase/gamedir/scenes/bistro/Textures");
        if !textures.is_dir() {
            log::warn!("bistro textures not present at {}", textures.display());
            return;
        }
        let mut parsed = 0u32;
        for file in std::fs::read_dir(&textures)
            .expect("list textures")
            .flatten()
        {
            let path = file.path();
            if path.extension().and_then(|ext| ext.to_str()) != Some("ktx2") {
                continue;
            }
            let bytes =
                std::fs::read(&path).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            let image = parse(&bytes).unwrap_or_else(|error| panic!("{}: {error}", path.display()));
            // 1×1 upstream placeholders are unaligned but parse; the texture
            // array rejects them at upload with a typed error.
            if image.width > 4 || image.height > 4 {
                assert_eq!(
                    image.width % 4,
                    0,
                    "{}: block-aligned width",
                    path.display()
                );
                assert_eq!(
                    image.height % 4,
                    0,
                    "{}: block-aligned height",
                    path.display()
                );
            }
            parsed += 1;
        }
        assert!(
            parsed > 0,
            "no KTX2 files found — run prepare_bistro.py first"
        );
        log::info!("bistro: {parsed} KTX2 files parse");
    }

    /// The sibling convention: `tex.png` next to `tex.ktx2` resolves; other
    /// extensions and missing files do not.
    #[test]
    fn sibling_resolution_on_temp_fixture() {
        let dir = std::env::temp_dir().join(format!("deerpunk-ktx2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("create fixture dir");
        std::fs::write(dir.join("tex.ktx2"), [0u8; 4]).expect("write sibling");
        std::fs::write(dir.join("plain.ktx2"), [0u8; 4]).expect("write plain");

        assert_eq!(
            sibling_path(&dir, "tex.png"),
            Some(dir.join("tex.ktx2")),
            "png resolves to its ktx2 sibling"
        );
        assert_eq!(sibling_path(&dir, "tex.jpg"), Some(dir.join("tex.ktx2")));
        assert_eq!(sibling_path(&dir, "missing.png"), None, "no sibling file");
        assert_eq!(sibling_path(&dir, "tex.tga"), None, "non-png/jpg skips");
        // `plain.ktx2` exists, so a hypothetical `plain.png` resolves to it:
        // only the sibling file's presence matters, not the PNG itself.
        assert_eq!(
            sibling_path(&dir, "plain.png"),
            Some(dir.join("plain.ktx2"))
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
