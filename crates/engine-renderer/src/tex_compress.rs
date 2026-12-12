//! Runtime BC compression of uncompressed colour textures on the upload
//! path: RGBA8 in, BC1 (fully opaque) or BC3 (any alpha) out, full mip
//! chain pre-baked on the CPU. The engine's block-compressed upload path
//! (`TexturePool::upload_compressed`) was KTX2-only before; this makes
//! runtime RGBA uploads use it too, cutting colour-texture VRAM 4× (BC3)
//! or 8× (BC1) — the GPU decodes blocks in the sampler, exactly like the
//! pre-baked ASTC/BC7 scene assets.
//!
//! Policy (all of it must hold, else the pixels upload as plain RGBA8):
//! sRGB colour format (`COLOR_TEX_FORMAT` — linear data textures such as
//! normals/ORM/lightmaps keep their raw bytes), both edges ≥ 64 and
//! multiples of 4 (whole blocks in every mip level), and the adapter
//! decodes BC. BC1/BC3 need the same `TEXTURE_COMPRESSION_BC` feature BC7
//! already requires, so no extra feature gating beyond the feature check
//! itself.

use deerpunk_engine_common::texture_image::CompressedFormat;

/// Minimum edge length for compression (smaller textures buy almost no
/// VRAM back and are more block-error sensitive when magnified).
const MIN_EDGE: u32 = 64;

/// Why a texture stayed uncompressed — for the one-line upload log.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SkipReason {
    /// Linear data texture (normal/ORM/lightmap): bytes must stay raw.
    LinearData,
    /// Below 64×64 or not whole 4×4 blocks.
    Size,
}

/// Which BC format the pixels qualify for, under the policy: `Ok` the
/// format (BC1 for fully opaque pixels, BC3 when any texel carries alpha),
/// `Err(reason)` when the policy skips compression entirely.
pub(crate) fn compression_format(
    format: wgpu::TextureFormat,
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<CompressedFormat, SkipReason> {
    if format != COLOR_TEX_FORMAT {
        return Err(SkipReason::LinearData);
    }
    if width < MIN_EDGE || height < MIN_EDGE {
        return Err(SkipReason::Size);
    }
    if width % 4 != 0 || height % 4 != 0 {
        return Err(SkipReason::Size);
    }
    // One alpha byte below 255 flips the whole texture to BC3; the common
    // cases are all-or-nothing (palette cutouts, decals).
    if pixels.chunks_exact(4).any(|p| p[3] != 255) {
        Ok(CompressedFormat::Bc3)
    } else {
        Ok(CompressedFormat::Bc1)
    }
}

use crate::texture_pool::COLOR_TEX_FORMAT;

/// Compress `pixels` (`width×height×4` RGBA8) into a full BC1/BC3 mip chain
/// (level 0 first, down to 1×1, `CompressedImage::level_bytes` footprints).
/// Mips come from the same box-filter chain the RGBA path uploads, so a
/// compressed texture and its uncompressed twin sample identically between
/// levels. Effort `Fast`: encode cost must stay negligible on the upload
/// path (a 256² level encodes in well under a millisecond on one core).
pub(crate) fn compress_rgba_mips(
    pixels: &[u8],
    width: u32,
    height: u32,
) -> Result<(CompressedFormat, Vec<Vec<u8>>), String> {
    use texture_compressor::{encode, Effort, Format, ImageView, Settings};

    let bc = compression_format(COLOR_TEX_FORMAT, pixels, width, height)
        .map_err(|e| format!("policy skip: {e:?}"))?;
    let encoder_format = match bc {
        CompressedFormat::Bc1 => Format::Bc1,
        _ => Format::Bc3,
    };
    let settings = Settings::new(encoder_format, Effort::Fast);

    let chain = crate::renderer::build_rgba_mipmap_chain(
        pixels,
        width,
        height,
        crate::renderer::texture_mip_levels(width, height),
    );
    let mut levels = Vec::with_capacity(chain.len());
    for (level, (lw, lh, data)) in chain.iter().enumerate() {
        let view = ImageView::rgba8(data, *lw, *lh, *lw as usize * 4)
            .map_err(|e| format!("mip level {level} ({lw}x{lh}): {e:?}"))?;
        let blocks =
            encode(view, &settings).map_err(|e| format!("mip level {level} ({lw}x{lh}): {e:?}"))?;
        levels.push(blocks);
    }
    Ok((bc, levels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::texture_image::CompressedImage;

    /// A 64×64 checkerboard with a handful of alpha texels compresses as
    /// BC3 with a full mip chain of exact block footprints.
    #[test]
    fn alpha_texture_compresses_to_bc3_full_chain() {
        let (w, h) = (64u32, 64u32);
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for (i, p) in pixels.chunks_exact_mut(4).enumerate() {
            let v = if (i / 8) % 2 == 0 { 200 } else { 60 };
            p[0] = v;
            p[1] = v;
            p[2] = v;
            p[3] = 255;
        }
        pixels[0 * 4 + 3] = 128; // one alpha texel → BC3
        let (bc, levels) = compress_rgba_mips(&pixels, w, h).expect("compresses");
        assert_eq!(bc, CompressedFormat::Bc3);
        assert_eq!(levels.len() as u32, CompressedImage::level_count(w, h));
        for (level, data) in levels.iter().enumerate() {
            assert_eq!(
                data.len(),
                CompressedImage::level_bytes(bc, w, h, level as u32),
                "level {level}"
            );
        }
    }

    /// Fully opaque pixels compress as BC1 at half the bytes of BC3.
    #[test]
    fn opaque_texture_compresses_to_bc1() {
        let (w, h) = (64u32, 64u32);
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for p in pixels.chunks_exact_mut(4) {
            p[..3].fill(90);
            p[3] = 255;
        }
        let (bc, levels) = compress_rgba_mips(&pixels, w, h).expect("compresses");
        assert_eq!(bc, CompressedFormat::Bc1);
        assert_eq!(levels[0].len(), 16 * 16 * 8);
        assert_eq!(levels[levels.len() - 1].len(), 8);
    }

    /// Decode sanity: a smooth gradient survives BC1 within a small mean
    /// error (decoded with the same block math the GPU uses).
    #[test]
    fn bc1_roundtrip_keeps_a_gradient_close() {
        let (w, h) = (64u32, 64u32);
        let mut pixels = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) as usize * 4;
                pixels[i] = (x * 4) as u8;
                pixels[i + 1] = (y * 4) as u8;
                pixels[i + 2] = 128;
                pixels[i + 3] = 255;
            }
        }
        let (bc, levels) = compress_rgba_mips(&pixels, w, h).expect("compresses");
        assert_eq!(bc, CompressedFormat::Bc1);
        let mut decoded = vec![0u8; (w * h * 4) as usize];
        bcn_decode::decode_rgba8(
            bcn_decode::Format::Bc1,
            &levels[0],
            w as usize,
            h as usize,
            &mut decoded,
        )
        .expect("decodes");
        let mut err = 0.0f64;
        for (src, dst) in pixels.chunks_exact(4).zip(decoded.chunks_exact(4)) {
            for c in 0..3 {
                err += (src[c] as f64 - dst[c] as f64).abs();
            }
        }
        let mean_err = err / (w * h * 3) as f64;
        assert!(
            mean_err < 4.0,
            "BC1 gradient mean error {mean_err:.2} exceeded 4/255"
        );
    }

    /// The policy gate: linear data formats and small/misaligned sizes stay
    /// uncompressed; opaque vs alpha pixels pick BC1 vs BC3.
    #[test]
    fn policy_skips_linear_and_small_textures() {
        let (w, h) = (64u32, 64u32);
        let mut opaque = vec![0u8; (w * h * 4) as usize];
        for p in opaque.chunks_exact_mut(4) {
            p[..3].fill(7);
            p[3] = 255;
        }
        let mut alpha = opaque.clone();
        alpha[3] = 0;
        assert_eq!(
            compression_format(crate::texture_pool::DATA_TEX_FORMAT, &opaque, w, h),
            Err(SkipReason::LinearData)
        );
        assert_eq!(
            compression_format(COLOR_TEX_FORMAT, &opaque, 32, 32),
            Err(SkipReason::Size)
        );
        assert_eq!(
            compression_format(COLOR_TEX_FORMAT, &opaque, 66, 66),
            Err(SkipReason::Size)
        );
        assert_eq!(
            compression_format(COLOR_TEX_FORMAT, &opaque, 256, 256),
            Ok(CompressedFormat::Bc1)
        );
        assert_eq!(
            compression_format(COLOR_TEX_FORMAT, &alpha, 256, 256),
            Ok(CompressedFormat::Bc3)
        );
    }
}
