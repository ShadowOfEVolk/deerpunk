//! 16³ color-grading LUT loading for the post-fx compositor (port of the
//! legacy `client/postfx/lut.rs` parsing): a `.cube` table or a Godot-style
//! PNG strip (`width = size², height = size`) is resampled to a packed
//! 16³ RGBA8 cube, `texel = b·size² + g·size + r` — the layout
//! [`deerpunk_engine_renderer::postfx::PostFxChain::set_lut_data`] uploads.
//!
//! Only real LUT data is accepted: a file that does not parse is an error,
//! never a synthetic stand-in.

const TARGET_SIZE: usize = 16;

/// Packed 16³ RGBA8 cube (`TARGET_SIZE³ · 4` bytes).
pub struct LutData {
    pub rgba: Vec<u8>,
}

/// Load a LUT from bytes: `.cube` text or PNG/JPEG strip (via the `image`
/// crate, same decoders the file loader uses).
pub fn parse_lut(data: &[u8]) -> Result<LutData, String> {
    if data.starts_with(b"#") || looks_like_cube(data) {
        return parse_cube(data);
    }
    let img = image::load_from_memory(data).map_err(|e| format!("lut decode: {e}"))?;
    let img = img.into_rgba8();
    let (width, height) = img.dimensions();
    let (width, height) = (width as usize, height as usize);
    if height == 0 || width != height * height {
        return Err(format!("lut strip {width}x{height}: width must be height²"));
    }
    let rgba = img.into_raw();
    strip_to_cube(height, &rgba)
        .ok_or_else(|| "lut strip size must be ≥ 2".to_string())
        .and_then(|table| downsample_and_pack((height, &table)))
}

/// A `.cube` header is text with a `LUT_3D_SIZE` line and no image magic.
fn looks_like_cube(data: &[u8]) -> bool {
    let head = &data[..data.len().min(4096)];
    std::str::from_utf8(head)
        .map(|s| s.contains("LUT_3D_SIZE"))
        .unwrap_or(false)
}

/// Parse a `.cube` table (any size ≥ 2).
fn parse_cube(data: &[u8]) -> Result<LutData, String> {
    let text = std::str::from_utf8(data).map_err(|_| "cube lut: not utf-8")?;
    let mut size = 0usize;
    let mut table: Vec<[f32; 3]> = Vec::new();
    for line in text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("LUT_3D_SIZE") {
            size = rest
                .trim()
                .parse()
                .map_err(|_| "cube lut: bad LUT_3D_SIZE")?;
            continue;
        }
        if line.starts_with("TITLE")
            || line.starts_with("DOMAIN_MIN")
            || line.starts_with("DOMAIN_MAX")
        {
            continue;
        }
        let mut parts = line
            .split_whitespace()
            .filter_map(|s| s.parse::<f32>().ok());
        let (Some(r), Some(g), Some(b)) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        table.push([r.clamp(0.0, 1.0), g.clamp(0.0, 1.0), b.clamp(0.0, 1.0)]);
    }
    if size < 2 || table.len() != size.pow(3) {
        return Err(format!(
            "cube lut: size {size}, values {} expected {}",
            table.len(),
            size.pow(3)
        ));
    }
    downsample_and_pack((size, &table))
}

/// Convert a strip with blue slices laid out horizontally into a cube.
fn strip_to_cube(size: usize, rgba: &[u8]) -> Option<Vec<[f32; 3]>> {
    if size < 2 {
        return None;
    }
    let mut table = vec![[0.0f32; 3]; size.pow(3)];
    for b in 0..size {
        for g in 0..size {
            for r in 0..size {
                let px = (g * size * size + b * size + r) * 4;
                table[b * size * size + g * size + r] = [
                    rgba[px] as f32 / 255.0,
                    rgba[px + 1] as f32 / 255.0,
                    rgba[px + 2] as f32 / 255.0,
                ];
            }
        }
    }
    Some(table)
}

/// Resample to 16³ (nearest of the legacy trilinear, on the same lattice:
/// `src = dst/(max) · (s-1)` lands on texel centers of any integer size) and
/// pack as RGBA8.
fn downsample_and_pack((src_size, src): (usize, &[[f32; 3]])) -> Result<LutData, String> {
    if src_size == TARGET_SIZE {
        let mut rgba = Vec::with_capacity(TARGET_SIZE.pow(3) * 4);
        for [r, g, b] in src {
            rgba.extend_from_slice(&[(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255]);
        }
        return Ok(LutData { rgba });
    }
    let s = src_size as f32;
    let max = (TARGET_SIZE - 1) as f32;
    let mut rgba = Vec::with_capacity(TARGET_SIZE.pow(3) * 4);
    for b in 0..TARGET_SIZE {
        for g in 0..TARGET_SIZE {
            for r in 0..TARGET_SIZE {
                let rf = (r as f32 / max) * (s - 1.0);
                let gf = (g as f32 / max) * (s - 1.0);
                let bf = (b as f32 / max) * (s - 1.0);
                let c = sample_trilinear(src, src_size, rf, gf, bf);
                rgba.extend_from_slice(&[
                    (c[0] * 255.0) as u8,
                    (c[1] * 255.0) as u8,
                    (c[2] * 255.0) as u8,
                    255,
                ]);
            }
        }
    }
    Ok(LutData { rgba })
}

fn sample_trilinear(table: &[[f32; 3]], size: usize, r: f32, g: f32, b: f32) -> [f32; 3] {
    let max = (size - 1) as f32;
    let (r, g, b) = (r.clamp(0.0, max), g.clamp(0.0, max), b.clamp(0.0, max));
    let at = |ri: usize, gi: usize, bi: usize| table[bi * size * size + gi * size + ri];
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    let mix = |c0: [f32; 3], c1: [f32; 3], t: f32| {
        [
            lerp(c0[0], c1[0], t),
            lerp(c0[1], c1[1], t),
            lerp(c0[2], c1[2], t),
        ]
    };
    let r0 = r.floor() as usize;
    let g0 = g.floor() as usize;
    let b0 = b.floor() as usize;
    let r1 = (r0 + 1).min(size - 1);
    let g1 = (g0 + 1).min(size - 1);
    let b1 = (b0 + 1).min(size - 1);
    let (fr, fg, fb) = (r - r0 as f32, g - g0 as f32, b - b0 as f32);
    let c00 = mix(at(r0, g0, b0), at(r1, g0, b0), fr);
    let c10 = mix(at(r0, g1, b0), at(r1, g1, b0), fr);
    let c01 = mix(at(r0, g0, b1), at(r1, g0, b1), fr);
    let c11 = mix(at(r0, g1, b1), at(r1, g1, b1), fr);
    mix(mix(c00, c10, fg), mix(c01, c11, fg), fb)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_preserves_green_rows_and_blue_slices() {
        // A 4×2 strip: the left half is blue slice 0, the right half slice 1.
        let strip = [
            0, 0, 0, 255, 255, 0, 0, 255, 0, 0, 255, 255, 255, 0, 255, 255, 0, 255, 0, 255, 255,
            255, 0, 255, 0, 255, 255, 255, 255, 255, 255, 255,
        ];
        let lut = downsample_and_pack((2, &strip_to_cube(2, &strip).unwrap())).unwrap();
        let green = 15 * TARGET_SIZE * 4;
        let blue = 15 * TARGET_SIZE * TARGET_SIZE * 4;
        assert_eq!(&lut.rgba[green..green + 4], &[0, 255, 0, 255]);
        assert_eq!(&lut.rgba[blue..blue + 4], &[0, 0, 255, 255]);
    }

    #[test]
    fn cube_identity_survives() {
        let size = 4;
        let mut cube = format!("LUT_3D_SIZE {size}\n\n");
        for b in 0..size {
            for g in 0..size {
                for r in 0..size {
                    cube.push_str(&format!(
                        "{} {} {}\n",
                        r as f32 / (size - 1) as f32,
                        g as f32 / (size - 1) as f32,
                        b as f32 / (size - 1) as f32
                    ));
                }
            }
        }
        let lut = parse_cube(cube.as_bytes()).expect("parse identity cube");
        let idx = (8 * 16 * 16 + 8 * 16 + 8) * 4;
        // Identity through 4³→16³ trilinear: the 8/15 sample blends texels
        // 1 and 2 of the source lattice (0.6·1/3 + 0.4·2/3 = 0.533 → 136).
        assert_eq!(lut.rgba[idx], 136);
        assert_eq!(lut.rgba[idx + 1], 136);
        assert_eq!(lut.rgba[idx + 2], 136);
        // Red corner stays red: texel (r=15, g=0, b=0).
        let red = (15 * 4) as usize;
        assert_eq!(lut.rgba[red], 255);
        assert_eq!(lut.rgba[red + 1], 0);
    }

    #[test]
    fn bad_cube_rejected() {
        assert!(parse_cube(b"LUT_3D_SIZE 4\n1 2 3\n").is_err());
        assert!(parse_lut(b"LUT_3D_SIZE notanumber\n").is_err());
    }
}
