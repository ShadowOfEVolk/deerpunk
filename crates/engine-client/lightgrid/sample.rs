//! CPU light grid sampling (`v1:lightgrid:sample`).
//!
//! Probe lattice: chunk `c` owns the global probe indices `[c*n, (c+1)*n)` on
//! each axis and probe index `g` sits at world `(g + 0.5) * spacing` (cell
//! center, origin zero). A sample resolves the resulting RGB of each probe
//! through [`LightGrid::summed_probe_rgb`] (every slot layer times its live
//! multiplier; slot 0 white) and interpolates. A chunk that exists but has no
//! layer for a slot contributes nothing for it; a chunk with no layers at all
//! is valid black, not a miss.

use deerpunk_engine_ffi::lightgrid::{
    LightGridChunkCoord, LightGridRgb, LightGridSample, LIGHTGRID_FILTER_TRILINEAR,
};

use super::LightGrid;

const ZERO: LightGridRgb = LightGridRgb {
    r: 0.0,
    g: 0.0,
    b: 0.0,
};
const MISS: LightGridSample = LightGridSample {
    rgb: ZERO,
    valid: false,
};

fn add(a: LightGridRgb, b: LightGridRgb) -> LightGridRgb {
    LightGridRgb {
        r: a.r + b.r,
        g: a.g + b.g,
        b: a.b + b.b,
    }
}

fn scale(c: LightGridRgb, s: f32) -> LightGridRgb {
    LightGridRgb {
        r: c.r * s,
        g: c.g * s,
        b: c.b * s,
    }
}

/// Split a global probe index into its owning chunk (Euclidean, so negatives
/// floor) and the chunk-local index.
fn split(g: i64, n: i64) -> (i32, usize) {
    (g.div_euclid(n) as i32, g.rem_euclid(n) as usize)
}

/// Sample the resulting light grid RGB at a world position.
pub fn sample(grid: &LightGrid, pos: [f32; 3], filter: u32) -> LightGridSample {
    let n = grid.config.probes_per_axis as i64;
    let spacing = grid.config.probe_spacing;
    if n <= 0 || !(spacing.is_finite() && spacing > 0.0) {
        return MISS;
    }
    // The chunk containing the position must exist; neighbors only fill seams.
    if !grid.chunks.contains_key(&grid.chunk_at(pos)) {
        return MISS;
    }
    // Continuous probe-lattice coordinate: probe index `g` is world `(g+0.5)*spacing`.
    let u = [
        pos[0] / spacing - 0.5,
        pos[1] / spacing - 0.5,
        pos[2] / spacing - 0.5,
    ];
    // The FFI is exposed to untrusted gamelibs: a non-finite coordinate is a miss.
    if !u.iter().all(|v| v.is_finite()) {
        return MISS;
    }
    if filter == LIGHTGRID_FILTER_TRILINEAR {
        trilinear(grid, u, n)
    } else {
        nearest(grid, u, n)
    }
}

fn nearest(grid: &LightGrid, u: [f32; 3], n: i64) -> LightGridSample {
    let g = [
        u[0].round() as i64,
        u[1].round() as i64,
        u[2].round() as i64,
    ];
    let (cx, ix) = split(g[0], n);
    let (cy, iy) = split(g[1], n);
    let (cz, iz) = split(g[2], n);
    let nn = n as usize;
    let coord = LightGridChunkCoord {
        x: cx,
        y: cy,
        z: cz,
    };
    match grid.summed_probe_rgb(coord, ix + iy * nn + iz * nn * nn) {
        Some(rgb) => LightGridSample { rgb, valid: true },
        None => MISS,
    }
}

fn trilinear(grid: &LightGrid, u: [f32; 3], n: i64) -> LightGridSample {
    let mut base = [0i64; 3];
    let mut f = [0f32; 3];
    for a in 0..3 {
        let b = u[a].floor();
        base[a] = b as i64;
        f[a] = u[a] - b;
    }
    let nn = n as usize;
    let mut total = ZERO;
    let mut wsum = 0.0f32;
    for dz in 0..2i64 {
        for dy in 0..2i64 {
            for dx in 0..2i64 {
                let w = (if dx == 0 { 1.0 - f[0] } else { f[0] })
                    * (if dy == 0 { 1.0 - f[1] } else { f[1] })
                    * (if dz == 0 { 1.0 - f[2] } else { f[2] });
                if w <= 0.0 {
                    continue;
                }
                let (cx, ix) = split(base[0].saturating_add(dx), n);
                let (cy, iy) = split(base[1].saturating_add(dy), n);
                let (cz, iz) = split(base[2].saturating_add(dz), n);
                let coord = LightGridChunkCoord {
                    x: cx,
                    y: cy,
                    z: cz,
                };
                // A corner in an absent neighbor drops out; the remaining
                // weights renormalize so the seam never darkens.
                if let Some(rgb) = grid.summed_probe_rgb(coord, ix + iy * nn + iz * nn * nn) {
                    total = add(total, scale(rgb, w));
                    wsum += w;
                }
            }
        }
    }
    if wsum <= 0.0 {
        MISS
    } else {
        LightGridSample {
            rgb: scale(total, 1.0 / wsum),
            valid: true,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_ffi::lightgrid::{
        LightGridConfig, LightGridLayer, LIGHTGRID_FILTER_NEAREST,
    };

    fn grid(chunk_size: f32, spacing: f32, n: u32) -> LightGrid {
        let mut g = LightGrid::new();
        g.config = LightGridConfig {
            chunk_size,
            probe_spacing: spacing,
            probes_per_axis: n,
        };
        g
    }

    fn rgb(r: f32, g: f32, b: f32) -> LightGridRgb {
        LightGridRgb { r, g, b }
    }

    fn coord(x: i32, y: i32, z: i32) -> LightGridChunkCoord {
        LightGridChunkCoord { x, y, z }
    }

    /// Upload one uniform layer into a fresh chunk (2^3 = 8 probes).
    fn upload(g: &mut LightGrid, x: i32, y: i32, z: i32, slot: u32, color: LightGridRgb) {
        let probes = vec![color; 8];
        let layer = LightGridLayer {
            slot,
            probes: probes.as_ptr(),
            probe_count: probes.len(),
        };
        assert!(g.upload_chunk(coord(x, y, z), &[layer]));
    }

    #[test]
    fn trilinear_blends_across_a_chunk_seam() {
        let mut g = grid(2.0, 1.0, 2);
        upload(&mut g, 0, 0, 0, 0, rgb(1.0, 0.0, 0.0));
        upload(&mut g, 1, 0, 0, 0, rgb(0.0, 0.0, 1.0));
        // x = 2.0 sits between probe g=1 (world 1.5, chunk 0) and g=2
        // (world 2.5, chunk 1); y/z are on the g=0 cell centers.
        let s = g.sample([2.0, 0.5, 0.5], LIGHTGRID_FILTER_TRILINEAR);
        assert!(s.valid);
        assert!(
            (s.rgb.r - 0.5).abs() < 1e-6 && s.rgb.g == 0.0 && (s.rgb.b - 0.5).abs() < 1e-6,
            "{:?}",
            s.rgb
        );
    }

    #[test]
    fn absent_neighbor_corner_renormalizes_weights() {
        let mut g = grid(2.0, 1.0, 2);
        upload(&mut g, 0, 0, 0, 0, rgb(1.0, 0.0, 0.0));
        // Chunk 1 is absent: the g=2 corner drops and the g=1 corner (weight
        // 0.75) renormalizes back to full red instead of darkening.
        let s = g.sample([1.75, 0.5, 0.5], LIGHTGRID_FILTER_TRILINEAR);
        assert!(s.valid);
        assert_eq!(s.rgb, rgb(1.0, 0.0, 0.0));
    }

    #[test]
    fn negative_coordinates_floor_to_the_right_chunk_and_probe() {
        let mut g = grid(2.0, 1.0, 2);
        upload(&mut g, -1, 0, 0, 0, rgb(0.0, 1.0, 0.0));
        // -0.5 lies in chunk -1 (floor(-0.25)); nearest probe g=-1 is world -0.5.
        let s = g.sample([-0.5, 0.5, 0.5], LIGHTGRID_FILTER_NEAREST);
        assert!(s.valid);
        assert_eq!(s.rgb, rgb(0.0, 1.0, 0.0));
    }

    #[test]
    fn slot_update_rescales_the_sample_without_reupload() {
        let mut g = grid(2.0, 1.0, 2);
        assert!(g.set_slot(1, rgb(1.0, 1.0, 1.0)));
        let red = vec![rgb(1.0, 0.0, 0.0); 8];
        let green = vec![rgb(0.0, 1.0, 0.0); 8];
        let layers = [
            LightGridLayer {
                slot: 0,
                probes: red.as_ptr(),
                probe_count: red.len(),
            },
            LightGridLayer {
                slot: 1,
                probes: green.as_ptr(),
                probe_count: green.len(),
            },
        ];
        assert!(g.upload_chunk(coord(0, 0, 0), &layers));
        let p = [0.5, 0.5, 0.5];
        assert_eq!(
            g.sample(p, LIGHTGRID_FILTER_NEAREST).rgb,
            rgb(1.0, 1.0, 0.0)
        );
        // Lightstyle tick: slot 1's live coefficient changes in place only.
        assert!(g.set_slot(1, rgb(0.0, 0.0, 0.0)));
        assert_eq!(
            g.sample(p, LIGHTGRID_FILTER_NEAREST).rgb,
            rgb(1.0, 0.0, 0.0)
        );
        assert!(g.set_slot(1, rgb(1.0, 2.0, 1.0)));
        assert_eq!(
            g.sample(p, LIGHTGRID_FILTER_NEAREST).rgb,
            rgb(1.0, 2.0, 0.0)
        );
    }

    #[test]
    fn valid_black_is_not_missing() {
        let mut g = grid(2.0, 1.0, 2);
        upload(&mut g, 0, 0, 0, 0, rgb(0.0, 0.0, 0.0));
        let black = g.sample([0.5, 0.5, 0.5], LIGHTGRID_FILTER_NEAREST);
        assert!(black.valid);
        assert_eq!(black.rgb, rgb(0.0, 0.0, 0.0));
        // A chunk with no layers at all is present black, not missing either.
        assert!(g.upload_chunk(coord(2, 0, 0), &[]));
        assert!(g.sample([4.5, 0.5, 0.5], LIGHTGRID_FILTER_NEAREST).valid);
        // A position in an absent chunk is a miss, never a black probe.
        let miss = g.sample([100.0, 0.5, 0.5], LIGHTGRID_FILTER_TRILINEAR);
        assert!(!miss.valid);
    }

    #[test]
    fn non_finite_position_is_missing() {
        let mut g = grid(2.0, 1.0, 2);
        upload(&mut g, 0, 0, 0, 0, rgb(1.0, 1.0, 1.0));
        assert!(
            !g.sample([f32::NAN, 0.5, 0.5], LIGHTGRID_FILTER_TRILINEAR)
                .valid
        );
        assert!(
            !g.sample([0.5, f32::INFINITY, 0.5], LIGHTGRID_FILTER_NEAREST)
                .valid
        );
    }
}
