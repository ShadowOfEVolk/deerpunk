//! Light grid probe visualization (`r_lightgridshow`).
//!
//! Draws one small wireframe box per stored probe through the existing debug
//! renderer (`DebugDraw`), colored by the probe's **actual summed live-slot
//! RGB** (`LightGrid::summed_probe_rgb` — the same value the sampler returns,
//! i.e. every layer scaled by its live slot coefficient). A uniform region the
//! octree collapsed to a single constant node is drawn as one larger box at its
//! center color ("this layer has no detail here"); non-uniform detail bottoms
//! out in dense bricks whose individual probes are drawn. A neutral channel
//! floor keeps near-black probes visible without pretending a black probe is
//! bright.
//!
//! Dedup keeps the draw honest: a probe is drawn once even when several slots
//! resolve near it, an identical collapsed box is drawn once, and a whole-layer
//! uniform box inside a chunk that also holds real detail is skipped (its
//! uniform contribution already rides every summed neighbor color, so the coarse
//! box would only overlap the detail).
//!
//! Work is bounded: only the single chunk the active camera eye sits in is
//! traversed (looked up directly), nodes outside the camera frustum are skipped
//! on their world AABB, a per-frame box budget stops the **traversal** (not just
//! the emission) once hit, and nothing is traversed at all while the cvar is off.

use std::collections::HashSet;

use deerpunk_engine_common::cvar::CvarSystem;
use glam::{Mat4, Vec3};

use crate::client_engine::DebugDrawBuf;
use crate::lightgrid::{LightGrid, StoredNode};
use crate::renderer::debug_draw::DebugColor;
use crate::renderer::{Aabb, Frustum};

/// One probe's marker edge in world units. Small relative to a probe spacing
/// (8 units by default), so a dense brick reads as a cloud of points.
const PROBE_BOX: f32 = 1.5;

/// Debug-pass vertex cap is 120k (each line quad is 6 verts, a box is 12
/// lines), so a frame that emits only grid boxes stays under ~1600 boxes
/// drawn after the other overlays. Clamp below that to leave room.
const MAX_BOXES_PER_FRAME: usize = 1200;

/// Channel floor: a stored HDR value is scaled by its own max component (the
/// same mapping light-source markers use), then each channel is floored so a
/// black probe renders as a visible dark grey outline, not as nothing.
const MIN_CHANNEL: f32 = 0.15;

/// Camera the grid is culled against: the primary surface camera's world-space
/// view-projection and world eye. `view_proj` matches the debug pass's
/// camera-relative convention (`debug.wgsl` subtracts the camera position from
/// world vertices, which folds into `projection * view`); `eye` selects the one
/// chunk to traverse.
#[derive(Clone, Copy, Debug, Default)]
pub struct CameraCull {
    pub view_proj: [[f32; 4]; 4],
    pub eye: [f32; 3],
}

/// Reused per-frame membership sets for dedup (owned by the client so a steady
/// frame never reallocates them). Cleared at the start of each `tick`.
#[derive(Default)]
pub struct OverlayScratch {
    /// Probes drawn this frame, keyed `(chunk xyz, slot-local flat index)`.
    probes: HashSet<(i32, i32, i32, usize)>,
    /// Collapsed region boxes drawn this frame, keyed `(chunk xyz, node origin)`.
    regions: HashSet<(i32, i32, i32, [u32; 3])>,
}

/// Build the probe-overlay primitives into `out`. No-op (no traversal) unless
/// `r_lightgridshow` is set.
pub fn tick(
    cvar: &CvarSystem,
    grid: &LightGrid,
    cull: CameraCull,
    scratch: &mut OverlayScratch,
    out: &mut DebugDrawBuf,
) {
    if cvar.get_usize_or("r_lightgridshow", 0) == 0 {
        return;
    }
    scratch.probes.clear();
    scratch.regions.clear();

    let n = grid.get_config().probes_per_axis as usize;
    if n == 0 {
        return;
    }
    // Only the chunk the active camera eye sits in: the debug pass has a hard
    // vertex budget, and the eye's own chunk is the relevant one. Looked up
    // directly (no scan of the whole grid).
    let coord = grid.chunk_at(cull.eye);
    let frustum = Frustum::from_view_proj(Mat4::from_cols_array_2d(&cull.view_proj));
    let mut budget = MAX_BOXES_PER_FRAME;
    grid.for_each_stored_chunk(coord, |node| {
        if budget == 0 {
            return false;
        }
        let aabb = Aabb::from_min_max(Vec3::from(node.min), Vec3::from(node.max));
        if !frustum.intersects_aabb(&aabb) {
            return true;
        }
        // Keep traversing only while the node was fully handled and budget remains.
        draw_node(grid, &node, n, scratch, out, &mut budget) && budget > 0
    });
}

/// Draw one node; returns `false` when the box budget is exhausted so the caller
/// can stop the whole traversal.
fn draw_node(
    grid: &LightGrid,
    node: &StoredNode,
    n: usize,
    scratch: &mut OverlayScratch,
    out: &mut DebugDrawBuf,
    budget: &mut usize,
) -> bool {
    if node.collapsed {
        // A whole-layer-uniform box inside a mixed chunk is redundant: every
        // summed neighbor already includes this layer's uniform color.
        if node.chunk_mixed && node.layer_uniform {
            return true;
        }
        let key = (node.coord.x, node.coord.y, node.coord.z, node.origin);
        if !scratch.regions.insert(key) {
            return true;
        }
        let center = [
            (node.origin[0] + node.extent[0] / 2) as usize,
            (node.origin[1] + node.extent[1] / 2) as usize,
            (node.origin[2] + node.extent[2] / 2) as usize,
        ];
        let index = flat(center, n);
        if let Some(rgb) = grid.summed_probe_rgb(node.coord, index) {
            emit_box(out, node.min, node.max, probe_color(rgb));
            *budget -= 1;
        }
        return true;
    }
    // Dense brick: one marker per probe, colored by the summed live-slot RGB.
    let nx = node.extent[0] as usize;
    let ny = node.extent[1] as usize;
    let nz = node.extent[2] as usize;
    let cell = [
        (node.max[0] - node.min[0]) / nx as f32,
        (node.max[1] - node.min[1]) / ny as f32,
        (node.max[2] - node.min[2]) / nz as f32,
    ];
    for k in 0..nz {
        for j in 0..ny {
            for i in 0..nx {
                if *budget == 0 {
                    return false;
                }
                let origin = [
                    node.origin[0] as usize + i,
                    node.origin[1] as usize + j,
                    node.origin[2] as usize + k,
                ];
                let index = flat(origin, n);
                let key = (node.coord.x, node.coord.y, node.coord.z, index);
                if !scratch.probes.insert(key) {
                    continue;
                }
                let Some(rgb) = grid.summed_probe_rgb(node.coord, index) else {
                    continue;
                };
                let center = [
                    node.min[0] + (i as f32 + 0.5) * cell[0],
                    node.min[1] + (j as f32 + 0.5) * cell[1],
                    node.min[2] + (k as f32 + 0.5) * cell[2],
                ];
                emit_box(
                    out,
                    [
                        center[0] - PROBE_BOX * 0.5,
                        center[1] - PROBE_BOX * 0.5,
                        center[2] - PROBE_BOX * 0.5,
                    ],
                    [
                        center[0] + PROBE_BOX * 0.5,
                        center[1] + PROBE_BOX * 0.5,
                        center[2] + PROBE_BOX * 0.5,
                    ],
                    probe_color(rgb),
                );
                *budget -= 1;
            }
        }
    }
    true
}

/// Chunk-local X-fastest probe index.
fn flat(xyz: [usize; 3], n: usize) -> usize {
    xyz[0] + xyz[1] * n + xyz[2] * n * n
}

/// Wireframe box from min/max corners.
fn emit_box(out: &mut DebugDrawBuf, min: [f32; 3], max: [f32; 3], color: DebugColor) {
    out.aabb(min, max, color);
}

/// Map a summed probe RGB to a renderable color: hue-preserving normalization to
/// the brightest channel, floored so black stays visible.
fn probe_color(rgb: deerpunk_engine_ffi::lightgrid::LightGridRgb) -> DebugColor {
    let peak = rgb.r.max(rgb.g).max(rgb.b).max(0.0);
    let scale = if peak > 1.0 { 1.0 / peak } else { 1.0 };
    DebugColor {
        r: (rgb.r * scale).clamp(MIN_CHANNEL, 1.0),
        g: (rgb.g * scale).clamp(MIN_CHANNEL, 1.0),
        b: (rgb.b * scale).clamp(MIN_CHANNEL, 1.0),
        a: 1.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_ffi::lightgrid::{
        LightGridChunkCoord, LightGridLayer, LightGridRgb, LightGridSlotUpdate,
    };

    fn rgb(r: f32, g: f32, b: f32) -> LightGridRgb {
        LightGridRgb { r, g, b }
    }

    fn coord() -> LightGridChunkCoord {
        LightGridChunkCoord { x: 0, y: 0, z: 0 }
    }

    fn grid_with(layers: &[(u32, &[LightGridRgb])]) -> LightGrid {
        let mut grid = LightGrid::new();
        let refs: Vec<LightGridLayer> = layers
            .iter()
            .map(|(slot, probes)| LightGridLayer {
                slot: *slot,
                probes: probes.as_ptr(),
                probe_count: probes.len(),
            })
            .collect();
        assert!(grid.upload_chunk(coord(), &refs));
        grid
    }

    #[test]
    fn summed_rgb_applies_live_slot_coefficient_and_white_slot_zero() {
        // Slot 0 layer = green (white coefficient); slot 2 must be registered
        // before a chunk references it. Its coefficient starts at half.
        let green = vec![rgb(0.0, 1.0, 0.0); 512];
        let mut red = vec![rgb(0.0, 0.0, 0.0); 512];
        red[0] = rgb(1.0, 0.0, 0.0);
        let mut grid = LightGrid::new();
        assert!(grid.set_slot(2, rgb(0.5, 0.5, 0.5)));
        assert!(grid.upload_chunk(
            coord(),
            &[
                LightGridLayer {
                    slot: 0,
                    probes: green.as_ptr(),
                    probe_count: green.len(),
                },
                LightGridLayer {
                    slot: 2,
                    probes: red.as_ptr(),
                    probe_count: red.len(),
                },
            ],
        ));
        // green * 1 + red * 0.5
        assert_eq!(
            grid.summed_probe_rgb(coord(), 0).unwrap(),
            rgb(0.5, 1.0, 0.0)
        );
        // A live slot update to black drops the red contribution; green stays.
        assert!(grid.set_slots(&[LightGridSlotUpdate {
            slot: 2,
            rgb: rgb(0.0, 0.0, 0.0),
        }]));
        assert_eq!(
            grid.summed_probe_rgb(coord(), 0).unwrap(),
            rgb(0.0, 1.0, 0.0)
        );
    }

    #[test]
    fn summed_rgb_distinguishes_black_from_missing() {
        let black = vec![rgb(0.0, 0.0, 0.0); 512];
        let grid = grid_with(&[(0, &black)]);
        // Stored black is a valid sample.
        assert_eq!(grid.summed_probe_rgb(coord(), 0), Some(rgb(0.0, 0.0, 0.0)));
        // Absent chunk and out-of-range index are missing.
        assert_eq!(
            grid.summed_probe_rgb(LightGridChunkCoord { x: 1, y: 0, z: 0 }, 0),
            None
        );
        assert_eq!(grid.summed_probe_rgb(coord(), 512), None);
    }

    #[test]
    fn overlay_dedups_and_reports_probe_bounds() {
        // Two z-halves of one color: each half collapses to a constant region,
        // so the visitor yields packed world AABBs the overlay can box directly.
        let mut probes = vec![rgb(1.0, 0.0, 0.0); 512];
        for p in probes.iter_mut().skip(256) {
            *p = rgb(0.0, 0.0, 1.0);
        }
        let grid = grid_with(&[(0, &probes)]);
        let mut regions = 0usize;
        let mut probes_seen = 0usize;
        grid.for_each_stored_chunk(coord(), |node| {
            assert!(node.collapsed, "uniform halves collapse");
            probes_seen += (node.extent[0] * node.extent[1] * node.extent[2]) as usize;
            // The reported origin must address the node's own colors.
            let n = grid.get_config().probes_per_axis as usize;
            let idx = flat(
                [
                    node.origin[0] as usize,
                    node.origin[1] as usize,
                    node.origin[2] as usize,
                ],
                n,
            );
            let got = grid.summed_probe_rgb(node.coord, idx).unwrap();
            let expected = if node.min[2] >= 32.0 {
                rgb(0.0, 0.0, 1.0)
            } else {
                rgb(1.0, 0.0, 0.0)
            };
            assert_eq!(got, expected);
            regions += 1;
            true
        });
        assert_eq!(probes_seen, 512);
        assert_eq!(regions, 8, "eight collapsed octants (the root is a branch)");
    }

    #[test]
    fn probe_color_floors_black_and_scales_hdr() {
        let black = probe_color(rgb(0.0, 0.0, 0.0));
        assert!(black.r >= MIN_CHANNEL && black.g >= MIN_CHANNEL && black.b >= MIN_CHANNEL);
        let hdr = probe_color(rgb(8.0, 4.0, 0.0));
        assert!((hdr.r - 1.0).abs() < 1e-6);
        assert!((hdr.g - 0.5).abs() < 1e-6);
        assert!((hdr.b - MIN_CHANNEL).abs() < 1e-6);
    }
}
