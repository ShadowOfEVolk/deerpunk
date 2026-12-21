//! CPU-side clustered forward light assignment (`r_speeds`: `lights n/idx`).
//!
//! Point lights are bucketed once per frame on the CPU into a screen-space
//! cluster grid the mesh shaders iterate instead of the fixed
//! [`crate::renderer::MAX_POINT_LIGHTS`] array (gamedirs opt in through
//! `internal://shaders/inc/clustered_lights.wgsl`). No compute pass: the
//! inputs are the frame's extracted lights plus the camera, the output three
//! storage buffers + one uniform written into the current frame-ring slot.
//!
//! ## Grid
//!
//! Tiles of [`CLUSTER_TILE_PX`] scene pixels over the viewport times
//! [`CLUSTER_SLICES`] depth slices. The slices are exponential between the
//! camera's near and far planes: slice boundaries sit at
//! `near * (far/near)^(s/slices)`, so `slice(t) = floor(slices *
//! log2(t/near) / log2(far/near))`. The cluster index is
//! `(tile_x + tile_y * tiles_x) * slices + slice` — the same formula
//! `cluster_of` in the WGSL include evaluates, mirrored by the tests here.
//!
//! ## Assignment
//!
//! For up to 32 lights, store one light mask per X and Y coordinate in each
//! slice. Their intersection is exactly the set of rectangles at a pixel,
//! without expanding the grid or building a list per cluster. Larger light
//! sets use contiguous lists so shader iteration stays linear.
//!
//! In both encodings a light's view-space centre and radius give, per
//! depth slice, the tile rect of the
//! sphere's cross-section within that slice's depth window (the slab box
//! `[vx ± ρ, vy ± ρ] × [w0, w1]` projected through the clip matrix, `ρ` the
//! widest cross-section radius in the window). Slices whose slab projects
//! entirely off-screen are skipped. A single rect for the whole light would
//! blow up to the full grid for anything near or behind the eye — the
//! near-clamped projection of the full radius covers every tile even when
//! the sphere's actual cross-section there is off-screen — which built
//! hundreds of thousands of entries for a street full of lamps. Because the
//! product is per light and appends are contiguous, one cluster never holds
//! the same light twice. Worst-case cost is
//! `O(lights * covered_tiles * covered_slices)` appends.
//!
//! ## Capacity and overflow
//!
//! The index list caps at [`MAX_CLUSTER_INDICES`] entries and the light
//! storage at [`MAX_CLUSTER_LIGHTS`] lights. On overflow the assignment
//! stops appending for the frame and reports [`ClusterAssignment::truncated`]
//! — the caller logs one rate-limited warning plus the uncapped pair total
//! and the heaviest lights ([`overflow_report`]); shaders shade whatever
//! made it into the buffers, never out of bounds.

/// Scene pixels per tile edge.
pub const CLUSTER_TILE_PX: u32 = 32;

/// Depth slices per tile column (exponential between near and far).
pub const CLUSTER_SLICES: u32 = 24;

/// Light storage capacity (`cluster_lights`, 64 B each).
pub const MAX_CLUSTER_LIGHTS: usize = 1024;

/// Global light-index list capacity (`cluster_indices`): 2 MiB of `u32` per
/// frame-ring slot. Budget = [`MAX_CLUSTER_LIGHTS`] lights × 512 average
/// cluster memberships per light — twice the 265 712 entries the recorded
/// Bistro exterior legitimately needs at the street camera on the current
/// 2560×1440 grid (`bistro_street_camera_need_stays_under_the_cap` pins
/// that number; the near lamps alone cover most tiles of the near slices,
/// so the entry count is genuinely quadratic in nearby lights). An earlier
/// 262 144 sizing was cut from a ~61 000-entry measurement that predated
/// the current grid and light data — it truncated every steady-state
/// street frame by ~1.4%. Real overflows (denser scenes, viewports near
/// the [`MAX_CLUSTER_TILES`] cap) still stop the build and warn with the
/// uncapped need and the heaviest lights ([`overflow_report`]): the frame
/// then shades a prefix of its lights.
pub const MAX_CLUSTER_INDICES: usize = 524288;

/// Tile-count cap (`tiles_x * tiles_y`) so the per-cluster range buffer stays
/// bounded: at the cap the buffer is 32768 * 24 * 8 B = 6 MiB, enough for a
/// 8192x4096 scene target. Larger viewports clamp their tile counts (a few
/// clusters cover more pixels; shading stays correct).
pub const MAX_CLUSTER_TILES: u32 = 32768;

/// Near/far fallback when the mesh clip matrix does not parse: the
/// [`deerpunk_engine_common::components::CameraComponent`] defaults.
pub const FALLBACK_NEAR: f32 = 0.1;
pub const FALLBACK_FAR: f32 = 1024.0;

use crate::frame::context::FrameCtx;
use crate::frame::executor::{PassEncoder, PassToken};
use crate::render_graph::ForwardPass;
use crate::renderer::feature::{PassDecl, RenderFeature};
use crate::renderer::features::gpu_cull::{ring_index, CAMERA_ARENAS, MAX_CAMERAS};
use crate::renderer::Renderer;
use crate::snapshot::PointLightDraw;

/// Screen-space cluster grid of one camera frame. `tiles_x * tiles_y *
/// [`CLUSTER_SLICES`] clusters, tiled row-major over the viewport.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClusterGrid {
    pub tiles_x: u32,
    pub tiles_y: u32,
    /// Scene-render size the tiles cover (`Renderer::scene_size`).
    pub viewport: [u32; 2],
    pub near: f32,
    pub far: f32,
}

impl ClusterGrid {
    pub fn new(viewport: [u32; 2], near: f32, far: f32) -> Self {
        let (tiles_x, tiles_y) = Self::tile_counts(viewport);
        Self {
            tiles_x,
            tiles_y,
            viewport,
            near,
            far,
        }
    }

    /// Tile counts for a viewport: `ceil(size / tile)`, clamped to
    /// [`MAX_CLUSTER_TILES`] total so the range buffer stays bounded (see
    /// the const docs). The same clamp the WGSL include relies on through
    /// the uploaded `tiles_x` / `tiles_y`.
    pub fn tile_counts(viewport: [u32; 2]) -> (u32, u32) {
        let mut tiles_x = viewport[0].div_ceil(CLUSTER_TILE_PX).max(1);
        let mut tiles_y = viewport[1].div_ceil(CLUSTER_TILE_PX).max(1);
        while tiles_x * tiles_y > MAX_CLUSTER_TILES {
            if tiles_x >= tiles_y {
                tiles_x -= 1;
            } else {
                tiles_y -= 1;
            }
        }
        (tiles_x, tiles_y)
    }

    pub fn cluster_count(&self) -> u32 {
        self.tiles_x * self.tiles_y * CLUSTER_SLICES
    }

    /// `slices / log2(far/near)` — scales a `log2(depth/near)` into slice
    /// units. Both the CPU assignment and the WGSL `cluster_of` multiply by
    /// this; the uniform uploads it so the shader recomputes nothing.
    pub fn slice_scale(&self) -> f32 {
        CLUSTER_SLICES as f32 / (self.far / self.near).log2()
    }

    /// Slice holding positive view depth `t` (the exponentials above).
    pub fn slice_of_depth(&self, t: f32) -> u32 {
        let s = ((t.max(self.near) / self.near).log2() * self.slice_scale())
            .clamp(0.0, CLUSTER_SLICES as f32 - 1.0);
        s as u32
    }

    /// Cluster index for tile `(tile_x, tile_y)` and `slice` — the WGSL
    /// `cluster_of` formula (see the include).
    pub fn cluster_index(&self, tile_x: u32, tile_y: u32, slice: u32) -> u32 {
        (tile_x + tile_y * self.tiles_x) * CLUSTER_SLICES + slice
    }
}

/// Near/far planes from the mesh clip matrix
/// (`coord::view_proj_world_mesh_clip`: rotation-only view ×
/// `perspective_rh_wgpu`). The projection's clip-z row scales every view
/// axis by `A = far/(far-near)` — the view rotation is orthonormal, so `A`
/// is the row's length — and its translation column carries `-near * A`;
/// inverting the two recovers the planes. Returns the documented fallbacks
/// for matrices without that shape (identity / orthographic).
pub fn near_far_from_mesh_clip(view_proj: &[[f32; 4]; 4]) -> (f32, f32) {
    let a = (view_proj[0][2] * view_proj[0][2]
        + view_proj[1][2] * view_proj[1][2]
        + view_proj[2][2] * view_proj[2][2])
        .sqrt();
    let near = -view_proj[3][2] / a;
    if !a.is_finite() || a <= 1.0 || !near.is_finite() || near <= 0.0 {
        return (FALLBACK_NEAR, FALLBACK_FAR);
    }
    let far = near * a / (a - 1.0);
    if !far.is_finite() || far <= near {
        return (FALLBACK_NEAR, FALLBACK_FAR);
    }
    (near, far)
}

/// Per-frame assignment result the renderer uploads (see `mesh.rs`).
#[derive(Debug)]
pub struct ClusterAssignment {
    pub grid: ClusterGrid,
    /// `false` when the frame has no lights: shaders read zero light counts
    /// without touching the (stale) storage buffers.
    pub enabled: bool,
    /// Per-slice X then Y light masks, or a light-index list in cluster order.
    pub indices: Vec<u32>,
    /// `(offset, count)` into `indices` per cluster, cluster-index order.
    pub ranges: Vec<[u32; 2]>,
    /// Per-cluster fill cursors (pass-2 scratch; all zero between frames).
    cursors: Vec<u32>,
    /// Per-light slice bounds shared by both passes (pass scratch; the
    /// first `lights` entries are valid mid-`assign`).
    bounds: Vec<Option<LightClusters>>,
    /// Slice-coverage bitmasks per tile row/column of each light's union
    /// rect (frame scratch; see [`LightClusters`]).
    row_masks: Vec<u32>,
    col_masks: Vec<u32>,
    /// Per-light cluster memberships of the last `assign` (pass scratch and
    /// overflow diagnostics; slot `i` belongs to uploaded light `i`).
    light_pairs: Vec<u32>,
    /// Uncapped cluster memberships the frame's lights need in total: what
    /// [`MAX_CLUSTER_INDICES`] is sized against. Reaches the cap only on
    /// overflow — everything fits otherwise.
    pub total_pairs: usize,
    /// Lights that fit the storage cap (the prefix uploaded).
    pub uploaded_lights: u32,
    /// The index list or light storage hit its cap: the frame is incomplete.
    pub truncated: bool,
}

impl Default for ClusterAssignment {
    fn default() -> Self {
        Self {
            grid: ClusterGrid::new([1, 1], FALLBACK_NEAR, FALLBACK_FAR),
            enabled: false,
            indices: Vec::new(),
            ranges: Vec::new(),
            cursors: Vec::new(),
            bounds: Vec::new(),
            row_masks: Vec::new(),
            col_masks: Vec::new(),
            light_pairs: Vec::new(),
            total_pairs: 0,
            uploaded_lights: 0,
            truncated: false,
        }
    }
}

/// Row 3 is the camera's forward axis (`clip.w` is positive view depth).
/// Off-axis projections add a forward component to rows 0/1; remove it
/// before normalizing to recover the camera's orthogonal right/up axes.
fn camera_axes(view_proj: &[[f32; 4]; 4]) -> ([f32; 3], [f32; 3], [f32; 3]) {
    let row = |r: usize| glam::Vec3::new(view_proj[0][r], view_proj[1][r], view_proj[2][r]);
    let forward = row(3).normalize_or_zero();
    let lateral = |r: usize| {
        let axis = row(r);
        (axis - forward * axis.dot(forward))
            .normalize_or_zero()
            .to_array()
    };
    (lateral(0), lateral(1), forward.to_array())
}

fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// clip = view_proj * (world - camera_pos) for a world-space offset.
fn clip_from_delta(view_proj: &[[f32; 4]; 4], d: [f32; 3]) -> [f32; 4] {
    let mut c = [0.0; 4];
    for (i, ci) in c.iter_mut().enumerate() {
        *ci = view_proj[0][i] * d[0]
            + view_proj[1][i] * d[1]
            + view_proj[2][i] * d[2]
            + view_proj[3][i];
    }
    c
}

/// Inclusive `(tile_x, tile_y)` rect of one slice's slab projection.
type TileRect = ((u32, u32), (u32, u32));

/// One light's conservative cluster bounds as [`light_clusters`] computes
/// them: the slice range the sphere's depth span maps to and, per slice,
/// the inclusive tile rect of the sphere's cross-section within that
/// slice's depth window (`None` = the slab projects entirely off-screen or
/// the window is empty). [`assign`] derives the walk form (union rect +
/// row/column coverage masks) from this.
#[derive(Debug, Clone, Copy)]
struct LightTiles {
    slice: (u32, u32),
    tiles: [Option<TileRect>; CLUSTER_SLICES as usize],
}

/// The pass 1/pass 2 walk form of one light's bounds: the union tile rect
/// and, per union row/column, the slice-coverage bitmask (bit `s` = slice
/// `s`'s rect covers that row/column). A tile's covered slices are then
/// `row_mask[y] & col_mask[x]` — one AND per tile instead of a per-slice
/// rect test. The masks live in the frame scratch
/// ([`ClusterAssignment::row_masks`] / [`ClusterAssignment::col_masks`]).
#[derive(Debug, Clone, Copy)]
struct LightClusters {
    /// Inclusive slice range the sphere's depth span maps to.
    slice: (u32, u32),
    /// Union of the per-slice rects (the walk's outer tile bounds).
    union: (u32, u32, u32, u32),
    /// `(start, len)` of this light's row masks in the frame scratch.
    row_span: (u32, u32),
    /// `(start, len)` of this light's column masks in the frame scratch.
    col_span: (u32, u32),
}

/// Slice boundary depths of `grid`: `near * (far/near)^(s/slices)` for
/// `s` in `0..=slices` (`slice_depths[s]..slice_depths[s + 1]` is slice
/// `s`'s depth window).
fn slice_depths(grid: &ClusterGrid) -> [f32; CLUSTER_SLICES as usize + 1] {
    let ratio = grid.far / grid.near;
    let mut depths = [0.0; CLUSTER_SLICES as usize + 1];
    for (s, depth) in depths.iter_mut().enumerate() {
        *depth = grid.near * ratio.powf(s as f32 / CLUSTER_SLICES as f32);
    }
    depths
}

/// Conservative cluster bounds of one light, computed per slice: slice `s`'s
/// window `[w0, w1]` (the slice's exponential depth boundaries clamped to
/// the sphere's `[centre - r, centre + r]` span) contains every fragment the
/// sphere can light in that slice. The view-space box
/// `[vx ± ρ, vy ± ρ] × [w0, w1]` — `ρ` the widest cross-section radius in
/// the window, at `clamp(centre_depth, w0, w1)` — contains the sphere's
/// slab, and a box's NDC bounds are the projections of its corners
/// (`x/z` over a box with positive `z` is extreme at corners). A slice whose
/// box misses the viewport entirely lights no rendered fragment and is
/// dropped: a single whole-light rect would instead clamp into the edge
/// tiles, and the near-clamped full radius projected at `near` covers every
/// tile for anything straddling the near plane.
fn light_clusters(
    light: &PointLightDraw,
    grid: &ClusterGrid,
    axes: ([f32; 3], [f32; 3], [f32; 3]),
    view_proj: &[[f32; 4]; 4],
    camera_pos: [f32; 3],
    slice_depths: &[f32; CLUSTER_SLICES as usize + 1],
) -> Option<LightTiles> {
    let (right, up, forward) = axes;
    let near = slice_depths[0];
    let far = slice_depths[CLUSTER_SLICES as usize];
    let radius = light.range.max(1.0);
    let d = [
        light.position[0] - camera_pos[0],
        light.position[1] - camera_pos[1],
        light.position[2] - camera_pos[2],
    ];
    let centre_depth = dot(forward, d);
    // Entirely behind the near plane or beyond far: no slice holds it.
    if centre_depth + radius <= near || centre_depth - radius >= far {
        return None;
    }
    let slice = (
        grid.slice_of_depth(centre_depth - radius),
        grid.slice_of_depth(centre_depth + radius),
    );
    let vx = dot(right, d);
    let vy = dot(up, d);
    let viewport = [grid.viewport[0] as f32, grid.viewport[1] as f32];

    let mut tiles = [None; CLUSTER_SLICES as usize];
    for s in slice.0..=slice.1 {
        let s = s as usize;
        let w0 = slice_depths[s].max(centre_depth - radius);
        let w1 = slice_depths[s + 1].min(centre_depth + radius);
        if w0 >= w1 {
            // The span only touches the slice's boundary point.
            continue;
        }
        let peak = centre_depth.clamp(w0, w1);
        let rho = (radius * radius - (peak - centre_depth) * (peak - centre_depth))
            .max(0.0)
            .sqrt();
        let mut ndc_lo = [f32::INFINITY; 2];
        let mut ndc_hi = [f32::NEG_INFINITY; 2];
        let mut any_front = false;
        for cz in [w0, w1] {
            for cy in [vy - rho, vy + rho] {
                for cx in [vx - rho, vx + rho] {
                    let delta = [
                        right[0] * cx + up[0] * cy + forward[0] * cz,
                        right[1] * cx + up[1] * cy + forward[1] * cz,
                        right[2] * cx + up[2] * cy + forward[2] * cz,
                    ];
                    let clip = clip_from_delta(view_proj, delta);
                    if clip[3] > 0.0 {
                        any_front = true;
                        ndc_lo[0] = ndc_lo[0].min(clip[0] / clip[3]);
                        ndc_lo[1] = ndc_lo[1].min(clip[1] / clip[3]);
                        ndc_hi[0] = ndc_hi[0].max(clip[0] / clip[3]);
                        ndc_hi[1] = ndc_hi[1].max(clip[1] / clip[3]);
                    }
                }
            }
        }
        if !any_front || ndc_lo[0] > 1.0 || ndc_hi[0] < -1.0 || ndc_lo[1] > 1.0 || ndc_hi[1] < -1.0
        {
            // Nothing of this slab is on screen.
            continue;
        }
        // NDC [-1, 1] → scene pixels → tiles, inclusive bounds. The pixel
        // space is the fragment stage's `@builtin(position)` (`cluster_of`
        // samples it directly), where ndc +y is the *top* row — the same
        // viewport y flip `aabb_screen_rect` applies — so the y pair swaps
        // under the mapping.
        let px_lo = (ndc_lo[0].max(-1.0) * 0.5 + 0.5) * viewport[0];
        let px_hi = (ndc_hi[0].max(-1.0) * 0.5 + 0.5) * viewport[0];
        let py_lo = (0.5 - ndc_hi[1].min(1.0) * 0.5) * viewport[1];
        let py_hi = (0.5 - ndc_lo[1].max(-1.0) * 0.5) * viewport[1];
        let tile = |lo: f32, hi: f32, tiles: u32| -> (u32, u32) {
            (
                ((lo.max(0.0) as u32) / CLUSTER_TILE_PX).min(tiles - 1),
                ((hi.max(0.0) as u32) / CLUSTER_TILE_PX).min(tiles - 1),
            )
        };
        tiles[s] = Some((
            tile(px_lo, px_hi, grid.tiles_x),
            tile(py_lo, py_hi, grid.tiles_y),
        ));
    }
    Some(LightTiles { slice, tiles })
}

/// Union tile rect of a per-slice rect table (`None` slices skipped).
fn union_rect(tiles: &[Option<TileRect>; CLUSTER_SLICES as usize]) -> (u32, u32, u32, u32) {
    let mut acc: Option<(u32, u32, u32, u32)> = None;
    for rect in tiles.iter().flatten() {
        let ((x0, x1), (y0, y1)) = *rect;
        acc = Some(match acc {
            Some((ux0, ux1, uy0, uy1)) => (ux0.min(x0), ux1.max(x1), uy0.min(y0), uy1.max(y1)),
            None => (x0, x1, y0, y1),
        });
    }
    acc.unwrap_or((0, 0, 0, 0))
}

/// Returns whether binding 6 contains axis masks rather than list indices.
/// Keep the original light numbering (including culled lights): the shader
/// walks set bits in ascending order, just like the list path.
fn assign_for_upload(
    lights: &[PointLightDraw],
    view_proj: &[[f32; 4]; 4],
    camera_pos: [f32; 3],
    grid: ClusterGrid,
    out: &mut ClusterAssignment,
) -> bool {
    let width = grid.tiles_x as usize;
    let stride = width + grid.tiles_y as usize;
    let words = stride * CLUSTER_SLICES as usize;
    if lights.len() > u32::BITS as usize || words > MAX_CLUSTER_INDICES {
        assign(
            lights,
            view_proj,
            camera_pos,
            grid.viewport,
            grid.near,
            grid.far,
            out,
        );
        return false;
    }

    out.grid = grid;
    out.enabled = !lights.is_empty();
    out.uploaded_lights = lights.len() as u32;
    out.truncated = false;
    out.total_pairs = 0;
    out.ranges.clear();
    out.indices.clear();
    if lights.is_empty() {
        return false;
    }

    out.indices.resize(words, 0);
    let axes = camera_axes(view_proj);
    let depths = slice_depths(&grid);
    for (i, light) in lights.iter().enumerate() {
        let Some(bounds) = light_clusters(light, &grid, axes, view_proj, camera_pos, &depths)
        else {
            continue;
        };
        for (s, rect) in bounds.tiles.into_iter().enumerate() {
            let Some(((x0, x1), (y0, y1))) = rect else {
                continue;
            };
            let base = s * stride;
            let (xs, ys) = out.indices[base..base + stride].split_at_mut(width);
            for mask in &mut xs[x0 as usize..=x1 as usize] {
                *mask |= 1 << i;
            }
            for mask in &mut ys[y0 as usize..=y1 as usize] {
                *mask |= 1 << i;
            }
            out.total_pairs += ((x1 - x0 + 1) * (y1 - y0 + 1)) as usize;
        }
    }
    true
}

/// Assign the frame's lights to the cluster grid of `camera_pos` /
/// `view_proj` (mesh clip form, `clip = view_proj * (world - camera_pos)`)
/// over `viewport` scene pixels and the `near`/`far` planes.
///
/// Two passes over the lights: count per cluster, turn the counts into
/// prefix-sum offsets, then write the light indices at their exact slots.
/// The per-light slice bounds are computed once into `out.bounds` and
/// shared by both passes. One append per light and cluster — no cluster
/// ever holds a light twice — and every cluster's block is contiguous in
/// the index list. Pass 1 keeps appending until the list is full, then
/// keeps only tallying: the capped prefix lands in the buffers and the
/// uncapped need lands in `out.total_pairs` / the per-light pair counts
/// behind [`overflow_report`]. Pass 2 writes the same capped prefix with
/// `out.truncated` set. Worst-case cost is
/// `O(lights * covered_tiles * covered_slices)` per pass. Reuses
/// `out.indices` / `out.ranges` / `out.cursors` / `out.bounds` /
/// `out.row_masks` / `out.col_masks` capacity
/// across frames (no steady-state allocation).
pub fn assign(
    lights: &[PointLightDraw],
    view_proj: &[[f32; 4]; 4],
    camera_pos: [f32; 3],
    viewport: [u32; 2],
    near: f32,
    far: f32,
    out: &mut ClusterAssignment,
) {
    out.indices.clear();
    out.truncated = false;
    out.uploaded_lights = lights.len().min(MAX_CLUSTER_LIGHTS) as u32;
    out.grid = ClusterGrid::new(viewport, near, far);
    out.total_pairs = 0;
    out.enabled = !lights.is_empty();
    if !out.enabled {
        out.ranges.clear();
        return;
    }
    let count = out.grid.cluster_count() as usize;
    out.ranges.truncate(count);
    bytemuck::fill_zeroes(&mut out.ranges);
    out.ranges.resize(count, [0; 2]);
    out.cursors.clear();
    out.cursors.resize(out.grid.cluster_count() as usize, 0);

    let axes = camera_axes(view_proj);
    let depths = slice_depths(&out.grid);

    // Slice bounds once per light, shared by both passes; the per-row and
    // per-column coverage masks turn the per-tile slice test into one AND.
    out.bounds.clear();
    out.row_masks.clear();
    out.col_masks.clear();
    out.light_pairs.clear();
    out.light_pairs.resize(out.uploaded_lights as usize, 0);
    for light in lights.iter().take(out.uploaded_lights as usize) {
        let Some(bounds) = light_clusters(light, &out.grid, axes, view_proj, camera_pos, &depths)
        else {
            out.bounds.push(None);
            continue;
        };
        let (slice, tiles) = (bounds.slice, bounds.tiles);
        let (ux0, ux1, uy0, uy1) = union_rect(&tiles);
        let row_span = (out.row_masks.len() as u32, uy1 - uy0 + 1);
        for tile_y in uy0..=uy1 {
            let mut mask = 0u32;
            for s in slice.0..=slice.1 {
                let Some(((_, _), (y0, y1))) = tiles[s as usize] else {
                    continue;
                };
                if tile_y >= y0 && tile_y <= y1 {
                    mask |= 1 << s;
                }
            }
            out.row_masks.push(mask);
        }
        let col_span = (out.col_masks.len() as u32, ux1 - ux0 + 1);
        for tile_x in ux0..=ux1 {
            let mut mask = 0u32;
            for s in slice.0..=slice.1 {
                let Some(((x0, x1), (_, _))) = tiles[s as usize] else {
                    continue;
                };
                if tile_x >= x0 && tile_x <= x1 {
                    mask |= 1 << s;
                }
            }
            out.col_masks.push(mask);
        }
        out.bounds.push(Some(LightClusters {
            slice,
            union: (ux0, ux1, uy0, uy1),
            row_span,
            col_span,
        }));
    }

    // Pass 1: per-cluster counts, capped. Once the list is full the ranges
    // keep the capped prefix (what the shaders may read), but the walk
    // continues to tally the uncapped need per light — `total_pairs` and
    // [`overflow_report`] are only consumed on overflow. The walk goes
    // tile outermost, slice innermost: the cluster layout is
    // `(tile) * slices + slice`, so each tile's slice window is one
    // contiguous run in the range buffer instead of a 24-pair stride.
    let mut counted = 0usize;
    let mut saturated = false;
    for (light_idx, bounds) in out.bounds.iter().enumerate() {
        let Some(b) = bounds else {
            continue;
        };
        let (ux0, ux1, uy0, uy1) = b.union;
        let rows =
            &out.row_masks[b.row_span.0 as usize..b.row_span.0 as usize + b.row_span.1 as usize];
        let cols =
            &out.col_masks[b.col_span.0 as usize..b.col_span.0 as usize + b.col_span.1 as usize];
        let mut pairs = 0usize;
        for tile_y in uy0..=uy1 {
            let row_mask = rows[(tile_y - uy0) as usize];
            if row_mask == 0 {
                continue;
            }
            let row = tile_y * out.grid.tiles_x;
            for tile_x in ux0..=ux1 {
                let mask = row_mask & cols[(tile_x - ux0) as usize];
                if mask == 0 {
                    continue;
                }
                let base = ((row + tile_x) * CLUSTER_SLICES) as usize;
                let bits = mask.count_ones() as usize;
                pairs += bits;
                if saturated {
                    continue;
                }
                if counted + bits <= MAX_CLUSTER_INDICES {
                    let mut m = mask;
                    while m != 0 {
                        let s = m.trailing_zeros() as usize;
                        m &= m - 1;
                        out.ranges[base + s][1] += 1;
                    }
                    counted += bits;
                    saturated = counted >= MAX_CLUSTER_INDICES;
                } else {
                    // The cap is crossed inside this tile: one pair per
                    // covered slice, so appending in slice order until full
                    // stops exactly at the cap.
                    let mut m = mask;
                    while m != 0 {
                        let s = m.trailing_zeros() as usize;
                        m &= m - 1;
                        if counted < MAX_CLUSTER_INDICES {
                            out.ranges[base + s][1] += 1;
                            counted += 1;
                        }
                    }
                    saturated |= counted >= MAX_CLUSTER_INDICES;
                }
            }
        }
        out.truncated |= saturated;
        out.light_pairs[light_idx] = pairs as u32;
        out.total_pairs += pairs;
    }

    // Prefix sums: every covered cluster gets its contiguous block offset.
    let mut cursor = 0u32;
    for range in out.ranges.iter_mut() {
        if range[1] > 0 {
            range[0] = cursor;
            cursor += range[1];
        }
    }
    out.indices.resize(counted, 0);

    // Pass 2: write the indices at their prefix-summed slots. The walk is
    // the same order as pass 1 (tile outermost, slice innermost), so the
    // per-cluster cursors track exactly the slots pass 1 counted; the
    // `counted` bound stops inside the truncated light at the same entry.
    // A tile's covered-slice state is gathered once into local cursors and
    // offsets — the pair work then only writes the (scattered,
    // L2-resident) index list — and the cursors go back per tile.
    let mut written = 0usize;
    'fill: for light_idx in 0..out.bounds.len() {
        let Some(b) = out.bounds[light_idx] else {
            continue;
        };
        let (ux0, ux1, uy0, uy1) = b.union;
        let rows =
            &out.row_masks[b.row_span.0 as usize..b.row_span.0 as usize + b.row_span.1 as usize];
        let cols =
            &out.col_masks[b.col_span.0 as usize..b.col_span.0 as usize + b.col_span.1 as usize];
        for tile_y in uy0..=uy1 {
            let row_mask = rows[(tile_y - uy0) as usize];
            if row_mask == 0 {
                continue;
            }
            let row = tile_y * out.grid.tiles_x;
            for tile_x in ux0..=ux1 {
                let mask = row_mask & cols[(tile_x - ux0) as usize];
                if mask == 0 {
                    continue;
                }
                let base = ((row + tile_x) * CLUSTER_SLICES) as usize;
                let mut offsets = [0u32; CLUSTER_SLICES as usize];
                let mut cursors = [0u32; CLUSTER_SLICES as usize];
                let mut m = mask;
                while m != 0 {
                    let s = m.trailing_zeros() as usize;
                    m &= m - 1;
                    offsets[s] = out.ranges[base + s][0];
                    cursors[s] = out.cursors[base + s];
                }
                m = mask;
                let mut stop = false;
                while m != 0 {
                    let s = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let slot = offsets[s] + cursors[s];
                    out.indices[slot as usize] = light_idx as u32;
                    cursors[s] += 1;
                    written += 1;
                    if written >= counted {
                        stop = true;
                        break;
                    }
                }
                m = mask;
                while m != 0 {
                    let s = m.trailing_zeros() as usize;
                    m &= m - 1;
                    out.cursors[base + s] = cursors[s];
                }
                if stop {
                    break 'fill;
                }
            }
        }
    }
}

/// Diagnostics lines for an overflowed frame, for the caller to log behind
/// its rate limit: the uncapped pair total against the cap, then the
/// heaviest lights with the extents that made them heavy (position, range,
/// union tile rect, slice span). Empty when the frame did not overflow.
/// Formats only on overflow — the steady-state path never calls this.
pub fn overflow_report(assign: &ClusterAssignment, lights: &[PointLightDraw]) -> Vec<String> {
    if !assign.truncated {
        return Vec::new();
    }
    let mut lines = vec![format!(
        "clustered lights overflow: uncapped need {} pairs against the {}-entry list ({} lights in, {} uploaded)",
        assign.total_pairs,
        MAX_CLUSTER_INDICES,
        lights.len(),
        assign.uploaded_lights,
    )];
    let mut ranked: Vec<(u32, usize)> = assign
        .light_pairs
        .iter()
        .enumerate()
        .filter(|(_, &pairs)| pairs > 0)
        .map(|(light_idx, &pairs)| (pairs, light_idx))
        .collect();
    ranked.sort_unstable_by_key(|&(pairs, _)| std::cmp::Reverse(pairs));
    for &(pairs, light_idx) in ranked.iter().take(10) {
        let light = &lights[light_idx];
        let extent = match assign.bounds.get(light_idx) {
            Some(Some(b)) => format!(
                "tiles x[{}..{}] y[{}..{}] slices [{}..{}]",
                b.union.0, b.union.1, b.union.2, b.union.3, b.slice.0, b.slice.1
            ),
            _ => "no bounds".to_string(),
        };
        lines.push(format!(
            "  light {light_idx} pos [{:.1}, {:.1}, {:.1}] range {:.1} pairs {pairs}: {extent}",
            light.position[0], light.position[1], light.position[2], light.range,
        ));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::coord::{perspective_rh_wgpu, view_proj_world_mesh_clip};
    use glam::Quat;

    pub(crate) const BISTRO_LIGHTS: [([f32; 3], f32); 102] = [
        ([2.918, -13.104, 4.592], 3.5),
        ([2.040, -15.202, 4.639], 3.5),
        ([2.451, -14.215, 5.042], 3.5),
        ([2.454, -14.207, 5.134], 3.5),
        ([1.150, -17.328, 4.833], 3.5),
        ([-10.894, 0.880, 6.297], 3.5),
        ([-13.234, 0.096, 6.269], 3.5),
        ([-12.141, 0.437, 6.734], 3.5),
        ([-12.133, 0.435, 6.831], 3.5),
        ([-15.607, -0.706, 6.394], 3.5),
        ([-6.831, -5.455, 6.945], 3.5),
        ([-8.784, -6.612, 7.089], 3.5),
        ([-7.858, -6.046, 7.446], 3.5),
        ([-7.849, -6.036, 7.538], 3.5),
        ([-10.761, -7.778, 7.379], 3.5),
        ([-2.775, 21.495, 7.701], 3.5),
        ([-2.099, 20.911, 7.898], 3.5),
        ([-2.093, 20.907, 7.911], 3.5),
        ([-4.108, 22.711, 8.118], 3.5),
        ([-5.268, 14.721, 6.799], 3.5),
        ([-6.858, 15.912, 6.936], 3.5),
        ([-6.085, 15.357, 7.245], 3.5),
        ([-6.074, 15.353, 7.310], 3.5),
        ([-8.201, 10.752, 6.875], 3.5),
        ([-10.069, 11.805, 7.036], 3.5),
        ([-9.164, 11.314, 7.364], 3.5),
        ([-9.150, 11.310, 7.450], 3.5),
        ([-11.953, 12.872, 7.338], 3.5),
        ([-3.306, -9.058, 7.002], 3.5),
        ([-4.598, -10.910, 7.286], 3.5),
        ([-3.970, -10.000, 7.576], 3.5),
        ([-3.960, -9.984, 7.666], 3.5),
        ([-5.899, -12.772, 7.718], 3.5),
        ([10.522, -13.988, 7.165], 3.5),
        ([9.733, -15.917, 7.506], 3.5),
        ([10.129, -14.960, 7.738], 3.5),
        ([10.137, -14.941, 7.822], 3.5),
        ([8.943, -17.855, 7.987], 3.5),
        ([11.734, -6.700, 3.843], 9.0),
        ([-0.081, 11.523, 3.832], 9.0),
        ([-1.796, 7.522, 3.875], 9.0),
        ([2.951, -3.536, 3.893], 9.0),
        ([7.364, -5.282, 3.884], 9.0),
        ([-29.459, 9.381, 13.815], 6.0),
        ([-25.857, 3.288, 13.830], 6.0),
        ([-19.879, -3.660, 13.830], 6.0),
        ([15.728, 33.501, 5.466], 6.0),
        ([-10.684, 27.072, 9.678], 6.0),
        ([-3.394, 29.250, 6.632], 9.0),
        ([-13.491, 18.260, 6.371], 3.5),
        ([-19.101, 15.390, 6.328], 3.5),
        ([-28.371, 23.907, 6.333], 9.0),
        ([-43.026, 33.695, 5.139], 9.0),
        ([-45.623, 27.509, 5.139], 9.0),
        ([-39.336, 18.895, 6.307], 9.0),
        ([-32.271, 11.501, 6.328], 9.0),
        ([33.222, -20.411, 6.354], 9.0),
        ([39.141, -37.066, 7.237], 6.0),
        ([48.012, -21.605, 6.354], 9.0),
        ([14.371, 32.133, 7.151], 9.0),
        ([28.250, 55.047, 7.037], 9.0),
        ([28.839, 66.507, 7.037], 9.0),
        ([-27.611, 6.058, 6.328], 9.0),
        ([-21.438, -1.941, 6.328], 9.0),
        ([62.077, -54.314, 6.929], 6.0),
        ([53.289, -38.558, 6.929], 6.0),
        ([34.527, -30.112, 6.929], 6.0),
        ([12.503, -13.854, 6.929], 9.0),
        ([-2.811, -16.064, 6.929], 9.0),
        ([-3.341, -7.441, 6.929], 9.0),
        ([-15.444, -3.339, 6.929], 3.5),
        ([-33.309, 29.184, 6.929], 9.0),
        ([56.164, -29.314, 6.929], 6.0),
        ([78.924, -54.973, 6.929], 6.0),
        ([5.977, 34.015, 6.929], 9.0),
        ([-6.932, 6.705, 6.921], 9.0),
        ([17.489, 54.040, 6.688], 6.0),
        ([20.267, 40.959, 4.977], 6.0),
        ([5.720, -4.489, 6.592], 6.0),
        ([-0.718, -1.195, 4.285], 6.0),
        ([7.712, 45.533, 3.842], 6.0),
        ([-1.899, 6.867, 6.592], 6.0),
        ([12.388, -7.127, 6.592], 6.0),
        ([33.842, -37.409, 4.858], 6.0),
        ([11.623, 27.013, 5.169], 6.0),
        ([51.341, -21.720, 4.273], 6.0),
        ([-2.885, 3.584, 4.267], 9.0),
        ([40.375, -39.170, 3.841], 6.0),
        ([44.271, -40.814, 3.841], 6.0),
        ([6.350, 43.928, 3.842], 6.0),
        ([1.504, 13.179, 6.592], 6.0),
        ([19.532, 37.865, 4.269], 6.0),
        ([17.314, 34.062, 4.322], 6.0),
        ([5.797, 19.828, 5.169], 6.0),
        ([55.390, -23.393, 4.273], 6.0),
        ([42.307, -40.044, 3.841], 6.0),
        ([3.377, 16.653, 6.592], 6.0),
        ([11.573, 51.066, 4.857], 6.0),
        ([8.910, -5.751, 6.592], 6.0),
        ([4.860, 42.436, 3.842], 6.0),
        ([2.050, -3.038, 6.592], 6.0),
        ([-0.124, 10.159, 6.592], 6.0),
    ];

    fn light(pos: [f32; 3], range: f32) -> PointLightDraw {
        PointLightDraw {
            position: pos,
            color: [1.0, 1.0, 1.0],
            intensity: 1.0,
            range,
            flags: deerpunk_engine_common::components::LightFlags::ALL,
            shadow_strength: 1.0,
        }
    }

    /// Camera yaw/pitch 0 (forward +y) at the origin, the engine's clip form
    /// (rotation-only view: the eye position rides in `camera_pos`).
    fn camera(near: f32, far: f32, aspect: f32) -> [[f32; 4]; 4] {
        let proj = perspective_rh_wgpu(60.0_f32.to_radians(), aspect, near, far);
        view_proj_world_mesh_clip(proj, Quat::IDENTITY).to_cols_array_2d()
    }

    fn grid_640(near: f32, far: f32) -> ClusterGrid {
        ClusterGrid::new([640, 640], near, far)
    }

    fn assign_one(
        light: PointLightDraw,
        cam: [[f32; 4]; 4],
        viewport: [u32; 2],
    ) -> ClusterAssignment {
        let mut out = ClusterAssignment::default();
        assign(&[light], &cam, [0.0; 3], viewport, 0.1, 1024.0, &mut out);
        out
    }

    /// A light in front of the camera covers the centre tiles and exactly
    /// the slices its depth span maps to.
    #[test]
    fn front_light_covers_centre_tiles_and_slice_range() {
        let cam = camera(0.1, 1024.0, 1.0);
        let out = assign_one(light([0.0, 5.0, 0.0], 2.0), cam, [640, 640]);
        assert!(out.enabled && !out.truncated);
        let grid = grid_640(0.1, 1024.0);
        assert_eq!((out.grid.tiles_x, out.grid.tiles_y), (20, 20));

        // Depth span [3, 7] between the exponential slice boundaries.
        let s_lo = grid.slice_of_depth(3.0);
        let s_hi = grid.slice_of_depth(7.0);
        assert!(
            s_lo < s_hi,
            "expected a multi-slice span, got {s_lo}..{s_hi}"
        );

        // Centre of the screen: NDC (0, 0) → pixel (320, 320) → tile (10, 10).
        let mut lit = 0;
        for slice in s_lo..=s_hi {
            let cluster = grid.cluster_index(10, 10, slice) as usize;
            let range = out.ranges[cluster];
            assert_eq!(range[1], 1, "cluster {slice}: light 0 only");
            assert_eq!(out.indices[range[0] as usize], 0);
            lit += 1;
        }
        assert_eq!(lit, 4);
        // Every covered cluster's block lands inside the index list.
        assert_eq!(
            out.indices.len(),
            out.ranges.iter().map(|r| r[1] as usize).sum::<usize>()
        );
        // No stray cluster outside the range holds anything.
        for (c, r) in out.ranges.iter().enumerate() {
            if r[1] > 0 {
                let slice = (c % CLUSTER_SLICES as usize) as u32;
                assert!((slice >= s_lo && slice <= s_hi), "unexpected slice {slice}");
            }
        }
    }

    #[test]
    fn axis_masks_match_list_order_across_cameras_and_light_count_changes() {
        let mut lights = vec![light([0.0, -5.0, 0.0], 1.0); 33];
        lights[0] = light([1.0, 5.0, -1.0], 3.0);
        lights[7] = light([-4.0, 5.0, 2.0], 3.0);
        lights[31] = light([0.0, 1.0, 0.0], 4.0);
        let mut out = ClusterAssignment::default();
        let mut lists = ClusterAssignment::default();
        for (n, size, near, far) in [
            (33, [321, 159], 0.1, 1024.0),
            (32, [321, 159], 0.1, 1024.0),
            (1, [127, 191], 0.02, 48.0),
            (0, [127, 191], 0.02, 48.0),
            (8, [321, 159], 0.1, 1024.0),
            (33, [321, 159], 0.1, 1024.0),
        ] {
            let grid = ClusterGrid::new(size, near, far);
            let cam = camera(near, far, size[0] as f32 / size[1] as f32);
            let lights = &lights[..n];
            let masked = assign_for_upload(lights, &cam, [0.0; 3], grid, &mut out);
            assign(lights, &cam, [0.0; 3], size, near, far, &mut lists);
            assert_eq!(out.enabled, n != 0);
            assert_eq!(out.total_pairs, lists.indices.len());
            if !masked {
                assert!(n == 0 || n > 32);
                assert_eq!(out.ranges, lists.ranges);
                assert_eq!(out.indices, lists.indices);
                continue;
            }
            for (c, &[offset, count]) in lists.ranges.iter().enumerate() {
                let tile = c as u32 / CLUSTER_SLICES;
                let base = (c as u32 % CLUSTER_SLICES) * (grid.tiles_x + grid.tiles_y);
                let mut mask = out.indices[(base + tile % grid.tiles_x) as usize]
                    & out.indices[(base + grid.tiles_x + tile / grid.tiles_x) as usize];
                for &index in &lists.indices[offset as usize..(offset + count) as usize] {
                    assert_eq!(mask.trailing_zeros(), index);
                    mask &= mask - 1;
                }
                assert_eq!(mask, 0);
            }
        }
    }

    #[test]
    fn shifted_camera_assigns_light_to_window_center() {
        let mut projection = perspective_rh_wgpu(std::f32::consts::FRAC_PI_2, 1.0, 0.1, 1024.0);
        projection.z_axis.x = 0.75;
        projection.z_axis.y = -0.5;
        let rotation = Quat::from_rotation_y(0.3);
        let matrix = view_proj_world_mesh_clip(projection, rotation).to_cols_array_2d();
        let eye = glam::Vec3::new(3.0, -8.0, 2.0);
        // At depth 20 the shifted window center is 15 right and 10 down.
        let center = eye + rotation * glam::Vec3::new(15.0, 20.0, -10.0);
        let lights = [light(center.to_array(), 1.0)];
        let grid = grid_640(0.1, 1024.0);
        let mut out = ClusterAssignment::default();

        assert!(assign_for_upload(&lights, &matrix, eye.to_array(), grid, &mut out));
        let base = (grid.slice_of_depth(20.0) * (grid.tiles_x + grid.tiles_y)) as usize;
        let center_x = (grid.tiles_x / 2) as usize;
        let center_y = (grid.tiles_x + grid.tiles_y / 2) as usize;
        assert_eq!(out.indices[base + center_x] & out.indices[base + center_y], 1);
    }

    /// A light entirely behind the camera covers nothing.
    #[test]
    fn light_behind_camera_covers_nothing() {
        let cam = camera(0.1, 1024.0, 1.0);
        let out = assign_one(light([0.0, -5.0, 0.0], 2.0), cam, [640, 640]);
        assert!(out.enabled && !out.truncated);
        assert!(out.indices.is_empty());
        assert!(out.ranges.iter().all(|r| r[1] == 0));
    }

    /// A far light lands in the last slices only.
    #[test]
    fn far_light_lands_in_last_slice() {
        let cam = camera(0.1, 1024.0, 1.0);
        let grid = grid_640(0.1, 1024.0);
        let out = assign_one(light([0.0, 900.0, 0.0], 20.0), cam, [640, 640]);
        assert!(out.enabled && !out.truncated);
        // Depth span [880, 920] — the top of the exponential ladder.
        assert_eq!(grid.slice_of_depth(880.0), CLUSTER_SLICES - 1);
        assert_eq!(grid.slice_of_depth(920.0), CLUSTER_SLICES - 1);
        let cluster = grid.cluster_index(10, 10, CLUSTER_SLICES - 1) as usize;
        let range = out.ranges[cluster];
        assert_eq!(range[1], 1);
        assert_eq!(out.indices[range[0] as usize], 0);
        // Radius 20 at depth ~900 spans ±12 px: a 2×2 tile block, last slice.
        assert_eq!(out.ranges.iter().map(|r| r[1] as usize).sum::<usize>(), 4);
    }

    /// Many lights over one tile accumulate into that cluster's block.
    #[test]
    fn forty_lights_give_one_tile_forty_indices() {
        let cam = camera(0.1, 1024.0, 1.0);
        let grid = grid_640(0.1, 1024.0);
        // All 40 lights project inside the centre tile and one slice: depth
        // ~100 (radius 1 → a few pixels on screen, one tile wide) and tiny
        // position steps.
        let lights: Vec<_> = (0..40)
            .map(|i| light([0.02 * i as f32, 100.0, 0.0], 1.0))
            .collect();
        let mut out = ClusterAssignment::default();
        assign(&lights, &cam, [0.0; 3], [640, 640], 0.1, 1024.0, &mut out);
        let slice = grid.slice_of_depth(100.0);
        let cluster = grid.cluster_index(10, 10, slice) as usize;
        let range = out.ranges[cluster];
        assert_eq!(range[1], 40);
        // The cluster's contiguous block holds exactly the 40 lights, in
        // extract order.
        assert_eq!(
            &out.indices[range[0] as usize..range[0] as usize + 40],
            &(0..40).collect::<Vec<_>>()
        );
        assert_eq!(
            out.indices.len(),
            out.ranges.iter().map(|r| r[1] as usize).sum::<usize>()
        );
        assert_eq!(out.uploaded_lights, 40);
        assert!(!out.truncated);
    }

    /// Four lights covering every tile and slice fill 4 × 400 × 24 = 38 400
    /// entries — over the old 32 768 cap, inside the current budget.
    #[test]
    fn four_fullscreen_lights_fit_the_cap() {
        let cam = camera(0.1, 1024.0, 1.0);
        let lights: Vec<_> = (0..4).map(|_| light([0.0, 512.0, 0.0], 5000.0)).collect();
        let mut out = ClusterAssignment::default();
        assign(&lights, &cam, [0.0; 3], [640, 640], 0.1, 1024.0, &mut out);
        assert!(!out.truncated, "38 400 entries must fit the cap");
        assert_eq!(out.indices.len(), 4 * 400 * 24);
        // Every cluster holds at most one of the four per light: no cluster
        // got a duplicate append of the same light.
        for r in &out.ranges {
            assert!(r[1] <= lights.len() as u32);
        }
    }

    /// Hitting the index cap stops the assignment and flags the frame.
    #[test]
    fn overflow_sets_truncated_flag() {
        let cam = camera(0.1, 1024.0, 1.0);
        // One light covering every tile and slice: 400 tiles * 24 slices
        // = 9600 appends; fifty-six exceed the 524288 cap.
        let lights: Vec<_> = (0..56).map(|_| light([0.0, 512.0, 0.0], 5000.0)).collect();
        let mut out = ClusterAssignment::default();
        assign(&lights, &cam, [0.0; 3], [640, 640], 0.1, 1024.0, &mut out);
        assert!(out.truncated);
        // The list holds exactly its cap while the diagnostics report the
        // whole uncapped need: 56 × 9600 = 537 600.
        assert_eq!(out.indices.len(), MAX_CLUSTER_INDICES);
        assert_eq!(out.total_pairs, 56 * 9600);
        // The truncated ranges stay internally consistent: every block is
        // inside the index list.
        let mut end = 0;
        for r in &out.ranges {
            if r[1] > 0 {
                assert_eq!(r[0] as usize, end, "blocks stay contiguous");
                end = r[0] as usize + r[1] as usize;
            }
        }
        assert_eq!(end, out.indices.len());
        // ...and every cluster holds at most one light per light: no
        // cluster got a duplicate append of the same light.
        for r in &out.ranges {
            assert!(r[1] <= lights.len() as u32);
        }
        // The overflow report names the uncapped need and ten heaviest
        // lights with their extents.
        let report = overflow_report(&out, &lights);
        assert_eq!(report.len(), 11, "summary + top-10");
        assert!(
            report[0].contains("uncapped need 537600 pairs"),
            "{}",
            report[0]
        );
        assert!(
            report[0].contains("56 lights in, 56 uploaded"),
            "{}",
            report[0]
        );
        for line in &report[1..] {
            assert!(line.contains("pairs 9600"), "{}", line);
            assert!(
                line.contains("tiles x[0..19] y[0..19] slices [0..23]"),
                "{}",
                line
            );
        }
    }

    /// Tightness against the recorded Bistro exterior configuration: the
    /// 102 authored KHR_lights_punctual lights (world poses the engine
    /// extracts, dumped and audited at the street camera; ranges from the
    /// glTF light classes) over the real 2560×1440 grid need a fraction of
    /// the list cap. Whole-light rects or other over-attribution blow past
    /// the band and saturate the cap (that is the truncation regression);
    /// bounds that drop coverage fail the completeness test above.
    #[test]
    fn bistro_street_camera_need_stays_under_the_cap() {
        // 102 Bistro exterior lights at the street-camera scene: world
        // positions as the engine extracts them (transform audit dump),
        // ranges from the glTF light classes.

        let cam = camera(0.1, 1024.0, 16.0 / 9.0);
        let lights: Vec<_> = BISTRO_LIGHTS
            .iter()
            .map(|&(pos, range)| light(pos, range))
            .collect();
        let mut out = ClusterAssignment::default();
        assign(
            &lights,
            &cam,
            [0.0, 1.6, 10.0],
            [2560, 1440],
            0.1,
            1024.0,
            &mut out,
        );
        assert!(
            !out.truncated,
            "need {} pairs, cap {}",
            out.total_pairs, MAX_CLUSTER_INDICES
        );
        // Measured 265 712 on the recorded table. The band keeps the bound
        // tight: a third either way means lights went missing or the
        // bounds went conservative again (the cap is 524 288, so the
        // truncated cap-sizing regression that shipped as
        // "clustered lights truncated" would re-fail `!truncated` first).
        assert!(
            (200_000..320_000).contains(&out.total_pairs),
            "{} pairs is outside the tightness band — bounds or light set changed",
            out.total_pairs
        );
        assert_eq!(out.indices.len(), out.total_pairs);
        assert_eq!(out.uploaded_lights, 102);
    }

    /// A light fully off-screen but in front of the camera covers nothing:
    /// the tile clamp must not fold it into the edge tiles.
    #[test]
    fn off_screen_light_covers_nothing() {
        let cam = camera(0.1, 1024.0, 1.0);
        // Half a 60°/1:1 frustum at depth 10 is ~5.8 units wide: the whole
        // sphere sits beyond NDC x = 1 while its depth span is in range.
        let out = assign_one(light([30.0, 10.0, 0.0], 2.0), cam, [640, 640]);
        assert!(out.enabled && !out.truncated);
        assert!(
            out.indices.is_empty(),
            "off-screen light built {} indices",
            out.indices.len()
        );
        assert!(out.ranges.iter().all(|r| r[1] == 0));
        // The diagnostics agree: zero pairs, not clamped-in edge tiles.
        assert_eq!(out.total_pairs, 0);
    }

    /// A lamp behind the camera whose sphere pokes past the near plane far
    /// off-axis lights nothing: per-slice slabs of it project off-screen at
    /// every depth (the old whole-light rect built 11 slices × all tiles).
    #[test]
    fn near_straddling_lamp_off_axis_covers_nothing() {
        let cam = camera(0.1, 1024.0, 1.0);
        // Centre 3 behind the eye, 20 below the frustum, radius 9: the
        // sphere spans view depths [0.1, 6] but every cross-section sits
        // around lateral y = -20.
        let out = assign_one(light([0.0, -3.0, -20.0], 9.0), cam, [640, 640]);
        assert!(out.enabled && !out.truncated);
        assert!(
            out.indices.is_empty(),
            "off-axis straddling lamp built {} indices",
            out.indices.len()
        );
        assert!(out.ranges.iter().all(|r| r[1] == 0));
    }

    /// A near-straddling lamp dead-centre in front of the eye covers an
    /// exact cluster count: the near slices clamp to the full tile grid and
    /// the far slices taper with the shrinking cross-section. Guards both
    /// over-attribution (the old whole-light rect built far more) and
    /// under-coverage of the near-plane geometry.
    #[test]
    fn near_straddling_lamp_exact_pairs() {
        let cam = camera(0.1, 1024.0, 1.0);
        let out = assign_one(light([0.0, 2.5, 0.0], 3.0), cam, [640, 640]);
        assert!(out.enabled && !out.truncated);
        // Depth span [-0.5, 5.5] = slices 0..=10; slices 0..=9 clamp to the
        // full 20×20 tile grid (400 × 10), slice 10 tapers to a 16×16 block
        // (4000 + 256).
        assert_eq!(out.total_pairs, 4256);
        assert_eq!(out.indices.len(), 4256);
        // Slice 0 reaches the corner tiles of the grid.
        let grid = grid_640(0.1, 1024.0);
        for (tx, ty) in [(0, 0), (19, 0), (0, 19), (19, 19)] {
            assert_eq!(
                out.ranges[grid.cluster_index(tx, ty, 0) as usize][1],
                1,
                "tile ({tx},{ty}) slice 0"
            );
        }
    }

    /// Conservativeness of the per-slice bounds: every sampled on-screen
    /// fragment inside a light's sphere finds that light in its cluster.
    /// Guards against dropping slices the fragment shading still needs.
    #[test]
    fn lit_fragments_always_find_their_light() {
        let cam = camera(0.1, 1024.0, 1.0);
        let grid = grid_640(0.1, 1024.0);
        // Centre on axis, straddling the near plane, off-axis in front,
        // camera-adjacent and huge: the geometries that drove the old
        // whole-light rect.
        let cases = [
            light([0.0, 5.0, 0.0], 2.0),
            light([0.0, 2.5, 0.0], 3.0),
            light([4.0, 8.0, -3.0], 5.0),
            light([0.5, 1.2, 0.0], 4.0),
            // Lower and upper frustum edge: these only light their own
            // clusters when the NDC → `@builtin(position)` mapping uses the
            // same viewport y flip the WGSL sampler sees (regression for the
            // build assigning edge lights to the mirrored tile rows).
            light([4.0, 8.0, -3.4], 3.0),
            light([-3.0, 6.0, 3.0], 2.0),
        ];
        for (light_idx, l) in cases.iter().enumerate() {
            let mut out = ClusterAssignment::default();
            assign(&[*l], &cam, [0.0; 3], [640, 640], 0.1, 1024.0, &mut out);
            assert!(!out.truncated);

            let (right, up, forward) = camera_axes(&cam);
            let radius = l.range.max(1.0);
            let d = l.position;
            let c = dot(forward, d);
            let vx = dot(right, d);
            let vy = dot(up, d);
            let mut sampled = 0u32;
            let depth_lo = (c - radius).max(0.1);
            let depth_hi = (c + radius).min(40.0);
            for step in 0..48 {
                let depth = depth_lo + (depth_hi - depth_lo) * (step as f32 + 0.5) / 48.0;
                if depth > c + radius {
                    continue;
                }
                let rho = (radius * radius - (depth - c) * (depth - c))
                    .max(0.0)
                    .sqrt();
                // Eight directions, two radii: a ring inside the
                // cross-section disc at this depth.
                for k in 0..8 {
                    let ang = k as f32 * std::f32::consts::TAU / 8.0;
                    let (dx, dy) = (ang.cos(), ang.sin());
                    for frac in [0.4_f32, 0.9] {
                        let fx = vx + dx * rho * frac;
                        let fy = vy + dy * rho * frac;
                        let clip = clip_from_delta(
                            &cam,
                            [
                                right[0] * fx + up[0] * fy + forward[0] * depth,
                                right[1] * fx + up[1] * fy + forward[1] * depth,
                                right[2] * fx + up[2] * fy + forward[2] * depth,
                            ],
                        );
                        if clip[3] <= 0.0 {
                            continue;
                        }
                        let ndc = [clip[0] / clip[3], clip[1] / clip[3]];
                        if ndc[0].abs() > 1.0 || ndc[1].abs() > 1.0 {
                            continue;
                        }
                        // The pixel → tile → cluster mapping of the WGSL
                        // `cluster_of`: `@builtin(position)` coordinates,
                        // where ndc +y is the top row (the same viewport
                        // y flip `aabb_screen_rect` applies). Mirrored by
                        // `cluster_formula_matches_wgsl`.
                        let px = (ndc[0] * 0.5 + 0.5) * 640.0;
                        let py = (0.5 - ndc[1] * 0.5) * 640.0;
                        let tile_x = ((px.max(0.0) as u32) / CLUSTER_TILE_PX).min(grid.tiles_x - 1);
                        let tile_y = ((py.max(0.0) as u32) / CLUSTER_TILE_PX).min(grid.tiles_y - 1);
                        let cluster =
                            grid.cluster_index(tile_x, tile_y, grid.slice_of_depth(depth)) as usize;
                        let range = out.ranges[cluster];
                        assert!(
                            range[1] > 0,
                            "light {light_idx}: fragment ndc ({:?}) depth {depth} \
                             found an empty cluster {cluster}",
                            ndc
                        );
                        assert!(
                            out.indices[range[0] as usize..range[0] as usize + range[1] as usize]
                                .contains(&0),
                            "light {light_idx}: fragment ndc ({:?}) depth {depth} \
                             shaded by cluster {cluster} without it",
                            ndc
                        );
                        sampled += 1;
                    }
                }
            }
            assert!(sampled > 20, "sampler saw only {sampled} lit fragments");
        }
    }

    /// The tile+slice formula the WGSL include evaluates must agree with the
    /// CPU grid: a table of pixel/depth pairs computed both ways.
    #[test]
    fn cluster_formula_matches_wgsl() {
        let grid = ClusterGrid::new([1280, 720], 0.1, 1024.0);
        let slice_scale = grid.slice_scale();
        // The exact float/int ops of WGSL `cluster_of`.
        let wgsl = |px: f32, py: f32, clip_w: f32| -> u32 {
            let tile_x = (px.max(0.0) as u32) / CLUSTER_TILE_PX;
            let tile_x = tile_x.min(grid.tiles_x - 1);
            let tile_y = (py.max(0.0) as u32) / CLUSTER_TILE_PX;
            let tile_y = tile_y.min(grid.tiles_y - 1);
            let t = clip_w.max(grid.near);
            let s = (t / grid.near).log2() * slice_scale;
            let s = s.clamp(0.0, CLUSTER_SLICES as f32 - 1.0);
            let slice = s as u32;
            (tile_x + tile_y * grid.tiles_x) * CLUSTER_SLICES + slice
        };
        let mut checked = 0;
        for px in [0.0_f32, 0.5, 31.9, 32.0, 639.5, 640.0, 1279.5] {
            for py in [0.0_f32, 31.9, 32.0, 719.5] {
                for depth in [
                    -1.0_f32, // behind the near plane clamps to slice 0
                    0.0, 0.1, 0.2, 1.0, 5.0, 100.0, 1023.0, 5000.0,
                ] {
                    let cpu_tile_x = ((px.max(0.0) as u32) / CLUSTER_TILE_PX).min(grid.tiles_x - 1);
                    let cpu_tile_y = ((py.max(0.0) as u32) / CLUSTER_TILE_PX).min(grid.tiles_y - 1);
                    let cpu =
                        grid.cluster_index(cpu_tile_x, cpu_tile_y, grid.slice_of_depth(depth));
                    assert_eq!(cpu, wgsl(px, py, depth), "pixel ({px},{py}) depth {depth}");
                    checked += 1;
                }
            }
        }
        assert!(checked >= 200);
        // Spot values, 0.1/1024 planes (scale = 24/log2(10240) ≈ 1.80157):
        // slice(floor(log2(t/near) * scale)).
        assert_eq!(grid.slice_of_depth(0.1), 0);
        assert_eq!(grid.slice_of_depth(1.0), 5); // log2(10) * 1.80157 = 5.985
        assert_eq!(grid.slice_of_depth(5.0), 10); // log2(50) * 1.80157 = 10.167
        assert_eq!(grid.slice_of_depth(100.0), 17); // log2(1000) * 1.80157 = 17.957
        assert_eq!(grid.slice_of_depth(1024.0), CLUSTER_SLICES - 1);
        assert_eq!(grid.slice_of_depth(5000.0), CLUSTER_SLICES - 1);
    }

    /// near/far round-trip through the engine's clip matrix.
    #[test]
    fn near_far_from_mesh_clip_roundtrip() {
        for (near, far) in [(0.1_f32, 1024.0), (0.02, 48.0), (0.5, 512.0)] {
            let cam = camera(near, far, 16.0 / 9.0);
            let (n, f) = near_far_from_mesh_clip(&cam);
            assert!((n - near).abs() < 1e-4, "near {n} vs {near}");
            assert!((f - far).abs() / far < 1e-3, "far {f} vs {far}");
        }
        // Identity (no camera yet): documented fallback.
        let identity = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        assert_eq!(
            near_far_from_mesh_clip(&identity),
            (FALLBACK_NEAR, FALLBACK_FAR)
        );
    }
}

/// The clustered-lights provider: per (camera, ring) light/index/range/grid
/// buffers (group 2 bindings 5–8), the CPU assignment scratch and the
/// overflow-warning throttle. Its `prepare` runs at the provider's registry
/// position (after the geometry prepass, before the mesh pass binds the
/// lights group) and fills the buffers for the current camera; the mesh
/// passes consume them through the lights bind group
/// ([`crate::renderer::Renderer::ensure_lights_bind_groups`] keys on
/// [`Self::buffers_version`]).
pub(crate) struct ClusteredLights {
    /// The frame's light storage, the global index list, the per-cluster
    /// ranges and the small grid uniform, per (camera, ring) flat slot.
    /// Ranges/grid are
    /// recreated with the scene size (`ensure_buffers`,
    /// [`Self::buffers_version`] tells the bind-group rebuild).
    lights_bufs: [wgpu::Buffer; CAMERA_ARENAS],
    indices_bufs: [wgpu::Buffer; CAMERA_ARENAS],
    ranges_bufs: [wgpu::Buffer; CAMERA_ARENAS],
    grid_bufs: [wgpu::Buffer; CAMERA_ARENAS],
    /// Scene size the current ranges/grid buffers are sized for
    /// (`None` = the 1-tile placeholders from `new`).
    buffers_size: Option<(u32, u32)>,
    /// Bumped whenever the ranges/grid buffers move; the lights bind groups
    /// cache it next to the shadow/AO versions.
    buffers_version: u64,
    /// CPU assignment scratch — cleared and refilled every frame, no
    /// steady-state allocation.
    assign: ClusterAssignment,
    /// Light storage upload scratch (the capped light prefix, `write_buffer`
    /// takes a byte slice of it): points first, then spots.
    light_scratch: Vec<crate::renderer::GpuLight>,
    /// Bounding-sphere inputs for [`assign`] (points then spots, same order
    /// as [`Self::light_scratch`]); position/range only.
    bounds_scratch: Vec<PointLightDraw>,
    /// Last `truncated` warning time: one per second, not one per frame.
    last_warn: Option<std::time::Instant>,
}

impl ClusteredLights {
    pub(crate) fn new(device: &wgpu::Device) -> Self {
        // Light storage and index list are fixed-capacity; the ranges/grid
        // start as 1-tile placeholders and are recreated for the real scene
        // size on the first light upload.
        let lights_bufs: [wgpu::Buffer; CAMERA_ARENAS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cluster lights {slot}")),
                size: (MAX_CLUSTER_LIGHTS * std::mem::size_of::<crate::renderer::GpuLight>())
                    as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let indices_bufs: [wgpu::Buffer; CAMERA_ARENAS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cluster indices {slot}")),
                size: (MAX_CLUSTER_INDICES * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let ranges_bufs: [wgpu::Buffer; CAMERA_ARENAS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cluster ranges {slot}")),
                size: (CLUSTER_SLICES as u64)
                    .saturating_mul(std::mem::size_of::<[u32; 2]>() as u64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        let grid_bufs: [wgpu::Buffer; CAMERA_ARENAS] = std::array::from_fn(|slot| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cluster grid {slot}")),
                size: std::mem::size_of::<crate::renderer::ClusterGridUniform>() as u64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            })
        });
        Self {
            lights_bufs,
            indices_bufs,
            ranges_bufs,
            grid_bufs,
            buffers_size: None,
            buffers_version: 0,
            assign: ClusterAssignment::default(),
            light_scratch: Vec::new(),
            bounds_scratch: Vec::new(),
            last_warn: None,
        }
    }

    /// Buffers the lights bind groups bind (mesh-side group-2 build).
    pub(crate) fn lights_bufs(&self) -> &[wgpu::Buffer; CAMERA_ARENAS] {
        &self.lights_bufs
    }

    pub(crate) fn indices_bufs(&self) -> &[wgpu::Buffer; CAMERA_ARENAS] {
        &self.indices_bufs
    }

    pub(crate) fn ranges_bufs(&self) -> &[wgpu::Buffer; CAMERA_ARENAS] {
        &self.ranges_bufs
    }

    pub(crate) fn grid_bufs(&self) -> &[wgpu::Buffer; CAMERA_ARENAS] {
        &self.grid_bufs
    }

    /// Version the lights bind groups cache: bumped when the ranges/grid
    /// buffers were recreated (scene-size change).
    pub(crate) fn buffers_version(&self) -> u64 {
        self.buffers_version
    }

    /// Lights uploaded into the frame's cluster storage prefix (what the
    /// trace's direct-light loop may iterate; the DDGI uniform consumes it).
    pub(crate) fn light_count(&self) -> u32 {
        self.assign.uploaded_lights
    }

    /// Size the range buffers for `size` scene pixels (`tiles_x * tiles_y *
    /// slices` `(offset, count)` pairs per ring slot). No-op while they
    /// match; a reallocation bumps [`Self::buffers_version`], which rebuilds
    /// the lights bind groups before the next mesh pass binds them. The
    /// fixed-capacity light/index/grid buffers never move.
    fn ensure_buffers(&mut self, device: &wgpu::Device, size: (u32, u32)) {
        let (tiles_x, tiles_y) = ClusterGrid::tile_counts([size.0, size.1]);
        // Cameras may alternate resolutions in a single submission. Only grow
        // the backing storage; each camera still has its own exact grid.
        if let Some((w, h)) = self.buffers_size {
            let (x, y) = ClusterGrid::tile_counts([w, h]);
            if x * y >= tiles_x * tiles_y {
                return;
            }
        }
        let ranges_size = ((tiles_x * tiles_y * CLUSTER_SLICES) as u64)
            .saturating_mul(std::mem::size_of::<[u32; 2]>() as u64);
        for slot in 0..CAMERA_ARENAS {
            // Plain reassignment, no `destroy()`: bind groups built earlier
            // in the frame (the sun-shadow pass binds group 2 before the
            // first light upload) still reference the old buffers, and a
            // destroyed buffer fails their submit. Dropping defers the free
            // until the last bind group is gone.
            self.ranges_bufs[slot] = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(&format!("cluster ranges {slot}")),
                size: ranges_size.max(std::mem::size_of::<[u32; 2]>() as u64),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        self.buffers_size = Some(size);
        self.buffers_version += 1;
    }

    /// One `truncated` warning per second, with the numbers that hit the
    /// caps and the uncapped pair the cap is sized against.
    fn warn_overflow(&mut self, indices: usize, lights_len: usize, report: &[String]) {
        let now = std::time::Instant::now();
        if self
            .last_warn
            .is_some_and(|t| now.duration_since(t) < std::time::Duration::from_secs(1))
        {
            return;
        }
        self.last_warn = Some(now);
        log::warn!(
            "clustered lights truncated: {} lights, {} indices against caps {}/{} — the frame shades a prefix of its lights",
            lights_len,
            indices,
            MAX_CLUSTER_LIGHTS,
            MAX_CLUSTER_INDICES,
        );
        for line in report {
            log::warn!("{}", line);
        }
    }
}

impl RenderFeature for ClusteredLights {
    const DECLS: &'static [PassDecl] = crate::renderer::feature::decls::CLUSTERED_LIGHTS;

    fn prepare(r: &mut Renderer, ctx: &mut FrameCtx<'_>) {
        let target = ctx.hdr_view.texture();
        let (scene_w, scene_h) = (target.width(), target.height());
        let ring = r.frame_ring();
        // Per (camera, ring): the cluster storage is written by every camera's
        // prepare before the frame's single submit, so a ring-shared buffer
        // would hand the world pass the overlay camera's clusters.
        let slot = ring_index(ctx.camera.min(MAX_CAMERAS - 1), ring);
        let (near, far) = near_far_from_mesh_clip(&ctx.snapshot.view_proj);
        let cluster = &mut r.clustered;
        // One cluster light list: points (kind 0) then spots (kind 1). The
        // cluster index space addresses this order; a spot is bounded by its
        // range sphere and the cone is applied in the shader.
        cluster.bounds_scratch.clear();
        cluster.light_scratch.clear();
        // Surface paths carry real lights with a positive `shadow_strength`;
        // pure-volumetric rows (no SURFACES, no screen-space shadows) never
        // enter the cluster list at all — the flag gates, not the sign.
        use deerpunk_engine_common::components::LightFlags;
        let surfaces = LightFlags::SURFACES;
        let strength = |flags: LightFlags, value: f32| {
            if flags.contains(LightFlags::SCREEN_SPACE_SHADOWS) {
                value.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        for pl in ctx.snapshot.point_lights.iter() {
            if !pl.flags.contains(surfaces) {
                continue;
            }
            cluster.bounds_scratch.push(pl.clone());
            cluster.light_scratch.push(crate::renderer::GpuLight {
                position: pl.position,
                range: pl.range.max(1.0),
                color: pl.color,
                intensity: pl.intensity,
                direction: [0.0; 3],
                cos_outer: 0.0,
                cos_inner: 0.0,
                kind: 0,
                cookie: 0,
                shadow_strength: strength(pl.flags, pl.shadow_strength),
            });
        }
        for s in ctx.snapshot.spot_lights.iter() {
            if !s.flags.contains(surfaces) {
                continue;
            }
            cluster.bounds_scratch.push(PointLightDraw {
                position: s.position,
                color: s.color,
                intensity: s.intensity,
                range: s.range,
                flags: s.flags,
                shadow_strength: s.shadow_strength,
            });
            cluster.light_scratch.push(crate::renderer::GpuLight {
                position: s.position,
                range: s.range.max(1.0),
                color: s.color,
                intensity: s.intensity,
                direction: s.direction,
                cos_outer: s.outer_angle.cos(),
                cos_inner: s.inner_angle.cos(),
                kind: 1,
                cookie: r.texture_set.cookie(s.cookie),
                shadow_strength: strength(s.flags, s.shadow_strength),
            });
        }
        // Virtual lights join the cluster list only (never the fixed arrays):
        // negative `shadow_strength` marks them. Never upload negative zero.
        for vl in ctx.snapshot.volume_lights.iter() {
            let l = &vl.light;
            if !l.flags.is_virtual() || l.shadow_strength <= 0.0 || l.intensity <= 0.0 {
                continue;
            }
            let is_point = l.inner_angle == 0.0 && l.outer_angle == 0.0;
            cluster.bounds_scratch.push(PointLightDraw {
                position: l.position,
                color: l.color,
                intensity: l.intensity,
                range: l.range,
                flags: l.flags,
                shadow_strength: l.shadow_strength,
            });
            cluster.light_scratch.push(crate::renderer::GpuLight {
                position: l.position,
                range: l.range.max(1.0),
                color: l.color,
                intensity: l.intensity,
                direction: l.direction,
                cos_outer: if is_point { 0.0 } else { l.outer_angle.cos() },
                cos_inner: if is_point { 0.0 } else { l.inner_angle.cos() },
                kind: if is_point { 0 } else { 1 },
                cookie: r.texture_set.cookie(l.cookie),
                shadow_strength: -l.shadow_strength.min(1.0),
            });
        }
        let axis_masks = assign_for_upload(
            &cluster.bounds_scratch,
            &ctx.snapshot.view_proj,
            ctx.snapshot.camera_pos,
            ClusterGrid::new([scene_w, scene_h], near, far),
            &mut cluster.assign,
        );
        if !cluster.assign.ranges.is_empty() {
            cluster.ensure_buffers(&r.gpu.device, (scene_w, scene_h));
        }
        let uploaded_lights = cluster.assign.uploaded_lights;
        let indices_len = cluster.assign.indices.len();
        let truncated = cluster.assign.truncated;
        let grid = cluster.assign.grid;
        let enabled = cluster.assign.enabled;
        if ctx.primary {
            ctx.prof.cluster_lights = uploaded_lights;
            ctx.prof.cluster_indices = if axis_masks {
                cluster.assign.total_pairs as u32
            } else {
                indices_len as u32
            };
        }
        if truncated {
            let report = overflow_report(&cluster.assign, &cluster.bounds_scratch);
            cluster.warn_overflow(indices_len, cluster.bounds_scratch.len(), &report);
        }

        // The grid uniform always goes up (it carries `enabled`); with no
        // lights the stale storage stays unread.
        let uniform = crate::renderer::ClusterGridUniform {
            tiles_x: grid.tiles_x,
            tiles_y: grid.tiles_y,
            slices: CLUSTER_SLICES,
            light_count: uploaded_lights,
            near: grid.near,
            slice_scale: grid.slice_scale(),
            enabled: enabled as u32,
            axis_masks: axis_masks as u32,
        };
        r.gpu
            .queue
            .write_buffer(&cluster.grid_bufs[slot], 0, bytemuck::bytes_of(&uniform));
        if !enabled {
            return;
        }
        cluster.light_scratch.truncate(uploaded_lights as usize);
        r.gpu.queue.write_buffer(
            &cluster.lights_bufs[slot],
            0,
            bytemuck::cast_slice(&cluster.light_scratch),
        );
        r.gpu.queue.write_buffer(
            &cluster.indices_bufs[slot],
            0,
            bytemuck::cast_slice(&cluster.assign.indices),
        );
        if !axis_masks {
            r.gpu.queue.write_buffer(
                &cluster.ranges_bufs[slot],
                0,
                bytemuck::cast_slice(&cluster.assign.ranges),
            );
        }
    }

    fn enabled(_pass: ForwardPass, _r: &Renderer, _ctx: &FrameCtx<'_>) -> bool {
        // No passes: the executor never asks.
        false
    }

    fn encode(
        _pass: ForwardPass,
        _r: &mut Renderer,
        _ctx: &mut FrameCtx<'_>,
        _enc: &mut PassEncoder<'_>,
        _token: PassToken,
    ) {
        // No passes: nothing to encode (the token proves the executor called).
    }
}
