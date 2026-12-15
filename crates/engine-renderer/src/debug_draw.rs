use crate::snapshot::{PointLightDraw, RenderSnapshot};

/// One screen-facing light source marker instance (CPU build step, GPU
/// instance stride): world-space center + premultiplied-ready fill color.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LightMarkerGpu {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

/// Warm-yellow fallback fill for lights whose color carries no usable value.
const LIGHT_MARKER_FALLBACK: [f32; 3] = [1.0, 0.82, 0.35];

/// Fill color for a light marker: the light color hue-preserving normalized
/// (brightest channel to 1.0) so HDR-scale intensities still read as their
/// hue instead of clamping to white; warm yellow when the color is black or
/// non-finite.
fn light_marker_fill_color(color: [f32; 3]) -> [f32; 4] {
    // `f32::max` swallows NaN operands and NaN fails every comparison, so
    // finiteness is checked per channel before any arithmetic.
    let max_component = if color.iter().all(|c| c.is_finite()) {
        Some(color[0].max(color[1]).max(color[2]))
    } else {
        None
    };
    let Some(max_component) = max_component.filter(|&m| m > 0.0) else {
        return [
            LIGHT_MARKER_FALLBACK[0],
            LIGHT_MARKER_FALLBACK[1],
            LIGHT_MARKER_FALLBACK[2],
            1.0,
        ];
    };
    [
        (color[0] / max_component).clamp(0.0, 1.0),
        (color[1] / max_component).clamp(0.0, 1.0),
        (color[2] / max_component).clamp(0.0, 1.0),
        1.0,
    ]
}

/// Build one marker per scene point light into `out` (cleared first), in the
/// snapshot's light order so marker positions stay stable frame to frame.
/// Reuses `out`'s allocation across frames; no per-frame allocation once warm.
pub fn light_marker_instances_into(point_lights: &[PointLightDraw], out: &mut Vec<LightMarkerGpu>) {
    out.clear();
    out.extend(point_lights.iter().map(|light| LightMarkerGpu {
        position: light.position,
        color: light_marker_fill_color(light.color),
    }));
}

#[derive(Clone, Copy, Debug)]
pub struct DebugColor {
    pub r: f32,
    pub g: f32,
    pub b: f32,
    pub a: f32,
}

impl DebugColor {
    pub const RED: Self = Self {
        r: 1.0,
        g: 0.0,
        b: 0.0,
        a: 1.0,
    };
    pub const GREEN: Self = Self {
        r: 0.0,
        g: 1.0,
        b: 0.0,
        a: 1.0,
    };
    pub const BLUE: Self = Self {
        r: 0.0,
        g: 0.0,
        b: 1.0,
        a: 1.0,
    };
    pub const YELLOW: Self = Self {
        r: 1.0,
        g: 1.0,
        b: 0.0,
        a: 1.0,
    };
    pub const CYAN: Self = Self {
        r: 0.0,
        g: 1.0,
        b: 1.0,
        a: 1.0,
    };
}

#[derive(Clone, Debug)]
pub enum DebugPrimitive {
    Line {
        start: [f32; 3],
        end: [f32; 3],
        color: DebugColor,
    },
}

#[derive(Clone, Default)]
pub struct DebugDraw {
    pub primitives: Vec<DebugPrimitive>,
}

impl DebugDraw {
    /// Empty draw list. Storage grows on the first push: a frame with no
    /// debug lines (the common case) allocates nothing.
    pub fn new() -> Self {
        Self::default()
    }
    pub fn clear(&mut self) {
        self.primitives.clear();
    }
    pub fn line(&mut self, start: [f32; 3], end: [f32; 3], color: DebugColor) {
        self.primitives
            .push(DebugPrimitive::Line { start, end, color });
    }

    /// Axis-aligned box from min/max corners.
    pub fn aabb(&mut self, min: [f32; 3], max: [f32; 3], color: DebugColor) {
        let c = [
            [min[0], min[1], min[2]],
            [max[0], min[1], min[2]],
            [max[0], max[1], min[2]],
            [min[0], max[1], min[2]],
            [min[0], min[1], max[2]],
            [max[0], min[1], max[2]],
            [max[0], max[1], max[2]],
            [min[0], max[1], max[2]],
        ];
        const EDGES: [[usize; 2]; 12] = [
            [0, 1],
            [1, 2],
            [2, 3],
            [3, 0],
            [4, 5],
            [5, 6],
            [6, 7],
            [7, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];
        for [a, b] in EDGES {
            self.line(c[a], c[b], color);
        }
    }

    /// Oriented box: `center` + `half_extents`, rotation as unit quaternion xyzw.
    pub fn obb(
        &mut self,
        center: [f32; 3],
        half_extents: [f32; 3],
        rotation_xyzw: [f32; 4],
        color: DebugColor,
    ) {
        let (x, y, z, w) = (
            rotation_xyzw[0],
            rotation_xyzw[1],
            rotation_xyzw[2],
            rotation_xyzw[3],
        );
        let mut corners = [[0.0f32; 3]; 8];
        let mut i = 0;
        for sx in [-1.0f32, 1.0] {
            for sy in [-1.0f32, 1.0] {
                for sz in [-1.0f32, 1.0] {
                    let lx = sx * half_extents[0];
                    let ly = sy * half_extents[1];
                    let lz = sz * half_extents[2];
                    // q * v
                    let ix = w * lx + y * lz - z * ly;
                    let iy = w * ly + z * lx - x * lz;
                    let iz = w * lz + x * ly - y * lx;
                    let iw = -x * lx - y * ly - z * lz;
                    let rx = ix * w + iw * -x + iy * -z - iz * -y;
                    let ry = iy * w + iw * -y + iz * -x - ix * -z;
                    let rz = iz * w + iw * -z + ix * -y - iy * -x;
                    corners[i] = [center[0] + rx, center[1] + ry, center[2] + rz];
                    i += 1;
                }
            }
        }
        const EDGES: [[usize; 2]; 12] = [
            [0, 1],
            [1, 3],
            [3, 2],
            [2, 0],
            [4, 5],
            [5, 7],
            [7, 6],
            [6, 4],
            [0, 4],
            [1, 5],
            [2, 6],
            [3, 7],
        ];
        for [a, b] in EDGES {
            self.line(corners[a], corners[b], color);
        }
    }

    /// Wireframe for a point cloud: AABB of verts + all unique hull-ish edges (complete graph if ≤12).
    pub fn convex_wire(&mut self, vertices: &[[f32; 3]], color: DebugColor) {
        if vertices.is_empty() {
            return;
        }
        let mut min = vertices[0];
        let mut max = vertices[0];
        for v in vertices {
            for i in 0..3 {
                min[i] = min[i].min(v[i]);
                max[i] = max[i].max(v[i]);
            }
        }
        self.aabb(min, max, color);
        if vertices.len() <= 12 {
            for i in 0..vertices.len() {
                for j in (i + 1)..vertices.len() {
                    self.line(vertices[i], vertices[j], color);
                }
            }
        }
    }

    pub fn sphere(&mut self, center: [f32; 3], radius: f32, color: DebugColor) {
        self.circle(center, radius, [1.0, 0.0, 0.0], 24, color);
        self.circle(center, radius, [0.0, 1.0, 0.0], 24, color);
        self.circle(center, radius, [0.0, 0.0, 1.0], 24, color);
    }
    pub fn label(&mut self, _pos: [f32; 3], _text: &str, _color: DebugColor) {}
    pub fn circle(
        &mut self,
        center: [f32; 3],
        radius: f32,
        normal: [f32; 3],
        segments: u32,
        color: DebugColor,
    ) {
        let (nx, ny, nz) = (normal[0], normal[1], normal[2]);
        // Pick an arbitrary tangent not parallel to normal
        let (ux, uy, uz) = if nx.abs() < 0.9 {
            let t = (1.0 - nx * nx).sqrt();
            (0.0, nz / t, -ny / t)
        } else {
            let t = (1.0 - ny * ny).sqrt();
            (nz / t, 0.0, -nx / t)
        };
        // Second tangent = normal × u
        let vx = ny * uz - nz * uy;
        let vy = nz * ux - nx * uz;
        let vz = nx * uy - ny * ux;

        let mut prev = None;
        for i in 0..=segments {
            let angle = (i as f32 / segments as f32) * std::f32::consts::TAU;
            let c = angle.cos();
            let s = angle.sin();
            let px = center[0] + (ux * c + vx * s) * radius;
            let py = center[1] + (uy * c + vy * s) * radius;
            let pz = center[2] + (uz * c + vz * s) * radius;
            if let Some((ppx, ppy, ppz)) = prev {
                self.line([ppx, ppy, ppz], [px, py, pz], color);
            }
            prev = Some((px, py, pz));
        }
    }
}

/// Вершина для debug линий: позиция + цвет.
#[repr(C)]
#[derive(Copy, Clone, bytemuck::Pod, bytemuck::Zeroable)]
pub struct DebugVertex {
    pub position: [f32; 3],
    pub color: [f32; 4],
}

/// Converts the snapshot's lines into quads (2 triangles each) into `out`
/// (cleared first): each line → 6 vertices (4 quad corners, 2 triangles).
/// Reuses `out`'s allocation across frames; no per-frame allocation once warm.
pub fn collect_vertices_into(
    snap: &RenderSnapshot,
    line_width: f32,
    max_verts: usize,
    out: &mut Vec<DebugVertex>,
) {
    out.clear();
    let up = [0.0f32, 0.0, 1.0]; // Z-up

    for prim in &snap.debug_draw {
        if out.len() + 6 > max_verts {
            break;
        }
        match prim {
            DebugPrimitive::Line { start, end, color } => {
                let dx = end[0] - start[0];
                let dy = end[1] - start[1];
                let dz = end[2] - start[2];
                let len = (dx * dx + dy * dy + dz * dz).sqrt();
                if len < 0.001 {
                    continue;
                }

                // Направление и нормаль (cross с up)
                let dir = [dx / len, dy / len, dz / len];
                let nx = dir[1] * up[2] - dir[2] * up[1];
                let ny = dir[2] * up[0] - dir[0] * up[2];
                let nz = dir[0] * up[1] - dir[1] * up[0];
                let nl = (nx * nx + ny * ny + nz * nz).sqrt();
                let (nx, ny, nz) = if nl > 0.001 {
                    (nx / nl, ny / nl, nz / nl)
                } else {
                    (1.0, 0.0, 0.0) // fallback
                };

                let hw = line_width * 0.5;
                let c = [color.r, color.g, color.b, color.a];

                // 4 угла квада
                let v0 = [start[0] - nx * hw, start[1] - ny * hw, start[2] - nz * hw];
                let v1 = [start[0] + nx * hw, start[1] + ny * hw, start[2] + nz * hw];
                let v2 = [end[0] - nx * hw, end[1] - ny * hw, end[2] - nz * hw];
                let v3 = [end[0] + nx * hw, end[1] + ny * hw, end[2] + nz * hw];

                // 2 треугольника: (v0, v1, v2) и (v1, v3, v2)
                out.push(DebugVertex {
                    position: v0,
                    color: c,
                });
                out.push(DebugVertex {
                    position: v1,
                    color: c,
                });
                out.push(DebugVertex {
                    position: v2,
                    color: c,
                });
                out.push(DebugVertex {
                    position: v1,
                    color: c,
                });
                out.push(DebugVertex {
                    position: v3,
                    color: c,
                });
                out.push(DebugVertex {
                    position: v2,
                    color: c,
                });
            }
        }
    }
}

#[cfg(test)]
mod collect_vertices_tests {
    use super::*;

    #[test]
    fn collect_vertices_into_reuses_and_clears_the_buffer() {
        let mut snap = RenderSnapshot::new(deerpunk_engine_common::components::ColorLoad::Clear);
        snap.debug_draw = vec![DebugPrimitive::Line {
            start: [0.0; 3],
            end: [1.0, 0.0, 0.0],
            color: DebugColor::RED,
        }];
        // Pre-filled buffer: the caller's scratch carries the previous frame.
        let mut out = vec![
            DebugVertex {
                position: [9.0; 3],
                color: [9.0; 4],
            };
            8
        ];
        collect_vertices_into(&snap, 1.0, 4096, &mut out);
        assert_eq!(out.len(), 6, "one line → two triangles");
        // Same frame twice: the reused buffer must not accumulate.
        collect_vertices_into(&snap, 1.0, 4096, &mut out);
        assert_eq!(out.len(), 6);
    }
}

#[cfg(test)]
mod light_marker_tests {
    use super::*;

    fn light(position: [f32; 3], color: [f32; 3]) -> PointLightDraw {
        PointLightDraw {
            position,
            color,
            intensity: 1.0,
            range: 10.0,
            flags: deerpunk_engine_common::components::LightFlags::ALL,
            shadow_strength: 1.0,
        }
    }

    #[test]
    fn one_marker_per_light_in_snapshot_order() {
        let lights = [
            light([10.0, 0.0, 2.5], [1.0, 0.5, 0.25]),
            light([-3.0, 7.0, 1.0], [0.2, 0.4, 0.9]),
            light([0.0, 0.0, 5.0], [0.0, 1.0, 0.0]),
        ];
        let mut out = Vec::new();
        light_marker_instances_into(&lights, &mut out);
        assert_eq!(out.len(), 3);
        // Order follows the snapshot, not position or color sorting.
        for (marker, li) in out.iter().zip(lights.iter()) {
            assert_eq!(marker.position, li.position);
        }
        // Rebuilding into the same buffer (the per-frame reuse path) is stable.
        let first = out.clone();
        light_marker_instances_into(&lights, &mut out);
        assert_eq!(out, first);
    }

    #[test]
    fn empty_scene_builds_empty_list() {
        let mut out = vec![LightMarkerGpu {
            position: [1.0; 3],
            color: [1.0; 4],
        }];
        light_marker_instances_into(&[], &mut out);
        assert!(out.is_empty());
    }

    #[test]
    fn fill_color_hue_preserved_with_fallback_for_unusable() {
        // Brightest channel normalized to 1.0 keeps the hue across intensities.
        assert_eq!(
            light_marker_fill_color([4.0, 2.0, 1.0]),
            [1.0, 0.5, 0.25, 1.0]
        );
        assert_eq!(
            light_marker_fill_color([0.0, 0.25, 0.5]),
            [0.0, 0.5, 1.0, 1.0]
        );
        // Black and non-finite fall back to the warm yellow.
        let warm = [
            LIGHT_MARKER_FALLBACK[0],
            LIGHT_MARKER_FALLBACK[1],
            LIGHT_MARKER_FALLBACK[2],
            1.0,
        ];
        assert_eq!(light_marker_fill_color([0.0, 0.0, 0.0]), warm);
        assert_eq!(light_marker_fill_color([f32::NAN, 1.0, 0.0]), warm);
    }
}
