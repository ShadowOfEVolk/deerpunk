//! Collider wireframe debug draw (`r_phys_debug`).
//!
//! Bit 0 (client): the world (map) collider part under the crosshair.
//! Bit 1 (server): player capsules + prop colliders (`RigidBody` +
//! `ArenaColliders`) around the local player — built on the sim thread from the
//! real server world/backend ([`build_server_lines`] via the host's
//! `PhysDebugShare`) and published to the local host, so server-only compound
//! detail (e.g. a pot's retaining cups) is visible. Geometry is the real arena
//! shape (`physics.debug_parts`/`debug_shape`), never the visual mesh or a
//! fabricated bound; a remote client has no server world, so it shows nothing.

use crate::client_engine::{DebugColor, DebugDrawBuf};
use deerpunk_engine_common::components::{CameraComponent, TransformComponent};
use deerpunk_engine_common::physics::{
    categories, ArenaColliders, CharacterController, ColliderPart, PhysCollider, PhysicsBackend,
    ShapeGeom, ARENA_COLLIDERS_MAX, BODY_TYPE_STATIC, PARTS_HANDLE_INVALID, SHAPE_HANDLE_INVALID,
};
use deerpunk_engine_common::world::World;
use glam::{Quat, Vec3};

use deerpunk_engine_common::cvar::CvarSystem;

const MAX_DIST: f32 = 4096.0;

/// `r_phys_debug` bit 0 — the coarse static world part under the crosshair.
pub const SHOW_WORLD: usize = 1;
/// `r_phys_debug` bit 1 — server collider snapshot (player capsules + prop
/// compounds) near the local player; built on the sim thread, consumed locally.
pub const SHOW_PROPS: usize = 2;

/// Default `r_phys_debug_dist`: prop colliders within this distance of the
/// server's local player are drawn (engine units). Bounds the per-frame wire cost.
pub const SHOW_DIST_DEFAULT: f32 = 2048.0;

/// Hard cap on server snapshot line segments (a runaway prop field cannot
/// stall the sim thread or flood the snapshot).
const MAX_LINES: usize = 1 << 16;

/// Orange: detail collider (meets props/players, never the terrain — the
/// authored compound, e.g. a pot's retaining cups). Magenta: neither the
/// terrain nor the player/props (kinematic / sensor-only).
const PROP_DETAIL: DebugColor = DebugColor {
    r: 1.0,
    g: 0.55,
    b: 0.1,
    a: 1.0,
};
const KINEMATIC: DebugColor = DebugColor {
    r: 1.0,
    g: 0.1,
    b: 1.0,
    a: 1.0,
};

/// Color a collider from its actual collision categories/masks (not its body
/// type): cyan = collides with the terrain (coarse map brush / prop hull),
/// orange = detail (props/player only), magenta = everything else.
fn color_for_collision(category_bits: u32, mask_bits: u32) -> DebugColor {
    let terrain = categories::TERRAIN;
    let detail = categories::PROJECTILE | categories::PLAYER;
    if category_bits & terrain != 0 || mask_bits & terrain != 0 {
        DebugColor::CYAN
    } else if mask_bits & detail != 0 {
        PROP_DETAIL
    } else {
        KINEMATIC
    }
}

/// Client-side collider view: `r_phys_debug` bit 0 → the world (map) collider
/// part under the crosshair. Bit 1 (server geometry) is not drawn here — the
/// sim thread publishes it through the host's `PhysDebugShare` and the host
/// appends the snapshot (see [`build_server_lines`]), so a remote client (no
/// server world) never sees fabricated or stale geometry.
pub fn tick(
    cvar: &CvarSystem,
    client_world: &World,
    world: &World,
    physics: &dyn PhysicsBackend,
    out: &mut DebugDrawBuf,
) {
    if cvar.get_usize_or("r_phys_debug", 0) & SHOW_WORLD == 0 {
        return;
    }
    let Some((origin, dir)) = camera_ray(client_world) else {
        return;
    };

    // Aim marker — proves debug_draw → GPU path is alive.
    let tip = [
        origin[0] + dir[0] * 32.0,
        origin[1] + dir[1] * 32.0,
        origin[2] + dir[2] * 32.0,
    ];
    out.line(origin, tip, DebugColor::YELLOW);

    if let Some(hit) = pick_world_part(world, physics, origin, dir) {
        draw_part(out, &hit, DebugColor::CYAN);
        crosshair_marker(out, hit.hit_point);
    }
}

/// Build the server-side collider wireframe into `out`: the player capsules and
/// every prop collider (`RigidBody` + `ArenaColliders`) within `max_dist` of
/// `origin`, from the real arena shapes/transforms. Runs on the sim thread; the
/// host consumes the result through its `PhysDebugShare`.
pub fn build_server_lines(
    world: &World,
    physics: &dyn PhysicsBackend,
    origin: [f32; 3],
    max_dist: f32,
    out: &mut DebugDrawBuf,
) {
    draw_player_capsules(world, out);
    draw_prop_colliders(world, physics, origin, max_dist, out);
}

/// Crosshair hit marker: three red spans through `p`.
fn crosshair_marker(out: &mut DebugDrawBuf, p: [f32; 3]) {
    let s = 4.0;
    out.line(
        [p[0] - s, p[1], p[2]],
        [p[0] + s, p[1], p[2]],
        DebugColor::RED,
    );
    out.line(
        [p[0], p[1] - s, p[2]],
        [p[0], p[1] + s, p[2]],
        DebugColor::RED,
    );
    out.line(
        [p[0], p[1], p[2] - s],
        [p[0], p[1], p[2] + s],
        DebugColor::RED,
    );
}

/// Draw every prop collider (`RigidBody` + `ArenaColliders`) within `max_dist`
/// of `origin`, using the real arena shapes/transforms. Both entries of a
/// two-entry prop (terrain hull + authored compound) are drawn, color-coded by
/// their collision masks.
fn draw_prop_colliders(
    world: &World,
    physics: &dyn PhysicsBackend,
    origin: [f32; 3],
    max_dist: f32,
    out: &mut DebugDrawBuf,
) {
    let Some(rb_id) = world.component_lookup("RigidBody") else {
        return;
    };
    let Some(ac_id) = world.component_lookup("ArenaColliders") else {
        return;
    };
    let t_id = world.component_init::<TransformComponent>();
    let o = Vec3::from_array(origin);
    let max2 = max_dist * max_dist;

    for e in world.inspect_entities() {
        if !world.has(e.id, rb_id) || !world.has(e.id, ac_id) || !world.has(e.id, t_id) {
            continue;
        }
        let t = unsafe { &*(world.get_raw(e.id, t_id) as *const TransformComponent) };
        if (t.position - o).length_squared() > max2 {
            continue;
        }
        let ac = unsafe { &*(world.get_raw(e.id, ac_id) as *const ArenaColliders) };
        let count = (ac.count as usize).min(ARENA_COLLIDERS_MAX);
        for entry in &ac.entries[..count] {
            if entry.parts == PARTS_HANDLE_INVALID {
                continue;
            }
            let Some(parts) = physics.debug_parts(entry.parts) else {
                continue;
            };
            let color = color_for_collision(entry.category_bits, entry.mask_bits);
            for part in &parts {
                if out.primitives.len() >= MAX_LINES {
                    return;
                }
                if part.shape == SHAPE_HANDLE_INVALID {
                    continue;
                }
                let Some(geom) = physics.debug_shape(part.shape) else {
                    continue;
                };
                draw_collider_part(out, &geom, t.position, t.rotation, part, color);
            }
        }
    }
}

/// Draw one collider part (local shape + local transform) in world space.
fn draw_collider_part(
    out: &mut DebugDrawBuf,
    geom: &ShapeGeom,
    ent_pos: Vec3,
    ent_rot: Quat,
    part: &ColliderPart,
    color: DebugColor,
) {
    let part_pos = Vec3::from_array(part.local_pos);
    let part_rot = Quat::from_xyzw(
        part.local_rot[0],
        part.local_rot[1],
        part.local_rot[2],
        part.local_rot[3],
    );
    let world_pos = ent_pos + ent_rot * part_pos;
    let world_rot = ent_rot * part_rot;
    let world_verts: Vec<[f32; 3]> = match geom {
        ShapeGeom::Convex { vertices } | ShapeGeom::TriMesh { vertices, .. } => vertices
            .iter()
            .map(|v| (ent_pos + ent_rot * (part_pos + part_rot * Vec3::from_array(*v))).to_array())
            .collect(),
        _ => Vec::new(),
    };
    draw_geom_world(
        out,
        geom,
        world_pos.to_array(),
        [world_rot.x, world_rot.y, world_rot.z, world_rot.w],
        &world_verts,
        color,
    );
}

/// Capsule wireframe from ECS feet + CC dims (bottom sphere at feet).
fn draw_player_capsules(world: &World, out: &mut DebugDrawBuf) {
    let t_id = world.component_init::<TransformComponent>();
    let cc_id = world.component_init::<CharacterController>();
    for e in world.inspect_entities() {
        if !world.has(e.id, t_id) || !world.has(e.id, cc_id) {
            continue;
        }
        let t = unsafe { &*(world.get_raw(e.id, t_id) as *const TransformComponent) };
        let cc = unsafe { &*(world.get_raw(e.id, cc_id) as *const CharacterController) };
        let r = cc.radius.max(0.1);
        let hh = cc.half_height.max(0.1);
        let feet = t.position;
        let center = feet + Vec3::new(0.0, 0.0, hh + r);
        let bottom = feet + Vec3::new(0.0, 0.0, r);
        let top = feet + Vec3::new(0.0, 0.0, 2.0 * hh + r);
        // Vertical axis + end rings + feet marker.
        out.line(bottom.to_array(), top.to_array(), DebugColor::GREEN);
        out.circle(bottom.to_array(), r, [0.0, 0.0, 1.0], 20, DebugColor::GREEN);
        out.circle(top.to_array(), r, [0.0, 0.0, 1.0], 20, DebugColor::GREEN);
        out.circle(
            center.to_array(),
            r,
            [0.0, 0.0, 1.0],
            16,
            DebugColor::YELLOW,
        );
        let s = 3.0;
        out.line(
            [feet.x - s, feet.y, feet.z],
            [feet.x + s, feet.y, feet.z],
            DebugColor::RED,
        );
        out.line(
            [feet.x, feet.y - s, feet.z],
            [feet.x, feet.y + s, feet.z],
            DebugColor::RED,
        );
    }
}

struct PartHit {
    geom: ShapeGeom,
    center: [f32; 3],
    rot_xyzw: [f32; 4],
    /// For convex: world-space vertices.
    world_verts: Vec<[f32; 3]>,
    hit_point: [f32; 3],
    t: f32,
}

use crate::camera_util::camera_world_at_entity;

fn camera_ray(world: &World) -> Option<([f32; 3], [f32; 3])> {
    let cam_id = world.component_init::<CameraComponent>();
    for e in world.inspect_entities() {
        if !world.has(e.id, cam_id) {
            continue;
        }
        let Some((eye, rot)) = camera_world_at_entity(world, e.id) else {
            continue;
        };
        let dir = (rot * Vec3::Y).normalize_or_zero();
        if dir.length_squared() < 1e-8 {
            continue;
        }
        return Some((eye.to_array(), dir.to_array()));
    }
    None
}

fn pick_world_part(
    world: &World,
    physics: &dyn PhysicsBackend,
    origin: [f32; 3],
    dir: [f32; 3],
) -> Option<PartHit> {
    // The legacy ABI collider's flecs name is "PhysCollider" (registered by the
    // physics backend at attach); look it up instead of registering by type.
    let Some(col_id) = world.component_lookup("PhysCollider") else {
        return None;
    };
    let t_id = world.component_init::<TransformComponent>();

    let o = Vec3::from_array(origin);
    let d = Vec3::from_array(dir);
    let mut best: Option<PartHit> = None;

    for e in world.inspect_entities() {
        if !world.has(e.id, col_id) {
            continue;
        }
        let col = unsafe { &*(world.get_raw(e.id, col_id) as *const PhysCollider) };
        // Static bodies are the world geometry (map mesh, terrain, static props);
        // dynamic props and any kinematic bodies are not part of it.
        if col.body_type != BODY_TYPE_STATIC {
            continue;
        }
        if col.parts == PARTS_HANDLE_INVALID {
            continue;
        }
        let Some(parts) = physics.debug_parts(col.parts) else {
            continue;
        };
        let (ent_pos, ent_rot) = if world.has(e.id, t_id) {
            let t = unsafe { &*(world.get_raw(e.id, t_id) as *const TransformComponent) };
            (t.position, t.rotation)
        } else {
            (Vec3::ZERO, Quat::IDENTITY)
        };

        for part in &parts {
            if part.shape == SHAPE_HANDLE_INVALID {
                continue;
            }
            let Some(geom) = physics.debug_shape(part.shape) else {
                continue;
            };
            let part_pos = Vec3::from_array(part.local_pos);
            let part_rot = Quat::from_xyzw(
                part.local_rot[0],
                part.local_rot[1],
                part.local_rot[2],
                part.local_rot[3],
            );
            let world_pos = ent_pos + ent_rot * part_pos;
            let world_rot = ent_rot * part_rot;
            let rot_xyzw = [world_rot.x, world_rot.y, world_rot.z, world_rot.w];

            let hit = match &geom {
                ShapeGeom::Box { half_extents } => {
                    ray_obb(o, d, world_pos, Vec3::from_array(*half_extents), world_rot)
                        .map(|t| (t, o + d * t, Vec::new()))
                }
                ShapeGeom::Ball { radius } => {
                    ray_sphere(o, d, world_pos, *radius).map(|t| (t, o + d * t, Vec::new()))
                }
                ShapeGeom::Cylinder {
                    radius,
                    half_height,
                } => {
                    let half_extents = Vec3::new(*radius, *radius, *half_height);
                    ray_obb(o, d, world_pos, half_extents, world_rot)
                        .map(|t| (t, o + d * t, Vec::new()))
                }
                ShapeGeom::Capsule {
                    radius,
                    half_height,
                } => {
                    let half_extents = Vec3::new(*radius, *radius, *half_height + *radius);
                    ray_obb(o, d, world_pos, half_extents, world_rot)
                        .map(|t| (t, o + d * t, Vec::new()))
                }
                ShapeGeom::Convex { vertices } => {
                    let world_verts: Vec<[f32; 3]> = vertices
                        .iter()
                        .map(|v| {
                            let p =
                                ent_pos + ent_rot * (part_pos + part_rot * Vec3::from_array(*v));
                            [p.x, p.y, p.z]
                        })
                        .collect();
                    let (min, max) = aabb_of(&world_verts)?;
                    ray_aabb(o, d, min, max).map(|t| (t, o + d * t, world_verts))
                }
                ShapeGeom::HalfSpace { .. } => None,
                ShapeGeom::TriMesh { vertices, indices } => {
                    let world_verts: Vec<[f32; 3]> = vertices
                        .iter()
                        .map(|v| {
                            let p =
                                ent_pos + ent_rot * (part_pos + part_rot * Vec3::from_array(*v));
                            [p.x, p.y, p.z]
                        })
                        .collect();
                    let (min, max) = aabb_of(&world_verts)?;
                    ray_aabb(o, d, min, max).map(|t| (t, o + d * t, world_verts))
                }
                ShapeGeom::VoxelVolume { origin, .. } => {
                    // Debug pick: ray vs chunk AABB (full 16³ volume).
                    let min = Vec3::new(origin[0] as f32, origin[1] as f32, origin[2] as f32);
                    let s = deerpunk_engine_common::physics::VOXEL_VOLUME_SIZE as f32;
                    let max = min + Vec3::new(s, s, s);
                    ray_aabb(o, d, min, max).map(|t| (t, o + d * t, Vec::new()))
                }
            };

            let Some((t, point, world_verts)) = hit else {
                continue;
            };
            if t < 0.0 || t > MAX_DIST {
                continue;
            }
            if best.as_ref().map(|b| t < b.t).unwrap_or(true) {
                best = Some(PartHit {
                    geom: geom.clone(),
                    center: world_pos.to_array(),
                    rot_xyzw,
                    world_verts,
                    hit_point: point.to_array(),
                    t,
                });
            }
        }
    }
    best
}

fn draw_part(out: &mut DebugDrawBuf, hit: &PartHit, color: DebugColor) {
    draw_geom_world(
        out,
        &hit.geom,
        hit.center,
        hit.rot_xyzw,
        &hit.world_verts,
        color,
    );
}

/// Wireframe one decoded shape at a world pose (`world_verts` = the decoded
/// vertices for the vertex-cloud shapes, already in world space).
fn draw_geom_world(
    out: &mut DebugDrawBuf,
    geom: &ShapeGeom,
    center: [f32; 3],
    rot_xyzw: [f32; 4],
    world_verts: &[[f32; 3]],
    color: DebugColor,
) {
    match geom {
        ShapeGeom::Box { half_extents } => {
            out.obb(center, *half_extents, rot_xyzw, color);
        }
        ShapeGeom::Ball { radius } => {
            out.sphere(center, *radius, color);
        }
        ShapeGeom::Cylinder {
            radius,
            half_height,
        } => {
            let center = Vec3::from_array(center);
            let rotation = Quat::from_array(rot_xyzw);
            let height = rotation * Vec3::Z * *half_height;
            let ring = |i: usize| {
                let (s, c) = (i as f32 * (std::f32::consts::TAU / 16.0)).sin_cos();
                center + rotation * Vec3::new(c * radius, s * radius, 0.0)
            };
            for i in 0..16 {
                let (a, b) = (ring(i), ring(i + 1));
                out.line((a - height).into(), (b - height).into(), color);
                out.line((a + height).into(), (b + height).into(), color);
                if i % 4 == 0 {
                    out.line((a - height).into(), (a + height).into(), color);
                }
            }
        }
        ShapeGeom::Capsule {
            radius,
            half_height,
        } => {
            let center = Vec3::from_array(center);
            let rotation = Quat::from_array(rot_xyzw);
            let axis = rotation * Vec3::Z;
            let height = axis * *half_height;
            out.circle((center - height).into(), *radius, axis.into(), 16, color);
            out.circle((center + height).into(), *radius, axis.into(), 16, color);

            // Two meridian planes show the straight sides and the rounded ends.
            for radial in [rotation * Vec3::X * *radius, rotation * Vec3::Y * *radius] {
                for side in [radial, -radial] {
                    out.line(
                        (center + side - height).into(),
                        (center + side + height).into(),
                        color,
                    );
                }
                let (mut prev_side, mut prev_height) = (radial, height);
                for i in 1..=8 {
                    let (s, c) = (i as f32 * (std::f32::consts::PI / 8.0)).sin_cos();
                    let side = radial * c;
                    let height = axis * (*half_height + *radius * s);
                    for sign in [-1.0, 1.0] {
                        out.line(
                            (center + prev_side + prev_height * sign).into(),
                            (center + side + height * sign).into(),
                            color,
                        );
                    }
                    (prev_side, prev_height) = (side, height);
                }
            }
        }
        ShapeGeom::Convex { .. } => {
            out.convex_wire(world_verts, color);
        }
        ShapeGeom::HalfSpace { .. } => {}
        ShapeGeom::TriMesh { .. } => {
            out.convex_wire(world_verts, color);
        }
        ShapeGeom::VoxelVolume { origin, .. } => {
            // Debug AABB of the whole chunk volume (16³ unit cells).
            let min = Vec3::new(origin[0] as f32, origin[1] as f32, origin[2] as f32);
            let max = min
                + Vec3::new(
                    deerpunk_engine_common::physics::VOXEL_VOLUME_SIZE as f32,
                    deerpunk_engine_common::physics::VOXEL_VOLUME_SIZE as f32,
                    deerpunk_engine_common::physics::VOXEL_VOLUME_SIZE as f32,
                );
            out.aabb(min.into(), max.into(), color);
        }
    }
}

fn aabb_of(verts: &[[f32; 3]]) -> Option<(Vec3, Vec3)> {
    let first = verts.first()?;
    let mut min = Vec3::from_array(*first);
    let mut max = min;
    for v in verts.iter().skip(1) {
        let p = Vec3::from_array(*v);
        min = min.min(p);
        max = max.max(p);
    }
    Some((min, max))
}

fn ray_aabb(o: Vec3, d: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    let mut tmin = 0.0f32;
    let mut tmax = MAX_DIST;
    for i in 0..3 {
        let di = d[i];
        let oi = o[i];
        if di.abs() < 1e-8 {
            if oi < min[i] || oi > max[i] {
                return None;
            }
            continue;
        }
        let inv = 1.0 / di;
        let mut t0 = (min[i] - oi) * inv;
        let mut t1 = (max[i] - oi) * inv;
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        tmin = tmin.max(t0);
        tmax = tmax.min(t1);
        if tmin > tmax {
            return None;
        }
    }
    if tmax < 0.0 {
        return None;
    }
    Some(if tmin >= 0.0 { tmin } else { tmax })
}

fn ray_obb(o: Vec3, d: Vec3, center: Vec3, he: Vec3, rot: Quat) -> Option<f32> {
    let inv = rot.conjugate();
    let local_o = inv * (o - center);
    let local_d = inv * d;
    ray_aabb(local_o, local_d, -he, he)
}

fn ray_sphere(o: Vec3, d: Vec3, center: Vec3, radius: f32) -> Option<f32> {
    let oc = o - center;
    let a = d.dot(d);
    let b = 2.0 * oc.dot(d);
    let c = oc.dot(oc) - radius * radius;
    let disc = b * b - 4.0 * a * c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    let t0 = (-b - s) / (2.0 * a);
    let t1 = (-b + s) / (2.0 * a);
    if t0 >= 0.0 {
        Some(t0)
    } else if t1 >= 0.0 {
        Some(t1)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::physics::categories;

    fn rgb(c: DebugColor) -> (f32, f32, f32) {
        (c.r, c.g, c.b)
    }

    #[test]
    fn collider_color_follows_collision_masks_not_body_type() {
        const CYAN: (f32, f32, f32) = (0.0, 1.0, 1.0);
        const ORANGE: (f32, f32, f32) = (1.0, 0.55, 0.1);
        const MAGENTA: (f32, f32, f32) = (1.0, 0.1, 1.0);
        // Map brush: terrain category, all masks → coarse.
        assert_eq!(rgb(color_for_collision(categories::TERRAIN, 0xFFFF)), CYAN);
        // Prop world entry: prop category, terrain mask → coarse.
        assert_eq!(
            rgb(color_for_collision(
                categories::PROJECTILE,
                categories::TERRAIN | categories::SENSOR
            )),
            CYAN
        );
        // Prop detail entry: props/players, no terrain → detail compound.
        assert_eq!(
            rgb(color_for_collision(
                categories::PROJECTILE,
                categories::PROJECTILE | categories::PLAYER | categories::SENSOR
            )),
            ORANGE
        );
        // Neither terrain nor props/players → kinematic.
        assert_eq!(
            rgb(color_for_collision(categories::SENSOR, categories::SENSOR)),
            MAGENTA
        );
    }
}
