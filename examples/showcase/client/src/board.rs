//! Prediction-test static board and "attach, don't spawn" visuals.
//!
//! The server already spawns the three replicated sphere entities (Player /
//! InterpolatedCopy / Copy prefabs). The client must not spawn proxies for
//! them and must never write `TransformComponent` (or anything position or
//! scale related) on their ids: transforms are server-authoritative.
//! [`Board`]'s runtime job is only to attach *missing* local render
//! resources — a role-colored `Mesh3D` + `DrawMaterial` — directly onto the
//! replicated entities' own ids, once per id (re-attaching only when a dead
//! id is replaced by a server respawn).
//!
//! The static maze board itself (floor + walls) is client-local geometry
//! built once in [`Board::new`] as world-space meshes on identity-transform
//! entities.

use deerpunk_engine_api::EngineApi;
use deerpunk_engine_common::components::{Mesh3D, TransformComponent};
use deerpunk_engine_common::material::{DrawMaterial, MaterialHandle};
use deerpunk_engine_common::resource::mesh::Mesh;
use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
use deerpunk_engine_common::world::{ComponentId, EntityId};

use crate::maze::{HEIGHT, WALLS, WIDTH};

/// Wall height in metres (Z-up): low enough that the perspective camera
/// never hides the balls behind walls.
const WALL_HEIGHT: f32 = 0.55;

/// Sphere tessellation: slices around Z x stacks pole to pole.
const SPHERE_SLICES: usize = 24;
const SPHERE_STACKS: usize = 16;

/// Packed vertex stride of `mesh.wgsl`: position f32x3 + normal f32x3 + uv f32x2.
const VERTEX_STRIDE: usize = 32;

/// Role slots, in `update` / entity order.
const ROLE_COUNT: usize = 3;

/// Per-role sphere sizing in unit space: the prefabs already scale the
/// replicated entities by 0.35, so these radii are relative shell sizes, not
/// metres. `center_z` lifts each sphere so the shells stay concentric and
/// visibly nested.
struct RoleSphere {
    radius: f32,
    center_z: f32,
}

/// Concentric shells: player outer, interpolated mid, copy inner.
const ROLE_SPHERES: [RoleSphere; ROLE_COUNT] = [
    RoleSphere {
        radius: 1.0,
        center_z: 1.0,
    },
    RoleSphere {
        radius: 0.72,
        center_z: 1.34,
    },
    RoleSphere {
        radius: 0.42,
        center_z: 1.68,
    },
];

/// Static board geometry plus runtime materials, and the per-slot
/// attach bookkeeping for the three replicated spheres.
pub(super) struct Board {
    /// Client-local static entities (floor, walls); destroyed in [`Self::destroy`].
    static_entities: [EntityId; 2],
    /// Runtime materials this Board owns: floor, walls, player, interpolated, copy.
    materials: [MaterialHandle; 5],
    /// Per-role sphere mesh handles (registry-pinned so respawn gaps don't sweep them).
    sphere_meshes: [MeshHandle; ROLE_COUNT],
    /// Registered component ids (client world).
    mesh3d_id: ComponentId,
    draw_material_id: ComponentId,
    /// Last entity each slot attached to; `None` = not attached yet.
    attached: [Option<EntityId>; ROLE_COUNT],
}

impl Board {
    /// Build the static board (floor + walls), the three role sphere meshes and
    /// the five runtime materials. Fails (Err) if any engine step fails.
    pub(super) fn new(api: &EngineApi) -> Result<Self, String> {
        // Idempotent component registration, like the glTF loader: the host
        // returns the existing id when the name is already registered.
        let mesh3d_id = api
            .client_world
            .register_component(
                "Mesh3D",
                std::mem::size_of::<Mesh3D>(),
                std::mem::align_of::<Mesh3D>(),
            )
            .map_err(|e| format!("board: register Mesh3D: {e}"))?;
        let draw_material_id = api
            .client_world
            .register_component(
                "DrawMaterial",
                std::mem::size_of::<DrawMaterial>(),
                std::mem::align_of::<DrawMaterial>(),
            )
            .map_err(|e| format!("board: register DrawMaterial: {e}"))?;
        let transform_id = api
            .client_world
            .register_component(
                "TransformComponent",
                std::mem::size_of::<TransformComponent>(),
                std::mem::align_of::<TransformComponent>(),
            )
            .map_err(|e| format!("board: register TransformComponent: {e}"))?;

        // Static geometry: floor quad + wall boxes, both already in world space.
        let floor_mesh = build_floor_mesh();
        let walls_mesh = build_walls_mesh();
        let sphere_geometry: [Mesh; ROLE_COUNT] =
            std::array::from_fn(|i| build_sphere_mesh(&ROLE_SPHERES[i]));

        let floor_handle = api.mesh.create_from_mesh(&floor_mesh);
        let walls_handle = api.mesh.create_from_mesh(&walls_mesh);
        let sphere_handles: [MeshHandle; ROLE_COUNT] =
            std::array::from_fn(|i| api.mesh.create_from_mesh(&sphere_geometry[i]));
        let handles = [floor_handle, walls_handle];
        if handles.contains(&MeshHandle::INVALID) || sphere_handles.contains(&MeshHandle::INVALID) {
            // Invalid mesh handles have no registry slot to free; the
            // materials are released in their own failure path below.
            return Err("board: mesh upload failed".into());
        }

        // Runtime materials. Props JSON: array of [name, value] pairs; f32
        // Debug always renders a decimal point (`0.0`, `1.0`), which keeps
        // the untagged serde parser on the Float branch.
        let mat = |color: [f32; 4]| -> Result<MaterialHandle, String> {
            let props = format!(
                r#"[["_BaseColor",{color:?}],["_Metallic",0.0],["_Roughness",0.85],["_BaseMap","white"]]"#,
            );
            let handle = api
                .materials
                .create("shaders/mesh.wgsl", "", props.as_bytes());
            if handle == 0 {
                return Err(format!("board: material create failed ({props})"));
            }
            Ok(MaterialHandle(handle))
        };
        let mut materials = [MaterialHandle::NONE; 5];
        for (slot, &color) in ROLE_COLORS.iter().enumerate() {
            match mat(color) {
                Ok(h) => materials[slot] = h,
                Err(e) => {
                    // Partial failure: release what was created (Board would
                    // be its only owner), then bail.
                    for h in materials.iter().filter(|h| !h.is_none()) {
                        api.materials.release(h.0);
                    }
                    return Err(e);
                }
            }
        }

        // Sphere handles have no static `Mesh3D` owner of their own: they are
        // swapped onto replicated entities. Pin so the registry sweep cannot
        // reclaim them while a slot is between respawns; unpinned in destroy.
        for h in sphere_handles {
            api.mesh.pin(h);
        }

        // Spawn the two client-local static entities (identity transform —
        // the meshes are already authored in world space).
        let spawn_static =
            |handle: MeshHandle, mat: MaterialHandle, mesh: &Mesh| -> Result<EntityId, String> {
                let entity = api.client_world.spawn();
                if entity == 0 {
                    return Err("board: client_world.spawn failed".into());
                }
                api.client_world.set(
                    entity,
                    mesh3d_id,
                    Mesh3D::with_handle(handle).set_local_bounds(mesh.bounds_min, mesh.bounds_max),
                );
                api.client_world
                    .set(entity, draw_material_id, DrawMaterial::with_handle(mat));
                // Identity transform: the meshes are already authored in world space.
                api.client_world
                    .set(entity, transform_id, TransformComponent::default());
                Ok(entity)
            };
        let fail = |err: String| -> String {
            for h in materials.iter() {
                if !h.is_none() {
                    api.materials.release(h.0);
                }
            }
            err
        };
        let floor_entity = match spawn_static(floor_handle, materials[0], &floor_mesh) {
            Ok(e) => e,
            Err(e) => return Err(fail(e)),
        };
        let walls_entity = match spawn_static(walls_handle, materials[1], &walls_mesh) {
            Ok(e) => e,
            Err(e) => {
                api.client_world.destroy(floor_entity);
                return Err(fail(e));
            }
        };

        Ok(Self {
            static_entities: [floor_entity, walls_entity],
            materials,
            sphere_meshes: sphere_handles,
            mesh3d_id,
            draw_material_id,
            attached: [None; ROLE_COUNT],
        })
    }

    /// Attach missing role visuals to the replicated entities. Order: player,
    /// interpolated, copy. Never writes transforms; never spawns or destroys
    /// replicated entities. Idempotent across frames: each id is attached at
    /// most once; a dead id is skipped and retried on a later frame; `None`
    /// just forgets the previous id.
    pub(super) fn update(&mut self, api: &EngineApi, ids: [Option<EntityId>; ROLE_COUNT]) {
        for (slot, id) in ids.into_iter().enumerate() {
            match id {
                Some(id) if api.client_world.is_alive(id) => {
                    if self.attached[slot] == Some(id) {
                        continue;
                    }
                    let mesh = self.sphere_meshes[slot];
                    let mat = self.materials[2 + slot];
                    // Per-role size/height is baked into the role's mesh clone,
                    // so the bounds are the sphere's AABB around its center.
                    let role = &ROLE_SPHERES[slot];
                    let bounds_min = [-role.radius, -role.radius, role.center_z - role.radius];
                    let bounds_max = [role.radius, role.radius, role.center_z + role.radius];
                    // Attach only what the replicated entity is missing — the
                    // server may already provide one of the two components.
                    if !api.client_world.has(id, self.mesh3d_id) {
                        api.client_world.set(
                            id,
                            self.mesh3d_id,
                            Mesh3D::with_handle(mesh).set_local_bounds(bounds_min, bounds_max),
                        );
                    }
                    if !api.client_world.has(id, self.draw_material_id) {
                        api.client_world.set(
                            id,
                            self.draw_material_id,
                            DrawMaterial::with_handle(mat),
                        );
                    }
                    self.attached[slot] = Some(id);
                }
                Some(_) => {
                    // Dead id: leave the slot unattached this frame; the server
                    // respawn will surface a new id we can attach.
                    self.attached[slot] = None;
                }
                None => {
                    // Entity gone server-side; its components died with it.
                    // Never remove or destroy replicated entities client-side.
                    self.attached[slot] = None;
                }
            }
        }
    }

    /// Destroy only this board's own static entities and drop material
    /// ownership. Meshes live in the registry: the sweep reclaims them once
    /// entities drop their `Mesh3D` (sphere handles are unpinned here).
    /// Safe to call after a scene flush: destroying an already-dead entity is
    /// a host-side no-op. Replicated entities are only *detached* (local
    /// `Mesh3D`/`DrawMaterial` removed while still alive), never destroyed.
    pub(super) fn destroy(self, api: &EngineApi) {
        // Detach the local visuals from replicated entities that are still
        // alive (test switch while connected): they must not keep rendering
        // the meshes/materials released below. Dead ids (post-flush) are
        // skipped — their components already died with the scene.
        for id in self.attached.into_iter().flatten() {
            if api.client_world.is_alive(id) {
                api.client_world.remove(id, self.mesh3d_id);
                api.client_world.remove(id, self.draw_material_id);
            }
        }
        for entity in self.static_entities {
            api.client_world.destroy(entity);
        }
        for handle in self.sphere_meshes {
            api.mesh.unpin(handle);
        }
        for mat in self.materials {
            let rc = api.materials.release(mat.0);
            if rc != 0 {
                log::warn!("board: material release returned {rc} for handle {}", mat.0);
            }
        }
    }
}

/// Role colors: floor, walls, player, interpolated, copy.
const ROLE_COLORS: [[f32; 4]; 5] = [
    [0.16, 0.19, 0.22, 1.0], // floor dark slate
    [0.52, 0.56, 0.60, 1.0], // walls restrained cool gray
    [0.10, 0.95, 0.25, 1.0], // player vivid green
    [0.05, 0.45, 1.0, 1.0],  // interpolated vivid blue
    [1.0, 0.15, 0.10, 1.0],  // copy vivid red
];

/// Push one interleaved vertex (pos, normal, uv) as little-endian f32s.
fn push_vertex(mesh: &mut Mesh, pos: [f32; 3], normal: [f32; 3], uv: [f32; 2]) {
    let i = mesh.positions.len() as u32;
    mesh.positions.push(pos);
    mesh.normals.push(normal);
    mesh.uvs.push(uv);
    let base = (i as usize) * VERTEX_STRIDE;
    mesh.vertex_bytes.resize(base + VERTEX_STRIDE, 0);
    for (k, v) in pos.into_iter().chain(normal).chain(uv).enumerate() {
        let off = base + k * 4;
        mesh.vertex_bytes[off..off + 4].copy_from_slice(&v.to_le_bytes());
    }
}

/// Add one quad. Vertex order 0,1,2,3 around the face so
/// `cross(p1 - p0, p3 - p0) == normal`; indices `[b,b+1,b+2, b,b+2,b+3]`.
fn push_quad(mesh: &mut Mesh, p: [[f32; 3]; 4], normal: [f32; 3], uv: [[f32; 2]; 4]) {
    let b = mesh.positions.len() as u32;
    for i in 0..4 {
        push_vertex(mesh, p[i], normal, uv[i]);
    }
    mesh.indices
        .extend_from_slice(&[b, b + 1, b + 2, b, b + 2, b + 3]);
}

/// Floor quad spanning `(-WIDTH/2,-HEIGHT/2)..(WIDTH/2,HEIGHT/2)` at z = 0,
/// normal +Z, CCW viewed from above.
fn build_floor_mesh() -> Mesh {
    let mut mesh = Mesh::empty();
    let (x0, x1) = (-WIDTH / 2.0, WIDTH / 2.0);
    let (y0, y1) = (-HEIGHT / 2.0, HEIGHT / 2.0);
    // CCW from above: (x0,y0) -> (x1,y0) -> (x1,y1) -> (x0,y1)
    push_quad(
        &mut mesh,
        [[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]],
        [0.0, 0.0, 1.0],
        [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    );
    // Prepacked layout `mesh.wgsl` declares (pos + normal + uv f32s).
    mesh.vertex_size = VERTEX_STRIDE as u32;
    mesh.ensure_local_bounds();
    mesh
}

/// All wall side faces + top faces, each rect extruded to [`WALL_HEIGHT`].
/// `WALLS` rects are already `xmin, ymin, xmax, ymax`.
fn build_walls_mesh() -> Mesh {
    let mut mesh = Mesh::empty();
    let uv_quad = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    for &[x0, y0, x1, y1] in WALLS {
        let z0 = 0.0;
        let z1 = WALL_HEIGHT;
        // Order each ring so `cross(p1 - p0, p3 - p0)` equals the face normal.
        push_quad(
            &mut mesh,
            [[x0, y1, z0], [x0, y0, z0], [x0, y0, z1], [x0, y1, z1]],
            [-1.0, 0.0, 0.0],
            uv_quad,
        );
        // +X face
        push_quad(
            &mut mesh,
            [[x1, y0, z0], [x1, y1, z0], [x1, y1, z1], [x1, y0, z1]],
            [1.0, 0.0, 0.0],
            uv_quad,
        );
        // -Y face
        push_quad(
            &mut mesh,
            [[x0, y0, z0], [x1, y0, z0], [x1, y0, z1], [x0, y0, z1]],
            [0.0, -1.0, 0.0],
            uv_quad,
        );
        // +Y face
        push_quad(
            &mut mesh,
            [[x1, y1, z0], [x0, y1, z0], [x0, y1, z1], [x1, y1, z1]],
            [0.0, 1.0, 0.0],
            uv_quad,
        );
        // Top face (+Z), CCW from above
        push_quad(
            &mut mesh,
            [[x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1]],
            [0.0, 0.0, 1.0],
            uv_quad,
        );
    }
    // Prepacked layout `mesh.wgsl` declares (pos + normal + uv f32s).
    mesh.vertex_size = VERTEX_STRIDE as u32;
    mesh.ensure_local_bounds();
    mesh
}

/// One unit-sphere topology (radius 1, centered at the origin, `n` =
/// normalized position: `[sin φ·cos θ, sin φ·sin θ, cos φ]`, φ pole to pole)
/// scaled by `radius` and translated so its center sits at `(0, 0, center_z)`
/// — position is scaled/translated after the normal is fixed, so normals stay
/// unit-length. Packed to the 32-byte `mesh.wgsl` stride.
fn build_sphere_mesh(role: &RoleSphere) -> Mesh {
    let mut mesh = Mesh::empty();
    let slices = SPHERE_SLICES as f32;
    let stacks = SPHERE_STACKS as f32;
    // Grid of vertices: stack 0..=SPHERE_STACKS (pole to pole), slice 0..SPHERE_SLICES.
    for stack in 0..=SPHERE_STACKS {
        let phi = std::f32::consts::PI * (stack as f32) / stacks;
        let (sp, cp) = phi.sin_cos();
        for slice in 0..SPHERE_SLICES {
            let theta = 2.0 * std::f32::consts::PI * (slice as f32) / slices;
            let (st, ct) = theta.sin_cos();
            let n = [sp * ct, sp * st, cp];
            let p = [
                n[0] * role.radius,
                n[1] * role.radius,
                role.center_z + n[2] * role.radius,
            ];
            let u = (slice as f32) / slices;
            let v = (stack as f32) / stacks;
            push_vertex(&mut mesh, p, n, [u, v]);
        }
    }
    let idx = |stack: usize, slice: usize| -> u32 {
        (stack * SPHERE_SLICES + slice % SPHERE_SLICES) as u32
    };
    for stack in 0..SPHERE_STACKS {
        for slice in 0..SPHERE_SLICES {
            let a = idx(stack, slice);
            let b = idx(stack, slice + 1);
            let c = idx(stack + 1, slice + 1);
            let d = idx(stack + 1, slice);
            // Outward-facing winding `a,d,c` + `a,c,b` throughout; at the
            // poles one of the two degenerates (a == b at the top, c == d at
            // the bottom) and is skipped — the other forms the fan.
            for tri in [[a, d, c], [a, c, b]] {
                let [i0, i1, i2] = tri;
                if i0 == i1 || i1 == i2 || i0 == i2 {
                    continue;
                }
                mesh.indices.extend_from_slice(&[i0, i1, i2]);
            }
        }
    }
    // Prepacked layout `mesh.wgsl` declares (pos + normal + uv f32s).
    mesh.vertex_size = VERTEX_STRIDE as u32;
    mesh.ensure_local_bounds();
    mesh
}
