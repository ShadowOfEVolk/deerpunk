//! ECS → GpuScene diff sync for `Mesh3D` statics.
//!
//! One persistent scene slot per `WorldTransformComponent + Mesh3D +
//! DrawMaterial` entity. The query has no `!MeshDrawHidden` filter on purpose:
//! a hidden entity keeps its slot and its scene row only gains
//! [`SCENE_FLAG_HIDDEN`]. Each frame compares every entity against the values
//! its slot was built from and touches only changed rows — a frame where
//! nothing moved writes nothing to the scene.

use std::collections::{HashMap, HashSet};

use deerpunk_engine_common::components::mesh3d::Mesh3D;
use deerpunk_engine_common::components::{MeshDrawHidden, WorldTransformComponent};
use deerpunk_engine_common::material::DrawMaterial;
use deerpunk_engine_common::material::{MaterialHandle, ShaderId};
use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
use deerpunk_engine_common::resource::mesh_registry::MeshRegistry;
use deerpunk_engine_common::world::{ComponentId, EntityId, QueryId, World};
use deerpunk_engine_renderer::gpu_scene::{
    GpuScene, SceneRecord, SceneSlot, SCENE_FLAG_TRANSPARENT,
};
use deerpunk_engine_renderer::material_allocator::MaterialAllocator;
use deerpunk_engine_renderer::material_store::MaterialStore;
use deerpunk_engine_renderer::shader_registry::ShaderRegistry;
use deerpunk_engine_renderer::{Aabb, SceneExtractGpuStats};

/// Values one persistent slot was built from; the diff source for [`SceneSync`].
#[derive(Clone)]
struct SyncedSlot {
    slot: SceneSlot,
    /// [`SceneSync::stamp`] of the last sync that saw the entity.
    stamp: u64,
    model: [[f32; 4]; 4],
    bounds: Aabb,
    mesh: MeshHandle,
    material: MaterialHandle,
    material_row: u32,
    shader_id: ShaderId,
    layer_mask: u32,
    uniform_aux: u32,
    hidden: bool,
}

/// Per-frame inputs for [`SceneSync::sync`]; one struct to keep the call sane.
pub struct SceneSyncFrame<'a> {
    pub world: &'a World,
    pub registry: &'a MeshRegistry,
    pub scene: &'a mut GpuScene,
    pub material_store: &'a mut MaterialStore,
    pub material_allocator: &'a mut MaterialAllocator,
    pub device: &'a wgpu::Device,
    pub queue: &'a wgpu::Queue,
    pub shaders: &'a ShaderRegistry,
    pub stats: &'a mut SceneExtractGpuStats,
}

/// Keeps one persistent [`GpuScene`] slot per static mesh entity, updated diff-only.
pub struct SceneSync {
    slots: HashMap<EntityId, SyncedSlot>,
    q_static: QueryId,
    mesh3d_id: ComponentId,
    mesh_draw_hidden_id: ComponentId,
    /// Frame counter: slots not seen by the current sync are stale.
    stamp: u64,
    /// Entities already logged for a material without a shader (logged once, ever).
    missing_shader: HashSet<EntityId>,
}

impl SceneSync {
    /// Registers every component its query names before preparing it.
    pub fn new(world: &mut World) -> Self {
        let _ = world.component_init::<WorldTransformComponent>();
        let _ = world.component_init::<MeshDrawHidden>();
        let mesh3d_id =
            world.component_init::<deerpunk_engine_common::components::mesh3d::Mesh3D>();
        let _ = world.component_init::<DrawMaterial>();
        Self {
            slots: HashMap::new(),
            q_static: world.query_prepare("WorldTransformComponent, Mesh3D, DrawMaterial"),
            mesh3d_id,
            mesh_draw_hidden_id: world.component_init::<MeshDrawHidden>(),
            stamp: 0,
            missing_shader: HashSet::new(),
        }
    }

    /// World AABB of a static mesh, cached on the `Mesh3D` component between
    /// transforms (same logic the per-frame extract used).
    fn static_world_bounds(
        &self,
        world: &World,
        meshes: &MeshRegistry,
        ent: EntityId,
        m: &Mesh3D,
        wt: &WorldTransformComponent,
    ) -> Option<Aabb> {
        let pos = wt.position.to_array();
        let rot = wt.rotation.to_array();
        let scale = wt.scale.to_array();
        if let Some((min, max)) = m.fresh_world(pos, rot, scale) {
            return Some(Aabb::from_min_max(
                glam::Vec3::from_array(min),
                glam::Vec3::from_array(max),
            ));
        }
        let mut updated = *m;
        if !updated.has_local_bounds() {
            let cpu = meshes.get(m.mesh)?;
            updated = updated.set_local_bounds(cpu.bounds_min, cpu.bounds_max);
        }
        let local = Aabb::from_min_max(
            glam::Vec3::from_array(updated.bounds_min),
            glam::Vec3::from_array(updated.bounds_max),
        );
        let baked = local.transformed_trs(wt.position, wt.rotation, wt.scale);
        updated.bake_world(pos, rot, scale, baked.min.to_array(), baked.max.to_array());
        world.set(ent, self.mesh3d_id, updated);
        Some(baked)
    }

    /// Upsert every static mesh entity into `frame.scene` and drop slots whose
    /// entity is gone. Counts inserts / updates / removes into `frame.stats`.
    pub fn sync(&mut self, frame: SceneSyncFrame<'_>) {
        let SceneSyncFrame {
            world,
            registry,
            scene,
            material_store,
            material_allocator,
            device,
            queue,
            shaders,
            stats,
        } = frame;
        let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.scene_sync");
        self.stamp += 1;
        let stamp = self.stamp;
        let mut inserts = 0u32;
        let mut updates = 0u32;
        let mut removes = 0u32;

        if let Some(batches) = world.query_batches(self.q_static) {
            for batch in batches {
                let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                let world_xforms = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[0] as *const WorldTransformComponent,
                        batch.count,
                    )
                };
                let meshes = unsafe {
                    std::slice::from_raw_parts(batch.columns[1] as *const Mesh3D, batch.count)
                };
                let draw_mats = unsafe {
                    std::slice::from_raw_parts(batch.columns[2] as *const DrawMaterial, batch.count)
                };
                for i in 0..batch.count {
                    let ent = entities[i];
                    let wt = &world_xforms[i];
                    let m = &meshes[i];
                    let dm = &draw_mats[i];

                    // Resolve the material row lazily; the shader decides flags and
                    // whether the slot can exist at all.
                    let t0 = std::time::Instant::now();
                    let material_row = material_store.resolve_gpu_tracked(
                        dm.handle,
                        material_allocator,
                        device,
                        queue,
                        Some(stats),
                    );
                    stats.resolve_ms += t0.elapsed().as_secs_f32() * 1000.0;
                    let shader_id = material_store.get(dm.handle).map(|e| e.shader).unwrap_or(0);
                    if shader_id == 0 {
                        if self.missing_shader.insert(ent) {
                            log::warn!(
                                "[scene] entity {ent:#x} material {:?}: shader not loaded (shader_id=0) — not added to the scene",
                                dm.handle
                            );
                        }
                        continue;
                    }
                    self.missing_shader.remove(&ent);
                    if !m.mesh.is_valid() {
                        continue;
                    }
                    let Some(world_bounds) = self.static_world_bounds(world, registry, ent, m, wt)
                    else {
                        continue;
                    };
                    let model = glam::Mat4::from_scale_rotation_translation(
                        wt.scale,
                        wt.rotation,
                        wt.position,
                    )
                    .to_cols_array_2d();
                    let uniform_aux = dm.material_data_y();
                    let draw_layers = m.layer_mask;
                    let hidden = world.has(ent, self.mesh_draw_hidden_id);
                    let transparent = shaders
                        .get(shader_id)
                        .is_some_and(|def| def.mesh_transparent());

                    // The scene may have been cleared since (`GpuScene::clear`): a
                    // remembered slot that no longer exists makes this a new entity.
                    if self
                        .slots
                        .get(&ent)
                        .is_some_and(|synced| !scene.is_live(synced.slot))
                    {
                        self.slots.remove(&ent);
                    }

                    match self.slots.get(&ent).cloned() {
                        None => {
                            let rec = SceneRecord {
                                mesh: m.mesh,
                                shader_id,
                                material_id: material_row,
                                uniform_aux,
                                layer_mask: draw_layers,
                                model,
                                bounds: world_bounds,
                                entity_id: ent,
                                batchable: true,
                                flags: if transparent {
                                    SCENE_FLAG_TRANSPARENT
                                } else {
                                    0
                                },
                                bins: &[],
                            };
                            if let Some(slot) = scene.insert(rec) {
                                self.slots.insert(
                                    ent,
                                    SyncedSlot {
                                        slot,
                                        stamp,
                                        model,
                                        bounds: world_bounds,
                                        mesh: m.mesh,
                                        material: dm.handle,
                                        material_row,
                                        shader_id,
                                        layer_mask: draw_layers,
                                        uniform_aux,
                                        hidden,
                                    },
                                );
                                inserts += 1;
                                if hidden {
                                    if scene.set_hidden(slot, true) {
                                        updates += 1;
                                    }
                                }
                            }
                        }
                        Some(mut prev) => {
                            // Geos and the batch key depend on mesh + shader; the layer
                            // mask has no in-place scene update — any of the three re-creates
                            // the slot.
                            if prev.mesh != m.mesh
                                || prev.shader_id != shader_id
                                || prev.layer_mask != draw_layers
                            {
                                scene.remove(prev.slot);
                                removes += 1;
                                let rec = SceneRecord {
                                    mesh: m.mesh,
                                    shader_id,
                                    material_id: material_row,
                                    uniform_aux,
                                    layer_mask: draw_layers,
                                    model,
                                    bounds: world_bounds,
                                    entity_id: ent,
                                    batchable: true,
                                    flags: if transparent {
                                        SCENE_FLAG_TRANSPARENT
                                    } else {
                                        0
                                    },
                                    bins: &[],
                                };
                                if let Some(slot) = scene.insert(rec) {
                                    self.slots.insert(
                                        ent,
                                        SyncedSlot {
                                            slot,
                                            stamp,
                                            model,
                                            bounds: world_bounds,
                                            mesh: m.mesh,
                                            material: dm.handle,
                                            material_row,
                                            shader_id,
                                            layer_mask: draw_layers,
                                            uniform_aux,
                                            hidden,
                                        },
                                    );
                                    inserts += 1;
                                    if hidden && scene.set_hidden(slot, true) {
                                        updates += 1;
                                    }
                                } else {
                                    self.slots.remove(&ent);
                                }
                                continue;
                            }
                            prev.stamp = stamp;
                            if prev.model != model || prev.bounds != world_bounds {
                                if scene.update_transform(prev.slot, model, world_bounds) {
                                    updates += 1;
                                }
                                prev.model = model;
                                prev.bounds = world_bounds;
                            }
                            if prev.uniform_aux != uniform_aux
                                && scene.update_aux(prev.slot, uniform_aux)
                            {
                                updates += 1;
                                prev.uniform_aux = uniform_aux;
                            }
                            if prev.material != dm.handle || prev.material_row != material_row {
                                if scene.update_material(
                                    prev.slot,
                                    material_row,
                                    prev.shader_id,
                                    transparent,
                                ) {
                                    updates += 1;
                                }
                                prev.material = dm.handle;
                                prev.material_row = material_row;
                            }
                            if prev.hidden != hidden && scene.set_hidden(prev.slot, hidden) {
                                updates += 1;
                                prev.hidden = hidden;
                            }
                            // `prev` is a clone — write it back.
                            self.slots.insert(ent, prev);
                        }
                    }
                }
            }
        }

        // Not seen this frame: entity despawned or became unrenderable — free the slot.
        let before = self.slots.len();
        self.slots.retain(|_, synced| {
            if synced.stamp == stamp {
                return true;
            }
            scene.remove(synced.slot);
            false
        });
        removes += (before - self.slots.len()) as u32;

        stats.scene_inserts = inserts;
        stats.scene_updates = updates;
        stats.scene_removes = removes;
        stats.scene_slots = self.slots.len() as u32;
    }
}
