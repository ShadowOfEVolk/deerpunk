use deerpunk_engine_common::components::mesh3d::Mesh3D;
use deerpunk_engine_common::components::terrain_splat::TerrainSplatMaterial;
use deerpunk_engine_common::components::SkinnedMesh3D;
use deerpunk_engine_common::components::WorldTransformComponent;
use deerpunk_engine_common::components::{CameraComponent, PointLight, TransformComponent};
use deerpunk_engine_common::material::DrawMaterial;
use deerpunk_engine_common::resource::mesh_registry::MeshRegistry;
use deerpunk_engine_common::transform_hierarchy::camera_world_pose;

use crate::camera_util::camera_entity_in_view;
use crate::scene_sync::{SceneSync, SceneSyncFrame};
use deerpunk_engine_common::world::{ComponentId, QueryId, World};
use deerpunk_engine_renderer::gpu_scene::GpuScene;
use deerpunk_engine_renderer::material_allocator::MaterialAllocator;
use deerpunk_engine_renderer::material_store::MaterialStore;
use deerpunk_engine_renderer::shader_registry::ShaderRegistry;
use deerpunk_engine_renderer::snapshot::{
    CameraDefinition, PointLightDraw, RenderScene, RenderTarget, SkinnedMeshDraw, TerrainSplatDraw,
};
use deerpunk_engine_renderer::SceneExtractGpuStats;

pub struct RenderExtractor {
    q_cameras: QueryId,
    q_terrain_splat: QueryId,
    q_lights: QueryId,
    q_skinned: QueryId,
    skinned_id: ComponentId,
    world_transform_id: ComponentId,
    q_world_sync_roots: QueryId,
    q_world_sync_parented: QueryId,
    /// Persistent-scene diff sync for `Mesh3D` statics (see [`SceneSync`]).
    scene_sync: SceneSync,
    camera_list_scratch: Vec<(u64, TransformComponent, CameraComponent)>,
}

impl RenderExtractor {
    pub fn new(world: &mut World) -> Self {
        // Components first, queries after: flecs rejects a query that names a
        // component nobody registered yet.
        let _ = world.component_init::<TransformComponent>();
        let _ = world.component_init::<CameraComponent>();
        let _ = world.component_init::<SkinnedMesh3D>();
        let _ = world.component_init::<TerrainSplatMaterial>();
        let _ = world.component_init::<PointLight>();
        let world_transform_id =
            world.component_init::<deerpunk_engine_common::components::WorldTransformComponent>();
        // Registers `Mesh3D`, `DrawMaterial`, `MeshDrawHidden`, then prepares its own query.
        let scene_sync = SceneSync::new(world);
        let q_world_sync_roots = world.query_prepare("TransformComponent, !(ChildOf, *)");
        let q_world_sync_parented = world.query_prepare("TransformComponent, (ChildOf, *)");
        Self {
            q_cameras: world.query_prepare("TransformComponent, CameraComponent"),
            q_terrain_splat: world
                .query_prepare("TransformComponent, Mesh3D, TerrainSplatMaterial"),
            q_lights: world.query_prepare("TransformComponent, PointLight"),
            q_skinned: world.query_prepare(
                "WorldTransformComponent, SkinnedMesh3D, DrawMaterial, !MeshDrawHidden",
            ),
            skinned_id: world.component_init::<SkinnedMesh3D>(),
            world_transform_id,
            q_world_sync_roots,
            q_world_sync_parented,
            scene_sync,
            camera_list_scratch: Vec::new(),
        }
    }

    /// [`TransformComponent`] → [`WorldTransformComponent`]; run before [`Self::extract`].
    pub fn sync_world_transforms(
        &self,
        world: &mut World,
    ) -> deerpunk_engine_common::transform_hierarchy::SyncWorldTransformStats {
        deerpunk_engine_common::transform_hierarchy::sync_world_transforms(
            world,
            self.q_world_sync_roots,
            self.q_world_sync_parented,
        )
    }

    fn skinned_world_bounds(
        &self,
        world: &World,
        meshes: &MeshRegistry,
        ent: u64,
        sm: &SkinnedMesh3D,
        wt: &WorldTransformComponent,
    ) -> Option<deerpunk_engine_renderer::Aabb> {
        let pos = wt.position.to_array();
        let rot = wt.rotation.to_array();
        let scale = wt.scale.to_array();
        if let Some((min, max)) = sm.fresh_world(pos, rot, scale) {
            return Some(deerpunk_engine_renderer::Aabb::from_min_max(
                glam::Vec3::from_array(min),
                glam::Vec3::from_array(max),
            ));
        }
        let mut updated = *sm;
        if !updated.has_local_bounds() {
            let cpu = meshes.get(sm.mesh)?;
            updated = updated.set_local_bounds(cpu.bounds_min, cpu.bounds_max);
        }
        let local = deerpunk_engine_renderer::Aabb::from_min_max(
            glam::Vec3::from_array(updated.bounds_min),
            glam::Vec3::from_array(updated.bounds_max),
        );
        let baked = local.transformed_trs(wt.position, wt.rotation, wt.scale);
        updated.bake_world(pos, rot, scale, baked.min.to_array(), baked.max.to_array());
        world.set(ent, self.skinned_id, updated);
        Some(baked)
    }

    /// `view_entity`: if set, only that pawn's camera is used (server SetView).
    ///
    /// Static `Mesh3D` entities go through [`SceneSync`] into the persistent
    /// [`GpuScene`] — this builds no per-frame draw list and frustum-culls
    /// nothing (the mesh pass culls over scene slots).
    ///
    /// `material_store` — for resolving `DrawMaterial` handles to GPU indices.
    /// `material_allocator` — shared GPU SSBO (same buffer the renderer binds).
    /// `device` / `queue` — for lazy GPU upload of new materials.
    #[allow(clippy::too_many_arguments)]
    pub fn extract(
        &mut self,
        world: &World,
        registry: &MeshRegistry,
        scene_gpu: &mut GpuScene,
        view_entity: Option<u64>,
        material_store: &mut MaterialStore,
        material_allocator: &mut MaterialAllocator,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        shaders: &ShaderRegistry,
        gpu_stats: &mut SceneExtractGpuStats,
        draw_world: bool,
    ) -> RenderScene {
        let lookup =
            |ent: u64,
             h: deerpunk_engine_common::resource::mesh_handle::MeshHandle|
             -> Option<&std::sync::Arc<deerpunk_engine_common::resource::mesh::Mesh>> {
                if let Some(m) = registry.get(h) {
                    return Some(m);
                }
                if h.is_valid() {
                    log::error!(
                        "entity {ent:#x}: stale MeshHandle {:?} — skipping draw (refresh Mesh3D on entity)",
                        h
                    );
                } else {
                    log::warn!("entity {ent:#x}: invalid MeshHandle on Mesh3D — skipping draw",);
                }
                None
            };
        let mut scene = RenderScene::new();
        let extract_body_start = std::time::Instant::now();

        let _z_cam = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.cameras");
        if let Some(batches) = world.query_batches(self.q_cameras) {
            self.camera_list_scratch.clear();
            for batch in batches {
                let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                let transforms = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[0] as *const TransformComponent,
                        batch.count,
                    )
                };
                let cameras = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[1] as *const CameraComponent,
                        batch.count,
                    )
                };
                for (i, (t, c)) in transforms.iter().zip(cameras.iter()).enumerate() {
                    let ent = entities[i];
                    if !camera_entity_in_view(world, view_entity, ent) {
                        continue;
                    }
                    self.camera_list_scratch.push((ent, *t, *c));
                }
            }
            self.camera_list_scratch
                .sort_by_key(|(e, _, c)| (c.order, *e));
            for (ent, t, c) in self.camera_list_scratch.drain(..) {
                let (world_pos, world_rot) = world
                    .get::<WorldTransformComponent>(ent, self.world_transform_id)
                    .map(|w| (w.position, w.rotation))
                    .unwrap_or_else(|| camera_world_pose(world, ent, &t));
                scene.push_camera(CameraDefinition {
                    position: world_pos.to_array(),
                    rotation: world_rot,
                    fov_y: c.fov_y,
                    near: c.near,
                    far: c.far,
                    target: RenderTarget::Surface,
                    layer_mask: c.layer_mask,
                    order: c.order,
                    pass_mask: c.pass_mask,
                    color_load: c.color_load,
                    depth: c.depth,
                    dirty: true,
                });
            }
        }

        if draw_world {
            {
                let _z_static =
                    deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.static");
                self.scene_sync.sync(SceneSyncFrame {
                    world,
                    registry,
                    scene: scene_gpu,
                    material_store,
                    material_allocator,
                    device,
                    queue,
                    shaders,
                    stats: gpu_stats,
                });
            }
            let _z_terrain =
                deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.terrain");
            if let Some(batches) = world.query_batches(self.q_terrain_splat) {
                for batch in batches {
                    let entities =
                        unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                    let transforms = unsafe {
                        std::slice::from_raw_parts(
                            batch.columns[0] as *const TransformComponent,
                            batch.count,
                        )
                    };
                    let meshes = unsafe {
                        std::slice::from_raw_parts(batch.columns[1] as *const Mesh3D, batch.count)
                    };
                    let splats = unsafe {
                        std::slice::from_raw_parts(
                            batch.columns[2] as *const TerrainSplatMaterial,
                            batch.count,
                        )
                    };
                    for i in 0..batch.count {
                        let ent = entities[i];
                        let t = &transforms[i];
                        let m = &meshes[i];
                        let s = &splats[i];
                        let model_mat = glam::Mat4::from_scale_rotation_translation(
                            t.scale, t.rotation, t.position,
                        );
                        let Some(cpu) = lookup(ent, m.mesh) else {
                            continue;
                        };
                        let _ = cpu;
                        gpu_stats.terrain_draws += 1;
                        scene.geometry.terrain_splat_draws.push(TerrainSplatDraw {
                            mesh: m.mesh,
                            model_mat: model_mat.to_cols_array_2d(),
                            layers: s.layers,
                            splat_map: s.splat_map,
                            sun_dir: s.sun_dir,
                            ambient: s.ambient,
                        });
                    }
                }
            }
            let _z_skinned =
                deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.skinned");
            if let Some(batches) = world.query_batches(self.q_skinned) {
                for batch in batches {
                    let entities =
                        unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                    let world_xforms = unsafe {
                        std::slice::from_raw_parts(
                            batch.columns[0] as *const WorldTransformComponent,
                            batch.count,
                        )
                    };
                    let meshes = unsafe {
                        std::slice::from_raw_parts(
                            batch.columns[1] as *const SkinnedMesh3D,
                            batch.count,
                        )
                    };
                    let draw_mats = unsafe {
                        std::slice::from_raw_parts(
                            batch.columns[2] as *const DrawMaterial,
                            batch.count,
                        )
                    };
                    for i in 0..batch.count {
                        let ent = entities[i];
                        let wt = &world_xforms[i];
                        let sm = &meshes[i];
                        let dm = &draw_mats[i];
                        if sm.bone_buffer == 0 {
                            continue;
                        }
                        let Some(bounds) = self.skinned_world_bounds(world, registry, ent, sm, wt)
                        else {
                            continue;
                        };
                        let draw_layers = sm.layer_mask;
                        if draw_layers == 0 {
                            continue;
                        }
                        let t0 = std::time::Instant::now();
                        let material_id = material_store.resolve_gpu_tracked(
                            dm.handle,
                            material_allocator,
                            device,
                            queue,
                            Some(gpu_stats),
                        );
                        gpu_stats.resolve_ms += t0.elapsed().as_secs_f32() * 1000.0;
                        let shader_id =
                            material_store.get(dm.handle).map(|e| e.shader).unwrap_or(0);
                        let model = glam::Mat4::from_scale_rotation_translation(
                            wt.scale,
                            wt.rotation,
                            wt.position,
                        );
                        scene.geometry.skinned_mesh_draws.push(SkinnedMeshDraw {
                            mesh: sm.mesh,
                            model_mat: model.to_cols_array_2d(),
                            layer_mask: draw_layers,
                            material_id,
                            shader_id,
                            bone_buffer: sm.bone_buffer,
                            world_bounds: bounds,
                            entity_id: ent,
                        });
                    }
                }
            }
        }

        let _z_lights = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.lights");
        if let Some(batches) = world.query_batches(self.q_lights) {
            for batch in batches {
                let transforms = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[0] as *const TransformComponent,
                        batch.count,
                    )
                };
                let lights = unsafe {
                    std::slice::from_raw_parts(batch.columns[1] as *const PointLight, batch.count)
                };
                for (t, l) in transforms.iter().zip(lights.iter()) {
                    scene.geometry.point_lights.push(PointLightDraw {
                        position: [t.position.x, t.position.y, t.position.z],
                        color: l.color,
                        intensity: l.intensity,
                        range: l.range,
                    });
                }
            }
        }
        gpu_stats.extractor_ms = extract_body_start.elapsed().as_secs_f32() * 1000.0;
        gpu_stats.skinned_draws = scene.geometry.skinned_mesh_draws.len() as u32;

        scene
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each query names components that must be registered first: flecs fails
    /// the query (a startup crash) while one of them is still unknown.
    #[test]
    fn extractor_registers_query_components_before_preparing_queries() {
        let _ = RenderExtractor::new(&mut World::new());
    }
}
