use deerpunk_engine_common::components::SkinnedMesh3D;
use deerpunk_engine_common::components::WorldTransformComponent;
use deerpunk_engine_common::components::{
    CameraComponent, PointLight, SpotLight, TransformComponent,
};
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
    CameraDefinition, PointLightDraw, RenderScene, RenderTarget, SpotLightDraw,
};
use deerpunk_engine_renderer::SceneExtractGpuStats;
use deerpunk_engine_renderer::TerrainFamilies;

pub struct RenderExtractor {
    q_cameras: QueryId,
    q_lights: QueryId,
    q_spots: QueryId,
    world_transform_id: ComponentId,
    q_world_sync_roots: QueryId,
    q_world_sync_parented: QueryId,
    /// Persistent-scene diff sync for `Mesh3D` statics, `SkinnedMesh3D` and
    /// terrain splats (see [`SceneSync`]).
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
        let _ = world.component_init::<PointLight>();
        let _ = world.component_init::<SpotLight>();
        let world_transform_id =
            world.component_init::<deerpunk_engine_common::components::WorldTransformComponent>();
        // Registers `Mesh3D`, `SkinnedMesh3D`, `DrawMaterial`, `MeshDrawHidden`,
        // `TerrainSplatMaterial`, then prepares its own queries.
        let scene_sync = SceneSync::new(world);
        // Change detection + cascade: the sync walks only tables Flecs
        // flagged, and the `[none] ?TransformComponent(cascade ChildOf)` term
        // orders the parented query parents-first so a moved parent's subtree
        // is re-evaluated in the same pass (see `sync_world_transforms`).
        let q_world_sync_roots =
            world.query_prepare_detect_changes("TransformComponent, !(ChildOf, *)");
        let q_world_sync_parented = world.query_prepare_detect_changes(
            "TransformComponent, (ChildOf, *), [none] ?TransformComponent(cascade ChildOf)",
        );
        Self {
            q_cameras: world.query_prepare("TransformComponent, CameraComponent"),
            q_lights: world.query_prepare("WorldTransformComponent, PointLight"),
            q_spots: world.query_prepare("WorldTransformComponent, SpotLight"),
            world_transform_id,
            q_world_sync_roots,
            q_world_sync_parented,
            scene_sync,
            camera_list_scratch: Vec::new(),
        }
    }

    /// The set path's view into [`Self::scene_sync`]'s bookkeeping (see
    /// `SceneSync::multimesh_slot_info`).
    pub(crate) fn multimesh_slot_info(
        &self,
        entity: u64,
    ) -> Option<(
        deerpunk_engine_common::scene_submit::SceneSlot,
        *const deerpunk_engine_common::components::MeshGroup,
        u32,
    )> {
        self.scene_sync.multimesh_slot_info(entity)
    }

    /// [`TransformComponent`] → [`WorldTransformComponent`]; run before [`Self::extract`].
    pub fn sync_world_transforms(
        &self,
        world: &mut World,
        mode: deerpunk_engine_common::transform_hierarchy::SyncMode,
    ) -> deerpunk_engine_common::transform_hierarchy::SyncWorldTransformStats {
        deerpunk_engine_common::transform_hierarchy::sync_world_transforms_with_mode(
            world,
            self.q_world_sync_roots,
            self.q_world_sync_parented,
            mode,
        )
    }

    /// `view_entity`: if set, only that pawn's camera is used (server SetView).
    ///
    /// `Mesh3D` statics, `SkinnedMesh3D` slots and terrain splats go through
    /// [`SceneSync`] into the persistent [`GpuScene`] — this builds no
    /// per-frame draw list and frustum-culls nothing (the mesh pass culls over
    /// scene slots).
    ///
    /// `terrain_families` — splat material → family id interning; the renderer
    /// reads newly interned keys to build the splat bind groups.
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
        terrain_families: &mut TerrainFamilies,
        draw_world: bool,
    ) -> RenderScene {
        let mut scene = RenderScene::new();
        let extract_body_start = std::time::Instant::now();

        let _z_cam = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.cameras");
        if let Some(mut batches) = world.query_batches(self.q_cameras) {
            batches.read_only();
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
                terrain_families,
            });
        }
        let _z_lights = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.lights");
        if let Some(mut batches) = world.query_batches(self.q_lights) {
            batches.read_only();
            for batch in batches {
                // World poses: glTF-scene lights are parented under their
                // scene's nodes, so the local `TransformComponent` position is
                // file units (pre root scale) and useless for shading.
                let transforms = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[0] as *const WorldTransformComponent,
                        batch.count,
                    )
                };
                let lights = unsafe {
                    std::slice::from_raw_parts(batch.columns[1] as *const PointLight, batch.count)
                };
                for (t, l) in transforms.iter().zip(lights.iter()) {
                    scene.point_lights.push(PointLightDraw {
                        position: [t.position.x, t.position.y, t.position.z],
                        color: l.color,
                        intensity: l.intensity,
                        range: l.range,
                    });
                }
            }
        }
        if let Some(mut batches) = world.query_batches(self.q_spots) {
            batches.read_only();
            for batch in batches {
                let transforms = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[0] as *const WorldTransformComponent,
                        batch.count,
                    )
                };
                let lights = unsafe {
                    std::slice::from_raw_parts(batch.columns[1] as *const SpotLight, batch.count)
                };
                for (t, l) in transforms.iter().zip(lights.iter()) {
                    // Cone axis is the entity's local +Y forward basis
                    // (same convention as the camera view matrix).
                    let dir = t.rotation * glam::Vec3::Y;
                    scene.spot_lights.push(SpotLightDraw {
                        position: [t.position.x, t.position.y, t.position.z],
                        direction: [dir.x, dir.y, dir.z],
                        color: l.color,
                        intensity: l.intensity,
                        range: l.range,
                        inner_angle: l.inner_angle,
                        outer_angle: l.outer_angle,
                        cookie: l.cookie,
                    });
                }
            }
        }
        gpu_stats.extractor_ms = extract_body_start.elapsed().as_secs_f32() * 1000.0;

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
