use deerpunk_engine_common::components::SkinnedMesh3D;
use deerpunk_engine_common::components::WorldTransformComponent;
use deerpunk_engine_common::components::{
    CameraComponent, CameraMaterialTarget, CameraTextureTarget, LightFlags, PointLight, SpotLight,
    TransformComponent, VolumeShadow,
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
    CameraDefinition, PointLightDraw, RenderScene, RenderTarget, SpotLightDraw, VolumeLightDraw,
};
use deerpunk_engine_renderer::SceneExtractGpuStats;
use deerpunk_engine_renderer::TerrainFamilies;

/// Cap on interned shadow entries. Static lights bake once, so steady state
/// stays small; the clear keeps the map bounded if shadows are re-baked or
/// removed/reset repeatedly.
const SHADOW_CACHE_MAX: usize = 512;

pub struct RenderExtractor {
    q_cameras: QueryId,
    q_lights: QueryId,
    q_spots: QueryId,
    q_decals: QueryId,
    world_transform_id: ComponentId,
    material_target_id: ComponentId,
    texture_target_id: ComponentId,
    q_world_sync_roots: QueryId,
    q_world_sync_parented: QueryId,
    /// Persistent-scene diff sync for `Mesh3D` statics, `SkinnedMesh3D` and
    /// terrain splats (see [`SceneSync`]).
    scene_sync: SceneSync,
    camera_list_scratch: Vec<(u64, TransformComponent, CameraComponent)>,
    /// Interned baked shadows by light entity; per-frame snapshot rows share
    /// one `Arc` per distinct shadow instead of copying 1 KiB per light.
    shadow_cache: std::collections::HashMap<u64, std::sync::Arc<[u32; 256]>>,
}

impl RenderExtractor {
    pub fn new(world: &mut World) -> Self {
        // Components first, queries after: flecs rejects a query that names a
        // component nobody registered yet.
        let _ = world.component_init::<TransformComponent>();
        let _ = world.component_init::<CameraComponent>();
        let material_target_id = world.component_init::<CameraMaterialTarget>();
        let texture_target_id = world.component_init::<CameraTextureTarget>();
        let _ = world.component_init::<SkinnedMesh3D>();
        let _ = world.component_init::<PointLight>();
        let _ = world.component_init::<SpotLight>();
        let _ = world.component_init::<VolumeShadow>();
        let _ = world.component_init::<deerpunk_engine_common::components::DecalProjector>();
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
            q_lights: world.query_prepare("WorldTransformComponent, PointLight, ?VolumeShadow"),
            q_spots: world.query_prepare("WorldTransformComponent, SpotLight, ?VolumeShadow"),
            q_decals: world.query_prepare("WorldTransformComponent, DecalProjector"),
            world_transform_id,
            material_target_id,
            texture_target_id,
            q_world_sync_roots,
            q_world_sync_parented,
            scene_sync,
            camera_list_scratch: Vec::new(),
            shadow_cache: std::collections::HashMap::new(),
        }
    }

    /// Interns a baked shadow by content so per-frame snapshot rows share one
    /// `Arc` per distinct shadow instead of copying 1 KiB per light per frame.
    fn intern_shadow(&mut self, key: u64, depth: &[u32; 256]) -> std::sync::Arc<[u32; 256]> {
        if let Some(arc) = self.shadow_cache.get(&key) {
            if &**arc == depth {
                return arc.clone();
            }
        }
        if self.shadow_cache.len() >= SHADOW_CACHE_MAX {
            self.shadow_cache.clear();
        }
        let arc: std::sync::Arc<[u32; 256]> = std::sync::Arc::from(*depth);
        self.shadow_cache.insert(key, arc.clone());
        arc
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

    /// `view_entity`: if set, only that pawn's cameras and standalone material
    /// cameras are used (server SetView).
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
                    self.camera_list_scratch.push((entities[i], *t, *c));
                }
            }
            self.camera_list_scratch
                .sort_by_key(|(e, _, c)| (c.order, *e));
            for (ent, t, c) in self.camera_list_scratch.drain(..) {
                let target = if let Some(material) =
                    world.get::<CameraMaterialTarget>(ent, self.material_target_id)
                {
                    // Material output is independent of the pawn view; a bad
                    // target must not leak into UI or surface composition.
                    if material.slot == 0
                        || !(1..=2048).contains(&material.width)
                        || !(1..=2048).contains(&material.height)
                        || !material.shift.into_iter().all(f32::is_finite)
                    {
                        continue;
                    }
                    RenderTarget::Texture {
                        handle: material.slot,
                        width: material.width,
                        height: material.height,
                        format: wgpu::TextureFormat::Rgba16Float,
                        material: Some(material),
                    }
                } else {
                    if !camera_entity_in_view(world, view_entity, ent) {
                        continue;
                    }
                    world
                        .get::<CameraTextureTarget>(ent, self.texture_target_id)
                        .filter(|t| t.handle != 0)
                        .map(|t| RenderTarget::Texture {
                            handle: t.handle,
                            width: t.width.max(1),
                            height: t.height.max(1),
                            format: wgpu::TextureFormat::Rgba8UnormSrgb,
                            material: None,
                        })
                        .unwrap_or(RenderTarget::Surface)
                };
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
                    target,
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
                // Optional `?VolumeShadow` term: the column pointer is null for
                // batches whose entities carry no shadow component.
                let shadows = batch.columns.get(2).and_then(|&p| {
                    // SAFETY: same per-batch contiguous-column layout as the
                    // required terms above; non-null only when every entity in
                    // the batch has a `VolumeShadow`.
                    (!p.is_null()).then(|| unsafe {
                        std::slice::from_raw_parts(p as *const VolumeShadow, batch.count)
                    })
                });
                // SAFETY: batch entity IDs have the same row indices as the component columns.
                let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                for (i, (t, l)) in transforms.iter().zip(lights.iter()).enumerate() {
                    // Virtual lights never enter the surface-light arrays, so
                    // they cannot crowd out real dynamic lights on the GPU.
                    if !l.flags.contains(LightFlags::SURFACES) {
                        if !l.flags.is_virtual() && !l.flags.contains(LightFlags::VOLUMETRICS) {
                            continue;
                        }
                        // Point-shaped volume row: `inner_angle == outer_angle == 0.0`.
                        let dir = t.rotation * glam::Vec3::Y;
                        scene.volume_lights.push(VolumeLightDraw {
                            light: SpotLightDraw {
                                position: [t.position.x, t.position.y, t.position.z],
                                direction: [dir.x, dir.y, dir.z],
                                color: l.color,
                                intensity: l.intensity,
                                range: l.range,
                                inner_angle: 0.0,
                                outer_angle: 0.0,
                                cookie: 0,
                                flags: l.flags,
                                shadow_strength: l.shadow_strength,
                            },
                            shadow: shadows.map(|s| self.intern_shadow(entities[i], &s[i].depth)),
                        });
                        continue;
                    }
                    scene.point_lights.push(PointLightDraw {
                        position: [t.position.x, t.position.y, t.position.z],
                        color: l.color,
                        intensity: l.intensity,
                        range: l.range,
                        flags: l.flags,
                        shadow_strength: l.shadow_strength,
                    });
                }
            }
        }
        if let Some(mut batches) = world.query_batches(self.q_decals) {
            batches.read_only();
            for batch in batches {
                let transforms = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[0] as *const WorldTransformComponent,
                        batch.count,
                    )
                };
                let projectors = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[1]
                            as *const deerpunk_engine_common::components::DecalProjector,
                        batch.count,
                    )
                };
                for (t, p) in transforms.iter().zip(projectors.iter()) {
                    let mut projector = *p;
                    // The decal shader reads materials[row] straight from the
                    // texture-set SSBO, so the draw carries the GPU row, not
                    // the handle (row 0 = white/default).
                    projector.material.0 =
                        material_store.resolve_gpu(p.material, material_allocator, device, queue);
                    scene
                        .decals
                        .push(deerpunk_engine_renderer::snapshot::DecalDraw {
                            world: p.world_matrix(t),
                            projector,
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
                // Optional `?VolumeShadow` term: the column pointer is null for
                // batches whose entities carry no shadow component.
                let shadows = batch.columns.get(2).and_then(|&p| {
                    // SAFETY: same per-batch contiguous-column layout as the
                    // required terms above; non-null only when every entity in
                    // the batch has a `VolumeShadow`.
                    (!p.is_null()).then(|| unsafe {
                        std::slice::from_raw_parts(p as *const VolumeShadow, batch.count)
                    })
                });
                // SAFETY: batch entity IDs have the same row indices as the component columns.
                let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                for (i, (t, l)) in transforms.iter().zip(lights.iter()).enumerate() {
                    // Cone axis is the entity's local +Y forward basis
                    // (same convention as the camera view matrix).
                    let dir = t.rotation * glam::Vec3::Y;
                    if !l.flags.contains(LightFlags::SURFACES) {
                        if !l.flags.is_virtual() && !l.flags.contains(LightFlags::VOLUMETRICS) {
                            continue;
                        }
                        scene.volume_lights.push(VolumeLightDraw {
                            light: SpotLightDraw {
                                position: [t.position.x, t.position.y, t.position.z],
                                direction: [dir.x, dir.y, dir.z],
                                color: l.color,
                                intensity: l.intensity,
                                range: l.range,
                                inner_angle: l.inner_angle,
                                outer_angle: l.outer_angle,
                                cookie: l.cookie,
                                flags: l.flags,
                                shadow_strength: l.shadow_strength,
                            },
                            shadow: shadows.map(|s| self.intern_shadow(entities[i], &s[i].depth)),
                        });
                        continue;
                    }
                    scene.spot_lights.push(SpotLightDraw {
                        position: [t.position.x, t.position.y, t.position.z],
                        direction: [dir.x, dir.y, dir.z],
                        color: l.color,
                        intensity: l.intensity,
                        range: l.range,
                        inner_angle: l.inner_angle,
                        outer_angle: l.outer_angle,
                        cookie: l.cookie,
                        flags: l.flags,
                        shadow_strength: l.shadow_strength,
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

    #[test]
    fn decal_follows_rotated_scaled_parent() {
        use deerpunk_engine_common::components::DecalProjector;
        use deerpunk_engine_common::transform_hierarchy::SyncMode;
        use glam::{Quat, Vec3};

        let mut world = World::new();
        let extractor = RenderExtractor::new(&mut world);
        let transform_id = world.component_init::<TransformComponent>();
        let decal_id = world.component_init::<DecalProjector>();
        let parent = world.spawn();
        let child = world.spawn_child(parent);
        world.set(
            parent,
            transform_id,
            TransformComponent {
                position: Vec3::X * 5.0,
                rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
                scale: Vec3::splat(2.0),
                ..Default::default()
            },
        );
        world.set(
            child,
            transform_id,
            TransformComponent {
                position: Vec3::X,
                ..Default::default()
            },
        );
        world.set(child, decal_id, DecalProjector::default());
        extractor.sync_world_transforms(&mut world, SyncMode::FullWalk);
        let pose = world
            .get::<WorldTransformComponent>(child, extractor.world_transform_id)
            .unwrap();
        let projector = world.get::<DecalProjector>(child, decal_id).unwrap();
        let matrix = projector.world_matrix(&pose);
        assert!((matrix.transform_point3(Vec3::ZERO) - Vec3::new(5.0, 2.0, 0.0)).length() < 1e-4);
        assert!((matrix.transform_vector3(Vec3::X) - Vec3::Y * 2.0).length() < 1e-4);
    }
}
