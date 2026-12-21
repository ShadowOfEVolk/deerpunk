//! ECS → GpuScene diff sync for `Mesh3D` statics, `SkinnedMesh3D` slots,
//! terrain splats and `MultiMesh3D` world slots.
//!
//! One persistent scene slot per `WorldTransformComponent + Mesh3D +
//! DrawMaterial` entity (statics), one per `WorldTransformComponent +
//! SkinnedMesh3D + DrawMaterial` entity (skinned: the slot flags
//! [`SCENE_FLAG_SKINNED`], the family carries the bone palette, one bind
//! family per palette), and one per `WorldTransformComponent + Mesh3D +
//! TerrainSplatMaterial` entity (terrain splat: the built-in
//! [`SHADER_TERRAIN_SPLAT`] pass, one bind family per splat material).
//!
//! One slot per `WorldTransformComponent + MultiMesh3D` entity too:
//! the world geometry draws as ONE slot whose groups (index ranges, own
//! material and bounds each) the GPU cull gates on the component's visibility
//! mask. The group array and mask words are caller-owned for the component's
//! lifetime (see the component doc); the diff keys on the array identity, and
//! mask writes apply in the set path straight into the slot's flat
//! `scene_masks` words — they never come through the per-frame sync.
//!
//! `uniform_aux` per slot: an optional per-entity `?MeshUniformAux` override
//! wins, else `DrawMaterial::material_data_y` (reveal/crack).
//!
//! No query filters `MeshDrawHidden` on purpose: a hidden entity keeps its
//! slot and its scene row only gains [`SCENE_FLAG_HIDDEN`]. Each frame
//! compares every entity against the values its slot was built from and
//! touches only changed rows — a frame where nothing moved writes nothing to
//! the scene.

use std::collections::{HashMap, HashSet};

use deerpunk_engine_common::components::draw_fx::DrawFx;
use deerpunk_engine_common::components::mesh3d::Mesh3D;
use deerpunk_engine_common::components::multi_mesh_3d::MultiMesh3D;
use deerpunk_engine_common::components::terrain_splat::TerrainSplatMaterial;
use deerpunk_engine_common::components::SkinnedMesh3D;
use deerpunk_engine_common::components::{
    MeshDrawHidden, WorldTransformComponent, RENDER_LAYER_DEFAULT_DRAW,
};
use deerpunk_engine_common::material::DrawMaterial;
use deerpunk_engine_common::material::{MaterialHandle, MeshUniformAux, ShaderId};
use deerpunk_engine_common::resource::mesh_handle::MeshHandle;
use deerpunk_engine_common::resource::mesh_registry::MeshRegistry;
use deerpunk_engine_common::world::{ComponentId, EntityId, QueryId, World};
use deerpunk_engine_renderer::gpu_scene::{
    GpuScene, MultimeshGroup, MultimeshRecord, SceneRecord, SceneSlot, FAMILY_SKINNED,
    FAMILY_STATIC, SCENE_FLAG_SKINNED, SCENE_FLAG_TRANSPARENT, SHADER_TERRAIN_SPLAT,
};
use deerpunk_engine_renderer::material_allocator::MaterialAllocator;
use deerpunk_engine_renderer::material_store::MaterialStore;
use deerpunk_engine_renderer::shader_registry::ShaderRegistry;
use deerpunk_engine_renderer::{Aabb, SceneExtractGpuStats};
use deerpunk_engine_renderer::{TerrainFamilies, TerrainSplatKey};

/// World bounds of a mesh component with the shared baked-bounds cache.
trait BakedBounds: Copy {
    fn mesh(&self) -> MeshHandle;
    fn local_bounds(&self) -> ([f32; 3], [f32; 3]);
    fn fresh_world(
        &self,
        pos: [f32; 3],
        rot: [f32; 4],
        scale: [f32; 3],
    ) -> Option<([f32; 3], [f32; 3])>;
    fn set_local_bounds(self, min: [f32; 3], max: [f32; 3]) -> Self;
    fn has_local_bounds(&self) -> bool;
    fn bake_world(
        &mut self,
        pos: [f32; 3],
        rot: [f32; 4],
        scale: [f32; 3],
        world_min: [f32; 3],
        world_max: [f32; 3],
    );
}

impl BakedBounds for Mesh3D {
    fn mesh(&self) -> MeshHandle {
        self.mesh
    }
    fn local_bounds(&self) -> ([f32; 3], [f32; 3]) {
        (self.bounds_min, self.bounds_max)
    }
    fn fresh_world(
        &self,
        pos: [f32; 3],
        rot: [f32; 4],
        scale: [f32; 3],
    ) -> Option<([f32; 3], [f32; 3])> {
        Mesh3D::fresh_world(self, pos, rot, scale)
    }
    fn set_local_bounds(self, min: [f32; 3], max: [f32; 3]) -> Self {
        Mesh3D::set_local_bounds(self, min, max)
    }
    fn has_local_bounds(&self) -> bool {
        Mesh3D::has_local_bounds(self)
    }
    fn bake_world(
        &mut self,
        pos: [f32; 3],
        rot: [f32; 4],
        scale: [f32; 3],
        world_min: [f32; 3],
        world_max: [f32; 3],
    ) {
        Mesh3D::bake_world(self, pos, rot, scale, world_min, world_max)
    }
}

/// `uniform_aux` for one drawn entity: the per-entity [`MeshUniformAux`]
/// override when the entity carries it, else [`DrawMaterial::material_data_y`]
/// (reveal/crack semantics).
fn resolve_uniform_aux(aux: Option<MeshUniformAux>, dm: &DrawMaterial) -> u32 {
    match aux {
        Some(a) => a.value,
        None => dm.material_data_y(),
    }
}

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
    /// Packed `DrawFx` word (`0` = no component / absent — presence rides
    /// the word's bit 31).
    draw_fx: u32,
    hidden: bool,
}

/// One skinned entity's current sync inputs (pure data; the diff is unit-tested).
#[derive(Clone)]
struct SkinnedInput {
    model: [[f32; 4]; 4],
    bounds: Aabb,
    mesh: MeshHandle,
    material: MaterialHandle,
    material_row: u32,
    shader_id: ShaderId,
    layer_mask: u32,
    bone_buffer: u32,
    uniform_aux: u32,
    /// Packed `DrawFx` word (`0` = no component / absent).
    draw_fx: u32,
    grid_eligible: bool,
    hidden: bool,
}

/// Mirror of one synced skinned slot.
#[derive(Clone)]
struct SyncedSkinned {
    slot: SceneSlot,
    stamp: u64,
    input: SkinnedInput,
}

/// What syncing one skinned entity must do to its slot (pure; unit-tested):
/// `Insert` when no slot exists, `Recreate` when the geos or the group key's
/// shader/layer parts change, `Update` fields in place otherwise.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SkinnedAction {
    Insert,
    Recreate,
    Update {
        transform: bool,
        palette: bool,
        material: bool,
        aux: bool,
        fx: bool,
        hidden: Option<bool>,
    },
}

/// The diff decision for one skinned entity against its synced slot.
fn skinned_action(prev: Option<&SkinnedInput>, cur: &SkinnedInput) -> SkinnedAction {
    let Some(prev) = prev else {
        return SkinnedAction::Insert;
    };
    if prev.mesh != cur.mesh || prev.shader_id != cur.shader_id || prev.layer_mask != cur.layer_mask
    {
        return SkinnedAction::Recreate;
    }
    SkinnedAction::Update {
        transform: prev.model != cur.model || prev.bounds != cur.bounds,
        palette: prev.bone_buffer != cur.bone_buffer,
        material: prev.material != cur.material || prev.material_row != cur.material_row,
        aux: prev.uniform_aux != cur.uniform_aux,
        fx: prev.draw_fx != cur.draw_fx,
        hidden: (prev.hidden != cur.hidden).then_some(cur.hidden),
    }
}

/// Mirror of one synced terrain splat slot.
#[derive(Clone)]
struct SyncedTerrain {
    slot: SceneSlot,
    stamp: u64,
    model: [[f32; 4]; 4],
    bounds: Aabb,
    mesh: MeshHandle,
    layer_mask: u32,
    /// Interned splat material (the packed [`FAMILY_TERRAIN`] family).
    family: u32,
    hidden: bool,
}

/// Mirror of one synced multimesh slot (one per `MultiMesh3D` entity).
/// The group array is caller-owned and immutable while its identity
/// `(groups ptr, count)` holds (the component contract), so the diff keys on
/// the identity, never on group values. The group mask is NOT mirrored here: the
/// set path applies mask writes straight into the slot's `scene_masks` range.
#[derive(Clone)]
struct SyncedMultimesh {
    slot: SceneSlot,
    stamp: u64,
    model: [[f32; 4]; 4],
    mesh: MeshHandle,
    layer_mask: u32,
    /// Packed bind family the slot was built/updated with (`FAMILY_STATIC`,
    /// or `FAMILY_SKINNED | palette` for skinned multimesh entities).
    family: u32,
    /// `material_data.y` (uniform aux) the slot's rows carry.
    aux: u32,
    /// Packed `DrawFx` word (`0` = no component / absent).
    draw_fx: u32,
    /// Identity of the caller-owned group array the slot was built from.
    groups_ptr: *const deerpunk_engine_common::components::MeshGroup,
    groups_count: u32,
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
    /// Terrain splat material → family id interning; the renderer reads the
    /// newly interned keys to build the families' bind groups.
    pub terrain_families: &'a mut TerrainFamilies,
}

/// Keeps one persistent [`GpuScene`] slot per static mesh, skinned mesh and
/// terrain splat entity, updated diff-only. One slot per `MultiMesh3D`
/// entity too — the world geometry's visibility is that slot's group mask,
/// not per-group hidden flags.
pub struct SceneSync {
    slots: HashMap<EntityId, SyncedSlot>,
    skinned: HashMap<EntityId, SyncedSkinned>,
    terrain_slots: HashMap<EntityId, SyncedTerrain>,
    multimesh: HashMap<EntityId, SyncedMultimesh>,
    q_static: QueryId,
    q_skinned: QueryId,
    q_terrain: QueryId,
    q_multimesh: QueryId,
    mesh3d_id: ComponentId,
    skinned3d_id: ComponentId,
    multimesh_id: ComponentId,
    mesh_draw_hidden_id: ComponentId,
    /// Frame counter: slots not seen by the current sync are stale.
    stamp: u64,
    /// Last seen [`GpuScene::clear_epoch`]; a change means every slot id went
    /// stale at once, so the next sync re-processes everything regardless of
    /// change flags.
    last_clear_epoch: u64,
    /// Material rows can be retired without touching any ECS table.
    material_row_revision: u64,
    /// Entities already logged for a material without a shader (logged once, ever).
    missing_shader: HashSet<EntityId>,
}

impl SceneSync {
    /// Registers every component its queries name before preparing them.
    pub fn new(world: &mut World) -> Self {
        let _ = world.component_init::<WorldTransformComponent>();
        let _ = world.component_init::<MeshDrawHidden>();
        let mesh3d_id =
            world.component_init::<deerpunk_engine_common::components::mesh3d::Mesh3D>();
        let skinned3d_id =
            world.component_init::<deerpunk_engine_common::components::SkinnedMesh3D>();
        let _ = world.component_init::<DrawMaterial>();
        // Per-draw `uniform_aux` override (`MeshUniform.material_data.y`).
        // Registered before the queries so their `?MeshUniformAux` term
        // resolves by name.
        let _ = world.component_init::<MeshUniformAux>();
        // Per-draw `DrawFx` override (packed RGBA tint/alpha; see
        // `components::draw_fx`). Optional query term — entities without it
        // draw untouched.
        let _ = world.component_init::<DrawFx>();
        let _ = world.component_init::<TerrainSplatMaterial>();
        let multimesh_id = world.component_init::<MultiMesh3D>();
        Self {
            slots: HashMap::new(),
            skinned: HashMap::new(),
            terrain_slots: HashMap::new(),
            multimesh: HashMap::new(),
            q_static: world.query_prepare_detect_changes(
                "WorldTransformComponent, Mesh3D, DrawMaterial, ?MeshUniformAux, ?DrawFx",
            ),
            // The skinned slot's GEOMETRY is `Mesh3D`; `SkinnedMesh3D` is the
            // marker carrying the bone palette handle.
            q_skinned: world.query_prepare_detect_changes(
                "WorldTransformComponent, SkinnedMesh3D, Mesh3D, DrawMaterial, ?MeshUniformAux, ?DrawFx",
            ),
            q_terrain: world.query_prepare_detect_changes(
                "WorldTransformComponent, Mesh3D, TerrainSplatMaterial",
            ),
            // Optional `?SkinnedMesh3D`: the entity carries its bone palette
            // (skinned multimesh — studio models). Optional `?MeshUniformAux`
            // rides every family for the per-draw `material_data.y` override.
            q_multimesh: world.query_prepare_detect_changes(
                "WorldTransformComponent, MultiMesh3D, ?MeshUniformAux, ?SkinnedMesh3D, ?DrawFx",
            ),
            mesh3d_id,
            skinned3d_id,
            multimesh_id,
            mesh_draw_hidden_id: world.component_init::<MeshDrawHidden>(),
            stamp: 0,
            last_clear_epoch: 0,
            material_row_revision: 0,
            missing_shader: HashSet::new(),
        }
    }

    /// World AABB of a mesh entity, cached on the component between transforms
    /// (same logic the per-frame extract used).
    fn entity_world_bounds<T: BakedBounds>(
        &self,
        world: &World,
        meshes: &MeshRegistry,
        ent: EntityId,
        component_id: ComponentId,
        m: &T,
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
            let cpu = meshes.get(m.mesh())?;
            updated = updated.set_local_bounds(cpu.bounds_min, cpu.bounds_max);
        }
        let (local_min, local_max) = m.local_bounds();
        let local = Aabb::from_min_max(
            glam::Vec3::from_array(local_min),
            glam::Vec3::from_array(local_max),
        );
        let baked = local.transformed_trs(wt.position, wt.rotation, wt.scale);
        updated.bake_world(pos, rot, scale, baked.min.to_array(), baked.max.to_array());
        world.set(ent, component_id, updated);
        Some(baked)
    }

    fn resolve_material(
        material_store: &mut MaterialStore,
        material_allocator: &mut MaterialAllocator,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        stats: &mut SceneExtractGpuStats,
        handle: MaterialHandle,
        resolve_ms: &mut f32,
    ) -> (u32, ShaderId) {
        let t0 = std::time::Instant::now();
        let row = material_store.resolve_gpu_tracked(
            handle,
            material_allocator,
            device,
            queue,
            Some(stats),
        );
        *resolve_ms += t0.elapsed().as_secs_f32() * 1000.0;
        let shader_id = material_store.get(handle).map(|e| e.shader).unwrap_or(0);
        (row, shader_id)
    }

    /// The set path's handle on the bookkeeping: the entity's live multimesh
    /// slot and the group-array identity it was built from (`None` when the
    /// entity has no slot yet — its first insert happens in [`Self::sync`]).
    pub(crate) fn multimesh_slot_info(
        &self,
        entity: EntityId,
    ) -> Option<(
        SceneSlot,
        *const deerpunk_engine_common::components::MeshGroup,
        u32,
    )> {
        let synced = self.multimesh.get(&entity)?;
        Some((synced.slot, synced.groups_ptr, synced.groups_count))
    }

    /// Upsert every static / skinned / terrain-splat entity into `frame.scene`
    /// and drop slots whose entity is gone. Counts inserts / updates / removes
    /// into `frame.stats`.
    pub fn sync(&mut self, mut frame: SceneSyncFrame<'_>) {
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
            terrain_families,
        } = &mut frame;
        let _z = deerpunk_engine_renderer::gamelib_profile::zone_scope("extract.scene_sync");
        self.stamp += 1;
        let stamp = self.stamp;
        let mut inserts = 0u32;
        let mut updates = 0u32;
        let mut removes = 0u32;
        let mut resolve_ms = 0.0f32;

        // A cleared scene invalidates every remembered slot id at once; the
        // per-table change flags know nothing about it, so force one full
        // pass to rebuild (and make the stamp touch below not resurrect
        // dead slot ids).
        let clear_epoch = scene.clear_epoch();
        let cleared = clear_epoch != self.last_clear_epoch;
        self.last_clear_epoch = clear_epoch;
        if cleared {
            self.slots.clear();
            self.skinned.clear();
            self.terrain_slots.clear();
            self.multimesh.clear();
        }

        // A slot swap frees its old GPU row, which can immediately be reused
        // by a different material. Don't skip unchanged tables in that frame.
        let rows_changed = self.material_row_revision != material_store.row_revision();
        self.material_row_revision = material_store.row_revision();
        let force_full = cleared || rows_changed;

        // ── Statics ─────────────────────────────────────────────────────────
        if let Some(batches) = world.query_batches(self.q_static) {
            for batch in batches {
                let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                if !force_full && !batch.changed {
                    // Nothing in this table changed since the last sync: the
                    // slots are already what the full path would rebuild.
                    // Only their stamp moves so the removal sweep below
                    // keeps them alive.
                    for &ent in entities {
                        if let Some(synced) = self.slots.get_mut(&ent) {
                            synced.stamp = stamp;
                        }
                    }
                    continue;
                }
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
                // Optional `?MeshUniformAux` term: the column pointer is null
                // for tables without the component.
                let aux_col = batch.columns.get(3).and_then(|&p| {
                    (!p.is_null()).then(|| unsafe {
                        std::slice::from_raw_parts(p as *const MeshUniformAux, batch.count)
                    })
                });
                // Optional `?DrawFx` term (packed RGBA tint/alpha override).
                let fx_col = batch.columns.get(4).and_then(|&p| {
                    (!p.is_null()).then(|| unsafe {
                        std::slice::from_raw_parts(p as *const DrawFx, batch.count)
                    })
                });
                for i in 0..batch.count {
                    let ent = entities[i];
                    // `MultiMesh3D` wins when both geometry components are
                    // present (one slot per entity, like the skinned rule).
                    if world.has(ent, self.multimesh_id) {
                        continue;
                    }
                    let wt = &world_xforms[i];
                    let m = &meshes[i];
                    let dm = &draw_mats[i];

                    // Resolve the material row lazily; the shader decides flags and
                    // whether the slot can exist at all.
                    let (material_row, shader_id) = Self::resolve_material(
                        material_store,
                        material_allocator,
                        device,
                        queue,
                        stats,
                        dm.handle,
                        &mut resolve_ms,
                    );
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
                    let Some(world_bounds) =
                        self.entity_world_bounds(world, registry, ent, self.mesh3d_id, m, wt)
                    else {
                        continue;
                    };
                    let model = glam::Mat4::from_scale_rotation_translation(
                        wt.scale,
                        wt.rotation,
                        wt.position,
                    )
                    .to_cols_array_2d();
                    let uniform_aux =
                        resolve_uniform_aux(aux_col.and_then(|c| c.get(i)).copied(), dm);
                    let draw_fx = fx_col.and_then(|c| c.get(i)).map_or(0, |f| f.packed);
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
                                grid_eligible: aux_col.is_some(),
                                layer_mask: draw_layers,
                                model,
                                bounds: world_bounds,
                                entity_id: ent,
                                flags: if transparent {
                                    SCENE_FLAG_TRANSPARENT
                                } else {
                                    0
                                },
                                family: FAMILY_STATIC,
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
                                        draw_fx,
                                        hidden,
                                    },
                                );
                                inserts += 1;
                                if draw_fx != 0 {
                                    let _ = scene.update_draw_fx(slot, draw_fx);
                                }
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
                                    grid_eligible: aux_col.is_some(),
                                    layer_mask: draw_layers,
                                    model,
                                    bounds: world_bounds,
                                    entity_id: ent,
                                    flags: if transparent {
                                        SCENE_FLAG_TRANSPARENT
                                    } else {
                                        0
                                    },
                                    family: FAMILY_STATIC,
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
                                            draw_fx,
                                            hidden,
                                        },
                                    );
                                    inserts += 1;
                                    if draw_fx != 0 {
                                        let _ = scene.update_draw_fx(slot, draw_fx);
                                    }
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
                            if prev.draw_fx != draw_fx && scene.update_draw_fx(prev.slot, draw_fx) {
                                updates += 1;
                                prev.draw_fx = draw_fx;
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

        // ── Skinned: persistent slots with a palette family each ───────────
        if let Some(batches) = world.query_batches(self.q_skinned) {
            for batch in batches {
                let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                if !force_full && !batch.changed {
                    for &ent in entities {
                        if let Some(synced) = self.skinned.get_mut(&ent) {
                            synced.stamp = stamp;
                        }
                    }
                    continue;
                }
                let world_xforms = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[0] as *const WorldTransformComponent,
                        batch.count,
                    )
                };
                let markers = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[1] as *const SkinnedMesh3D,
                        batch.count,
                    )
                };
                let mesh3ds = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[2]
                            as *const deerpunk_engine_common::components::mesh3d::Mesh3D,
                        batch.count,
                    )
                };
                let draw_mats = unsafe {
                    std::slice::from_raw_parts(batch.columns[3] as *const DrawMaterial, batch.count)
                };
                // Optional `?MeshUniformAux` term: the column pointer is null
                // for tables without the component.
                let aux_col = batch.columns.get(4).and_then(|&p| {
                    (!p.is_null()).then(|| unsafe {
                        std::slice::from_raw_parts(p as *const MeshUniformAux, batch.count)
                    })
                });
                // Optional `?DrawFx` term (packed RGBA tint/alpha override).
                let fx_col = batch.columns.get(5).and_then(|&p| {
                    (!p.is_null()).then(|| unsafe {
                        std::slice::from_raw_parts(p as *const DrawFx, batch.count)
                    })
                });
                for i in 0..batch.count {
                    let ent = entities[i];
                    // An entity carrying `MultiMesh3D` draws through
                    // its multimesh slot only (a `SkinnedMesh3D` marker on
                    // it feeds the palette to the multimesh build — it must
                    // not spawn a second skinned slot).
                    if world.has(ent, self.multimesh_id) {
                        continue;
                    }
                    let wt = &world_xforms[i];
                    let sm = &markers[i];
                    let m3d = &mesh3ds[i];
                    let dm = &draw_mats[i];

                    // No palette allocated yet (or freed): nothing to skin with.
                    if sm.bone_buffer == 0 {
                        continue;
                    }
                    if !m3d.mesh.is_valid() || m3d.layer_mask == 0 {
                        continue;
                    }
                    let (material_row, shader_id) = Self::resolve_material(
                        material_store,
                        material_allocator,
                        device,
                        queue,
                        stats,
                        dm.handle,
                        &mut resolve_ms,
                    );
                    if shader_id == 0 {
                        if self.missing_shader.insert(ent) {
                            log::warn!(
                                "[scene] skinned entity {ent:#x} material {:?}: shader not loaded (shader_id=0) — not added to the scene",
                                dm.handle
                            );
                        }
                        continue;
                    }
                    self.missing_shader.remove(&ent);
                    // Bounds ride the `Mesh3D` geometry (its baked-bounds
                    // cache re-derives world bounds on a transform change —
                    // the same re-bake the old geometry component did).
                    let Some(bounds) =
                        self.entity_world_bounds(world, registry, ent, self.mesh3d_id, m3d, wt)
                    else {
                        continue;
                    };
                    let cur = SkinnedInput {
                        model: glam::Mat4::from_scale_rotation_translation(
                            wt.scale,
                            wt.rotation,
                            wt.position,
                        )
                        .to_cols_array_2d(),
                        bounds,
                        mesh: m3d.mesh,
                        material: dm.handle,
                        material_row,
                        shader_id,
                        layer_mask: m3d.layer_mask,
                        bone_buffer: sm.bone_buffer,
                        uniform_aux: resolve_uniform_aux(
                            aux_col.and_then(|c| c.get(i)).copied(),
                            dm,
                        ),
                        draw_fx: fx_col.and_then(|c| c.get(i)).map_or(0, |f| f.packed),
                        grid_eligible: aux_col.is_some(),
                        hidden: world.has(ent, self.mesh_draw_hidden_id),
                    };
                    let transparent = shaders
                        .get(shader_id)
                        .is_some_and(|def| def.mesh_transparent());

                    // A cleared scene invalidates remembered slots, as for statics.
                    if self
                        .skinned
                        .get(&ent)
                        .is_some_and(|synced| !scene.is_live(synced.slot))
                    {
                        self.skinned.remove(&ent);
                    }

                    let prev_input = self.skinned.get(&ent).map(|s| s.input.clone());
                    match skinned_action(prev_input.as_ref(), &cur) {
                        SkinnedAction::Insert | SkinnedAction::Recreate => {
                            if let Some(prev) = self.skinned.get(&ent) {
                                // Recreate (a stale memory after a scene clear
                                // was already dropped above).
                                scene.remove(prev.slot);
                                removes += 1;
                            }
                            Self::insert_skinned(
                                scene,
                                &mut self.skinned,
                                ent,
                                stamp,
                                &cur,
                                transparent,
                                &mut inserts,
                            );
                            if cur.hidden && scene.set_hidden(self.skinned[&ent].slot, true) {
                                updates += 1;
                            }
                        }
                        SkinnedAction::Update {
                            transform,
                            palette,
                            material,
                            aux,
                            fx,
                            hidden,
                        } => {
                            let slot = self.skinned.get(&ent).unwrap().slot;
                            if transform && scene.update_transform(slot, cur.model, cur.bounds) {
                                updates += 1;
                            }
                            if palette
                                && scene.update_family(slot, FAMILY_SKINNED | cur.bone_buffer)
                            {
                                updates += 1;
                            }
                            if material
                                && scene.update_material(
                                    slot,
                                    cur.material_row,
                                    cur.shader_id,
                                    transparent,
                                )
                            {
                                updates += 1;
                            }
                            if aux && scene.update_aux(slot, cur.uniform_aux) {
                                updates += 1;
                            }
                            if fx && scene.update_draw_fx(slot, cur.draw_fx) {
                                updates += 1;
                            }
                            if let Some(on) = hidden {
                                if scene.set_hidden(slot, on) {
                                    updates += 1;
                                }
                            }
                            let synced = self.skinned.get_mut(&ent).unwrap();
                            synced.stamp = stamp;
                            synced.input = cur;
                        }
                    }
                }
            }
        }

        // ── Terrain splat: one slot per splat mesh, one family per material ──
        if let Some(batches) = world.query_batches(self.q_terrain) {
            for batch in batches {
                let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                if !force_full && !batch.changed {
                    for &ent in entities {
                        if let Some(synced) = self.terrain_slots.get_mut(&ent) {
                            synced.stamp = stamp;
                        }
                    }
                    continue;
                }
                let world_xforms = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[0] as *const WorldTransformComponent,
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
                    // `MultiMesh3D` wins when both geometry components are
                    // present (one slot per entity).
                    if world.has(ent, self.multimesh_id) {
                        continue;
                    }
                    let wt = &world_xforms[i];
                    let m = &meshes[i];
                    let s = &splats[i];
                    if !m.mesh.is_valid() {
                        continue;
                    }
                    let Some(bounds) =
                        self.entity_world_bounds(world, registry, ent, self.mesh3d_id, m, wt)
                    else {
                        continue;
                    };
                    let family = terrain_families.intern(TerrainSplatKey {
                        layers: s.layers,
                        splat_map: s.splat_map,
                    });
                    let model = glam::Mat4::from_scale_rotation_translation(
                        wt.scale,
                        wt.rotation,
                        wt.position,
                    )
                    .to_cols_array_2d();
                    let hidden = world.has(ent, self.mesh_draw_hidden_id);

                    if self
                        .terrain_slots
                        .get(&ent)
                        .is_some_and(|synced| !scene.is_live(synced.slot))
                    {
                        self.terrain_slots.remove(&ent);
                    }

                    match self.terrain_slots.get(&ent).cloned() {
                        None => {
                            let rec = SceneRecord {
                                mesh: m.mesh,
                                shader_id: SHADER_TERRAIN_SPLAT,
                                material_id: 0,
                                uniform_aux: 0,
                                grid_eligible: false,
                                layer_mask: m.layer_mask,
                                model,
                                bounds,
                                entity_id: ent,
                                flags: 0,
                                family,
                                bins: &[],
                            };
                            if let Some(slot) = scene.insert(rec) {
                                self.terrain_slots.insert(
                                    ent,
                                    SyncedTerrain {
                                        slot,
                                        stamp,
                                        model,
                                        bounds,
                                        mesh: m.mesh,
                                        layer_mask: m.layer_mask,
                                        family,
                                        hidden,
                                    },
                                );
                                inserts += 1;
                                if hidden && scene.set_hidden(slot, true) {
                                    updates += 1;
                                }
                            }
                        }
                        Some(mut prev) => {
                            if prev.mesh != m.mesh || prev.layer_mask != m.layer_mask {
                                scene.remove(prev.slot);
                                removes += 1;
                                let rec = SceneRecord {
                                    mesh: m.mesh,
                                    shader_id: SHADER_TERRAIN_SPLAT,
                                    material_id: 0,
                                    uniform_aux: 0,
                                    grid_eligible: false,
                                    layer_mask: m.layer_mask,
                                    model,
                                    bounds,
                                    entity_id: ent,
                                    flags: 0,
                                    family,
                                    bins: &[],
                                };
                                if let Some(slot) = scene.insert(rec) {
                                    self.terrain_slots.insert(
                                        ent,
                                        SyncedTerrain {
                                            slot,
                                            stamp,
                                            model,
                                            bounds,
                                            mesh: m.mesh,
                                            layer_mask: m.layer_mask,
                                            family,
                                            hidden,
                                        },
                                    );
                                    inserts += 1;
                                    if hidden && scene.set_hidden(slot, true) {
                                        updates += 1;
                                    }
                                } else {
                                    self.terrain_slots.remove(&ent);
                                }
                                continue;
                            }
                            prev.stamp = stamp;
                            if prev.model != model || prev.bounds != bounds {
                                if scene.update_transform(prev.slot, model, bounds) {
                                    updates += 1;
                                }
                                prev.model = model;
                                prev.bounds = bounds;
                            }
                            if prev.family != family && scene.update_family(prev.slot, family) {
                                updates += 1;
                                prev.family = family;
                            }
                            if prev.hidden != hidden && scene.set_hidden(prev.slot, hidden) {
                                updates += 1;
                                prev.hidden = hidden;
                            }
                            self.terrain_slots.insert(ent, prev);
                        }
                    }
                }
            }
        }

        // ── Multimesh: ONE slot per `MultiMesh3D` entity, visibility ──
        // ── by group mask (see `GpuScene::insert_multimesh`).            ──
        if let Some(batches) = world.query_batches(self.q_multimesh) {
            for batch in batches {
                let entities = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                if !force_full && !batch.changed {
                    for &ent in entities {
                        if let Some(synced) = self.multimesh.get_mut(&ent) {
                            synced.stamp = stamp;
                        }
                    }
                    continue;
                }
                let world_xforms = unsafe {
                    std::slice::from_raw_parts(
                        batch.columns[0] as *const WorldTransformComponent,
                        batch.count,
                    )
                };
                let renderers = unsafe {
                    std::slice::from_raw_parts(batch.columns[1] as *const MultiMesh3D, batch.count)
                };
                // Optional `?MeshUniformAux` / `?SkinnedMesh3D` terms: the
                // column pointer is null for tables without the component.
                let aux_col = batch.columns.get(2).and_then(|&p| {
                    (!p.is_null()).then(|| unsafe {
                        std::slice::from_raw_parts(p as *const MeshUniformAux, batch.count)
                    })
                });
                let skinned_col = batch.columns.get(3).and_then(|&p| {
                    (!p.is_null()).then(|| unsafe {
                        std::slice::from_raw_parts(
                            p as *const deerpunk_engine_common::components::SkinnedMesh3D,
                            batch.count,
                        )
                    })
                });
                // Optional `?DrawFx` term (packed RGBA tint/alpha override).
                let fx_col = batch.columns.get(4).and_then(|&p| {
                    (!p.is_null()).then(|| unsafe {
                        std::slice::from_raw_parts(p as *const DrawFx, batch.count)
                    })
                });
                for i in 0..batch.count {
                    let ent = entities[i];
                    let wt = &world_xforms[i];
                    let m = &renderers[i];
                    if !m.mesh.is_valid() || m.group_count == 0 {
                        continue;
                    }
                    let model = glam::Mat4::from_scale_rotation_translation(
                        wt.scale,
                        wt.rotation,
                        wt.position,
                    )
                    .to_cols_array_2d();
                    let aux = aux_col.and_then(|c| c.get(i)).map_or(0, |a| a.value);
                    let draw_fx = fx_col.and_then(|c| c.get(i)).map_or(0, |f| f.packed);
                    // A `SkinnedMesh3D` on the entity carries its bone
                    // palette: the multimesh slot draws through the skinned
                    // vertex path (the cull plan keys each draw on its
                    // carrier's family; the mesh pass binds the palette from
                    // it). No palette yet — keep the slot out of the scene
                    // until the animation system allocates one (its
                    // `SkinnedMesh3D` write re-detects this query and the
                    // slot re-inserts skinned). Falling back to the static
                    // family would draw skinned shaders through the
                    // non-skinned pipeline layout — group 0 binding 1 (the
                    // bone palette) is missing there, so the pipeline build
                    // fails and the draw would error every frame.
                    if skinned_col
                        .and_then(|c| c.get(i))
                        .is_some_and(|sm| sm.bone_buffer == 0)
                    {
                        continue;
                    }
                    let family = skinned_col
                        .and_then(|c| c.get(i))
                        .filter(|sm| sm.bone_buffer != 0)
                        .map_or(FAMILY_STATIC, |sm| FAMILY_SKINNED | sm.bone_buffer);
                    let hidden = world.has(ent, self.mesh_draw_hidden_id);

                    if self
                        .multimesh
                        .get(&ent)
                        .is_some_and(|synced| !scene.is_live(synced.slot))
                    {
                        self.multimesh.remove(&ent);
                    }

                    // The group array is caller-owned and immutable while its
                    // `(groups, group_count)` identity holds (the component's
                    // pointer contract): the diff keys on the identity, and
                    // the arrays are only dereferenced on a rebuild. Retired
                    // material rows also invalidate the cached groups. Mask
                    // writes never come through here — the set path applies
                    // them straight into the slot's `scene_masks` range.
                    let rebuild = match self.multimesh.get(&ent) {
                        None => true,
                        Some(synced) => {
                            synced.mesh != m.mesh
                                || synced.layer_mask != m.layer_mask
                                || synced.groups_ptr != m.groups
                                || synced.groups_count != m.group_count
                                || rows_changed
                        }
                    };
                    if !rebuild {
                        let prev = self.multimesh.get_mut(&ent).expect("checked above");
                        prev.stamp = stamp;
                        if prev.model != model {
                            // Group rows and their world bboxes take the new
                            // matrix (bounds re-derived from the groups'
                            // model-space boxes inside the scene).
                            if scene.update_transform(prev.slot, model, Aabb::EMPTY) {
                                updates += 1;
                            }
                            prev.model = model;
                        }
                        if prev.family != family {
                            if scene.update_family(prev.slot, family) {
                                updates += 1;
                            }
                            prev.family = family;
                        }
                        if prev.aux != aux {
                            if scene.update_aux(prev.slot, aux) {
                                updates += 1;
                            }
                            prev.aux = aux;
                        }
                        if prev.draw_fx != draw_fx {
                            if scene.update_draw_fx(prev.slot, draw_fx) {
                                updates += 1;
                            }
                            prev.draw_fx = draw_fx;
                        }
                        if prev.hidden != hidden {
                            if scene.set_hidden(prev.slot, hidden) {
                                updates += 1;
                            }
                            prev.hidden = hidden;
                        }
                        continue;
                    }

                    // Resolve every group's material row and shader. One
                    // group with no shader keeps the whole slot out (the
                    // statics rule — a half-inserted world draws holes).
                    // SAFETY: the group array is alive per the component's
                    // pointer contract (set-time `validate` checked the
                    // counts and the non-null pointer).
                    let raw_groups = unsafe { m.copy_groups() };
                    let mut groups = Vec::with_capacity(raw_groups.len());
                    let mut all_resolved = true;
                    for group in &raw_groups {
                        let (material_row, shader_id) = Self::resolve_material(
                            material_store,
                            material_allocator,
                            device,
                            queue,
                            stats,
                            group.material,
                            &mut resolve_ms,
                        );
                        if shader_id == 0 {
                            if self.missing_shader.insert(ent) {
                                log::warn!(
                                    "[scene] multimesh entity {ent:#x} material {:?}: shader not loaded (shader_id=0) — not added to the scene",
                                    group.material
                                );
                            }
                            all_resolved = false;
                            break;
                        }
                        let transparent = shaders
                            .get(shader_id)
                            .is_some_and(|def| def.mesh_transparent());
                        groups.push(MultimeshGroup {
                            bin: deerpunk_engine_renderer::SceneBin {
                                first_index: group.first_index,
                                index_count: group.index_count,
                                face: 0,
                            },
                            material_row,
                            shader_id,
                            transparent,
                            // The group's MODEL-space bbox: its carrier row
                            // is the per-row cull target (frustum, HiZ,
                            // shadows) — baked to world space by the slot's
                            // matrix, re-derived on every transform update.
                            bounds_min: group.bounds_min,
                            bounds_max: group.bounds_max,
                            // The group's vertex stream offset (mixed-layout
                            // meshes); the per-group stride is the one its
                            // shader's vertex layout declares — not derivable
                            // at build time, so `vertex_stride` stays 0 and
                            // the renderer reads the layout from shader_id.
                            vertex_offset: group.vertex_offset,
                            vertex_stride: 0,
                        });
                    }
                    if !all_resolved {
                        continue;
                    }
                    self.missing_shader.remove(&ent);

                    if let Some(prev) = self.multimesh.remove(&ent) {
                        scene.remove(prev.slot);
                        removes += 1;
                    }
                    let rec = MultimeshRecord {
                        mesh: m.mesh,
                        model,
                        family,
                        aux,
                        grid_eligible: aux_col.is_some(),
                        layer_mask: m.layer_mask,
                        entity_id: ent,
                        groups: &groups,
                        // SAFETY: mask words alive per the component's
                        // pointer contract (inline or caller-owned array).
                        mask_words: unsafe { m.mask_words_slice() },
                    };
                    if let Some(slot) = scene.insert_multimesh(rec) {
                        self.multimesh.insert(
                            ent,
                            SyncedMultimesh {
                                slot,
                                stamp,
                                model,
                                mesh: m.mesh,
                                layer_mask: m.layer_mask,
                                family,
                                aux,
                                draw_fx,
                                groups_ptr: m.groups,
                                groups_count: m.group_count,
                                hidden,
                            },
                        );
                        inserts += 1;
                        if draw_fx != 0 {
                            let _ = scene.update_draw_fx(slot, draw_fx);
                        }
                        if hidden && scene.set_hidden(slot, true) {
                            updates += 1;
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
        let before_skinned = self.skinned.len();
        self.skinned.retain(|_, synced| {
            if synced.stamp == stamp {
                return true;
            }
            scene.remove(synced.slot);
            false
        });
        removes += (before_skinned - self.skinned.len()) as u32;
        let before_terrain = self.terrain_slots.len();
        self.terrain_slots.retain(|_, synced| {
            if synced.stamp == stamp {
                return true;
            }
            scene.remove(synced.slot);
            false
        });
        removes += (before_terrain - self.terrain_slots.len()) as u32;
        let before_multimesh = self.multimesh.len();
        self.multimesh.retain(|_, synced| {
            if synced.stamp == stamp {
                return true;
            }
            scene.remove(synced.slot);
            false
        });
        removes += (before_multimesh - self.multimesh.len()) as u32;

        stats.scene_inserts = inserts;
        stats.scene_updates = updates;
        stats.scene_removes = removes;
        stats.scene_slots = self.slots.len() as u32;
        stats.resolve_ms = resolve_ms;
        // Live skinned / terrain slot counts (`r_loggpu`, facts).
        stats.skinned_draws = self.skinned.len() as u32;
        stats.terrain_draws = self.terrain_slots.len() as u32;
    }

    /// Insert one skinned slot from `cur` and remember it. The caller applies
    /// `hidden` afterwards.
    fn insert_skinned(
        scene: &mut GpuScene,
        slots: &mut HashMap<EntityId, SyncedSkinned>,
        ent: EntityId,
        stamp: u64,
        cur: &SkinnedInput,
        transparent: bool,
        inserts: &mut u32,
    ) {
        let rec = SceneRecord {
            mesh: cur.mesh,
            shader_id: cur.shader_id,
            material_id: cur.material_row,
            uniform_aux: cur.uniform_aux,
            grid_eligible: cur.grid_eligible,
            layer_mask: cur.layer_mask,
            model: cur.model,
            bounds: cur.bounds,
            entity_id: ent,
            flags: SCENE_FLAG_SKINNED
                | if transparent {
                    SCENE_FLAG_TRANSPARENT
                } else {
                    0
                },
            family: FAMILY_SKINNED | cur.bone_buffer,
            bins: &[],
        };
        if let Some(slot) = scene.insert(rec) {
            if cur.draw_fx != 0 {
                let _ = scene.update_draw_fx(slot, cur.draw_fx);
            }
            slots.insert(
                ent,
                SyncedSkinned {
                    slot,
                    stamp,
                    input: cur.clone(),
                },
            );
            *inserts += 1;
        } else {
            slots.remove(&ent);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::resource::mesh_handle::MeshHandle;

    fn input(
        mesh: u32,
        shader: ShaderId,
        layer: u32,
        bone: u32,
        pos: [f32; 3],
        hidden: bool,
    ) -> SkinnedInput {
        SkinnedInput {
            model: glam::Mat4::from_translation(glam::Vec3::from_array(pos)).to_cols_array_2d(),
            bounds: Aabb::from_min_max(glam::Vec3::splat(-1.0), glam::Vec3::splat(1.0)),
            mesh: MeshHandle::from_parts(mesh, 1),
            material: MaterialHandle(1),
            material_row: 3,
            shader_id: shader,
            layer_mask: layer,
            bone_buffer: bone,
            uniform_aux: 0,
            draw_fx: 0,
            grid_eligible: false,
            hidden,
        }
    }

    /// A new skinned entity inserts; the slot carries the palette family.
    #[test]
    fn skinned_diff_inserts() {
        let cur = input(1, 7, 1, 5, [0.0; 3], false);
        assert_eq!(skinned_action(None, &cur), SkinnedAction::Insert);
    }

    /// Only a moved / re-bounded entity updates its transform; a stable frame
    /// is a no-op update.
    #[test]
    fn skinned_diff_updates_the_transform() {
        let prev = input(1, 7, 1, 5, [0.0; 3], false);
        let moved = input(1, 7, 1, 5, [4.0, 0.0, 2.0], false);
        assert_eq!(
            skinned_action(Some(&prev), &moved),
            SkinnedAction::Update {
                transform: true,
                palette: false,
                material: false,
                aux: false,
                fx: false,
                hidden: None,
            }
        );
        assert_eq!(
            skinned_action(Some(&moved), &moved),
            SkinnedAction::Update {
                transform: false,
                palette: false,
                material: false,
                aux: false,
                fx: false,
                hidden: None,
            }
        );
    }

    /// A palette change re-keys the family without recreating the slot; a
    /// material change updates the row in place.
    #[test]
    fn skinned_diff_tracks_palette_and_material_changes() {
        let prev = input(1, 7, 1, 5, [0.0; 3], false);
        let mut palette = prev.clone();
        palette.bone_buffer = 9;
        assert_eq!(
            skinned_action(Some(&prev), &palette),
            SkinnedAction::Update {
                transform: false,
                palette: true,
                material: false,
                aux: false,
                fx: false,
                hidden: None,
            }
        );
        let mut material = prev.clone();
        material.material = MaterialHandle(2);
        assert_eq!(
            skinned_action(Some(&prev), &material),
            SkinnedAction::Update {
                transform: false,
                palette: false,
                material: true,
                aux: false,
                fx: false,
                hidden: None,
            }
        );
    }

    /// Mesh, shader or layer changes recreate the slot; hiding is a flag flip.
    #[test]
    fn skinned_diff_recreates_on_mesh_shader_layer_and_tracks_hidden() {
        let prev = input(1, 7, 1, 5, [0.0; 3], false);
        let mut mesh = prev.clone();
        mesh.mesh = MeshHandle::from_parts(2, 1);
        assert_eq!(skinned_action(Some(&prev), &mesh), SkinnedAction::Recreate);
        let mut shader = prev.clone();
        shader.shader_id = 8;
        assert_eq!(
            skinned_action(Some(&prev), &shader),
            SkinnedAction::Recreate
        );
        let mut layer = prev.clone();
        layer.layer_mask = 2;
        assert_eq!(skinned_action(Some(&prev), &layer), SkinnedAction::Recreate);
        let hidden = input(1, 7, 1, 5, [0.0; 3], true);
        assert_eq!(
            skinned_action(Some(&prev), &hidden),
            SkinnedAction::Update {
                transform: false,
                palette: false,
                material: false,
                aux: false,
                fx: false,
                hidden: Some(true),
            }
        );
    }

    /// `MeshUniformAux` overrides the material's `material_data.y`; without
    /// the component the reveal/crack value passes through.
    #[test]
    fn uniform_aux_prefers_the_entity_override() {
        let dm = DrawMaterial::default();
        assert_eq!(resolve_uniform_aux(None, &dm), 0);
        let mut cracked = dm;
        cracked.set_crack_stage(4);
        assert_eq!(resolve_uniform_aux(None, &cracked), 4);
        assert_eq!(
            resolve_uniform_aux(Some(MeshUniformAux { value: 0x1234_5678 }), &cracked),
            0x1234_5678
        );
    }

    /// An aux change updates the skinned slot in place, like material changes.
    #[test]
    fn skinned_diff_tracks_aux_changes() {
        let prev = input(1, 7, 1, 5, [0.0; 3], false);
        let mut aux = prev.clone();
        aux.uniform_aux = 0x00ff_00ff;
        assert_eq!(
            skinned_action(Some(&prev), &aux),
            SkinnedAction::Update {
                transform: false,
                palette: false,
                material: false,
                aux: true,
                fx: false,
                hidden: None,
            }
        );
    }

    /// A `DrawFx` change (tint/alpha override) updates the skinned slot in
    /// place; `0` ↔ packed-word flips are ordinary value changes.
    #[test]
    fn skinned_diff_tracks_draw_fx_changes() {
        let prev = input(1, 7, 1, 5, [0.0; 3], false);
        let mut fx = prev.clone();
        fx.draw_fx = DrawFx::pack([0, 0, 0, 0]).packed; // present, fully invisible
        assert_eq!(
            skinned_action(Some(&prev), &fx),
            SkinnedAction::Update {
                transform: false,
                palette: false,
                material: false,
                aux: false,
                fx: true,
                hidden: None,
            }
        );
        let cleared = prev.clone();
        assert_eq!(
            skinned_action(Some(&fx), &cleared),
            SkinnedAction::Update {
                transform: false,
                palette: false,
                material: false,
                aux: false,
                fx: true,
                hidden: None,
            }
        );
    }
}
