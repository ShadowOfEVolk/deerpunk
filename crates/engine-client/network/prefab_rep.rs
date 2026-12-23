//! Client entity streaming: `stream.in` / `stream.out` / batched `stream.update`.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use deerpunk_engine_common::components::NetworkEntity;
use deerpunk_engine_common::layout_meta::FieldFlags;
use deerpunk_engine_common::material::{DrawMaterial, MaterialHandle};
use deerpunk_engine_common::network::field_apply::apply_field_ex;
use deerpunk_engine_common::network::field_path::{FieldValue, NetFieldId};
use deerpunk_engine_common::network::protocol::SVC;
use deerpunk_engine_common::network::{
    NetDeltaRpc, NetDestroyRpc, PrefabDefRpc, PrefabNetRegistry, ReceiveTable, SpawnPrefabRpc,
    StreamInRpc, StreamOutRpc, StreamUpdateBatchRpc,
};
use deerpunk_engine_common::property::{PropertyId, PropertyRegistry};
use deerpunk_engine_common::resource::{MeshRegistry, ResourceManager};
use deerpunk_engine_common::scene::spawn_prefab_filtered_with_component_overrides_cached;
use deerpunk_engine_common::scene::{EntityDef, PrefabManager};
use deerpunk_engine_common::string_pool::StringPool;
use deerpunk_engine_common::world::{EntityId, World};

use crate::client_engine::ClientEngine;
use crate::draw_material_resolve::resolve_draw_material_uri;

/// Server-authoritative sim; client replica uses [`LayoutMetaRegistry::client_receives_prefab_component`].
fn client_prefab_component_allowed(world: &World, name: &str) -> bool {
    world
        .layout_registry()
        .client_receives_prefab_component(name)
}

// The local prefab loader is deliberately strict. Prune only unknown paths
// in server-supplied definitions, once at join, not on every AOI re-entry.
fn retain_local_paths(def: &mut EntityDef) {
    let Some(net) = def.components.get_mut("NetworkEntity") else {
        return;
    };
    let reg = PropertyRegistry::global()
        .lock()
        .expect("property registry");
    for channel in ["hot", "cold"] {
        if let Some(paths) = net.get_mut(channel).and_then(|v| v.as_array_mut()) {
            paths.retain(|v| {
                v.as_str()
                    .is_none_or(|path| reg.resolve_path(path).is_some())
            });
        }
    }
}

/// Fields the interpolation sampler knows how to apply. `INTERPOLATE`-marked
/// fields outside this set keep the direct-apply path until the sampler
/// learns to write them.
pub const INTERP_SUPPORTED_FIELDS: &[PropertyId] = &[
    PropertyId::TRANSFORM_POSITION,
    PropertyId::TRANSFORM_ROTATION,
];

/// `Some((field, value))` when a net field should be captured for snapshot
/// interpolation: sampler-supported, `INTERPOLATE`-marked, lerp-able wire value.
fn interp_capture(
    path: PropertyId,
    value: &FieldValue,
) -> Option<(PropertyId, crate::network::interp::InterpVal)> {
    if !INTERP_SUPPORTED_FIELDS.contains(&path) {
        return None;
    }
    let marked = {
        let reg = PropertyRegistry::global().lock().ok();
        reg.as_deref()
            .and_then(|r| r.get(path))
            .is_some_and(|d| d.flags.contains(FieldFlags::INTERPOLATE))
    };
    if !marked {
        return None;
    }
    use crate::network::interp::InterpVal;
    let val = match value {
        FieldValue::Vec3(v) => InterpVal::V3(*v),
        FieldValue::Quat(q) => InterpVal::Q(*q),
        _ => return None,
    };
    Some((path, val))
}

pub struct ClientPrefabReplication {
    network_prefabs: PrefabManager,
    prefab_ids: PrefabNetRegistry,
    fields: Option<ReceiveTable>,
    /// net_id → (client entity, stream generation)
    map: HashMap<u16, (EntityId, u8)>,
    static_entities: Vec<EntityId>,
    view_net_id: Option<u16>,
}

impl Default for ClientPrefabReplication {
    fn default() -> Self {
        Self::with_strings(Arc::default())
    }
}

impl ClientPrefabReplication {
    pub fn new() -> Self {
        Self::default()
    }

    pub(crate) fn with_strings(strings: Arc<StringPool>) -> Self {
        Self {
            network_prefabs: PrefabManager::with_strings(Arc::clone(&strings)),
            prefab_ids: PrefabNetRegistry::with_strings(strings),
            fields: None,
            map: HashMap::new(),
            static_entities: Vec::new(),
            view_net_id: None,
        }
    }

    pub fn reset_stream_state(&mut self) {
        self.map.clear();
        self.static_entities.clear();
        self.view_net_id = None;
        self.network_prefabs.clear_cache();
        self.prefab_ids.clear();
        self.fields = None;
    }

    pub fn has_field_table(&self) -> bool {
        self.fields.is_some()
    }

    pub fn replicated_entities(&self) -> Vec<EntityId> {
        let mut entities: Vec<EntityId> = self.map.values().map(|(e, _)| *e).collect();
        for &e in &self.static_entities {
            if !entities.contains(&e) {
                entities.push(e);
            }
        }
        entities
    }

    /// Re-resolve `Mesh3D` / `DrawMaterial` URIs (e.g. after the client session is ready).
    pub fn refresh_mesh_uri_overrides(
        &self,
        client: &mut ClientEngine,
        meshes: &mut MeshRegistry,
        gamedir: &Path,
        resources: &ResourceManager,
    ) {
        for entity in self.replicated_entities() {
            let _ = deerpunk_engine_common::scene::resolve_mesh3d_uri(
                &client.world,
                meshes,
                gamedir,
                resources,
                entity,
            );
            let _ = resolve_draw_material_uri(client, resources, entity, false);
            client.mesh_adopt_entity(meshes, entity);
        }
    }

    pub fn client_of_net(&self, net_id: u16) -> Option<EntityId> {
        self.map.get(&net_id).map(|(e, _)| *e)
    }

    pub fn view_net_id(&self) -> Option<u16> {
        self.view_net_id
    }

    pub fn view_entity(&self) -> Option<EntityId> {
        self.view_net_id.and_then(|id| self.client_of_net(id))
    }

    pub fn set_view_net_id(&mut self, net_id: u16) {
        self.view_net_id = if net_id == 0 { None } else { Some(net_id) };
        log::info!("[stream] SetView net_id={net_id}");
    }

    pub fn track_static_entity(&mut self, entity: EntityId) {
        self.static_entities.push(entity);
    }

    pub fn apply_packet(
        &mut self,
        client: &mut ClientEngine,
        meshes: &mut MeshRegistry,
        gamedir: &Path,
        resources: &ResourceManager,
        packet: &[u8],
    ) -> bool {
        let Some((&cmd, payload)) = packet.split_first() else {
            return false;
        };
        if cmd == SVC::FieldTable as u8 {
            self.fields = ReceiveTable::decode(payload);
            if self.fields.is_none() {
                log::error!("[stream] invalid field dictionary");
            }
            true
        } else if cmd == SVC::StreamIn as u8 {
            let Some(table) = &self.fields else {
                return false;
            };
            match StreamInRpc::decode(payload, table) {
                Some(rpc) => {
                    if let Err(e) = self.apply_stream_in(client, meshes, gamedir, resources, rpc) {
                        log::error!("[stream] in: {e}");
                    }
                    true
                }
                None => {
                    log::warn!("[stream] bad stream.in");
                    true
                }
            }
        } else if cmd == SVC::SpawnPrefab as u8 {
            match SpawnPrefabRpc::decode(payload) {
                Some(rpc) => {
                    log::warn!("[stream] legacy SpawnPrefab ignored (use StreamIn)");
                    let _ = rpc;
                    true
                }
                None => {
                    log::warn!("[stream] bad SpawnPrefab");
                    true
                }
            }
        } else if cmd == SVC::StreamOut as u8 {
            match StreamOutRpc::decode(payload) {
                Some(rpc) => {
                    self.apply_stream_out(client, meshes, rpc.net_id);
                    true
                }
                None => {
                    log::warn!("[stream] bad stream.out");
                    true
                }
            }
        } else if cmd == SVC::StreamUpdate as u8 {
            let Some(table) = &self.fields else {
                return false;
            };
            match StreamUpdateBatchRpc::decode(payload, table) {
                Some(batch) => {
                    self.apply_stream_update_batch(client, meshes, gamedir, resources, batch);
                    true
                }
                None => {
                    log::warn!("[stream] bad stream.update");
                    true
                }
            }
        } else if cmd == SVC::NetDelta as u8 {
            match NetDeltaRpc::decode(payload) {
                Some(rpc) => {
                    self.apply_entity_update(
                        client,
                        meshes,
                        gamedir,
                        resources,
                        rpc.net_id,
                        &rpc.fields,
                    );
                    true
                }
                None => {
                    log::warn!("[stream] bad NetDelta");
                    true
                }
            }
        } else if cmd == SVC::NetDestroy as u8 {
            match NetDestroyRpc::decode(payload) {
                Some(rpc) => {
                    self.apply_stream_out(client, meshes, rpc.net_id);
                    true
                }
                None => {
                    log::warn!("[stream] bad NetDestroy");
                    true
                }
            }
        } else if cmd == SVC::PrefabDef as u8 {
            match PrefabDefRpc::decode(payload) {
                Some(rpc) => {
                    if let Err(e) = self.cache_prefab_definition(rpc) {
                        log::warn!("[stream] PrefabDef: {e}");
                    }
                    true
                }
                None => {
                    log::warn!("[stream] bad PrefabDef");
                    true
                }
            }
        } else {
            false
        }
    }

    fn cache_prefab_definition(&mut self, mut rpc: PrefabDefRpc<'_>) -> Result<(), String> {
        retain_local_paths(&mut rpc.def);
        let name_id = self.prefab_ids.register(rpc.prefab_id, rpc.name)?;
        self.network_prefabs.insert_cached(name_id, rpc.def);
        log::debug!("[stream] PrefabDef id={} '{}'", rpc.prefab_id.0, rpc.name);
        Ok(())
    }

    fn apply_stream_in(
        &mut self,
        client: &mut ClientEngine,
        meshes: &mut MeshRegistry,
        gamedir: &Path,
        resources: &ResourceManager,
        rpc: StreamInRpc,
    ) -> Result<(), String> {
        if rpc.net_id != 0
            && self
                .map
                .get(&rpc.net_id)
                .is_some_and(|(_, generation)| *generation == rpc.generation)
        {
            return Ok(());
        }
        let name_id = self
            .prefab_ids
            .classname_id(rpc.prefab_id)
            .ok_or_else(|| format!("unknown prefab_id {}", rpc.prefab_id.0))?;
        let prefab = self
            .prefab_ids
            .strings()
            .resolve(name_id)
            .ok_or_else(|| format!("unknown classname for prefab_id {}", rpc.prefab_id.0))?;
        let def = self
            .network_prefabs
            .get_cached_by_id(name_id)
            .ok_or_else(|| format!("missing definition for prefab '{prefab}'"))?;
        if rpc.net_id != 0 {
            if let Some((old, _)) = self.map.get(&rpc.net_id) {
                Self::destroy_client_entity(client, meshes, *old);
            }
        }

        let entity = spawn_prefab_filtered_with_component_overrides_cached(
            &client.world,
            meshes,
            gamedir,
            resources,
            &prefab,
            |name| client_prefab_component_allowed(&client.world, name),
            &HashMap::new(),
            def,
        )
        .map_err(|e| e.message)?;

        if rpc.net_id != 0 {
            let ne_id = client.world.component_init::<NetworkEntity>();
            if client.world.has(entity, ne_id) {
                let ptr = client.world.get_raw(entity, ne_id) as *mut NetworkEntity;
                if !ptr.is_null() {
                    unsafe {
                        (*ptr).net_id = rpc.net_id;
                    }
                }
            }
            self.map.insert(rpc.net_id, (entity, rpc.generation));
        } else {
            self.static_entities.push(entity);
        }

        // Replicated fields may target components the prefab def does not list
        // as sections (server-authored state, e.g. a hot `StudioAnim` on a
        // prop): the spawn above instantiates only `def.components`, so a
        // field write would otherwise find no storage and drop silently.
        // Materialize every client-allowed component named by the entity's own
        // NetworkEntity hot/cold paths (zero-initialized; the field values
        // applied below carry the current state).
        {
            let ne_id = client.world.component_init::<NetworkEntity>();
            let ptr = client.world.get_raw(entity, ne_id) as *const NetworkEntity;
            if !ptr.is_null() {
                // SAFETY: `get_raw` returned non-null for this live entity, and
                // the pointer targets the registered `NetworkEntity` layout.
                for key in unsafe { &*ptr }.client_component_keys() {
                    if !client_prefab_component_allowed(&client.world, &key) {
                        continue;
                    }
                    let Some(cid) = client.world.component_lookup(&key) else {
                        continue;
                    };
                    if !client.world.has(entity, cid) {
                        client.world.add_component(entity, cid);
                    }
                }
            }
        }

        self.apply_net_fields(client, meshes, gamedir, resources, entity, &rpc.cold, true);
        self.apply_net_fields(client, meshes, gamedir, resources, entity, &rpc.hot, true);
        let _ = resolve_draw_material_uri(client, resources, entity, false);
        client.mesh_adopt_entity(meshes, entity);
        log::debug!(
            "[stream] in prefab='{}' id={} net_id={} gen={} ent={:#x} cold={} hot={}",
            prefab,
            rpc.prefab_id.0,
            rpc.net_id,
            rpc.generation,
            entity,
            rpc.cold.len(),
            rpc.hot.len()
        );
        Ok(())
    }

    fn destroy_client_entity(
        client: &mut ClientEngine,
        meshes: &mut MeshRegistry,
        entity: EntityId,
    ) {
        client.mesh_release_entity(meshes, entity);
        client.drop_heap_mesh_components(meshes, entity);
        client.release_resolved_draw_material_tree(entity);
        client.world.destroy(entity);
    }

    fn apply_stream_out(
        &mut self,
        client: &mut ClientEngine,
        meshes: &mut MeshRegistry,
        net_id: u16,
    ) {
        if let Some((entity, _)) = self.map.remove(&net_id) {
            Self::destroy_client_entity(client, meshes, entity);
            log::debug!("[stream] out net_id={}", net_id);
        }
    }

    fn apply_stream_update_batch(
        &mut self,
        client: &mut ClientEngine,
        meshes: &mut MeshRegistry,
        gamedir: &Path,
        resources: &ResourceManager,
        batch: StreamUpdateBatchRpc,
    ) {
        for u in batch.updates {
            self.apply_entity_update(client, meshes, gamedir, resources, u.net_id, &u.fields);
        }
    }

    fn apply_entity_update(
        &mut self,
        client: &mut ClientEngine,
        meshes: &mut MeshRegistry,
        gamedir: &Path,
        resources: &ResourceManager,
        net_id: u16,
        fields: &[(NetFieldId, FieldValue)],
    ) {
        let Some(&(entity, _)) = self.map.get(&net_id) else {
            log::warn!("[stream] update unknown net_id={}", net_id);
            return;
        };
        self.apply_hot_fields(client, meshes, gamedir, resources, entity, fields);
    }

    fn apply_net_fields(
        &self,
        client: &mut ClientEngine,
        meshes: &mut MeshRegistry,
        gamedir: &Path,
        resources: &ResourceManager,
        entity: EntityId,
        fields: &[(NetFieldId, FieldValue)],
        stream_in: bool,
    ) {
        use glam::Vec3;
        let world = &client.world;
        // The local pawn keeps prediction: its pose must apply in place
        // (no interpolation lag on the view entity).
        let is_view = Some(entity) == self.view_entity();
        // Prediction owns the pawn's pose only while `cl_predict` is on;
        // with prediction off the pawn position interpolates like any
        // entity (smooth server-follow). View rotation is never
        // interpolated — view angles are client-owned (instant mlook).
        let prediction_owns = is_view && client.local_sim.should_skip_transform_pos(entity);
        let mut material_changed = false;
        for (path, value) in fields {
            if matches!(value, FieldValue::PrefabDefault) {
                continue;
            }
            if client.local_sim.should_skip_transform_pos(entity)
                && *path == NetFieldId::TRANSFORM_POSITION
            {
                if let FieldValue::Vec3(v) = value {
                    client.local_sim.set_server_feet(Vec3::from_array(*v));
                }
                continue;
            }
            if let Some((field, val)) = interp_capture(*path, value).filter(|_| {
                !is_view || (!prediction_owns && *path != NetFieldId::TRANSFORM_ROTATION)
            }) {
                if let Some(slot) = crate::network::interp::component_mut(world, entity) {
                    if stream_in {
                        slot.seed(field, val);
                        // Fall through: the first pose is written directly so
                        // the entity never lerps from identity.
                    } else {
                        slot.push(field, val);
                        // The sampling system owns the component after net apply.
                        continue;
                    }
                }
            }
            if *path == PropertyId::DRAW_MATERIAL_URI {
                if let FieldValue::Str(uri) = value {
                    if !uri.is_empty() {
                        let id = world.component_init::<DrawMaterial>();
                        let mut dm = world.get::<DrawMaterial>(entity, id).unwrap_or_default();
                        if dm.uri_str() != uri.as_str() {
                            dm.set_uri(uri);
                            dm.asset_id = 0;
                            dm.handle = MaterialHandle::NONE;
                            world.set(entity, id, dm);
                            material_changed = true;
                        }
                    }
                    continue;
                }
            }
            apply_field_ex(
                world,
                Some(meshes),
                Some(gamedir),
                Some(resources),
                entity,
                *path,
                value,
            );
        }
        if material_changed {
            let _ = resolve_draw_material_uri(client, resources, entity, false);
        }
    }

    fn apply_hot_fields(
        &self,
        client: &mut ClientEngine,
        meshes: &mut MeshRegistry,
        gamedir: &Path,
        resources: &ResourceManager,
        entity: EntityId,
        fields: &[(NetFieldId, FieldValue)],
    ) {
        self.apply_net_fields(client, meshes, gamedir, resources, entity, fields, false);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::world::World;

    #[test]
    fn rejected_prefab_definitions_do_not_poison_the_cache_or_pool() {
        let strings = Arc::new(StringPool::default());
        let mut rep = ClientPrefabReplication::with_strings(Arc::clone(&strings));
        fn rpc<'a>(id: u16, name: &'a str, def: &str) -> PrefabDefRpc<'a> {
            PrefabDefRpc {
                prefab_id: deerpunk_engine_common::network::PrefabNetId(id),
                name,
                def: serde_json::from_str(def).unwrap(),
            }
        }
        const DOOR_DEF: &str = r#"{"components":{"NetworkEntity":{"interpolate":false}}}"#;
        rep.cache_prefab_definition(rpc(1, "door.prefab", DOOR_DEF))
            .unwrap();
        let name = strings.find("door").unwrap();

        assert!(rep
            .cache_prefab_definition(rpc(2, "door.jsonc", "{}"))
            .is_err());
        assert!(rep
            .cache_prefab_definition(rpc(1, "impostor", "{}"))
            .is_err());
        assert!(rep
            .cache_prefab_definition(rpc(0, "unassigned", "{}"))
            .is_err());
        assert!(strings.find("impostor").is_none());
        assert!(strings.find("unassigned").is_none());
        assert!(rep
            .network_prefabs
            .get_cached_by_id(name)
            .unwrap()
            .interp_opt_out());

        rep.reset_stream_state();
        assert!(rep.prefab_ids.id_of("door").is_none());
        assert!(rep.network_prefabs.get_cached_by_id(name).is_none());
        assert_eq!(strings.find("door"), Some(name));
    }

    #[test]
    fn new_network_paths_do_not_abort_replica_spawn() {
        let mut def: EntityDef = serde_json::from_str(
            r#"{"components":{"NetworkEntity":{
                "hot":["NewComponent.foo","TransformComponent.position"],
                "cold":["CharacterController","NewComponent.bar"],"interpolate":false
            }}}"#,
        )
        .unwrap();
        retain_local_paths(&mut def);
        let net = &def.components["NetworkEntity"];
        assert_eq!(net["hot"][0], "TransformComponent.position");
        assert_eq!(net["cold"][0], "CharacterController");
        assert_eq!(net["cold"].as_array().unwrap().len(), 1);
        assert!(def.interp_opt_out());
    }

    #[test]
    fn interp_opt_out_replica_skips_component_mut() {
        let mut world = World::new();
        let ne_id = world.component_init::<NetworkEntity>();
        let ent = world.spawn();
        world.set(ent, ne_id, NetworkEntity::default());
        assert!(
            crate::network::interp::component_mut(&world, ent).is_some(),
            "default = interpolated (capture allowed)"
        );
        let ptr = world.get_raw(ent, ne_id) as *mut NetworkEntity;
        assert!(!ptr.is_null());
        unsafe { (*ptr).set_interp_opt_out(true) };
        assert!(
            crate::network::interp::component_mut(&world, ent).is_none(),
            "interpolate:false replica = direct apply"
        );
        let bare = world.spawn();
        assert!(crate::network::interp::component_mut(&world, bare).is_none());
    }

    /// Server-authored prefab body survives the wire (EntityDef serde) and the
    /// `interpolate` key parses into the opt-out.
    #[test]
    fn prefab_def_json_preserves_interpolate_opt_out() {
        let off: EntityDef =
            serde_json::from_str(r#"{"components":{"NetworkEntity":{"hot":["TRANSFORM_POSITION"],"interpolate":false}}}"#).unwrap();
        assert!(off.interp_opt_out());
        let on: EntityDef =
            serde_json::from_str(r#"{"components":{"NetworkEntity":{"interpolate":true}}}"#)
                .unwrap();
        assert!(!on.interp_opt_out());
        let default: EntityDef = serde_json::from_str(
            r#"{"components":{"NetworkEntity":{"hot":["TRANSFORM_POSITION"]}}}"#,
        )
        .unwrap();
        assert!(!default.interp_opt_out(), "missing key = interpolated");
        let none: EntityDef = serde_json::from_str(r#"{"components":{}}"#).unwrap();
        assert!(!none.interp_opt_out());
    }
}
