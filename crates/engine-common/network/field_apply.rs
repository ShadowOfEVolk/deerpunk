//! Read/write replicated fields via [`PropertyRegistry`] + DPK1 layout metadata.

use std::path::Path;

use std::mem::offset_of;

use glam::{Quat, Vec3};

use std::collections::HashSet;

use crate::components::{Mesh3D, NetworkEntity, TransformComponent};
use crate::layout_meta::WireKind;
use crate::material::DrawMaterial;
use crate::network::field_path::{FieldValue, PropertyId};
use crate::property::{PropertyRegistry, PropertyStorage};
use crate::resource::{MeshRegistry, ResourceManager};
use crate::world::{EntityId, World};

pub fn read_field(world: &World, entity: EntityId, field: PropertyId) -> Option<FieldValue> {
    let reg = PropertyRegistry::global()
        .lock()
        .expect("net field registry lock poisoned");
    let desc = reg.get(field)?;
    match &desc.storage {
        PropertyStorage::WholeComponent { .. } => Some(FieldValue::PrefabDefault),
        PropertyStorage::Mesh3dUri => read_mesh3d_uri(world, entity)
            .map(FieldValue::Str)
            .or(Some(FieldValue::PrefabDefault)),
        PropertyStorage::DrawMaterialUri => read_draw_material_uri(world, entity)
            .map(FieldValue::Str)
            .or(Some(FieldValue::PrefabDefault)),
        PropertyStorage::Memory {
            offset,
            size,
            wire,
            component,
            ..
        } => {
            let cid = world.component_lookup(component)?;
            read_memory_field(world, entity, cid, *offset, *size, *wire)
        }
    }
}

/// Build `StreamIn` cold/hot lists: prefab `NetworkEntity` paths plus transform baseline on **cold**
/// when not listed in `hot` (map-placed pose for `env_sprite`, doors, etc.).
pub fn stream_in_field_snapshot(
    world: &World,
    entity: EntityId,
    net: &NetworkEntity,
) -> (Vec<(PropertyId, FieldValue)>, Vec<(PropertyId, FieldValue)>) {
    let hot_paths: HashSet<u32> = net.hot_paths().map(|p| p.as_u32()).collect();

    let mut cold: Vec<(PropertyId, FieldValue)> = net
        .cold_paths()
        // PrefabDefault has no bytes. Emitting it for a missing scalar would
        // consume the next property's ID as that scalar and corrupt the packet.
        .filter_map(|p| read_field(world, entity, p).map(|v| (p, v)))
        .collect();
    let mut cold_paths: HashSet<u32> = cold.iter().map(|(p, _)| p.as_u32()).collect();

    for path in [
        PropertyId::TRANSFORM_POSITION,
        PropertyId::TRANSFORM_ROTATION,
        PropertyId::TRANSFORM_SCALE,
    ] {
        let id = path.as_u32();
        if hot_paths.contains(&id) || cold_paths.contains(&id) {
            continue;
        }
        if let Some(val) = read_field(world, entity, path) {
            cold.push((path, val));
            cold_paths.insert(id);
        }
    }

    for path in [PropertyId::MESH3D_MESH, PropertyId::DRAW_MATERIAL_URI] {
        let id = path.as_u32();
        if hot_paths.contains(&id) || cold_paths.contains(&id) {
            continue;
        }
        if let Some(val) = read_field(world, entity, path) {
            if !matches!(val, FieldValue::PrefabDefault) {
                cold.push((path, val));
                cold_paths.insert(id);
            }
        }
    }

    let hot: Vec<(PropertyId, FieldValue)> = net
        .hot_paths()
        .filter_map(|p| read_field(world, entity, p).map(|v| (p, v)))
        .collect();

    (cold, hot)
}

pub fn apply_field(world: &World, entity: EntityId, field: PropertyId, value: &FieldValue) {
    let _ = apply_field_ex(world, None, None, None, entity, field, value);
}

pub fn apply_field_ex(
    world: &World,
    meshes: Option<&mut MeshRegistry>,
    gamedir: Option<&Path>,
    resources: Option<&ResourceManager>,
    entity: EntityId,
    field: PropertyId,
    value: &FieldValue,
) -> bool {
    let reg = PropertyRegistry::global()
        .lock()
        .expect("net field registry lock poisoned");
    let Some(desc) = reg.get(field) else {
        return false;
    };
    match (&desc.storage, value) {
        (PropertyStorage::WholeComponent { .. }, FieldValue::PrefabDefault) => true,
        (PropertyStorage::Mesh3dUri, FieldValue::PrefabDefault) => true,
        (PropertyStorage::DrawMaterialUri, FieldValue::PrefabDefault) => true,
        (PropertyStorage::Mesh3dUri, FieldValue::Str(uri)) => {
            if uri.is_empty() {
                return true;
            }
            crate::scene::set_mesh3d_uri(world, entity, uri);
            if let (Some(gd), Some(res), Some(meshes)) = (gamedir, resources, meshes) {
                match crate::scene::resolve_mesh3d_uri(world, meshes, gd, res, entity) {
                    Ok(()) => log::debug!("[net] Mesh3D resolved ent={entity:#x} '{uri}'"),
                    Err(e) => log::warn!("[net] Mesh3D '{uri}' ent={entity:#x}: {e}"),
                }
            }
            true
        }
        (PropertyStorage::DrawMaterialUri, FieldValue::Str(uri)) => {
            if uri.is_empty() {
                return true;
            }
            crate::scene::set_draw_material_uri(world, entity, uri);
            true
        }
        (
            PropertyStorage::Memory {
                component,
                offset,
                size,
                wire,
                ..
            },
            value,
        ) => {
            let Some(cid) = world.component_lookup(component) else {
                log::warn!("[net] apply_field: unknown component \"{component}\" on this world");
                return false;
            };
            apply_memory_field(world, entity, cid, *offset, *size, *wire, value)
        }
        _ => {
            log::warn!("[net] apply_field mismatch field={field:?} value={value:?}");
            false
        }
    }
}

fn read_memory_field(
    world: &World,
    entity: EntityId,
    component_id: crate::world::ComponentId,
    offset: u32,
    size: u32,
    wire: WireKind,
) -> Option<FieldValue> {
    if !world.has(entity, component_id) {
        return None;
    }
    let base = world.get_raw(entity, component_id);
    if base.is_null() {
        return None;
    }
    let p = unsafe { base.add(offset as usize) };
    match wire {
        // Scalar floats use the same bit-preserving lane as property writes.
        WireKind::F32 | WireKind::U32 => Some(FieldValue::U32(unsafe { *(p as *const u32) })),
        WireKind::U16 => Some(FieldValue::U32(unsafe { *(p as *const u16) as u32 })),
        WireKind::U8 | WireKind::Bool => Some(FieldValue::U32(unsafe { *p.cast::<u8>() as u32 })),
        WireKind::Vec3 => {
            let x = unsafe { *(p as *const f32) };
            let y = unsafe { *(p.add(4) as *const f32) };
            let z = unsafe { *(p.add(8) as *const f32) };
            Some(FieldValue::Vec3([x, y, z]))
        }
        WireKind::Quat => {
            let mut arr = [0.0f32; 4];
            for i in 0..4 {
                arr[i] = unsafe { *(p.add(i * 4) as *const f32) };
            }
            Some(FieldValue::Quat(arr))
        }
        WireKind::Bytes => {
            let n = (size as usize).min(255);
            Some(FieldValue::Bytes(unsafe {
                std::slice::from_raw_parts(p as *const u8, n).to_vec()
            }))
        }
        _ => None,
    }
}

pub fn apply_memory_at(
    world: &World,
    entity: EntityId,
    component_id: crate::world::ComponentId,
    offset: u32,
    size: u32,
    wire: WireKind,
    value: &FieldValue,
) -> bool {
    apply_memory_field(world, entity, component_id, offset, size, wire, value)
}

fn apply_memory_field(
    world: &World,
    entity: EntityId,
    component_id: crate::world::ComponentId,
    offset: u32,
    size: u32,
    wire: WireKind,
    value: &FieldValue,
) -> bool {
    match wire {
        WireKind::Vec3 => {
            let FieldValue::Vec3(v) = value else {
                return false;
            };
            if component_id == world.component_init::<TransformComponent>() {
                with_transform_mut(world, entity, |t| {
                    if offset == offset_of!(TransformComponent, position) as u32 {
                        t.position = Vec3::from_array(*v);
                    } else if offset == offset_of!(TransformComponent, scale) as u32 {
                        t.scale = Vec3::from_array(*v);
                    }
                });
                return true;
            }
            // Missing component reports false like the other POD writers —
            // the caller decides whether that is fatal.
            write_pod_vector(world, entity, component_id, offset, v)
        }
        WireKind::Quat => {
            let FieldValue::Quat(v) = value else {
                return false;
            };
            if component_id == world.component_init::<TransformComponent>() {
                if offset != offset_of!(TransformComponent, rotation) as u32 {
                    return false;
                }
                with_transform_mut(world, entity, |t| {
                    t.rotation = Quat::from_array(*v);
                });
                return true;
            }
            size == 16 && write_pod_vector(world, entity, component_id, offset, v)
        }
        WireKind::F32 | WireKind::U32 => {
            let FieldValue::U32(v) = value else {
                return false;
            };
            write_pod_u32(world, entity, component_id, offset, *v)
        }
        WireKind::U16 => {
            let FieldValue::U32(v) = value else {
                return false;
            };
            write_pod_u16(world, entity, component_id, offset, *v as u16)
        }
        WireKind::Bool => {
            let FieldValue::U32(v @ 0..=1) = value else {
                return false;
            };
            write_pod_u8(world, entity, component_id, offset, *v as u8)
        }
        WireKind::U8 => {
            let FieldValue::U32(v) = value else {
                return false;
            };
            write_pod_u8(world, entity, component_id, offset, *v as u8)
        }
        WireKind::Bytes => {
            let FieldValue::Bytes(b) = value else {
                return false;
            };
            write_bytes(world, entity, component_id, offset, size, b)
        }
        _ => false,
    }
}

/// Copy `bytes` into the field's inline span (`size` bytes), zero-padding the
/// tail — short names keep a stable NUL-terminated representation.
fn write_bytes(
    world: &World,
    entity: EntityId,
    component_id: crate::world::ComponentId,
    offset: u32,
    size: u32,
    bytes: &[u8],
) -> bool {
    if !world.has(entity, component_id) {
        return false;
    }
    let ptr = world.get_raw(entity, component_id);
    if ptr.is_null() {
        return false;
    }
    let n = (size as usize).min(bytes.len());
    unsafe {
        let p = ptr.add(offset as usize) as *mut u8;
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), p, n);
        std::ptr::write_bytes(p.add(n), 0, size as usize - n);
    }
    world.mark_changed(entity, component_id);
    true
}

fn write_pod_u32(
    world: &World,
    entity: EntityId,
    component_id: crate::world::ComponentId,
    offset: u32,
    v: u32,
) -> bool {
    if !world.has(entity, component_id) {
        return false;
    }
    let ptr = world.get_raw(entity, component_id);
    if ptr.is_null() {
        return false;
    }
    unsafe {
        let p = ptr.add(offset as usize) as *mut u32;
        if *p == v {
            return true;
        }
        *p = v;
    }
    // Raw write: flag the component for change-detection queries.
    world.mark_changed(entity, component_id);
    true
}

fn write_pod_u16(
    world: &World,
    entity: EntityId,
    component_id: crate::world::ComponentId,
    offset: u32,
    v: u16,
) -> bool {
    if !world.has(entity, component_id) {
        return false;
    }
    let ptr = world.get_raw(entity, component_id);
    if ptr.is_null() {
        return false;
    }
    unsafe {
        let p = ptr.add(offset as usize) as *mut u16;
        if *p == v {
            return true;
        }
        *p = v;
    }
    world.mark_changed(entity, component_id);
    true
}

fn write_pod_u8(
    world: &World,
    entity: EntityId,
    component_id: crate::world::ComponentId,
    offset: u32,
    v: u8,
) -> bool {
    if !world.has(entity, component_id) {
        return false;
    }
    let ptr = world.get_raw(entity, component_id);
    if ptr.is_null() {
        return false;
    }
    unsafe {
        let p = ptr.add(offset as usize) as *mut u8;
        if *p == v {
            return true;
        }
        *p = v;
    }
    world.mark_changed(entity, component_id);
    true
}

fn write_pod_vector<const N: usize>(
    world: &World,
    entity: EntityId,
    component_id: crate::world::ComponentId,
    offset: u32,
    v: &[f32; N],
) -> bool {
    if !world.has(entity, component_id) {
        return false;
    }
    let ptr = world.get_raw(entity, component_id);
    if ptr.is_null() {
        return false;
    }
    unsafe {
        // The registered field layout provides N contiguous floats, not necessarily SIMD-aligned.
        let field = ptr.add(offset as usize).cast::<[f32; N]>();
        if field.read_unaligned() == *v {
            return true;
        }
        field.cast_mut().write_unaligned(*v);
    }
    world.mark_changed(entity, component_id);
    true
}

fn read_draw_material_uri(world: &World, entity: EntityId) -> Option<String> {
    let id = world.component_init::<DrawMaterial>();
    if !world.has(entity, id) {
        return None;
    }
    let m = world.get::<DrawMaterial>(entity, id)?;
    let s = m.uri_str();
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

fn read_mesh3d_uri(world: &World, entity: EntityId) -> Option<String> {
    let mesh_id = world.component_init::<Mesh3D>();
    if !world.has(entity, mesh_id) {
        return None;
    }
    let m = world.get::<Mesh3D>(entity, mesh_id)?;
    let s = m.uri_str();
    if s.is_empty() {
        None
    } else {
        Some(s.to_string())
    }
}

/// Write through the entity's `TransformComponent`, marking the component
/// changed through Flecs when the value actually moved — the transform sync
/// walks only Flecs-flagged tables, so an unmarked raw write would never be
/// seen by extract. An unchanged pose must not dirty anything.
fn with_transform_mut(world: &World, entity: EntityId, f: impl FnOnce(&mut TransformComponent)) {
    let id = world.component_init::<TransformComponent>();
    if !world.has(entity, id) {
        let mut t = TransformComponent::default();
        f(&mut t);
        world.set(entity, id, t);
        return;
    }
    let ptr = world.get_raw(entity, id) as *mut TransformComponent;
    if ptr.is_null() {
        return;
    }
    unsafe {
        let before = *ptr;
        f(&mut *ptr);
        if *ptr != before {
            world.mark_changed(entity, id);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::property::PropertyId;
    use crate::world::QueryId;

    /// Entities of batches the detect-changes query reports as changed.
    fn changed_entities(world: &World, query: QueryId) -> Vec<EntityId> {
        let mut out = Vec::new();
        if let Some(batches) = world.query_batches(query) {
            for batch in batches {
                let ents = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                if batch.changed {
                    out.extend_from_slice(ents);
                }
            }
        }
        out
    }

    #[test]
    fn quaternion_round_trip_outside_local_transform() {
        use crate::components::WorldTransformComponent as Pose;

        let mut world = World::new();
        let id = world.component_init::<Pose>();
        let entity = world.spawn();
        world.set(entity, id, Pose::default());
        let offset = offset_of!(Pose, rotation) as u32;
        let rotation = Quat::from_rotation_z(1.2).to_array();
        let value = FieldValue::Quat(rotation);
        assert!(apply_memory_at(
            &world,
            entity,
            id,
            offset,
            16,
            WireKind::Quat,
            &value
        ));
        assert!(matches!(
            read_memory_field(&world, entity, id, offset, 16, WireKind::Quat),
            Some(FieldValue::Quat(q)) if q == rotation
        ));
    }

    /// `apply_field_ex` / `apply_memory_at` write component memory directly,
    /// so each write must flag the component through Flecs exactly when the
    /// value moved — flagged rows are what the transform sync and the scene
    /// sync walk; an unchanged value must not dirty anything.
    #[test]
    fn raw_writes_mark_changed_only_on_real_changes() {
        let mut world = World::new();
        let tid = world.component_init::<TransformComponent>();
        let q = world.query_prepare_detect_changes("TransformComponent");

        let ent = world.spawn();
        world.set(
            ent,
            tid,
            TransformComponent {
                position: Vec3::new(1.0, 2.0, 3.0),
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
            },
        );
        // Consume the setup flags.
        let _ = changed_entities(&world, q);

        // Same position: written nothing, flagged nothing.
        let ok = apply_field_ex(
            &world,
            None,
            None,
            None,
            ent,
            PropertyId::TRANSFORM_POSITION,
            &FieldValue::Vec3([1.0, 2.0, 3.0]),
        );
        assert!(ok);
        assert!(
            changed_entities(&world, q).is_empty(),
            "value-equal apply must not flag"
        );

        // Moved position: flagged exactly once, value landed.
        let ok = apply_field_ex(
            &world,
            None,
            None,
            None,
            ent,
            PropertyId::TRANSFORM_POSITION,
            &FieldValue::Vec3([4.0, 2.0, 3.0]),
        );
        assert!(ok);
        assert_eq!(changed_entities(&world, q), vec![ent]);
        let t = world.get::<TransformComponent>(ent, tid).unwrap();
        assert_eq!(t.position, Vec3::new(4.0, 2.0, 3.0));

        // Non-transform memory write (Mesh3D.layer_mask via apply_memory_at)
        // marks its component too: the scene sync watches Mesh3D.
        let mesh_id = world.component_init::<Mesh3D>();
        let q_mesh = world.query_prepare_detect_changes("Mesh3D");
        let mesh_ent = world.spawn();
        world.set(mesh_ent, mesh_id, Mesh3D::with_uri("bistro/wall.png"));
        // Consume the spawn flag.
        let _ = changed_entities(&world, q_mesh);
        let layer_offset = offset_of!(Mesh3D, layer_mask) as u32;
        let ok = apply_memory_at(
            &world,
            mesh_ent,
            mesh_id,
            layer_offset,
            4,
            WireKind::U32,
            &FieldValue::U32(7),
        );
        assert!(ok);
        assert_eq!(changed_entities(&world, q_mesh), vec![mesh_ent]);
        assert_eq!(
            world.get::<Mesh3D>(mesh_ent, mesh_id).unwrap().layer_mask,
            7
        );

        // Same value again: no flag.
        let ok = apply_memory_at(
            &world,
            mesh_ent,
            mesh_id,
            layer_offset,
            4,
            WireKind::U32,
            &FieldValue::U32(7),
        );
        assert!(ok);
        assert!(changed_entities(&world, q_mesh).is_empty());
    }

    #[test]
    fn stream_in_includes_hot_fields_beyond_sixteen() {
        let world = World::new();
        let ent = world.spawn();
        let tid = world.component_init::<TransformComponent>();
        let mut tf = TransformComponent::default();
        tf.position.x = 91.0;
        world.set(ent, tid, tf);
        let mut fields = vec![PropertyId::TRANSFORM_ROTATION; 16];
        fields.extend([PropertyId::TRANSFORM_POSITION, PropertyId::TRANSFORM_SCALE]);
        let net = NetworkEntity::from_paths(&fields, &[]);
        let (cold, hot) = stream_in_field_snapshot(&world, ent, &net);
        assert!(hot.iter().any(|(id, value)| {
            *id == PropertyId::TRANSFORM_POSITION
                && matches!(value, FieldValue::Vec3(v) if v[0] == 91.0)
        }));
        assert!(hot.iter().any(|(id, _)| *id == PropertyId::TRANSFORM_SCALE));
        assert!(cold.is_empty());
    }

    #[test]
    fn absent_cold_scalar_does_not_corrupt_the_following_transform() {
        use crate::network::{PrefabNetId, StreamInRpc};

        let world = World::new();
        let ent = world.spawn();
        let tid = world.component_init::<TransformComponent>();
        world.set(ent, tid, TransformComponent::default());
        let net = NetworkEntity::from_paths(&[], &[PropertyId::CHARACTER_CONTROLLER_GROUNDED]);
        let (cold, hot) = stream_in_field_snapshot(&world, ent, &net);
        let rpc = StreamInRpc {
            net_id: 1,
            generation: 0,
            prefab_id: PrefabNetId(2),
            cold,
            hot,
        };
        let bytes = rpc.encode(&Default::default());
        let decoded = StreamInRpc::decode(&bytes, &Default::default()).unwrap();
        assert!(decoded
            .cold
            .iter()
            .any(|(id, _)| *id == PropertyId::TRANSFORM_POSITION));
        assert!(!decoded
            .cold
            .iter()
            .any(|(id, _)| *id == PropertyId::CHARACTER_CONTROLLER_GROUNDED));
    }

    #[test]
    fn scalar_float_replication_preserves_fractional_bits() {
        use crate::physics::CharacterController;

        let world = World::new();
        let cid = world.component_init::<CharacterController>();
        let ent = world.spawn();
        world.set(ent, cid, CharacterController::default());
        let offset = offset_of!(CharacterController, radius) as u32;
        let value = FieldValue::U32(3.125_f32.to_bits());
        assert!(apply_memory_field(
            &world,
            ent,
            cid,
            offset,
            4,
            WireKind::F32,
            &value
        ));
        assert_eq!(
            world.get::<CharacterController>(ent, cid).unwrap().radius,
            3.125
        );
        let field = read_memory_field(&world, ent, cid, offset, 4, WireKind::F32).unwrap();
        let mut encoded = Vec::new();
        field.encode(&mut encoded);
        assert_eq!(encoded, 3.125_f32.to_le_bytes());
    }

    /// CharacterController hot fields flow through the generic memory path:
    /// velocity/grounded patch at their layout offsets and the prefab-authored
    /// hull fields (radius/flags, …) survive untouched. An entity without the
    /// component skips the field like any other optional net field.
    #[test]
    fn character_controller_hot_fields_patch_move_state_only() {
        use crate::physics::CharacterController;

        let world = World::new();
        let cid = world.component_init::<CharacterController>();
        let pristine = CharacterController::default();
        let ent = world.spawn();
        world.set(ent, cid, pristine);

        let velocity = PropertyId::CHARACTER_CONTROLLER_VELOCITY;
        let grounded = PropertyId::CHARACTER_CONTROLLER_GROUNDED;

        // Server-side collector input: read_field returns the current values.
        match read_field(&world, ent, velocity) {
            Some(FieldValue::Vec3(v)) => assert_eq!(v, [0.0, 0.0, 0.0]),
            other => panic!("expected Vec3 velocity, got {other:?}"),
        }

        let ok = apply_field_ex(
            &world,
            None,
            None,
            None,
            ent,
            velocity,
            &FieldValue::Vec3([7.0, -8.0, 9.5]),
        );
        assert!(ok);
        let ok = apply_field_ex(&world, None, None, None, ent, grounded, &FieldValue::U32(1));
        assert!(ok);

        let cc = world.get::<CharacterController>(ent, cid).unwrap();
        assert_eq!(cc.velocity, [7.0, -8.0, 9.5]);
        assert_eq!(cc.grounded, 1);
        assert_eq!(cc.radius, pristine.radius);
        assert_eq!(cc.half_height, pristine.half_height);
        assert_eq!(cc.step_height, pristine.step_height);
        assert_eq!(cc.max_slope_deg, pristine.max_slope_deg);
        assert_eq!(cc.flags, pristine.flags);

        // The patched values read back for the next hot snapshot.
        match read_field(&world, ent, velocity) {
            Some(FieldValue::Vec3(v)) => assert_eq!(v, [7.0, -8.0, 9.5]),
            other => panic!("expected Vec3 velocity, got {other:?}"),
        }
        match read_field(&world, ent, grounded) {
            Some(FieldValue::U32(g)) => assert_eq!(g, 1),
            other => panic!("expected U32 grounded, got {other:?}"),
        }

        // Missing component: skipped, not fatal.
        let bare = world.spawn();
        assert!(read_field(&world, bare, velocity).is_none());
        assert!(!apply_field_ex(
            &world,
            None,
            None,
            None,
            bare,
            velocity,
            &FieldValue::Vec3([0.0, 0.0, 0.0]),
        ));
    }
}
