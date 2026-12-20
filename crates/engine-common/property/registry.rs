//! Global property table: path → [`PropertyId`], typed storage, channel flags.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use crate::layout_meta::{FieldFlags, FieldMeta, LayoutMeta, WireKind};
use crate::property::id::PropertyId;
use crate::world::{ComponentId, World};

/// How to read/write this property on an entity.
#[derive(Clone, Debug)]
pub enum PropertyStorage {
    Memory {
        component: String,
        field: String,
        component_id: ComponentId,
        offset: u32,
        wire: WireKind,
        /// Full field size in bytes (array kinds like [`WireKind::Bytes`]
        /// read/write this span; scalars ignore it).
        size: u32,
    },
    WholeComponent {
        component: String,
    },
    Mesh3dUri,
    DrawMaterialUri,
}

#[derive(Clone, Debug)]
pub struct PropertyDescriptor {
    pub id: PropertyId,
    pub path: String,
    pub flags: FieldFlags,
    pub storage: PropertyStorage,
}

impl PropertyDescriptor {
    pub fn wire_kind(&self) -> WireKind {
        match &self.storage {
            PropertyStorage::Memory { wire, .. } => *wire,
            PropertyStorage::Mesh3dUri | PropertyStorage::DrawMaterialUri => WireKind::Indirect,
            PropertyStorage::WholeComponent { .. } => WireKind::Void,
        }
    }

    pub fn component_key(&self) -> &str {
        match &self.storage {
            PropertyStorage::Memory { component, .. } => component.as_str(),
            PropertyStorage::WholeComponent { component } => component.as_str(),
            PropertyStorage::Mesh3dUri => "Mesh3D",
            PropertyStorage::DrawMaterialUri => "DrawMaterial",
        }
    }
}

pub struct PropertyRegistry {
    pub(crate) by_id: HashMap<u32, PropertyDescriptor>,
    by_path: HashMap<String, PropertyId>,
}

fn global_registry() -> &'static Mutex<PropertyRegistry> {
    static REG: OnceLock<Mutex<PropertyRegistry>> = OnceLock::new();
    REG.get_or_init(|| Mutex::new(PropertyRegistry::new()))
}

impl PropertyRegistry {
    pub fn new() -> Self {
        let mut r = Self {
            by_id: HashMap::new(),
            by_path: HashMap::new(),
        };
        r.register_well_known();
        use crate::layout_meta::{character_controller_layout, transform_component_layout};
        let placeholder: ComponentId = 0;
        for layout in [transform_component_layout(), character_controller_layout()] {
            r.register_layout(placeholder, &layout);
        }
        r
    }

    pub fn global() -> &'static Mutex<PropertyRegistry> {
        global_registry()
    }

    pub fn resolve_path(&self, path: &str) -> Option<PropertyId> {
        let path = canonical_property_path(path);
        self.by_path.get(path).copied()
    }

    pub fn get(&self, id: PropertyId) -> Option<&PropertyDescriptor> {
        self.by_id.get(&id.0)
    }

    pub fn wire_kind(&self, id: PropertyId) -> Option<WireKind> {
        self.get(id).map(|d| d.wire_kind())
    }

    pub fn component_key(&self, id: PropertyId) -> Option<&str> {
        self.get(id).map(|d| d.component_key())
    }

    /// DPK1 replication + all other layout-backed properties (save, prefab, …).
    pub fn register_layout(&mut self, component_id: ComponentId, layout: &LayoutMeta) {
        for field in &layout.fields {
            // Inspect is on by default, so every field is registered unless it
            // is `NO_INSPECT` with no other channel flag (a hidden-but-replicated
            // or -saved field must stay registered).
            if field.flags.contains(FieldFlags::NO_INSPECT)
                && !field.flags.intersects(
                    FieldFlags::PREFAB
                        | FieldFlags::INSPECT
                        | FieldFlags::REPLICATE_HOT
                        | FieldFlags::REPLICATE_COLD
                        | FieldFlags::SAVE
                        | FieldFlags::SCRIPT,
                )
            {
                continue;
            }
            let path = format!("{}.{}", layout.name, field.name);
            self.upsert_layout_field(component_id, layout, field, &path);
        }
    }

    fn upsert_layout_field(
        &mut self,
        component_id: ComponentId,
        layout: &LayoutMeta,
        field: &FieldMeta,
        path: &str,
    ) {
        let path = canonical_property_path(path);
        let id = Self::id_for_path(path);
        if let Some(existing) = self.get(id) {
            assert_eq!(
                existing.path, path,
                "property id collision at {:#010x}: rename one of the fields",
                id.0
            );
        }
        let storage = match path {
            "Mesh3D.uri" => PropertyStorage::Mesh3dUri,
            "DrawMaterial.uri" => PropertyStorage::DrawMaterialUri,
            _ => PropertyStorage::Memory {
                component: layout.name.clone(),
                field: field.name.clone(),
                component_id,
                offset: field.offset,
                wire: field.wire,
                size: field.size,
            },
        };

        let desc = PropertyDescriptor {
            id,
            path: path.to_owned(),
            flags: field.flags,
            storage,
        };
        self.by_id.insert(id.0, desc);
        self.by_path.insert(path.to_owned(), id);
    }

    fn id_for_path(path: &str) -> PropertyId {
        match path {
            "TransformComponent.position" => PropertyId::TRANSFORM_POSITION,
            "TransformComponent.rotation" => PropertyId::TRANSFORM_ROTATION,
            "TransformComponent.scale" => PropertyId::TRANSFORM_SCALE,
            "Mesh3D.uri" => PropertyId::MESH3D_MESH,
            "DrawMaterial.uri" => PropertyId::DRAW_MATERIAL_URI,
            "CharacterController.velocity" => PropertyId::CHARACTER_CONTROLLER_VELOCITY,
            "CharacterController.grounded" => PropertyId::CHARACTER_CONTROLLER_GROUNDED,
            _ => PropertyId::from_name_hash(crate::util::name_hash(path)),
        }
    }

    fn register_well_known(&mut self) {
        let wholes = [
            (PropertyId::CAMERA_COMPONENT, "CameraComponent"),
            (PropertyId::CHARACTER_CONTROLLER, "CharacterController"),
            (PropertyId::SOUND_EMITTER, "SoundEmitter"),
            (PropertyId::MESH3D, "Mesh3D"),
        ];
        for (id, name) in wholes {
            self.insert_whole(id, name, FieldFlags::REPLICATE_COLD);
        }
    }

    fn insert_whole(&mut self, id: PropertyId, component: &str, flags: FieldFlags) {
        let path = component.to_string();
        let desc = PropertyDescriptor {
            id,
            path: path.clone(),
            flags,
            storage: PropertyStorage::WholeComponent {
                component: component.into(),
            },
        };
        self.by_id.insert(id.0, desc);
        self.by_path.insert(path, id);
    }
}

impl Default for PropertyRegistry {
    fn default() -> Self {
        Self::new()
    }
}

fn canonical_property_path(path: &str) -> &str {
    match path.trim() {
        "Mesh3D.mesh" => "Mesh3D.uri",
        "DrawMaterial.material" => "DrawMaterial.uri",
        other => other,
    }
}

/// Register gamelib/engine layout fields (replicate + save + prefab + …).
pub fn sync_properties_from_layout(component_id: ComponentId, layout: &LayoutMeta) {
    let mut reg = global_registry()
        .lock()
        .expect("property registry lock poisoned");
    reg.register_layout(component_id, layout);
}

/// Engine builtins at world init.
pub fn register_engine_layout_properties(world: &World) {
    use crate::layout_meta::{
        character_controller_layout, draw_material_layout, mesh3d_layout,
        transform_component_layout,
    };

    let t_id = world.component_init::<crate::components::TransformComponent>();
    let layout = transform_component_layout();
    let _ = world.layout_registry().register(t_id, layout.clone());
    sync_properties_from_layout(t_id, &layout);

    let mesh_id = world.component_init::<crate::components::Mesh3D>();
    let layout = mesh3d_layout();
    let _ = world.layout_registry().register(mesh_id, layout.clone());
    sync_properties_from_layout(mesh_id, &layout);

    let mat_id = world.component_init::<DrawMaterial>();
    let layout = draw_material_layout();
    let _ = world.layout_registry().register(mat_id, layout.clone());
    sync_properties_from_layout(mat_id, &layout);

    let cc_id = world.component_init::<crate::physics::CharacterController>();
    let layout = character_controller_layout();
    let _ = world.layout_registry().register(cc_id, layout.clone());
    sync_properties_from_layout(cc_id, &layout);

    // PhysCollider (static map collider) is registered by the physics backend
    // under the flecs name "PhysCollider", not via `component_init`, so resolve
    // it by name. On the client world this setup runs before
    // `attach_client_physics` and the lookup misses; fall back to the same
    // placeholder id `PropertyRegistry::new` uses — the inspector only reads the
    // layout by name and re-resolves the component id at query time
    // (`layout_field_values`), so the placeholder reaches no reader. Properties
    // are not synced: the layout is for the inspector, and a property
    // descriptor would bake the (possibly placeholder) id into its storage.
    let phys_id = world.component_lookup("PhysCollider").unwrap_or(0);
    let _ = world
        .layout_registry()
        .register(phys_id, crate::layout_meta::phys_collider_layout());
}

use crate::material::DrawMaterial;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout_meta::WireKind;
    use crate::network::field_path::{Cursor, FieldValue};

    #[test]
    fn adding_components_and_reordering_fields_preserves_ids() {
        let mut layout = crate::layout_meta::transform_component_layout();
        layout.name = "Pose".into();
        let mut a = PropertyRegistry::new();
        a.register_layout(91, &layout);
        let mut b = PropertyRegistry::new();
        layout.name = "Extra".into();
        b.register_layout(91, &layout);
        layout.name = "Pose".into();
        layout.fields.reverse();
        b.register_layout(92, &layout);
        b.register_layout(93, &layout);
        for name in ["Pose.position", "Pose.rotation", "Pose.scale"] {
            let id = a.resolve_path(name).unwrap();
            assert!(id.0 >= PropertyId::FIRST_DYNAMIC);
            assert_eq!(b.resolve_path(name), Some(id));
            assert_eq!(b.get(id).unwrap().path, name);
        }
        assert_ne!(b.resolve_path("Extra.scale"), b.resolve_path("Pose.scale"));
    }

    #[test]
    #[should_panic(expected = "property id collision")]
    fn conflicting_property_never_replaces_another_path() {
        let mut reg = PropertyRegistry::new();
        let mut layout = crate::layout_meta::transform_component_layout();
        layout.name = "Pose".into();
        let id = PropertyRegistry::id_for_path("Pose.position");
        reg.insert_whole(id, "Other", FieldFlags::SAVE);
        reg.register_layout(1, &layout);
    }

    /// The two CharacterController move-state paths resolve to the stable
    /// exported ids with hot-only flags (no interpolation: the client rewinds
    /// and replays prediction from the raw server values).
    #[test]
    fn character_controller_paths_resolve_to_stable_ids() {
        let reg = PropertyRegistry::new();
        let velocity = reg
            .resolve_path("CharacterController.velocity")
            .expect("velocity path registered");
        let grounded = reg
            .resolve_path("CharacterController.grounded")
            .expect("grounded path registered");
        assert_eq!(velocity, PropertyId::CHARACTER_CONTROLLER_VELOCITY);
        assert_eq!(grounded, PropertyId::CHARACTER_CONTROLLER_GROUNDED);
        assert_eq!(reg.wire_kind(velocity), Some(WireKind::Vec3));
        assert_eq!(reg.wire_kind(grounded), Some(WireKind::U32));
        for id in [velocity, grounded] {
            let flags = reg.get(id).expect("descriptor").flags;
            assert!(flags.contains(FieldFlags::REPLICATE_HOT));
            assert!(!flags.contains(FieldFlags::INTERPOLATE));
        }
    }

    /// `NO_INSPECT` with a replication flag stays registered (replication and
    /// save read it); a pure `NO_INSPECT` field is skipped.
    #[test]
    fn register_layout_keeps_hidden_replicated_fields() {
        let meta = LayoutMeta {
            name: "HiddenProbe".into(),
            size: 8,
            align: 4,
            role: crate::layout_meta::ComponentRole::Replicated,
            fields: vec![
                FieldMeta {
                    id: 0,
                    name: "hidden".into(),
                    offset: 0,
                    size: 4,
                    align: 4,
                    wire: WireKind::U32,
                    flags: FieldFlags::NO_INSPECT,
                    doc: None,
                },
                FieldMeta {
                    id: 1,
                    name: "cold".into(),
                    offset: 4,
                    size: 4,
                    align: 4,
                    wire: WireKind::U32,
                    flags: FieldFlags::NO_INSPECT | FieldFlags::REPLICATE_COLD,
                    doc: None,
                },
            ],
        };
        let mut reg = PropertyRegistry::new();
        reg.register_layout(0, &meta);
        assert!(reg.resolve_path("HiddenProbe.hidden").is_none());
        assert!(reg.resolve_path("HiddenProbe.cold").is_some());
    }

    /// Wire roundtrip for the CharacterController hot values; decode resolves
    /// the value shape from the registry descriptor (Memory wire kind).
    #[test]
    fn character_controller_wire_roundtrip() {
        let velocity = PropertyId::CHARACTER_CONTROLLER_VELOCITY;
        let grounded = PropertyId::CHARACTER_CONTROLLER_GROUNDED;

        let mut buf = Vec::new();
        FieldValue::Vec3([1.5, -2.0, 3.25]).encode(&mut buf);
        let decoded = FieldValue::decode(velocity, &mut Cursor::new(&buf)).expect("decode vec3");
        match decoded {
            FieldValue::Vec3(v) => assert_eq!(v, [1.5, -2.0, 3.25]),
            other => panic!("expected Vec3, got {other:?}"),
        }

        let mut buf = Vec::new();
        FieldValue::U32(1).encode(&mut buf);
        let decoded = FieldValue::decode(grounded, &mut Cursor::new(&buf)).expect("decode u32");
        match decoded {
            FieldValue::U32(g) => assert_eq!(g, 1),
            other => panic!("expected U32, got {other:?}"),
        }
    }
}
