pub use deerpunk_engine_world::layout_meta::*;

pub fn transform_component_layout() -> LayoutMeta {
    use std::mem::{align_of, offset_of, size_of};

    use crate::components::TransformComponent;

    LayoutMeta {
        name: "TransformComponent".into(),
        size: size_of::<TransformComponent>() as u32,
        align: align_of::<TransformComponent>() as u32,
        role: ComponentRole::Replicated,
        fields: vec![
            FieldMeta {
                id: 0,
                name: "position".into(),
                offset: offset_of!(TransformComponent, position) as u32,
                size: 12,
                align: 4,
                wire: WireKind::Vec3,
                flags: FieldFlags::REPLICATE_HOT | FieldFlags::INTERPOLATE,
                doc: Some("World position (Z-up)".into()),
            },
            FieldMeta {
                id: 1,
                name: "rotation".into(),
                offset: offset_of!(TransformComponent, rotation) as u32,
                size: 16,
                align: 4,
                wire: WireKind::Quat,
                flags: FieldFlags::REPLICATE_HOT | FieldFlags::INTERPOLATE,
                doc: None,
            },
            FieldMeta {
                id: 2,
                name: "scale".into(),
                offset: offset_of!(TransformComponent, scale) as u32,
                size: 12,
                align: 4,
                wire: WireKind::Vec3,
                flags: FieldFlags::REPLICATE_COLD,
                doc: None,
            },
        ],
    }
}

/// [`CharacterController`] net fields. Only the per-tick server move state
/// replicates field-level; the hull parameters are prefab-authored and travel
/// as the whole-component cold property (`PropertyId::CHARACTER_CONTROLLER`).
pub fn character_controller_layout() -> LayoutMeta {
    use std::mem::{align_of, offset_of, size_of};

    use crate::physics::CharacterController;

    LayoutMeta {
        name: "CharacterController".into(),
        size: size_of::<CharacterController>() as u32,
        align: align_of::<CharacterController>() as u32,
        role: ComponentRole::Replicated,
        fields: vec![
            FieldMeta {
                id: 0,
                name: "velocity".into(),
                offset: offset_of!(CharacterController, velocity) as u32,
                size: 12,
                align: 4,
                wire: WireKind::Vec3,
                // Raw server value: the client rewinds to it and replays
                // pending usercmds — interpolation would corrupt the replay.
                flags: FieldFlags::REPLICATE_HOT,
                doc: Some("Gameplay velocity (units/sec), server-authoritative".into()),
            },
            FieldMeta {
                id: 1,
                name: "grounded".into(),
                offset: offset_of!(CharacterController, grounded) as u32,
                size: 4,
                align: 4,
                wire: WireKind::U32,
                flags: FieldFlags::REPLICATE_HOT,
                doc: Some("Ground contact (1 = on ground), physics writeback".into()),
            },
        ],
    }
}

pub fn draw_material_layout() -> LayoutMeta {
    use std::mem::{align_of, offset_of, size_of};

    use crate::material::DrawMaterial;

    LayoutMeta {
        name: "DrawMaterial".into(),
        size: size_of::<DrawMaterial>() as u32,
        align: align_of::<DrawMaterial>() as u32,
        role: ComponentRole::Replicated,
        fields: vec![FieldMeta {
            id: 0,
            name: "uri".into(),
            offset: offset_of!(DrawMaterial, uri) as u32,
            size: crate::material::component::DRAW_MATERIAL_URI_MAX as u32,
            align: 1,
            wire: WireKind::Indirect,
            flags: FieldFlags::REPLICATE_COLD | FieldFlags::REPLICATE_HOT,
            doc: Some("Material resource URI (server authoritative)".into()),
        }],
    }
}

pub fn mesh3d_layout() -> LayoutMeta {
    use std::mem::{align_of, offset_of, size_of};

    use crate::components::Mesh3D;

    LayoutMeta {
        name: "Mesh3D".into(),
        size: size_of::<Mesh3D>() as u32,
        align: align_of::<Mesh3D>() as u32,
        role: ComponentRole::Replicated,
        fields: vec![FieldMeta {
            id: 0,
            name: "uri".into(),
            offset: offset_of!(Mesh3D, uri) as u32,
            size: crate::components::mesh3d::MESH3D_URI_MAX as u32,
            align: 1,
            wire: WireKind::Indirect,
            flags: FieldFlags::REPLICATE_COLD | FieldFlags::REPLICATE_HOT,
            doc: Some("Mesh resource URI (server authoritative)".into()),
        }],
    }
}

/// The static map collider (`deerpunk_physics::abi::Collider`, flecs name
/// `"PhysCollider"`).
///
/// The layout exists for the inspector only: every field is inspectable and
/// carries no channel flags, so replication, prefab, save and interpolation are
/// untouched. The shape geometry lives behind the `parts` arena handle, so the
/// layout exposes the handle, not the shapes.
pub fn phys_collider_layout() -> LayoutMeta {
    use std::mem::{align_of, offset_of, size_of};

    use crate::physics::PhysCollider;

    LayoutMeta {
        name: "PhysCollider".into(),
        size: size_of::<PhysCollider>() as u32,
        align: align_of::<PhysCollider>() as u32,
        // Matches `engine_default_component_role("PhysCollider")`: server sim.
        role: ComponentRole::ServerOnly,
        fields: vec![
            FieldMeta {
                id: 0,
                name: "body_type".into(),
                offset: offset_of!(PhysCollider, body_type) as u32,
                size: 4,
                align: 4,
                wire: WireKind::U32,
                flags: FieldFlags::empty(),
                doc: Some("0 = static, 1 = dynamic, 2 = kinematic".into()),
            },
            FieldMeta {
                id: 1,
                name: "category_bits".into(),
                offset: offset_of!(PhysCollider, category_bits) as u32,
                size: 4,
                align: 4,
                wire: WireKind::U32,
                flags: FieldFlags::empty(),
                doc: None,
            },
            FieldMeta {
                id: 2,
                name: "mask_bits".into(),
                offset: offset_of!(PhysCollider, mask_bits) as u32,
                size: 4,
                align: 4,
                wire: WireKind::U32,
                flags: FieldFlags::empty(),
                doc: None,
            },
            FieldMeta {
                id: 3,
                name: "friction".into(),
                offset: offset_of!(PhysCollider, friction) as u32,
                size: 4,
                align: 4,
                wire: WireKind::F32,
                flags: FieldFlags::empty(),
                doc: None,
            },
            FieldMeta {
                id: 4,
                name: "restitution".into(),
                offset: offset_of!(PhysCollider, restitution) as u32,
                size: 4,
                align: 4,
                wire: WireKind::F32,
                flags: FieldFlags::empty(),
                doc: None,
            },
            FieldMeta {
                id: 5,
                name: "density".into(),
                offset: offset_of!(PhysCollider, density) as u32,
                size: 4,
                align: 4,
                wire: WireKind::F32,
                flags: FieldFlags::empty(),
                doc: None,
            },
            FieldMeta {
                id: 6,
                name: "flags".into(),
                offset: offset_of!(PhysCollider, flags) as u32,
                size: 4,
                align: 4,
                wire: WireKind::U32,
                flags: FieldFlags::empty(),
                doc: Some("Bit 0 = sensor".into()),
            },
            FieldMeta {
                id: 7,
                name: "parts".into(),
                offset: offset_of!(PhysCollider, parts) as u32,
                size: 4,
                align: 4,
                wire: WireKind::U32,
                flags: FieldFlags::empty(),
                doc: Some("Parts-list arena handle (0 = no geometry)".into()),
            },
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transform_component_layout_offsets() {
        use std::mem::{offset_of, size_of};

        use crate::components::TransformComponent;

        let meta = transform_component_layout();
        assert_eq!(meta.size as usize, size_of::<TransformComponent>());
        let pos = meta.field("position").expect("position");
        let rot = meta.field("rotation").expect("rotation");
        let scale = meta.field("scale").expect("scale");
        assert_eq!(pos.offset, offset_of!(TransformComponent, position) as u32);
        assert_eq!(rot.offset, offset_of!(TransformComponent, rotation) as u32);
        assert_eq!(scale.offset, offset_of!(TransformComponent, scale) as u32);
        // Vec3 (12) + align Quat to 16 → rotation at 16, scale at 32 on typical targets.
        assert_eq!(rot.offset, 16);
        assert_eq!(scale.offset, 32);
    }

    #[test]
    fn character_controller_layout_offsets() {
        use std::mem::{offset_of, size_of};

        use crate::physics::CharacterController;

        let meta = character_controller_layout();
        assert_eq!(meta.size as usize, size_of::<CharacterController>());
        let vel = meta.field("velocity").expect("velocity");
        let grounded = meta.field("grounded").expect("grounded");
        assert_eq!(vel.offset, offset_of!(CharacterController, velocity) as u32);
        assert_eq!(
            grounded.offset,
            offset_of!(CharacterController, grounded) as u32
        );
        // Server move state replicates raw: hot, never interpolated (the
        // client rewinds and replays usercmds from these values).
        for f in [vel, grounded] {
            assert!(f.flags.contains(FieldFlags::REPLICATE_HOT));
            assert!(!f.flags.contains(FieldFlags::INTERPOLATE));
        }
    }

    #[test]
    fn phys_collider_layout_offsets_and_empty_flags() {
        use std::mem::{align_of, offset_of, size_of};

        use crate::physics::PhysCollider;

        let meta = phys_collider_layout();
        assert_eq!(meta.name, "PhysCollider");
        assert_eq!(meta.size as usize, size_of::<PhysCollider>());
        assert_eq!(meta.align as usize, align_of::<PhysCollider>());
        assert_eq!(meta.role, ComponentRole::ServerOnly);
        assert_eq!(meta.fields.len(), 8);

        let checks: [(&str, u32); 8] = [
            ("body_type", offset_of!(PhysCollider, body_type) as u32),
            (
                "category_bits",
                offset_of!(PhysCollider, category_bits) as u32,
            ),
            ("mask_bits", offset_of!(PhysCollider, mask_bits) as u32),
            ("friction", offset_of!(PhysCollider, friction) as u32),
            ("restitution", offset_of!(PhysCollider, restitution) as u32),
            ("density", offset_of!(PhysCollider, density) as u32),
            ("flags", offset_of!(PhysCollider, flags) as u32),
            ("parts", offset_of!(PhysCollider, parts) as u32),
        ];
        for (name, offset) in checks {
            let f = meta.field(name).unwrap_or_else(|| panic!("{name}"));
            assert_eq!(f.offset, offset, "{name} offset");
            assert_eq!(f.size, 4, "{name} size");
            assert_eq!(f.align, 4, "{name} align");
            // Inspector-only: no replication, prefab, save or interpolation flag.
            assert_eq!(f.flags, FieldFlags::empty(), "{name} flags");
        }
    }

    #[test]
    fn json_schema_has_properties() {
        let meta = LayoutMeta {
            name: "TestComponent".into(),
            size: 8,
            align: 4,
            role: ComponentRole::Replicated,
            fields: vec![FieldMeta {
                id: 0,
                name: "value".into(),
                offset: 0,
                size: 4,
                align: 4,
                wire: WireKind::U32,
                flags: FieldFlags::PREFAB | FieldFlags::INSPECT,
                doc: None,
            }],
        };
        let schema = layout_to_json_schema(&meta);
        let props = schema
            .get("properties")
            .and_then(|v| v.as_object())
            .unwrap();
        assert!(props.contains_key("value"));
    }
}
