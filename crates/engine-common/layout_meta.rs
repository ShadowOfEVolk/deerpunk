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
