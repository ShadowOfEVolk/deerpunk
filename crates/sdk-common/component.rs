use std::mem::{align_of, size_of};
use std::sync::OnceLock;

use serde_json::Value;

use crate::{ComponentId, EngineApi};

/// ECS component registered through `#[game_component]`.
///
/// One per-type static ([`Self::slot`]) holds the component's id in this
/// gamelib's world; the inventory registration at DLL init fills it, and game
/// code reads it through [`Self::index`] instead of a hand-written id registry.
pub trait Component: Sized {
    /// Flecs type name the component is registered under.
    const NAME: &'static str;

    /// Where this type keeps its ECS id: one static per component type.
    fn slot() -> &'static OnceLock<ComponentId>;

    /// Registers the type in its world(s) through `api`; returns the id of
    /// this gamelib's world (`0` when the host dropped the registration).
    fn register(api: &EngineApi) -> ComponentId;

    /// Id of this component in this gamelib's world.
    ///
    /// Filled by [`Self::register`] (the inventory registration at DLL init);
    /// an empty slot self-registers through [`crate::engine`].
    ///
    /// # Panics
    /// With the component name when no non-zero id can be obtained: the host
    /// dropped the registration, or the component belongs to the other gamelib
    /// (e.g. a server-only component read from the client DLL). A silent `0`
    /// would turn every later use into a no-op.
    fn index() -> ComponentId {
        if let Some(&id) = Self::slot().get() {
            return id;
        }
        let id = Self::register(crate::engine());
        let id = match Self::slot().get() {
            Some(&cached) => cached,
            None => {
                // Engine-owned components' `register` only looks the id up; cache
                // it here or every `index()` call would re-register (hot path).
                if id != 0 {
                    let _ = Self::slot().set(id);
                }
                id
            }
        };
        if id == 0 {
            panic!(
                "component {} has no id in this gamelib's world — registration dropped or component belongs to the other gamelib",
                Self::NAME
            );
        }
        id
    }
}

/// Engine-owned component types: the engine registers them itself, so
/// [`Component::register`] only looks the id up by name — the call a gamelib
/// used to write by hand for every type. Foreign types take no inherent
/// `index()`: bring [`Component`] into scope and call `TransformComponent::index()`.
macro_rules! native_components {
    ($($ty:path = $name:literal),* $(,)?) => {$(
        impl Component for $ty {
            const NAME: &'static str = $name;

            fn slot() -> &'static OnceLock<ComponentId> {
                static INDEX: OnceLock<ComponentId> = OnceLock::new();
                &INDEX
            }

            fn register(api: &EngineApi) -> ComponentId {
                // `client_world` first: a server DLL's host routes it to the
                // server world; in a client DLL `api.world` drops the call
                // with a warning.
                let id = api
                    .client_world
                    .register_component($name, size_of::<$ty>(), align_of::<$ty>())
                    .unwrap_or(0);
                if id != 0 {
                    return id;
                }
                api.world
                    .register_component($name, size_of::<$ty>(), align_of::<$ty>())
                    .unwrap_or(0)
            }
        }
    )*};
}

native_components! {
    deerpunk_engine_common::components::TransformComponent = "TransformComponent",
    deerpunk_engine_common::components::WorldTransformComponent = "WorldTransformComponent",
    deerpunk_engine_common::components::CameraComponent = "CameraComponent",
    // Client-local targets, not part of the replicated wire layout.
    deerpunk_engine_common::components::CameraMaterialTarget = "CameraMaterialTarget",
    deerpunk_engine_common::components::CameraTextureTarget = "CameraTextureTarget",
    deerpunk_engine_common::physics::CharacterController = "CharacterController",
    deerpunk_engine_common::components::Mesh3D = "Mesh3D",
    deerpunk_engine_common::components::Sprite3D = "Sprite3D",
    deerpunk_engine_common::components::NetworkEntity = "NetworkEntity",
    deerpunk_engine_common::components::SkinnedMesh3D = "SkinnedMesh3D",
    deerpunk_engine_common::components::AnimationPlayer = "AnimationPlayer",
    deerpunk_engine_common::components::AnimParams = "AnimParams",
    deerpunk_engine_common::components::PoseOverride = "PoseOverride",
    deerpunk_engine_common::components::PointLight = "PointLight",
    deerpunk_engine_common::components::DecalProjector = "DecalProjector",
    deerpunk_engine_common::components::SpotLight = "SpotLight",
    deerpunk_engine_common::components::VolumeShadow = "VolumeShadow",
    deerpunk_engine_common::material::DrawMaterial = "DrawMaterial",
    deerpunk_engine_common::components::MeshDrawHidden = "MeshDrawHidden",
    deerpunk_engine_common::components::MultiMesh3D = "MultiMesh3D",
    deerpunk_engine_common::physics::RigidBody = "RigidBody",
    deerpunk_engine_common::physics::ArenaColliders = "ArenaColliders",
    deerpunk_engine_common::physics::PhysCollider = "PhysCollider",
    deerpunk_engine_common::material::MeshUniformAux = "MeshUniformAux",
    deerpunk_engine_common::physics::Velocity = "Velocity",
    deerpunk_engine_common::physics::RigidBodyMotion = "RigidBodyMotion",
}

/// Hook for `#[game_component(prefab)]`.
pub trait PrefabFromValue: Sized {
    fn from_prefab_value(value: &Value) -> Self;
}

/// Manual inspect schema when not using `#[derive(JsonSchema)]` + `#[game_component(inspect)]`.
pub trait ComponentInspect: Sized {
    fn inspect_schema_cbor() -> &'static [u8];
    fn to_inspect_json(&self) -> Value;
}

/// Hook for `#[game_component(inspect, schema = …)]` — schema comes from the attribute.
pub trait InspectDump: Sized {
    fn to_inspect_json(&self) -> Value;
}

#[cfg(test)]
mod tests {
    use super::*;

    // Self-alias so macro-generated `deerpunk_engine_sdk::…` paths resolve in
    // this crate's own tests.
    use crate as deerpunk_engine_sdk;
    use crate::game_component;
    use deerpunk_engine_common::layout_meta::{
        ComponentRole, FieldFlags, LayoutDescribe, WireKind,
    };
    use std::mem::offset_of;

    #[game_component]
    struct DummyComponent;

    #[test]
    fn generated_component_keeps_a_per_type_slot() {
        assert_eq!(DummyComponent::NAME, "DummyComponent");
        let a = <DummyComponent as Component>::slot();
        let b = <DummyComponent as Component>::slot();
        assert!(
            std::ptr::eq(a, b),
            "slot() must return the same static on every call"
        );
        assert!(a.get().is_none(), "no engine in tests: slot stays empty");
    }

    // Bare `layout`: the macro describes the struct from its own fields.
    #[game_component(both, prefab, layout, name = "Dummy")]
    #[repr(C)]
    #[derive(Clone, Copy)]
    struct Dummy {
        #[layout(replicate(cold), save)]
        count: u32,
        /// Brightness in 0..1.
        #[layout(no_inspect)]
        glow: f32,
        #[layout(replicate(hot))]
        tag: [u8; 4],
        pos: [f32; 3],
        #[layout(skip)]
        _pad: u8,
    }

    impl deerpunk_engine_sdk::PrefabFromValue for Dummy {
        fn from_prefab_value(_value: &Value) -> Self {
            Self {
                count: 0,
                glow: 0.0,
                tag: [0; 4],
                pos: [0.0; 3],
                _pad: 0,
            }
        }
    }

    #[test]
    fn bare_layout_describes_the_struct_fields() {
        let meta = <Dummy as LayoutDescribe>::layout_meta();
        assert_eq!(meta.name, "Dummy");
        assert_eq!(meta.size as usize, size_of::<Dummy>());
        assert_eq!(meta.align as usize, align_of::<Dummy>());
        assert_eq!(meta.role, ComponentRole::Replicated);
        assert_eq!(meta.fields.len(), 4);

        let count = &meta.fields[0];
        assert_eq!(count.id, 0);
        assert_eq!(count.name, "count");
        assert_eq!(count.offset as usize, offset_of!(Dummy, count));
        assert_eq!(count.size as usize, size_of::<u32>());
        assert_eq!(count.align as usize, align_of::<u32>());
        assert_eq!(count.wire, WireKind::U32);
        assert_eq!(count.flags, FieldFlags::REPLICATE_COLD | FieldFlags::SAVE);
        assert_eq!(count.doc, None);

        let glow = &meta.fields[1];
        assert_eq!(glow.id, 1);
        assert_eq!(glow.name, "glow");
        assert_eq!(glow.offset as usize, offset_of!(Dummy, glow));
        assert_eq!(glow.size as usize, size_of::<f32>());
        assert_eq!(glow.align as usize, align_of::<f32>());
        assert_eq!(glow.wire, WireKind::F32);
        assert_eq!(glow.flags, FieldFlags::NO_INSPECT);
        assert_eq!(glow.doc.as_deref(), Some("Brightness in 0..1."));

        let tag = &meta.fields[2];
        assert_eq!(tag.id, 2);
        assert_eq!(tag.name, "tag");
        assert_eq!(tag.offset as usize, offset_of!(Dummy, tag));
        assert_eq!(tag.size as usize, size_of::<[u8; 4]>());
        assert_eq!(tag.align as usize, align_of::<[u8; 4]>());
        assert_eq!(tag.wire, WireKind::Bytes);
        assert_eq!(tag.flags, FieldFlags::REPLICATE_HOT);
        assert_eq!(tag.doc, None);

        let pos = &meta.fields[3];
        assert_eq!(pos.id, 3);
        assert_eq!(pos.name, "pos");
        assert_eq!(pos.offset as usize, offset_of!(Dummy, pos));
        assert_eq!(pos.size as usize, size_of::<[f32; 3]>());
        assert_eq!(pos.wire, WireKind::Vec3);
        assert_eq!(pos.flags, FieldFlags::empty());

        assert!(meta.field("_pad").is_none(), "skipped field must be absent");
    }

    // `inspect` on a heap-owning type: the generated dump fn must borrow the
    // component instead of copying it.
    #[game_component(inspect, name = "HeapDummy")]
    #[derive(deerpunk_engine_sdk::JsonSchema)]
    struct HeapDummy {
        tags: Vec<String>,
    }

    impl deerpunk_engine_sdk::InspectDump for HeapDummy {
        fn to_inspect_json(&self) -> Value {
            serde_json::json!({ "tags": self.tags })
        }
    }

    #[test]
    fn inspect_dump_accepts_heap_components() {
        assert_eq!(
            <HeapDummy as deerpunk_engine_sdk::InspectDump>::to_inspect_json(&HeapDummy {
                tags: vec!["a".to_owned()],
            }),
            serde_json::json!({ "tags": ["a"] })
        );
    }
}
