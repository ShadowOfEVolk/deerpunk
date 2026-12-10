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
        let id = Self::slot().get().copied().unwrap_or(id);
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
    deerpunk_engine_common::components::CameraComponent = "CameraComponent",
    deerpunk_engine_common::physics::CharacterController = "CharacterController",
    deerpunk_engine_common::components::Mesh3D = "Mesh3D",
    deerpunk_engine_common::components::Sprite3D = "Sprite3D",
    deerpunk_engine_common::components::NetworkEntity = "NetworkEntity",
    deerpunk_engine_common::components::SkinnedMesh3D = "SkinnedMesh3D",
    deerpunk_engine_common::components::AnimationPlayer = "AnimationPlayer",
    deerpunk_engine_common::components::AnimParams = "AnimParams",
    deerpunk_engine_common::components::PoseOverride = "PoseOverride",
    deerpunk_engine_common::components::PointLight = "PointLight",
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
}
