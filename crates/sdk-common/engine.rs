//! Engine-owned component layouts still used by gamelib (until fully migrated).

pub use deerpunk_engine_common::components::{LuaScript, TransformComponent};

/// Engine-owned layouts a gamelib builds against: components, materials, and
/// the asset payload types handed back from `ResourcesApi::register_loader`.
pub use deerpunk_engine_common::{components, material, resource, texture_image};

pub mod physics {
    pub use deerpunk_engine_common::physics::*;
}
