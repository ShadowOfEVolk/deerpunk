//! JSON ↔ CBOR for gamelib prefab apply (host passes CBOR across FFI).

use deerpunk_engine_api::{ComponentId, EngineApi, EntityId};

pub use deerpunk_engine_common::prefab::{value_from_cbor, value_to_cbor};

/// Deprecated: use [`crate::init_engine`].
#[inline]
pub fn set_prefab_engine_api(api: &'static EngineApi) {
    crate::init_engine(api);
}

/// Write a component during prefab apply when the type is registered on both worlds.
/// Prefer in-place `get_raw` (StreamIn / updates). Server-only fallback to `set` on first add.
#[inline]
pub fn set_component_copy<T: Copy>(
    api: &EngineApi,
    entity: EntityId,
    component_id: ComponentId,
    value: T,
) {
    if api.client_world.is_alive(entity) {
        if let Some(ptr) = api.client_world.get_raw(entity, component_id) {
            unsafe {
                *(ptr as *mut T) = value;
            }
        }
        return;
    }
    if let Some(ptr) = api.world.get_raw(entity, component_id) {
        unsafe {
            *(ptr as *mut T) = value;
        }
    } else {
        api.world.set(entity, component_id, value);
    }
}

/// Borrow a component for the inspect dump when the type is registered on
/// both worlds. By reference: heap-owning types are not `Copy`.
#[inline]
pub fn component_ptr(
    api: &EngineApi,
    entity: EntityId,
    component_id: ComponentId,
) -> Option<*const std::ffi::c_void> {
    if api.client_world.is_alive(entity) {
        api.client_world.get_raw(entity, component_id)
    } else {
        api.world.get_raw(entity, component_id)
    }
}
