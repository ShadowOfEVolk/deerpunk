//! `v1:lightgrid:*` host tramps (client scope).
//!
//! `ctx` is the `*mut Host` handed to the client gamelib by
//! [`crate::Host::load_client_dll`]; every call runs on the client tick thread.
//! Arguments follow the shared `deerpunk_engine_ffi::lightgrid` ABI, so the
//! gamelib's [`deerpunk_engine_api::lightgrid::LightGridApi`] binds 1:1.

use deerpunk_engine_common::mem::{domain_scope, Domain};
use deerpunk_engine_ffi::lightgrid::{
    LightGridChunkCoord, LightGridConfig, LightGridLayer, LightGridRgb, LightGridSample,
    LightGridSlotUpdate, LIGHTGRID_FILTER_TRILINEAR,
};
use deerpunk_engine_macro as methoddb;

/// Attribute this call's allocations to the light grid heap (`memlist`).
fn grid_scope() -> deerpunk_engine_common::mem::DomainGuard {
    domain_scope(Domain::LightGrid)
}

/// Borrow the host behind a tramp context.
///
/// # Safety
///
/// `ctx` must be the `*mut Host` from `load_client_dll` and valid for the call.
unsafe fn host<'a>(ctx: *mut u8) -> Option<&'a mut crate::Host> {
    (!ctx.is_null()).then(|| &mut *(ctx as *mut crate::Host))
}

/// Borrow an array argument.
///
/// # Safety
///
/// `ptr` must point at `count` valid `T` values (or `count == 0`).
unsafe fn const_slice<'a, T>(ptr: *const T, count: usize) -> Option<&'a [T]> {
    if count == 0 {
        return Some(&[]);
    }
    if ptr.is_null() {
        return None;
    }
    Some(std::slice::from_raw_parts(ptr, count))
}

#[methoddb::export(name = "v1:lightgrid:get_config", scope = ["client"])]
unsafe extern "C" fn lightgrid_get_config(ctx: *mut u8, out: *mut LightGridConfig) -> bool {
    let _m = grid_scope();
    let Some(host) = host(ctx) else {
        return false;
    };
    if out.is_null() {
        return false;
    }
    let Some(client) = host.client_engine.as_ref() else {
        return false;
    };
    *out = client.lightgrid.get_config();
    true
}

#[methoddb::export(name = "v1:lightgrid:sample", scope = ["client"])]
unsafe extern "C" fn lightgrid_sample(
    ctx: *mut u8,
    x: f32,
    y: f32,
    z: f32,
    filter: u32,
    out: *mut LightGridSample,
) -> bool {
    let _m = grid_scope();
    let Some(host) = host(ctx) else {
        return false;
    };
    if out.is_null() || filter > LIGHTGRID_FILTER_TRILINEAR {
        return false;
    }
    let Some(client) = host.client_engine.as_ref() else {
        return false;
    };
    *out = client.lightgrid.sample([x, y, z], filter);
    true
}

#[methoddb::export(name = "v1:lightgrid:set_slot", scope = ["client"])]
unsafe extern "C" fn lightgrid_set_slot(ctx: *mut u8, slot: u32, rgb: LightGridRgb) -> bool {
    let _m = grid_scope();
    let Some(host) = host(ctx) else {
        return false;
    };
    let Some(client) = host.client_engine.as_mut() else {
        return false;
    };
    client.lightgrid.set_slot(slot, rgb)
}

#[methoddb::export(name = "v1:lightgrid:set_slots", scope = ["client"])]
unsafe extern "C" fn lightgrid_set_slots(
    ctx: *mut u8,
    updates: *const LightGridSlotUpdate,
    update_count: usize,
) -> bool {
    let _m = grid_scope();
    let Some(host) = host(ctx) else {
        return false;
    };
    let Some(updates) = const_slice(updates, update_count) else {
        return false;
    };
    let Some(client) = host.client_engine.as_mut() else {
        return false;
    };
    client.lightgrid.set_slots(updates)
}

#[methoddb::export(name = "v1:lightgrid:upload_chunk", scope = ["client"])]
unsafe extern "C" fn lightgrid_upload_chunk(
    ctx: *mut u8,
    coord: LightGridChunkCoord,
    layers: *const LightGridLayer,
    layer_count: usize,
) -> bool {
    let _m = grid_scope();
    let Some(host) = host(ctx) else {
        return false;
    };
    let Some(layers) = const_slice(layers, layer_count) else {
        return false;
    };
    let Some(client) = host.client_engine.as_mut() else {
        return false;
    };
    client.lightgrid.upload_chunk(coord, layers)
}

#[methoddb::export(name = "v1:lightgrid:update_chunk", scope = ["client"])]
unsafe extern "C" fn lightgrid_update_chunk(
    ctx: *mut u8,
    coord: LightGridChunkCoord,
    layers: *const LightGridLayer,
    layer_count: usize,
) -> bool {
    let _m = grid_scope();
    let Some(host) = host(ctx) else {
        return false;
    };
    let Some(layers) = const_slice(layers, layer_count) else {
        return false;
    };
    let Some(client) = host.client_engine.as_mut() else {
        return false;
    };
    client.lightgrid.update_chunk(coord, layers)
}

#[methoddb::export(name = "v1:lightgrid:remove_chunk", scope = ["client"])]
unsafe extern "C" fn lightgrid_remove_chunk(ctx: *mut u8, coord: LightGridChunkCoord) -> bool {
    let _m = grid_scope();
    let Some(host) = host(ctx) else {
        return false;
    };
    let Some(client) = host.client_engine.as_mut() else {
        return false;
    };
    client.lightgrid.remove_chunk(coord)
}

#[methoddb::export(name = "v1:lightgrid:clear", scope = ["client"])]
unsafe extern "C" fn lightgrid_clear(ctx: *mut u8) -> bool {
    let _m = grid_scope();
    let Some(host) = host(ctx) else {
        return false;
    };
    let Some(client) = host.client_engine.as_mut() else {
        return false;
    };
    client.lightgrid.clear()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_api::engine_api::MethodDB;

    /// The gamelib resolves these six names eagerly at `EngineApi::new`; a
    /// missing or non-client-scoped bind is a runtime panic there.
    #[test]
    fn lightgrid_methods_are_registered_for_client() {
        let entries = MethodDB::inventory_entries();
        for name in [
            "v1:lightgrid:get_config",
            "v1:lightgrid:sample",
            "v1:lightgrid:set_slot",
            "v1:lightgrid:set_slots",
            "v1:lightgrid:upload_chunk",
            "v1:lightgrid:update_chunk",
            "v1:lightgrid:remove_chunk",
            "v1:lightgrid:clear",
        ] {
            let entry = entries
                .iter()
                .find(|e| e.name == name)
                .unwrap_or_else(|| panic!("{name} not registered"));
            assert_ne!(
                entry.flags & deerpunk_engine_api::methoddb::SCOPE_CLIENT,
                0,
                "{name} not client-scoped"
            );
        }
    }
}
