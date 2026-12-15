use std::ffi::c_void;

use crate::components::{no_prefab_apply, ComponentRegisterDesc};
use crate::world::WorldProgressSystemFn;
use crate::Resolver;
use crate::{ComponentId, EntityId};

pub use crate::world::WorldProgressSystemFn as ClientWorldProgressSystemFn;

fn resolve(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

/// Client render/prediction world (host `client_engine.world`).
/// Engine ABI surface of `v1:client_world:*`. Same contract as
/// [`crate::world::WorldApiResolved`]: the field types are the single source
/// of truth and `api_table` derives `CLIENT_WORLD_API_ABI` from them.
#[deerpunk_engine_macro::api_table(CLIENT_WORLD_API_ABI)]
pub struct ClientWorldApi {
    ctx: *mut u8,
    // All methods are client-only: a dedicated host omits the namespace, so
    // every field resolves lazily (`None`) and `new` never fails.
    #[api("v1:client_world:get")]
    get_fn: Option<extern "C" fn(*mut u8, u64, u64) -> *mut c_void>,
    #[api("v1:client_world:set")]
    set_fn: Option<extern "C" fn(*mut u8, u64, u64, *const c_void, usize)>,
    #[api("v1:client_world:has")]
    has_fn: Option<extern "C" fn(*mut u8, u64, u64) -> bool>,
    #[api("v1:client_world:get_parent")]
    get_parent_fn: Option<extern "C" fn(*mut u8, u64) -> u64>,
    #[api("v1:client_world:set_parent")]
    set_parent_fn: Option<extern "C" fn(*mut u8, u64, u64, i32)>,
    #[api("v1:client_world:spawn")]
    spawn_fn: Option<extern "C" fn(*mut u8) -> u64>,
    #[api("v1:client_world:spawn_prefab")]
    spawn_prefab_fn: Option<extern "C" fn(*mut u8, *const u8, usize) -> u64>,
    #[api("v1:client_world:destroy")]
    destroy_fn: Option<extern "C" fn(*mut u8, u64)>,
    #[api("v1:client_world:remove")]
    remove_fn: Option<extern "C" fn(*mut u8, u64, u64)>,
    #[api("v1:client_world:is_alive")]
    is_alive_fn: Option<extern "C" fn(*mut u8, u64) -> bool>,
    #[api("v1:client_world:component_register")]
    component_register_fn: Option<extern "C" fn(*mut u8, *const ComponentRegisterDesc) -> u64>,
    #[api("v1:client_world:query")]
    query_fn: Option<
        extern "C" fn(*mut u8, *const u64, usize, *const u64, usize, *mut u64, usize) -> usize,
    >,
    #[api("v1:client_world:register_observer")]
    register_observer_fn: Option<extern "C" fn(*mut u8, *mut u8, usize, u32, u64) -> i32>,
    #[api("v1:client_world:system_register")]
    system_register_fn: Option<
        extern "C" fn(
            *mut u8,
            *const u8,
            usize,
            *const u8,
            usize,
            WorldProgressSystemFn,
            *mut c_void,
            f32,
        ) -> u64,
    >,
    #[api("v1:client_world:system_set_interval")]
    system_set_interval_fn: Option<extern "C" fn(*mut u8, u64, f32) -> i32>,
    #[api("v1:client_world:system_set_stage")]
    system_set_stage_fn: Option<extern "C" fn(*mut u8, u64, *const u8, usize) -> i32>,
}

unsafe impl Send for ClientWorldApi {}
unsafe impl Sync for ClientWorldApi {}

impl ClientWorldApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        fn erase<T: Copy>(r: Resolver, name: &str) -> Option<T> {
            resolve(r, name).map(|p| unsafe { crate::fn_from_erased(p) })
        }
        Self {
            ctx,
            get_fn: erase(r, "v1:client_world:get"),
            set_fn: erase(r, "v1:client_world:set"),
            has_fn: erase(r, "v1:client_world:has"),
            get_parent_fn: erase(r, "v1:client_world:get_parent"),
            set_parent_fn: erase(r, "v1:client_world:set_parent"),
            spawn_fn: erase(r, "v1:client_world:spawn"),
            spawn_prefab_fn: erase(r, "v1:client_world:spawn_prefab"),
            destroy_fn: erase(r, "v1:client_world:destroy"),
            remove_fn: erase(r, "v1:client_world:remove"),
            is_alive_fn: erase(r, "v1:client_world:is_alive"),
            component_register_fn: erase(r, "v1:client_world:component_register"),
            query_fn: erase(r, "v1:client_world:query"),
            register_observer_fn: erase(r, "v1:client_world:register_observer"),
            system_register_fn: erase(r, "v1:client_world:system_register"),
            system_set_interval_fn: erase(r, "v1:client_world:system_set_interval"),
            system_set_stage_fn: erase(r, "v1:client_world:system_set_stage"),
        }
    }

    /// Flecs system on the client world. `run` receives each matching table.
    /// Component columns are `fields[term]` in query order and live only for that call.
    pub fn system_register(
        &self,
        name: &str,
        query: &str,
        run: WorldProgressSystemFn,
        user_data: *mut c_void,
        interval_secs: f32,
    ) -> u64 {
        (crate::optional_fn(&self.system_register_fn, "v1:client_world:system_register"))(
            self.ctx,
            name.as_ptr(),
            name.len(),
            query.as_ptr(),
            query.len(),
            run,
            user_data,
            interval_secs,
        )
    }

    pub fn system_set_interval(&self, system_id: u64, interval_secs: f32) {
        let _ = (crate::optional_fn(
            &self.system_set_interval_fn,
            "v1:client_world:system_set_interval",
        ))(self.ctx, system_id, interval_secs);
    }

    /// Move a client system onto a named phase (`renderer.prepare` runs after extract).
    pub fn system_set_stage(&self, system_id: u64, stage: &str) -> i32 {
        (crate::optional_fn(
            &self.system_set_stage_fn,
            "v1:client_world:system_set_stage",
        ))(self.ctx, system_id, stage.as_ptr(), stage.len())
    }

    /// Flecs observer on the client world. `events`: bit0 OnAdd, bit1 OnSet.
    pub fn register_observer(
        &self,
        query: &str,
        on_add: bool,
        on_set: bool,
        callback: extern "C" fn(u64),
    ) -> bool {
        let mut flags = 0u32;
        if on_add {
            flags |= 1;
        }
        if on_set {
            flags |= 2;
        }
        let cb_ptr: u64 = callback as u64;
        (crate::optional_fn(
            &self.register_observer_fn,
            "v1:client_world:register_observer",
        ))(
            self.ctx,
            query.as_ptr() as *mut u8,
            query.len(),
            flags,
            cb_ptr,
        ) != 0
    }

    pub fn spawn(&self) -> EntityId {
        (crate::optional_fn(&self.spawn_fn, "v1:client_world:spawn"))(self.ctx)
    }

    /// Spawn `{gamedir}/prefabs/{name}.prefab` into the client world
    /// (prefab appliers run host-side). `0` on failure.
    pub fn spawn_prefab(&self, name: &str) -> Result<EntityId, String> {
        let bytes = name.as_bytes();
        let id = (crate::optional_fn(&self.spawn_prefab_fn, "v1:client_world:spawn_prefab"))(
            self.ctx,
            bytes.as_ptr(),
            bytes.len(),
        );
        if id == 0 {
            Err(format!("spawn_prefab '{name}' failed"))
        } else {
            Ok(id)
        }
    }

    pub fn destroy(&self, entity: EntityId) {
        (crate::optional_fn(&self.destroy_fn, "v1:client_world:destroy"))(self.ctx, entity);
    }

    pub fn remove(&self, entity: EntityId, comp: ComponentId) {
        deerpunk_engine_common::ecs_validate::assert_component_id(comp, "ClientWorldApi::remove");
        (crate::optional_fn(&self.remove_fn, "v1:client_world:remove"))(self.ctx, entity, comp);
    }

    pub fn is_alive(&self, entity: EntityId) -> bool {
        (crate::optional_fn(&self.is_alive_fn, "v1:client_world:is_alive"))(self.ctx, entity)
    }

    pub fn has(&self, entity: EntityId, comp: ComponentId) -> bool {
        deerpunk_engine_common::ecs_validate::assert_component_id(comp, "ClientWorldApi::has");
        (crate::optional_fn(&self.has_fn, "v1:client_world:has"))(self.ctx, entity, comp)
    }

    /// Native flecs parent of `entity`, if any (`(ChildOf, _)` pair target).
    pub fn get_parent(&self, entity: EntityId) -> Option<EntityId> {
        let parent = (crate::optional_fn(&self.get_parent_fn, "v1:client_world:get_parent"))(
            self.ctx, entity,
        );
        if parent == 0 {
            None
        } else {
            Some(parent)
        }
    }

    /// Set or replace the native `(ChildOf, parent)` pair; `None` detaches.
    /// Public API stays ergonomic; the tramp takes `i32` (`has_parent`).
    pub fn set_parent(&self, child: EntityId, parent: Option<EntityId>) {
        let (parent, has_parent) = match parent {
            Some(p) => (p, true),
            None => (0, false),
        };
        (crate::optional_fn(&self.set_parent_fn, "v1:client_world:set_parent"))(
            self.ctx,
            child,
            parent,
            has_parent as i32,
        );
    }

    pub fn get<T: Copy>(&self, entity: EntityId, comp: ComponentId) -> Option<T> {
        deerpunk_engine_common::ecs_validate::assert_component_id(comp, "ClientWorldApi::get");
        let ptr = (crate::optional_fn(&self.get_fn, "v1:client_world:get"))(self.ctx, entity, comp);
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { std::ptr::read_unaligned(ptr as *const T) })
        }
    }

    pub fn get_raw(&self, entity: EntityId, comp: ComponentId) -> Option<*const c_void> {
        let ptr = (crate::optional_fn(&self.get_fn, "v1:client_world:get"))(self.ctx, entity, comp);
        if ptr.is_null() {
            None
        } else {
            Some(ptr as *const c_void)
        }
    }

    pub fn set_raw(&self, entity: EntityId, comp: ComponentId, ptr: *const c_void, size: usize) {
        deerpunk_engine_common::ecs_validate::assert_component_id(comp, "ClientWorldApi::set_raw");
        deerpunk_engine_common::ecs_validate::assert_set_payload(size, "ClientWorldApi::set_raw");
        if ptr.is_null() {
            panic!("ClientWorldApi::set_raw: null data pointer");
        }
        (crate::optional_fn(&self.set_fn, "v1:client_world:set"))(
            self.ctx, entity, comp, ptr, size,
        );
    }

    pub fn set<T>(&self, entity: EntityId, comp: ComponentId, value: T) {
        deerpunk_engine_common::ecs_validate::assert_component_id(comp, "ClientWorldApi::set");
        let size = std::mem::size_of::<T>();
        deerpunk_engine_common::ecs_validate::assert_set_payload(size, "ClientWorldApi::set");
        let ptr = &value as *const T as *const c_void;
        let size = std::mem::size_of::<T>();
        self.set_raw(entity, comp, ptr, size);
        // Host `v1:client_world:set` clones `Arc` fields for heap-owning components; stack `value` drops here.
    }

    pub fn component_register(&self, desc: &ComponentRegisterDesc) -> Result<ComponentId, String> {
        let id = (crate::optional_fn(
            &self.component_register_fn,
            "v1:client_world:component_register",
        ))(self.ctx, desc);
        if id == 0 {
            Err("client component_register returned 0 (see host log / panic above)".into())
        } else {
            Ok(id)
        }
    }

    pub fn register_component(
        &self,
        name: &str,
        size: usize,
        align: usize,
    ) -> Result<ComponentId, String> {
        if size == 0 {
            return Err(format!(
                "register_component \"{name}\": size must be > 0 \
                 (zero-sized types need at least one byte, e.g. `_tag: u8`)"
            ));
        }
        let desc =
            ComponentRegisterDesc::new(name, size, align, std::ptr::null_mut(), no_prefab_apply());
        self.component_register(&desc)
    }

    pub fn query(&self, require: &[ComponentId], exclude: &[ComponentId]) -> Vec<EntityId> {
        let mut buf = Vec::new();
        self.query_into(require, exclude, &mut buf);
        buf
    }

    /// Reuse caller-owned space for repeated queries, with the same cap as `query`.
    pub fn query_into(
        &self,
        require: &[ComponentId],
        exclude: &[ComponentId],
        buf: &mut Vec<EntityId>,
    ) {
        let max = 16384;
        buf.clear();
        buf.reserve(max);
        let count = (crate::optional_fn(&self.query_fn, "v1:client_world:query"))(
            self.ctx,
            require.as_ptr(),
            require.len(),
            exclude.as_ptr(),
            exclude.len(),
            buf.as_mut_ptr(),
            max,
        );
        // SAFETY: the host writes `count` consecutive ids, bounded by the supplied capacity.
        unsafe { buf.set_len(count.min(max)) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    static SET_PARENT_CALLS: std::sync::Mutex<Vec<(u64, u64, i32)>> =
        std::sync::Mutex::new(Vec::new());

    extern "C" fn fake_set_parent(_ctx: *mut u8, child: u64, parent: u64, has_parent: i32) {
        SET_PARENT_CALLS
            .lock()
            .unwrap()
            .push((child, parent, has_parent));
    }

    extern "C" fn noop() {}

    extern "C" fn resolve(name: *const u8, len: usize) -> *const () {
        let name = unsafe { std::slice::from_raw_parts(name, len) };
        if name == b"v1:client_world:set_parent" {
            fake_set_parent as *const ()
        } else {
            noop as *const ()
        }
    }

    /// Issue #6: attach and detach must go through the MethodDB boundary with
    /// the generated i32 `has_parent` ABI.
    #[test]
    fn set_parent_attach_detach_crosses_the_boundary() {
        SET_PARENT_CALLS.lock().unwrap().clear();
        let api = ClientWorldApi::new(std::ptr::null_mut::<u8>(), resolve);
        api.set_parent(7, Some(9));
        api.set_parent(7, None);
        assert_eq!(
            *SET_PARENT_CALLS.lock().unwrap(),
            vec![(7, 9, 1), (7, 0, 0)]
        );
    }
}
