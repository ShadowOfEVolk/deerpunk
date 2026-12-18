use std::ffi::c_void;

use crate::components::{no_prefab_apply, ComponentRegisterDesc};
use crate::Resolver;

pub type EntityId = u64;
pub type ComponentId = u64;

/// `v1:world:system_register` callback. One call per matching Flecs table.
/// `fields[term]` is the column for query term `term`. Row `i` starts at
/// `fields[term] + i * sizes[term]`. Pointers are valid only for the call.
/// `v1:world:query_execute` callback. One row per matching entity.
pub type WorldQueryCallback = extern "C" fn(u64, *const *const c_void, usize, *mut c_void);

pub type WorldProgressSystemFn = extern "C" fn(
    entities: *const u64,
    count: u32,
    fields: *const *const c_void,
    field_count: u32,
    sizes: *const usize,
    dt: f32,
    user_data: *mut c_void,
);

fn resolve(r: Resolver, name: &str) -> *const () {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        panic!("[engine-api] unresolved method: {}", name);
    }
    ptr
}

/// Engine ABI surface of `v1:world:*`. The field types are the single source
/// of truth: `api_table` derives `WORLD_API_ABI` from them at compile time
/// and the engine-host test `api_abi_matches_generated_trampolines` checks
/// that list against the macro-generated trampoline signatures.
/// `()`-returning binds return an i32 status in the tramp.
#[deerpunk_engine_macro::api_table(WORLD_API_ABI)]
pub struct WorldApiResolved {
    ctx: *mut u8,
    #[api("v1:world:get")]
    get_fn: extern "C" fn(*mut u8, u64, u64) -> *mut c_void,
    #[api("v1:world:set")]
    set_fn: extern "C" fn(*mut u8, u64, u64, *const c_void, usize),
    #[api("v1:world:has")]
    has_fn: extern "C" fn(*mut u8, u64, u64) -> bool,
    #[api("v1:world:is_alive")]
    is_alive_fn: extern "C" fn(*mut u8, u64) -> bool,
    #[api("v1:world:remove")]
    remove_fn: extern "C" fn(*mut u8, u64, u64),
    #[api("v1:world:spawn")]
    spawn_fn: extern "C" fn(*mut u8) -> u64,
    #[api("v1:world:destroy")]
    destroy_fn: extern "C" fn(*mut u8, u64),
    #[api("v1:world:destroy_deferred")]
    destroy_deferred_fn: extern "C" fn(*mut u8, u64),
    #[api("v1:world:clear")]
    clear_fn: extern "C" fn(*mut u8),
    #[api("v1:world:query")]
    query_fn:
        extern "C" fn(*mut u8, *const u64, usize, *const u64, usize, *mut u64, usize) -> usize,
    #[api("v1:world:query_count")]
    query_count_fn: extern "C" fn(*mut u8, *const u64, usize, *const u64, usize) -> usize,
    #[api("v1:world:query_matches")]
    query_matches_fn: extern "C" fn(*mut u8, u64, *const u64, usize, *const u64, usize) -> bool,
    #[api("v1:world:query_prepare")]
    query_prepare_fn: extern "C" fn(*mut u8, *const u8, usize) -> u32,
    #[api("v1:world:query_execute")]
    query_execute_fn: extern "C" fn(*mut u8, u32, WorldQueryCallback, *mut c_void),
    #[api("v1:world:spawn_prefab")]
    spawn_prefab_fn: extern "C" fn(*mut u8, *const u8, usize) -> u64,
    #[api("v1:world:component_register")]
    component_register_fn: extern "C" fn(*mut u8, *const ComponentRegisterDesc) -> u64,
    #[api("v1:world:system_register")]
    system_register_fn: extern "C" fn(
        *mut u8,
        *const u8,
        usize,
        *const u8,
        usize,
        WorldProgressSystemFn,
        *mut c_void,
        f32,
    ) -> u64,
    #[api("v1:world:system_set_interval")]
    system_set_interval_fn: extern "C" fn(*mut u8, u64, f32) -> i32,
    #[api("v1:world:system_set_stage")]
    system_set_stage_fn: extern "C" fn(*mut u8, u64, *const u8, usize) -> i32,
    #[api("v1:world:set_entity_name")]
    set_entity_name_fn: extern "C" fn(*mut u8, u64, *const u8, usize),
    #[api("v1:world:spawn_child")]
    spawn_child_fn: extern "C" fn(*mut u8, u64) -> u64,
    #[api("v1:world:set_parent")]
    set_parent_fn: extern "C" fn(*mut u8, u64, u64, i32),
    /// Frees a value buffer the engine allocated for a `get`/query callback
    /// (host-owned; declared so the ABI contract covers it).
    #[allow(dead_code)]
    #[api("v1:world:free_value")]
    free_value_fn: extern "C" fn(*mut u8, *mut c_void),
}

unsafe impl Send for WorldApiResolved {}
unsafe impl Sync for WorldApiResolved {}

impl WorldApiResolved {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            get_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:get")) },
            set_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:set")) },
            has_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:has")) },
            is_alive_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:is_alive")) },
            remove_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:remove")) },
            spawn_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:spawn")) },
            destroy_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:destroy")) },
            destroy_deferred_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:world:destroy_deferred"))
            },
            clear_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:clear")) },
            query_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:query")) },
            query_count_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:query_count")) },
            query_matches_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:world:query_matches"))
            },
            query_prepare_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:world:query_prepare"))
            },
            query_execute_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:world:query_execute"))
            },
            spawn_prefab_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:spawn_prefab")) },
            component_register_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:world:component_register"))
            },
            system_register_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:world:system_register"))
            },
            system_set_interval_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:world:system_set_interval"))
            },
            system_set_stage_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:world:system_set_stage"))
            },
            set_entity_name_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:world:set_entity_name"))
            },
            spawn_child_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:spawn_child")) },
            set_parent_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:set_parent")) },
            free_value_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:world:free_value")) },
        }
    }

    pub fn get_raw(&self, entity: EntityId, comp: ComponentId) -> Option<*const c_void> {
        let ptr = (self.get_fn)(self.ctx, entity, comp);
        if ptr.is_null() {
            None
        } else {
            Some(ptr as *const c_void)
        }
    }

    pub fn get<T: Copy>(&self, entity: EntityId, comp: ComponentId) -> Option<T> {
        let ptr = (self.get_fn)(self.ctx, entity, comp);
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { std::ptr::read_unaligned(ptr as *const T) })
        }
    }

    pub fn set_raw(&self, entity: EntityId, comp: ComponentId, ptr: *const c_void, size: usize) {
        (self.set_fn)(self.ctx, entity, comp, ptr, size);
    }

    pub fn set<T>(&self, entity: EntityId, comp: ComponentId, value: T) {
        let ptr = &value as *const T as *const c_void;
        let size = std::mem::size_of::<T>();
        (self.set_fn)(self.ctx, entity, comp, ptr, size);
        std::mem::forget(value);
    }

    /// Checks the full server entity ID, including its generation, without reading components.
    pub fn is_alive(&self, entity: EntityId) -> bool {
        (self.is_alive_fn)(self.ctx, entity)
    }

    pub fn has(&self, entity: EntityId, comp: ComponentId) -> bool {
        (self.has_fn)(self.ctx, entity, comp)
    }

    pub fn remove(&self, entity: EntityId, comp: ComponentId) {
        (self.remove_fn)(self.ctx, entity, comp);
    }

    pub fn spawn(&self) -> EntityId {
        (self.spawn_fn)(self.ctx)
    }

    pub fn destroy(&self, entity: EntityId) {
        (self.destroy_fn)(self.ctx, entity);
    }

    /// Queue destroy until after the current `ecs_progress` (see engine [`World::simulate`]).
    pub fn destroy_deferred(&self, entity: EntityId) {
        (self.destroy_deferred_fn)(self.ctx, entity);
    }

    pub fn clear(&self) {
        (self.clear_fn)(self.ctx);
    }

    /// Like [`query`](Self::query), but into a caller-owned buffer: clears `out`,
    /// writes the matching entities, and only reallocates when `out` has less than
    /// the 4096-entity clamp capacity. Returns how many entities were written.
    pub fn query_into(
        &self,
        require: &[ComponentId],
        exclude: &[ComponentId],
        out: &mut Vec<EntityId>,
    ) -> usize {
        // Same 4096-entity clamp as `query`; a buffer of that capacity never grows again.
        const MAX: usize = 4096;
        out.clear();
        if out.capacity() < MAX {
            out.reserve(MAX);
        }
        let written = (self.query_fn)(
            self.ctx,
            require.as_ptr(),
            require.len(),
            exclude.as_ptr(),
            exclude.len(),
            out.as_mut_ptr(),
            MAX,
        );
        // `query_fn` wrote `written` initialized `u64`s into the spare capacity.
        unsafe { out.set_len(written) };
        written
    }

    pub fn query(&self, require: &[ComponentId], exclude: &[ComponentId]) -> Vec<EntityId> {
        let mut v = Vec::new();
        let n = self.query_into(require, exclude, &mut v);
        v.truncate(n);
        v
    }

    pub fn query_count(&self, require: &[ComponentId], exclude: &[ComponentId]) -> usize {
        (self.query_count_fn)(
            self.ctx,
            require.as_ptr(),
            require.len(),
            exclude.as_ptr(),
            exclude.len(),
        )
    }

    pub fn query_matches(
        &self,
        entity: EntityId,
        require: &[ComponentId],
        exclude: &[ComponentId],
    ) -> bool {
        (self.query_matches_fn)(
            self.ctx,
            entity,
            require.as_ptr(),
            require.len(),
            exclude.as_ptr(),
            exclude.len(),
        )
    }

    pub fn component_register(&self, desc: &ComponentRegisterDesc) -> Result<ComponentId, String> {
        let id = (self.component_register_fn)(self.ctx, desc);
        if id == 0 {
            Err("component_register failed".into())
        } else {
            Ok(id)
        }
    }

    /// Register component type (no prefab applier).
    pub fn register_component(
        &self,
        name: &str,
        size: usize,
        align: usize,
    ) -> Result<ComponentId, String> {
        let desc =
            ComponentRegisterDesc::new(name, size, align, std::ptr::null_mut(), no_prefab_apply());
        self.component_register(&desc)
    }

    pub fn query_prepare(&self, expression: &str) -> u32 {
        (self.query_prepare_fn)(self.ctx, expression.as_ptr(), expression.len())
    }

    pub fn query_execute(
        &self,
        query_id: u32,
        callback: extern "C" fn(u64, *const *const c_void, usize, *mut c_void),
        ctx: *mut c_void,
    ) {
        (self.query_execute_fn)(self.ctx, query_id, callback, ctx);
    }

    /// Register a Flecs system (runs during host `ecs_progress` / OnUpdate).
    /// `run` is called once per matching table. `fields[term]` is that query term's column.
    /// `interval_secs`: Flecs `ecs_system_desc_t::interval` (0 = every progress step).
    pub fn system_register(
        &self,
        name: &str,
        query: &str,
        run: WorldProgressSystemFn,
        user_data: *mut c_void,
        interval_secs: f32,
    ) -> u64 {
        (self.system_register_fn)(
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

    /// Set the entity display name: `EntityName` component + native flecs name
    /// (`ecs_set_name`), so inspector row name resolution sees it immediately.
    pub fn set_entity_name(&self, entity: EntityId, name: &str) {
        (self.set_entity_name_fn)(self.ctx, entity, name.as_ptr(), name.len());
    }

    /// Spawn an entity as a child of `parent` (native flecs `(ChildOf, parent)` pair).
    pub fn spawn_child(&self, parent: EntityId) -> EntityId {
        (self.spawn_child_fn)(self.ctx, parent)
    }

    /// Set or replace the native `(ChildOf, parent)` pair; `None` detaches.
    /// Public API stays ergonomic; the tramp takes `i32` (`has_parent`).
    pub fn set_parent(&self, child: EntityId, parent: Option<EntityId>) {
        let (parent, has_parent) = match parent {
            Some(p) => (p, true),
            None => (0, false),
        };
        (self.set_parent_fn)(self.ctx, child, parent, has_parent as i32);
    }

    pub fn system_set_interval(&self, system_id: u64, interval_secs: f32) {
        let _ = (self.system_set_interval_fn)(self.ctx, system_id, interval_secs);
    }

    /// Move a system registered with [`Self::system_register`] onto a named phase.
    /// `renderer.prepare` runs after scene extract, not inside `ecs_progress`.
    pub fn system_set_stage(&self, system_id: u64, stage: &str) -> i32 {
        (self.system_set_stage_fn)(self.ctx, system_id, stage.as_ptr(), stage.len())
    }

    /// Spawn `{gamedir}/prefabs/{name}.prefab` into the server world.
    pub fn spawn_prefab(&self, name: &str) -> Result<EntityId, String> {
        let bytes = name.as_bytes();
        let id = (self.spawn_prefab_fn)(self.ctx, bytes.as_ptr(), bytes.len());
        if id == 0 {
            Err(format!("spawn_prefab failed: {name}"))
        } else {
            Ok(id)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fake host world backing `ctx` for the query binding.
    struct FakeWorld {
        entities: Vec<u64>,
    }

    extern "C" fn noop() {}

    extern "C" fn fake_query(
        ctx: *mut u8,
        _require: *const u64,
        _require_len: usize,
        exclude: *const u64,
        exclude_len: usize,
        out: *mut u64,
        max: usize,
    ) -> usize {
        let world = unsafe { &*(ctx as *const FakeWorld) };
        let exclude = if exclude.is_null() {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(exclude, exclude_len) }
        };
        if out.is_null() {
            return 0;
        }
        let mut written = 0usize;
        for &entity in &world.entities {
            if written >= max {
                break;
            }
            if exclude.contains(&entity) {
                continue;
            }
            unsafe { *out.add(written) = entity };
            written += 1;
        }
        written
    }

    /// Records `(child, parent, has_parent)` calls through the boundary.
    static SET_PARENT_CALLS: std::sync::Mutex<Vec<(u64, u64, i32)>> =
        std::sync::Mutex::new(Vec::new());

    extern "C" fn fake_set_parent(_ctx: *mut u8, child: u64, parent: u64, has_parent: i32) {
        SET_PARENT_CALLS
            .lock()
            .unwrap()
            .push((child, parent, has_parent));
    }

    extern "C" fn resolve(name: *const u8, len: usize) -> *const () {
        let name = unsafe { std::slice::from_raw_parts(name, len) };
        if name == b"v1:world:query" {
            fake_query as *const ()
        } else if name == b"v1:world:set_parent" {
            fake_set_parent as *const ()
        } else {
            noop as *const ()
        }
    }

    fn api(world: &mut FakeWorld) -> WorldApiResolved {
        WorldApiResolved::new(world as *mut FakeWorld as *mut u8, resolve)
    }

    #[test]
    fn query_into_matches_query() {
        let mut world = FakeWorld {
            entities: (0..10u64).map(|i| i * 2 + 1).collect(),
        };
        let api = api(&mut world);
        let combos: [(&[u64], &[u64]); 4] = [
            (&[], &[]),
            (&[1, 2], &[]),
            (&[], &[3, 5, 7]),
            (&[1], &[3, 9]),
        ];
        for (require, exclude) in combos {
            let mut out = Vec::new();
            let n = api.query_into(require, exclude, &mut out);
            assert_eq!(n, out.len());
            assert_eq!(out, api.query(require, exclude));
        }
    }

    /// Issue #6: attach and detach must go through the MethodDB boundary with
    /// the generated i32 `has_parent` ABI.
    #[test]
    fn set_parent_attach_detach_crosses_the_boundary() {
        SET_PARENT_CALLS.lock().unwrap().clear();
        let mut world = FakeWorld {
            entities: Vec::new(),
        };
        let api = api(&mut world);
        api.set_parent(7, Some(9));
        api.set_parent(7, None);
        assert_eq!(
            *SET_PARENT_CALLS.lock().unwrap(),
            vec![(7, 9, 1), (7, 0, 0)]
        );
    }

    #[test]
    fn query_into_does_not_reallocate_a_warm_buffer() {
        let mut world = FakeWorld {
            entities: (1..=5).collect(),
        };
        let api = api(&mut world);
        let mut out = Vec::new();
        assert_eq!(api.query_into(&[], &[], &mut out), 5);
        let cap = out.capacity();
        assert_eq!(cap, 4096, "cold buffer grows to the clamp once");
        for _ in 0..3 {
            assert_eq!(api.query_into(&[], &[], &mut out), 5);
            assert_eq!(out.capacity(), cap);
        }
    }

    #[test]
    fn query_into_truncates_at_the_clamp() {
        let mut world = FakeWorld {
            entities: (0..5000u64).collect(),
        };
        let api = api(&mut world);
        let mut out = Vec::new();
        let n = api.query_into(&[], &[], &mut out);
        assert_eq!(n, 4096);
        assert_eq!(out.len(), 4096);
        assert_eq!(out[0], 0);
        assert_eq!(out[4095], 4095);
        assert_eq!(api.query(&[], &[]).len(), 4096);
    }
}
