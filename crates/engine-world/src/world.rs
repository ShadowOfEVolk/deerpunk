use std::any::TypeId;
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{c_void, CStr, CString};
use std::path::Path;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, Once, OnceLock};

use flecs_ecs_sys::{self as sys};
use serde_json::Value;

use crate::component_inspect::{
    schema_cbor, ComponentInspectDumpFn, ComponentInspectRegistry, NativeInspectDumpFn,
};
use crate::layout_meta::{decode as decode_layout_meta, layout_to_json_schema, LayoutMetaRegistry};
use crate::prefab::value_to_cbor;

pub static SEPARATOR: &CStr = c".";
pub use deerpunk_engine_ffi::{ComponentId, EntityId, PrefabComponentApplyFn};

pub type SystemId = u64;

#[derive(Clone, Copy)]
struct StageSlot {
    phase: u64,
    /// Systems with `(DependsOn, phase)`.
    query: *mut sys::ecs_query_t,
}

struct StageTable {
    by_name: HashMap<String, StageSlot>,
    system_phase: HashMap<u64, u64>,
}
pub type QueryId = usize;

pub struct ComponentDescriptor {
    pub name: String,
    pub size: usize,
    pub align: usize,
    pub prefab_apply_user: *mut c_void,
    pub prefab_apply: Option<PrefabComponentApplyFn>,
    /// JSON Schema bytes (CBOR-encoded JSON).
    pub inspect_schema_cbor: Vec<u8>,
    pub inspect_dump_user: *mut c_void,
    pub inspect_dump_native: Option<NativeInspectDumpFn>,
    pub inspect_dump_ffi: Option<ComponentInspectDumpFn>,
    /// DPK1 layout metadata blob ([`crate::layout_meta::encode`]).
    pub layout_meta: Vec<u8>,
}

/// Host/engine prefab apply (JSON `Value` from prefab file).
pub type NativePrefabApplyFn = fn(
    &World,
    &mut deerpunk_engine_resource::MeshRegistry,
    &Path,
    &deerpunk_engine_resource::ResourceManager,
    EntityId,
    ComponentId,
    &Value,
) -> Result<(), String>;

#[derive(Clone, Copy)]
enum PrefabApplierKind {
    Native(NativePrefabApplyFn),
    Ffi {
        user: *mut c_void,
        apply: PrefabComponentApplyFn,
    },
}

#[derive(Clone, Copy)]
struct PrefabApplier {
    component_id: ComponentId,
    /// Flecs storage size (FFI gamelib prefab apply uses this for first add).
    component_size: usize,
    kind: PrefabApplierKind,
}

/// Callback for a system or observer. `entities` has `count` ids. `dt` is 0 for observers.
pub type EcsCallback =
    extern "C-unwind" fn(entities: *const EntityId, count: u32, dt: f32, ctx: *mut c_void);

#[derive(Clone, Copy)]
pub enum SystemSchedule {
    /// Not part of `ecs_progress`. Run with [`World::run_system`].
    Manual,
    /// Runs inside [`World::simulate`].
    OnUpdate,
}

#[derive(Clone, Copy)]
pub enum WatchEvent {
    OnAdd,
    OnSet,
    OnRemove,
}

/// Per-entity revision counters for the inspector delta protocol.
///
/// Written only by the wildcard component observer ([`World::new`] registers
/// it, [`revision_observer_bridge`] bumps); host code only reads through
/// [`World::entity_rev`]. The observer holds an `Arc` handle to this state so
/// the callback never re-enters `World` or any host API from inside Flecs.
struct EntityRevisions {
    /// Monotonic across all entities so a revision uniquely orders writes
    /// even when entity ids are recycled.
    counter: AtomicU64,
    revs: Mutex<HashMap<EntityId, u64>>,
}

impl EntityRevisions {
    fn bump_all(&self, entities: &[EntityId]) {
        let mut revs = self.revs.lock().expect("entity revision map");
        for &entity in entities {
            let next = self.counter.fetch_add(1, Ordering::Relaxed) + 1;
            revs.insert(entity, next);
        }
    }

    fn get(&self, entity: EntityId) -> Option<u64> {
        self.revs
            .lock()
            .expect("entity revision map")
            .get(&entity)
            .copied()
    }

    fn remove(&self, entity: EntityId) {
        self.revs
            .lock()
            .expect("entity revision map")
            .remove(&entity);
    }
}

/// Flecs observer bridge: bump the revision of every entity in the event
/// batch (add / set / remove of any component, including pairs).
extern "C-unwind" fn revision_observer_bridge(
    entities: *const EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || ctx.is_null() || count == 0 {
        return;
    }
    let revs = unsafe { &*(ctx as *const EntityRevisions) };
    let batch = unsafe { std::slice::from_raw_parts(entities, count as usize) };
    revs.bump_all(batch);
}

/// Structural events the world-transform sync must see: `(ChildOf, _)`
/// add/remove and [`TransformComponent`](deerpunk_engine_common::components::TransformComponent)
/// add/remove. Flecs' per-table change flags already cover the moved row
/// itself; this buffer exists so the sync can additionally re-derive rows
/// whose pose changed without any write to their tables — descendants of a
/// parent that lost its transform.
struct TransformInvalidations {
    pending: Mutex<Vec<EntityId>>,
}

impl TransformInvalidations {
    fn push_batch(&self, batch: &[EntityId]) {
        self.pending
            .lock()
            .expect("transform invalidation buffer")
            .extend_from_slice(batch);
    }

    fn take(&self) -> Vec<EntityId> {
        std::mem::take(&mut self.pending.lock().expect("transform invalidation buffer"))
    }
}

/// Observer bridge for [`World::ensure_transform_invalidation_observers`]:
/// appends the event batch to the sync-owned buffer. Touches only the
/// [`TransformInvalidations`] state behind the observer handle — never the
/// `World` or host code (observers run inside Flecs operations).
extern "C-unwind" fn transform_invalidation_bridge(
    entities: *const EntityId,
    count: u32,
    _dt: f32,
    ctx: *mut c_void,
) {
    if entities.is_null() || ctx.is_null() || count == 0 {
        return;
    }
    let pending = unsafe { &*(ctx as *const TransformInvalidations) };
    let batch = unsafe { std::slice::from_raw_parts(entities, count as usize) };
    pending.push_batch(batch);
}

enum Callback {
    Batch(EcsCallback),
    Component(fn(&[EntityId], ComponentId, *mut c_void)),
}

struct CallbackSlot {
    _name: CString,
    _query: CString,
    cb: Callback,
    ctx: *mut c_void,
}

unsafe extern "C-unwind" fn callback_bridge(it: *mut sys::ecs_iter_t) {
    unsafe {
        if it.is_null() {
            return;
        }
        let it_ref = &*it;
        if it_ref.ctx.is_null() || it_ref.count <= 0 {
            return;
        }
        let slot = &*(it_ref.ctx as *const CallbackSlot);
        match slot.cb {
            Callback::Batch(cb) => cb(
                it_ref.entities,
                it_ref.count as u32,
                it_ref.delta_time,
                slot.ctx,
            ),
            Callback::Component(cb) => {
                // SAFETY: Flecs owns the non-empty event batch for this call.
                let entities = std::slice::from_raw_parts(it_ref.entities, it_ref.count as usize);
                cb(entities, it_ref.event_id, slot.ctx);
            }
        }
    }
}

/// Gamelib callback for [`World::register_progress_system`].
///
/// Flecs invokes it once per matching table. `entities`, `fields`, and `sizes`
/// are valid only for that call. `fields[term]` is the component column for
/// query term `term` (the order of the query string). Row `i` is
/// `fields[term] + i * sizes[term]` when the column is an owned array.
pub type ProgressSystemFn = extern "C" fn(
    entities: *const EntityId,
    count: u32,
    fields: *const *const c_void,
    field_count: u32,
    sizes: *const usize,
    dt: f32,
    user_data: *mut c_void,
);

struct ProgressSystemSlot {
    run: ProgressSystemFn,
    user_data: *mut c_void,
}

unsafe extern "C-unwind" fn progress_system_bridge(it: *mut sys::ecs_iter_t) {
    unsafe {
        if it.is_null() {
            return;
        }
        let it_ref = &*it;
        if it_ref.ctx.is_null() {
            return;
        }
        let slot = &*(it_ref.ctx as *const ProgressSystemSlot);
        if it_ref.count <= 0 {
            return;
        }
        let field_count = it_ref.field_count.max(0) as usize;
        let mut fields = [std::ptr::null::<c_void>(); 32];
        let mut sizes = [0usize; 32];
        let n = field_count.min(fields.len());
        for i in 0..n {
            let index = i as i8;
            // `ecs_field_w_size` aborts when `size` is 0. Tags and unset fields stay null.
            let size = sys::ecs_field_size(it, index);
            sizes[i] = size;
            if size != 0 {
                fields[i] = sys::ecs_field_w_size(it, size, index);
            }
        }
        (slot.run)(
            it_ref.entities,
            it_ref.count as u32,
            fields.as_ptr(),
            n as u32,
            sizes.as_ptr(),
            it_ref.delta_time,
            slot.user_data,
        );
    }
}

/// A prepared query and whether it tracks Flecs change state (queries
/// prepared without it have a trivial query cache — calling
/// `ecs_iter_changed` on those aborts, so the flag gates the call).
struct PreparedQuery {
    query: *mut sys::ecs_query_t,
    detect_changes: bool,
}

// Live bytes the flecs C library owns on the calling thread.
//
// The vendored flecs build is compiled without the stats addon
// (`ecs_world_stats_get` is absent from `libflecs.a`), so bytes are counted by
// the OS-API heap wrappers installed in `install_flecs_memory_counters`.
// Thread-local because a world is owned by one thread and allocates/frees on it.
thread_local! {
    static FLECS_LIVE_BYTES: Cell<u64> = const { Cell::new(0) };
}

/// Header prepended to every flecs allocation so `free`/`realloc` recover the
/// byte size (same layout flecs uses under `FLECS_TRACK_OS_ALLOC`).
const FLECS_HEADER: usize = 16;

struct FlecsDefaultApi {
    malloc: sys::ecs_os_api_malloc_t,
    realloc: sys::ecs_os_api_realloc_t,
    calloc: sys::ecs_os_api_calloc_t,
    free: sys::ecs_os_api_free_t,
}

static FLECS_DEFAULTS: OnceLock<FlecsDefaultApi> = OnceLock::new();

fn flecs_add_bytes(n: u64) {
    let _ = FLECS_LIVE_BYTES.try_with(|c| c.set(c.get().wrapping_add(n)));
}

fn flecs_sub_bytes(n: u64) {
    let _ = FLECS_LIVE_BYTES.try_with(|c| c.set(c.get().saturating_sub(n)));
}

unsafe extern "C-unwind" fn flecs_malloc(size: sys::ecs_size_t) -> *mut c_void {
    let Some(defaults) = FLECS_DEFAULTS.get() else {
        return ptr::null_mut();
    };
    let Some(malloc) = defaults.malloc else {
        return ptr::null_mut();
    };
    let base = malloc(size + FLECS_HEADER as sys::ecs_size_t) as *mut u8;
    if base.is_null() {
        return ptr::null_mut();
    }
    *(base as *mut u64) = size as u64;
    flecs_add_bytes(size as u64);
    base.add(FLECS_HEADER) as *mut c_void
}

unsafe extern "C-unwind" fn flecs_calloc(size: sys::ecs_size_t) -> *mut c_void {
    let Some(defaults) = FLECS_DEFAULTS.get() else {
        return ptr::null_mut();
    };
    let Some(calloc) = defaults.calloc else {
        return ptr::null_mut();
    };
    // `calloc` zeroes the whole block, so the user region (after the header) is
    // zeroed too; only the size field is written afterwards.
    let base = calloc(size + FLECS_HEADER as sys::ecs_size_t) as *mut u8;
    if base.is_null() {
        return ptr::null_mut();
    }
    *(base as *mut u64) = size as u64;
    flecs_add_bytes(size as u64);
    base.add(FLECS_HEADER) as *mut c_void
}

unsafe extern "C-unwind" fn flecs_realloc(ptr_: *mut c_void, size: sys::ecs_size_t) -> *mut c_void {
    if ptr_.is_null() {
        return flecs_malloc(size);
    }
    let Some(defaults) = FLECS_DEFAULTS.get() else {
        return ptr::null_mut();
    };
    let Some(realloc) = defaults.realloc else {
        return ptr::null_mut();
    };
    let base = (ptr_ as *mut u8).sub(FLECS_HEADER);
    let old = *(base as *const u64);
    let new_base = realloc(base as *mut c_void, size + FLECS_HEADER as sys::ecs_size_t);
    if new_base.is_null() {
        return new_base;
    }
    let new_base = new_base as *mut u8;
    *(new_base as *mut u64) = size as u64;
    let new = size.max(0) as u64;
    if new >= old {
        flecs_add_bytes(new - old);
    } else {
        flecs_sub_bytes(old - new);
    }
    new_base.add(FLECS_HEADER) as *mut c_void
}

unsafe extern "C-unwind" fn flecs_free(ptr_: *mut c_void) {
    if ptr_.is_null() {
        return;
    }
    let Some(defaults) = FLECS_DEFAULTS.get() else {
        return;
    };
    let Some(free) = defaults.free else {
        return;
    };
    let base = (ptr_ as *mut u8).sub(FLECS_HEADER);
    let size = *(base as *const u64);
    flecs_sub_bytes(size);
    free(base as *mut c_void);
}

/// Install the flecs OS-API heap wrappers once, before the first world exists.
///
/// `ecs_os_set_api_defaults` populates the libc-backed callbacks (this is what
/// flecs does on its own in `ecs_os_init` anyway); we then replace only the four
/// heap hooks and leave every other callback untouched.
fn install_flecs_memory_counters() {
    static ONCE: Once = Once::new();
    ONCE.call_once(|| unsafe {
        sys::ecs_os_set_api_defaults();
        let _ = FLECS_DEFAULTS.set(FlecsDefaultApi {
            malloc: sys::ecs_os_api.malloc_,
            realloc: sys::ecs_os_api.realloc_,
            calloc: sys::ecs_os_api.calloc_,
            free: sys::ecs_os_api.free_,
        });
        let mut api = sys::ecs_os_api;
        api.malloc_ = Some(flecs_malloc);
        api.realloc_ = Some(flecs_realloc);
        api.calloc_ = Some(flecs_calloc);
        api.free_ = Some(flecs_free);
        sys::ecs_os_set_api(&mut api as *mut _);
    });
}

unsafe extern "C-unwind" {
    /// Bindgen blocklists this function (its doc comments break doctests), but
    /// the symbol is still exported by the vendored flecs.
    fn ecs_get_world_info(world: *const sys::ecs_world_t) -> *const sys::ecs_world_info_t;
}

/// Memory owned by one flecs world.
///
/// `bytes` counts live flecs allocations on the world's owning thread.
/// `entities` counts entities that have at least one component (flecs exposes
/// no all-entity count without its uncompiled stats addon; component-less
/// entities are not counted). `components` is the number of registered data
/// component ids.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WorldMemory {
    pub bytes: u64,
    pub entities: u64,
    pub components: u64,
}

#[derive(Clone, Copy)]
struct TypedComponent {
    id: ComponentId,
    name: &'static str,
}

pub struct World {
    inner: *mut sys::ecs_world_t,
    queries: Vec<PreparedQuery>,
    prefab_appliers: Mutex<HashMap<String, PrefabApplier>>,
    /// Memoized [`Self::component_lookup`] results (flecs component ids are
    /// name-stable per world; the cache dies with the world).
    component_ids: Mutex<HashMap<String, ComponentId>>,
    typed_components: Mutex<HashMap<TypeId, TypedComponent>>,
    inspect: ComponentInspectRegistry,
    layout_meta: LayoutMetaRegistry,
    /// Entities to [`Self::destroy`] after each [`Self::simulate`] (safe from Flecs OnUpdate).
    deferred_destroy: Mutex<Vec<EntityId>>,
    /// Named Flecs phases (`renderer.prepare` and others) plus the phase last assigned to a system.
    stages: Mutex<StageTable>,
    /// Per-entity inspector revisions (written by the component observer).
    entity_revs: Arc<EntityRevisions>,
    /// Observer handle (`Arc::into_raw` of [`Self::entity_revs`]); reclaimed in [`Drop`].
    entity_revs_handle: *const EntityRevisions,
    /// Structural events for the world-transform sync (filled by the
    /// observers [`Self::ensure_transform_invalidation_observers`] registers).
    transform_invalidations: Arc<TransformInvalidations>,
    /// Observer handle (`Arc::into_raw` of [`Self::transform_invalidations`]); reclaimed in [`Drop`].
    transform_invalidations_handle: *const TransformInvalidations,
    /// The transform-invalidation observers are registered once per world.
    transform_observers_registered: bool,
    /// Optional host switch for individual registration messages.
    log_registrations: Option<Box<dyn Fn() -> bool + Send + Sync>>,
    registered_systems: AtomicU64,
    registered_observers: AtomicU64,
}

unsafe impl Send for World {}
unsafe impl Sync for World {}

impl Default for World {
    fn default() -> Self {
        Self::new()
    }
}

impl World {
    pub fn new() -> Self {
        install_flecs_memory_counters();
        let inner = unsafe { sys::ecs_init() };
        unsafe { sys::ecs_log_set_level(5) };
        let mut world = Self {
            inner,
            queries: Vec::new(),
            prefab_appliers: Mutex::new(HashMap::new()),
            component_ids: Mutex::new(HashMap::new()),
            typed_components: Mutex::new(HashMap::new()),
            inspect: ComponentInspectRegistry::new(),
            layout_meta: LayoutMetaRegistry::new(),
            deferred_destroy: Mutex::new(Vec::new()),
            stages: Mutex::new(StageTable {
                by_name: HashMap::new(),
                system_phase: HashMap::new(),
            }),
            entity_revs: Arc::new(EntityRevisions {
                counter: AtomicU64::new(1),
                revs: Mutex::new(HashMap::new()),
            }),
            entity_revs_handle: std::ptr::null(),
            transform_invalidations: Arc::new(TransformInvalidations {
                pending: Mutex::new(Vec::new()),
            }),
            transform_invalidations_handle: std::ptr::null(),
            transform_observers_registered: false,
            log_registrations: None,
            registered_systems: AtomicU64::new(0),
            registered_observers: AtomicU64::new(0),
        };
        world.entity_revs_handle = Arc::into_raw(Arc::clone(&world.entity_revs));
        world.register_entity_revision_observer();
        world
    }

    /// Bytes the flecs world owns plus its live entity and component counts.
    ///
    /// MUST be called on the thread that owns the world: the byte counter is
    /// thread-local and flecs attribute access is not thread-safe.
    pub fn memory_usage(&self) -> WorldMemory {
        let bytes = FLECS_LIVE_BYTES.with(|c| c.get());
        // `EcsWildcard` (`*`) matches every entity that has any component — all
        // engine entities do; flecs offers no public all-entity counter without
        // its (uncompiled) stats addon.
        let entities = unsafe { sys::ecs_count_id(self.inner, sys::EcsWildcard) }.max(0) as u64;
        let info = unsafe { ecs_get_world_info(self.inner) };
        let components = if info.is_null() {
            0
        } else {
            // SAFETY: `ecs_get_world_info` returns a pointer into the live
            // world, valid while `self` is borrowed.
            unsafe { (*info).component_id_count.max(0) as u64 }
        };
        WorldMemory {
            bytes,
            entities,
            components,
        }
    }

    /// Wildcard observer over every component id (pairs included): each add /
    /// set / remove bumps the entity's inspector revision. The callback only
    /// touches the [`EntityRevisions`] state behind the observer handle, so it
    /// never re-enters `World` or host code.
    fn register_entity_revision_observer(&self) {
        // `*` covers plain component add/set/remove; pairs are matched
        // explicitly (flecs wildcard observers do not fire on pair ids).
        for query in ["*", "(ChildOf, *)"] {
            self.register_observer(
                query,
                &[WatchEvent::OnAdd, WatchEvent::OnSet, WatchEvent::OnRemove],
                self.entity_revs_handle as *mut c_void,
                revision_observer_bridge as EcsCallback,
            )
            .expect("entity revision observer must register");
        }
    }

    /// Inspector revision of `entity`: bumped on every component add / set /
    /// remove (and on parent changes, which are `ChildOf` pair writes).
    /// `0` when no component event was recorded yet.
    pub fn entity_rev(&self, entity: EntityId) -> u64 {
        self.entity_revs.get(entity).unwrap_or(0)
    }

    /// Register the structural-change observers the world-transform sync
    /// drains via [`Self::take_transform_invalidations`]: `(ChildOf, _)`
    /// add/remove and `TransformComponent` add/remove. Idempotent; call once
    /// per world after `TransformComponent` is registered (the observer
    /// queries name the component). The callbacks only append entity ids to
    /// a buffer — no host calls, so they are safe inside Flecs
    /// apply/progress.
    pub fn ensure_transform_invalidation_observers(&mut self) {
        if self.transform_observers_registered {
            return;
        }
        self.transform_observers_registered = true;
        self.transform_invalidations_handle =
            Arc::into_raw(Arc::clone(&self.transform_invalidations));
        let ctx = self.transform_invalidations_handle as *mut c_void;
        for (query, events) in [
            (
                "TransformComponent",
                &[WatchEvent::OnAdd, WatchEvent::OnRemove][..],
            ),
            (
                "(ChildOf, *)",
                &[WatchEvent::OnAdd, WatchEvent::OnRemove][..],
            ),
        ] {
            self.register_observer(
                query,
                events,
                ctx,
                transform_invalidation_bridge as EcsCallback,
            )
            .unwrap_or_else(|error| panic!("transform invalidation observer '{query}': {error}"));
        }
    }

    /// Drain the structural events recorded since the last call (see
    /// [`Self::ensure_transform_invalidation_observers`]). Order unspecified.
    pub fn take_transform_invalidations(&self) -> Vec<EntityId> {
        self.transform_invalidations.take()
    }

    pub fn inspect_registry(&self) -> &ComponentInspectRegistry {
        &self.inspect
    }

    pub fn layout_registry(&self) -> &LayoutMetaRegistry {
        &self.layout_meta
    }

    /// Inspector field dump: `(schema, data)` JSON values.
    ///
    /// A registered inspect dump (engine-native or gamelib FFI) takes
    /// precedence. Otherwise the component's [`crate::layout_meta::LayoutMeta`]
    /// supplies both: the schema from [`layout_to_json_schema`] and the values
    /// read from this world's storage by field offset.
    pub fn inspect_component_fields(
        &self,
        entity: EntityId,
        component_slug: &str,
    ) -> Option<(Value, Value)> {
        if self.inspect.contains(component_slug) {
            return self.inspect.dump(self, entity, component_slug);
        }
        let name = component_slug.rsplit('.').next().unwrap_or(component_slug);
        let layout = self.layout_meta.get_by_name(name)?;
        let data = crate::component_inspect::layout_field_values(self, entity, &layout)?;
        Some((layout_to_json_schema(&layout), data))
    }

    pub fn register_native_inspect(
        &self,
        name: &str,
        component_id: ComponentId,
        schema: Value,
        dump: NativeInspectDumpFn,
    ) -> Result<(), String> {
        let cbor = if schema.is_null() {
            Vec::new()
        } else {
            schema_cbor(&schema)?
        };
        self.inspect
            .register_native(name, component_id, &cbor, dump)
    }

    // ── Component registration ─────────────────────────────────

    pub fn component_init<T: 'static>(&self) -> ComponentId {
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        // SAFETY: `inner` owns the live Flecs world. Keep scoped, prefixed and
        // staged registration on the original Flecs path.
        let cacheable = unsafe {
            !sys::ecs_stage_is_readonly(self.inner)
                && !sys::ecs_is_deferred(self.inner)
                && sys::ecs_get_scope(self.inner) == 0
                && (*ecs_get_world_info(self.inner)).name_prefix.is_null()
        };
        if !cacheable {
            return self.register_component_storage(short_type_name::<T>(), size, align);
        }

        let type_id = TypeId::of::<T>();
        let cached = self
            .typed_components
            .lock()
            .expect("typed component cache lock poisoned")
            .get(&type_id)
            .copied();
        if let Some(entry) = cached {
            if self.typed_component_matches(entry, size, align) {
                return entry.id;
            }
        }

        // Registration can invoke Flecs observers. Do not hold the cache lock
        // across it; access to Flecs still follows the world's owning thread.
        let name = short_type_name::<T>();
        let id = self.register_component_storage(name, size, align);
        if id != 0 {
            self.typed_components
                .lock()
                .expect("typed component cache lock poisoned")
                .insert(type_id, TypedComponent { id, name });
        }
        id
    }

    fn typed_component_matches(&self, entry: TypedComponent, size: usize, align: usize) -> bool {
        // SAFETY: The world is live and accessed on its owning thread. Check
        // the full entity ID before reading its metadata. The symbol is
        // borrowed from Flecs only for these read-only calls.
        unsafe {
            if !sys::ecs_is_alive(self.inner, entry.id) {
                return false;
            }
            let symbol = sys::ecs_get_symbol(self.inner, entry.id);
            if symbol.is_null() || CStr::from_ptr(symbol).to_bytes() != entry.name.as_bytes() {
                return false;
            }
            // Typed registrations use a single root name. Check it directly
            // instead of hashing and resolving the same Flecs path again.
            let name = sys::ecs_get_name(self.inner, entry.id);
            if name.is_null()
                || CStr::from_ptr(name).to_bytes() != entry.name.as_bytes()
                || self.get_parent(entry.id).is_some()
            {
                return false;
            }
            let component = sys::ecs_get_id(self.inner, entry.id, sys::FLECS_IDEcsComponentID_)
                .cast::<sys::EcsComponent>();
            !component.is_null()
                && usize::try_from((*component).size) == Ok(size)
                && usize::try_from((*component).alignment) == Ok(align)
        }
    }

    /// Apply a registered gamelib prefab applier. Returns `Ok(true)` if handled.
    ///
    /// For an FFI applier the gamelib's function runs first (it owns the
    /// component's defaults). Only when it returns a non-zero code does the
    /// engine fall back to [`crate::prefab_layout_apply::try_apply_prefab_json`]
    /// to write the JSON fields by name from the registered layout.
    pub fn try_prefab_apply_registered(
        &self,
        meshes: &mut deerpunk_engine_resource::MeshRegistry,
        gamedir: &Path,
        resources: &deerpunk_engine_resource::ResourceManager,
        entity: EntityId,
        name: &str,
        value: &Value,
    ) -> Result<bool, String> {
        let applier = {
            let map = self
                .prefab_appliers
                .lock()
                .map_err(|_| "prefab applier lock poisoned".to_string())?;
            map.get(name).cloned()
        };
        let Some(applier) = applier else {
            return Ok(false);
        };
        match applier.kind {
            PrefabApplierKind::Native(apply) => {
                apply(
                    self,
                    meshes,
                    gamedir,
                    resources,
                    entity,
                    applier.component_id,
                    value,
                )?;
            }
            PrefabApplierKind::Ffi { user, apply } => {
                if !self.has(entity, applier.component_id) && applier.component_size > 0 {
                    let buf = vec![0u8; applier.component_size];
                    self.set_raw(
                        entity,
                        applier.component_id,
                        buf.as_ptr() as *const std::ffi::c_void,
                        applier.component_size,
                    );
                }
                let cbor = value_to_cbor(value)?;
                let code = apply(
                    user,
                    entity,
                    applier.component_id,
                    cbor.as_ptr(),
                    cbor.len(),
                );
                if code != 0 {
                    // The gamelib's applier owns the component's defaults; the
                    // layout path only serves values that applier rejects.
                    if crate::prefab_layout_apply::try_apply_prefab_json(
                        self,
                        entity,
                        applier.component_id,
                        value,
                    )
                    .is_ok()
                    {
                        return Ok(true);
                    }
                    return Err(format!("prefab apply '{name}' failed (code={code})"));
                }
            }
        }
        Ok(true)
    }

    /// Register prefab JSON key → native applier (engine / host).
    pub fn attach_native_prefab_applier(
        &self,
        prefab_key: &str,
        component_id: ComponentId,
        apply: NativePrefabApplyFn,
    ) {
        let mut map = self
            .prefab_appliers
            .lock()
            .expect("prefab applier lock poisoned");
        map.insert(
            prefab_key.to_string(),
            PrefabApplier {
                component_id,
                component_size: 0,
                kind: PrefabApplierKind::Native(apply),
            },
        );
    }

    fn register_component_storage(&self, name: &str, size: usize, align: usize) -> ComponentId {
        if size == 0 {
            panic!(
                "ECS component_init \"{name}\": size must be > 0 \
                 (Flecs cannot store zero-sized types; add e.g. `_tag: u8` like MeshDrawHidden)"
            );
        }
        log::debug!("component register: name={name}, size={size}, align={align}");

        let c_name = CString::new(name).expect("component name contains null byte");
        // SAFETY: The descriptors and NUL-terminated name live for both Flecs
        // calls. Flecs owns the registered entity and copies its identifiers.
        unsafe {
            let entity_desc = sys::ecs_entity_desc_t {
                _canary: 0,
                id: 0,
                parent: 0,
                name: c_name.as_ptr(),
                sep: SEPARATOR.as_ptr(),
                root_sep: core::ptr::null(),
                symbol: c_name.as_ptr(),
                use_low_id: true,
                add: core::ptr::null(),
                add_expr: core::ptr::null(),
                set: core::ptr::null(),
            };
            let entity = sys::ecs_entity_init(self.inner, &entity_desc);
            let mut ti: sys::ecs_type_info_t = std::mem::zeroed();
            ti.size = size as i32;
            ti.alignment = align as i32;
            ti.name = c_name.as_ptr();
            sys::ecs_component_init(
                self.inner,
                &sys::ecs_component_desc_t {
                    _canary: 0,
                    entity,
                    type_: ti,
                },
            )
        }
    }

    pub fn component_init_raw(&self, desc: &ComponentDescriptor) -> ComponentId {
        let id = self.register_component_storage(&desc.name, desc.size, desc.align);
        if let Some(apply) = desc.prefab_apply {
            if apply as usize != 0 {
                let mut map = self
                    .prefab_appliers
                    .lock()
                    .expect("prefab applier lock poisoned");
                map.insert(
                    desc.name.clone(),
                    PrefabApplier {
                        component_id: id,
                        component_size: desc.size,
                        kind: PrefabApplierKind::Ffi {
                            user: desc.prefab_apply_user,
                            apply,
                        },
                    },
                );
            }
        }
        if !desc.inspect_schema_cbor.is_empty()
            || desc.inspect_dump_native.is_some()
            || desc.inspect_dump_ffi.is_some()
        {
            if let Some(dump) = desc.inspect_dump_native {
                let _ =
                    self.inspect
                        .register_native(&desc.name, id, &desc.inspect_schema_cbor, dump);
            } else if let Some(dump) = desc.inspect_dump_ffi {
                let _ = self.inspect.register_ffi(
                    &desc.name,
                    id,
                    &desc.inspect_schema_cbor,
                    desc.inspect_dump_user,
                    dump,
                );
            }
        }
        if !desc.layout_meta.is_empty() {
            match decode_layout_meta(&desc.layout_meta) {
                Ok(layout) => {
                    let _ = self.layout_meta.register(id, layout.clone());
                    if let Some(hook) = layout_hook() {
                        hook(id, &layout);
                    }
                }
                Err(e) => {
                    log::error!("component '{}' layout meta: {e}", desc.name);
                }
            }
        }
        id
    }

    /// Resolve a registered component type id by Flecs symbol name (e.g. `ItemDropComponent`).
    ///
    /// Results are memoized per world (component ids are name-stable; flecs
    /// never reuses a component entity name for a different id), so hot paths
    /// that resolve a component per call (net field reads, layout apply) pay
    /// one map lookup instead of a `CString` build + `ecs_lookup` hash.
    pub fn component_lookup(&self, name: &str) -> Option<ComponentId> {
        if let Some(&id) = self
            .component_ids
            .lock()
            .expect("component id cache lock poisoned")
            .get(name)
        {
            return Some(id);
        }
        let c_name = CString::new(name).ok()?;
        let id = unsafe { sys::ecs_lookup(self.inner, c_name.as_ptr()) };
        if id == 0 {
            return None;
        }
        self.component_ids
            .lock()
            .expect("component id cache lock poisoned")
            .insert(name.to_string(), id);
        Some(id)
    }

    // ── Entity CRUD ────────────────────────────────────────────

    pub fn spawn(&self) -> EntityId {
        log::trace!("ecs: spawn entity");
        unsafe { sys::ecs_new(self.inner) }
    }

    /// Spawn an entity as a child of `parent` (native flecs `(ChildOf, parent)` pair).
    pub fn spawn_child(&self, parent: EntityId) -> EntityId {
        crate::ecs_validate::assert_entity_alive(self, parent, "spawn_child");
        unsafe {
            let mut desc: sys::ecs_entity_desc_t = std::mem::zeroed();
            desc.parent = parent;
            let entity = sys::ecs_entity_init(self.inner, &desc);
            log::trace!("ecs: spawn entity {entity} as child of {parent}");
            entity
        }
    }

    /// Native flecs parent (target of the `(ChildOf, _)` pair), if any.
    pub fn get_parent(&self, entity: EntityId) -> Option<EntityId> {
        let parent = unsafe { sys::ecs_get_parent(self.inner, entity) };
        if parent == 0 {
            None
        } else {
            Some(parent)
        }
    }

    /// Set or replace the native `(ChildOf, parent)` pair. `None` removes the
    /// existing parent link.
    pub fn set_parent(&self, child: EntityId, parent: Option<EntityId>) {
        crate::ecs_validate::assert_entity_alive(self, child, "set_parent");
        unsafe {
            if let Some(current) = self.get_parent(child) {
                sys::ecs_remove_id(
                    self.inner,
                    child,
                    sys::ecs_make_pair(sys::EcsChildOf, current),
                );
            }
            if let Some(parent) = parent {
                crate::ecs_validate::assert_entity_alive(self, parent, "set_parent");
                sys::ecs_add_id(
                    self.inner,
                    child,
                    sys::ecs_make_pair(sys::EcsChildOf, parent),
                );
            }
        }
    }

    pub fn get_raw(&self, entity: EntityId, comp: ComponentId) -> *const std::ffi::c_void {
        crate::ecs_validate::assert_component_id(comp, "get_raw");
        // A destroyed (or stale-generation) id has no components: flecs'
        // `ecs_get_id` asserts on such ids, while the `World::get` contract
        // is `None` — callers prune per-entity registries exactly through
        // that path (e.g. a prop despawned while a sound registry still
        // holds its id). Return null instead of tripping the flecs assert.
        if !self.is_alive(entity) {
            return std::ptr::null();
        }
        unsafe { sys::ecs_get_id(self.inner, entity, comp) }
    }

    pub fn get<T: Copy>(&self, entity: EntityId, comp: ComponentId) -> Option<T> {
        let ptr = self.get_raw(entity, comp);
        if ptr.is_null() {
            None
        } else {
            Some(unsafe { std::ptr::read_unaligned(ptr as *const T) })
        }
    }

    // Pointer is an FFI payload: null is rejected, Flecs reads `size` bytes. The
    // signature stays safe so host bindings can forward a checked C pointer.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn set_raw(
        &self,
        entity: EntityId,
        comp: ComponentId,
        data: *const std::ffi::c_void,
        size: usize,
    ) {
        crate::ecs_validate::assert_component_id(comp, "set_raw");
        crate::ecs_validate::assert_entity_alive(self, entity, "set_raw");
        crate::ecs_validate::assert_set_payload(size, "set_raw");
        if data.is_null() {
            panic!("ECS set_raw: null data pointer");
        }
        unsafe { sys::ecs_set_id(self.inner, entity, comp, size, data) }
    }

    /// Store `value` in Flecs by bitwise copy.
    ///
    /// Flecs does not run Rust `Drop`. Callers used to `ecs_set_id` then drop the
    /// temporary — that freed `Vec`/heap inside components like [`Mesh3D`] while
    /// Flecs still held the same pointers (dangling → UB on extract/clone).
    ///
    /// We drop any previous value in place, then `ManuallyDrop` the new one so
    /// ownership of heap resources lives in Flecs storage until overwritten.
    pub fn set<T>(&self, entity: EntityId, comp: ComponentId, value: T) {
        unsafe {
            let existing = sys::ecs_get_id(self.inner, entity, comp) as *mut T;
            if !existing.is_null() {
                std::ptr::drop_in_place(existing);
            }
        }
        let value = std::mem::ManuallyDrop::new(value);
        self.set_raw(
            entity,
            comp,
            (&*value) as *const T as *const std::ffi::c_void,
            std::mem::size_of::<T>(),
        );
    }

    pub fn has(&self, entity: EntityId, comp: ComponentId) -> bool {
        crate::ecs_validate::assert_component_id(comp, "has");
        unsafe { sys::ecs_has_id(self.inner, entity, comp) }
    }

    /// Registered storage size (bytes) for a component type in this world, or
    /// `None` when `comp` is not a registered component type.
    pub fn component_size(&self, comp: ComponentId) -> Option<usize> {
        crate::ecs_validate::assert_component_id(comp, "component_size");
        let ti = unsafe { sys::ecs_get_type_info(self.inner, comp) };
        if ti.is_null() {
            return None;
        }
        let size = unsafe { (*ti).size };
        (size > 0).then_some(size as usize)
    }

    /// Alive entities with `comp` — no inspector name/type string work (hot paths).
    pub fn for_each_with_component(&self, comp: ComponentId, mut f: impl FnMut(EntityId)) {
        unsafe {
            let entities = sys::ecs_get_entities(self.inner);
            let n = entities.alive_count.max(0) as usize;
            let ids = std::slice::from_raw_parts(entities.ids, n);
            for &entity in ids {
                if !sys::ecs_is_alive(self.inner, entity) {
                    continue;
                }
                if self.has(entity, comp) {
                    f(entity);
                }
            }
        }
    }

    pub fn remove(&self, entity: EntityId, comp: ComponentId) {
        crate::ecs_validate::assert_component_id(comp, "remove");
        crate::ecs_validate::assert_entity_alive(self, entity, "remove");
        unsafe { sys::ecs_remove_id(self.inner, entity, comp) }
    }

    /// Add a component by id without writing a value (Flecs `ecs_add_id`): for
    /// bookkeeping tags and zero-data markers. Triggers `OnAdd` observers,
    /// never `OnSet` — nothing is written, so this cannot recurse through a
    /// write observer.
    pub fn add_component(&self, entity: EntityId, comp: ComponentId) {
        crate::ecs_validate::assert_component_id(comp, "add_component");
        crate::ecs_validate::assert_entity_alive(self, entity, "add_component");
        unsafe { sys::ecs_add_id(self.inner, entity, comp) }
    }

    pub fn destroy(&self, entity: EntityId) {
        unsafe { sys::ecs_delete(self.inner, entity) }
        // Drop the stale revision so a recycled id starts clean.
        self.entity_revs.remove(entity);
    }

    /// Queue delete until after the current / next [`Self::simulate`] (`ecs_progress` completes first).
    /// Use from gamelib Flecs systems instead of [`Self::destroy`].
    pub fn destroy_deferred(&self, entity: EntityId) {
        if entity == 0 {
            return;
        }
        self.deferred_destroy.lock().unwrap().push(entity);
    }

    pub fn clear_deferred_destroy(&self) {
        self.deferred_destroy.lock().unwrap().clear();
    }

    /// Apply all [`Self::destroy_deferred`] queues (also called at end of [`Self::simulate`]).
    pub fn flush_deferred_destroys(&self) {
        let pending: Vec<EntityId> = {
            let mut q = self.deferred_destroy.lock().unwrap();
            std::mem::take(&mut *q)
        };

        for entity in pending {
            if entity != 0 && self.is_alive(entity) {
                self.destroy(entity);
            }
        }
    }

    pub fn is_alive(&self, entity: EntityId) -> bool {
        unsafe { sys::ecs_is_alive(self.inner, entity) }
    }

    /// Flecs entity name (`ecs_get_name` / inspector). Not replicated; gameplay ids use components.
    pub fn set_entity_name(&self, entity: EntityId, name: &str) {
        let c_name = CString::new(name).expect("entity name contains null byte");
        unsafe {
            sys::ecs_set_name(self.inner, entity, c_name.as_ptr());
        }
        // Identifier pairs are not covered by the revision observers.
        self.entity_revs.bump_all(std::slice::from_ref(&entity));
    }

    // ── System ─────────────────────────────────────────────────

    /// Register a system. Flecs types stay inside this crate; `cb` sees entity ids only.
    pub fn register_system(
        &self,
        name: &str,
        query: &str,
        schedule: SystemSchedule,
        ctx: *mut c_void,
        cb: EcsCallback,
    ) -> SystemId {
        let slot = Box::leak(Box::new(CallbackSlot {
            _name: CString::new(name).expect("system name contains null byte"),
            _query: CString::new(query).expect("system query contains null byte"),
            cb: Callback::Batch(cb),
            ctx,
        }));
        unsafe {
            let mut entity_desc: sys::ecs_entity_desc_t = std::mem::zeroed();
            entity_desc.id = 0;
            entity_desc.name = slot._name.as_ptr();
            let mut flecs_desc: sys::ecs_system_desc_t = std::mem::zeroed();
            flecs_desc.entity = sys::ecs_entity_init(self.inner, &entity_desc);
            flecs_desc.query.expr = slot._query.as_ptr();
            flecs_desc.callback = Some(callback_bridge);
            flecs_desc.ctx = slot as *mut CallbackSlot as *mut c_void;
            flecs_desc.phase = match schedule {
                SystemSchedule::Manual => 0,
                SystemSchedule::OnUpdate => sys::EcsOnUpdate,
            };
            let id: SystemId = sys::ecs_system_init(self.inner, &flecs_desc);
            self.registered_systems.fetch_add(1, Ordering::Relaxed);
            if self
                .log_registrations
                .as_ref()
                .is_some_and(|enabled| enabled())
            {
                log::info!(target: "ecs", "registered system '{name}' query='{query}' id={id}");
            }
            id
        }
    }

    /// Register an observer. `cb` is invoked once per event batch (`dt` is 0).
    pub fn register_observer(
        &self,
        query: &str,
        events: &[WatchEvent],
        ctx: *mut c_void,
        cb: EcsCallback,
    ) -> Result<(), String> {
        self.observe(query, events, ctx, Callback::Batch(cb))
    }

    /// Observe a batch together with the actual triggering id, even for a
    /// wildcard query. The entity slice is valid only during the callback.
    pub fn register_component_observer(
        &self,
        query: &str,
        events: &[WatchEvent],
        ctx: *mut c_void,
        cb: fn(&[EntityId], ComponentId, *mut c_void),
    ) -> Result<(), String> {
        self.observe(query, events, ctx, Callback::Component(cb))
    }

    fn observe(
        &self,
        query: &str,
        events: &[WatchEvent],
        ctx: *mut c_void,
        cb: Callback,
    ) -> Result<(), String> {
        if events.is_empty() {
            return Err("register_observer: no events".into());
        }
        let slot = Box::leak(Box::new(CallbackSlot {
            _name: CString::new("observer").expect("name"),
            _query: CString::new(query).map_err(|e| e.to_string())?,
            cb,
            ctx,
        }));
        unsafe {
            let mut desc: sys::ecs_observer_desc_t = std::mem::zeroed();
            desc.query.expr = slot._query.as_ptr();
            desc.callback = Some(callback_bridge);
            desc.ctx = slot as *mut CallbackSlot as *mut c_void;
            for (i, ev) in events.iter().enumerate() {
                if i >= desc.events.len() {
                    break;
                }
                desc.events[i] = match ev {
                    WatchEvent::OnAdd => sys::EcsOnAdd,
                    WatchEvent::OnSet => sys::EcsOnSet,
                    WatchEvent::OnRemove => sys::EcsOnRemove,
                };
            }
            let ent = sys::ecs_observer_init(self.inner, &desc);
            if ent == 0 {
                return Err(format!("observer init failed for query '{query}'"));
            }
        }
        self.registered_observers.fetch_add(1, Ordering::Relaxed);
        if self
            .log_registrations
            .as_ref()
            .is_some_and(|enabled| enabled())
        {
            log::info!(target: "ecs", "observer '{query}'");
        }
        Ok(())
    }

    /// Register a gamelib callback as a Flecs system (`EcsOnUpdate`, runs in [`Self::simulate`]).
    pub fn register_progress_system(
        &self,
        name: &str,
        query: &str,
        run: ProgressSystemFn,
        user_data: *mut std::ffi::c_void,
        interval_secs: f32,
    ) -> SystemId {
        let name_static: &'static str = Box::leak(name.to_string().into_boxed_str());
        let query_static: &'static str = Box::leak(query.to_string().into_boxed_str());
        let slot = Box::leak(Box::new(ProgressSystemSlot { run, user_data }));
        let c_name = CString::new(name_static).expect("system name contains null byte");
        let c_query = CString::new(query_static).expect("system query contains null byte");
        unsafe {
            let mut entity_desc: sys::ecs_entity_desc_t = std::mem::zeroed();
            entity_desc.id = 0;
            entity_desc.name = c_name.as_ptr();
            let mut flecs_desc: sys::ecs_system_desc_t = std::mem::zeroed();
            flecs_desc.entity = sys::ecs_entity_init(self.inner, &entity_desc);
            flecs_desc.query.expr = c_query.as_ptr();
            flecs_desc.callback = Some(progress_system_bridge);
            flecs_desc.ctx = slot as *mut ProgressSystemSlot as *mut c_void;
            flecs_desc.phase = sys::EcsOnUpdate;
            flecs_desc.interval = interval_secs.max(0.0);
            let id: SystemId = sys::ecs_system_init(self.inner, &flecs_desc);
            self.registered_systems.fetch_add(1, Ordering::Relaxed);
            if self
                .log_registrations
                .as_ref()
                .is_some_and(|enabled| enabled())
            {
                log::info!(
                    target: "ecs",
                    "registered progress system '{name_static}' query='{query_static}' id={id} interval={}s",
                    flecs_desc.interval
                );
            }
            id
        }
    }

    /// Read the host's diagnostic switch only when a registration occurs.
    pub fn set_log_registrations(&mut self, enabled: impl Fn() -> bool + Send + Sync + 'static) {
        self.log_registrations = Some(Box::new(enabled));
    }

    /// Aggregate per-world registration totals (systems + observers) since the
    /// world was created. The entity-revision observer registers in [`Self::new`]
    /// before any host cvar is read, so the system observer count always includes it.
    pub fn log_registration_summary(&self, side: &str) {
        let systems = self.registered_systems.load(Ordering::Relaxed);
        let observers = self.registered_observers.load(Ordering::Relaxed);
        log::info!(target: "ecs", "[{side}] {systems} systems, {observers} observers");
    }

    /// Move a progress system from `OnUpdate` onto a named Flecs phase.
    ///
    /// `stage` is a Flecs path (`renderer.prepare`). The phase is not part of the
    /// builtin pipeline; the host runs it with [`Self::run_stage`].
    /// Returns `0` on success, `-1` if `system_id` or `stage` is empty.
    pub fn set_system_stage(&self, system_id: SystemId, stage: &str) -> i32 {
        if system_id == 0 || stage.is_empty() || stage.contains('\0') {
            return -1;
        }
        let Some(phase) = self.ensure_stage(stage) else {
            return -1;
        };
        unsafe {
            let mut desc: sys::ecs_system_desc_t = std::mem::zeroed();
            desc.entity = system_id as sys::ecs_entity_t;
            desc.phase = phase;
            let updated = sys::ecs_system_update(self.inner, system_id as sys::ecs_entity_t, &desc);
            if updated == 0 {
                return -1;
            }
            // `ecs_system_update` keeps interval/ctx but does not move the phase.
            // The pipeline matches `(DependsOn, phase)`, so swap that pair directly.
            let on_update = sys::ecs_make_pair(sys::EcsDependsOn, sys::EcsOnUpdate);
            sys::ecs_remove_id(self.inner, system_id, on_update);
            sys::ecs_remove_id(self.inner, system_id, sys::EcsOnUpdate);
            if let Some(previous) = self
                .stages
                .lock()
                .unwrap()
                .system_phase
                .insert(system_id, phase)
            {
                if previous != phase {
                    sys::ecs_remove_id(
                        self.inner,
                        system_id,
                        sys::ecs_make_pair(sys::EcsDependsOn, previous),
                    );
                    sys::ecs_remove_id(self.inner, system_id, previous);
                }
            }
            sys::ecs_add_id(
                self.inner,
                system_id,
                sys::ecs_make_pair(sys::EcsDependsOn, phase),
            );
            sys::ecs_add_id(self.inner, system_id, phase);
            // Builtin `ecs_progress` still visits the system after the OnUpdate pair
            // is gone. Keep it disabled until [`Self::run_stage`].
            sys::ecs_enable(self.inner, system_id, false);
        }
        log::info!(target: "ecs", "system id={system_id} stage='{stage}'");
        0
    }

    /// Run every system currently assigned to `stage`. Unknown names are a no-op.
    pub fn run_stage(&self, stage: &str, dt: f32) {
        if stage.is_empty() {
            return;
        }
        let query = {
            let table = self.stages.lock().unwrap();
            table.by_name.get(stage).map(|slot| slot.query)
        };
        let Some(query) = query else {
            return;
        };
        if query.is_null() {
            return;
        }
        unsafe {
            let mut it = sys::ecs_query_iter(self.inner, query);
            while sys::ecs_query_next(&mut it) {
                for i in 0..it.count {
                    let system = *it.entities.add(i as usize);
                    sys::ecs_enable(self.inner, system, true);
                    sys::ecs_run(self.inner, system, dt, std::ptr::null_mut());
                    sys::ecs_enable(self.inner, system, false);
                }
            }
        }
    }

    fn ensure_stage(&self, name: &str) -> Option<u64> {
        let mut table = self.stages.lock().unwrap();
        if let Some(slot) = table.by_name.get(name) {
            return Some(slot.phase);
        }
        let c_name = CString::new(name).ok()?;
        unsafe {
            let existing = sys::ecs_lookup(self.inner, c_name.as_ptr());
            let phase = if existing != 0 {
                existing
            } else {
                let mut desc: sys::ecs_entity_desc_t = std::mem::zeroed();
                desc.name = c_name.as_ptr();
                desc.sep = SEPARATOR.as_ptr();
                sys::ecs_entity_init(self.inner, &desc)
            };
            if phase == 0 {
                return None;
            }
            sys::ecs_add_id(self.inner, phase, sys::EcsPhase);
            let mut qdesc: sys::ecs_query_desc_t = std::mem::zeroed();
            qdesc.terms[0].id = sys::ecs_make_pair(sys::EcsDependsOn, phase);
            qdesc.flags = sys::EcsQueryMatchDisabled;
            let query = sys::ecs_query_init(self.inner, &qdesc);
            if query.is_null() {
                return None;
            }
            table
                .by_name
                .insert(name.to_string(), StageSlot { phase, query });
            Some(phase)
        }
    }

    /// Change Flecs [`ecs_system_desc_t::interval`] for a gamelib progress system.
    pub fn set_progress_system_interval(&self, system_id: SystemId, interval_secs: f32) {
        if system_id == 0 {
            return;
        }
        unsafe {
            let mut desc: sys::ecs_system_desc_t = std::mem::zeroed();
            desc.entity = system_id as sys::ecs_entity_t;
            desc.interval = interval_secs.max(0.0);
            sys::ecs_system_update(self.inner, system_id as sys::ecs_entity_t, &desc);
            log::info!(
                target: "ecs",
                "progress system id={system_id} interval={}s",
                desc.interval
            );
        }
    }

    pub fn simulate(&self, dt: f32) {
        unsafe {
            sys::ecs_progress(self.inner, dt);
        }
        self.flush_deferred_destroys();
    }

    /// Run a Flecs system outside the default pipeline (e.g. physics sync systems).
    pub fn run_system(&self, system_id: SystemId, dt: f32) {
        if system_id == 0 {
            return;
        }
        unsafe {
            sys::ecs_run(
                self.inner,
                system_id as sys::ecs_entity_t,
                dt,
                std::ptr::null_mut(),
            );
        }
    }

    // ── Debug ──────────────────────────────────────────────────

    pub fn debug_dump(&self, names: &[&str]) {
        for name in names {
            let c_name = CString::new(*name).unwrap();
            unsafe {
                let id = sys::ecs_lookup(self.inner, c_name.as_ptr());
                let ti = sys::ecs_get_type_info(self.inner, id);
                let count = sys::ecs_count_id(self.inner, id);
                log::info!(
                    "flecs debug: \"{}\" => id={}, type_info={:?}, count={}",
                    name,
                    id,
                    ti,
                    count
                );
            }
        }
    }

    // ── Generic queries ────────────────────────────────────────

    /// Prepare a query from a DSL expression. Returns QueryId for later execution.
    pub fn query_prepare(&mut self, expression: &str) -> QueryId {
        let c_expr = CString::new(expression).expect("query expression contains null byte");
        unsafe {
            let mut desc: sys::ecs_query_desc_t = std::mem::zeroed();
            desc.expr = c_expr.as_ptr();
            let q = sys::ecs_query_init(self.inner, &desc);
            if q.is_null() {
                panic!(
                    "ecs_query_init failed for expression: {}, code: {}",
                    expression,
                    sys::ecs_log_last_error()
                );
            }
            let id = self.queries.len();
            self.queries.push(PreparedQuery {
                query: q,
                detect_changes: false,
            });
            id
        }
    }

    /// Like [`Self::query_prepare`], but the query tracks Flecs change state:
    /// every batch it yields reports [`QueryBatch::changed`] (any monitored
    /// component written since this query last iterated that table). Monitors
    /// only the entity-owned data terms of the expression (per-table
    /// granularity — one changed row marks its whole table changed).
    pub fn query_prepare_detect_changes(&mut self, expression: &str) -> QueryId {
        let c_expr = CString::new(expression).expect("query expression contains null byte");
        unsafe {
            let mut desc: sys::ecs_query_desc_t = std::mem::zeroed();
            desc.expr = c_expr.as_ptr();
            desc.flags |= sys::EcsQueryDetectChanges;
            let q = sys::ecs_query_init(self.inner, &desc);
            if q.is_null() {
                panic!(
                    "ecs_query_init failed for expression: {}, code: {}",
                    expression,
                    sys::ecs_log_last_error()
                );
            }
            let id = self.queries.len();
            self.queries.push(PreparedQuery {
                query: q,
                detect_changes: true,
            });
            id
        }
    }

    /// Prepare a query from a list of component IDs. Returns QueryId for later execution.
    pub fn query_prepare_ids(&mut self, component_ids: &[ComponentId]) -> QueryId {
        self.query_prepare_filtered(component_ids, &[])
    }

    fn filtered_query_desc(
        component_ids: &[ComponentId],
        exclude: &[ComponentId],
    ) -> Option<sys::ecs_query_desc_t> {
        // SAFETY: Flecs query descriptors use zero for all default fields.
        let mut desc: sys::ecs_query_desc_t = unsafe { std::mem::zeroed() };
        if component_ids.len() + exclude.len() > desc.terms.len() {
            log::error!("Too many terms in component query");
            return None;
        }
        for (term, &id) in desc.terms.iter_mut().zip(component_ids) {
            term.id = id;
        }
        for (term, &id) in desc.terms[component_ids.len()..].iter_mut().zip(exclude) {
            term.id = id;
            term.oper = sys::ecs_oper_kind_t_EcsNot as i16;
        }
        Some(desc)
    }

    /// Required and excluded terms are evaluated together by Flecs, before
    /// any output limit is applied by the caller.
    pub fn query_prepare_filtered(
        &mut self,
        component_ids: &[ComponentId],
        exclude: &[ComponentId],
    ) -> QueryId {
        let Some(desc) = Self::filtered_query_desc(component_ids, exclude) else {
            return usize::MAX;
        };
        unsafe {
            let q = sys::ecs_query_init(self.inner, &desc);
            if q.is_null() {
                panic!(
                    "ecs_query_init failed for component IDs: {:?}",
                    component_ids
                );
            }
            let id = self.queries.len();
            self.queries.push(PreparedQuery {
                query: q,
                detect_changes: false,
            });
            id
        }
    }

    /// Run a transient query that exists only for the duration of `f`.
    ///
    /// Unlike [`Self::query_prepare_filtered`], nothing is registered in the
    /// world's query table, so per-call host queries (`world.query`,
    /// `query_count`) cannot grow it without bound. No QueryId is handed out,
    /// so a stale released public id can never alias a scoped call.
    pub fn query_scoped_filtered<R>(
        &mut self,
        component_ids: &[ComponentId],
        exclude: &[ComponentId],
        f: impl FnOnce(Option<QueryBatches<'_>>) -> R,
    ) -> R {
        let Some(desc) = Self::filtered_query_desc(component_ids, exclude) else {
            return f(None);
        };
        let q = unsafe { sys::ecs_query_init(self.inner, &desc) };
        if q.is_null() {
            panic!(
                "ecs_query_init failed for component IDs: {:?}",
                component_ids
            );
        }
        // fini even if `f` panics: the host keeps running.
        struct QueryFini(*mut sys::ecs_query_t);
        impl Drop for QueryFini {
            fn drop(&mut self) {
                // SAFETY: the guard owns the live query and outlasts its iterator.
                unsafe { sys::ecs_query_fini(self.0) };
            }
        }
        let _fini = QueryFini(q);
        let batches = unsafe { self.query_batches_raw(q, false) };
        f(Some(batches))
    }

    /// Release a previously prepared query.
    pub fn query_release(&mut self, query_id: QueryId) {
        if let Some(q) = self.queries.get_mut(query_id) {
            if !q.query.is_null() {
                unsafe {
                    sys::ecs_query_fini(q.query);
                }
                q.query = std::ptr::null_mut();
            }
        }
    }

    /// Returns an iterator over archetype batches for a prepared query.
    /// Each batch gives contiguous pointers to entity IDs and component columns.
    pub fn query_batches(&self, query_id: QueryId) -> Option<QueryBatches<'_>> {
        let q = self.queries.get(query_id)?;
        if q.query.is_null() {
            return None;
        }
        Some(unsafe { self.query_batches_raw(q.query, q.detect_changes) })
    }

    /// Build the batch iterator for an already-initialized flecs query.
    ///
    /// Inline (not boxed): `ecs_query_iter` returns a self-contained value and
    /// `ecs_query_next` mutates it in place, so a stack-owned iterator needs no
    /// heap allocation.
    ///
    /// # Safety
    /// `q` must be a live flecs query on this world.
    unsafe fn query_batches_raw(
        &self,
        q: *mut sys::ecs_query_t,
        detect_changes: bool,
    ) -> QueryBatches<'_> {
        let it = unsafe { sys::ecs_query_iter(self.inner, q) };
        QueryBatches {
            it,
            detect_changes,
            skip_marks: false,
            done: false,
            _marker: std::marker::PhantomData,
        }
    }

    /// Mark an existing component as changed without writing it (Flecs
    /// `ecs_modified_id`): detect-changes queries report the entity's table
    /// changed on their next iteration. Raw memory writes (net apply,
    /// interpolation) must pair with this or the change is invisible to them.
    pub fn mark_changed(&self, entity: EntityId, comp: ComponentId) {
        crate::ecs_validate::assert_component_id(comp, "mark_changed");
        crate::ecs_validate::assert_entity_alive(self, entity, "mark_changed");
        unsafe { sys::ecs_modified_id(self.inner, entity, comp) };
    }

    /// Visit the direct `(ChildOf, _)` children of `entity` (relationship
    /// index lookup, no query). Order is unspecified.
    pub fn for_each_child(&self, entity: EntityId, mut f: impl FnMut(EntityId)) {
        unsafe {
            let mut it = sys::ecs_children(self.inner, entity);
            while sys::ecs_children_next(&mut it) {
                let ids = std::slice::from_raw_parts(it.entities, it.count as usize);
                for &child in ids {
                    f(child);
                }
            }
        }
    }
}

/// A batch of entities sharing the same archetype table.
/// `entities` points to a contiguous array of `count` entity IDs.
/// `columns[f]` points to the start of field `f`'s data — a contiguous array of `count` elements.
/// Access as: `slice::from_raw_parts(columns[f] as *const T, count)`
pub struct QueryBatch {
    pub entities: *const EntityId,
    pub count: usize,
    pub columns: Vec<*const std::ffi::c_void>,
    pub sizes: Vec<usize>,
    /// Any row's monitored component was written since this query last
    /// iterated the table (or the table newly matched / gained rows). Always
    /// `false` unless the query was prepared with
    /// [`World::query_prepare_detect_changes`]; **per table** — one changed
    /// row marks the whole batch changed.
    pub changed: bool,
}

pub struct QueryBatches<'a> {
    it: sys::ecs_iter_t,
    detect_changes: bool,
    skip_marks: bool,
    done: bool,
    _marker: std::marker::PhantomData<&'a World>,
}

impl<'a> QueryBatches<'a> {
    /// Treat this iteration as a pure read: flecs' `EcsIterSkip` is set for
    /// every `next` call, so the tables' shared dirty state is not bumped
    /// while walking (in this flecs build, a plain query iteration marks its
    /// matched tables even for `In` terms, which would make change-detected
    /// syncs re-visit them). Call before the first `next`. Writers must NOT
    /// use this — their in-place writes rely on the automatic marking.
    pub fn read_only(&mut self) {
        self.skip_marks = true;
    }
}

impl Drop for QueryBatches<'_> {
    fn drop(&mut self) {
        // Flecs finalizes the iterator itself when `ecs_query_next` returns false.
        if !self.done {
            if self.skip_marks {
                self.it.flags |= sys::EcsIterSkip;
            }
            // SAFETY: the unfinished iterator still belongs to a live query.
            unsafe { sys::ecs_iter_fini(&mut self.it) };
        }
    }
}

impl<'a> Iterator for QueryBatches<'a> {
    type Item = QueryBatch;

    fn next(&mut self) -> Option<QueryBatch> {
        if self.done {
            return None;
        }
        unsafe {
            // Re-asserted every call: ecs_query_next consults EcsIterSkip for
            // the previous batch's change handling, then clears it.
            if self.skip_marks {
                self.it.flags |= sys::EcsIterSkip;
            }
            if !sys::ecs_query_next(&mut self.it) {
                self.done = true;
                return None;
            }
            let count = self.it.count as usize;
            let fields = self.it.field_count as usize;
            let mut columns = Vec::with_capacity(fields);
            let mut sizes = Vec::with_capacity(fields);
            for f in 0..fields {
                let size = *self.it.sizes.add(f) as usize;
                // Pair terms like `(ChildOf, *)` have no data (size 0); passing
                // 0 to ecs_field_w_size aborts, so expose a null column instead.
                let col = if size == 0 {
                    std::ptr::null()
                } else {
                    sys::ecs_field_w_size(&self.it, size, f as i8)
                };
                columns.push(col as *const std::ffi::c_void);
                sizes.push(size);
            }
            let changed = self.detect_changes && sys::ecs_iter_changed(&mut self.it);
            Some(QueryBatch {
                entities: self.it.entities,
                count,
                columns,
                sizes,
                changed,
            })
        }
    }
}

/// Alive entity for inspector listing (component *names* only — no field values).
#[derive(Clone, Debug)]
pub struct InspectEntity {
    pub id: EntityId,
    pub name: String,
    pub components: Vec<String>,
}

/// Component type names registered by the engine / gamelib (not flecs builtins).
fn is_game_component_token(token: &str) -> bool {
    // Skip flecs pairs like `(Identifier,Name)` / `(ChildOf,flecs.core)`.
    if token.starts_with('(') {
        return false;
    }
    let base = token.rsplit('.').next().unwrap_or(token);
    matches!(
        base,
        "TransformComponent"
            | "Mesh3D"
            | "DrawMaterial"
            | "CameraComponent"
            | "PointLight"
            | "SpotLight"
            | "SoundEmitter"
            | "EntityName"
            | "LuaScript"
            | "UiDocumentComponent"
            | "SimpleEntity"
            | "Terrain"
            | "TerrainSplatMaterial"
            | "TerrainNeedRebuild"
            | "TerrainCollider"
            | "TerrainRenderer"
            | "PendingAlbedoAtlas"
            | "MeshRenderer"
            | "NetReplicatedComponent"
            | "NetworkEntity"
            | "PrefabId"
            | "CharacterController"
            | "PlayerMovement"
            | "PlayerUse"
            | "FallRescue"
    )
}

impl World {
    /// Snapshot of **game** entities (skips flecs builtins/modules/component types).
    ///
    /// `ecs_get_entities` returns the entire flecs ID space (~200+ core entities).
    /// We only keep entities that own at least one engine/gamelib component.
    pub fn inspect_entities(&self) -> Vec<InspectEntity> {
        let mut out = Vec::new();
        unsafe {
            let entities = sys::ecs_get_entities(self.inner);
            // Flecs packs alive IDs in `[0 .. alive_count)`.
            let n = entities.alive_count.max(0) as usize;
            let ids = std::slice::from_raw_parts(entities.ids, n);
            for &entity in ids {
                if !sys::ecs_is_alive(self.inner, entity) {
                    continue;
                }

                let mut raw_parts: Vec<String> = Vec::new();
                let type_ptr = sys::ecs_get_type(self.inner, entity);
                if !type_ptr.is_null() {
                    let tp = sys::ecs_type_str(self.inner, type_ptr);
                    if !tp.is_null() {
                        let s = CStr::from_ptr(tp).to_string_lossy().into_owned();
                        if let Some(free_fn) = sys::ecs_os_api.free_ {
                            free_fn(tp as *mut std::ffi::c_void);
                        }
                        for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                            raw_parts.push(part.to_string());
                        }
                    }
                }

                let components: Vec<String> = raw_parts
                    .iter()
                    .filter(|p| is_game_component_token(p) || self.inspect.contains(p))
                    .cloned()
                    .collect();
                if components.is_empty() {
                    continue;
                }

                let name_ptr = sys::ecs_get_name(self.inner, entity);
                let name = if name_ptr.is_null() {
                    format!("0x{entity:x}")
                } else {
                    CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
                };

                out.push(InspectEntity {
                    id: entity,
                    name,
                    components,
                });
            }
        }
        out
    }

    /// Snapshot of a **single** game entity by id, same filtering as
    /// [`World::inspect_entities`] (skips flecs builtins and entities that own
    /// no engine/gamelib component). Returns `None` when the entity is not
    /// alive or has no game components.
    pub fn inspect_entity(&self, entity: EntityId) -> Option<InspectEntity> {
        unsafe {
            if !sys::ecs_is_alive(self.inner, entity) {
                return None;
            }

            let mut raw_parts: Vec<String> = Vec::new();
            let type_ptr = sys::ecs_get_type(self.inner, entity);
            if !type_ptr.is_null() {
                let tp = sys::ecs_type_str(self.inner, type_ptr);
                if !tp.is_null() {
                    let s = CStr::from_ptr(tp).to_string_lossy().into_owned();
                    if let Some(free_fn) = sys::ecs_os_api.free_ {
                        free_fn(tp as *mut std::ffi::c_void);
                    }
                    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                        raw_parts.push(part.to_string());
                    }
                }
            }

            let components: Vec<String> = raw_parts
                .iter()
                .filter(|p| is_game_component_token(p) || self.inspect.contains(p))
                .cloned()
                .collect();
            if components.is_empty() {
                return None;
            }

            let name_ptr = sys::ecs_get_name(self.inner, entity);
            let name = if name_ptr.is_null() {
                format!("0x{entity:x}")
            } else {
                CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
            };

            Some(InspectEntity {
                id: entity,
                name,
                components,
            })
        }
    }

    /// Every game component token on one entity (no whitelist filtering).
    ///
    /// Skips flecs pairs like `(Identifier,Name)` and `flecs.*` builtins, so
    /// engine + gamelib components (registered for inspection or not) remain.
    /// Used by the inspector entity-detail dump, which must enumerate ALL
    /// components instead of only the whitelisted ones.
    pub fn inspect_entity_all_components(&self, entity: EntityId) -> Vec<String> {
        let mut out = Vec::new();
        unsafe {
            let type_ptr = sys::ecs_get_type(self.inner, entity);
            if type_ptr.is_null() {
                return out;
            }
            let tp = sys::ecs_type_str(self.inner, type_ptr);
            if tp.is_null() {
                return out;
            }
            let s = CStr::from_ptr(tp).to_string_lossy().into_owned();
            if let Some(free_fn) = sys::ecs_os_api.free_ {
                free_fn(tp as *mut std::ffi::c_void);
            }
            for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
                // Skip flecs pairs `(X,Y)` — the comma split can also leave a
                // trailing `Y)` fragment — and `flecs.*` builtin identifiers.
                if part.contains('(')
                    || part.contains(')')
                    || part.split('.').next() == Some("flecs")
                {
                    continue;
                }
                out.push(part.to_string());
            }
        }
        out
    }
}

pub fn install_panic_hook(world: &World) {
    use std::sync::Once;
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let ptr = world.inner as usize;
        std::panic::set_hook(Box::new(move |info| {
            let path = "crash_world_dump.txt";
            let w = ptr as *mut sys::ecs_world_t;
            dump_world_from_ptr(w, path);
            log::error!("Panic occurred — world dumped to {}", path);
            if let Some(s) = info.payload().downcast_ref::<&str>() {
                log::error!("Panic: {}", s);
            } else if let Some(s) = info.payload().downcast_ref::<String>() {
                log::error!("Panic: {}", s);
            }
            if let Some(loc) = info.location() {
                log::error!("at {}:{}:{}", loc.file(), loc.line(), loc.column());
            }
        }));
    });
}

fn dump_world_from_ptr(world_ptr: *mut sys::ecs_world_t, path: &str) {
    let mut output = String::new();
    output.push_str("=== World Dump (panic) ===\n");

    unsafe {
        let entities = sys::ecs_get_entities(world_ptr);

        output.push_str(&format!(
            "Entity slots: count={}, alive={}\n",
            entities.count, entities.alive_count
        ));

        let ids = std::slice::from_raw_parts(entities.ids, entities.count as usize);
        let mut alive = 0;
        for &entity in ids {
            if !sys::ecs_is_alive(world_ptr, entity) {
                continue;
            }
            alive += 1;
            let name_ptr = sys::ecs_get_name(world_ptr, entity);
            let name = if name_ptr.is_null() {
                "(unnamed)".to_string()
            } else {
                CStr::from_ptr(name_ptr).to_string_lossy().into_owned()
            };

            let type_ptr = sys::ecs_get_type(world_ptr, entity);
            let type_str = if type_ptr.is_null() {
                "(no components)".to_string()
            } else {
                let tp = sys::ecs_type_str(world_ptr, type_ptr);
                if tp.is_null() {
                    "(null type)".to_string()
                } else {
                    let s = CStr::from_ptr(tp).to_string_lossy().into_owned();
                    if let Some(free_fn) = sys::ecs_os_api.free_ {
                        free_fn(tp as *mut std::ffi::c_void);
                    }
                    s
                }
            };

            output.push_str(&format!("  0x{:08x} '{}' : {}\n", entity, name, type_str));
        }
        output.insert_str(
            output.find('\n').unwrap() + 1,
            &format!("Actually alive (scanned): {}\n", alive),
        );
    }

    let _ = std::fs::write(path, &output);
}

impl Drop for World {
    fn drop(&mut self) {
        unsafe {
            for q in &self.queries {
                if !q.query.is_null() {
                    sys::ecs_query_fini(q.query);
                }
            }
            for slot in self.stages.lock().unwrap().by_name.values() {
                if !slot.query.is_null() {
                    sys::ecs_query_fini(slot.query);
                }
            }
            sys::ecs_fini(self.inner);
            // The observers are gone with the Flecs world; reclaim their handles.
            // SAFETY: each handle came from `Arc::into_raw` of a count that
            // this `World` still owns (see `World::new`).
            if !self.entity_revs_handle.is_null() {
                drop(Arc::from_raw(self.entity_revs_handle));
            }
            if !self.transform_invalidations_handle.is_null() {
                drop(Arc::from_raw(self.transform_invalidations_handle));
            }
        }
    }
}

fn short_type_name<T: ?Sized>() -> &'static str {
    let full = std::any::type_name::<T>();
    full.split("::").last().unwrap_or(full)
}

type LayoutHook = fn(ComponentId, &crate::layout_meta::LayoutMeta);

fn layout_hook() -> Option<LayoutHook> {
    *LAYOUT_HOOK.lock().unwrap()
}

static LAYOUT_HOOK: Mutex<Option<LayoutHook>> = Mutex::new(None);

/// Engine-common property registry listens here. Not a Flecs type.
pub fn set_layout_hook(hook: LayoutHook) {
    *LAYOUT_HOOK.lock().unwrap() = Some(hook);
}

#[cfg(test)]
mod typed_component_tests {
    use super::*;

    #[repr(transparent)]
    struct RegistrationProbe(u32);

    #[test]
    fn typed_components_are_local_to_the_world() {
        let first = World::new();
        let first_id = first.component_init::<RegistrationProbe>();
        let entity = first.spawn();
        first.set(entity, first_id, RegistrationProbe(7));

        // Primitive names such as `u64` are already owned by Flecs meta.
        #[repr(transparent)]
        struct OtherRegistration(u64);
        let second = World::new();
        second.component_init::<OtherRegistration>();
        let second_id = second.component_init::<RegistrationProbe>();
        assert_ne!(first_id, second_id);
        assert_eq!(second.component_lookup("RegistrationProbe"), Some(second_id));
        assert_eq!(second.component_size(second_id), Some(4));

        let first_again = first.component_init::<RegistrationProbe>();
        assert_eq!(first_again, first_id);
        assert_eq!(first.get::<u32>(entity, first_again), Some(7));
    }

    #[test]
    fn typed_component_reregisters_after_delete() {
        let world = World::new();
        let old = world.component_init::<RegistrationProbe>();
        world.destroy(old);

        let current = world.component_init::<RegistrationProbe>();
        assert_ne!(current, old);
        let entity = world.spawn();
        world.set(entity, current, RegistrationProbe(9));
        assert_eq!(world.component_lookup("RegistrationProbe"), Some(current));
        assert_eq!(world.get::<u32>(entity, current), Some(9));
    }

    #[test]
    #[should_panic(expected = "size must be > 0")]
    fn typed_component_with_same_short_name_still_validates_layout() {
        mod empty {
            pub struct RegistrationProbe;
        }

        let world = World::new();
        world.component_init::<RegistrationProbe>();
        world.component_init::<empty::RegistrationProbe>();
    }

    #[test]
    fn typed_component_respects_flecs_scope_and_prefix() {
        let world = World::new();
        let root = world.component_init::<RegistrationProbe>();
        let scope = world.spawn();
        let scoped = world.spawn_child(scope);
        world.set_entity_name(scoped, "Probe");

        // SAFETY: The world is owned by this thread. Flecs copies entity
        // names, but borrows the static prefix until it is restored.
        let from_scope = unsafe {
            // Symbols are globally unique even when names are scoped.
            sys::ecs_set_symbol(world.inner, root, ptr::null());
            let previous_scope = sys::ecs_set_scope(world.inner, scope);
            let previous_prefix = sys::ecs_set_name_prefix(world.inner, c"Registration".as_ptr());
            let result = world.component_init::<RegistrationProbe>();
            sys::ecs_set_name_prefix(world.inner, previous_prefix);
            sys::ecs_set_scope(world.inner, previous_scope);
            result
        };
        assert_eq!(from_scope, scoped);
        assert_eq!(world.component_size(scoped), Some(4));
    }
}

#[cfg(test)]
mod stage_tests {
    use super::*;

    extern "C" fn count_runs(
        _entities: *const EntityId,
        _count: u32,
        _fields: *const *const c_void,
        _field_count: u32,
        _sizes: *const usize,
        _dt: f32,
        user: *mut c_void,
    ) {
        unsafe { *(user as *mut u32) += 1 };
    }

    /// Entities of batches the detect-changes query reports as changed since
    /// its last iteration (the exact signal [`sync_world_transforms`] uses).
    fn changed_entities(world: &World, query: QueryId) -> Vec<EntityId> {
        let mut out = Vec::new();
        if let Some(batches) = world.query_batches(query) {
            for batch in batches {
                let ents = unsafe { std::slice::from_raw_parts(batch.entities, batch.count) };
                if batch.changed {
                    out.extend_from_slice(ents);
                }
            }
        }
        out
    }

    #[test]
    fn filtered_query_excludes_each_role_independently() {
        let mut world = World::new();
        #[derive(Clone, Copy)]
        struct Script {
            _id: u32,
        }
        #[derive(Clone, Copy)]
        struct Attached {
            _id: u16,
        }
        #[derive(Clone, Copy)]
        struct Emitter {
            _id: u8,
        }
        let script = world.component_init::<Script>();
        let attached = world.component_init::<Attached>();
        let emitter = world.component_init::<Emitter>();
        let plain = world.spawn();
        let sound = world.spawn();
        let ready = world.spawn();
        for entity in [plain, sound, ready] {
            world.set(entity, script, Script { _id: 1 });
        }
        world.set(sound, emitter, Emitter { _id: 1 });
        world.set(ready, attached, Attached { _id: 1 });
        let query = world.query_prepare_filtered(&[script], &[attached, emitter]);
        let mut ids = Vec::new();
        for batch in world.query_batches(query).unwrap() {
            ids.extend_from_slice(unsafe {
                std::slice::from_raw_parts(batch.entities, batch.count)
            });
        }
        world.query_release(query);
        assert_eq!(ids, [plain]);
    }

    /// A long burst of scoped transient queries must not grow the prepared-query
    /// table, and a stale released public id must stay dead (never alias a new
    /// prepared query).
    #[test]
    fn scoped_transient_queries_do_not_grow_table_or_revive_released_ids() {
        let mut world = World::new();
        #[derive(Clone, Copy)]
        struct Script {
            _id: u32,
        }
        #[derive(Clone, Copy)]
        struct Attached {
            _id: u16,
        }
        #[derive(Clone, Copy)]
        struct Emitter {
            _id: u8,
        }
        let script = world.component_init::<Script>();
        let attached = world.component_init::<Attached>();
        let emitter = world.component_init::<Emitter>();
        let plain = world.spawn();
        let sound = world.spawn();
        let ready = world.spawn();
        for entity in [plain, sound, ready] {
            world.set(entity, script, Script { _id: 1 });
        }
        world.set(sound, emitter, Emitter { _id: 1 });
        world.set(ready, attached, Attached { _id: 1 });

        // Persistent handle prepared and released: the stale id under test.
        let stale = world.query_prepare_filtered(&[script], &[]);
        world.query_release(stale);

        // Scoped call sees the same result as the persistent equivalent.
        let mut scoped_ids = Vec::new();
        world.query_scoped_filtered(&[script], &[attached, emitter], |batches| {
            if let Some(batches) = batches {
                for batch in batches {
                    scoped_ids.extend_from_slice(unsafe {
                        std::slice::from_raw_parts(batch.entities, batch.count)
                    });
                }
            }
        });
        assert_eq!(scoped_ids, [plain]);

        // Dropping a scoped iterator after its first batch must also release
        // the Flecs iterator before the query itself is destroyed.
        world.query_scoped_filtered(&[script], &[attached, emitter], |batches| {
            let mut batches = batches.unwrap();
            let first = batches.next().unwrap();
            assert_eq!(first.count, 1);
            assert_eq!(unsafe { *first.entities }, plain);
        });

        // Long burst of transient queries: table must not grow, even when the
        // caller never starts iteration.
        for _ in 0..10_000 {
            world.query_scoped_filtered(&[script], &[], |_batches| ());
        }
        let after = world.query_prepare_filtered(&[script], &[]);
        assert_eq!(after, stale + 1);
        assert!(world.query_batches(stale).is_none());
        world.query_release(after);
    }

    /// Detect-changes queries: per-table changed flags, cascade ordering,
    /// `mark_changed` visibility, per-query independence, and settled frames
    /// staying settled.
    #[test]
    fn detect_changes_reports_tables_and_cascade_orders_parents_first() {
        #[derive(Clone, Copy)]
        struct ProbeXf {
            pos: [f32; 4],
        }
        let mut world = World::new();
        let tid = world.component_init::<ProbeXf>();
        let q_roots = world.query_prepare_detect_changes("ProbeXf, !(ChildOf, *)");
        let q_parented = world.query_prepare_detect_changes(
            "ProbeXf, (ChildOf, *), [none] ?ProbeXf(cascade ChildOf)",
        );

        let root = world.spawn();
        world.set(root, tid, ProbeXf { pos: [0.0; 4] });
        let mid = world.spawn_child(root);
        world.set(mid, tid, ProbeXf { pos: [1.0; 4] });
        let leaf = world.spawn_child(mid);
        world.set(leaf, tid, ProbeXf { pos: [2.0; 4] });

        // First frame: every table newly matched → changed. The parented
        // query reports mid and leaf (cascade-ordered), the roots query root.
        assert_eq!(
            changed_entities(&world, q_parented),
            vec![mid, leaf],
            "cascade must order parents first"
        );
        assert_eq!(changed_entities(&world, q_roots), vec![root]);

        // Second frame with no writes: nothing changed.
        assert!(changed_entities(&world, q_parented).is_empty());
        assert!(changed_entities(&world, q_roots).is_empty());

        // `mark_changed` (no data write) marks the entity's table changed.
        world.mark_changed(mid, tid);
        assert_eq!(changed_entities(&world, q_parented), vec![mid]);

        // A write only flags tables of the query it belongs to. Root's table
        // is matched by the roots query only — and a parent VALUE change
        // never flags child tables (the cascade term matches the parent's
        // table, not the child's): the sync propagates that itself.
        world.set(root, tid, ProbeXf { pos: [9.0; 4] });
        assert_eq!(changed_entities(&world, q_roots), vec![root]);
        assert!(
            changed_entities(&world, q_parented).is_empty(),
            "parent value change does not flag child tables"
        );

        // Cascade ordering under changes: parents (depth 1) before children
        // (depth 2) when both moved.
        world.set(mid, tid, ProbeXf { pos: [6.0; 4] });
        world.set(leaf, tid, ProbeXf { pos: [6.0; 4] });
        assert_eq!(
            changed_entities(&world, q_parented),
            vec![mid, leaf],
            "cascade must order parents first"
        );

        // Moving a parent again does not mark the child's own table.
        world.set(mid, tid, ProbeXf { pos: [7.0; 4] });
        assert_eq!(changed_entities(&world, q_parented), vec![mid]);

        // `for_each_child` visits direct children only.
        let mut kids = Vec::new();
        world.for_each_child(root, |c| kids.push(c));
        assert_eq!(kids, vec![mid]);
        kids.clear();
        world.for_each_child(mid, |c| kids.push(c));
        assert_eq!(kids, vec![leaf]);
    }

    /// The cascade term's structural rematch (a parent loses the component it
    /// matches) does **not** set the child table's changed flag — flecs flags
    /// only writes to `$this`-matched components. Parent-removal is therefore
    /// the sync's responsibility (it propagates value changes itself); a
    /// parent component being *removed* mid-session is out of its model and
    /// documented in [`sync_world_transforms`].
    #[test]
    fn parent_structural_change_does_not_flag_child_tables() {
        #[derive(Clone, Copy)]
        struct ProbeXf {
            pos: [f32; 4],
        }
        let mut world = World::new();
        let tid = world.component_init::<ProbeXf>();
        let q_parented = world.query_prepare_detect_changes(
            "ProbeXf, (ChildOf, *), [none] ?ProbeXf(cascade ChildOf)",
        );

        let parent = world.spawn();
        world.set(parent, tid, ProbeXf { pos: [0.0; 4] });
        let child = world.spawn_child(parent);
        world.set(child, tid, ProbeXf { pos: [1.0; 4] });

        assert_eq!(changed_entities(&world, q_parented), vec![child]);

        world.remove(parent, tid);
        // The child still matches (its own component is intact) but its table
        // is not flagged: the rematch touched only the departed parent's row.
        assert!(
            !changed_entities(&world, q_parented).contains(&child),
            "structural parent change does not flag the child table"
        );
    }

    #[test]
    fn set_system_stage_replaces_on_update() {
        let world = World::new();
        unsafe {
            let mut tag: sys::ecs_entity_desc_t = std::mem::zeroed();
            tag.name = c"StageProbe".as_ptr();
            let tag_id = sys::ecs_entity_init(world.inner, &tag);
            assert_ne!(tag_id, 0);
            let entity = world.spawn();
            sys::ecs_add_id(world.inner, entity, tag_id);
        }
        let mut runs = 0u32;
        let id = world.register_progress_system(
            "prep",
            "StageProbe",
            count_runs,
            &mut runs as *mut u32 as *mut c_void,
            0.0,
        );
        assert_ne!(id, 0);
        assert_eq!(world.set_system_stage(id, "renderer.prepare"), 0);
        unsafe {
            let phase = sys::ecs_lookup(world.inner, c"renderer.prepare".as_ptr());
            assert_ne!(phase, 0);
            assert!(sys::ecs_has_id(
                world.inner,
                id,
                sys::ecs_make_pair(sys::EcsDependsOn, phase),
            ));
            assert!(!sys::ecs_has_id(
                world.inner,
                id,
                sys::ecs_make_pair(sys::EcsDependsOn, sys::EcsOnUpdate),
            ));
        }
        world.simulate(0.016);
        assert_eq!(runs, 0, "staged system must leave the OnUpdate pipeline");
        world.run_stage("renderer.prepare", 0.016);
        assert_eq!(runs, 1);
        assert_eq!(world.set_system_stage(0, "renderer.prepare"), -1);
        assert_eq!(world.set_system_stage(id, ""), -1);
    }

    /// World-transform sync queries: the native `(ChildOf, _)` pair (and its
    /// negation) split roots from parented entities in the query DSL.
    #[test]
    fn child_of_pair_queries_split_roots_and_children() {
        let mut world = World::new();
        let tid = world.component_init_raw(&crate::world::ComponentDescriptor {
            name: "ProbeTransform".into(),
            size: 64,
            align: 4,
            prefab_apply_user: std::ptr::null_mut(),
            prefab_apply: None,
            inspect_schema_cbor: Vec::new(),
            inspect_dump_user: std::ptr::null_mut(),
            inspect_dump_native: None,
            inspect_dump_ffi: None,
            layout_meta: Vec::new(),
        });
        let set_probe = |w: &World, e: EntityId| {
            let data = [0u8; 64];
            w.set_raw(e, tid, data.as_ptr() as *const c_void, 64);
        };

        let root = world.spawn();
        set_probe(&world, root);
        let child = world.spawn_child(root);
        set_probe(&world, child);
        let orphan = world.spawn();
        set_probe(&world, orphan);

        let q_parented = world.query_prepare("ProbeTransform, (ChildOf, *)");
        let q_roots = world.query_prepare("ProbeTransform, !(ChildOf, *)");
        let count = |w: &World, q: crate::world::QueryId| {
            w.query_batches(q)
                .map(|b| b.map(|batch| batch.count).sum::<usize>())
                .unwrap_or(0)
        };
        assert_eq!(count(&world, q_parented), 1);
        assert_eq!(count(&world, q_roots), 2);
        assert_eq!(world.get_parent(child), Some(root));
        assert_eq!(world.get_parent(root), None);
        world.set_parent(child, None);
        assert_eq!(world.get_parent(child), None);
        world.set_parent(child, Some(orphan));
        assert_eq!(world.get_parent(child), Some(orphan));
    }

    /// Component add / set / remove (and `ChildOf` writes) bump the
    /// per-entity inspector revision; destroy drops the entry so a recycled
    /// id starts clean.
    #[test]
    fn entity_rev_bumps_on_component_events() {
        let mut world = World::new();
        let tid = world.component_init_raw(&crate::world::ComponentDescriptor {
            name: "RevProbe".into(),
            size: 4,
            align: 4,
            prefab_apply_user: std::ptr::null_mut(),
            prefab_apply: None,
            inspect_schema_cbor: Vec::new(),
            inspect_dump_user: std::ptr::null_mut(),
            inspect_dump_native: None,
            inspect_dump_ffi: None,
            layout_meta: Vec::new(),
        });
        let entity = world.spawn();
        assert_eq!(world.entity_rev(entity), 0, "no component events yet");

        let data = [0u8; 4];
        world.set_raw(entity, tid, data.as_ptr() as *const c_void, 4);
        let after_add = world.entity_rev(entity);
        assert_ne!(after_add, 0, "component add bumps");

        world.set_raw(entity, tid, data.as_ptr() as *const c_void, 4);
        assert!(
            world.entity_rev(entity) > after_add,
            "component set bumps again"
        );

        let parent = world.spawn();
        world.set_parent(entity, Some(parent));
        assert!(
            world.entity_rev(entity) > after_add + 1,
            "ChildOf pair write bumps"
        );

        world.remove(entity, tid);
        assert!(world.entity_rev(entity) > 0, "remove still bumps");

        world.destroy(entity);
        assert_eq!(world.entity_rev(entity), 0, "destroy drops the entry");
    }

    /// Layout-backed inspector snapshot: schema + values read by field offset,
    /// `NO_INSPECT` skipped.
    #[test]
    fn inspect_component_fields_reads_layout_values() {
        use std::mem::{align_of, offset_of, size_of};

        use crate::layout_meta::{
            encode, ComponentRole, FieldFlags, FieldMeta, LayoutMeta, WireKind,
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct InspectProbe {
            count: u32,
            speed: f32,
            label: [u8; 8],
            hidden: u32,
        }

        let meta = LayoutMeta {
            name: "InspectProbe".into(),
            size: size_of::<InspectProbe>() as u32,
            align: align_of::<InspectProbe>() as u32,
            role: ComponentRole::Replicated,
            fields: vec![
                FieldMeta {
                    id: 0,
                    name: "count".into(),
                    offset: offset_of!(InspectProbe, count) as u32,
                    size: 4,
                    align: 4,
                    wire: WireKind::U32,
                    flags: FieldFlags::empty(),
                    doc: None,
                },
                FieldMeta {
                    id: 1,
                    name: "speed".into(),
                    offset: offset_of!(InspectProbe, speed) as u32,
                    size: 4,
                    align: 4,
                    wire: WireKind::F32,
                    flags: FieldFlags::empty(),
                    doc: None,
                },
                FieldMeta {
                    id: 2,
                    name: "label".into(),
                    offset: offset_of!(InspectProbe, label) as u32,
                    size: 8,
                    align: 1,
                    wire: WireKind::Bytes,
                    flags: FieldFlags::empty(),
                    doc: None,
                },
                FieldMeta {
                    id: 3,
                    name: "hidden".into(),
                    offset: offset_of!(InspectProbe, hidden) as u32,
                    size: 4,
                    align: 4,
                    wire: WireKind::U32,
                    flags: FieldFlags::NO_INSPECT,
                    doc: None,
                },
            ],
        };

        let world = World::new();
        let cid = world.component_init_raw(&ComponentDescriptor {
            name: "InspectProbe".into(),
            size: size_of::<InspectProbe>(),
            align: align_of::<InspectProbe>(),
            prefab_apply_user: std::ptr::null_mut(),
            prefab_apply: None,
            inspect_schema_cbor: Vec::new(),
            inspect_dump_user: std::ptr::null_mut(),
            inspect_dump_native: None,
            inspect_dump_ffi: None,
            layout_meta: encode(&meta),
        });

        let entity = world.spawn();
        world.set(
            entity,
            cid,
            InspectProbe {
                count: 7,
                speed: 2.5,
                label: *b"hi\0\0\0\0\0\0",
                hidden: 99,
            },
        );

        let (schema, data) = world
            .inspect_component_fields(entity, "InspectProbe")
            .expect("layout snapshot");
        assert_eq!(data["count"], 7);
        assert_eq!(data["speed"], 2.5);
        assert_eq!(data["label"], "hi");
        assert!(data.get("hidden").is_none(), "NO_INSPECT field hidden");
        let props = schema["properties"].as_object().expect("schema properties");
        assert!(props.contains_key("count"));
        assert!(!props.contains_key("hidden"));

        // An entity without the component reports no snapshot.
        let empty = world.spawn();
        assert!(world
            .inspect_component_fields(empty, "InspectProbe")
            .is_none());
    }

    /// A layout field reaching past the component's registered storage is
    /// skipped rather than read out of bounds.
    #[test]
    fn inspect_component_fields_skips_field_past_component_size() {
        use std::mem::{align_of, size_of};

        use crate::layout_meta::{
            encode, ComponentRole, FieldFlags, FieldMeta, LayoutMeta, WireKind,
        };

        #[derive(Clone, Copy)]
        struct SizeProbe {
            value: u32,
        }

        let meta = LayoutMeta {
            name: "SizeProbe".into(),
            size: size_of::<SizeProbe>() as u32,
            align: align_of::<SizeProbe>() as u32,
            role: ComponentRole::Replicated,
            fields: vec![
                FieldMeta {
                    id: 0,
                    name: "ok".into(),
                    offset: 0,
                    size: 4,
                    align: 4,
                    wire: WireKind::U32,
                    flags: FieldFlags::empty(),
                    doc: None,
                },
                FieldMeta {
                    id: 1,
                    name: "past".into(),
                    offset: 4,
                    size: 4,
                    align: 4,
                    wire: WireKind::U32,
                    flags: FieldFlags::empty(),
                    doc: None,
                },
            ],
        };

        let world = World::new();
        let cid = world.component_init_raw(&ComponentDescriptor {
            name: "SizeProbe".into(),
            size: size_of::<SizeProbe>(),
            align: align_of::<SizeProbe>(),
            prefab_apply_user: std::ptr::null_mut(),
            prefab_apply: None,
            inspect_schema_cbor: Vec::new(),
            inspect_dump_user: std::ptr::null_mut(),
            inspect_dump_native: None,
            inspect_dump_ffi: None,
            layout_meta: encode(&meta),
        });
        let entity = world.spawn();
        world.set(entity, cid, SizeProbe { value: 5 });

        let (_schema, data) = world
            .inspect_component_fields(entity, "SizeProbe")
            .expect("layout snapshot");
        assert_eq!(data["ok"], 5);
        assert!(data.get("past").is_none(), "field past storage skipped");
    }

    /// Prefab apply order: a gamelib FFI applier runs first and owns the
    /// component's defaults; layout reflection only runs when the applier
    /// rejects the value (non-zero code).
    #[test]
    fn prefab_applier_runs_before_layout_reflection() {
        use std::ffi::c_void;
        use std::path::Path;

        use deerpunk_engine_resource::{MeshRegistry, ResourceManager};
        use serde_json::json;

        use crate::layout_meta::{
            encode, ComponentRole, FieldFlags, FieldMeta, LayoutMeta, WireKind,
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct OrderProbe {
            field: u32,
        }

        fn layout(name: &str) -> LayoutMeta {
            LayoutMeta {
                name: name.into(),
                size: std::mem::size_of::<OrderProbe>() as u32,
                align: std::mem::align_of::<OrderProbe>() as u32,
                role: ComponentRole::Replicated,
                fields: vec![FieldMeta {
                    id: 0,
                    name: "field".into(),
                    offset: 0,
                    size: 4,
                    align: 4,
                    wire: WireKind::U32,
                    flags: FieldFlags::empty(),
                    doc: None,
                }],
            }
        }

        extern "C" fn write_seven(
            user: *mut c_void,
            entity: EntityId,
            component_id: ComponentId,
            _cbor: *const u8,
            _len: usize,
        ) -> i32 {
            let world = unsafe { &*(user as *const World) };
            let seven: u32 = 7;
            world.set_raw(
                entity,
                component_id,
                &seven as *const u32 as *const c_void,
                4,
            );
            0
        }

        extern "C" fn reject(
            _user: *mut c_void,
            _entity: EntityId,
            _component_id: ComponentId,
            _cbor: *const u8,
            _len: usize,
        ) -> i32 {
            1
        }

        let world = World::new();
        let typed_id = world.component_init::<OrderProbe>();
        let ok_id = world.component_init_raw(&ComponentDescriptor {
            name: "OrderProbe".into(),
            size: std::mem::size_of::<OrderProbe>(),
            align: std::mem::align_of::<OrderProbe>(),
            prefab_apply_user: &world as *const World as *mut c_void,
            prefab_apply: Some(write_seven),
            inspect_schema_cbor: Vec::new(),
            inspect_dump_user: std::ptr::null_mut(),
            inspect_dump_native: None,
            inspect_dump_ffi: None,
            layout_meta: encode(&layout("OrderProbe")),
        });
        assert_eq!(ok_id, typed_id);
        let reject_id = world.component_init_raw(&ComponentDescriptor {
            name: "RejectProbe".into(),
            size: std::mem::size_of::<OrderProbe>(),
            align: std::mem::align_of::<OrderProbe>(),
            prefab_apply_user: std::ptr::null_mut(),
            prefab_apply: Some(reject),
            inspect_schema_cbor: Vec::new(),
            inspect_dump_user: std::ptr::null_mut(),
            inspect_dump_native: None,
            inspect_dump_ffi: None,
            layout_meta: encode(&layout("RejectProbe")),
        });

        let mut meshes = MeshRegistry::new();
        let resources = ResourceManager::new();
        let gamedir = Path::new(".");

        // Applier accepts: its value (7) survives; the layout path never runs.
        let ok_entity = world.spawn();
        assert!(world
            .try_prefab_apply_registered(
                &mut meshes,
                gamedir,
                &resources,
                ok_entity,
                "OrderProbe",
                &json!({ "field": 1 }),
            )
            .expect("apply"));
        assert_eq!(
            world.get::<u32>(ok_entity, ok_id),
            Some(7),
            "applier value kept; layout reflection must not overwrite"
        );

        // Applier rejects: layout reflection writes the JSON value.
        let reject_entity = world.spawn();
        assert!(world
            .try_prefab_apply_registered(
                &mut meshes,
                gamedir,
                &resources,
                reject_entity,
                "RejectProbe",
                &json!({ "field": 1 }),
            )
            .expect("apply"));
        assert_eq!(
            world.get::<u32>(reject_entity, reject_id),
            Some(1),
            "layout fallback writes the JSON value"
        );
    }
}

#[cfg(test)]
mod read_only_tests {
    use super::*;

    /// Plain query iteration bumps the tables' shared dirty state in this
    /// flecs build (even for `In` terms) — a detect-changes query over the
    /// same component then reports the table changed. `read_only` iteration
    /// must not.
    #[test]
    fn read_only_iteration_leaves_change_state_alone() {
        #[derive(Clone, Copy)]
        struct ProbeXf {
            pos: [f32; 4],
        }
        let mut world = World::new();
        let tid = world.component_init::<ProbeXf>();
        let q_detect = world.query_prepare_detect_changes("ProbeXf");
        let q_plain = world.query_prepare("ProbeXf");

        let ent = world.spawn();
        world.set(ent, tid, ProbeXf { pos: [1.0; 4] });
        // Settle the detect query.
        if let Some(b) = world.query_batches(q_detect) {
            for _ in b {}
        }

        // Plain (non-read-only) iteration dirties the table for the detect
        // query — documented behaviour of the shared dirty state.
        if let Some(mut b) = world.query_batches(q_plain) {
            for _ in b {}
        }
        let mut flagged = false;
        if let Some(b) = world.query_batches(q_detect) {
            for batch in b {
                if batch.changed {
                    flagged = true;
                }
            }
        }
        assert!(flagged, "plain iteration marks the table");

        // And a read-only iteration does not.
        if let Some(mut b) = world.query_batches(q_plain) {
            b.read_only();
            for _ in b {}
        }
        let mut flagged = false;
        if let Some(b) = world.query_batches(q_detect) {
            for batch in b {
                if batch.changed {
                    flagged = true;
                }
            }
        }
        assert!(!flagged, "read_only iteration must not mark the table");
        let _ = ent;
    }

    /// `get_raw` on a destroyed (or stale-generation) id returns null —
    /// `World::get` maps that to `None`, the contract per-entity registries
    /// rely on when pruning entries whose entity despawned. Flecs itself
    /// asserts in `ecs_get_id` for such ids; the engine guard keeps the
    /// documented `Option` contract.
    #[test]
    fn get_raw_is_none_for_destroyed_entity() {
        #[derive(Clone, Copy)]
        struct Probe {
            value: u32,
        }
        let mut world = World::new();
        let tid = world.component_init::<Probe>();

        let ent = world.spawn();
        world.set(ent, tid, Probe { value: 1 });
        assert!(!world.get_raw(ent, tid).is_null());

        world.destroy(ent);
        assert!(world.get_raw(ent, tid).is_null());

        // A never-existed id is equally absent (no abort, no components).
        assert!(world.get_raw(0xdead_beef, tid).is_null());
    }

    /// `memory_usage` reports the flecs heap the world owns and live counts.
    #[test]
    fn memory_usage_reports_live_world() {
        #[derive(Clone, Copy)]
        struct Probe {
            value: u32,
        }
        let world = World::new();
        let before = world.memory_usage();
        assert!(before.bytes > 0, "a live world owns flecs heap");
        assert!(before.components > 0, "builtin component ids exist");

        let tid = world.component_init::<Probe>();
        let ent = world.spawn();
        world.set(ent, tid, Probe { value: 1 });
        assert_eq!(world.get::<Probe>(ent, tid).unwrap().value, 1);
        let after = world.memory_usage();
        assert!(
            after.entities > before.entities,
            "a component-bearing entity must be counted: {before:?} -> {after:?}"
        );
        assert!(
            after.components > before.components,
            "a registered component id must be counted"
        );
    }
}
