//! Runtime asset registry, mesh handles, and built-in loaders under [`loaders`].

pub mod internal_assets;
pub mod loader;
pub mod loaders;
pub mod locale;
pub mod mesh;
pub mod mesh_allocator;
pub mod mesh_content;
pub mod mesh_handle;
pub mod mesh_registry;
pub mod texture_image;

use loader::Loader;
use mesh::Mesh;
pub use mesh_allocator::{
    ForeignMeshAllocator, MeshAllocHandle, MeshAllocator, MeshAllocatorRegistration,
    MeshAllocatorVTable,
};
pub use mesh_handle::MeshHandle;
pub use mesh_registry::MeshRegistry;
use std::any::Any;
use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

pub use internal_assets::{internal_asset, internal_asset_paths, normalize_internal_path};
pub use loader::{LoadOpts, LoadedAsset};
/// OBJ helpers used by scene prefab appliers (MTL diffuse lookup).
pub use loaders::obj;
pub use loaders::{
    fallback_name_to_texgen_uri, register_default_loaders, AudioClip, FileLoader, InternalLoader,
    ShaderLoader, ShaderSource, TexgenLoader,
};

/// Stable id for a loaded (or failed) asset. Survives aliases.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct AssetId(pub u64);

enum ResourceState {
    Pending,
    Loaded(Box<dyn Any + Send>),
    Failed(String),
}

pub struct ResourceHandle<T> {
    id: AssetId,
    inner: Arc<Mutex<ResourceState>>,
    _phantom: std::marker::PhantomData<T>,
}

impl<T: Clone + 'static> ResourceHandle<T> {
    pub fn id(&self) -> AssetId {
        self.id
    }

    pub fn is_loaded(&self) -> bool {
        matches!(*self.inner.lock().unwrap(), ResourceState::Loaded(_))
    }

    pub fn is_failed(&self) -> bool {
        matches!(*self.inner.lock().unwrap(), ResourceState::Failed(_))
    }

    pub fn unwrap(&self) -> T {
        let state = self.inner.lock().unwrap();
        match &*state {
            ResourceState::Loaded(data) => data.downcast_ref::<T>().expect("type mismatch").clone(),
            ResourceState::Pending => panic!("resource not loaded yet"),
            ResourceState::Failed(msg) => panic!("resource failed: {msg}"),
        }
    }

    pub fn try_get(&self) -> Option<T> {
        let state = self.inner.lock().unwrap();
        match &*state {
            ResourceState::Loaded(data) => data.downcast_ref::<T>().cloned(),
            _ => None,
        }
    }
}

impl<T> Clone for ResourceHandle<T> {
    fn clone(&self) -> Self {
        Self {
            id: self.id,
            inner: self.inner.clone(),
            _phantom: std::marker::PhantomData,
        }
    }
}

struct AssetRecord {
    id: AssetId,
    uri: Arc<str>,
    aliases: Vec<Arc<str>>,
    type_name: String,
    size: u64,
    state: Arc<Mutex<ResourceState>>,
}

/// Inspector / debug row.
#[derive(Clone, Debug)]
pub struct AssetInfo {
    pub id: AssetId,
    pub uri: String,
    pub aliases: Vec<String>,
    pub type_name: String,
    pub size: u64,
    pub loaded: bool,
}

struct ResourceManagerInner {
    loaders: HashMap<String, Arc<dyn Loader>>,
    extensions: HashMap<String, String>,
    keys: HashMap<Arc<str>, AssetId>,
    assets: HashMap<AssetId, AssetRecord>,
    next_id: u64,
    base_dir: PathBuf,
    locale: locale::LocaleMount,
    fallback_mesh: Option<Mesh>,
}

impl ResourceManagerInner {
    fn bind_key(&mut self, key: &str, id: AssetId) -> Arc<str> {
        let key = match self.keys.get_key_value(key) {
            Some((key, &current_id)) if current_id == id => return Arc::clone(key),
            Some((key, _)) => Arc::clone(key),
            None => Arc::from(key),
        };
        self.keys.insert(Arc::clone(&key), id);
        key
    }
}

/// Allocations made while a loader runs are attributed to this scope when the
/// binary installs one (see [`set_load_scope_hook`]). The guard is a
/// `Box<dyn Any>` because this crate must not depend on `engine-common`, which
/// owns the domain counters and depends on this crate.
type LoadScope = fn() -> Box<dyn std::any::Any>;
static LOAD_SCOPE: std::sync::OnceLock<LoadScope> = std::sync::OnceLock::new();

/// Install the asset domain scope (called once by the engine binary). Unset, a
/// loader call simply runs untagged.
pub fn set_load_scope_hook(hook: LoadScope) {
    let _ = LOAD_SCOPE.set(hook);
}

/// Asset cache + loader registry. All mutation is interior (`RefCell`); use `&self` for [`load`].
pub struct ResourceManager {
    inner: RefCell<ResourceManagerInner>,
}

impl ResourceManager {
    pub fn new() -> Self {
        Self {
            inner: RefCell::new(ResourceManagerInner {
                loaders: HashMap::new(),
                extensions: HashMap::new(),
                keys: HashMap::new(),
                assets: HashMap::new(),
                next_id: 1,
                base_dir: PathBuf::new(),
                locale: locale::LocaleMount::default(),
                fallback_mesh: None,
            }),
        }
    }

    /// Configure before loading client content. Cached keys remain logical URIs.
    pub fn set_locale(&self, locale: locale::LocaleMount) {
        self.inner.borrow_mut().locale = locale;
    }

    pub fn set_base_dir(&self, dir: impl Into<PathBuf>) {
        let dir = dir.into();
        let mut inner = self.inner.borrow_mut();
        if inner.loaders.contains_key("shader") {
            Self::register_loader_inner(
                &mut inner,
                Box::new(loaders::ShaderLoader { root: dir.clone() }),
            );
        }
        if inner.loaders.contains_key("file") {
            Self::register_loader_inner(
                &mut inner,
                Box::new(loaders::FileLoader { root: dir.clone() }),
            );
        }
        inner.base_dir = dir;
    }

    pub fn base_dir(&self) -> PathBuf {
        self.inner.borrow().base_dir.clone()
    }

    /// Drop a cached asset so the next [`load`] re-reads from disk.
    pub fn evict(&self, uri: &str) {
        let mut inner = self.inner.borrow_mut();
        let Some(id) = inner.keys.remove(uri) else {
            return;
        };
        if let Some(rec) = inner.assets.remove(&id) {
            inner.keys.remove(&rec.uri);
            for alias in &rec.aliases {
                inner.keys.remove(alias);
            }
        }
    }

    pub fn register_loader(&self, loader: Box<dyn Loader>) {
        let mut inner = self.inner.borrow_mut();
        Self::register_loader_inner(&mut inner, loader);
    }

    fn register_loader_inner(inner: &mut ResourceManagerInner, loader: Box<dyn Loader>) {
        let id = loader.id().to_string();
        for ext in loader.extensions() {
            inner
                .extensions
                .insert(ext.to_ascii_lowercase(), id.clone());
        }
        inner.loaders.insert(id, Arc::from(loader));
    }

    pub fn set_fallback_mesh(&self, mesh: Mesh) {
        self.inner.borrow_mut().fallback_mesh = Some(mesh);
    }

    /// Load with default options (extension / URI protocol selects loader).
    pub fn load<T: Clone + Send + 'static>(&self, uri: &str) -> ResourceHandle<T> {
        self.load_with(uri, LoadOpts::default())
    }

    /// Load with explicit loader / alias. Re-entrant: loaders may call `load` again on `&self`.
    pub fn load_with<T: Clone + Send + 'static>(
        &self,
        uri: &str,
        opts: LoadOpts,
    ) -> ResourceHandle<T> {
        if let Some(handle) = self.lookup_cached::<T>(uri) {
            if let Some(alias) = opts.alias.as_deref() {
                self.bind_alias_str(handle.id(), alias);
            }
            return handle;
        }

        let (protocol, path, query) = parse_uri(uri);
        let (id, state, loader, fallback_mesh, replacement) = {
            let mut inner = self.inner.borrow_mut();
            if let Some(&id) = inner.keys.get(uri) {
                // A cache miss for a live record means the previous load failed.
                // Rebind the existing key below, keeping its bytes for the retry.
                inner.assets.remove(&id);
            }

            let id = AssetId(inner.next_id);
            inner.next_id += 1;

            let state = Arc::new(Mutex::new(ResourceState::Pending));
            let loader_id = Self::resolve_loader_id_inner(&inner, &opts, protocol, path, &query);
            let replacement = if loader_id == "file" {
                inner.locale.replacement(Path::new(path))
            } else {
                None
            };
            let loader = inner.loaders.get(loader_id).cloned();
            let fallback_mesh = inner.fallback_mesh.clone();

            let mut aliases = Vec::new();
            if let Some(alias) = opts.alias.as_deref() {
                aliases.push(inner.bind_key(alias, id));
            }
            let key = inner.bind_key(uri, id);
            inner.assets.insert(
                id,
                AssetRecord {
                    id,
                    uri: key,
                    aliases,
                    type_name: "pending".into(),
                    size: 0,
                    state: state.clone(),
                },
            );

            (id, state, loader, fallback_mesh, replacement)
        };

        // Attribute allocations the loader makes to the asset domain (no-op
        // when the binary did not install a scope).
        let load_scope = LOAD_SCOPE.get().map(|hook| hook());
        let source = replacement
            .as_deref()
            .and_then(Path::to_str)
            .unwrap_or(path);
        let load_result = loader.as_ref().map(|l| l.load(source, &query));
        drop(load_scope);

        let (type_name, size) = match load_result {
            None => {
                let msg = "no loader for resolved id";
                *state.lock().unwrap() = ResourceState::Failed(msg.to_string());
                ("unknown".to_string(), 0u64)
            }
            Some(Err(msg)) => {
                eprintln!("[resource] failed to load {uri}: {msg}");
                if let Some(fb) = &fallback_mesh {
                    if std::any::TypeId::of::<T>() == std::any::TypeId::of::<Mesh>() {
                        *state.lock().unwrap() = ResourceState::Loaded(Box::new(fb.clone()));
                        ("mesh".into(), 0)
                    } else {
                        *state.lock().unwrap() = ResourceState::Failed(msg);
                        ("unknown".into(), 0)
                    }
                } else {
                    *state.lock().unwrap() = ResourceState::Failed(msg);
                    ("unknown".into(), 0)
                }
            }
            Some(Ok(LoadedAsset {
                data,
                size: sz,
                type_name: tn,
            })) => {
                *state.lock().unwrap() = ResourceState::Loaded(data);
                (tn.to_string(), sz)
            }
        };

        {
            let mut inner = self.inner.borrow_mut();
            if let Some(rec) = inner.assets.get_mut(&id) {
                rec.type_name = type_name;
                rec.size = size;
            }
        }

        ResourceHandle {
            id,
            inner: state,
            _phantom: std::marker::PhantomData,
        }
    }

    fn lookup_cached<T: Clone + Send + 'static>(&self, key: &str) -> Option<ResourceHandle<T>> {
        let inner = self.inner.borrow();
        let &id = inner.keys.get(key)?;
        let rec = inner.assets.get(&id)?;
        if matches!(*rec.state.lock().unwrap(), ResourceState::Failed(_)) {
            return None;
        }
        Some(ResourceHandle {
            id,
            inner: rec.state.clone(),
            _phantom: std::marker::PhantomData,
        })
    }

    /// Bind an extra key to an existing asset.
    pub fn bind_alias(&self, id: AssetId, alias: impl Into<String>) {
        let alias = alias.into();
        self.bind_alias_str(id, &alias);
    }

    fn bind_alias_str(&self, id: AssetId, alias: &str) {
        let mut inner = self.inner.borrow_mut();
        let key = inner.bind_key(alias, id);
        if let Some(rec) = inner.assets.get_mut(&id) {
            if rec.uri.as_ref() != alias && !rec.aliases.iter().any(|a| a.as_ref() == alias) {
                rec.aliases.push(key);
            }
        }
    }

    /// Look up a previously loaded asset by id.
    pub fn handle<T: Clone + Send + 'static>(&self, id: AssetId) -> Option<ResourceHandle<T>> {
        let inner = self.inner.borrow();
        let rec = inner.assets.get(&id)?;
        Some(ResourceHandle {
            id,
            inner: rec.state.clone(),
            _phantom: std::marker::PhantomData,
        })
    }

    /// Insert an already-built asset (virtual / host-published). Dedupes by `uri` key.
    pub fn register_loaded<T: Clone + Send + 'static>(
        &self,
        uri: &str,
        value: T,
        type_name: &str,
    ) -> ResourceHandle<T> {
        if let Some(existing) = self.lookup_cached::<T>(uri) {
            return existing;
        }
        let mut inner = self.inner.borrow_mut();
        let id = AssetId(inner.next_id);
        inner.next_id += 1;
        let state = Arc::new(Mutex::new(ResourceState::Loaded(Box::new(value))));
        let key = inner.bind_key(uri, id);
        inner.assets.insert(
            id,
            AssetRecord {
                id,
                uri: key,
                aliases: Vec::new(),
                type_name: type_name.to_string(),
                size: 0,
                state: state.clone(),
            },
        );
        ResourceHandle {
            id,
            inner: state,
            _phantom: std::marker::PhantomData,
        }
    }

    pub fn uri_for(&self, id: AssetId) -> Option<String> {
        self.inner
            .borrow()
            .assets
            .get(&id)
            .map(|r| r.uri.to_string())
    }

    pub fn is_loaded(&self, id: AssetId) -> bool {
        let inner = self.inner.borrow();
        let Some(rec) = inner.assets.get(&id) else {
            return false;
        };
        let state = rec.state.lock().unwrap();
        matches!(*state, ResourceState::Loaded(_))
    }

    pub fn list_assets(&self) -> Vec<AssetInfo> {
        let inner = self.inner.borrow();
        let mut out: Vec<AssetInfo> = inner
            .assets
            .values()
            .map(|r| {
                let loaded = matches!(*r.state.lock().unwrap(), ResourceState::Loaded(_));
                AssetInfo {
                    id: r.id,
                    uri: r.uri.to_string(),
                    aliases: r.aliases.iter().map(|alias| alias.to_string()).collect(),
                    type_name: r.type_name.clone(),
                    size: r.size,
                    loaded,
                }
            })
            .collect();
        out.sort_by_key(|a| a.id.0);
        out
    }

    /// Total bytes and asset count of the cache: the sum of the per-asset
    /// sizes plus how many entries there are. Cheaper than [`Self::list_assets`]
    /// for callers that only want the totals (`memlist`).
    pub fn memory_usage(&self) -> (u64, u64) {
        let inner = self.inner.borrow();
        let bytes = inner.assets.values().map(|r| r.size).sum();
        (bytes, inner.assets.len() as u64)
    }

    fn resolve_loader_id_inner<'a>(
        inner: &'a ResourceManagerInner,
        opts: &LoadOpts,
        protocol: &'a str,
        path: &str,
        query: &'a str,
    ) -> &'a str {
        if let Some(id) = opts.loader {
            return id;
        }
        // Non-file URI schemes with a registered loader win over extension
        // rules — e.g. `internal://…wgsl` must hit the internal loader, not
        // the gamedir shader loader picked by the `.wgsl` extension below.
        if protocol != "file" && inner.loaders.contains_key(protocol) {
            return protocol;
        }
        let extension = file_extension(path);
        if extension.as_deref() == Some("wgsl") && inner.loaders.contains_key("shader") {
            return "shader";
        }
        if let Some(kind) = query.split(':').next() {
            if !kind.is_empty() && inner.loaders.contains_key(kind) {
                return kind;
            }
        }
        if let Some(id) = extension
            .as_deref()
            .and_then(|ext| inner.extensions.get(ext))
        {
            return id;
        }
        protocol
    }
}

impl Default for ResourceManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Resolve a URI path segment against gamedir (or use absolute path as-is).
pub fn resolve_content_path(base_dir: &Path, path: &str) -> PathBuf {
    let p = Path::new(path);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    if path.len() >= 2 && path.as_bytes().get(1) == Some(&b':') {
        return PathBuf::from(path);
    }
    base_dir.join(path)
}

fn file_extension(path: &str) -> Option<Cow<'_, str>> {
    let name = path.rsplit(['/', '\\']).next().unwrap_or(path);
    let (_, ext) = name.rsplit_once('.')?;
    if ext.is_empty() {
        None
    } else if ext.bytes().any(|b| b.is_ascii_uppercase()) {
        Some(Cow::Owned(ext.to_ascii_lowercase()))
    } else {
        Some(Cow::Borrowed(ext))
    }
}

fn parse_uri(uri: &str) -> (&str, &str, Cow<'_, str>) {
    let (protocol, rest) = uri.split_once("://").unwrap_or(("file", uri));
    let (path_and_query, fragment) = match rest.split_once('#') {
        Some((pq, frag)) => (pq, Some(frag)),
        None => (rest, None),
    };
    let (path, query) = path_and_query
        .split_once('?')
        .unwrap_or((path_and_query, ""));
    let query = match fragment {
        Some(f) if query.is_empty() => Cow::Borrowed(f),
        Some(f) => Cow::Owned(format!("{query}&{f}")),
        None => Cow::Borrowed(query),
    };
    (protocol, path.trim_end_matches('/'), query)
}

/// Convert a filesystem path to a `file://` URI (slashes normalized).
pub fn path_to_file_uri(path: &Path) -> String {
    let s = path.to_string_lossy().replace('\\', "/");
    if s.starts_with("file://") {
        s
    } else {
        format!("file://{s}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resource_cache_aliases_dedupe_loads_and_are_evicted_together() {
        let resources = ResourceManager::new();
        let original = resources.register_loaded("virtual://test", 42, "integer");
        let alias = "test-alias";
        let opts = LoadOpts::new().alias(alias);
        assert_eq!(
            resources
                .load_with::<i32>("virtual://test", opts.clone())
                .id(),
            original.id()
        );
        assert_eq!(
            resources.load_with::<i32>("virtual://test", opts).id(),
            original.id()
        );

        let cached = resources.register_loaded(alias, -1, "integer");
        assert_eq!(cached.id(), original.id());
        assert_eq!(cached.unwrap(), 42);
        let rows = resources.list_assets();
        assert_eq!(rows[0].uri, "virtual://test");
        assert_eq!(rows[0].aliases, [alias.to_string()]);

        resources.evict(alias);
        let replacement = resources.register_loaded("virtual://test", 13, "integer");
        assert_ne!(replacement.id(), original.id());
        assert_eq!(replacement.unwrap(), 13);
        assert!(resources.handle::<i32>(original.id()).is_none());
    }

    #[test]
    fn resource_cache_retries_failed_load_with_original_uri_arguments() {
        struct TestLoader;

        impl Loader for TestLoader {
            fn id(&self) -> &str {
                "test"
            }

            fn load(&self, path: &str, query: &str) -> Result<LoadedAsset, String> {
                Ok(LoadedAsset {
                    data: Box::new(format!("{path}|{query}")),
                    size: 0,
                    type_name: "text",
                })
            }
        }

        let resources = ResourceManager::new();
        let uri = "test://folder/item///?quality=high#frame";
        let opts = LoadOpts::new().alias("item");
        let failed = resources.load_with::<String>(uri, opts.clone());
        assert!(failed.is_failed());

        resources.register_loader(Box::new(TestLoader));
        let retried = resources.load_with::<String>(uri, opts);
        assert_ne!(retried.id(), failed.id());
        assert_eq!(retried.unwrap(), "folder/item|quality=high&frame");
        assert_eq!(resources.load::<String>("item").id(), retried.id());
        assert!(failed.is_failed());
    }
}
