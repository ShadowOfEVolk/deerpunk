use std::ffi::c_void;

use crate::Resolver;
pub use deerpunk_engine_common::resource::locale::LocaleMount;

fn resolve(r: Resolver, name: &str) -> *const () {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        panic!("[engine-api] unresolved method: {}", name);
    }
    ptr
}

pub type LoadFn = extern "C" fn(
    user: *mut c_void,
    path_ptr: *const u8,
    path_len: usize,
    query_ptr: *const u8,
    query_len: usize,
) -> *mut c_void;

pub type DropFn = extern "C" fn(*mut c_void);

#[repr(C)]
pub struct ResourceLoaderDesc {
    pub id_ptr: *const u8,
    pub id_len: usize,
    pub extensions_ptr: *const u8,
    pub extensions_len: usize,
    pub type_tag_ptr: *const u8,
    pub type_tag_len: usize,
    pub user_data: *mut c_void,
    pub load: LoadFn,
    pub drop_fn: DropFn,
}

#[deerpunk_engine_macro::api_table(RESOURCES_API_ABI)]
pub struct ResourcesApi {
    ctx: *mut u8,
    #[api("v1:resources:locale_root")]
    locale_root_fn: Option<extern "C" fn(*mut u8, *mut u8, usize) -> i32>,
    #[api("v1:resources:register")]
    register_fn: extern "C" fn(*mut u8, *const ResourceLoaderDesc) -> i32,
    #[api("v1:resources:load_material")]
    load_material_fn: extern "C" fn(*mut u8, *const u8, usize) -> u64,
    #[api("v1:resources:is_loaded")]
    is_loaded_fn: extern "C" fn(*mut u8, u64) -> i32,
}

unsafe impl Send for ResourcesApi {}
unsafe impl Sync for ResourcesApi {}

impl ResourcesApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        let name = b"v1:resources:locale_root";
        let locale = r(name.as_ptr(), name.len());
        Self {
            ctx,
            // SAFETY: The ABI table checks this signature. The server facade
            // deliberately has no client presentation mount.
            locale_root_fn: (!locale.is_null()).then(|| unsafe { crate::fn_from_erased(locale) }),
            register_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:resources:register")) },
            load_material_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:resources:load_material"))
            },
            is_loaded_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:resources:is_loaded")) },
        }
    }

    /// Snapshot the startup mount. No host pointers are retained by the DLL.
    pub fn locale(&self) -> LocaleMount {
        let Some(read) = self.locale_root_fn else {
            return LocaleMount::default();
        };
        let size = read(self.ctx, std::ptr::null_mut(), 0);
        if size <= 0 {
            return LocaleMount::default();
        }
        let mut bytes = vec![0; size as usize];
        if read(self.ctx, bytes.as_mut_ptr(), bytes.len()) != size {
            return LocaleMount::default();
        }
        String::from_utf8(bytes)
            .map(|path| LocaleMount::from_root(path.into()))
            .unwrap_or_default()
    }

    /// Register a loader on the host [`ResourceManager`].
    ///
    /// `load` returns an opaque pointer owned by the gamelib; host calls `drop_fn` on unload.
    pub fn register(&self, desc: &ResourceLoaderDesc) -> Result<(), String> {
        if (self.register_fn)(self.ctx, desc) == 0 {
            Ok(())
        } else {
            Err("resources.register failed".into())
        }
    }

    pub fn register_loader(
        &self,
        id: &str,
        extensions: &str,
        type_tag: &str,
        user_data: *mut c_void,
        load: LoadFn,
        drop_fn: DropFn,
    ) -> Result<(), String> {
        let desc = ResourceLoaderDesc {
            id_ptr: id.as_ptr(),
            id_len: id.len(),
            extensions_ptr: extensions.as_ptr(),
            extensions_len: extensions.len(),
            type_tag_ptr: type_tag.as_ptr(),
            type_tag_len: type_tag.len(),
            user_data,
            load,
            drop_fn,
        };
        self.register(&desc)
    }

    /// Load a material JSON asset → [`crate::materials::MaterialAssetId`].
    pub fn load_material(&self, path: &str) -> crate::materials::MaterialAssetId {
        let bytes = path.as_bytes();
        (self.load_material_fn)(self.ctx, bytes.as_ptr(), bytes.len())
    }

    /// Returns true when the asset id is in Loaded state.
    pub fn is_loaded(&self, asset_id: crate::materials::MaterialAssetId) -> bool {
        (self.is_loaded_fn)(self.ctx, asset_id) != 0
    }
}
