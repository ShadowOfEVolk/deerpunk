//! Shared host names. Cache the ID once and compare IDs in hot paths.

use crate::{fn_from_erased, resolve_fn, Resolver};
pub use deerpunk_engine_common::string_pool::{StringId, StringPool, MAX_NAME_BYTES};

/// Both game libraries use the same dictionary when loaded into one host.
/// IDs survive map changes, not process restarts or network boundaries.
#[deerpunk_engine_macro::api_table(STRINGS_API_ABI)]
pub struct StringsApi {
    ctx: *mut u8,
    #[api("v1:strings:intern")]
    intern_fn: extern "C" fn(*mut u8, *const u8, usize) -> u32,
    #[api("v1:strings:find")]
    find_fn: extern "C" fn(*mut u8, *const u8, usize) -> u32,
    #[api("v1:strings:resolve")]
    resolve_fn: extern "C" fn(*mut u8, u32, *mut u32) -> *const u8,
}

impl StringsApi {
    /// Bind the resolver paired with this game library's host or simulation
    /// context. Construction only stores the opaque context, never reads it.
    pub fn new(ctx: *mut u8, resolver: Resolver) -> Self {
        // SAFETY: MethodDB verifies these signatures against the host trampolines.
        unsafe {
            Self {
                ctx,
                intern_fn: fn_from_erased(resolve_fn(resolver, "v1:strings:intern")),
                find_fn: fn_from_erased(resolve_fn(resolver, "v1:strings:find")),
                resolve_fn: fn_from_erased(resolve_fn(resolver, "v1:strings:resolve")),
            }
        }
    }

    /// Register a trusted name. Returns `None` if the host's name or pool limit is exceeded.
    pub fn intern(&self, name: &str) -> Option<StringId> {
        StringId::from_raw((self.intern_fn)(self.ctx, name.as_ptr(), name.len()))
    }

    /// Look up an exact UTF-8 spelling without retaining an unknown name.
    pub fn find(&self, name: &str) -> Option<StringId> {
        StringId::from_raw((self.find_fn)(self.ctx, name.as_ptr(), name.len()))
    }

    /// Visit immutable host bytes without copying. The callback may intern more
    /// names, but cannot return a borrow tied to a potentially unloaded host.
    pub fn resolve<R>(&self, id: StringId, read: impl FnOnce(&str) -> R) -> Option<R> {
        let mut len = 0;
        let ptr = (self.resolve_fn)(self.ctx, id.raw(), &mut len);
        if ptr.is_null() || len as usize > MAX_NAME_BYTES {
            return None;
        }
        // SAFETY: The host retains this immutable UTF-8 allocation until shutdown,
        // even when another thread grows the pool. No host lock spans `read`.
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
        Some(read(std::str::from_utf8(bytes).ok()?))
    }
}
