//! Shared dictionary bindings. The resolver context differs between game DLLs,
//! but both context fields point to the same append-only pool.

use crate::{server_ctx::ServerThreadCtx, Host};
use deerpunk_engine_common::string_pool::{StringId, StringPool, MAX_NAME_BYTES};
use deerpunk_engine_macro as methoddb;

/// # Safety
/// A non-null `data` must be readable for `len` bytes during this call.
unsafe fn lookup(pool: &StringPool, data: *const u8, len: usize, insert: bool) -> u32 {
    if data.is_null() || len > MAX_NAME_BYTES {
        return 0;
    }
    // SAFETY: The caller supplies the input slice; it is never retained.
    let Ok(name) = std::str::from_utf8(unsafe { std::slice::from_raw_parts(data, len) }) else {
        return 0;
    };
    let id = if insert {
        pool.intern(name)
    } else {
        pool.find(name)
    };
    id.map_or(0, StringId::raw)
}

/// # Safety
/// Non-null `len` must be writable for one u32 and not alias the pool.
/// The returned bytes are read-only, host-owned and valid until host shutdown.
unsafe fn resolve(pool: &StringPool, raw: u32, len: *mut u32) -> *const u8 {
    if len.is_null() {
        return std::ptr::null();
    }
    let Some(text) = StringId::from_raw(raw).and_then(|id| pool.resolve(id)) else {
        return std::ptr::null();
    };
    // SAFETY: The caller owns the output slot. Names are bounded by MAX_NAME_BYTES.
    unsafe { len.write_unaligned(text.len() as u32) };
    // The pool keeps its own strong reference and never removes an entry.
    text.as_ptr()
}

#[methoddb::namespace(name = "v1:strings", on_host, scope = ["server", "client"])]
impl Host {
    #[methoddb::bind(name = "intern")]
    unsafe fn intern_name(&self, data: *const u8, len: usize) -> u32 {
        // SAFETY: Forward the MethodDB input slice contract.
        unsafe { lookup(&self.strings, data, len, true) }
    }

    #[methoddb::bind(name = "find")]
    unsafe fn find_name(&self, data: *const u8, len: usize) -> u32 {
        // SAFETY: Forward the MethodDB input slice contract.
        unsafe { lookup(&self.strings, data, len, false) }
    }

    #[methoddb::bind(name = "resolve")]
    unsafe fn resolve_name(&self, id: u32, len: *mut u32) -> *const u8 {
        // SAFETY: Forward the MethodDB output slot contract.
        unsafe { resolve(&self.strings, id, len) }
    }
}

#[methoddb::namespace(name = "v1:strings", on_host, ctx = "server", scope = ["server", "client"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "intern")]
    unsafe fn intern_name(&self, data: *const u8, len: usize) -> u32 {
        // SAFETY: Forward the MethodDB input slice contract.
        unsafe { lookup(&self.strings, data, len, true) }
    }

    #[methoddb::bind(name = "find")]
    unsafe fn find_name(&self, data: *const u8, len: usize) -> u32 {
        // SAFETY: Forward the MethodDB input slice contract.
        unsafe { lookup(&self.strings, data, len, false) }
    }

    #[methoddb::bind(name = "resolve")]
    unsafe fn resolve_name(&self, id: u32, len: *mut u32) -> *const u8 {
        // SAFETY: Forward the MethodDB output slot contract.
        unsafe { resolve(&self.strings, id, len) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_api::engine_api::MethodDB;
    use deerpunk_engine_api::strings::StringsApi;

    #[test]
    fn both_resolvers_share_names_without_retaining_misses() {
        let mut host = Host::new();
        let mut server = crate::server_ctx::tests::test_ctx_with_strings(host.strings.clone());
        let client = StringsApi::new(
            std::ptr::from_mut(&mut host).cast(),
            MethodDB::new().into_resolver(),
        );
        let sim = StringsApi::new(
            std::ptr::from_mut(&mut server).cast(),
            MethodDB::new_facade().into_resolver(),
        );
        let name = "event:/test/λ\0A";
        assert_eq!(client.find(name), None);
        assert_eq!(sim.find(name), None);
        let id = sim.intern(name).unwrap();
        assert_eq!(client.find(name), Some(id));
        assert_eq!(client.intern(name), Some(id));
        assert_eq!(client.resolve(id, |s| sim.intern(s)), Some(Some(id)));
        assert_eq!(sim.resolve(id, str::to_owned).as_deref(), Some(name));
        assert_eq!(
            sim.resolve(StringId::from_raw(u32::MAX).unwrap(), str::len),
            None
        );
        let topic = server.api_signal_register("entity.used", "{}");
        assert!(topic > 0);
        let key = client.find("entity.used").unwrap();
        assert_ne!(topic as u32, key.raw());
        server.signal_bus.reset_map();
        assert_eq!(server.api_signal_register("entity.used", "{}"), topic);
        assert_eq!(sim.find("entity.used"), Some(key));
        let empty = client.intern("").unwrap();
        assert_eq!(sim.resolve(empty, str::len), Some(0));
        // SAFETY: The byte is readable; null input/output must be rejected.
        unsafe {
            assert_eq!(host.intern_name([0xff].as_ptr(), 1), 0);
            assert_eq!(server.find_name(std::ptr::null(), 1), 0);
            assert!(server
                .resolve_name(id.raw(), std::ptr::null_mut())
                .is_null());
        }
    }
}
