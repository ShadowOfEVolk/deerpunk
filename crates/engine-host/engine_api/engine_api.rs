use std::collections::HashMap;
use std::sync::OnceLock;

pub struct EngineApiMethod {
    pub name: &'static str,
    pub callback: *const (),
    pub flags: u32,
}

unsafe impl Send for EngineApiMethod {}
unsafe impl Sync for EngineApiMethod {}

inventory::collect!(EngineApiMethod);

/// Facade-side (`ctx = "server"`) trampolines. Kept out of
/// [`EngineApiMethod`] so the host MethodDB table — and the inspector
/// `methoddb` collection — stays byte-identical; the server DLL's resolver
/// overrides these names in its own table.
pub struct EngineApiServerMethod {
    pub name: &'static str,
    pub callback: *const (),
}

unsafe impl Send for EngineApiServerMethod {}
unsafe impl Sync for EngineApiServerMethod {}

inventory::collect!(EngineApiServerMethod);
/// Signature contract emitted alongside every trampoline by
/// `#[methoddb::bind]`. Compared against the engine-api declared ABI
/// (derived from the wrapper field types by `methoddb::api_table`) by
/// `api_abi_matches_generated_trampolines`; any drift in a parameter, return
/// type or calling convention fails that check.
pub struct EngineApiSignature {
    pub name: &'static str,
    pub signature: deerpunk_engine_api::methoddb::AbiSignature,
}

unsafe impl Send for EngineApiSignature {}
unsafe impl Sync for EngineApiSignature {}

inventory::collect!(EngineApiSignature);

pub struct MethodDB {
    pub hashmap: HashMap<&'static str, *const ()>,
    facade: bool,
}

// SAFETY: Every stored pointer is an erased function pointer. Reading or
// moving the table never dereferences a pointer or accesses game state.
unsafe impl Send for MethodDB {}
unsafe impl Sync for MethodDB {}

#[derive(Clone, Copy, Debug)]
pub struct MethodEntry {
    pub name: &'static str,
    pub flags: u32,
}

impl MethodDB {
    /// All tramps registered via [`inventory::submit!`] (sorted by name).
    pub fn inventory_entries() -> Vec<MethodEntry> {
        let mut entries: Vec<MethodEntry> = inventory::iter::<EngineApiMethod>()
            .map(|m| MethodEntry {
                name: m.name,
                flags: m.flags,
            })
            .collect();
        entries.sort_by_key(|e| e.name);
        entries
    }

    pub fn new() -> Self {
        let mut hashmap = HashMap::new();
        for method in inventory::iter::<EngineApiMethod> {
            hashmap.insert(method.name, method.callback);
        }
        Self {
            hashmap,
            facade: false,
        }
    }

    /// Table for the simulation-thread facade ctx: host tramps for everything,
    /// overridden by `ctx = "server"` tramps where the server DLL must talk to
    /// the facade instead of the main-thread Host.
    pub fn new_facade() -> Self {
        let mut db = Self::new();
        db.facade = true;
        // Unlike shared host methods, client auth uses the Host pointer
        // directly, which is not a valid context on the simulation thread.
        db.hashmap.retain(|name, _| {
            !name.starts_with("v1:auth:client_") && *name != "v1:resources:locale_root"
        });
        for method in inventory::iter::<EngineApiServerMethod> {
            db.hashmap.insert(method.name, method.callback);
        }
        db
    }

    pub fn into_resolver(self) -> extern "C" fn(*const u8, usize) -> *const () {
        static HOST: OnceLock<MethodDB> = OnceLock::new();
        static FACADE: OnceLock<MethodDB> = OnceLock::new();

        extern "C" fn host(name_ptr: *const u8, name_len: usize) -> *const () {
            lookup(&HOST, name_ptr, name_len)
        }

        extern "C" fn facade(name_ptr: *const u8, name_len: usize) -> *const () {
            lookup(&FACADE, name_ptr, name_len)
        }

        fn lookup(db: &OnceLock<MethodDB>, name_ptr: *const u8, name_len: usize) -> *const () {
            let db = db
                .get()
                .expect("resolver table must be initialized before use");
            // SAFETY: The resolver ABI requires a readable UTF-8 method name.
            let name = unsafe {
                std::str::from_utf8_unchecked(std::slice::from_raw_parts(name_ptr, name_len))
            };
            db.hashmap.get(name).copied().unwrap_or(std::ptr::null())
        }

        if self.facade {
            FACADE.get_or_init(|| self);
            facade
        } else {
            HOST.get_or_init(|| self);
            host
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_api::methoddb::{api_abi_signatures, AbiSignature};
    use std::collections::HashMap;

    /// Methods bound both on the main host and in the `ctx = "server"`
    /// facade namespace submit one signature per trampoline under the same
    /// name; identical signatures collapse, conflicting ones are an error.
    fn generated_signatures() -> HashMap<&'static str, AbiSignature> {
        let mut map = HashMap::new();
        for sig in inventory::iter::<EngineApiSignature>() {
            match map.get(sig.name) {
                None => {
                    map.insert(sig.name, sig.signature);
                }
                Some(prev) => assert!(
                    *prev == sig.signature,
                    "conflicting trampoline signatures for {}",
                    sig.name
                ),
            }
        }
        map
    }

    /// Every difference between the engine-api declared ABI and the
    /// macro-generated trampoline signatures (both directions).
    fn abi_drift(
        declared: &HashMap<&'static str, AbiSignature>,
        generated: &HashMap<&'static str, AbiSignature>,
    ) -> Vec<String> {
        let mut drift = Vec::new();
        for (name, expected) in declared {
            let Some(got) = generated.get(*name) else {
                drift.push(format!("{name}: no generated trampoline signature"));
                continue;
            };
            if got.convention != expected.convention {
                drift.push(format!("{name}: calling convention mismatch"));
            }
            if got.args != expected.args {
                drift.push(format!("{name}: argument ABI mismatch"));
            }
            if got.ret != expected.ret {
                drift.push(format!("{name}: return ABI mismatch"));
            }
        }
        // In reverse, check only namespaces (or individual methods) whose
        // complete SDK ABI is declared via api_table.
        for name in generated.keys() {
            let in_scope = name.starts_with("v1:world:")
                || name.starts_with("v1:client_world:")
                || name.starts_with("v1:auth:")
                || name.starts_with("v1:strings:")
                || name.starts_with("v1:resources:")
                || *name == "v1:players:auth_id";
            if in_scope && !declared.contains_key(name) {
                drift.push(format!("{name}: generated trampoline without declared ABI"));
            }
        }
        drift
    }

    #[test]
    fn window_focus_has_a_boolean_result_and_a_server_override() {
        use deerpunk_engine_api::methoddb::AbiTy;
        let name = "v1:input:window_focused";
        assert_eq!(
            generated_signatures()[name],
            AbiSignature::c(&[AbiTy::Ctx], AbiTy::Bool)
        );
        assert_eq!(
            MethodDB::new_facade().hashmap[name],
            crate::engine_methoddb::__methoddb_server_tramp_v1_input_window_focused as *const (),
        );
    }

    /// Issue #16: the engine-api ABI list (derived from the wrapper field
    /// types by `methoddb::api_table`) must match every generated trampoline
    /// signature exactly — args, return type and calling convention — and
    /// cover exactly the same method set.
    /// Client-only: dedicated builds omit client-only namespace tramps by
    /// design, so the full declared/generated comparison only holds there.
    #[cfg(feature = "client")]
    #[test]
    fn api_abi_matches_generated_trampolines() {
        let declared: HashMap<_, _> = api_abi_signatures().collect();
        assert!(
            !declared.is_empty(),
            "engine-api declared no ABI signatures"
        );
        let generated = generated_signatures();
        assert!(
            !generated.is_empty(),
            "no trampoline signatures were generated"
        );
        let drift = abi_drift(&declared, &generated);
        assert!(drift.is_empty(), "ABI drift:\n{}", drift.join("\n"));
    }

    /// Guards the check above against going vacuous: every kind of drift
    /// (dropped arg, wrong ret, wrong convention, missing declared row,
    /// extra trampoline) must actually be reported.
    #[cfg(feature = "client")]
    #[test]
    fn abi_drift_detection_is_not_vacuous() {
        use deerpunk_engine_api::methoddb::AbiTy;
        let declared: HashMap<_, _> = api_abi_signatures().collect();
        let generated = generated_signatures();
        let clean = abi_drift(&declared, &generated);
        assert!(clean.is_empty(), "baseline has drift: {clean:?}");

        let name = *declared.keys().next().unwrap();
        let sig = declared[name];
        let mut missing = declared.clone();
        missing.remove(name);
        let mut extra = generated.clone();
        extra.insert("v1:world:not_a_method", sig);
        let mut dropped_args = declared.clone();
        dropped_args.insert(
            name,
            AbiSignature::c(&sig.args[..sig.args.len() - 1], sig.ret),
        );
        let mut wrong_ret = declared.clone();
        wrong_ret.insert(name, AbiSignature::c(sig.args, AbiTy::F32));
        let mut wrong_conv = declared.clone();
        wrong_conv.insert(
            name,
            AbiSignature {
                convention: "system",
                ..sig
            },
        );
        for (label, d, g) in [
            ("dropped arg", dropped_args, generated.clone()),
            ("wrong ret", wrong_ret, generated.clone()),
            ("wrong convention", wrong_conv, generated.clone()),
            ("missing declared", missing, generated.clone()),
            ("extra trampoline", declared.clone(), extra),
        ] {
            let drift = abi_drift(&d, &g);
            assert!(!drift.is_empty(), "{label}: drift not detected");
        }
    }

    /// Issue #6: `set_parent` for both worlds must resolve through the real
    /// host MethodDB boundary to the generated trampolines, castable to the
    /// exact fn type the engine-api wrappers declare.
    #[test]
    fn set_parent_resolves_generated_trampolines_for_both_worlds() {
        type SetParentFn = extern "C" fn(*mut u8, u64, u64, i32);

        // Main host table: the on-host tramps.
        let db = MethodDB::new();
        assert_eq!(
            db.hashmap["v1:world:set_parent"],
            crate::engine_methoddb::__methoddb_tramp_v1_world_set_parent as *const (),
        );
        // Client-only namespace: no tramp exists in dedicated builds.
        #[cfg(feature = "client")]
        assert_eq!(
            db.hashmap["v1:client_world:set_parent"],
            crate::engine_methoddb::__methoddb_tramp_v1_client_world_set_parent as *const (),
        );

        // Facade table: the ctx="server" tramps override the same names.
        let facade = MethodDB::new_facade();
        assert_eq!(
            facade.hashmap["v1:world:set_parent"],
            crate::server_ctx::__methoddb_server_tramp_v1_world_set_parent as *const (),
        );
        assert_eq!(
            facade.hashmap["v1:client_world:set_parent"],
            crate::server_ctx::__methoddb_server_tramp_v1_client_world_set_parent as *const (),
        );

        // Each resolved pointer casts to the wrapper-declared fn type.
        for name in ["v1:world:set_parent", "v1:client_world:set_parent"] {
            let f: SetParentFn = unsafe { std::mem::transmute(facade.hashmap[name]) };
            assert_eq!(f as *const (), facade.hashmap[name]);
        }
    }

    #[cfg(feature = "client")]
    #[test]
    fn auth_resolvers_keep_client_and_server_contexts_separate() {
        let client = MethodDB::new().into_resolver();
        let server = MethodDB::new_facade().into_resolver();

        for (name, on_client) in [
            ("v1:auth:client_register", true),
            ("v1:auth:client_poll", true),
            ("v1:auth:client_submit", true),
            ("v1:auth:server_register", false),
            ("v1:auth:server_poll", false),
            ("v1:auth:server_accept", false),
            ("v1:auth:server_reject", false),
            ("v1:players:auth_id", false),
        ] {
            assert_eq!(
                !client(name.as_ptr(), name.len()).is_null(),
                on_client,
                "{name}"
            );
            assert_eq!(
                server(name.as_ptr(), name.len()).is_null(),
                on_client,
                "{name}"
            );
        }
    }

    /// The engine-api wrappers resolve their full method set through the
    /// host boundary (`MethodDB::into_resolver`). Invoking `set_parent` for
    /// real is not feasible headless: the tramps hard-cast the ctx pointer
    /// to `Host` / `ServerThreadCtx`, which need a window and the gamelib
    /// DLL; wrapper-level call semantics stay covered by the fake resolver
    /// tests in `deerpunk_engine_api`.
    #[test]
    fn both_world_wrappers_resolve_through_the_host_boundary() {
        let resolver = MethodDB::new_facade().into_resolver();
        let world =
            deerpunk_engine_api::world::WorldApiResolved::new(std::ptr::null_mut(), resolver);
        let client =
            deerpunk_engine_api::client_world::ClientWorldApi::new(std::ptr::null_mut(), resolver);
        std::mem::forget(world);
        std::mem::forget(client);
    }

    /// #17 dedicated host: the server gamelib builds its SDK
    /// [`deerpunk_engine_api::EngineApi`] against exactly the method table a
    /// no-client host registers. Any eagerly resolved client-only name
    /// missing here aborts `server_init` at runtime, so the full API must
    /// construct without a single unresolved method.
    #[test]
    fn dedicated_host_resolves_engine_api() {
        // `usize` callbacks: raw fn pointers are not `Sync` for a static.
        static TABLE: std::sync::LazyLock<Vec<(&'static str, usize)>> =
            std::sync::LazyLock::new(|| {
                inventory::iter::<EngineApiMethod>()
                    .map(|m| (m.name, m.callback as usize))
                    .collect()
            });
        extern "C" fn resolve(name: *const u8, len: usize) -> *const () {
            let name =
                unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(name, len)) };
            TABLE
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, cb)| *cb as *const ())
                .unwrap_or(std::ptr::null())
        }
        let _api = deerpunk_engine_api::EngineApi::new(std::ptr::null_mut(), resolve);
    }
}
