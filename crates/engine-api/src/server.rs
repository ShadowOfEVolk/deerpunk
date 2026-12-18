//! Server-only host API (simulation thread).

type SimTimeSecsFn = extern "C" fn(*mut u8) -> f32;
type FactRequestedFn = extern "C" fn(*mut u8, *const u8, usize) -> i32;
type PublishFactFn = extern "C" fn(*mut u8, *const u8, usize, *const u8, usize) -> i32;

pub struct ServerApi {
    ctx: *mut u8,
    sim_time_secs_fn: SimTimeSecsFn,
    // Facts are a server-ctx feature; resolved optionally so a client-side
    // load (host facade without these binds) still constructs `ServerApi`.
    fact_requested_fn: Option<FactRequestedFn>,
    publish_fact_fn: Option<PublishFactFn>,
}

impl ServerApi {
    pub fn new(ctx: *mut u8, resolver: super::Resolver) -> Self {
        Self {
            ctx,
            sim_time_secs_fn: unsafe {
                crate::fn_from_erased(super::resolve_fn(resolver, "v1:server:sim_time_secs"))
            },
            fact_requested_fn: unsafe {
                super::resolve_fn_opt(resolver, "v1:server:fact_requested")
                    .map(|p| crate::fn_from_erased::<FactRequestedFn>(p))
            },
            publish_fact_fn: unsafe {
                super::resolve_fn_opt(resolver, "v1:server:publish_fact")
                    .map(|p| crate::fn_from_erased::<PublishFactFn>(p))
            },
        }
    }

    /// Monotonic server simulation time in seconds (host authority; gamelib read-only).
    pub fn sim_time_secs(&self) -> f32 {
        (self.sim_time_secs_fn)(self.ctx)
    }

    /// Whether the inspector consumer wants the named fact published this frame.
    /// Returns `false` when the host does not expose facts (client side).
    pub fn fact_requested(&self, name: &str) -> bool {
        match self.fact_requested_fn {
            Some(f) => f(self.ctx, name.as_ptr(), name.len()) != 0,
            None => false,
        }
    }

    /// Publishes an inspector fact as UTF-8 JSON, or removes it when `json` is
    /// empty. Errors when the host does not expose facts (client side) or the
    /// host rejected the payload. An expired interest window drops the snapshot.
    pub fn publish_fact(&self, name: &str, json: &[u8]) -> Result<(), String> {
        let f = match self.publish_fact_fn {
            Some(f) => f,
            None => return Err("v1:server:publish_fact not available on this host".to_string()),
        };
        let rc = f(
            self.ctx,
            name.as_ptr(),
            name.len(),
            json.as_ptr(),
            json.len(),
        );
        if rc == 0 {
            Ok(())
        } else {
            Err(format!(
                "v1:server:publish_fact failed (status {rc}) for fact '{name}'"
            ))
        }
    }
}
