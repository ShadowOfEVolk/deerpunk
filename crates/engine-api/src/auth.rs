//! Pull-based connection authentication. The engine transports the challenge
//! and proof; the registered provider produces and verifies the proof.

use crate::{fn_from_erased, resolve_fn_opt, Resolver};

/// Four little-endian provider bytes followed by the provider's 16-byte subject.
pub type AuthId = [u8; 20];

/// Length of the engine-generated challenge.
pub const AUTH_CHALLENGE_LEN: usize = 32;
/// Maximum length of an opaque provider proof.
pub const AUTH_MAX_PROOF_LEN: usize = 4096;
/// Buffer capacity sufficient for any server request (challenge then proof).
pub const AUTH_SERVER_POLL_CAPACITY: usize = AUTH_CHALLENGE_LEN + AUTH_MAX_PROOF_LEN;

/// An authentication request could not be polled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuthPollError {
    /// The method is not available in this context or host version.
    Unsupported,
    /// The buffer is too small; the request stays queued.
    BufferTooSmall { required: usize },
    /// The engine could not perform the poll or returned invalid metadata.
    Failed,
}

type PollFn = extern "C" fn(*mut u8, *mut u8, usize, *mut u64) -> i32;

/// Client and server authentication methods, resolved for the current context.
#[deerpunk_engine_macro::api_table(AUTH_API_ABI)]
pub struct AuthApi {
    ctx: *mut u8,
    #[api("v1:auth:client_register")]
    client_register_fn: Option<extern "C" fn(*mut u8, u32) -> i32>,
    #[api("v1:auth:client_poll")]
    client_poll_fn: Option<extern "C" fn(*mut u8, *mut u8, usize, *mut u64) -> i32>,
    #[api("v1:auth:client_submit")]
    client_submit_fn: Option<extern "C" fn(*mut u8, u64, *const u8, usize) -> i32>,
    #[api("v1:auth:server_register")]
    server_register_fn: Option<extern "C" fn(*mut u8, u32) -> i32>,
    #[api("v1:auth:server_poll")]
    server_poll_fn: Option<extern "C" fn(*mut u8, *mut u8, usize, *mut u64) -> i32>,
    #[api("v1:auth:server_accept")]
    server_accept_fn: Option<extern "C" fn(*mut u8, u64, *const u8, usize) -> i32>,
    #[api("v1:auth:server_reject")]
    server_reject_fn: Option<extern "C" fn(*mut u8, u64) -> i32>,
    #[api("v1:players:auth_id")]
    player_auth_id_fn: Option<extern "C" fn(*mut u8, u32, *mut u8, usize) -> i32>,
}

fn resolve<T: Copy>(r: Resolver, name: &str) -> Option<T> {
    // SAFETY: Each caller pairs the method name with its declared C ABI above.
    resolve_fn_opt(r, name).map(|ptr| unsafe { fn_from_erased(ptr) })
}

impl AuthApi {
    pub(crate) fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            client_register_fn: resolve(r, "v1:auth:client_register"),
            client_poll_fn: resolve(r, "v1:auth:client_poll"),
            client_submit_fn: resolve(r, "v1:auth:client_submit"),
            server_register_fn: resolve(r, "v1:auth:server_register"),
            server_poll_fn: resolve(r, "v1:auth:server_poll"),
            server_accept_fn: resolve(r, "v1:auth:server_accept"),
            server_reject_fn: resolve(r, "v1:auth:server_reject"),
            player_auth_id_fn: resolve(r, "v1:players:auth_id"),
        }
    }

    /// Select the client provider. Zero identifies built-in local auth.
    /// Returns false if unavailable or rejected.
    pub fn client_register(&self, provider: u32) -> bool {
        self.client_register_fn
            .is_some_and(|f| f(self.ctx, provider) == 0)
    }

    /// Pull one client request, writing the 32-byte challenge into `out`.
    /// The result contains the request ID and the number of bytes written.
    pub fn client_poll(&self, out: &mut [u8]) -> Result<Option<(u64, usize)>, AuthPollError> {
        self.poll(
            self.client_poll_fn,
            out,
            AUTH_CHALLENGE_LEN..=AUTH_CHALLENGE_LEN,
        )
    }

    /// Submit a proof for a polled client request. Returns false if unavailable
    /// or rejected (including an empty or oversized proof).
    pub fn client_submit(&self, request_id: u64, proof: &[u8]) -> bool {
        request_id != 0
            && (1..=AUTH_MAX_PROOF_LEN).contains(&proof.len())
            && self
                .client_submit_fn
                .is_some_and(|f| f(self.ctx, request_id, proof.as_ptr(), proof.len()) == 0)
    }

    /// Select the server provider. Zero identifies built-in local auth.
    /// Returns false if unavailable or rejected.
    pub fn server_register(&self, provider: u32) -> bool {
        self.server_register_fn
            .is_some_and(|f| f(self.ctx, provider) == 0)
    }

    /// Pull one server request into `out`: the 32-byte challenge followed by
    /// the opaque proof. The result contains the request ID and total length.
    pub fn server_poll(&self, out: &mut [u8]) -> Result<Option<(u64, usize)>, AuthPollError> {
        self.poll(
            self.server_poll_fn,
            out,
            AUTH_CHALLENGE_LEN + 1..=AUTH_SERVER_POLL_CAPACITY,
        )
    }

    /// Complete verification with a provider-specific 16-byte subject.
    /// Returns false if unavailable or the request could not be completed.
    pub fn server_accept(&self, request_id: u64, subject: &[u8; 16]) -> bool {
        request_id != 0
            && self
                .server_accept_fn
                .is_some_and(|f| f(self.ctx, request_id, subject.as_ptr(), subject.len()) == 0)
    }

    /// Reject a polled server request. Returns false if unavailable or stale.
    pub fn server_reject(&self, request_id: u64) -> bool {
        request_id != 0
            && self
                .server_reject_fn
                .is_some_and(|f| f(self.ctx, request_id) == 0)
    }

    /// Read a server slot's authenticated ID, or `None` if unavailable.
    /// The ID is visible throughout the connect and disconnect callbacks.
    pub fn player_auth_id(&self, slot: u32) -> Option<AuthId> {
        let f = self.player_auth_id_fn?;
        let mut id = [0; 20];
        (f(self.ctx, slot, id.as_mut_ptr(), id.len()) == 0).then_some(id)
    }

    fn poll(
        &self,
        f: Option<PollFn>,
        out: &mut [u8],
        sizes: std::ops::RangeInclusive<usize>,
    ) -> Result<Option<(u64, usize)>, AuthPollError> {
        let f = f.ok_or(AuthPollError::Unsupported)?;
        let mut request_id = 0;
        let len = out.len().min(*sizes.end());
        let rc = f(self.ctx, out.as_mut_ptr(), len, &mut request_id);
        if rc == 0 {
            return Ok(None);
        }
        let count = rc.unsigned_abs() as usize;
        if sizes.contains(&count) {
            if rc < 0 && count > len {
                return Err(AuthPollError::BufferTooSmall { required: count });
            }
            if rc > 0 && count <= len && request_id != 0 {
                return Ok(Some((request_id, count)));
            }
        }
        Err(AuthPollError::Failed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::null;

    extern "C" fn absent(_: *const u8, _: usize) -> *const () {
        null()
    }

    #[test]
    fn missing_auth_methods_do_not_look_like_success_or_an_empty_queue() {
        let api = AuthApi::new(std::ptr::null_mut(), absent);
        assert!(!api.client_register(1));
        assert!(!api.server_register(1));
        assert_eq!(api.client_poll(&mut []), Err(AuthPollError::Unsupported));
        assert_eq!(api.server_poll(&mut []), Err(AuthPollError::Unsupported));
        assert!(!api.client_submit(1, &[42]));
        assert!(!api.server_accept(1, &[0; 16]));
        assert!(!api.server_reject(1));
        assert_eq!(api.player_auth_id(0), None);
    }
}
