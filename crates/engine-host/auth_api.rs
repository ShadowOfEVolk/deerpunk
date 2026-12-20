//! MethodDB bindings for the provider on each context's own network state.

use deerpunk_engine_api::auth::AUTH_SERVER_POLL_CAPACITY;
#[cfg(feature = "client")]
use deerpunk_engine_api::auth::{AUTH_CHALLENGE_LEN, AUTH_MAX_PROOF_LEN};
use deerpunk_engine_macro as methoddb;

use crate::{server_ctx::ServerThreadCtx, Host};

// Register/submit/accept/reject/auth_id: 0 success, -1 otherwise.
// Poll: 0 empty, positive bytes written, negative required length if the
// buffer is too small, and -1 for invalid arguments or unavailable state.

/// # Safety
/// `out_id` must be writable for one `u64`, and `out` must refer to
/// initialized, writable bytes up to `len` (unless `len == 0`). Neither
/// output may alias the context or its owned state.
unsafe fn poll_into(
    out: *mut u8,
    len: usize,
    out_id: *mut u64,
    poll: impl FnOnce(&mut [u8]) -> Result<Option<(u64, usize)>, usize>,
) -> i32 {
    if out_id.is_null() || (len != 0 && out.is_null()) {
        return -1;
    }
    if len != 0 {
        let bytes = out.addr();
        let id = out_id.addr();
        let overlaps = if id >= bytes {
            id - bytes < len
        } else {
            bytes - id < size_of::<u64>()
        };
        if overlaps {
            return -1;
        }
    }
    let out = if len == 0 {
        &mut []
    } else {
        // SAFETY: The pointer contract supplies initialized, exclusive bytes.
        unsafe { std::slice::from_raw_parts_mut(out, len) }
    };
    match poll(out) {
        Ok(Some((request_id, written))) => {
            // SAFETY: The output is writable and disjoint; alignment is not required.
            unsafe { out_id.write_unaligned(request_id) };
            written as i32
        }
        Ok(None) => 0,
        Err(required) => -(required as i32),
    }
}

#[methoddb::namespace(name = "v1:auth", on_host, scope = ["client"])]
impl Host {
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "client_register")]
    fn auth_client_register(&mut self, provider: u32) -> i32 {
        if self
            .client_engine
            .as_mut()
            .is_some_and(|c| c.network.auth.register(provider))
        {
            0
        } else {
            -1
        }
    }

    /// # Safety
    /// `out_id` and `out` obey the contract of `poll_into`, with capacity
    /// capped at `AUTH_CHALLENGE_LEN`.
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "client_poll")]
    unsafe fn auth_client_poll(&mut self, out: *mut u8, len: usize, out_id: *mut u64) -> i32 {
        let Some(c) = self.client_engine.as_mut() else {
            return -1;
        };
        // SAFETY: Forward the caller's output contract with a bounded length.
        unsafe {
            poll_into(out, len.min(AUTH_CHALLENGE_LEN), out_id, |out| {
                c.network.auth.poll(out)
            })
        }
    }

    /// # Safety
    /// A non-null `proof` with `1..=AUTH_MAX_PROOF_LEN` bytes must be readable
    /// for the call and must not alias the context or its owned state.
    #[cfg(feature = "client")]
    #[methoddb::bind(name = "client_submit")]
    unsafe fn auth_client_submit(&mut self, request_id: u64, proof: *const u8, len: usize) -> i32 {
        if request_id == 0 || proof.is_null() || !(1..=AUTH_MAX_PROOF_LEN).contains(&len) {
            return -1;
        }
        let Some(c) = self.client_engine.as_mut() else {
            return -1;
        };
        // SAFETY: The caller supplies a readable, bounded proof buffer.
        let proof = unsafe { std::slice::from_raw_parts(proof, len) };
        if c.network.auth.submit(request_id, proof) {
            0
        } else {
            -1
        }
    }
}

#[methoddb::namespace(name = "v1:auth", on_host, ctx = "server", scope = ["server"])]
impl ServerThreadCtx {
    #[methoddb::bind(name = "server_register")]
    fn auth_server_register(&mut self, provider: u32) -> i32 {
        if self.engine.network.auth.register(provider) {
            0
        } else {
            -1
        }
    }

    /// # Safety
    /// `out_id` and `out` obey the contract of `poll_into`, with capacity
    /// capped at `AUTH_SERVER_POLL_CAPACITY`.
    #[methoddb::bind(name = "server_poll")]
    unsafe fn auth_server_poll(&mut self, out: *mut u8, len: usize, out_id: *mut u64) -> i32 {
        // SAFETY: Forward the caller's output contract with a bounded length.
        unsafe {
            poll_into(out, len.min(AUTH_SERVER_POLL_CAPACITY), out_id, |out| {
                self.engine.network.auth.poll(out)
            })
        }
    }

    /// # Safety
    /// A non-null `subject` of length 16 must be readable for the call and
    /// must not alias the context or its owned state.
    #[methoddb::bind(name = "server_accept")]
    unsafe fn auth_server_accept(
        &mut self,
        request_id: u64,
        subject: *const u8,
        len: usize,
    ) -> i32 {
        if request_id == 0 || subject.is_null() || len != 16 {
            return -1;
        }
        // SAFETY: The caller supplies a readable 16-byte subject.
        let subject = unsafe { std::slice::from_raw_parts(subject, len) };
        if self.engine.network.auth.accept(request_id, subject) {
            0
        } else {
            -1
        }
    }

    #[methoddb::bind(name = "server_reject")]
    fn auth_server_reject(&mut self, request_id: u64) -> i32 {
        if request_id != 0 && self.engine.network.auth.reject(request_id) {
            0
        } else {
            -1
        }
    }
}

#[methoddb::namespace(name = "v1:players", on_host, ctx = "server", scope = ["server"])]
impl ServerThreadCtx {
    /// # Safety
    /// A non-null `out` with capacity of at least 20 bytes must be writable
    /// for 20 bytes and must not alias the context or its owned state.
    #[methoddb::bind(name = "auth_id")]
    unsafe fn auth_player_id(&self, slot: u32, out: *mut u8, len: usize) -> i32 {
        let Some(id) = self.engine.players.get(slot).and_then(|p| p.auth_id) else {
            return -1;
        };
        if out.is_null() || len < id.len() {
            return -1;
        }
        // SAFETY: The caller provides a writable, non-overlapping buffer.
        unsafe { std::ptr::copy_nonoverlapping(id.as_ptr(), out, id.len()) };
        0
    }
}
