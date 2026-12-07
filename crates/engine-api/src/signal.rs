//! Server-only SignalBus SDK: runtime-named event topics with JSON metadata,
//! queued on the simulation thread and drained once per tick after the engine
//! simulation, before replication.
//!
//! The host exposes the bus through the `v1:signal:*` server-facade methods.
//! Nothing resolves for a client gamelib or an older host: every method
//! returns [`SignalError::Unsupported`] and building
//! [`EngineApi`](crate::EngineApi) never fails, so the same gamelib binary
//! works against both.
//!
//! # Threading
//!
//! Signal methods must be called on the thread that built
//! [`EngineApi`](crate::EngineApi) (the server simulation thread). The engine
//! API is `unsafe Send + Sync`, so every public method verifies the captured
//! thread id before entering a host trampoline and reports
//! [`SignalError::WrongThread`] otherwise. The loan a batch views is valid
//! only on that thread, so [`SignalBatch`] is `!Send`.
//!
//! # Batches and loans
//!
//! [`SignalApi::with_batch`] is the only way to observe queued signals. The
//! SDK owns a private RAII loan released after the consumer closure returns
//! (or unwinds); the batch is lent only into the higher-ranked closure, so it
//! cannot be stored past the call. While a loan is out the host rejects
//! further pulls with [`SignalError::LoanActive`]; publishing is unaffected
//! and never mutates loaned memory.

use std::ffi::c_void;
use std::thread::ThreadId;

use super::{fn_from_erased, resolve_fn_opt, EntityId};

// ── Shared contract constants ─────────────────────────────────────

/// Broadcast target for [`SignalRecord::target`].
pub const SIGNAL_TARGET_BROADCAST: u64 = 0;

/// Hard cap on one signal payload. Equal to [`MAX_PULL_BYTES`], so any
/// accepted publish can always be delivered in a single batch.
pub const MAX_SIGNAL_PAYLOAD_BYTES: usize = 64 * 1024;

/// Delivery cap per pulled batch (record count).
pub const MAX_PULL_RECORDS: usize = 256;

/// Delivery cap per pulled batch (bytes across all records). Pulled batches
/// never exceed this; the FIFO tail is retained for the next pull.
pub const MAX_PULL_BYTES: usize = 64 * 1024;

/// Pending-queue cap (record count); exceeded → [`SignalError::QueueFull`].
pub const MAX_QUEUE_RECORDS: usize = 4096;

/// Pending-queue cap (payload bytes); exceeded → [`SignalError::QueueFull`].
pub const MAX_QUEUE_BYTES: usize = 256 * 1024;

/// Topic-name cap in bytes (non-empty).
pub const MAX_TOPIC_NAME_BYTES: usize = 128;

/// Topic-metadata cap in bytes (empty means "no metadata").
pub const MAX_TOPIC_METADATA_BYTES: usize = 4096;

/// Per-phase delivery budget (record count). Once the drain phase has
/// delivered this many records, `pull` reports an empty queue and the FIFO
/// tail stays queued for the next tick. Bounds one tick's total processing
/// independently of how many batches the consumer loops through.
pub const MAX_PHASE_RECORDS: usize = 1024;

/// Per-phase delivery budget (bytes). Same semantics as
/// [`MAX_PHASE_RECORDS`], enforced alongside it.
pub const MAX_PHASE_BYTES: usize = 256 * 1024;

// ── Wire types ────────────────────────────────────────────────────

/// One queued signal, shared with the host bus by raw memory (`repr(C)`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SignalRecord {
    /// Topic id returned by [`SignalApi::register`].
    pub id: u32,
    /// Target entity, or [`SIGNAL_TARGET_BROADCAST`] for broadcast.
    pub target: u64,
    /// Host-assigned monotonic publish counter across all topics.
    pub sequence: u64,
    /// Payload offset within the batch's byte slice.
    pub offset: u32,
    /// Payload length in bytes.
    pub len: u32,
}

/// A pulled batch handed across the FFI boundary (`repr(C)`).
///
/// Filled by `v1:signal:pull`; the referenced memory stays valid and
/// unmodified until the SDK releases it with `v1:signal:release`.
#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct SignalBatchRaw {
    pub records: *const SignalRecord,
    pub record_count: u32,
    pub bytes: *const u8,
    pub byte_len: u32,
}

// ── Errors / statuses ─────────────────────────────────────────────

/// Signal API errors. Doubles as the negative FFI status vocabulary, so host
/// and SDK share one concrete set of names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
pub enum SignalError {
    /// No `v1:signal` methods on this host (client gamelib or older host).
    Unsupported = -1,
    /// Called from a thread other than the one that built `EngineApi`.
    WrongThread = -2,
    /// Empty/oversized topic name or malformed/oversized metadata JSON.
    InvalidTopic = -3,
    /// Topic re-registered with the same name but different metadata.
    TopicConflict = -4,
    /// `publish` with a topic id that was never registered.
    UnknownTopic = -5,
    /// Payload exceeds [`MAX_SIGNAL_PAYLOAD_BYTES`].
    PayloadTooLarge = -6,
    /// Queue byte or record cap exceeded; nothing was enqueued.
    QueueFull = -7,
    /// A previously pulled batch has not been released yet.
    LoanActive = -8,
    /// Corrupt call: null/unaligned out param, mismatched release, unknown
    /// host status, or a batch violating the delivery caps.
    InvalidBatch = -9,
    /// Pull/release outside the drain phase window (only the drain callback
    /// registered via [`SignalApi::set_drain`] may pull).
    OutsidePhase = -10,
    /// `set_drain` with a different callback while one is registered; a new
    /// callback requires a new DLL identity (reload).
    DrainConflict = -11,
    /// Null drain callback across the FFI boundary.
    InvalidCallback = -12,
}

impl SignalError {
    /// Maps a negative host status to the error vocabulary; unknown codes
    /// (version skew) fold into [`SignalError::InvalidBatch`].
    pub fn from_status(code: i32) -> Self {
        match code {
            c if c == Self::Unsupported as i32 => Self::Unsupported,
            c if c == Self::WrongThread as i32 => Self::WrongThread,
            c if c == Self::InvalidTopic as i32 => Self::InvalidTopic,
            c if c == Self::TopicConflict as i32 => Self::TopicConflict,
            c if c == Self::UnknownTopic as i32 => Self::UnknownTopic,
            c if c == Self::PayloadTooLarge as i32 => Self::PayloadTooLarge,
            c if c == Self::QueueFull as i32 => Self::QueueFull,
            c if c == Self::LoanActive as i32 => Self::LoanActive,
            c if c == Self::OutsidePhase as i32 => Self::OutsidePhase,
            c if c == Self::DrainConflict as i32 => Self::DrainConflict,
            c if c == Self::InvalidCallback as i32 => Self::InvalidCallback,
            _ => Self::InvalidBatch,
        }
    }
}

impl std::fmt::Display for SignalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let text = match self {
            Self::Unsupported => "signal bus not available on this host",
            Self::WrongThread => "signal API called from a foreign thread",
            Self::InvalidTopic => "invalid signal topic name or metadata",
            Self::TopicConflict => "signal topic already registered with different metadata",
            Self::UnknownTopic => "signal published on an unregistered topic id",
            Self::PayloadTooLarge => "signal payload exceeds the per-signal cap",
            Self::QueueFull => "signal queue record/byte caps exceeded",
            Self::LoanActive => "a pulled signal batch has not been released yet",
            Self::InvalidBatch => "corrupt signal batch call or unknown host status",
            Self::OutsidePhase => "signal pull outside the drain phase",
            Self::DrainConflict => "drain callback already registered with a different fn",
            Self::InvalidCallback => "null drain callback",
        };
        f.write_str(text)
    }
}

impl std::error::Error for SignalError {}

// ── Host method ABI (must match the generated `v1:signal:*` tramps) ──

type RegisterFn = extern "C" fn(*mut u8, *const u8, usize, *const u8, usize) -> i32;
/// The drain callback is passed as an opaque pointer: the MethodDB tramp ABI
/// has no bare fn-pointer type, and the host casts it back to
/// `extern "C" fn()`.
type SetDrainFn = extern "C" fn(*mut u8, *mut c_void) -> i32;
type PublishFn = extern "C" fn(*mut u8, u32, u64, *const u8, usize) -> i32;
/// `out` is `*mut SignalBatchRaw` passed as an opaque pointer.
type PullFn = extern "C" fn(*mut u8, *mut c_void) -> i32;
type ReleaseFn = extern "C" fn(*mut u8, *const c_void) -> i32;

// ── Safe SDK ──────────────────────────────────────────────────────

/// Server gamelib handle to the host SignalBus.
///
/// Obtained from [`EngineApi::signal`](super::EngineApi). All methods are safe
/// and fail with [`SignalError`] instead of panicking; on hosts without the
/// bus they return [`SignalError::Unsupported`].
pub struct SignalApi {
    ctx: *mut u8,
    register_fn: Option<RegisterFn>,
    set_drain_fn: Option<SetDrainFn>,
    publish_fn: Option<PublishFn>,
    pull_fn: Option<PullFn>,
    release_fn: Option<ReleaseFn>,
    /// Thread that resolved the signal methods (`EngineApi::new`); signal
    /// calls must come from there. `None` when nothing resolved (client /
    /// older host), so the check costs nothing when the bus is absent.
    owner_thread: Option<ThreadId>,
}

impl SignalApi {
    pub(crate) fn new(ctx: *mut u8, resolver: super::Resolver) -> Self {
        // Optional resolution: a client gamelib or an older host resolves
        // nothing, and this API degrades to `Err(Unsupported)` calls.
        let erased = |name: &str| resolve_fn_opt(resolver, name);

        let register_fn = erased("v1:signal:register")
            .map(|p| unsafe { fn_from_erased::<RegisterFn>(p) });
        let set_drain_fn = erased("v1:signal:set_drain")
            .map(|p| unsafe { fn_from_erased::<SetDrainFn>(p) });
        let publish_fn = erased("v1:signal:publish")
            .map(|p| unsafe { fn_from_erased::<PublishFn>(p) });
        let pull_fn =
            erased("v1:signal:pull").map(|p| unsafe { fn_from_erased::<PullFn>(p) });
        let release_fn = erased("v1:signal:release")
            .map(|p| unsafe { fn_from_erased::<ReleaseFn>(p) });

        let owner_thread = if register_fn.is_some()
            || set_drain_fn.is_some()
            || publish_fn.is_some()
            || pull_fn.is_some()
            || release_fn.is_some()
        {
            Some(std::thread::current().id())
        } else {
            None
        };

        Self {
            ctx,
            register_fn,
            set_drain_fn,
            publish_fn,
            pull_fn,
            release_fn,
            owner_thread,
        }
    }

    /// True when the host exposes the complete signal method set. False on
    /// client gamelibs and older hosts; methods then return
    /// [`SignalError::Unsupported`].
    pub fn available(&self) -> bool {
        self.register_fn.is_some()
            && self.set_drain_fn.is_some()
            && self.publish_fn.is_some()
            && self.pull_fn.is_some()
            && self.release_fn.is_some()
    }

    /// Rejects unavailable hosts and wrong-thread use before any trampoline.
    fn check_ready(&self) -> Result<(), SignalError> {
        if !self.available() {
            return Err(SignalError::Unsupported);
        }
        if self.owner_thread != Some(std::thread::current().id()) {
            return Err(SignalError::WrongThread);
        }
        Ok(())
    }

    /// Registers a runtime topic. Re-registering the same name with
    /// byte-equal metadata is idempotent and returns the existing id;
    /// different metadata is a conflict. `metadata_json` must be empty or
    /// valid JSON.
    pub fn register(&self, name: &str, metadata_json: &str) -> Result<u32, SignalError> {
        self.check_ready()?;
        // Both Option unwraps are established by `check_ready`.
        let register_fn = self.register_fn.unwrap();
        let code = register_fn(
            self.ctx,
            name.as_ptr(),
            name.len(),
            metadata_json.as_ptr(),
            metadata_json.len(),
        );
        if code >= 0 {
            Ok(code as u32)
        } else {
            Err(SignalError::from_status(code))
        }
    }

    /// Registers the drain callback: a `fn()` the host calls at most once per
    /// tick, during the signal phase after the engine simulation, and only
    /// when the queue is non-empty. The callback drains by looping
    /// [`SignalApi::with_batch`] until it returns `Ok(false)`; a per-phase
    /// budget ([`MAX_PHASE_RECORDS`] / [`MAX_PHASE_BYTES`]) bounds how much
    /// one tick delivers, and anything left stays queued for the next tick.
    ///
    /// Only one callback exists per DLL identity; re-set with the same fn
    /// pointer is idempotent. Pulling outside the callback's execution
    /// reports [`SignalError::OutsidePhase`].
    pub fn set_drain(&self, callback: extern "C" fn()) -> Result<(), SignalError> {
        self.check_ready()?;
        let set_drain_fn = self.set_drain_fn.unwrap();
        // SAFETY: `callback` is a valid `extern "C" fn()`; the tramp ABI has
        // no bare fn-pointer type, so it crosses as an opaque pointer and the
        // host casts it back. Pointer and fn pointer have the same layout.
        let callback_ptr =
            unsafe { std::mem::transmute::<extern "C" fn(), *mut c_void>(callback) };
        let code = set_drain_fn(self.ctx, callback_ptr);
        if code == 0 {
            Ok(())
        } else {
            Err(SignalError::from_status(code))
        }
    }

    /// Publishes a signal. `target = None` broadcasts. The call fails
    /// atomically if the topic is unknown or a queue cap would be exceeded;
    /// nothing is enqueued then.
    pub fn publish(
        &self,
        id: u32,
        target: Option<EntityId>,
        bytes: &[u8],
    ) -> Result<(), SignalError> {
        self.check_ready()?;
        if bytes.len() > MAX_SIGNAL_PAYLOAD_BYTES {
            return Err(SignalError::PayloadTooLarge);
        }
        let publish_fn = self.publish_fn.unwrap();
        let code = publish_fn(
            self.ctx,
            id,
            target.unwrap_or(SIGNAL_TARGET_BROADCAST),
            bytes.as_ptr(),
            bytes.len(),
        );
        if code == 0 {
            Ok(())
        } else {
            Err(SignalError::from_status(code))
        }
    }

    /// Pulls one delivery-capped batch from the FIFO and hands it to `f`,
    /// releasing the loan afterwards. Returns `Ok(false)` when nothing was
    /// delivered — queue empty, or the per-phase budget
    /// ([`MAX_PHASE_RECORDS`] / [`MAX_PHASE_BYTES`]) is already used up, in
    /// which case the FIFO tail stays queued for the next tick. `Ok(true)`
    /// means a batch was handled.
    ///
    /// Only valid during the drain phase the registered callback runs in;
    /// elsewhere the host reports [`SignalError::OutsidePhase`]. Nested or
    /// concurrent pulls (from inside `f`) fail with
    /// [`SignalError::LoanActive`].
    pub fn with_batch<F>(&self, f: F) -> Result<bool, SignalError>
    where
        F: for<'a> FnOnce(SignalBatch<'a>),
    {
        self.check_ready()?;
        let pull_fn = self.pull_fn.unwrap();
        let mut raw = SignalBatchRaw::default();
        // Plain `extern "C" fn` pointer (host trampoline), called like every
        // other resolved host method; `raw` is a valid, aligned out-param the
        // host fills with a loaned batch, released below on every path.
        let code = pull_fn(self.ctx, &mut raw as *mut SignalBatchRaw as *mut c_void);
        match code {
            0 => return Ok(false),
            1 => {}
            _ => return Err(SignalError::from_status(code)),
        }

        let loan = SignalLoan { api: self, raw };
        let (records, bytes) = loan.validate()?;
        let batch = SignalBatch {
            records,
            bytes,
            _not_send: std::marker::PhantomData,
        };
        f(batch);
        drop(loan);
        Ok(true)
    }
}

/// SDK-private RAII loan: created after a successful pull, releases the host
/// loan on drop (including unwinds out of the consumer closure). The
/// borrower cannot forget it — it is not part of the public API.
struct SignalLoan<'a> {
    api: &'a SignalApi,
    raw: SignalBatchRaw,
}

impl SignalLoan<'_> {
    /// One-pass validation of the host-filled raw batch; on success returns
    /// the borrowed record and byte slices, valid until this loan drops.
    fn validate(&self) -> Result<(&[SignalRecord], &[u8]), SignalError> {
        if self.raw.record_count == 0
            || self.raw.record_count as usize > MAX_PULL_RECORDS
            || self.raw.byte_len as usize > MAX_PULL_BYTES
            || self.raw.records.is_null()
            || self.raw.records as usize % std::mem::align_of::<SignalRecord>() != 0
            || self.raw.bytes.is_null()
        {
            return Err(SignalError::InvalidBatch);
        }
        // SAFETY: `records` is non-null, aligned, and `record_count` entries
        // stay valid and unmodified until the loan is released.
        let records = unsafe {
            std::slice::from_raw_parts(self.raw.records, self.raw.record_count as usize)
        };
        // SAFETY: `bytes` is non-null (even for empty payloads, the host
        // hands out a non-null pointer) and `byte_len` bytes stay readable
        // and unmodified until the loan is released.
        let bytes = unsafe {
            std::slice::from_raw_parts(self.raw.bytes, self.raw.byte_len as usize)
        };
        for record in records {
            let start = record.offset as usize;
            let end = start + record.len as usize;
            if end > bytes.len() {
                return Err(SignalError::InvalidBatch);
            }
        }
        Ok((records, bytes))
    }
}

impl Drop for SignalLoan<'_> {
    fn drop(&mut self) {
        // The host loan is paired with this pull; releasing even when the
        // consumer closure panicked keeps the bus usable. Plain
        // `extern "C" fn` pointer (host trampoline); `self.raw` identifies
        // the loan and the host validates the identity before clearing it.
        let release_fn = self.api.release_fn.unwrap();
        release_fn(self.api.ctx, &self.raw as *const SignalBatchRaw as *const c_void);
    }
}

/// A pulled, immutable batch of signals.
///
/// Lent only into the [`SignalApi::with_batch`] closure: it cannot outlive
/// the call, and the loan it views is released when the call ends. `!Send`
/// because the loaned host memory is only valid on the simulation thread.
pub struct SignalBatch<'a> {
    records: &'a [SignalRecord],
    bytes: &'a [u8],
    _not_send: std::marker::PhantomData<*const ()>,
}

impl<'a> SignalBatch<'a> {
    /// All records in the batch, in FIFO order.
    pub fn records(&self) -> &'a [SignalRecord] {
        self.records
    }

    /// Number of records (always ≥ 1 for a delivered batch).
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Always `false` for a delivered batch; present for range checks.
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// Iterates `(record, payload)` in FIFO order. Payload slices are views
    /// into the loaned byte buffer, valid only inside the closure.
    pub fn iter(&self) -> impl Iterator<Item = (SignalRecord, &'a [u8])> + 'a {
        // Copy the `'a` slices out so the iterator captures `'a` data rather
        // than the `&self` borrow; offsets were validated against `bytes`
        // when the batch was pulled.
        let records = self.records;
        let bytes = self.bytes;
        records.iter().map(move |record| {
            let start = record.offset as usize;
            let end = start + record.len as usize;
            (*record, &bytes[start..end])
        })
    }
}
