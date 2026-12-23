//! Generic engine signal bus: one FIFO of opaque-byte signals with runtime
//! named topics, delivered to the game library during a single
//! simulation-thread phase per tick.
//!
//! Lifecycle per tick: gameplay code calls [`SignalBus::publish`] any time
//! before the signal phase; the host opens exactly one phase after
//! `engine.frame` and before replication:
//!
//! ```text
//! bus.phase_begin();
//! if let Some(drain) = bus.registered_drain() { drain(); } // at most once
//! bus.phase_end();
//! ```
//!
//! Inside the drain callback the SDK pulls and releases waves until
//! [`SignalBus::pull_raw`] reports `Ok(None)`. Two independent caps bound a
//! tick: each batch is limited by the pull-batch constants, and the whole
//! phase by [`MAX_PHASE_RECORDS`]/[`MAX_PHASE_BYTES`]. A budget-spent pull is
//! indistinguishable from an empty queue; the FIFO tail stays queued, in
//! order, for the next tick.
//!
//! Delivery transfers views, not copies: a pull leases the front of the
//! queue as a [`SignalBatchRaw`] whose memory stays valid and unmodified
//! until [`SignalBus::release_raw`] (or [`SignalBus::phase_end`] force-
//! releasing a leftover loan). While a loan is out, publications are staged
//! in separate pending storage and merged behind the tail at release, so
//! loaned addresses never move. Releases advance a read head instead of
//! copying the live tail; the dead prefix is reclaimed at a single
//! recycling point, so partial delivery never copies live payloads.
//!
//! Targets carry the caller's entity id; the pull-time `is_alive` closure
//! discards stale generational targets during the pull that would have
//! delivered them.
//!
//! The registry validates and canonicalizes JSON metadata at registration,
//! rejects re-registration with different metadata, and accepts dynamic
//! registration at any time, including mid-phase. [`SignalBus::reset_dll`]
//! (game library reloaded) and [`SignalBus::reset_map`] (new map, same
//! library) define what survives a restart.
//!
//! The bus holds no game logic, no networking and no client state. It is not
//! thread-safe: every operation belongs to the simulation thread.

use std::collections::{hash_map::Entry, HashMap};
use std::ptr::NonNull;
use std::sync::Arc;

use deerpunk_engine_api::signal::{
    SignalBatchRaw, SignalError, SignalRecord, MAX_PHASE_BYTES, MAX_PHASE_RECORDS, MAX_PULL_BYTES,
    MAX_PULL_RECORDS, MAX_QUEUE_BYTES, MAX_QUEUE_RECORDS, MAX_SIGNAL_PAYLOAD_BYTES,
    MAX_TOPIC_METADATA_BYTES, MAX_TOPIC_NAME_BYTES, SIGNAL_TARGET_BROADCAST,
};
use deerpunk_engine_common::string_pool::{StringId, StringPool};

/// Drain callback type registered through the FFI layer. The host notifies
/// it at most once per phase, on the simulation thread; the callee pulls and
/// releases batches and may publish cascades.
pub type SignalDrainFn = extern "C" fn();

/// Internal knob set derived from the shared `engine_api::signal` constants,
/// so tests can shrink caps without a second source of truth in production.
#[derive(Clone, Copy, Debug)]
struct Limits {
    queue_max_records: usize,
    queue_max_bytes: usize,
    batch_max_records: usize,
    batch_max_bytes: usize,
    event_max_bytes: usize,
    phase_max_records: usize,
    phase_max_bytes: usize,
    name_max_bytes: usize,
    metadata_max_bytes: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            queue_max_records: MAX_QUEUE_RECORDS,
            queue_max_bytes: MAX_QUEUE_BYTES,
            batch_max_records: MAX_PULL_RECORDS,
            batch_max_bytes: MAX_PULL_BYTES,
            event_max_bytes: MAX_SIGNAL_PAYLOAD_BYTES,
            phase_max_records: MAX_PHASE_RECORDS,
            phase_max_bytes: MAX_PHASE_BYTES,
            name_max_bytes: MAX_TOPIC_NAME_BYTES,
            metadata_max_bytes: MAX_TOPIC_METADATA_BYTES,
        }
    }
}

/// Immutable definition of a signal topic.
///
/// `metadata` is the canonical JSON form (validated and re-serialized at
/// registration) of the registered metadata; the empty string is the "no
/// metadata" value.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignalTopicDef {
    /// Bus-local topic id assigned at registration, valid until the next
    /// DLL reset. `0` stays invalid so zero-initialized FFI records are rejectable.
    pub id: u32,
    /// Unique registration name, sharing the host string pool's bytes.
    pub name: Arc<str>,
    /// Canonicalized JSON metadata as registered.
    pub metadata: String,
}

/// Per-topic counters. `queued_*` track logical occupancy (accepted events
/// neither delivered nor discarded); storage behind an open loan does not
/// count as delivered, staged events do count as queued.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SignalTopicStats {
    /// Events accepted by `publish`.
    pub published: u64,
    /// Events handed to a consumer and released.
    pub delivered: u64,
    /// Events whose target failed `is_alive` at pull time.
    pub dropped_stale: u64,
    /// Events rejected because the queue was at a cap.
    pub rejected_full: u64,
    /// Events rejected because the payload exceeded the per-event cap.
    pub rejected_too_large: u64,
    /// Payload bytes accepted by `publish`.
    pub bytes_published: u64,
    /// Payload bytes of delivered events.
    pub bytes_delivered: u64,
    /// Events currently queued for this topic.
    pub queued_records: u64,
    /// Payload bytes currently queued for this topic.
    pub queued_bytes: u64,
}

/// Definition and live counters for one topic; the unit of [`SignalBus::snapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignalTopicSnapshot {
    /// Topic definition (id, name, canonical JSON metadata).
    pub def: SignalTopicDef,
    /// Live counters for the topic.
    pub stats: SignalTopicStats,
}

/// Owned plain-data view of the bus for inspector-style read access. Cheap
/// enough to take between phases; allocates one entry per registered topic.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SignalBusSnapshot {
    /// All registered topics in id order.
    pub topics: Vec<SignalTopicSnapshot>,
    /// Events currently queued across all topics.
    pub queued_records: u64,
    /// Payload bytes currently queued across all topics.
    pub queued_bytes: u64,
    /// Sequence value the next accepted event will receive.
    pub next_sequence: u64,
    /// Loans opened since engine start (raw pulls plus RAII pulls).
    pub loans_leased: u64,
    /// Phases opened since engine start.
    pub phases_run: u64,
    /// Whether a drain callback is installed.
    pub drain_installed: bool,
}

/// Record arena plus its byte arena with a read head. Records reference
/// payload bytes through `offset`/`len`; records are appended in offset
/// order and cover the byte range with no overlap. Releases retire a front
/// window by advancing the heads without moving anything; a single
/// recycling point reclaims the dead prefix when it dominates the arena.
///
/// Offsets are absolute into `bytes` while a record waits in the queue; the
/// records of an open loan are rebased to window-relative offsets at pull
/// time (the layout the SDK batch contract hands out) and are dead after
/// release, so the two offset bases never mix inside live data.
#[derive(Default)]
struct QueueStorage {
    records: Vec<SignalRecord>,
    bytes: Vec<u8>,
    /// First record not yet delivered or discarded.
    head_record: usize,
    /// First payload byte of the live region.
    head_byte: usize,
}

impl QueueStorage {
    fn clear(&mut self) {
        // Capacity is kept: steady-state draining reuses both arenas.
        self.records.clear();
        self.bytes.clear();
        self.head_record = 0;
        self.head_byte = 0;
    }

    /// Reclaims the dead prefix in front of the heads with one memmove of
    /// the live region. Called only when the dead prefix dominates the
    /// arena, which amortizes the copy to O(1) per payload byte.
    fn compact(&mut self) {
        if self.head_record > 0 {
            self.records.drain(0..self.head_record);
        }
        if self.head_byte > 0 {
            self.bytes.copy_within(self.head_byte.., 0);
            self.bytes.truncate(self.bytes.len() - self.head_byte);
            for record in self.records.iter_mut() {
                record.offset -= self.head_byte as u32;
            }
        }
        self.head_record = 0;
        self.head_byte = 0;
    }
}

/// Open loan over the queue's front window: the raw batch handed to the
/// consumer plus the window bookkeeping used at release. The raw batch is
/// the loan's identity; `release_raw` validates against it. Window bounds
/// are absolute queue positions; release only advances the read heads, it
/// never moves live data.
struct LoanState {
    raw: SignalBatchRaw,
    /// Deliverable records, compacted to the front of the window.
    kept: usize,
    /// Index of the window's first record (the read head at pull time).
    window_start_record: usize,
    /// Total window records (deliverable + discarded-stale copies) the
    /// release retires.
    window_records: usize,
    /// One past the window's last payload byte (absolute).
    window_end_byte: usize,
}

fn loan_matches(loan: &LoanState, raw: &SignalBatchRaw) -> bool {
    loan.raw.records == raw.records
        && loan.raw.record_count == raw.record_count
        && loan.raw.bytes == raw.bytes
        && loan.raw.byte_len == raw.byte_len
}

// Rust-side convenience for exercising the same loan path in tests.
#[cfg(test)]
pub struct SignalBatch<'a> {
    bus: &'a mut SignalBus,
    raw: SignalBatchRaw,
}

#[cfg(test)]
impl SignalBatch<'_> {
    /// Number of deliverable events in the batch.
    pub fn len(&self) -> usize {
        self.bus.loan_records().len()
    }

    /// Whether the batch carries no deliverable events. A handed-out batch
    /// is never empty: a pull that would deliver nothing reports `None`.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Iterate the batch as `(record, payload)` pairs. `record.offset`/`len`
    /// address the payload within the batch's byte slice; stale targets are
    /// already excluded. Payload borrows end with the batch.
    pub fn iter(&self) -> impl Iterator<Item = (SignalRecord, &[u8])> + '_ {
        let records = self.bus.loan_records();
        let bytes = self.bus.loan_bytes();
        records.iter().map(move |record| {
            let start = record.offset as usize;
            let end = start + record.len as usize;
            (*record, &bytes[start..end])
        })
    }
}

#[cfg(test)]
impl Drop for SignalBatch<'_> {
    fn drop(&mut self) {
        // The batch's own raw always matches the open loan unless the same
        // batch was released out-of-band earlier; in that case the loan is
        // already gone and there is nothing left to release.
        let _ = self.bus.release_raw(&self.raw);
    }
}

/// Engine-owned signal queue and topic registry.
pub struct SignalBus {
    limits: Limits,
    strings: Arc<StringPool>,
    topics: Vec<TopicSlot>,
    topic_ids: HashMap<StringId, u32>,
    /// Active FIFO; a loaned window is always its front prefix.
    main: QueueStorage,
    /// Publications staged while a loan is open, merged into `main` at release.
    pending: QueueStorage,
    active_loan: Option<LoanState>,
    /// Phase window state; pulls inside it count against the phase budget.
    in_phase: bool,
    phase_records_used: usize,
    phase_bytes_used: usize,
    drain: Option<SignalDrainFn>,
    /// Reusable per-release tally of `(topic, count, bytes)`; no steady-state
    /// allocation in the drain loop.
    tally: Vec<(u32, u64, u64)>,
    queued_records: u64,
    queued_bytes: u64,
    next_sequence: u64,
    loans_leased: u64,
    phases_run: u64,
}

struct TopicSlot {
    def: SignalTopicDef,
    stats: SignalTopicStats,
}

impl SignalBus {
    /// Creates a standalone bus with an isolated name pool.
    pub fn new() -> Self {
        Self::with_strings(Arc::new(StringPool::default()))
    }

    /// Creates a bus that shares topic names with the running host.
    pub fn with_strings(strings: Arc<StringPool>) -> Self {
        Self {
            limits: Limits::default(),
            strings,
            topics: Vec::new(),
            topic_ids: HashMap::new(),
            main: QueueStorage::default(),
            pending: QueueStorage::default(),
            active_loan: None,
            in_phase: false,
            phase_records_used: 0,
            phase_bytes_used: 0,
            drain: None,
            tally: Vec::new(),
            queued_records: 0,
            queued_bytes: 0,
            next_sequence: 1,
            loans_leased: 0,
            phases_run: 0,
        }
    }

    /// The game library was (re)loaded: everything the previous binary owned
    /// is void — registered topics, queued events, counters, the drain
    /// registration and any open loan. The new library starts from an empty
    /// registry and re-registers its topics and drain. Interned names belong
    /// to the host, not the library, and survive the reset.
    pub fn reset_dll(&mut self) {
        if self.active_loan.is_some() {
            log::warn!("signal_bus: dll reset with an open loan; discarding it");
        }
        self.active_loan = None;
        self.in_phase = false;
        self.phase_records_used = 0;
        self.phase_bytes_used = 0;
        self.drain = None;
        self.main.clear();
        self.pending.clear();
        self.topics.clear();
        self.topic_ids.clear();
        self.tally.clear();
        self.queued_records = 0;
        self.queued_bytes = 0;
        self.next_sequence = 1;
        self.loans_leased = 0;
        self.phases_run = 0;
    }

    /// A new map loaded under the same game library: queued events reference
    /// the previous map's entities and are discarded; the registry, the
    /// drain registration and cumulative counters survive. Per-topic queued
    /// occupancy resets to zero because nothing remains queued.
    pub fn reset_map(&mut self) {
        if self.active_loan.is_some() {
            log::warn!("signal_bus: map reset with an open loan; discarding it");
        }
        self.active_loan = None;
        self.main.clear();
        self.pending.clear();
        for slot in &mut self.topics {
            slot.stats.queued_records = 0;
            slot.stats.queued_bytes = 0;
        }
        self.queued_records = 0;
        self.queued_bytes = 0;
    }

    /// Registers a topic and returns its id. Registering an existing name
    /// with identical canonical metadata is idempotent and returns the
    /// existing id; different metadata is [`SignalError::TopicConflict`].
    /// Registration is dynamic: topics may be created at any time, including
    /// while a loan is open. Only register trusted names from the game's
    /// bounded vocabulary: valid names remain interned for the host lifetime.
    /// Returns [`SignalError::InvalidTopic`] for invalid names or metadata,
    /// or if the host name pool is full and the name is not yet interned.
    pub fn register(&mut self, name: &str, metadata_json: &str) -> Result<u32, SignalError> {
        if name.is_empty() || name.len() > self.limits.name_max_bytes {
            log::debug!(
                "signal_bus: rejected topic name {:?} (limit is {} bytes)",
                name,
                self.limits.name_max_bytes
            );
            return Err(SignalError::InvalidTopic);
        }
        let canonical = canonical_metadata(metadata_json, self.limits.metadata_max_bytes)?;
        let name_id = self.strings.intern(name).ok_or(SignalError::InvalidTopic)?;
        match self.topic_ids.entry(name_id) {
            Entry::Occupied(entry) => {
                let id = *entry.get();
                if self.topics[(id - 1) as usize].def.metadata == canonical {
                    Ok(id)
                } else {
                    Err(SignalError::TopicConflict)
                }
            }
            Entry::Vacant(entry) => {
                let id = self.topics.len() as u32 + 1;
                let name = self
                    .strings
                    .resolve(name_id)
                    .expect("the host pool retains interned names");
                self.topics.push(TopicSlot {
                    def: SignalTopicDef {
                        id,
                        name,
                        metadata: canonical,
                    },
                    stats: SignalTopicStats::default(),
                });
                entry.insert(id);
                Ok(id)
            }
        }
    }

    /// Installs the drain callback. Re-installing the same pointer is
    /// idempotent; a different pointer while one is installed is
    /// [`SignalError::DrainConflict`] — only [`SignalBus::reset_dll`]
    /// clears the registration.
    pub fn set_drain(&mut self, drain: SignalDrainFn) -> Result<(), SignalError> {
        match self.drain {
            Some(existing) if std::ptr::fn_addr_eq(existing, drain) => Ok(()),
            Some(_) => Err(SignalError::DrainConflict),
            None => {
                self.drain = Some(drain);
                Ok(())
            }
        }
    }

    /// The registered drain callback, if any.
    pub fn registered_drain(&self) -> Option<SignalDrainFn> {
        self.drain
    }

    /// Publishes one event to a topic. [`SIGNAL_TARGET_BROADCAST`] routes to
    /// every listener; a specific target is validated for staleness only at
    /// pull time, since the entity may die between publish and delivery.
    /// Caps are explicit: queue record/byte caps produce
    /// [`SignalError::QueueFull`], an oversized payload
    /// [`SignalError::PayloadTooLarge`], and nothing is enqueued on error.
    ///
    /// Publishing while a loan is open is allowed; the event is staged in
    /// side storage and becomes visible when the loan is released.
    pub fn publish(&mut self, topic: u32, target: u64, payload: &[u8]) -> Result<(), SignalError> {
        if self.slot(topic).is_none() {
            return Err(SignalError::UnknownTopic);
        }
        if payload.len() > self.limits.event_max_bytes {
            let slot = self.slot_mut(topic).expect("topic checked above");
            slot.stats.rejected_too_large += 1;
            return Err(SignalError::PayloadTooLarge);
        }
        if self.queued_records as usize + 1 > self.limits.queue_max_records
            || self.queued_bytes as usize + payload.len() > self.limits.queue_max_bytes
        {
            let slot = self.slot_mut(topic).expect("topic checked above");
            slot.stats.rejected_full += 1;
            return Err(SignalError::QueueFull);
        }
        {
            let slot = self.slot_mut(topic).expect("topic checked above");
            slot.stats.published += 1;
            slot.stats.bytes_published += payload.len() as u64;
            slot.stats.queued_records += 1;
            slot.stats.queued_bytes += payload.len() as u64;
        }
        let sequence = {
            let sequence = self.next_sequence;
            self.next_sequence += 1;
            sequence
        };
        // Field-disjoint borrows: the storage choice must not re-enter a
        // slot borrow, so it comes after the stats block above.
        let dest = if self.active_loan.is_some() {
            &mut self.pending
        } else {
            &mut self.main
        };
        let offset = dest.bytes.len() as u32;
        dest.records.push(SignalRecord {
            id: topic,
            target,
            sequence,
            offset,
            len: payload.len() as u32,
        });
        dest.bytes.extend_from_slice(payload);
        self.queued_records += 1;
        self.queued_bytes += payload.len() as u64;
        Ok(())
    }

    /// Whether anything is queued for delivery. True while events wait on a
    /// spent phase budget or an open loan, not only when the queue is empty.
    pub fn has_pending(&self) -> bool {
        self.queued_records > 0
    }

    /// Events currently queued across all topics.
    pub fn pending_records(&self) -> usize {
        self.queued_records as usize
    }

    /// Payload bytes currently queued across all topics.
    pub fn pending_bytes(&self) -> usize {
        self.queued_bytes as usize
    }

    /// Opens the drain phase window: resets the per-phase delivery budget
    /// and enables its enforcement. The host calls this immediately before
    /// notifying the drain callback.
    pub fn phase_begin(&mut self) {
        debug_assert!(
            !self.in_phase,
            "signal_bus: phase_begin while a phase is already open"
        );
        if self.in_phase {
            log::warn!(
                "signal_bus: phase_begin while a phase is already open; restarting the budget"
            );
        }
        self.in_phase = true;
        self.phase_records_used = 0;
        self.phase_bytes_used = 0;
        self.phases_run += 1;
    }

    /// Closes the drain phase window. A loan left open by the consumer is
    /// force-released (its events count as delivered, staged publications
    /// merge); this is sound because the SDK loan is private and cannot be
    /// stored past its closure.
    pub fn phase_end(&mut self) {
        if let Some(loan) = self.active_loan.take() {
            log::warn!(
                "signal_bus: phase ended with an open loan; force-releasing {} events",
                loan.kept
            );
            self.release_loan(loan);
        }
        self.in_phase = false;
        self.phase_records_used = 0;
        self.phase_bytes_used = 0;
    }

    /// Leases the next delivery batch: a bounded prefix of the FIFO, handed
    /// out as a raw batch whose memory stays valid and unmodified until
    /// [`SignalBus::release_raw`] (or phase end). Stale targets inside the
    /// scanned prefix — `target != 0` and `!is_alive(target)` — are
    /// discarded here and never count against the batch or phase budgets,
    /// so a queue holding only stale events drains to empty.
    ///
    /// Returns `Ok(None)` when there is nothing to deliver now: the queue
    /// is empty, or the phase budget is spent (FIFO tail retained, in
    /// order, for the next tick). Errors with [`SignalError::LoanActive`]
    /// while another loan is open.
    pub fn pull_raw(
        &mut self,
        is_alive: &mut dyn FnMut(u64) -> bool,
    ) -> Result<Option<SignalBatchRaw>, SignalError> {
        if self.active_loan.is_some() {
            return Err(SignalError::LoanActive);
        }
        let head_record = self.main.head_record;
        if head_record >= self.main.records.len() {
            // Pending can only be non-empty under an open loan, excluded above.
            return Ok(None);
        }
        // Exact caps: the batch caps and the remaining phase budget bind
        // jointly, so a late batch cannot overshoot the phase budget.
        // Outside a phase window the budget is unlimited.
        let phase_record_room = if self.in_phase {
            self.limits
                .phase_max_records
                .saturating_sub(self.phase_records_used)
        } else {
            usize::MAX
        };
        let phase_byte_room = if self.in_phase {
            self.limits
                .phase_max_bytes
                .saturating_sub(self.phase_bytes_used)
        } else {
            usize::MAX
        };
        let record_cap = self.limits.batch_max_records.min(phase_record_room);
        let head_byte = self.main.head_byte;
        let mut kept = 0usize;
        let mut kept_bytes = 0usize;
        let mut scan_end = head_record;
        let mut window_end = head_byte;
        let mut stale_records = 0u64;
        let mut stale_bytes = 0u64;
        for read in head_record..self.main.records.len() {
            let record = self.main.records[read];
            if record.target != SIGNAL_TARGET_BROADCAST && !is_alive(record.target) {
                // Stale targets never consume batch or phase budget, so a
                // pull always makes progress on live events and a fully
                // stale queue drains to empty.
                scan_end = read + 1;
                window_end = window_end.max(record.offset as usize + record.len as usize);
                // Slots and queue records are touched sequentially, so the
                // disjoint field borrows stay legal without a tally buffer.
                if let Some(slot) = self.slot_mut(record.id) {
                    slot.stats.dropped_stale += 1;
                    // Occupancy is logical: discarded events leave the
                    // queue at pull even though their bytes occupy the
                    // window until the read head retires it.
                    slot.stats.queued_records -= 1;
                    slot.stats.queued_bytes -= record.len as u64;
                }
                stale_records += 1;
                stale_bytes += record.len as u64;
                continue;
            }
            if kept == record_cap {
                break;
            }
            let record_len = record.len as usize;
            // The first live record is exempt from the batch byte cap (the
            // shared payload cap makes it moot in production; arbitrary
            // smaller test caps stay livelock-free). The phase byte room
            // has no exemption: an event that does not fit the remaining
            // budget is retained in FIFO order for the next tick.
            if (kept > 0 && kept_bytes + record_len > self.limits.batch_max_bytes)
                || kept_bytes + record_len > phase_byte_room
            {
                break;
            }
            // Compact deliverable records to the window front; the slot
            // left behind holds a duplicate of an already-discarded stale
            // record or another moved entry, retired with the window.
            if read != head_record + kept {
                self.main.records.swap(read, head_record + kept);
            }
            kept += 1;
            kept_bytes += record_len;
            scan_end = read + 1;
            window_end = window_end.max(record.offset as usize + record.len as usize);
        }
        self.queued_records -= stale_records;
        self.queued_bytes -= stale_bytes;
        if kept == 0 {
            // Nothing deliverable: the scanned prefix was entirely stale.
            // Retire exactly that prefix; when the caps stopped the scan,
            // the live tail stays queued untouched in FIFO order.
            self.release_loan(LoanState {
                raw: SignalBatchRaw::default(),
                kept: 0,
                window_start_record: head_record,
                window_records: scan_end - head_record,
                window_end_byte: window_end,
            });
            return Ok(None);
        }
        // Loan records carry window-relative offsets, the form the SDK
        // batch contract hands out; live records beyond the window keep
        // absolute offsets and are rebased when their own turn comes.
        for record in &mut self.main.records[head_record..head_record + kept] {
            record.offset -= head_byte as u32;
        }
        self.phase_records_used += kept;
        self.phase_bytes_used += kept_bytes;
        self.loans_leased += 1;
        // The SDK-side batch validation rejects null pointers even for
        // zero-length slices; the record window is never empty here and an
        // empty byte window hands out the non-null dangling pointer.
        let raw = SignalBatchRaw {
            records: self.main.records[head_record..head_record + kept].as_ptr(),
            record_count: kept as u32,
            bytes: if window_end > head_byte {
                self.main.bytes[head_byte..window_end].as_ptr()
            } else {
                NonNull::<u8>::dangling().as_ptr()
            },
            byte_len: (window_end - head_byte) as u32,
        };
        self.active_loan = Some(LoanState {
            raw,
            kept,
            window_start_record: head_record,
            window_records: scan_end - head_record,
            window_end_byte: window_end,
        });
        Ok(Some(raw))
    }

    /// Releases the loan identified by `raw`: marks its deliverable records
    /// delivered, retires the window by advancing the read head (live data
    /// is not copied), reclaims the dead prefix at the single recycling
    /// point when it dominates the arena, and merges publications staged
    /// during the loan behind the tail.
    ///
    /// Errors with [`SignalError::InvalidBatch`] when no loan is open or
    /// `raw` does not identify it.
    pub fn release_raw(&mut self, raw: &SignalBatchRaw) -> Result<(), SignalError> {
        if !self
            .active_loan
            .as_ref()
            .is_some_and(|loan| loan_matches(loan, raw))
        {
            return Err(SignalError::InvalidBatch);
        }
        let loan = self.active_loan.take().expect("loan checked above");
        self.release_loan(loan);
        Ok(())
    }

    /// Engine-internal RAII convenience over [`SignalBus::pull_raw`] and
    /// [`SignalBus::release_raw`]; the returned batch releases on drop.
    #[cfg(test)]
    pub fn pull(
        &mut self,
        is_alive: &mut dyn FnMut(u64) -> bool,
    ) -> Result<Option<SignalBatch<'_>>, SignalError> {
        match self.pull_raw(is_alive)? {
            None => Ok(None),
            Some(raw) => Ok(Some(SignalBatch { bus: self, raw })),
        }
    }

    /// Deliverable records of the open loan, in delivery order. The slice
    /// stays put — with staged publications excluded — until release.
    ///
    /// # Panics
    /// If no loan is open.
    #[cfg(test)]
    pub fn loan_records(&self) -> &[SignalRecord] {
        let loan = self.active_loan.as_ref().expect("signal_bus: no open loan");
        &self.main.records[loan.window_start_record..loan.window_start_record + loan.kept]
    }

    /// Byte slice of the open loan; record offsets address into it. Stable
    /// until release.
    ///
    /// # Panics
    /// If no loan is open.
    #[cfg(test)]
    pub fn loan_bytes(&self) -> &[u8] {
        let loan = self.active_loan.as_ref().expect("signal_bus: no open loan");
        &self.main.bytes[self.main.head_byte..loan.window_end_byte]
    }

    /// Owned plain-data snapshot of topic definitions, counters and global
    /// state for inspector-style readers.
    pub fn snapshot(&self) -> SignalBusSnapshot {
        SignalBusSnapshot {
            topics: self
                .topics
                .iter()
                .map(|slot| SignalTopicSnapshot {
                    def: slot.def.clone(),
                    stats: slot.stats,
                })
                .collect(),
            queued_records: self.queued_records,
            queued_bytes: self.queued_bytes,
            next_sequence: self.next_sequence,
            loans_leased: self.loans_leased,
            phases_run: self.phases_run,
            drain_installed: self.drain.is_some(),
        }
    }

    /// Shared end-of-window work: deliver tallies for the kept records,
    /// retire the window by advancing the read heads (nothing is copied),
    /// merge staged publications behind the tail and run the single
    /// recycling point when the dead prefix dominates the arena. Also
    /// serves the loan-less stale-prefix release inside `pull_raw`
    /// (`kept == 0`): same bookkeeping with an empty deliver set.
    fn release_loan(&mut self, loan: LoanState) {
        let mut tally = std::mem::take(&mut self.tally);
        let mut delivered_records = 0u64;
        let mut delivered_bytes = 0u64;
        // The first `kept` window entries are the compacted deliverable
        // records; the remainder are stale duplicates retired with them.
        let kept_end = loan.window_start_record + loan.kept;
        for record in &self.main.records[loan.window_start_record..kept_end] {
            tally_push(&mut tally, record.id, 1, record.len as u64);
        }
        for (id, count, bytes) in tally.drain(..) {
            if let Some(slot) = self.slot_mut(id) {
                slot.stats.delivered += count;
                slot.stats.bytes_delivered += bytes;
                slot.stats.queued_records -= count;
                slot.stats.queued_bytes -= bytes;
            }
            delivered_records += count;
            delivered_bytes += bytes;
        }
        self.queued_records -= delivered_records;
        self.queued_bytes -= delivered_bytes;
        self.main.head_record = loan.window_start_record + loan.window_records;
        self.main.head_byte = loan.window_end_byte;
        if !self.pending.records.is_empty() {
            let base = self.main.bytes.len() as u32;
            for mut record in self.pending.records.drain(..) {
                record.offset += base;
                self.main.records.push(record);
            }
            self.main.bytes.extend_from_slice(&self.pending.bytes);
            self.pending.bytes.clear();
        }
        // One recycling point: reclaim the dead prefix only when it
        // dominates the arena (or the queue fully drained), amortizing the
        // single memmove to O(1) per payload byte and keeping steady-state
        // partial delivery from growing the arenas without bound.
        if self.main.head_byte * 2 >= self.main.bytes.len() {
            self.main.compact();
        }
        self.tally = tally;
    }

    fn slot(&self, topic: u32) -> Option<&TopicSlot> {
        if topic == 0 {
            return None;
        }
        self.topics.get(topic as usize - 1)
    }

    fn slot_mut(&mut self, topic: u32) -> Option<&mut TopicSlot> {
        if topic == 0 {
            return None;
        }
        self.topics.get_mut(topic as usize - 1)
    }

    /// Standalone test bus with selected limits overridden.
    #[cfg(test)]
    fn with(limits: Limits) -> Self {
        let mut bus = Self::new();
        bus.limits = limits;
        bus
    }
}

impl Default for SignalBus {
    fn default() -> Self {
        Self::new()
    }
}

/// Accumulates `(topic, count, bytes)` tallies, keeping at most one entry per
/// topic; batch sizes bound the scan.
fn tally_push(tally: &mut Vec<(u32, u64, u64)>, topic: u32, count: u64, bytes: u64) {
    for entry in tally.iter_mut() {
        if entry.0 == topic {
            entry.1 += count;
            entry.2 += bytes;
            return;
        }
    }
    tally.push((topic, count, bytes));
}

/// Validates registration metadata and returns its canonical form. An empty
/// string means "no metadata"; otherwise the input must parse as JSON and
/// the canonical form must fit the metadata cap.
fn canonical_metadata(metadata_json: &str, cap: usize) -> Result<String, SignalError> {
    if metadata_json.is_empty() {
        return Ok(String::new());
    }
    let value: serde_json::Value =
        serde_json::from_str(metadata_json).map_err(|_| SignalError::InvalidTopic)?;
    let canonical = value.to_string();
    if canonical.len() > cap {
        log::debug!(
            "signal_bus: canonical metadata is {} bytes, limit is {cap}",
            canonical.len()
        );
        return Err(SignalError::InvalidTopic);
    }
    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::time::Instant;

    /// Builds a `Limits` from the shared defaults with selected caps shrunk,
    /// keeping production values as the single source of truth.
    fn limits_with(shrink: impl FnOnce(&mut Limits)) -> Limits {
        let mut limits = Limits::default();
        shrink(&mut limits);
        limits
    }

    fn payload(seed: u8, len: usize) -> Vec<u8> {
        vec![seed; len]
    }

    /// Field projection for comparing record windows without relying on
    /// structural equality of the shared FFI type.
    fn record_keys(records: &[SignalRecord]) -> Vec<(u32, u64, u64, u32, u32)> {
        records
            .iter()
            .map(|record| {
                (
                    record.id,
                    record.target,
                    record.sequence,
                    record.offset,
                    record.len,
                )
            })
            .collect()
    }

    #[test]
    fn register_assigns_ids_and_rejects_conflicts() {
        let strings = Arc::new(StringPool::default());
        strings.intern("unrelated/prefab").unwrap();
        let b_name_id = strings.intern("topic/b").unwrap();
        let shared_b_name = strings.resolve(b_name_id).unwrap();
        let mut bus = SignalBus::with_strings(Arc::clone(&strings));

        assert_eq!(bus.register("topic/a", "null").unwrap(), 1);
        assert_eq!(bus.register("topic/b", "{}").unwrap(), 2);
        let snapshot = bus.snapshot();
        assert_eq!(snapshot.topics[0].def.name.as_ref(), "topic/a");
        assert!(Arc::ptr_eq(&snapshot.topics[1].def.name, &shared_b_name));

        // A separate bus can use the same name with a different id and metadata.
        let mut other = SignalBus::with_strings(strings);
        assert_eq!(other.register("topic/b", "[]").unwrap(), 1);
        // Re-registering with equivalent metadata is idempotent.
        assert_eq!(bus.register("topic/a", " null ").unwrap(), 1);
        assert_eq!(bus.register("topic/b", "{}").unwrap(), 2);
        // Different metadata for a live name is a conflict.
        assert_eq!(
            bus.register("topic/a", "{}"),
            Err(SignalError::TopicConflict)
        );
        // Empty metadata is the documented "no metadata" form.
        assert_eq!(bus.register("topic/empty", "").unwrap(), 3);
        assert_eq!(bus.register("topic/empty", "").unwrap(), 3);
    }

    #[test]
    fn invalid_registration_does_not_intern_names() {
        let strings = Arc::new(StringPool::default());
        let mut bus = SignalBus::with_strings(Arc::clone(&strings));
        let oversized_name = "é".repeat(MAX_TOPIC_NAME_BYTES / 2 + 1);
        let oversized_metadata = format!("\"{}\"", "v".repeat(MAX_TOPIC_METADATA_BYTES));

        for (name, metadata) in [
            ("", "null"),
            (oversized_name.as_str(), "null"),
            ("topic/bad-json", "not json"),
            ("topic/large-json", oversized_metadata.as_str()),
        ] {
            assert_eq!(bus.register(name, metadata), Err(SignalError::InvalidTopic));
            assert_eq!(strings.find(name), None);
        }
        assert_eq!(bus.register("topic/valid", "").unwrap(), 1);
    }

    #[test]
    fn metadata_is_validated_and_canonicalized() {
        let mut bus = SignalBus::new();
        bus.register("meta/topic", "{\n  \"b\": 2,\n  \"a\": [1, 2]\n}\n")
            .unwrap();
        let snapshot = bus.snapshot();
        assert_eq!(snapshot.topics.len(), 1);
        assert_eq!(snapshot.topics[0].def.metadata, "{\"a\":[1,2],\"b\":2}");
        assert_eq!(snapshot.topics[0].def.id, 1);
    }

    #[test]
    fn publish_requires_registered_topic() {
        let mut bus = SignalBus::new();
        assert_eq!(
            bus.publish(0, SIGNAL_TARGET_BROADCAST, b"x"),
            Err(SignalError::UnknownTopic)
        );
        assert_eq!(
            bus.publish(999, SIGNAL_TARGET_BROADCAST, b"x"),
            Err(SignalError::UnknownTopic)
        );
    }

    #[test]
    fn fifo_order_survives_count_capped_pulls() {
        let mut bus = SignalBus::with(limits_with(|limits| limits.batch_max_records = 3));
        let a = bus.register("fifo/a", "null").unwrap();
        let b = bus.register("fifo/b", "null").unwrap();
        for index in 0..7u64 {
            let topic = if index % 2 == 0 { a } else { b };
            let text = format!("event-{index}");
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, text.as_bytes())
                .unwrap();
        }
        assert_eq!(bus.pending_records(), 7);
        let mut seen = Vec::new();
        for wave in 0..3 {
            let mut is_alive = |_: u64| true;
            let batch = bus.pull(&mut is_alive).unwrap().expect("wave available");
            assert_eq!(batch.len(), if wave < 2 { 3 } else { 1 });
            for (record, bytes) in batch.iter() {
                seen.push((record.id, record.sequence, bytes.to_vec()));
            }
        }
        let mut is_alive = |_: u64| true;
        assert!(bus.pull(&mut is_alive).unwrap().is_none());
        // Global sequence is monotonic across interleaved topics.
        for (index, (topic, sequence, bytes)) in seen.iter().enumerate() {
            let expected_topic = if index % 2 == 0 { a } else { b };
            assert_eq!(*topic, expected_topic);
            assert_eq!(*sequence, (index + 1) as u64);
            assert_eq!(bytes, format!("event-{index}").as_bytes());
        }
        let snapshot = bus.snapshot();
        assert_eq!(snapshot.topics[0].stats.delivered, 4);
        assert_eq!(snapshot.topics[1].stats.delivered, 3);
        assert_eq!(snapshot.loans_leased, 3);
        assert!(!bus.has_pending());
        assert_eq!(bus.pending_records(), 0);
    }

    #[test]
    fn byte_budget_preserves_fifo_tail() {
        let mut bus = SignalBus::with(limits_with(|limits| limits.batch_max_bytes = 24));
        let topic = bus.register("bytes/topic", "null").unwrap();
        for seed in 1..=3u8 {
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(seed, 10))
                .unwrap();
        }
        let mut is_alive = |_: u64| true;
        let first = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(
            first.len(),
            2,
            "third event would exceed the batch byte budget"
        );
        for (record, bytes) in first.iter() {
            assert_eq!(bytes.len(), 10);
            assert_eq!(bytes[0], record.sequence as u8);
        }
        drop(first);
        let second = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(second.len(), 1);
        drop(second);
        assert!(!bus.has_pending());

        // A single payload larger than the batch budget is still delivered
        // whole when it is the batch's first record; nothing can livelock.
        let mut bus = SignalBus::with(limits_with(|limits| {
            limits.batch_max_bytes = 24;
            limits.event_max_bytes = 40;
        }));
        let topic = bus.register("bytes/large", "null").unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(9, 40))
            .unwrap();
        let mut is_alive = |_: u64| true;
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(batch.len(), 1);
        assert_eq!(batch.iter().next().unwrap().1.len(), 40);
        drop(batch);
        assert!(!bus.has_pending());
    }

    #[test]
    fn phase_record_budget_is_exact_on_partial_last_batch() {
        let mut bus = SignalBus::with(limits_with(|limits| {
            limits.batch_max_records = 3;
            limits.phase_max_records = 7;
        }));
        let topic = bus.register("phase/exact-records", "null").unwrap();
        for seed in 1..=10u8 {
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(seed, 4))
                .unwrap();
        }
        bus.phase_begin();
        let mut delivered = Vec::new();
        let mut lens = Vec::new();
        let mut is_alive = |_: u64| true;
        while let Some(batch) = bus.pull(&mut is_alive).unwrap() {
            lens.push(batch.len());
            delivered.extend(batch.iter().map(|(record, _)| record.sequence));
        }
        bus.phase_end();
        // Batches are capped at min(batch cap, remaining phase records):
        // 3, 3, then exactly the 1 remaining record — the 8th never leaks
        // into the last batch of the tick.
        assert_eq!(lens, [3, 3, 1]);
        assert_eq!(delivered, [1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(bus.pending_records(), 3);
        assert_eq!(bus.snapshot().next_sequence, 11);
        // Next tick drains the retained tail in FIFO order.
        bus.phase_begin();
        let mut delivered = Vec::new();
        let mut is_alive = |_: u64| true;
        while let Some(batch) = bus.pull(&mut is_alive).unwrap() {
            delivered.extend(batch.iter().map(|(record, _)| record.sequence));
        }
        bus.phase_end();
        assert_eq!(delivered, [8, 9, 10]);
        assert!(!bus.has_pending());
    }

    #[test]
    fn phase_byte_budget_retains_first_unfitting_event() {
        let mut bus = SignalBus::with(limits_with(|limits| {
            limits.batch_max_bytes = 24;
            limits.phase_max_bytes = 50;
        }));
        let topic = bus.register("phase/exact-bytes", "null").unwrap();
        for seed in 1..=6u8 {
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(seed, 10))
                .unwrap();
        }
        bus.phase_begin();
        let mut delivered = 0usize;
        let mut lens = Vec::new();
        let mut is_alive = |_: u64| true;
        while let Some(batch) = bus.pull(&mut is_alive).unwrap() {
            lens.push(batch.len());
            delivered += batch.len();
        }
        bus.phase_end();
        // 20 + 20 + 10 payload bytes exhaust the 50-byte phase budget
        // exactly; the sixth event does not fit the zero remainder and is
        // retained instead of overshooting the budget.
        assert_eq!(lens, [2, 2, 1]);
        assert_eq!(delivered, 5);
        assert_eq!(bus.pending_records(), 1);
        let mut is_alive = |_: u64| true;
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(batch.iter().next().unwrap().1, &[6u8; 10][..]);
    }

    #[test]
    fn stale_targets_are_discarded_at_pull() {
        const ALIVE: u64 = 0x1002;
        let mut bus = SignalBus::new();
        let topic = bus.register("target/topic", "null").unwrap();
        let mut is_alive = |target: u64| target == ALIVE;
        bus.publish(topic, 0x1001, b"stale-one").unwrap();
        bus.publish(topic, ALIVE, b"alive").unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"broadcast")
            .unwrap();
        bus.publish(topic, 0x1003, b"stale-two").unwrap();
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        let delivered: Vec<(u64, &[u8])> = batch
            .iter()
            .map(|(record, bytes)| (record.target, bytes))
            .collect();
        assert_eq!(
            delivered,
            [
                (ALIVE, b"alive".as_slice()),
                (SIGNAL_TARGET_BROADCAST, b"broadcast".as_slice())
            ]
        );
        drop(batch);
        let stats = bus.snapshot().topics[0].stats;
        assert_eq!(stats.delivered, 2);
        assert_eq!(stats.dropped_stale, 2);
        assert_eq!(stats.queued_records, 0);
        assert_eq!(bus.pending_records(), 0);
        assert!(!bus.has_pending());
        assert!(bus.pull(&mut is_alive).unwrap().is_none());
    }

    #[test]
    fn stale_discard_spans_batch_cap_without_spending_budget() {
        const ALIVE: u64 = 0x7;
        let mut bus = SignalBus::with(limits_with(|limits| limits.batch_max_records = 1));
        let topic = bus.register("target/cap", "null").unwrap();
        let mut is_alive = |target: u64| target == ALIVE;
        bus.publish(topic, 0x1, b"stale-a").unwrap();
        bus.publish(topic, ALIVE, b"kept").unwrap();
        bus.publish(topic, 0x2, b"stale-b").unwrap();
        bus.publish(topic, ALIVE, b"next").unwrap();
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(batch.len(), 1, "stale records do not consume batch budget");
        drop(batch);
        // The stale record after the batch did not displace the next live one.
        assert_eq!(bus.pending_records(), 1);
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(batch.iter().next().unwrap().1, b"next");
        drop(batch);
        assert_eq!(bus.snapshot().topics[0].stats.dropped_stale, 2);
        assert_eq!(bus.pending_records(), 0);
    }

    #[test]
    fn queue_of_only_stale_targets_empties_via_raw_pull() {
        let mut bus = SignalBus::new();
        let topic = bus.register("target/only-stale", "null").unwrap();
        let mut is_alive = |_: u64| false;
        bus.publish(topic, 0x1, b"gone-a").unwrap();
        bus.publish(topic, 0x2, b"gone-b").unwrap();
        assert_eq!(bus.pending_records(), 2);
        assert!(bus.pull_raw(&mut is_alive).unwrap().is_none());
        assert_eq!(bus.pending_records(), 0);
        let stats = bus.snapshot().topics[0].stats;
        assert_eq!(stats.dropped_stale, 2);
        assert_eq!(stats.delivered, 0);
        // The queue is reusable afterwards.
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"fresh")
            .unwrap();
        let mut is_alive = |_: u64| true;
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(batch.iter().next().unwrap().1, b"fresh");
    }

    #[test]
    fn publications_during_open_loan_are_staged_and_merged_in_order() {
        let mut bus = SignalBus::new();
        let topic = bus.register("cascade/topic", "null").unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"alpha")
            .unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"beta!")
            .unwrap();
        let mut is_alive = |_: u64| true;
        let raw = bus
            .pull_raw(&mut is_alive)
            .unwrap()
            .expect("loan available");
        let before_records = record_keys(bus.loan_records());
        let before_bytes = bus.loan_bytes().to_vec();
        let before_ptr = bus.loan_records().as_ptr();
        // Cascades published while the loan is open must not invalidate the
        // loaned view: same addresses, same contents.
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"gamma")
            .unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"delta!")
            .unwrap();
        assert_eq!(record_keys(bus.loan_records()), before_records);
        assert_eq!(bus.loan_bytes(), before_bytes.as_slice());
        assert_eq!(bus.loan_records().as_ptr(), before_ptr);
        // Staged publications are invisible to the open loan.
        assert_eq!(bus.loan_records().len(), 2);
        bus.release_raw(&raw).unwrap();
        // Merged behind the tail in FIFO order.
        let raw = bus
            .pull_raw(&mut is_alive)
            .unwrap()
            .expect("loan available");
        let staged: Vec<&[u8]> = bus
            .loan_records()
            .iter()
            .map(|record| {
                let bytes = bus.loan_bytes();
                let start = record.offset as usize;
                &bytes[start..start + record.len as usize]
            })
            .collect();
        assert_eq!(staged, [b"gamma".as_slice(), b"delta!".as_slice()]);
        bus.release_raw(&raw).unwrap();
        assert_eq!(bus.pending_records(), 0);
    }

    #[test]
    fn raii_batch_releases_on_drop() {
        let mut bus = SignalBus::new();
        let topic = bus.register("raii/topic", "null").unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"one").unwrap();
        {
            let mut is_alive = |_: u64| true;
            let batch = bus.pull(&mut is_alive).unwrap().unwrap();
            assert_eq!(batch.len(), 1);
            assert!(!batch.is_empty());
            // `bus` is exclusively borrowed until `batch` drops.
        }
        // Release happened on drop: a new pull opens cleanly.
        let mut is_alive = |_: u64| true;
        assert!(bus.pull(&mut is_alive).unwrap().is_none());
    }

    #[test]
    fn release_raw_validates_loan_identity() {
        let mut bus = SignalBus::new();
        let topic = bus.register("loan/identity", "null").unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"one").unwrap();
        // Releasing with no loan open is a corrupt call.
        assert_eq!(
            bus.release_raw(&SignalBatchRaw::default()),
            Err(SignalError::InvalidBatch)
        );
        let mut is_alive = |_: u64| true;
        let raw = bus
            .pull_raw(&mut is_alive)
            .unwrap()
            .expect("loan available");
        bus.release_raw(&raw).unwrap();
        // The same raw is stale after release.
        assert_eq!(bus.release_raw(&raw), Err(SignalError::InvalidBatch));
    }

    #[test]
    fn empty_payload_batch_hands_out_non_null_pointers() {
        let mut bus = SignalBus::new();
        let topic = bus.register("loan/empty", "null").unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"").unwrap();
        let mut is_alive = |_: u64| true;
        let raw = bus
            .pull_raw(&mut is_alive)
            .unwrap()
            .expect("loan available");
        assert_eq!(raw.record_count, 1);
        assert_eq!(raw.byte_len, 0);
        assert!(!raw.records.is_null());
        assert!(
            !raw.bytes.is_null(),
            "SDK batch validation rejects null bytes"
        );
        bus.release_raw(&raw).unwrap();
    }

    #[test]
    fn queue_caps_reject_with_queue_full_then_recycle() {
        let mut bus = SignalBus::with(limits_with(|limits| {
            limits.queue_max_records = 3;
            limits.queue_max_bytes = 64;
            limits.event_max_bytes = 16;
        }));
        let topic = bus.register("cap/records", "null").unwrap();
        for seed in 1..=3u8 {
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(seed, 16))
                .unwrap();
        }
        let snapshot = bus.snapshot();
        assert_eq!(snapshot.queued_records, 3);
        assert_eq!(snapshot.queued_bytes, 48);
        assert_eq!(
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(9, 16)),
            Err(SignalError::QueueFull)
        );
        // Byte cap is exact: 64 bytes queued leaves no room for one more.
        let mut bus = SignalBus::with(limits_with(|limits| {
            limits.queue_max_records = 5;
            limits.queue_max_bytes = 64;
            limits.event_max_bytes = 16;
        }));
        let topic = bus.register("cap/bytes", "null").unwrap();
        for seed in 1..=4u8 {
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(seed, 16))
                .unwrap();
        }
        assert_eq!(
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(9, 16)),
            Err(SignalError::QueueFull)
        );
        assert_eq!(bus.pending_bytes(), 64);
        // Delivery recycles the queue; payloads survive arena compaction.
        let mut rounds = 0;
        let mut is_alive = |_: u64| true;
        while let Some(batch) = bus.pull(&mut is_alive).unwrap() {
            for (record, bytes) in batch.iter() {
                assert_eq!(bytes, &[record.sequence as u8; 16][..]);
            }
            rounds += 1;
        }
        assert!(rounds >= 1);
        assert!(!bus.has_pending());
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(5, 16))
            .unwrap();
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(batch.iter().next().unwrap().1, &[5u8; 16][..]);
        drop(batch);
        assert!(!bus.has_pending());
        let stats = bus.snapshot().topics[0].stats;
        assert_eq!(stats.rejected_full, 1);
        assert_eq!(stats.published, 5);
        assert_eq!(stats.delivered, 5);
    }

    #[test]
    fn oversized_payload_is_rejected() {
        let mut bus = SignalBus::new();
        let topic = bus.register("cap/payload", "null").unwrap();
        assert_eq!(
            bus.publish(
                topic,
                SIGNAL_TARGET_BROADCAST,
                &payload(1, MAX_SIGNAL_PAYLOAD_BYTES + 1)
            ),
            Err(SignalError::PayloadTooLarge)
        );
        assert_eq!(bus.pending_records(), 0);
        // Empty payloads are legal signals.
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"").unwrap();
        let mut is_alive = |_: u64| true;
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(batch.iter().next().unwrap().1, b"");
    }

    #[test]
    fn set_drain_is_idempotent_and_conflicts_on_change() {
        let mut bus = SignalBus::new();
        assert_eq!(bus.set_drain(noop_drain), Ok(()));
        assert_eq!(bus.set_drain(noop_drain), Ok(()));
        assert!(std::ptr::fn_addr_eq(
            bus.registered_drain().unwrap(),
            noop_drain as SignalDrainFn
        ));
        assert_eq!(bus.set_drain(other_drain), Err(SignalError::DrainConflict));
        assert!(std::ptr::fn_addr_eq(
            bus.registered_drain().unwrap(),
            noop_drain as SignalDrainFn
        ));
        assert!(bus.snapshot().drain_installed);
    }

    #[test]
    fn phase_budget_bounds_one_tick_and_preserves_tail() {
        let mut bus = SignalBus::with(limits_with(|limits| {
            limits.batch_max_records = 2;
            limits.phase_max_records = 4;
        }));
        let topic = bus.register("phase/budget", "null").unwrap();
        for seed in 1..=6u8 {
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(seed, 8))
                .unwrap();
        }
        // One drain window: the SDK drains until the bus reports nothing.
        bus.phase_begin();
        let mut delivered = Vec::new();
        let mut is_alive = |_: u64| true;
        while let Some(batch) = bus.pull(&mut is_alive).unwrap() {
            delivered.extend(batch.iter().map(|(record, _)| record.sequence));
        }
        bus.phase_end();
        // Two batches (4 records) fit the phase budget; two stay queued.
        assert_eq!(delivered, [1, 2, 3, 4]);
        assert_eq!(bus.pending_records(), 2);
        assert!(bus.has_pending());
        assert_eq!(bus.snapshot().phases_run, 1);
        assert_eq!(bus.snapshot().loans_leased, 2);
        // Next tick continues the FIFO where the previous one stopped.
        bus.phase_begin();
        let mut delivered = Vec::new();
        let mut is_alive = |_: u64| true;
        while let Some(batch) = bus.pull(&mut is_alive).unwrap() {
            delivered.extend(batch.iter().map(|(record, _)| record.sequence));
        }
        bus.phase_end();
        assert_eq!(delivered, [5, 6]);
        assert!(!bus.has_pending());
    }

    #[test]
    fn phase_byte_budget_preserves_tail() {
        let mut bus = SignalBus::with(limits_with(|limits| {
            limits.phase_max_bytes = 20;
            limits.phase_max_records = 16;
        }));
        let topic = bus.register("phase/bytes", "null").unwrap();
        for seed in 1..=3u8 {
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload(seed, 10))
                .unwrap();
        }
        bus.phase_begin();
        let mut delivered = 0usize;
        let mut is_alive = |_: u64| true;
        while let Some(batch) = bus.pull(&mut is_alive).unwrap() {
            delivered += batch.len();
        }
        bus.phase_end();
        assert_eq!(
            delivered, 2,
            "20 payload bytes exhaust the phase byte budget"
        );
        assert_eq!(bus.pending_records(), 1);
    }

    #[test]
    fn phase_terminates_against_perpetual_cascade() {
        let mut bus = SignalBus::with(limits_with(|limits| limits.phase_max_records = 4));
        let topic = bus.register("phase/cascade", "null").unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"seed")
            .unwrap();
        bus.phase_begin();
        let mut delivered = Vec::new();
        let mut is_alive = |_: u64| true;
        loop {
            let Some(batch) = bus.pull(&mut is_alive).unwrap() else {
                break;
            };
            let sequences: Vec<u64> = batch.iter().map(|(record, _)| record.sequence).collect();
            drop(batch);
            // Every delivered event spawns an immediate successor.
            for sequence in &sequences {
                bus.publish(topic, SIGNAL_TARGET_BROADCAST, &sequence.to_le_bytes())
                    .unwrap();
            }
            delivered.extend(sequences);
        }
        bus.phase_end();
        // The phase budget, not the cascade, stops the loop: four events
        // delivered, the newest successor stays queued for the next tick.
        assert_eq!(delivered, [1, 2, 3, 4]);
        assert_eq!(bus.pending_records(), 1);
        assert_eq!(bus.snapshot().next_sequence, 6);
    }

    #[test]
    fn phase_end_force_releases_leftover_loan() {
        let mut bus = SignalBus::new();
        let topic = bus.register("phase/force", "null").unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"first")
            .unwrap();
        bus.phase_begin();
        let mut is_alive = |_: u64| true;
        bus.pull_raw(&mut is_alive)
            .unwrap()
            .expect("loan available");
        // The consumer never releases; a cascade is staged meanwhile.
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"second")
            .unwrap();
        bus.phase_end();
        // The force-release committed the loan and merged the staged event.
        assert_eq!(bus.snapshot().topics[0].stats.delivered, 1);
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(batch.iter().next().unwrap().1, b"second");
        drop(batch);
        // Closing a phase with nothing open is a no-op.
        bus.phase_end();
        assert!(!bus.has_pending());
    }

    #[test]
    fn phase_without_drain_leaves_events_queued() {
        let mut bus = SignalBus::new();
        let topic = bus.register("phase/no-drain", "null").unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"waiting")
            .unwrap();
        // The host skips notifying when no drain is registered; the window
        // still opens and closes without touching the queue.
        bus.phase_begin();
        bus.phase_end();
        assert_eq!(bus.pending_records(), 1);
        assert!(!bus.snapshot().drain_installed);
        let mut is_alive = |_: u64| true;
        let batch = bus.pull(&mut is_alive).unwrap().unwrap();
        assert_eq!(batch.iter().next().unwrap().1, b"waiting");
    }

    #[test]
    #[should_panic(expected = "no open loan")]
    fn loan_view_without_open_loan_panics() {
        let bus = SignalBus::new();
        let _ = bus.loan_records();
    }

    #[test]
    fn reset_dll_starts_fresh() {
        let strings = Arc::new(StringPool::default());
        let mut bus = SignalBus::with_strings(Arc::clone(&strings));
        bus.register("dll/other", "null").unwrap();
        let topic = bus.register("dll/topic", "{\"v\":1}").unwrap();
        let name_id = strings.find("dll/topic").unwrap();
        let old_snapshot = bus.snapshot();
        bus.set_drain(noop_drain).unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"event")
            .unwrap();
        bus.reset_dll();
        assert!(bus.registered_drain().is_none());
        assert!(!bus.has_pending());
        assert_eq!(bus.pending_records(), 0);
        let snapshot = bus.snapshot();
        assert!(snapshot.topics.is_empty());
        assert_eq!(snapshot.next_sequence, 1);
        assert_eq!(snapshot.loans_leased, 0);
        assert_eq!(snapshot.phases_run, 0);
        assert!(!snapshot.drain_installed);
        // New DLL metadata and topic ids do not depend on the surviving pool.
        assert_eq!(strings.find("dll/topic"), Some(name_id));
        assert_eq!(bus.register("dll/topic", "{\"v\":2}").unwrap(), 1);
        assert_eq!(
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"stale-id"),
            Err(SignalError::UnknownTopic)
        );
        assert!(Arc::ptr_eq(
            &old_snapshot.topics[1].def.name,
            &bus.snapshot().topics[0].def.name
        ));
    }

    #[test]
    fn reset_map_keeps_registry_and_drain_drops_events() {
        let mut bus = SignalBus::new();
        let topic = bus.register("map/topic", "null").unwrap();
        bus.set_drain(noop_drain).unwrap();
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"stale-event")
            .unwrap();
        bus.reset_map();
        assert!(std::ptr::fn_addr_eq(
            bus.registered_drain().unwrap(),
            noop_drain as SignalDrainFn
        ));
        assert!(!bus.has_pending());
        assert_eq!(bus.register("map/topic", " null ").unwrap(), topic);
        assert_eq!(
            bus.register("map/topic", "{}"),
            Err(SignalError::TopicConflict)
        );
        let stats = bus.snapshot().topics[0].stats;
        assert_eq!(stats.queued_records, 0, "nothing remains queued");
        assert_eq!(stats.published, 1, "cumulative counters survive");
        assert_eq!(
            bus.snapshot().next_sequence,
            2,
            "sequence is global across maps"
        );
        // The topic still accepts new events with the same id.
        bus.publish(topic, SIGNAL_TARGET_BROADCAST, b"fresh")
            .unwrap();
        assert_eq!(bus.pending_records(), 1);
    }

    #[test]
    #[ignore = "microbenchmark: cargo test -p deerpunk-engine-host signal_bus -- --ignored --nocapture"]
    fn microbench_wave_delivery() {
        const EVENTS: usize = 100_000;
        const PAYLOAD_LEN: usize = 64;
        let mut bus = SignalBus::with(limits_with(|limits| {
            limits.queue_max_records = EVENTS;
            limits.queue_max_bytes = 8 << 20;
            limits.batch_max_records = 1024;
            limits.phase_max_records = usize::MAX;
            limits.phase_max_bytes = usize::MAX;
        }));
        let topic = bus.register("bench/topic", "null").unwrap();
        let payload = [7u8; PAYLOAD_LEN];
        let publish_start = Instant::now();
        for _ in 0..EVENTS {
            bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload)
                .unwrap();
        }
        let publish_elapsed = publish_start.elapsed();
        let mut delivered = 0usize;
        let mut last_sequence = 0u64;
        let mut is_alive = |_: u64| true;
        let drain_start = Instant::now();
        while let Some(batch) = bus.pull(&mut is_alive).unwrap() {
            for (record, bytes) in batch.iter() {
                assert_eq!(bytes.len(), PAYLOAD_LEN);
                assert!(record.sequence > last_sequence, "FIFO order violated");
                last_sequence = record.sequence;
                delivered += 1;
            }
        }
        let drain_elapsed = drain_start.elapsed();
        assert_eq!(delivered, EVENTS);
        assert!(!bus.has_pending());
        println!(
            "signal_bus full-drain: publish {:.1} ns/event, drain {:.1} ns/event",
            publish_elapsed.as_nanos() as f64 / EVENTS as f64,
            drain_elapsed.as_nanos() as f64 / delivered as f64,
        );

        // Tick-shaped workload: ~1000 events published per tick with a
        // phase budget that delivers 900 of them, so every release ends on
        // live data and a FIFO tail carries over. With the read head, a
        // release copies no live payload; only the amortized recycling
        // point memmoves the live region, and only when the retired prefix
        // dominates the arena.
        const TICKS: usize = 50;
        const PER_TICK: usize = 1000;
        const DELIVERED_PER_TICK: usize = 900;
        let mut bus = SignalBus::with(limits_with(|limits| {
            limits.queue_max_records = TICKS * PER_TICK;
            limits.queue_max_bytes = TICKS * PER_TICK * PAYLOAD_LEN;
            limits.batch_max_records = 256;
            limits.phase_max_records = DELIVERED_PER_TICK;
        }));
        let topic = bus.register("bench/ticks", "null").unwrap();
        let payload = [11u8; PAYLOAD_LEN];
        let mut total_delivered = 0usize;
        let mut last_sequence = 0u64;
        let mut is_alive = |_: u64| true;
        let tick_start = Instant::now();
        for _tick in 0..TICKS {
            for _ in 0..PER_TICK {
                bus.publish(topic, SIGNAL_TARGET_BROADCAST, &payload)
                    .unwrap();
            }
            bus.phase_begin();
            while let Some(batch) = bus.pull(&mut is_alive).unwrap() {
                for (record, bytes) in batch.iter() {
                    assert_eq!(bytes.len(), PAYLOAD_LEN);
                    assert!(record.sequence > last_sequence, "FIFO order violated");
                    last_sequence = record.sequence;
                    total_delivered += 1;
                }
            }
            bus.phase_end();
        }
        let tick_elapsed = tick_start.elapsed();
        assert_eq!(total_delivered, TICKS * DELIVERED_PER_TICK);
        assert_eq!(
            bus.pending_records(),
            TICKS * (PER_TICK - DELIVERED_PER_TICK)
        );
        println!(
            "signal_bus {}-event ticks (tail retained): {:.1} ns/event publish+drain",
            PER_TICK,
            tick_elapsed.as_nanos() as f64 / (TICKS * PER_TICK) as f64,
        );
    }

    extern "C" fn noop_drain() {}

    extern "C" fn other_drain() {}
}
