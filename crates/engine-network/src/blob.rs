//! Generic bidirectional reliable bounded chunked blob transport.
//!
//! Reliability and ordering come from the underlying channel (renet
//! `ReliableOrdered` on UDP; loopback uses the same packets in memory). This
//! module adds what that layer does not provide:
//!
//! - chunking of payloads up to [`MAX_BLOB_BYTES`] into MTU-safe packets,
//! - per-peer token-bucket pacing (rate + small burst) so blob traffic can
//!   never starve snapshots or voice — callers flush blobs only after those
//!   paths in the tick, and pacing is wall-clock based, independent of fps,
//! - bounds-checked reassembly per source (no unordered fragment loss:
//!   any-order chunk indices are kept and assembled at completion),
//! - bounded completed-blob queues so a game that stops popping cannot grow
//!   memory without limit.
//!
//! Wire layout (after the SVC/CLC discriminant byte):
//! `[u64 LE id][u32 LE chunk_index][u32 LE chunk_total][u32 LE total_len]
//! [chunk bytes]`.

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::time::{Duration, Instant};

/// Hard cap on one blob (engine-wide transport bound).
pub const MAX_BLOB_BYTES: usize = 262144;
/// Wire chunk payload cap; plus the 20-byte header this fits MTU-safe packets.
pub const MAX_CHUNK_BYTES: usize = 1200;
/// Header after the discriminant byte.
pub const BLOB_CHUNK_HEADER_LEN: usize = 20;
/// Max blobs queued for sending per peer at once (senders reject beyond this).
pub const MAX_BLOBS_IN_FLIGHT: usize = 4;
/// Max blobs reassembling per source at once (new blobs beyond this are rejected).
pub const MAX_ACTIVE_ASSEMBLIES: usize = 4;
/// Aggregate cap on completed-but-unpopped blobs per direction, in bytes.
pub const MAX_READY_QUEUE_BYTES: usize = 1024 * 1024;
/// Sustained per-peer send rate (wall-clock, fps independent).
pub const BLOB_RATE_BYTES_PER_SEC: f64 = 128.0 * 1024.0;
/// Max burst emitted between paced drains (also caps renet queue growth).
pub const BLOB_BURST_BYTES: usize = 8 * 1024;
/// Partial assemblies older than this are dropped on the next feed.
const ASSEMBLY_STALE: Duration = Duration::from_secs(30);

/// Chunk count for a blob length.
fn chunk_total_for(total_len: usize) -> u32 {
    ((total_len + MAX_CHUNK_BYTES - 1) / MAX_CHUNK_BYTES) as u32
}

/// Payload length of chunk `index` for a blob of `total_len`.
fn chunk_payload_len(total_len: usize, index: u32) -> usize {
    let start = index as usize * MAX_CHUNK_BYTES;
    (total_len - start).min(MAX_CHUNK_BYTES)
}

/// Encode one chunk packet. `cmd` is the SVC or CLC discriminant byte.
pub fn encode_blob_chunk_packet(
    cmd: u8,
    id: u64,
    chunk_index: u32,
    chunk_total: u32,
    total_len: u32,
    payload: &[u8],
) -> Option<Vec<u8>> {
    if payload.is_empty() || payload.len() > MAX_CHUNK_BYTES || id == 0 {
        return None;
    }
    let mut pkt = Vec::with_capacity(1 + BLOB_CHUNK_HEADER_LEN + payload.len());
    pkt.push(cmd);
    pkt.extend_from_slice(&id.to_le_bytes());
    pkt.extend_from_slice(&chunk_index.to_le_bytes());
    pkt.extend_from_slice(&chunk_total.to_le_bytes());
    pkt.extend_from_slice(&total_len.to_le_bytes());
    pkt.extend_from_slice(payload);
    Some(pkt)
}

/// Decode the body after the discriminant byte into
/// `(id, chunk_index, chunk_total, total_len, payload)`.
pub fn decode_blob_chunk_body(body: &[u8]) -> Option<(u64, u32, u32, u32, &[u8])> {
    if body.len() < BLOB_CHUNK_HEADER_LEN {
        return None;
    }
    let id = u64::from_le_bytes(body[0..8].try_into().ok()?);
    let index = u32::from_le_bytes(body[8..12].try_into().ok()?);
    let total = u32::from_le_bytes(body[12..16].try_into().ok()?);
    let total_len = u32::from_le_bytes(body[16..20].try_into().ok()?);
    let payload = &body[20..];
    if id == 0 || payload.is_empty() || payload.len() > MAX_CHUNK_BYTES {
        return None;
    }
    Some((id, index, total, total_len, payload))
}

/// Wall-clock token bucket (bytes). Fps independent: tokens accumulate with
/// elapsed time up to the burst capacity.
pub struct ByteBudget {
    rate_per_sec: f64,
    capacity: usize,
    tokens: f64,
    last: Instant,
}

impl ByteBudget {
    pub fn new(rate_bytes_per_sec: f64, burst_bytes: usize) -> Self {
        Self {
            rate_per_sec: rate_bytes_per_sec,
            capacity: burst_bytes,
            tokens: burst_bytes as f64,
            last: Instant::now(),
        }
    }

    fn refill(&mut self, now: Instant) {
        let dt = now.saturating_duration_since(self.last).as_secs_f64();
        self.last = now;
        self.tokens = (self.tokens + dt * self.rate_per_sec).min(self.capacity as f64);
    }

    /// Take `want` tokens if available; otherwise keep them and return `false`.
    pub fn try_take(&mut self, now: Instant, want: usize) -> bool {
        if want > self.capacity {
            return false;
        }
        self.refill(now);
        if self.tokens >= want as f64 {
            self.tokens -= want as f64;
            true
        } else {
            false
        }
    }
}

/// One blob queued for sending: full payload plus a cursor. Chunk packets are
/// allocated only while draining, never at idle.
struct OutBlob {
    id: u64,
    cmd: u8,
    data: Vec<u8>,
    offset: usize,
}

/// Per-peer paced send queue. Call [`BlobSender::take_packets`] once per tick
/// AFTER snapshot/voice emission; the token bucket caps how much goes out.
pub struct BlobSender {
    queue: VecDeque<OutBlob>,
    budget: ByteBudget,
}

impl BlobSender {
    pub fn new() -> Self {
        Self {
            queue: VecDeque::new(),
            budget: ByteBudget::new(BLOB_RATE_BYTES_PER_SEC, BLOB_BURST_BYTES),
        }
    }

    /// Queue `data` as blob `id` (`cmd` = SVC/CLC discriminant used on the
    /// wire). Rejects empty or oversized payloads, `id == 0`, an id already
    /// queued, and a full queue.
    pub fn enqueue(&mut self, cmd: u8, id: u64, data: &[u8]) -> bool {
        if id == 0 || data.is_empty() || data.len() > MAX_BLOB_BYTES {
            return false;
        }
        if self.queue.iter().any(|b| b.id == id) || self.queue.len() >= MAX_BLOBS_IN_FLIGHT {
            return false;
        }
        self.queue.push_back(OutBlob {
            id,
            cmd,
            data: data.to_vec(),
            offset: 0,
        });
        true
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    /// Drop all queued blobs (disconnect / map change).
    pub fn cancel_all(&mut self) {
        self.queue.clear();
    }

    /// Drain at most one budget of chunk packets, oldest blob first, chunks
    /// in order within a blob. Ordered channel + in-order emission = no
    /// unordered fragment loss on the happy path; the assembler tolerates
    /// reordering regardless.
    pub fn take_packets(&mut self, now: Instant) -> Vec<Vec<u8>> {
        let mut out = Vec::new();
        while let Some(blob) = self.queue.front() {
            let total = blob.data.len();
            let chunk_total = chunk_total_for(total);
            let index = (blob.offset / MAX_CHUNK_BYTES) as u32;
            let chunk_len = chunk_payload_len(total, index);
            if !self.budget.try_take(now, chunk_len) {
                break;
            }
            let blob = self.queue.front_mut().expect("front checked above");
            let payload = &blob.data[blob.offset..blob.offset + chunk_len];
            if let Some(pkt) = encode_blob_chunk_packet(
                blob.cmd,
                blob.id,
                index,
                chunk_total,
                total as u32,
                payload,
            ) {
                out.push(pkt);
            }
            blob.offset += chunk_len;
            if blob.offset >= total {
                self.queue.pop_front();
            }
        }
        out
    }
}

impl Default for BlobSender {
    fn default() -> Self {
        Self::new()
    }
}

/// Outcome of feeding one chunk into [`BlobAssembler::feed`].
#[derive(Debug, PartialEq)]
pub enum BlobFeed {
    /// Chunk accepted, blob incomplete (or a duplicate chunk was ignored).
    Accepted,
    /// All chunks present; the assembled blob.
    Completed(Vec<u8>),
}

/// One reassembling blob: header values plus received chunks by index.
struct Partial {
    total_len: u32,
    chunk_total: u32,
    pieces: BTreeMap<u32, Vec<u8>>,
    received_bytes: usize,
    last_feed: Instant,
}

/// Bounds-checked per-source reassembly. Chunks may arrive in any order;
/// duplicates are ignored. Header mismatches for an id in progress and
/// blobs beyond [`MAX_ACTIVE_ASSEMBLIES`] are rejected.
pub struct BlobAssembler {
    active: HashMap<u64, Partial>,
}

impl BlobAssembler {
    pub fn new() -> Self {
        Self {
            active: HashMap::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.active.is_empty()
    }

    /// Drop all partial blobs (disconnect / map change).
    pub fn cancel_all(&mut self) {
        self.active.clear();
    }

    fn purge_stale(&mut self, now: Instant) {
        self.active
            .retain(|_, p| now.duration_since(p.last_feed) < ASSEMBLY_STALE);
    }

    /// Feed one decoded chunk. Returns `None` on rejection (bad header,
    /// oversized blob, inconsistent header for an id in progress, or too
    /// many active assemblies); `Some(BlobFeed::Completed)` once every
    /// chunk of the blob is present.
    pub fn feed(
        &mut self,
        now: Instant,
        id: u64,
        chunk_index: u32,
        chunk_total: u32,
        total_len: u32,
        payload: &[u8],
    ) -> Option<BlobFeed> {
        if id == 0
            || total_len == 0
            || total_len as usize > MAX_BLOB_BYTES
            || chunk_total != chunk_total_for(total_len as usize)
            || chunk_index >= chunk_total
            || payload.len() != chunk_payload_len(total_len as usize, chunk_index)
        {
            return None;
        }
        self.purge_stale(now);
        match self.active.get_mut(&id) {
            Some(p) => {
                if p.total_len != total_len || p.chunk_total != chunk_total {
                    return None;
                }
            }
            None => {
                if self.active.len() >= MAX_ACTIVE_ASSEMBLIES {
                    return None;
                }
                self.active.insert(
                    id,
                    Partial {
                        total_len,
                        chunk_total,
                        pieces: BTreeMap::new(),
                        received_bytes: 0,
                        last_feed: now,
                    },
                );
            }
        }
        let p = self.active.get_mut(&id).expect("entry exists");
        p.last_feed = now;
        if let Some(slot) = p.pieces.get_mut(&chunk_index) {
            // Duplicate chunk on a reliable channel: already counted, ignore.
            let _ = slot;
            return Some(BlobFeed::Accepted);
        }
        p.pieces.insert(chunk_index, payload.to_vec());
        p.received_bytes += payload.len();
        if p.pieces.len() == p.chunk_total as usize {
            let p = self.active.remove(&id).expect("entry exists");
            debug_assert_eq!(p.received_bytes, p.total_len as usize);
            let mut blob = Vec::with_capacity(p.total_len as usize);
            for piece in p.pieces.values() {
                blob.extend_from_slice(piece);
            }
            Some(BlobFeed::Completed(blob))
        } else {
            Some(BlobFeed::Accepted)
        }
    }
}

impl Default for BlobAssembler {
    fn default() -> Self {
        Self::new()
    }
}

/// Bounded queue of completed blobs awaiting the game: `(sender slot, id,
/// bytes)`. Oldest dropped (whole blob, never truncated) when the aggregate
/// byte cap would be exceeded.
#[derive(Default)]
pub struct BlobReadyQueue {
    items: VecDeque<(u32, u64, Vec<u8>)>,
    bytes: usize,
    dropped: u64,
}

impl BlobReadyQueue {
    pub fn push(&mut self, slot: u32, id: u64, blob: Vec<u8>) {
        // One blob can exceed the whole cap only if MAX_READY_QUEUE_BYTES is
        // configured below MAX_BLOB_BYTES; admit it alone so nothing truncates.
        while self.bytes + blob.len() > MAX_READY_QUEUE_BYTES && !self.items.is_empty() {
            if let Some((_, _, old)) = self.items.pop_front() {
                self.bytes -= old.len();
                self.dropped += 1;
            }
        }
        self.bytes += blob.len();
        self.items.push_back((slot, id, blob));
    }

    pub fn pop(&mut self) -> Option<(u32, u64, Vec<u8>)> {
        let item = self.items.pop_front()?;
        self.bytes -= item.2.len();
        Some(item)
    }

    /// Peek the oldest entry without popping (for out-param FFI take).
    pub fn items_front(&self) -> Option<(u32, u64, &[u8])> {
        self.items
            .front()
            .map(|(slot, id, b)| (*slot, *id, b.as_slice()))
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Drop all entries owned by `slot` (disconnect of one player).
    pub fn retain(&mut self, mut keep: impl FnMut(u32) -> bool) {
        self.items.retain(|(slot, _, blob)| {
            if keep(*slot) {
                true
            } else {
                self.bytes -= blob.len();
                false
            }
        });
    }

    pub fn clear(&mut self) {
        self.items.clear();
        self.bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feed_packet(asm: &mut BlobAssembler, now: Instant, pkt: &[u8]) -> Option<BlobFeed> {
        let (id, index, total, total_len, payload) = decode_blob_chunk_body(&pkt[1..])?;
        asm.feed(now, id, index, total, total_len, payload)
    }

    #[test]
    fn codec_roundtrip_and_bounds() {
        let pkt = encode_blob_chunk_packet(16, 7, 0, 2, 10, &[1u8; 10]).unwrap();
        assert_eq!(pkt[0], 16);
        let (id, index, total, total_len, payload) = decode_blob_chunk_body(&pkt[1..]).unwrap();
        assert_eq!(
            (id, index, total, total_len, payload),
            (7, 0, 2, 10, &[1u8; 10][..])
        );
        assert!(decode_blob_chunk_body(&[0u8; 5]).is_none());
        assert!(encode_blob_chunk_packet(16, 0, 0, 1, 5, &[1; 5]).is_none());
        assert!(encode_blob_chunk_packet(16, 1, 0, 1, 5, &[1; MAX_CHUNK_BYTES + 1]).is_none());
    }

    #[test]
    fn sender_paces_and_reassembles() {
        // Larger than the 8 KiB burst so pacing must split the drain.
        let data: Vec<u8> = (0..MAX_CHUNK_BYTES * 12 + 100)
            .map(|i| (i % 251) as u8)
            .collect();
        let mut sender = BlobSender::new();
        assert!(sender.enqueue(SVC_DUMMY, 42, &data));
        assert!(!sender.enqueue(SVC_DUMMY, 42, &data)); // duplicate id
        assert!(!sender.enqueue(SVC_DUMMY, 0, &data)); // zero id

        let t0 = Instant::now();
        let mut pkts = sender.take_packets(t0);
        // Burst window: full 8 KiB burst emitted, remainder waits for tokens.
        let burst_emitted: usize = pkts.iter().map(|p| p.len() - 21).sum();
        assert!(burst_emitted <= BLOB_BURST_BYTES);
        assert!(burst_emitted >= MAX_CHUNK_BYTES);
        assert!(!sender.is_empty());

        // Far-future clock refills the bucket; drain the rest.
        let t1 = t0 + std::time::Duration::from_secs(10);
        pkts.extend(sender.take_packets(t1));
        assert!(sender.is_empty());

        let mut asm = BlobAssembler::new();
        let now = Instant::now();
        let mut result = None;
        for (i, pkt) in pkts.iter().enumerate() {
            // Feed in REVERSE order for the second half to prove any-order assembly.
            let feed_pkt = if i < pkts.len() / 2 {
                pkt.clone()
            } else {
                pkts[pkts.len() - 1 - (i - pkts.len() / 2)].clone()
            };
            if let Some(BlobFeed::Completed(blob)) = feed_packet(&mut asm, now, &feed_pkt) {
                result = Some(blob);
            }
        }
        assert_eq!(result.expect("blob completed"), data);
    }

    #[test]
    fn assembler_rejects_bad_and_inconsistent() {
        let mut asm = BlobAssembler::new();
        let now = Instant::now();
        // Oversized blob.
        assert_eq!(
            asm.feed(
                now,
                5,
                0,
                999_999,
                (MAX_BLOB_BYTES + 1) as u32,
                &[1u8; MAX_CHUNK_BYTES]
            ),
            None
        );
        // Two-chunk blob: 1200 + 100 bytes.
        let good = encode_blob_chunk_packet(SVC_DUMMY, 9, 0, 2, 1300, &[0u8; 1200]).unwrap();
        assert_eq!(feed_packet(&mut asm, now, &good), Some(BlobFeed::Accepted));
        let bad = encode_blob_chunk_packet(SVC_DUMMY, 9, 1, 3, 30, &[0u8; 10]).unwrap();
        assert_eq!(feed_packet(&mut asm, now, &bad), None);
        // Duplicate chunk ignored.
        assert_eq!(feed_packet(&mut asm, now, &good), Some(BlobFeed::Accepted));
        // Finish it: second chunk with a different total_len is rejected,
        // correct one completes.
        let wrong = encode_blob_chunk_packet(SVC_DUMMY, 9, 1, 2, 25, &[7u8; 5]).unwrap();
        assert_eq!(feed_packet(&mut asm, now, &wrong), None);
        let ok = encode_blob_chunk_packet(SVC_DUMMY, 9, 1, 2, 1300, &[7u8; 100]).unwrap();
        let completed = feed_packet(&mut asm, now, &ok);
        assert!(matches!(completed, Some(BlobFeed::Completed(b)) if b.len() == 1300));
        assert!(asm.is_empty());
    }

    #[test]
    fn assembler_caps_active_blobs() {
        let mut asm = BlobAssembler::new();
        let now = Instant::now();
        for id in 1..=MAX_ACTIVE_ASSEMBLIES as u64 {
            let pkt = encode_blob_chunk_packet(SVC_DUMMY, id, 0, 2, 1300, &[0u8; 1200]).unwrap();
            assert_eq!(feed_packet(&mut asm, now, &pkt), Some(BlobFeed::Accepted));
        }
        let overflow = encode_blob_chunk_packet(SVC_DUMMY, 99, 0, 2, 1300, &[0u8; 1200]).unwrap();
        assert_eq!(feed_packet(&mut asm, now, &overflow), None);
    }

    #[test]
    fn ready_queue_drops_oldest_never_truncates() {
        let mut q = BlobReadyQueue::default();
        let blob = vec![0u8; 600 * 1024];
        q.push(0, 1, blob.clone());
        q.push(0, 2, blob.clone());
        q.push(0, 3, blob);
        // Aggregate cap ~1 MiB: pushing a third 600 KiB blob drops the two
        // oldest whole blobs (never truncates).
        let (_, id, only) = q.pop().unwrap();
        assert_eq!((id, only.len()), (3, 600 * 1024));
        assert!(q.pop().is_none());
        assert_eq!(q.dropped, 2);
    }
}

/// Any SVC/CLC byte; codec/assembler logic does not inspect it.
#[cfg(test)]
const SVC_DUMMY: u8 = 16;
