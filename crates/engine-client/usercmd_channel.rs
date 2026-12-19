//! Outbound UserCmd ring + server ack (Xash `outgoing_sequence` / `incoming_acknowledged`).

use deerpunk_engine_common::network::protocol::CLC;
use deerpunk_engine_common::network::{
    UserCmd, UserCmdAckRpc, USERCMD_RING_MASK, USERCMD_RING_SIZE, USERCMD_SIZE,
};

#[derive(Clone, Copy, Debug)]
pub struct StoredUserCmd {
    pub cmd: UserCmd,
    /// Time of the last actual send; `-1.0` marks queued-but-never-sent.
    pub sent_time: f32,
}

#[derive(Debug)]
pub struct UsercmdChannel {
    /// Next sequence number to assign on send.
    pub outgoing_sequence: u32,
    /// Last `UserCmd::sequence` the server said it processed.
    pub incoming_acknowledged: u32,
    /// Authoritative feet paired with the last timed ack (`UserCmdAckRpc.position`).
    pub ack_position: Option<[f32; 3]>,
    commands: [StoredUserCmd; USERCMD_RING_MASK + 1],
    /// Next contiguous send window during an ACK stall. Zero restarts at
    /// the oldest unacknowledged command; no sequence is retired by a send.
    next_window: u32,
    /// Opaque game payload of the last accepted ack, kept inline so empty
    /// payloads never allocate. `ack_payload_len == 0` means none stored.
    ack_payload: [u8; UserCmdAckRpc::MAX_GAME_PAYLOAD],
    ack_payload_len: usize,
    ack_payload_sequence: u32,
}

impl Default for UsercmdChannel {
    fn default() -> Self {
        Self {
            outgoing_sequence: 1,
            incoming_acknowledged: 0,
            ack_position: None,
            next_window: 0,
            commands: [StoredUserCmd {
                cmd: UserCmd::default(),
                sent_time: 0.0,
            }; USERCMD_RING_MASK + 1],
            ack_payload: [0; UserCmdAckRpc::MAX_GAME_PAYLOAD],
            ack_payload_len: 0,
            ack_payload_sequence: 0,
        }
    }
}

impl UsercmdChannel {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn note_sent(&mut self, cmd: UserCmd, sent_time: f32) -> UserCmd {
        let seq = self.outgoing_sequence;
        let mut cmd = cmd;
        cmd.sequence = seq;
        let slot = (seq as usize) & USERCMD_RING_MASK;
        self.commands[slot] = StoredUserCmd { cmd, sent_time };
        self.outgoing_sequence = seq + 1;
        cmd
    }

    /// Unacked commands occupying ring slots.
    fn unacked_count(&self) -> usize {
        let span = self
            .outgoing_sequence
            .wrapping_sub(self.incoming_acknowledged)
            .saturating_sub(1);
        (span as usize).min(USERCMD_RING_SIZE)
    }

    /// Wire mode of this connection from the last assigned cmd: `Some(timed)`,
    /// or `None` before the first cmd ever. The server rejects mixed batches,
    /// so the caller refuses the other mode for the whole connection lifetime.
    pub fn mode(&self) -> Option<bool> {
        if self.outgoing_sequence > 1 {
            let slot = ((self.outgoing_sequence - 1) as usize) & USERCMD_RING_MASK;
            Some(self.commands[slot].cmd.is_timed())
        } else {
            None
        }
    }

    /// Sequence a timed cmd into the native ring immediately (before the
    /// `cl_cmdrate` throttle), marked not-yet-sent. `None` when the ring is
    /// full of unacked work or the connection is in legacy mode — never
    /// overwrite an unacked command and never mix modes.
    pub fn queue_timed(&mut self, cmd: UserCmd) -> Option<UserCmd> {
        if self.mode() == Some(false) || self.unacked_count() >= USERCMD_RING_SIZE {
            return None;
        }
        Some(self.note_sent(cmd, -1.0))
    }

    /// Rotate through consecutive windows when the ring outgrows a packet.
    /// Otherwise a stalled server sees only the first 16 commands, even if
    /// the client has much newer input. Overlap the last window for loss
    /// recovery and restart from the oldest gap on the next send.
    pub fn flush_packet(&mut self, now: f32, out: &mut [u8]) -> usize {
        if self.mode() == Some(false) {
            return 0;
        }
        let count = self
            .unacked_count()
            .min(UserCmd::MAX_BATCH)
            .min(out.len().saturating_sub(1) / USERCMD_SIZE);
        if count == 0 {
            return 0;
        }
        let oldest = self.incoming_acknowledged.wrapping_add(1);
        let last_start = self.outgoing_sequence.wrapping_sub(count as u32);
        let first = self.next_window.max(oldest).min(last_start);
        self.next_window = if first == last_start {
            0
        } else {
            first.wrapping_add(count as u32)
        };
        out[0] = CLC::UserCmd as u8;
        for i in 0..count {
            let slot = (first.wrapping_add(i as u32) as usize) & USERCMD_RING_MASK;
            if self.commands[slot].sent_time < 0.0 {
                self.commands[slot].sent_time = now;
            }
            let o = 1 + i * USERCMD_SIZE;
            out[o..o + USERCMD_SIZE].copy_from_slice(&self.commands[slot].cmd.encode());
        }
        1 + count * USERCMD_SIZE
    }

    /// Copy the opaque payload accepted with `sequence` into `out`. Errors when
    /// the stored payload belongs to another (stale) sequence or `out` is too
    /// small — never truncates. `Some(0)` when the ack carried no payload.
    pub fn ack_payload(&self, sequence: u32, out: &mut [u8]) -> Option<usize> {
        if sequence == 0 || self.ack_payload_sequence != sequence {
            return None;
        }
        out.get_mut(..self.ack_payload_len)?;
        out[..self.ack_payload_len].copy_from_slice(&self.ack_payload[..self.ack_payload_len]);
        Some(self.ack_payload_len)
    }

    /// Pair the ack with the authoritative position the server echoed for it.
    /// Discards zero, stale, future (never sent) and mismatched acks: a timed
    /// cmd must carry a position, a legacy cmd must not. Legacy acks advance
    /// the cursor without touching `ack_position`.
    pub fn set_ack(&mut self, ack: u32, position: Option<[f32; 3]>) {
        self.set_ack_with_payload(ack, position, &[]);
    }

    /// [`Self::set_ack`] plus the packet's opaque payload, stored atomically
    /// with the ack: a rejected (zero, stale, future, mismatched or
    /// never-sent) ack leaves both cursor and payload untouched, an accepted
    /// empty payload clears any older bytes.
    pub fn set_ack_with_payload(&mut self, ack: u32, position: Option<[f32; 3]>, payload: &[u8]) {
        if ack == 0 || ack >= self.outgoing_sequence || ack <= self.incoming_acknowledged {
            return;
        }
        let slot = (ack as usize) & USERCMD_RING_MASK;
        if self.commands[slot].cmd.sequence != ack {
            return;
        }
        // Never-sent (queued, pre-throttle) cmds cannot be acked yet.
        if self.commands[slot].sent_time < 0.0 {
            return;
        }
        if self.commands[slot].cmd.is_timed() != position.is_some() {
            return;
        }
        if payload.len() > UserCmdAckRpc::MAX_GAME_PAYLOAD {
            return;
        }
        self.incoming_acknowledged = ack;
        if let Some(p) = position {
            self.ack_position = Some(p);
        }
        self.ack_payload_sequence = ack;
        if payload.is_empty() {
            self.ack_payload_len = 0;
        } else {
            self.ack_payload[..payload.len()].copy_from_slice(payload);
            self.ack_payload_len = payload.len();
        }
    }

    pub fn get(&self, sequence: u32) -> Option<&UserCmd> {
        self.stored(sequence).map(|s| &s.cmd)
    }

    pub fn sent_time(&self, sequence: u32) -> Option<f32> {
        self.stored(sequence).map(|s| s.sent_time)
    }

    fn stored(&self, sequence: u32) -> Option<&StoredUserCmd> {
        if sequence == 0 || sequence >= self.outgoing_sequence {
            return None;
        }
        let slot = (sequence as usize) & USERCMD_RING_MASK;
        let stored = &self.commands[slot];
        if stored.cmd.sequence != sequence {
            return None;
        }
        Some(stored)
    }

    /// Unacknowledged sequences in order: `(ack+1)..outgoing_sequence` (capped by ring).
    pub fn pending_sequences(&self) -> impl Iterator<Item = u32> + Clone {
        let first = self.incoming_acknowledged.wrapping_add(1);
        let last = self.outgoing_sequence;
        first..last
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timed_cmd() -> UserCmd {
        let mut c = UserCmd::default();
        c.duration_us = 4000;
        c
    }

    fn decodes(packet: &[u8]) -> Vec<UserCmd> {
        assert_eq!(packet[0], CLC::UserCmd as u8);
        let mut out = Vec::new();
        for cmd in UserCmd::decode_batch(&packet[1..]).expect("batch must decode") {
            out.push(cmd);
        }
        out
    }

    fn flush(ch: &mut UsercmdChannel, now: f32) -> Vec<UserCmd> {
        let mut buf = [0u8; 1 + USERCMD_SIZE * UserCmd::MAX_BATCH];
        let len = ch.flush_packet(now, &mut buf);
        if len == 0 {
            return Vec::new();
        }
        decodes(&buf[..len])
    }

    #[test]
    fn queued_while_throttled_sends_in_order() {
        let mut ch = UsercmdChannel::default();
        for _ in 0..3 {
            ch.queue_timed(timed_cmd()).unwrap();
        }
        // Nothing sent yet: first flush sequences and emits them in order.
        let batch = flush(&mut ch, 1.0);
        assert_eq!(
            batch.iter().map(|c| c.sequence).collect::<Vec<_>>(),
            vec![1, 2, 3]
        );
        assert_eq!(ch.sent_time(1), Some(1.0));
        // Second flush at the same ack position is a pure resend, same order.
        let again = flush(&mut ch, 2.0);
        assert_eq!(again[0].sequence, 1);
    }

    #[test]
    fn loss_resends_unacked_oldest_first() {
        let mut ch = UsercmdChannel::default();
        for _ in 0..3 {
            ch.note_sent(timed_cmd(), 0.0);
        }
        ch.set_ack(2, Some([1.0, 2.0, 3.0]));
        let batch = flush(&mut ch, 5.0);
        assert_eq!(batch.len(), 1);
        assert_eq!(batch[0].sequence, 3);
    }

    #[test]
    fn flush_is_capped_and_exactly_once_per_call() {
        let mut ch = UsercmdChannel::default();
        for _ in 0..(UserCmd::MAX_BATCH + 4) {
            ch.queue_timed(timed_cmd()).unwrap();
        }
        let batch = flush(&mut ch, 1.0);
        assert_eq!(batch.len(), UserCmd::MAX_BATCH);
        assert_eq!(batch[0].sequence, 1);
        // The tail is sent before the first ACK, without losing the head retry.
        let tail = flush(&mut ch, 1.25);
        assert_eq!(tail.last().unwrap().sequence, UserCmd::MAX_BATCH as u32 + 4);
        assert_eq!(flush(&mut ch, 1.5), batch);
        ch.set_ack(UserCmd::MAX_BATCH as u32, Some([0.0; 3]));
        let next = flush(&mut ch, 2.0);
        assert_eq!(next.len(), 4);
        assert_eq!(next[0].sequence, UserCmd::MAX_BATCH as u32 + 1);
    }

    #[test]
    fn ack_pairs_position_and_discards_bad_acks() {
        let mut ch = UsercmdChannel::default();
        ch.note_sent(timed_cmd(), 1.0);
        ch.note_sent(UserCmd::default(), 2.0); // legacy
        ch.note_sent(timed_cmd(), 3.0);
        // Future ack (never sent) is discarded.
        ch.set_ack(9, Some([1.0, 2.0, 3.0]));
        assert_eq!(ch.incoming_acknowledged, 0);
        assert_eq!(ch.ack_position, None);
        // Timed cmd requires a position.
        ch.set_ack(1, None);
        assert_eq!(ch.incoming_acknowledged, 0);
        ch.set_ack(1, Some([4.0, 5.0, 6.0]));
        assert_eq!(ch.incoming_acknowledged, 1);
        assert_eq!(ch.ack_position, Some([4.0, 5.0, 6.0]));
        // Legacy cmd must not carry a position.
        ch.set_ack(2, Some([0.0, 0.0, 0.0]));
        assert_eq!(ch.incoming_acknowledged, 1);
        ch.set_ack(2, None);
        assert_eq!(ch.incoming_acknowledged, 2);
        assert_eq!(ch.ack_position, Some([4.0, 5.0, 6.0]));
        // Stale ack is discarded.
        ch.set_ack(1, Some([7.0, 7.0, 7.0]));
        assert_eq!(ch.ack_position, Some([4.0, 5.0, 6.0]));
    }

    #[test]
    fn legacy_mode_accepted_and_kept() {
        let mut ch = UsercmdChannel::default();
        assert_eq!(ch.mode(), None);
        // First legacy cmd accepted (mode was unset), and after its ack legacy
        // stays accepted — mode persists for the connection lifetime.
        ch.note_sent(UserCmd::default(), 0.0);
        assert_eq!(ch.mode(), Some(false));
        ch.set_ack(1, None);
        ch.note_sent(UserCmd::default(), 1.0);
        assert_eq!(ch.mode(), Some(false));
        // Legacy cmds are never flushed/retransmitted here.
        let mut buf = [0u8; 1 + USERCMD_SIZE * UserCmd::MAX_BATCH];
        assert_eq!(ch.flush_packet(2.0, &mut buf), 0);
    }

    #[test]
    fn timed_mode_refuses_legacy_and_never_sent_acks() {
        let mut ch = UsercmdChannel::default();
        ch.queue_timed(timed_cmd()).unwrap(); // seq 1, not yet sent
        assert_eq!(ch.mode(), Some(true));
        // Caller refuses legacy here (mode is Some(true)); also the ack for a
        // never-sent cmd is rejected.
        ch.set_ack(1, Some([1.0, 1.0, 1.0]));
        assert_eq!(ch.incoming_acknowledged, 0);
        // After the flush it is ackable and the pair lands.
        let batch = flush(&mut ch, 1.0);
        assert_eq!(batch.len(), 1);
        ch.set_ack(1, Some([1.0, 1.0, 1.0]));
        assert_eq!(ch.incoming_acknowledged, 1);
        assert_eq!(ch.ack_position, Some([1.0, 1.0, 1.0]));
    }

    #[test]
    fn ring_full_rejects_but_flush_drains_at_cadence() {
        let mut ch = UsercmdChannel::default();
        for _ in 0..USERCMD_RING_SIZE {
            assert!(ch.queue_timed(timed_cmd()).is_some());
        }
        // Ring is full: a further queue is rejected, nothing overwritten.
        assert!(ch.queue_timed(timed_cmd()).is_none());
        // Cadence flush drains a bounded batch; sent_time of the first goes
        // from the never-sent marker to the flush time.
        assert_eq!(ch.sent_time(1), Some(-1.0));
        let batch = flush(&mut ch, 7.0);
        assert_eq!(batch.len(), UserCmd::MAX_BATCH);
        assert_eq!(ch.sent_time(1), Some(7.0));
        // A blocked ACK must not strand the last window or overwrite it.
        assert!(ch.queue_timed(timed_cmd()).is_none());
        for i in 1..USERCMD_RING_SIZE / UserCmd::MAX_BATCH {
            let window = flush(&mut ch, 7.0 + i as f32);
            assert_eq!(window[0].sequence as usize, i * UserCmd::MAX_BATCH + 1);
        }
        assert_eq!(flush(&mut ch, 12.0), batch);
        ch.set_ack(USERCMD_RING_SIZE as u32, Some([0.0; 3]));
        assert!(ch.pending_sequences().next().is_none());
        let next = ch.queue_timed(timed_cmd()).unwrap();
        assert_eq!(flush(&mut ch, 13.0), [next]);
    }

    #[test]
    fn ack_payload_binds_to_sequence_and_ignores_rejected_acks() {
        let mut ch = UsercmdChannel::default();
        ch.note_sent(timed_cmd(), 1.0);
        ch.note_sent(timed_cmd(), 2.0);
        // Future ack: payload must not land either.
        ch.set_ack_with_payload(5, Some([1.0; 3]), b"future");
        assert_eq!(ch.ack_payload(5, &mut [0; 8]), None);
        // Accepted ack stores its payload.
        ch.set_ack_with_payload(1, Some([1.0; 3]), b"hp:42");
        assert_eq!(ch.incoming_acknowledged, 1);
        let mut out = [0u8; 16];
        assert_eq!(ch.ack_payload(1, &mut out), Some(5));
        assert_eq!(&out[..5], b"hp:42");
        // Stale ack with a new payload is discarded entirely.
        ch.set_ack_with_payload(1, Some([9.0; 3]), b"stale");
        assert_eq!(ch.ack_payload(1, &mut out), Some(5));
        assert_eq!(&out[..5], b"hp:42");
        // Getter bound to the stored sequence.
        assert_eq!(ch.ack_payload(2, &mut out), None);
        // Too small buffer errors without truncating.
        let mut tiny = [0u8; 4];
        assert_eq!(ch.ack_payload(1, &mut tiny), None);
        // Next accepted empty payload replaces and clears.
        ch.set_ack_with_payload(2, Some([2.0; 3]), &[]);
        assert_eq!(ch.incoming_acknowledged, 2);
        assert_eq!(ch.ack_payload(2, &mut out), Some(0));
        // Oversized payload is rejected like any invalid ack.
        ch.set_ack_with_payload(
            2,
            Some([2.0; 3]),
            &[0u8; UserCmdAckRpc::MAX_GAME_PAYLOAD + 1],
        );
        assert_eq!(ch.incoming_acknowledged, 2);
        assert_eq!(ch.ack_payload(2, &mut out), Some(0));
        // reset clears the payload.
        ch.set_ack_with_payload(1, Some([1.0; 3]), b"again");
        ch.reset();
        assert_eq!(ch.ack_payload(1, &mut out), None);
    }
}
