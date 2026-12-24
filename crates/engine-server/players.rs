//! Local/listen player connections (not ECS entities).

use std::collections::VecDeque;

use deerpunk_engine_common::network::{UserCmd, UserCmdAckRpc, USERCMD_RING_SIZE};
use deerpunk_engine_common::world::EntityId;

/// Max queued contiguous timed commands per slot. Bound matches the client
/// `USERCMD_RING_SIZE`: the client cannot have more unacked cmds in flight
/// than its ring, so a full queue means the gamelib stopped consuming.
pub const USERCMD_QUEUE_CAP: usize = USERCMD_RING_SIZE;
/// Max banked sim-time credit per slot (bounded burst, replenished per tick).
pub const USERCMD_MAX_BURST_SECS: f32 = 0.2;

/// Cmd stream mode of one slot. Starts [`CmdMode::Legacy`]; the first timed
/// cmd with the expected sequence switches to [`CmdMode::Timed`], after
/// which legacy latest-value updates are ignored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CmdMode {
    #[default]
    Legacy,
    Timed,
}

#[derive(Debug, Clone)]
pub struct PlayerConnection {
    pub slot: u32,
    /// Verified identity, independent of both transport id and player slot.
    pub auth_id: Option<deerpunk_engine_api::auth::AuthId>,
    pub name: String,
    pub local: bool,
    pub entity: Option<EntityId>,
    pub usercmd: UserCmd,
    /// Last `UserCmd::sequence` acked to this client on the wire.
    pub cmd_ack_sent: u32,
    /// Contiguous timed (`duration_us > 0`) commands awaiting consumption,
    /// oldest first. Only fed from `decode_batch` output; legacy zero-duration
    /// cmds never enter this queue.
    cmd_queue: VecDeque<UserCmd>,
    /// Stream mode: legacy latest-value until the first timed cmd with the
    /// expected sequence arrives.
    cmd_mode: CmdMode,
    /// Next timed sequence this slot will accept; anything below is a
    /// duplicate, anything above is a gap (dropped, resent by the client).
    /// Timed sequences start at 1, so initial gaps never anchor the stream.
    cmd_next_seq: u32,
    /// Remaining sim-time credit (seconds) for consuming timed commands,
    /// clamped to [`USERCMD_MAX_BURST_SECS`], replenished per server tick.
    cmd_budget: f32,
    /// Sim time since a budget-limited drain last left a persistent backlog.
    /// An empty queue ends the stall, even if the next packet arrives before the next tick.
    cmd_blocked_secs: Option<f32>,
    /// Last consumed-but-not-yet-acked timed sequence (`None` = nothing
    /// pending). A missing pawn transform defers the ACK until available.
    pub cmd_pending_ack: Option<u32>,
    /// A later catch-up step can move the pawn without consuming new input.
    /// Keep the post-step pose paired with the game payload until delivery.
    cmd_ack_sample: Option<UserCmdAckRpc>,
    /// Opaque game bytes staged for the ack of [`Self::cmd_pending_ack`].
    /// The payload binds to exactly one consumed sequence: the next
    /// consumption clears it even when no new payload arrives, and it is
    /// cleared again once the ack went out. `None` sequence = nothing staged.
    pub cmd_ack_payload_seq: Option<u32>,
    cmd_ack_payload: Vec<u8>,
}

#[derive(Default)]
pub struct PlayerConnections {
    players: Vec<PlayerConnection>,
}

impl PlayerConnections {
    pub fn clear(&mut self) {
        self.players.clear();
    }

    pub(crate) fn retain_entities(&mut self, keep: impl Fn(EntityId) -> bool) {
        for player in &mut self.players {
            player.entity = player.entity.filter(|&entity| keep(entity));
        }
    }

    pub fn list(&self) -> &[PlayerConnection] {
        &self.players
    }

    pub fn get(&self, slot: u32) -> Option<&PlayerConnection> {
        self.players.iter().find(|p| p.slot == slot)
    }

    pub fn get_mut(&mut self, slot: u32) -> Option<&mut PlayerConnection> {
        self.players.iter_mut().find(|p| p.slot == slot)
    }

    pub fn local_slot(&self) -> Option<u32> {
        self.players.iter().find(|p| p.local).map(|p| p.slot)
    }

    pub fn connect_local(&mut self, name: impl Into<String>) -> Option<&PlayerConnection> {
        if self.local_slot().is_some() {
            return self.players.iter().find(|p| p.local);
        }
        let slot = 0;
        if self.get(slot).is_some() {
            return None;
        }
        self.players
            .push(PlayerConnection::new(slot, name.into(), true));
        log::info!("[players] local connect slot={slot}");
        self.players.iter().find(|p| p.slot == slot)
    }

    pub fn disconnect_local(&mut self) -> Option<PlayerConnection> {
        let idx = self.players.iter().position(|p| p.local)?;
        let p = self.players.remove(idx);
        log::info!("[players] local disconnect slot={}", p.slot);
        Some(p)
    }

    pub fn connect_remote(
        &mut self,
        slot: u32,
        name: impl Into<String>,
    ) -> Option<&PlayerConnection> {
        if self.get(slot).is_some() {
            return self.get(slot).filter(|p| !p.local);
        }
        self.players
            .push(PlayerConnection::new(slot, name.into(), false));
        log::info!("[players] remote connect slot={slot}");
        self.players.iter().find(|p| p.slot == slot)
    }

    pub fn disconnect_slot(&mut self, slot: u32) -> Option<PlayerConnection> {
        let idx = self.players.iter().position(|p| p.slot == slot)?;
        let p = self.players.remove(idx);
        log::info!("[players] disconnect slot={}", p.slot);
        Some(p)
    }

    pub fn slots(&self) -> Vec<u32> {
        self.players.iter().map(|p| p.slot).collect()
    }

    pub fn set_entity(&mut self, slot: u32, entity: EntityId) {
        if let Some(p) = self.get_mut(slot) {
            p.entity = Some(entity);
            log::info!("[players] slot={slot} entity={entity:#x}");
        }
    }

    pub fn set_usercmd(&mut self, slot: u32, cmd: UserCmd) {
        // Once a slot runs timed commands, late legacy updates must not
        // override the authoritative stream.
        if let Some(p) = self.get_mut(slot).filter(|p| p.cmd_mode == CmdMode::Legacy) {
            p.usercmd = cmd;
        }
    }

    pub fn usercmd(&self, slot: u32) -> Option<UserCmd> {
        self.get(slot).map(|p| p.usercmd)
    }

    /// Feed one decoded timed command into the contiguous dedup queue.
    /// Duplicates (`seq < next`) and gaps (`seq > next`) are dropped: the
    /// client cycles through all unacked commands, so gaps refill.
    /// Legacy zero-duration commands must use [`Self::set_usercmd`], never
    /// this.
    pub fn push_timed_usercmd(&mut self, slot: u32, cmd: UserCmd) {
        if cmd.duration_us == 0 {
            return;
        }
        let Some(p) = self.get_mut(slot) else {
            return;
        };
        // Expected next seq starts at 1: a first cmd with any other sequence
        // is an initial gap and never anchors the stream.
        if p.usercmd.sequence != 0 || cmd.sequence != p.cmd_next_seq {
            return; // duplicate, gap or pre-stream drift
        }
        if p.cmd_queue.len() >= USERCMD_QUEUE_CAP {
            return; // bound: leave unacked, the client will resend
        }
        p.cmd_mode = CmdMode::Timed;
        p.cmd_next_seq = p.cmd_next_seq.wrapping_add(1);
        p.cmd_queue.push_back(cmd);
    }

    /// After a clock discontinuity keep the newest contiguous window of
    /// timed input, always retaining the latest button/axis sample. No
    /// synthetic ACK or credit: consuming a retained command normally will
    /// produce the authoritative pose and payload and retire the old prefix.
    pub fn trim_stale_usercmds(&mut self, keep_ms: u32) {
        let window_us = u64::from(keep_ms) * 1000;
        for player in &mut self.players {
            player.trim_input(window_us);
        }
    }

    /// Pop the oldest timed command if it fits in the slot's remaining
    /// sim-time credit. Returns `None` when the queue is empty or out of
    /// budget (the command stays queued).
    pub fn pop_timed_usercmd(&mut self, slot: u32) -> Option<UserCmd> {
        let p = self.get_mut(slot)?;
        let cmd = *p.cmd_queue.front()?;
        let secs = cmd.duration_secs();
        if p.cmd_budget < secs {
            p.cmd_blocked_secs.get_or_insert(0.0);
            return None;
        }
        p.cmd_budget -= secs;
        p.cmd_queue.pop_front();
        if p.cmd_queue.is_empty() {
            p.cmd_blocked_secs = None;
        }
        Some(cmd)
    }

    /// Replenish per-tick sim-time credit, clamped to the burst cap. Called
    /// once per server tick before the gamelib consumes commands.
    pub fn replenish_cmd_budget(&mut self, dt: f32) {
        let dt = dt.max(0.0);
        for p in &mut self.players {
            p.cmd_budget = (p.cmd_budget + dt).min(USERCMD_MAX_BURST_SECS);
            if let Some(blocked) = &mut p.cmd_blocked_secs {
                *blocked += dt;
                // After a packet stall, new input can cost the entire tick forever.
                // Allow a burst window for jitter, then use the existing credit
                // on recent input instead of granting extra movement time.
                if *blocked >= USERCMD_MAX_BURST_SECS {
                    p.trim_input((p.cmd_budget * 1_000_000.0).round() as u64);
                }
            }
        }
    }

    /// Record a consumed timed command for the post-sim ack.
    pub fn note_consumed_usercmd(&mut self, slot: u32, sequence: u32) {
        if let Some(p) = self.get_mut(slot) {
            // A staged payload binds to exactly one consumed sequence: the
            // next consumption invalidates it even when no new payload
            // arrives.
            p.clear_ack_payload();
            p.cmd_pending_ack = Some(sequence);
            p.cmd_ack_sample = None;
        }
    }

    pub fn capture_usercmd_acks(
        &mut self,
        server_tick: u32,
        position: impl Fn(EntityId) -> Option<[f32; 3]>,
    ) {
        for p in &mut self.players {
            let Some(ack_sequence) = p.cmd_pending_ack else {
                continue;
            };
            if p.cmd_ack_sample.is_none() {
                p.cmd_ack_sample = p.entity.and_then(&position).map(|pos| UserCmdAckRpc {
                    ack_sequence,
                    server_tick,
                    position: Some(pos),
                });
            }
        }
    }

    /// Stage opaque game bytes onto the ack of `sequence` — it must be the
    /// latest consumed-but-not-yet-acked timed sequence of this slot (no
    /// stale data, exact sequence). Fails on `data` over
    /// [`UserCmdAckRpc::MAX_GAME_PAYLOAD`] before any copy; the buffer keeps
    /// its capacity across payloads.
    pub fn set_usercmd_ack_payload(
        &mut self,
        slot: u32,
        sequence: u32,
        data: &[u8],
    ) -> Result<(), &'static str> {
        if data.len() > UserCmdAckRpc::MAX_GAME_PAYLOAD {
            return Err("payload too large");
        }
        let p = self.get_mut(slot).ok_or("unknown slot")?;
        if p.cmd_pending_ack != Some(sequence) {
            return Err("sequence is not the latest consumed sequence");
        }
        p.cmd_ack_payload.clear();
        p.cmd_ack_payload.extend_from_slice(data);
        p.cmd_ack_payload_seq = Some(sequence);
        Ok(())
    }
}

impl PlayerConnection {
    fn new(slot: u32, name: String, local: bool) -> Self {
        Self {
            slot,
            auth_id: None,
            name,
            local,
            entity: None,
            usercmd: UserCmd::default(),
            cmd_ack_sent: 0,
            cmd_queue: VecDeque::new(),
            cmd_mode: CmdMode::Legacy,
            cmd_next_seq: 1,
            cmd_budget: USERCMD_MAX_BURST_SECS,
            cmd_blocked_secs: None,
            cmd_pending_ack: None,
            cmd_ack_sample: None,
            cmd_ack_payload_seq: None,
            cmd_ack_payload: Vec::new(),
        }
    }

    /// Keep the newest whole samples that fit, always retaining the latest
    /// one. Only a normal pop can spend credit and advance the ACK.
    fn trim_input(&mut self, mut remaining_us: u64) {
        self.cmd_blocked_secs = None;
        let mut keep = 0;
        for cmd in self.cmd_queue.iter().rev() {
            let Some(rest) = remaining_us.checked_sub(u64::from(cmd.duration_us)) else {
                break;
            };
            remaining_us = rest;
            keep += 1;
        }
        let stale = self.cmd_queue.len().saturating_sub(keep.max(1));
        if stale != 0 {
            self.cmd_queue.drain(..stale);
            log::warn!(
                "slot={} resync: discarded {stale} stale commands, keeping {}",
                self.slot,
                self.cmd_queue.len()
            );
        }
    }

    pub fn take_timed_ack(&mut self) -> Option<UserCmdAckRpc> {
        let ack = self.cmd_ack_sample.take()?;
        self.cmd_pending_ack = None;
        self.cmd_ack_sent = ack.ack_sequence;
        Some(ack)
    }

    fn clear_ack_payload(&mut self) {
        self.cmd_ack_payload_seq = None;
        self.cmd_ack_payload.clear();
    }

    /// Capacity of the staged-payload buffer (test hook: reuse across
    /// payloads must not reallocate).
    pub fn cmd_ack_payload_capacity(&self) -> usize {
        self.cmd_ack_payload.capacity()
    }

    /// Staged payload for the ack of `sequence`, if `sequence` is still the
    /// pending consumed sequence. Clears the staged state either way once
    /// the ack for `sequence` is being sent; the buffer keeps its capacity.
    pub fn take_ack_payload(&mut self, sequence: u32) -> Option<&[u8]> {
        if self.cmd_ack_payload_seq != Some(sequence) {
            self.clear_ack_payload();
            return None;
        }
        self.cmd_ack_payload_seq = None;
        Some(self.cmd_ack_payload.as_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn timed(seq: u32, duration_us: u32) -> UserCmd {
        UserCmd {
            sequence: seq,
            duration_us,
            ..UserCmd::default()
        }
    }

    fn pc() -> PlayerConnections {
        let mut pcs = PlayerConnections::default();
        pcs.connect_remote(1, "tester");
        pcs
    }

    /// Consume like the `v1:players:pop_usercmd` bind does: pop + note ack.
    fn consume(pcs: &mut PlayerConnections, slot: u32) -> Option<u32> {
        let cmd = pcs.pop_timed_usercmd(slot)?;
        pcs.note_consumed_usercmd(slot, cmd.sequence);
        Some(cmd.sequence)
    }

    #[test]
    fn resync_preserves_latest_sample_without_granting_movement_time() {
        let mut pcs = pc();
        for seq in 1..=2 {
            pcs.push_timed_usercmd(1, timed(seq, 100_000));
            assert_eq!(consume(&mut pcs, 1), Some(seq));
        }
        pcs.push_timed_usercmd(1, timed(3, 5_000));
        let latest = UserCmd {
            yaw: 1.0,
            buttons: 8,
            axes: [0.25, -0.5, 0.0, 0.0],
            ..timed(4, 50_000)
        };
        pcs.push_timed_usercmd(1, latest);
        pcs.trim_stale_usercmds(0);
        assert_eq!(consume(&mut pcs, 1), None);
        assert_eq!(pcs.get(1).unwrap().cmd_pending_ack, Some(2));
        pcs.replenish_cmd_budget(0.05);
        assert_eq!(pcs.pop_timed_usercmd(1), Some(latest));
        pcs.push_timed_usercmd(1, timed(3, 5_000));
        pcs.push_timed_usercmd(1, timed(5, 5_000));
        pcs.replenish_cmd_budget(0.01);
        assert_eq!(consume(&mut pcs, 1), Some(5));
    }

    #[test]
    fn resync_is_per_slot_and_counts_time_not_commands() {
        let mut pcs = pc();
        pcs.connect_local("local");
        pcs.connect_remote(2, "legacy");
        pcs.set_usercmd(2, timed(7, 0));
        for (seq, duration) in [(1, 75_000), (2, 10_000), (3, 40_000)] {
            pcs.push_timed_usercmd(0, timed(seq, duration));
            pcs.push_timed_usercmd(1, timed(seq, 10_000));
        }
        pcs.trim_stale_usercmds(50);
        assert_eq!(consume(&mut pcs, 0), Some(2));
        assert_eq!(consume(&mut pcs, 0), Some(3));
        assert_eq!(consume(&mut pcs, 1), Some(1));
        assert_eq!(pcs.usercmd(2), Some(timed(7, 0)));
    }

    #[test]
    fn duplicates_are_dropped() {
        let mut pcs = pc();
        pcs.push_timed_usercmd(1, timed(1, 5_000));
        pcs.push_timed_usercmd(1, timed(2, 5_000));
        // Redundant resend of both: nothing changes.
        pcs.push_timed_usercmd(1, timed(1, 5_000));
        pcs.push_timed_usercmd(1, timed(2, 5_000));
        assert_eq!(pcs.pop_timed_usercmd(1).unwrap().sequence, 1);
        assert_eq!(pcs.pop_timed_usercmd(1).unwrap().sequence, 2);
        assert_eq!(pcs.pop_timed_usercmd(1), None);
    }

    #[test]
    fn gaps_are_dropped_until_filled() {
        let mut pcs = pc();
        pcs.push_timed_usercmd(1, timed(1, 1_000));
        // 3 arrives before 2: gap, dropped.
        pcs.push_timed_usercmd(1, timed(3, 1_000));
        assert_eq!(pcs.get(1).unwrap().cmd_queue.len(), 1);
        // The redundant oldest-first resend delivers 2; 3 then chains.
        pcs.push_timed_usercmd(1, timed(2, 1_000));
        pcs.push_timed_usercmd(1, timed(3, 1_000));
        let p = pcs.get(1).unwrap();
        assert_eq!(p.cmd_queue.len(), 3);
        assert_eq!(p.cmd_queue.front().unwrap().sequence, 1);
        assert_eq!(p.cmd_queue.back().unwrap().sequence, 3);
    }

    #[test]
    fn budget_limits_consumption_and_replenishes() {
        let mut pcs = pc();
        // 3 x 100ms cmds vs 200ms burst: only two consume before replenish.
        for seq in 1..4 {
            pcs.push_timed_usercmd(1, timed(seq, 100_000));
        }
        assert_eq!(pcs.pop_timed_usercmd(1).map(|c| c.sequence), Some(1));
        assert_eq!(consume(&mut pcs, 1), Some(2));
        // Budget exhausted; the cmd stays queued and unacked.
        assert_eq!(pcs.pop_timed_usercmd(1), None);
        assert_eq!(pcs.get(1).unwrap().cmd_pending_ack, Some(2));
        pcs.replenish_cmd_budget(0.1);
        assert_eq!(pcs.pop_timed_usercmd(1).map(|c| c.sequence), Some(3));
        assert_eq!(pcs.pop_timed_usercmd(1), None);
        // Credit never banks past the burst cap.
        pcs.replenish_cmd_budget(10.0);
        assert_eq!(pcs.get(1).unwrap().cmd_budget, USERCMD_MAX_BURST_SECS);
    }

    #[test]
    fn sustained_backlog_keeps_latest_input_without_advancing_ack_or_credit() {
        let mut pcs = pc();
        for seq in 1..=6 {
            pcs.push_timed_usercmd(1, timed(seq, 100_000));
        }
        assert_eq!(consume(&mut pcs, 1), Some(1));
        assert_eq!(consume(&mut pcs, 1), Some(2));
        assert_eq!(consume(&mut pcs, 1), None);
        pcs.replenish_cmd_budget(0.1);
        assert_eq!(consume(&mut pcs, 1), Some(3));
        assert_eq!(consume(&mut pcs, 1), None);

        // Even the newest sample cannot run until its full duration is earned.
        pcs.push_timed_usercmd(1, timed(7, 100_000));
        pcs.replenish_cmd_budget(0.05);
        assert_eq!(consume(&mut pcs, 1), None);
        pcs.replenish_cmd_budget(0.05);
        assert_eq!(pcs.get(1).unwrap().cmd_pending_ack, Some(3));
        assert_eq!(consume(&mut pcs, 1), Some(7));
        pcs.push_timed_usercmd(1, timed(8, 5_000));
        assert_eq!(consume(&mut pcs, 1), None);
        pcs.replenish_cmd_budget(0.005);
        assert_eq!(consume(&mut pcs, 1), Some(8));
    }

    #[test]
    fn legacy_commands_never_enter_the_queue() {
        let mut pcs = pc();
        pcs.push_timed_usercmd(1, timed(7, 0)); // zero-duration = legacy
        assert!(pcs.get(1).unwrap().cmd_queue.is_empty());
        assert_eq!(pcs.get(1).unwrap().cmd_mode, CmdMode::Legacy);
        // Legacy latest-value path untouched.
        pcs.set_usercmd(1, timed(9, 0));
        assert_eq!(pcs.usercmd(1).unwrap().sequence, 9);
    }

    #[test]
    fn queue_is_bounded_and_rejects_overflow() {
        let mut pcs = pc();
        for seq in 1..=(USERCMD_QUEUE_CAP as u32 + 8) {
            pcs.push_timed_usercmd(1, timed(seq, 1_000));
        }
        let p = pcs.get(1).unwrap();
        assert_eq!(p.cmd_queue.len(), USERCMD_QUEUE_CAP);
        // The rejected cmd stays unacked: next expected seq is the overflow.
        assert_eq!(p.cmd_next_seq, USERCMD_QUEUE_CAP as u32 + 1);
    }

    #[test]
    fn reconnect_resets_queue_state() {
        let mut pcs = pc();
        pcs.push_timed_usercmd(1, timed(1, 5_000));
        assert_eq!(consume(&mut pcs, 1), Some(1));
        assert!(pcs.get(1).unwrap().cmd_pending_ack.is_some());
        pcs.disconnect_slot(1);
        pcs.connect_remote(1, "rejoin");
        let p = pcs.get(1).unwrap();
        assert!(p.cmd_queue.is_empty());
        assert_eq!(p.cmd_mode, CmdMode::Legacy);
        assert_eq!(p.cmd_next_seq, 1);
        assert_eq!(p.cmd_pending_ack, None);
        assert_eq!(p.cmd_budget, USERCMD_MAX_BURST_SECS);
        // A fresh stream restarts at sequence 1.
        pcs.push_timed_usercmd(1, timed(500, 5_000));
        assert_eq!(pcs.pop_timed_usercmd(1), None);
        pcs.push_timed_usercmd(1, timed(1, 5_000));
        assert_eq!(pcs.pop_timed_usercmd(1).map(|c| c.sequence), Some(1));
        // ... and ignores legacy updates again once timed.
        pcs.set_usercmd(1, timed(9, 0));
        assert_eq!(pcs.usercmd(1).unwrap().sequence, 0);
    }

    /// Consume seq 1 and stage a payload for it (the usual gamelib flow).
    fn consume_and_stage(pcs: &mut PlayerConnections, slot: u32, data: &[u8]) {
        let cmd = pcs.pop_timed_usercmd(slot).unwrap();
        pcs.note_consumed_usercmd(slot, cmd.sequence);
        pcs.set_usercmd_ack_payload(slot, cmd.sequence, data)
            .unwrap();
    }

    #[test]
    fn fresh_payload_rides_the_pending_ack() {
        let mut pcs = pc();
        pcs.push_timed_usercmd(1, timed(1, 5_000));
        consume_and_stage(&mut pcs, 1, b"hit");
        assert_eq!(pcs.get(1).unwrap().cmd_ack_payload_seq, Some(1));
        let p = pcs.get_mut(1).unwrap();
        assert_eq!(p.take_ack_payload(1), Some(&b"hit"[..]));
        // After the ack went out: nothing staged, no stale data.
        assert_eq!(p.cmd_ack_payload_seq, None);
        assert_eq!(p.take_ack_payload(1), None);
    }

    #[test]
    fn mismatched_and_stale_payloads_are_rejected() {
        let mut pcs = pc();
        pcs.push_timed_usercmd(1, timed(1, 5_000));
        pcs.push_timed_usercmd(1, timed(2, 5_000));
        pcs.note_consumed_usercmd(1, 1);
        // Wrong sequence, even an unconsumed one.
        assert!(pcs.set_usercmd_ack_payload(1, 2, b"x").is_err());
        // Payload for a never-consumed sequence.
        assert!(pcs.set_usercmd_ack_payload(1, 3, b"x").is_err());
        // Over the contract bound: rejected before any copy.
        let too_big = vec![0u8; UserCmdAckRpc::MAX_GAME_PAYLOAD + 1];
        assert!(pcs.set_usercmd_ack_payload(1, 1, &too_big).is_err());
        // Valid staging, then a stale one: the next consumption clears the
        // previous payload even when no new payload arrives.
        assert!(pcs.set_usercmd_ack_payload(1, 1, b"old").is_ok());
        pcs.note_consumed_usercmd(1, 2);
        let p = pcs.get_mut(1).unwrap();
        assert_eq!(p.cmd_ack_payload_seq, None);
        assert_eq!(p.take_ack_payload(1), None);
        assert!(pcs.set_usercmd_ack_payload(1, 1, b"old").is_err());
        // Rejected too-large payloads keep any staged bytes intact.
        assert!(pcs.set_usercmd_ack_payload(1, 2, &too_big).is_err());
        // The queue still holds cmd 1 (note_consumed never pops); staging
        // binds to whatever was popped last.
        consume_and_stage(&mut pcs, 1, b"new");
        let p = pcs.get_mut(1).unwrap();
        assert_eq!(p.take_ack_payload(1), Some(&b"new"[..]));
    }

    #[test]
    fn payload_capacity_is_reused() {
        let mut pcs = pc();
        for seq in 1..3 {
            pcs.push_timed_usercmd(1, timed(seq, 1_000));
        }
        consume_and_stage(&mut pcs, 1, &[0u8; UserCmdAckRpc::MAX_GAME_PAYLOAD]);
        let cap = pcs.get(1).unwrap().cmd_ack_payload_capacity();
        assert_eq!(cap, UserCmdAckRpc::MAX_GAME_PAYLOAD);
        consume_and_stage(&mut pcs, 1, b"small");
        assert_eq!(pcs.get(1).unwrap().cmd_ack_payload_capacity(), cap);
    }

    #[test]
    fn reconnect_drops_staged_payload() {
        let mut pcs = pc();
        pcs.push_timed_usercmd(1, timed(1, 5_000));
        consume_and_stage(&mut pcs, 1, b"lost");
        pcs.disconnect_slot(1);
        pcs.connect_remote(1, "rejoin");
        let p = pcs.get(1).unwrap();
        assert_eq!(p.cmd_ack_payload_seq, None);
        assert_eq!(p.cmd_pending_ack, None);
        // The fresh connection starts with no pending sequence to stage on.
        assert!(pcs.set_usercmd_ack_payload(1, 1, b"x").is_err());
    }

    #[test]
    fn initial_gaps_never_anchor_the_stream() {
        let mut pcs = pc();
        // Anything but the first expected sequence (1) is dropped.
        for seq in [2u32, 5, u32::MAX] {
            pcs.push_timed_usercmd(1, timed(seq, 1_000));
            assert!(pcs.get(1).unwrap().cmd_queue.is_empty());
            assert_eq!(pcs.get(1).unwrap().cmd_mode, CmdMode::Legacy);
        }
        pcs.push_timed_usercmd(1, timed(1, 1_000));
        pcs.push_timed_usercmd(1, timed(2, 1_000));
        let p = pcs.get(1).unwrap();
        assert_eq!(p.cmd_queue.len(), 2);
        assert_eq!(p.cmd_mode, CmdMode::Timed);
    }

    #[test]
    fn modes_are_exclusive() {
        let mut pcs = pc();
        // Legacy mode: timed cmds with a drifting sequence are ignored.
        pcs.push_timed_usercmd(1, timed(7, 5_000));
        assert!(pcs.get(1).unwrap().cmd_queue.is_empty());
        // Legacy updates still land before the stream starts.
        pcs.set_usercmd(1, timed(9, 0));
        assert_eq!(pcs.usercmd(1).unwrap().sequence, 9);
        pcs.push_timed_usercmd(1, timed(1, 5_000));
        assert!(pcs.get(1).unwrap().cmd_queue.is_empty());

        let mut pcs = pc();
        pcs.push_timed_usercmd(1, timed(1, 5_000));
        pcs.set_usercmd(1, timed(10, 0));
        assert_eq!(pcs.usercmd(1).unwrap().sequence, 0);
        pcs.push_timed_usercmd(1, timed(2, 5_000));
        assert_eq!(pcs.get(1).unwrap().cmd_queue.len(), 2);
    }
}
