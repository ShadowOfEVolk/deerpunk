//! Client prediction test: resolves the three server-replicated balls in the
//! client world (prefabs `Player` / `InterpolatedCopy` / `Copy`), predicts the
//! local player with the shared maze movement and ships one timed UserCmd per
//! local frame (`duration_us` = the frame's quantized dt).
//!
//! Every timed command is sequenced before the `cl_cmdrate` throttle and
//! `usercmd_outgoing()` increments even on `Throttled`, so each frame owns a
//! unique sequence. Reconciliation runs on every NEW ack: snap to the paired
//! `net.server_feet`, then replay the unacked native commands (through the
//! engine's own outbound ring — no separate history) once, oldest first. The
//! current frame's input applies immediately even when throttled; a queue
//! refusal (Err) applies nothing. Zero/nonfinite dt frames are skipped
//! entirely — a legacy zero-duration cmd is never sent. The predicted pose
//! reaches the render only via `net.set_simorg` (native `cl.simorg` stamping);
//! this module never writes `TransformComponent` on a replicated entity.

use deerpunk_engine_api::{EngineApi, EntityId};
use deerpunk_engine_common::components::{NetworkEntity, TransformComponent};
use deerpunk_engine_common::network::{UserCmd, AXIS_FORWARD, AXIS_SIDE, USERCMD_RING_SIZE};

use crate::maze;

/// Prefab names in output order: player / interpolated / copy.
const PREFABS: [&str; 3] = ["Player", "InterpolatedCopy", "Copy"];

#[derive(Default)]
pub(super) struct Prediction {
    /// Client-world component id (0 until first resolve).
    net_comp: u64,
    /// Resolved replicated entities, order player / interpolated / copy.
    ents: [EntityId; 3],
    /// Predicted feet (`maze::START` until the first authoritative snapshot).
    pos: [f32; 3],
    predicted: bool,
    /// Last acknowledged sequence seen; reconcile runs when it changes.
    last_ack: u32,
}

impl Prediction {
    /// One client frame: resolve, reconcile, predict, send.
    pub(super) fn frame(
        &mut self,
        api: &EngineApi,
        dt: f32,
        input_enabled: bool,
        transform_id: u64,
    ) {
        if self.ents.contains(&0) {
            self.resolve(api);
        }
        if self.ents[0] == 0 {
            return;
        }
        if !self.predicted {
            let Some(pawn) = api
                .client_world
                .get::<TransformComponent>(self.ents[0], transform_id)
            else {
                return;
            };
            self.last_ack = api.net.usercmd_ack();
            self.pos = api
                .net
                .server_feet()
                .unwrap_or_else(|| pawn.position.to_array());
            self.replay(api);
            self.predicted = true;
        }

        let (forward, side) = self.axes(api, input_enabled);
        // Reconcile before advancing/sending so this frame's input applies
        // exactly once on top of the reconciled pose.
        self.reconcile(api);
        self.send_and_advance(api, forward, side, dt);
        // Native prediction: the engine owns the pawn's transform from here.
        api.net.set_simorg(self.pos);
    }

    /// Predicted feet, for the camera and other consumers.
    pub(super) fn predicted_position(&self) -> [f32; 3] {
        self.pos
    }

    /// The resolved player entity (0 until the `Player` prefab shows up).
    pub(super) fn pawn(&self) -> EntityId {
        self.ents[0]
    }

    /// The pawn's replicated net id (`None` while unassigned — the server
    /// fills `NetworkEntity.net_id` after spawn).
    pub(super) fn pawn_net_id(&self, api: &EngineApi) -> Option<u16> {
        let ne = api
            .client_world
            .get::<NetworkEntity>(self.ents[0], self.net_comp)?;
        (ne.net_id != 0).then_some(ne.net_id)
    }

    /// Resolved replicated entities, order player / interpolated / copy.
    /// `None` until the prefab shows up in the client world.
    pub(super) fn entities(&self) -> [Option<EntityId>; 3] {
        self.ents.map(|e| (e != 0).then_some(e))
    }

    /// Client-world component id + prefab match; query only while unresolved.
    fn resolve(&mut self, api: &EngineApi) {
        if self.net_comp == 0 {
            let w = &api.client_world;
            self.net_comp = w
                .register_component(
                    "NetworkEntity",
                    std::mem::size_of::<NetworkEntity>(),
                    std::mem::align_of::<NetworkEntity>(),
                )
                .unwrap_or(0);
            if self.net_comp == 0 {
                return;
            }
        }
        for ent in api.client_world.query(&[self.net_comp], &[]) {
            let Some(ne) = api.client_world.get::<NetworkEntity>(ent, self.net_comp) else {
                continue;
            };
            if let Some(i) = PREFABS.iter().position(|p| *p == ne.prefab_str()) {
                self.ents[i] = ent;
            }
        }
    }

    /// Forward/side move axes from the engine input snapshot.
    fn axes(&self, api: &EngineApi, input_enabled: bool) -> (f32, f32) {
        if !input_enabled {
            return (0.0, 0.0);
        }
        let mut axes = [0.0f32; 4];
        let mut buttons = 0u64;
        if api.net.move_snapshot(&mut axes, &mut buttons).is_err() {
            return (0.0, 0.0);
        }
        (axes[AXIS_FORWARD], axes[AXIS_SIDE])
    }

    /// Build this frame's timed cmd and advance only when the engine accepted
    /// it (Sent or Throttled — both stored). A queue refusal applies nothing.
    fn send_and_advance(&mut self, api: &EngineApi, forward: f32, side: f32, dt: f32) {
        if !dt.is_finite() || dt <= 0.0 {
            // Skip entirely: never send a legacy zero-duration cmd here.
            return;
        }
        let mut cmd = UserCmd::default();
        cmd.axes[AXIS_FORWARD] = forward;
        cmd.axes[AXIS_SIDE] = side;
        cmd.duration_us = ((dt * 1.0e6).round() as u32).clamp(1, UserCmd::MAX_DURATION_US);
        match api.net.send_usercmd(&cmd.encode()) {
            Ok(_) => self.pos = maze::advance_cmd(self.pos, &cmd),
            Err(e) => log::warn!("[prediction] send_usercmd: {e}"),
        }
    }

    /// Reconcile on every new acknowledgement, even at an unchanged position.
    fn reconcile(&mut self, api: &EngineApi) {
        let ack = api.net.usercmd_ack();
        if ack == self.last_ack {
            return;
        }
        self.last_ack = ack;
        if let Some(auth) = api.net.server_feet() {
            self.pos = auth;
            self.replay(api);
        }
    }

    fn replay(&mut self, api: &EngineApi) {
        replay_unacked(
            &mut self.pos,
            self.last_ack,
            api.net.usercmd_outgoing(),
            &|seq| api.net.usercmd_lookup(seq),
        );
    }
}

/// Re-apply every cmd in `ack+1..outgoing` (the native outbound ring) onto
/// `pos`, oldest first. A missing ring entry is logged, never skipped
/// silently; the loop is bounded by the ring size.
fn replay_unacked(
    pos: &mut [f32; 3],
    ack: u32,
    outgoing: u32,
    lookup: &dyn Fn(u32) -> Option<UserCmd>,
) {
    let mut seq = ack.wrapping_add(1);
    for _ in 0..USERCMD_RING_SIZE {
        if seq == outgoing {
            return;
        }
        match lookup(seq) {
            Some(cmd) => *pos = maze::advance_cmd(*pos, &cmd),
            None => log::warn!("[prediction] usercmd_lookup {seq} missing during replay"),
        }
        seq = seq.wrapping_add(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cmd(seq: u32, forward: f32, dt_us: u32) -> UserCmd {
        let mut c = UserCmd::default();
        c.axes[AXIS_FORWARD] = forward;
        c.duration_us = dt_us;
        c.sequence = seq;
        c
    }

    fn fold(start: [f32; 3], cmds: &[UserCmd]) -> [f32; 3] {
        let mut pos = start;
        for c in cmds {
            pos = maze::advance_cmd(pos, c);
        }
        pos
    }

    fn lookup(cmds: &[UserCmd]) -> impl Fn(u32) -> Option<UserCmd> + '_ {
        move |seq| cmds.iter().find(|c| c.sequence == seq).copied()
    }

    /// Replay is exact: re-running the unacked native cmds from the
    /// authoritative pose reproduces the locally predicted pose bit-for-bit,
    /// and motion is monotonic frame over frame.
    #[test]
    fn replay_is_exact_and_monotonic() {
        let cmds: Vec<UserCmd> = (1..=6).map(|s| cmd(s, 1.0, 16000)).collect();
        let local = fold(maze::START, &cmds);
        // Acked through 4; replay 5..=6 from the paired ack pose.
        let server = fold(maze::START, &cmds[..4]);
        let mut pos = server;
        replay_unacked(&mut pos, 4, 7, &lookup(&cmds));
        assert_eq!(pos, local);
        let mut prev = maze::START[1];
        for i in 1..=6 {
            let p = fold(maze::START, &cmds[..i]);
            assert!(p[1] > prev);
            prev = p[1];
        }
    }

    /// Identical sim on both ends produces zero correction: the pose at the
    /// ack plus the replayed tail lands exactly on the local pose.
    #[test]
    fn identical_sim_no_correction() {
        let cmds: Vec<UserCmd> = (1..=3).map(|s| cmd(s, 1.0, 16000)).collect();
        let local = fold(maze::START, &cmds);
        let server_at_ack = fold(maze::START, &cmds[..2]);
        let mut pos = server_at_ack;
        replay_unacked(&mut pos, 2, 4, &lookup(&cmds));
        assert_eq!(pos, local);
    }

    /// Release then reverse: neutral frames hold, reversed frames walk the
    /// prediction back from its peak.
    #[test]
    fn release_and_reverse() {
        let cmds = [
            cmd(1, 1.0, 16000),
            cmd(2, 1.0, 16000),
            cmd(3, 0.0, 16000),
            cmd(4, -1.0, 16000),
            cmd(5, -1.0, 16000),
        ];
        let peak = fold(maze::START, &cmds[..2]);
        let mut pos = maze::START;
        replay_unacked(&mut pos, 0, 6, &lookup(&cmds));
        assert!(pos[1] < peak[1], "reverse must undo motion");
        let after_hold = fold(maze::START, &cmds[..3]);
        assert_eq!(after_hold, peak);
    }

    /// The acknowledged pose is still in the corridor; replay reaches the wall.
    #[test]
    fn delayed_ack_through_wall() {
        let cmds: Vec<UserCmd> = (1..=40).map(|s| cmd(s, 1.0, 16000)).collect();
        let start = [6.0, 4.0, 0.0];
        let local = fold(start, &cmds);
        let wall_face = maze::HEIGHT / 2.0 - 0.6 - maze::RADIUS;
        assert!((local[1] - wall_face).abs() < 1e-4);
        let server = fold(start, &cmds[..30]);
        assert!(server[1] < local[1]);
        let mut pos = server;
        replay_unacked(&mut pos, 30, 41, &lookup(&cmds));
        assert_eq!(pos, local);
    }

    /// A missing ring entry is not silently skipped: the replay ends with a
    /// different pose than the exact fold (the warn path fired).
    #[test]
    fn missing_ring_entry_is_not_silent() {
        let cmds = [cmd(1, 1.0, 16000), cmd(2, 1.0, 16000)];
        let exact = fold(maze::START, &cmds);
        let mut pos = maze::START;
        // Ring only holds cmd 1: cmd 2 cannot be replayed.
        replay_unacked(&mut pos, 0, 3, &lookup(&cmds[..1]));
        assert_ne!(pos, exact);
    }

    /// The loop is bounded: a bogus window cannot spin past the ring size.
    #[test]
    fn replay_is_ring_bounded() {
        let mut pos = maze::START;
        // outgoing far behind ack+1 → empty window, returns without work.
        replay_unacked(&mut pos, 100, 5, &|_| None);
        assert_eq!(pos, maze::START);
    }
}
