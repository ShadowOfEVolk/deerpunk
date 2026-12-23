deerpunk_engine_common::cvar_def!(
    "sv_cheats",
    "0",
    "Allow cheat commands (noclip). 0=off, 1=on."
);

deerpunk_engine_common::cvar_def!(
    "ph_capsule_skin",
    "0.5",
    "Contact skin (target_distance) for swept capsule casts. \
     Smaller = tighter collision (voxel 1-unit scale), larger = air cushion (HL scale)."
);

deerpunk_engine_common::cvar_def!(
    "ph_gravity",
    "9",
    "World gravity magnitude along -Z in engine units/s² (HL-like scale; was \
     hard-coded 9.81 meter units). Applied live each sim tick."
);
deerpunk_engine_common::cvar_def!(
    "ph_length_unit",
    "1",
    "Rapier solver length_unit: engine units per meter. Scales solver epsilons \
     only; must be > 0."
);
deerpunk_engine_common::cvar_def!(
    "ph_solver_iterations",
    "2",
    "Rapier num_solver_iterations (>= 1)."
);
deerpunk_engine_common::cvar_def!(
    "ph_sleep_threshold",
    "0.2",
    "Rigid-body sleep threshold in engine units/s, translated to Rapier's \
     normalized scale via ph_length_unit."
);
deerpunk_engine_common::cvar_def!(
    "ph_stabilization_iterations",
    "1",
    "Rapier num_internal_stabilization_iterations (>= 1): small penetration-\
     stabilization pass per solver iteration. 2 resolves deep/stacked contacts \
     faster; cost grows linearly with contact count."
);
deerpunk_engine_common::cvar_def!(
    "ph_contact_frequency",
    "30",
    "Contact spring natural frequency (Hz) for dynamic-vs-dynamic pairs \
     (Rapier contact_softness). Higher = stiffer contacts."
);
deerpunk_engine_common::cvar_def!(
    "ph_contact_damping",
    "10",
    "Contact spring damping ratio for dynamic-vs-dynamic pairs. 1 = critically \
     damped (stiff, no overshoot); the Rapier default 10 is heavily overdamped \
     (loaded bodies sink deeper and recover slowly)."
);
deerpunk_engine_common::cvar_def!(
    "ph_static_contact_frequency",
    "60",
    "Contact spring natural frequency (Hz) for pairs against fixed world \
     geometry (Rapier static_contact_softness). Default is twice \
     ph_contact_frequency's default."
);
deerpunk_engine_common::cvar_def!(
    "ph_static_contact_damping",
    "10",
    "Contact spring damping ratio for pairs against fixed world geometry."
);
deerpunk_engine_common::cvar_def!(
    "ph_allowed_linear_error",
    "0",
    "Penetration slop in engine units: how much contact overlap the solver \
     leaves unresolved. 0 = Rapier default (normalized 0.005 x \
     ph_length_unit; 0.32 units at length_unit 64). Set well below 0.1 so \
     resting bodies do not visibly sink into floors."
);
deerpunk_engine_common::cvar_def!(
    "ph_max_penetration_correction_speed",
    "0",
    "Cap on the biased penetration push-out speed, engine units/s. 0 = Rapier \
     default (normalized 3.0 x ph_length_unit; 192 u/s at length_unit 64)."
);
deerpunk_engine_common::cvar_def!(
    "ph_prediction_distance",
    "0",
    "Speculative-contact margin in engine units: contacts are generated while \
     bodies are this far apart, so thin geometry is seen before tunneling. \
     0 = Rapier default (normalized 0.02 x ph_length_unit; 1.28 units at \
     length_unit 64). Too large wastes broad-phase pairs."
);

use std::sync::Arc;

use deerpunk_engine_common::network::field_apply::read_field;
use deerpunk_engine_common::network::field_path::FieldValue;
use deerpunk_engine_common::network::SlotPlayGate;
use deerpunk_engine_common::physics::{NullPhysics, PhysicsBackend, RapierPhysicsBackend};
use deerpunk_engine_common::property::PropertyId;
use deerpunk_engine_common::string_pool::StringPool;
use deerpunk_engine_common::world::World;

use crate::network::prefab_rep::{AoiSlot, ReplicationOutput};
use crate::network::ServerPrefabReplication;
use crate::players::PlayerConnections;
use crate::server_net::ServerNet;
use crate::ServerDll;

mod profile {
    pub struct Scope;
    impl Scope {
        #[inline]
        pub fn new(_name: &'static str) -> Self {
            Self
        }
    }
}

/// Server simulation + session (players, gamelib DLL, replication, LAN host).
pub struct ServerEngine {
    pub world: World,
    pub physics: Box<dyn PhysicsBackend>,
    pub(crate) initialized: bool,
    pub enabled: bool,
    pub players: PlayerConnections,
    pub dll: Option<ServerDll>,
    pub rep: ServerPrefabReplication,
    pub lan_map: String,
    /// Monotonic ids for `SoundPlay` / `SoundStop` (server authority).
    pub next_sound_id: u32,
    /// Slots allowed to send `UserCmd` after join init.
    pub slots_play: SlotPlayGate,
    pub network: ServerNet,
    /// Monotonic server sim tick (for UserCmdAck).
    pub sim_tick: u32,
    /// Accumulated simulation time while the server is enabled (seconds).
    pub sim_time_secs: f64,
    /// Queued `CLC::ClientCommand` lines per player slot (drained by server gamelib).
    pub pending_client_commands: std::collections::VecDeque<(u32, String)>,
    /// Validated `CLC::Voice` frames `(slot, sequence, opus)` bounded here,
    /// routed by the gamelib via `v1:voice:receive`. Oldest dropped when the
    /// game falls behind — voice is lossy by design.
    pub voice_incoming: std::collections::VecDeque<(u32, u32, Vec<u8>)>,
    /// Paced blob send queues per player slot (`SVC::BlobChunk` emission).
    pub blob_out: std::collections::HashMap<u32, deerpunk_engine_common::network::blob::BlobSender>,
    /// Per-source blob reassembly for `CLC::BlobChunk`.
    pub blob_asm:
        std::collections::HashMap<u32, deerpunk_engine_common::network::blob::BlobAssembler>,
    /// Completed blobs awaiting the server gamelib, aggregate-bounded.
    pub blob_ready: deerpunk_engine_common::network::blob::BlobReadyQueue,
}

impl ServerEngine {
    pub fn new() -> Self {
        Self::with_strings(Arc::default())
    }

    /// Construct a live server using the host's string pool.
    pub fn with_strings(strings: Arc<StringPool>) -> Self {
        Self {
            world: World::new(),
            physics: Box::new(NullPhysics),
            initialized: false,
            enabled: false,
            players: PlayerConnections::default(),
            dll: None,
            rep: ServerPrefabReplication::with_strings(strings),
            lan_map: String::new(),
            next_sound_id: 1,
            slots_play: SlotPlayGate::default(),
            network: ServerNet::default(),
            sim_tick: 0,
            sim_time_secs: 0.0,
            pending_client_commands: Default::default(),
            voice_incoming: Default::default(),
            blob_out: Default::default(),
            blob_asm: Default::default(),
            blob_ready: Default::default(),
        }
    }

    /// Drop all blob transport state for one slot (disconnect).
    pub fn blob_reset_slot(&mut self, slot: u32) {
        self.blob_out.remove(&slot);
        self.blob_asm.remove(&slot);
        self.blob_ready.retain(|owner| owner != slot);
    }

    pub fn initialize(&mut self, _gamedir: impl AsRef<std::path::Path>) -> Result<(), String> {
        if self.initialized {
            return Err("Engine already initialized".to_string());
        }
        let mut backend = Box::new(RapierPhysicsBackend::new());
        if !backend.init() {
            return Err("physics backend init failed".into());
        }
        backend.attach_ecs(&self.world);
        self.physics = backend;
        self.initialized = true;
        Ok(())
    }

    /// Latch a map's player capacity before listening. Listen maps reserve slot 0
    /// for the in-process client even before it joins; dedicated maps do not.
    pub fn configure_player_slots(&mut self, max_players: u32, reserve_local: bool) {
        self.network
            .configure_player_slots(max_players, reserve_local);
    }

    /// Total slots on this map, including the local seat on a listen map.
    pub fn max_players(&self) -> u32 {
        self.network.max_players()
    }

    pub fn set_enabled(&mut self, on: bool) {
        self.enabled = on;
        if !on {
            self.sim_time_secs = 0.0;
            self.pending_client_commands.clear();
            self.voice_incoming.clear();
            // Map change / shutdown: blob transports never survive a map.
            self.blob_out.clear();
            self.blob_asm.clear();
            self.blob_ready.clear();
        }
        log::info!("[server] world enabled={on}");
    }

    /// Prefab replication tick with AOI gating → per-slot classified SVC payloads.
    ///
    /// `radius`: AOI radius in world units (≤ 0 disables gating). Anchors come
    /// from each player's pawn `TransformComponent.position`.
    pub fn replication_packets_aoi(&mut self, radius: f32) -> ReplicationOutput {
        if !self.enabled {
            return ReplicationOutput::default();
        }
        // Join has stages auth → init → play: a connected-but-not-play slot
        // receives nothing from the per-tick path (its world state comes
        // exclusively from the join bundle: defs → gamelib phases → snapshot
        // → InitDone). Staging only play slots also keeps the replication
        // systems from binding entities or draining dirty marks on behalf of
        // a slot that cannot receive the result yet.
        let mut slots = Vec::new();
        for p in self
            .players
            .list()
            .iter()
            .filter(|p| self.slots_play.is_ready(p.slot))
        {
            // Register the pawn for the PVS exemption (own pawn always
            // relevant) before the replication systems run.
            self.rep.visibility.set_pawn(p.slot, p.entity);
            slots.push(AoiSlot {
                slot: p.slot,
                anchor: p.entity.and_then(|entity| {
                    match read_field(&self.world, entity, PropertyId::TRANSFORM_POSITION) {
                        Some(FieldValue::Vec3(pos)) => Some(pos),
                        _ => None,
                    }
                }),
            });
        }
        if slots.is_empty() {
            // No slot in play: run nothing at all. Binding / baseline / dirty
            // bookkeeping stays untouched so the next join snapshot (which
            // streams full state and absorbs pending dirty marks) stays the
            // single authoritative first delivery.
            return ReplicationOutput::default();
        }
        // Staged slots feed the replication systems; the two run in order
        // (spawn gate → hot deltas) and accumulate packets.
        self.rep.stage_aoi(&slots, radius);
        self.rep.run_systems(&self.world);
        self.rep.take_output()
    }

    pub fn on_udp_player_disconnected(&mut self, slot: u32) {
        self.pending_client_commands
            .retain(|(owner, _)| *owner != slot);
        self.voice_incoming.retain(|(owner, _, _)| *owner != slot);
        self.blob_reset_slot(slot);
        self.slots_play.remove(slot);
        self.rep.visibility.remove_player(slot);
        self.players.disconnect_slot(slot);
    }

    pub fn frame(&mut self, delta_time: f32) -> Result<(), String> {
        if !self.initialized {
            return Err("Engine not initialized".to_string());
        }
        if !self.enabled {
            return Ok(());
        }
        {
            let _g = profile::Scope::new("server.ecs");
            self.world.simulate(delta_time);
            // Deferred pawn destruction can precede respawn by one tick.
            self.players.retain_entities(|id| self.world.is_alive(id));
        }
        {
            let _g = profile::Scope::new("server.physics");
            self.physics.advance(&self.world, delta_time);
        }
        Ok(())
    }

    pub fn shutdown(&mut self) {
        if self.initialized {
            self.physics.shutdown();
            self.initialized = false;
            self.enabled = false;
        }
    }
}

impl Default for ServerEngine {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn queued_commands_never_follow_a_reused_slot_or_map() {
        let mut server = ServerEngine::new();
        server.players.connect_remote(1, "player1");
        server
            .pending_client_commands
            .extend([(1, "drop".into()), (2, "use".into())]);
        server.on_udp_player_disconnected(1);
        server.players.connect_remote(1, "player1");
        assert_eq!(
            server.pending_client_commands.front(),
            Some(&(2, "use".into()))
        );
        server.set_enabled(false);
        assert!(server.pending_client_commands.is_empty());
    }

    #[test]
    fn deferred_despawn_unbinds_only_the_dead_pawn_before_replication() {
        let mut server = ServerEngine::new();
        server.initialized = true;
        server.enabled = true;
        let pawn = server.world.spawn();
        let other = server.world.spawn();
        server.players.connect_local("local");
        server.players.connect_remote(1, "remote");
        server.players.set_entity(0, pawn);
        server.players.set_entity(1, other);
        server.world.destroy_deferred(pawn);
        server.frame(1.0 / 30.0).unwrap();
        assert_eq!(server.players.get(0).unwrap().entity, None);
        assert_eq!(server.players.get(1).unwrap().entity, Some(other));
    }
}
