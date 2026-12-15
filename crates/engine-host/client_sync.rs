//! Listen-server replication: server tick → loopback / UDP → client world.

use crate::Host;

impl Host {
    #[cfg(feature = "client")]
    pub(crate) fn sync_client_world(&mut self) {
        if self.client_engine.is_none() {
            return;
        }

        let pawn = self.local_client_entity();
        if let Some(client) = self.client_engine.as_mut() {
            // Client-authoritative movement: the local pawn's transform is
            // always client-owned (the replicated position is a trailing
            // echo for other clients, never applied locally).
            client.local_sim.set_local_pawn(pawn, true);
            // Bridge `cl_interp` into the snapshot-interpolation clock.
            let delay = self.cvar.get_f32_or("cl_interp", 0.1).clamp(0.0, 0.25) as f64;
            // Snapshot arrivals use wall time, while cl_interp is in simulation seconds.
            if self.simulation_scale > 0.0 {
                deerpunk_engine_client::network::interp::set_delay(
                    delay / f64::from(self.simulation_scale),
                );
            }
        }

        {
            let _g = crate::system_profiler::scope("replicate.apply_s2c");
            self.drain_loopback_from_server();
        }

        self.flush_client_pending_albedo_slot();
    }

    #[cfg(not(feature = "client"))]
    pub(crate) fn sync_client_world(&mut self) {}

    #[cfg(feature = "client")]
    pub(crate) fn drain_loopback_from_server(&mut self) {
        use deerpunk_engine_common::network::protocol::SVC;
        for packet in self.loopback.receive_server_packets() {
            if packet.first() == Some(&(SVC::StreamIn as u8)) {
                log::info!("[host] loopback SVC StreamIn ({} bytes)", packet.len());
            }
            self.apply_local_s2c(&packet);
        }
    }

    #[cfg(feature = "client")]
    pub(crate) fn flush_client_pending_albedo_slot(&mut self) {
        let Some(client) = self.client_engine.as_ref() else {
            return;
        };
        let world = &client.world as *const deerpunk_engine_common::world::World;
        let s = unsafe { self.flush_pending_albedos_world(&*world) };
        if s != 0 {
            if let Some(client) = self.client_engine.as_mut() {
                client.last_atlas_slot = s;
            }
        }
    }
}
