//! Poll [`ServerNet`] / [`ClientNet`] and LAN.

use deerpunk_engine_common::network::ClientSessionPhase;

use crate::Host;

deerpunk_engine_common::cvar_def!(
    "net_fakelag",
    "0",
    "Added UDP client round-trip latency in ms (0-5000), split equally between directions."
);
deerpunk_engine_common::cvar_def!(
    "net_fakejitter",
    "0",
    "Random per-direction UDP delay variation in +/- ms (0-1000), floored at zero delay."
);
deerpunk_engine_common::cvar_def!(
    "net_fakeloss",
    "0",
    "UDP client packet loss in percent per direction (0-100)."
);

deerpunk_engine_common::cvar_def!(
    "sv_tickrate",
    "60",
    "Server simulation ticks per second (fixed timestep).",
    deerpunk_engine_common::cvar_def::ARCHIVE
);

deerpunk_engine_common::cvar_def!(
    "sv_thread_profile",
    "1",
    "Log server ticks slower than 1.5x sv_tickrate budget (default on, throttled to ~5s).",
    deerpunk_engine_common::cvar_def::ARCHIVE
);

deerpunk_engine_common::cvar_def!(
    "cl_interp",
    "0.1",
    "Client snapshot-interpolation delay in seconds (0 = apply remote poses directly).",
    deerpunk_engine_common::cvar_def::ARCHIVE
);

deerpunk_engine_common::cvar_def!(
    "sv_aoi_radius",
    "64.0",
    "Area-of-interest radius (world units) for per-player entity replication. 0 = replicate everything.",
    deerpunk_engine_common::cvar_def::ARCHIVE
);

impl Host {
    /// Client render thread: remote UDP client only.
    #[cfg(feature = "client")]
    pub(crate) fn tick_net_client(&mut self, dt: f32) {
        // Net console queue: only the main client host may touch UDP client / forward to server thread.
        #[cfg(feature = "client")]
        if self.client_engine.is_some() {
            self.drain_pending_net_cmds();
        }
        #[cfg(not(feature = "client"))]
        self.drain_pending_net_cmds();
        let duration = std::time::Duration::from_secs_f32(dt.max(0.0));
        let s2c = self
            .client_engine
            .as_mut()
            .map(|c| {
                if c.network.is_connected() {
                    c.network.set_lag_simulation(
                        self.cvar.get_f32_or("net_fakelag", 0.0),
                        self.cvar.get_f32_or("net_fakejitter", 0.0),
                        self.cvar.get_f32_or("net_fakeloss", 0.0),
                    );
                }
                c.network.poll(duration)
            })
            .unwrap_or_default();

        if self
            .client_engine
            .as_ref()
            .is_some_and(|c| c.network.is_active())
            && self
                .client_engine
                .as_ref()
                .is_some_and(|c| c.network.is_connected())
        {
            if let Some(client) = self.client_engine.as_mut() {
                if client.join_phase == ClientSessionPhase::Idle {
                    client.join_phase = ClientSessionPhase::Init;
                    log::info!("[net] transport up → waiting init");
                }
            }
        }

        self.apply_remote_udp_s2c(&s2c);
    }

    #[cfg(feature = "client")]
    fn apply_remote_udp_s2c(&mut self, s2c: &[Vec<u8>]) {
        if s2c.is_empty() {
            return;
        }
        let Some(client) = self.client_engine.as_ref() else {
            return;
        };
        if !client.network.is_active() {
            return;
        }
        if client.demo_player.is_some() {
            return;
        }
        for packet in s2c {
            self.apply_local_s2c(packet);
        }
        self.flush_client_pending_albedo_slot();
    }
}
