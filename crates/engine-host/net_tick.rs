//! Poll [`ServerNet`] / [`ClientNet`] and LAN.

use deerpunk_engine_common::cvar::CvarSystem;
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

pub(crate) const SV_TICKRATE: &str = "sv_tickrate";
pub(crate) const SV_MAX_CATCHUP_TICKS: &str = "sv_maxcatchupticks";
pub(crate) const SV_MAX_CATCHUP_MS: &str = "sv_maxcatchupms";

deerpunk_engine_common::cvar_def!(
    SV_MAX_CATCHUP_TICKS,
    "2",
    "Maximum extra fixed simulation steps per wake (0 disables catch-up).",
    deerpunk_engine_common::cvar_def::ARCHIVE
);

deerpunk_engine_common::cvar_def!(
    SV_MAX_CATCHUP_MS,
    "200",
    "Maximum missed simulation time in ms. On overflow retain only recent timed input (0 keeps the latest sample).",
    deerpunk_engine_common::cvar_def::ARCHIVE
);

deerpunk_engine_common::cvar_def!(
    SV_TICKRATE,
    "60",
    "Server ticks per second: >= 1 for fixed steps, 0 for unlimited ticks with measured elapsed time.",
    deerpunk_engine_common::cvar_def::ARCHIVE
);

pub(crate) fn parse_tickrate(value: &str) -> Option<f64> {
    let rate = value.parse::<f64>().ok()?;
    if rate == 0.0 {
        // A tiny nonzero value underflowing to zero must not uncap the server.
        let mantissa = value.split(['e', 'E']).next()?;
        return (!mantissa.bytes().any(|b| matches!(b, b'1'..=b'9'))).then_some(0.0);
    }
    // A fixed deadline must be at least one nanosecond apart.
    (1.0..=1e9).contains(&rate).then_some(rate)
}

pub(crate) fn server_tickrate(cvar: &CvarSystem) -> f64 {
    cvar.with_string(SV_TICKRATE, parse_tickrate)
        .flatten()
        .unwrap_or(60.0)
}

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
    #[cfg(feature = "client")]
    pub(crate) fn send_auth_proof(&mut self) {
        let Some(client) = self.client_engine.as_mut() else {
            return;
        };
        let Some(body) = client.network.auth.take_proof() else {
            return;
        };
        let packet = deerpunk_engine_server::server_net::auth_frame(body);
        if client.network.is_active() {
            client.network.send_c2s(packet);
        } else {
            self.loopback.send_client_packet(packet);
        }
    }

    #[cfg(feature = "client")]
    pub(crate) fn tick_net_client(&mut self, dt: f32) {
        if self.client_engine.is_some() {
            self.drain_pending_net_cmds();
        }
        // External providers can complete asynchronously between network ticks.
        self.send_auth_proof();
        let duration = std::time::Duration::from_secs_f32(dt.max(0.0));
        let s2c = self
            .client_engine
            .as_mut()
            .map(|c| {
                if c.lan_browser.poll() {
                    c.publish_lan_servers();
                }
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

        if let Some(client) = self.client_engine.as_mut() {
            if client
                .network
                .finish_disconnect(client.join_phase == ClientSessionPhase::Play)
            {
                self.disconnect_local_client();
                self.flush_client_scene();
                return;
            }
            if client.network.is_connected() && client.join_phase == ClientSessionPhase::Idle {
                client.join_phase = ClientSessionPhase::Init;
                log::info!("[net] transport up, waiting for authentication");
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
