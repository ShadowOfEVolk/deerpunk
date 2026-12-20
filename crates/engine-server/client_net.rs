//! Client UDP socket (connect + renet). Game wire = `CLC` / `SVC` bytes.

use std::net::SocketAddr;
use std::time::{Duration, Instant, SystemTime};

use deerpunk_engine_common::network::protocol::CLC;
use renet::{ConnectionConfig, DefaultChannel, RenetClient};
use renet_netcode::ClientAuthentication;

use crate::connect_auth;
use crate::net::NetHudStats;
use crate::server_net::PROTOCOL_ID;
use crate::udp_demux::DemuxClientTransport;

/// Measured link condition for the client HUD, independent of debug overlays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConnectionWarning {
    Poor { rtt_ms: f32, loss_percent: f32 },
    Lost,
}

#[derive(Default)]
struct LinkHealth {
    sampled: Option<Instant>,
    warning: Option<ConnectionWarning>,
    loss_percent: f32,
    congested: bool,
}

impl LinkHealth {
    fn sample(&mut self, rtt_ms: f32, loss_percent: f32, silence: Duration) {
        self.loss_percent = loss_percent;
        // Hysteresis keeps the warning stable around the thresholds.
        let (ping, loss) = if matches!(self.warning, Some(ConnectionWarning::Poor { .. })) {
            (90., 1.)
        } else {
            (120., 3.)
        };
        self.warning = if silence >= Duration::from_secs(3) {
            Some(ConnectionWarning::Lost)
        } else if silence >= Duration::from_secs(1) || rtt_ms >= ping || loss_percent >= loss {
            Some(ConnectionWarning::Poor {
                rtt_ms,
                loss_percent,
            })
        } else {
            None
        };
    }
}

struct ClientSession {
    addr: SocketAddr,
    id: u64,
    client: RenetClient,
    transport: DemuxClientTransport,
    health: LinkHealth,
}

/// Outbound connection to a remote server (not loopback).
#[derive(Default)]
pub struct ClientNet {
    session: Option<ClientSession>,
    pending: Option<connect_auth::TokenRequest>,
    pub auth: crate::auth::ClientAuth,
}

impl ClientNet {
    pub fn is_connected(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|s| s.client.is_connected())
    }

    /// Transport up (connecting or connected).
    pub fn is_active(&self) -> bool {
        self.session.is_some() || self.pending.is_some()
    }

    pub fn handle_challenge(
        &mut self,
        gamedir: &std::path::Path,
        challenge: &[u8],
    ) -> Result<(), String> {
        let connection = self.session.as_ref().map_or(0, |s| s.id);
        // Multiple local test clients can share game content without sharing an identity.
        let profile;
        let root = if let Some(value) = std::env::var_os("DEERPUNK_AUTH_PROFILE") {
            let index = value
                .to_str()
                .and_then(|s| s.parse::<u32>().ok())
                .ok_or("DEERPUNK_AUTH_PROFILE must be a numeric profile index")?;
            profile = gamedir.join("profiles").join(index.to_string());
            profile.as_path()
        } else {
            gamedir
        };
        self.auth.challenge(root, connection, challenge)
    }

    pub fn disconnect(&mut self) {
        self.pending = None;
        self.auth.cancel();
        if let Some(s) = &mut self.session {
            s.transport.disconnect();
        }
        self.session = None;
        log::info!("[net] client disconnected");
    }

    pub fn connect(&mut self, server_addr: SocketAddr) -> Result<(), String> {
        self.disconnect();
        self.pending = Some(connect_auth::TokenRequest::new(server_addr, false)?);
        Ok(())
    }

    /// Only a transport timeout after entering play initiates an automatic retry.
    /// A refusal, local disconnect or server kick is terminal.
    pub fn finish_disconnect(&mut self, was_playing: bool) -> bool {
        let Some(session) = self.session.as_ref().filter(|s| s.client.is_disconnected()) else {
            return false;
        };
        let addr = session.addr;
        let retry = was_playing && session.transport.timed_out();
        self.disconnect();
        if retry {
            log::info!("[net] connection timed out; reconnecting to {addr}");
            match connect_auth::TokenRequest::new(addr, true) {
                Ok(request) => self.pending = Some(request),
                Err(e) => log::warn!("[net] reconnect failed: {e}"),
            }
        }
        true
    }

    fn poll_token(&mut self) -> Result<(), String> {
        let Some(request) = self.pending.as_mut() else {
            return Ok(());
        };
        let Some(connect_token) = request.poll()? else {
            return Ok(());
        };
        let connect_auth::TokenRequest {
            socket,
            addr: server_addr,
            ..
        } = self.pending.take().unwrap();
        let current_time = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default();
        let id = connect_token.client_id;
        let authentication = ClientAuthentication::Secure { connect_token };
        let transport = DemuxClientTransport::new(current_time, authentication, socket)
            .map_err(|e| format!("DemuxClientTransport: {e}"))?;
        let client = RenetClient::new(ConnectionConfig::default());
        self.session = Some(ClientSession {
            addr: server_addr,
            id,
            client,
            transport,
            health: LinkHealth::default(),
        });
        log::info!("[net] secure handshake to {server_addr} protocol={PROTOCOL_ID:#x}");
        Ok(())
    }

    /// Apply extra round-trip latency, per-direction jitter and packet loss
    /// to the current UDP session only. Zeroes restore normal delivery.
    pub fn set_lag_simulation(&mut self, rtt_ms: f32, jitter_ms: f32, loss_percent: f32) {
        if let Some(s) = &mut self.session {
            s.transport
                .set_lag_simulation(rtt_ms, jitter_ms, loss_percent);
        }
    }

    /// No alert during the initial handshake or after an intentional disconnect.
    pub fn connection_warning(&self) -> Option<ConnectionWarning> {
        self.session.as_ref()?.health.warning
    }

    /// RTT (ms), measured loss (%) and unreliable queue pressure since the last sample.
    pub fn take_uplink_sample(&mut self) -> (f32, f32, bool) {
        let Some(s) = self.session.as_mut() else {
            return (0., 0., false);
        };
        (
            (s.client.rtt() * 1000.) as f32,
            s.health.loss_percent,
            std::mem::take(&mut s.health.congested),
        )
    }

    pub fn poll(&mut self, dt: Duration) -> Vec<Vec<u8>> {
        let mut inbound_s2c = Vec::new();
        if self.pending.is_some() {
            if let Err(e) = self.poll_token() {
                log::warn!("[net] connect failed: {e}");
                self.disconnect();
            }
        }
        let Some(s) = &mut self.session else {
            return inbound_s2c;
        };
        if s.client.is_disconnected() {
            return inbound_s2c;
        }
        s.client.update(dt);
        if let Err(e) = s.transport.update(dt, &mut s.client) {
            log::warn!("[net] client transport.update: {e}");
        }
        if s.client.is_disconnected() && s.health.sampled.is_some() {
            s.health.warning = Some(ConnectionWarning::Lost);
            return inbound_s2c;
        }
        if s.client.is_connected() {
            let now = Instant::now();
            if s.health
                .sampled
                .is_none_or(|last| now.duration_since(last) >= Duration::from_millis(250))
            {
                s.health.sampled = Some(now);
                s.health.sample(
                    (s.client.rtt() * 1000.) as f32,
                    (s.client.packet_loss() * 100.) as f32,
                    s.transport.receive_silence(),
                );
            }
            while let Some(msg) = s.client.receive_message(DefaultChannel::ReliableOrdered) {
                inbound_s2c.push(msg.to_vec());
            }
            while let Some(msg) = s.client.receive_message(DefaultChannel::Unreliable) {
                inbound_s2c.push(msg.to_vec());
            }
        }
        if let Err(e) = s.transport.send_packets(&mut s.client) {
            log::warn!("[net] client send_packets: {e}");
        }
        inbound_s2c
    }

    pub fn send_c2s(&mut self, packet: Vec<u8>) {
        let Some(s) = &mut self.session else {
            return;
        };
        if !s.client.is_connected() {
            return;
        }
        let cmd = packet.first().copied().unwrap_or(0);
        let ch = if cmd == CLC::UserCmd as u8 || cmd == CLC::Voice as u8 {
            DefaultChannel::Unreliable
        } else {
            DefaultChannel::ReliableOrdered
        };
        if matches!(ch, DefaultChannel::Unreliable)
            && !s
                .client
                .can_send_message(DefaultChannel::Unreliable, packet.len() + 1200)
        {
            s.health.congested = true;
        }
        s.client.send_message(ch, packet);
    }

    pub fn hud_stats(&self) -> NetHudStats {
        let Some(s) = &self.session else {
            return NetHudStats {
                role: "idle",
                connected: false,
                rtt_ms: 0.0,
                packet_loss: 0.0,
                bytes_in_per_sec: 0.0,
                bytes_out_per_sec: 0.0,
                remote_clients: 0,
            };
        };
        let connected = s.client.is_connected();
        let info = s.client.network_info();
        NetHudStats {
            role: if connected { "client" } else { "connecting" },
            connected,
            rtt_ms: (info.rtt * 1000.0) as f32,
            packet_loss: info.packet_loss as f32,
            bytes_in_per_sec: info.bytes_received_per_second,
            bytes_out_per_sec: info.bytes_sent_per_second,
            remote_clients: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn poor_link_recovers_without_flickering_and_silence_overrides_stale_rtt() {
        let mut health = LinkHealth::default();
        health.sample(20., 0., Duration::ZERO);
        assert_eq!(health.warning, None);
        for (ping, loss) in [(130., 0.), (100., 0.), (30., 4.)] {
            health.sample(ping, loss, Duration::ZERO);
            assert_eq!(
                health.warning,
                Some(ConnectionWarning::Poor {
                    rtt_ms: ping,
                    loss_percent: loss
                })
            );
        }
        health.sample(30., 0., Duration::ZERO);
        assert_eq!(health.warning, None);
        health.sample(30., 0., Duration::from_secs(1));
        assert!(matches!(
            health.warning,
            Some(ConnectionWarning::Poor { .. })
        ));
        health.sample(30., 0., Duration::from_secs(3));
        assert_eq!(health.warning, Some(ConnectionWarning::Lost));
        health.sample(30., 0., Duration::ZERO);
        assert_eq!(health.warning, None);
    }
}
