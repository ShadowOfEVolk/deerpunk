//! Client UDP socket (connect + renet). Game wire = `CLC` / `SVC` bytes.

use std::net::{SocketAddr, UdpSocket};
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
    client: RenetClient,
    transport: DemuxClientTransport,
    health: LinkHealth,
}

/// Outbound connection to a remote server (not loopback).
#[derive(Default)]
pub struct ClientNet {
    session: Option<ClientSession>,
}

impl ClientNet {
    pub fn is_connected(&self) -> bool {
        self.session
            .as_ref()
            .is_some_and(|s| s.client.is_connected())
    }

    /// Transport up (connecting or connected).
    pub fn is_active(&self) -> bool {
        self.session.is_some()
    }

    pub fn disconnect(&mut self) {
        if let Some(s) = &mut self.session {
            s.transport.disconnect();
        }
        self.session = None;
        log::info!("[net] client disconnected");
    }

    pub fn connect(&mut self, server_addr: SocketAddr) -> Result<(), String> {
        self.disconnect();
        let bind: SocketAddr = if server_addr.is_ipv4() {
            "0.0.0.0:0".parse().unwrap()
        } else {
            "[::]:0".parse().unwrap()
        };
        let socket = UdpSocket::bind(bind).map_err(|e| format!("bind: {e}"))?;
        socket
            .set_nonblocking(true)
            .map_err(|e| format!("nonblocking: {e}"))?;
        let current_time = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default();
        let client_id = current_time.as_millis() as u64;
        log::info!("[net] connect challenge → {server_addr} client_id={client_id}");
        let connect_token =
            connect_auth::fetch_connect_token_on_socket(&socket, server_addr, client_id)?;
        let authentication = ClientAuthentication::Secure { connect_token };
        let transport = DemuxClientTransport::new(current_time, authentication, socket)
            .map_err(|e| format!("DemuxClientTransport: {e}"))?;
        let client = RenetClient::new(ConnectionConfig::default());
        self.session = Some(ClientSession {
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
        let Some(s) = &mut self.session else {
            return inbound_s2c;
        };
        // A timed-out session stays visible until disconnect or reconnect.
        // Don't retry the dead transport and log the same error every frame.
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
