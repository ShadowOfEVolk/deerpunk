//! Server UDP socket (bind + renet host). Game wire = `CLC` / `SVC` bytes.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::time::{Duration, SystemTime};

use deerpunk_engine_common::network::lan::{LanAdvertiseState, DEFAULT_GAME_PORT};
use deerpunk_engine_common::network::protocol::SVC;
use renet::{ClientId, ConnectionConfig, DefaultChannel, RenetServer, ServerEvent};
use renet_netcode::{ServerAuthentication, ServerConfig, NETCODE_KEY_BYTES};

use crate::connect_auth;
use crate::net::NetHudStats;
use crate::udp_demux::DemuxServerTransport;

pub const PROTOCOL_ID: u64 = 0x4445_4552_5055_4e4b;
pub const DEFAULT_PORT: u16 = DEFAULT_GAME_PORT;
const MAX_PLAYERS: u32 = 16;

fn channel_for_svc(cmd: u8) -> DefaultChannel {
    if cmd == SVC::NetDelta as u8 || cmd == SVC::Voice as u8 {
        DefaultChannel::Unreliable
    } else {
        DefaultChannel::ReliableOrdered
    }
}

struct HostSession {
    server: RenetServer,
    transport: DemuxServerTransport,
    client_slots: HashMap<ClientId, u32>,
    private_key: [u8; NETCODE_KEY_BYTES],
    public_addresses: Vec<SocketAddr>,
}

/// Listen / dedicated: one bound UDP socket, remote clients over renet.
pub struct ServerNet {
    host: Option<HostSession>,
    max_players: u32,
    first_remote_slot: u32,
    pub pending_player_connect: Vec<u32>,
    pub pending_player_disconnect: Vec<u32>,
    public_address_extra: Vec<SocketAddr>,
    last_listen_bind: Option<SocketAddr>,
    last_private_key: Option<[u8; NETCODE_KEY_BYTES]>,
}

impl Default for ServerNet {
    fn default() -> Self {
        Self {
            host: None,
            max_players: MAX_PLAYERS,
            first_remote_slot: 0,
            pending_player_connect: Vec::new(),
            pending_player_disconnect: Vec::new(),
            public_address_extra: Vec::new(),
            last_listen_bind: None,
            last_private_key: None,
        }
    }
}

impl ServerNet {
    pub(crate) fn configure_player_slots(&mut self, max_players: u32, reserve_local: bool) {
        assert!((1..=MAX_PLAYERS).contains(&max_players));
        let first_remote_slot = u32::from(reserve_local);
        assert!(
            !self.is_listening()
                || (self.max_players, self.first_remote_slot) == (max_players, first_remote_slot),
            "stop the UDP listener before changing player capacity"
        );
        self.max_players = max_players;
        self.first_remote_slot = first_remote_slot;
    }

    pub(crate) fn max_players(&self) -> u32 {
        self.max_players
    }

    pub fn is_listening(&self) -> bool {
        self.host.is_some()
    }

    pub fn disconnect(&mut self) {
        if let Some(mut h) = self.host.take() {
            h.transport.disconnect_all(&mut h.server);
            let pending_connects = &self.pending_player_connect;
            self.pending_player_disconnect.extend(
                h.client_slots
                    .into_values()
                    .filter(|slot| !pending_connects.contains(slot)),
            );
        }
        self.pending_player_connect.clear();
        log::info!("[net] server disconnected");
    }

    fn merged_public_addresses(&self, bind: SocketAddr) -> Vec<SocketAddr> {
        let mut v = connect_auth::listen_public_addresses(bind);
        for a in &self.public_address_extra {
            if !v.contains(a) {
                v.push(*a);
            }
        }
        v
    }

    pub fn listen(
        &mut self,
        addr: SocketAddr,
        private_key: [u8; NETCODE_KEY_BYTES],
    ) -> Result<(), String> {
        self.disconnect();
        let socket = deerpunk_engine_common::network::lan::bind_reuse_broadcast(addr.port())?;
        let port = socket
            .local_addr()
            .map_err(|e| format!("listen address: {e}"))?
            .port();
        let addr = SocketAddr::new(addr.ip(), port);
        let public_addresses = self.merged_public_addresses(addr);
        self.last_listen_bind = Some(addr);
        self.last_private_key = Some(private_key);
        let current_time = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap_or_default();
        let server_config = ServerConfig {
            current_time,
            max_clients: (self.max_players - self.first_remote_slot) as usize,
            protocol_id: PROTOCOL_ID,
            public_addresses: public_addresses.clone(),
            authentication: ServerAuthentication::Secure { private_key },
        };
        let transport = DemuxServerTransport::new(server_config, socket, port)
            .map_err(|e| format!("DemuxServerTransport: {e}"))?;
        let server = RenetServer::new(ConnectionConfig::default());
        log::info!(
            "[net] listening on {addr} protocol={PROTOCOL_ID:#x} public={:?}",
            public_addresses
        );
        self.host = Some(HostSession {
            server,
            transport,
            client_slots: HashMap::new(),
            private_key,
            public_addresses,
        });
        Ok(())
    }

    /// Returns whether the listener was replaced, invalidating packets from the old socket.
    pub fn apply_need_public_addr(&mut self, addr: SocketAddr) -> bool {
        if self.public_address_extra.contains(&addr) {
            return false;
        }
        self.public_address_extra.push(addr);
        if let (Some(bind), Some(key)) = (self.last_listen_bind, self.last_private_key) {
            log::info!("[connect_auth] re-listen with public addr {addr}");
            if let Err(e) = self.listen(bind, key) {
                log::error!("[net] re-listen failed: {e}");
            }
            return true;
        }
        false
    }

    pub fn listen_port(&self) -> Option<u16> {
        self.host
            .as_ref()
            .and_then(|h| h.transport.addresses().first().map(|a| a.port()))
    }

    pub fn poll(
        &mut self,
        dt: Duration,
        existing_slots: &[u32],
        lan_reply: Option<&LanAdvertiseState>,
    ) -> (Vec<(u32, Vec<u8>)>, Option<SocketAddr>) {
        let mut inbound_c2s = Vec::new();
        let mut need_public = None;
        let Some(h) = &mut self.host else {
            return (inbound_c2s, need_public);
        };

        h.server.update(dt);
        match h.transport.update(
            dt,
            &mut h.server,
            &h.private_key,
            &h.public_addresses,
            lan_reply,
        ) {
            Ok(n) => need_public = n,
            Err(e) => log::warn!("[net] server transport.update: {e}"),
        }

        let mut connects = Vec::new();
        while let Some(event) = h.server.get_event() {
            match event {
                ServerEvent::ClientConnected { client_id } => connects.push(client_id),
                ServerEvent::ClientDisconnected { client_id, reason } => {
                    if let Some(slot) = h.client_slots.remove(&client_id) {
                        self.pending_player_disconnect.push(slot);
                        log::info!(
                            "[net] remote client {client_id} disconnected slot={slot}: {reason}"
                        );
                    }
                }
            }
        }
        for client_id in connects {
            if !h.server.is_connected(client_id) || h.client_slots.contains_key(&client_id) {
                continue;
            }
            // The host applies leaves before joins, so a slot released this tick is free.
            let slot = (self.first_remote_slot..self.max_players).find(|slot| {
                !h.client_slots.values().any(|used| used == slot)
                    && (!existing_slots.contains(slot)
                        || self.pending_player_disconnect.contains(slot))
            });
            let Some(slot) = slot else {
                h.server.disconnect(client_id);
                log::info!("[net] remote client {client_id} rejected: no free player slot");
                continue;
            };
            h.client_slots.insert(client_id, slot);
            self.pending_player_connect.push(slot);
            log::info!("[net] remote client {client_id} → slot={slot}");
        }

        for client_id in h.server.clients_id() {
            let Some(&slot) = h.client_slots.get(&client_id) else {
                continue;
            };
            while let Some(msg) = h
                .server
                .receive_message(client_id, DefaultChannel::Unreliable)
            {
                inbound_c2s.push((slot, msg.to_vec()));
            }
            while let Some(msg) = h
                .server
                .receive_message(client_id, DefaultChannel::ReliableOrdered)
            {
                inbound_c2s.push((slot, msg.to_vec()));
            }
        }

        h.transport.send_packets(&mut h.server);
        (inbound_c2s, need_public)
    }

    pub fn broadcast_s2c(&mut self, packets: &[Vec<u8>]) {
        let Some(h) = &mut self.host else {
            return;
        };
        for packet in packets {
            let Some(&cmd) = packet.first() else {
                continue;
            };
            h.server
                .broadcast_message(channel_for_svc(cmd), packet.clone());
        }
    }

    pub fn send_s2c_to_slot(&mut self, slot: u32, packets: &[Vec<u8>]) {
        let Some(h) = &mut self.host else {
            return;
        };
        let Some((&client_id, _)) = h.client_slots.iter().find(|(_, s)| **s == slot) else {
            return;
        };
        for packet in packets {
            let Some(&cmd) = packet.first() else {
                continue;
            };
            h.server
                .send_message(client_id, channel_for_svc(cmd), packet.clone());
        }
    }

    pub fn hud_stats(&self) -> NetHudStats {
        let Some(h) = &self.host else {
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
        let ids = h.server.clients_id();
        let mut rtt = 0.0f64;
        let mut loss = 0.0f64;
        let mut bin = 0.0f64;
        let mut bout = 0.0f64;
        let mut n = 0u32;
        for id in ids {
            if let Ok(info) = h.server.network_info(id) {
                rtt += info.rtt;
                loss += info.packet_loss;
                bin += info.bytes_received_per_second;
                bout += info.bytes_sent_per_second;
                n += 1;
            }
        }
        if n > 0 {
            rtt /= n as f64;
            loss /= n as f64;
        }
        NetHudStats {
            role: "host",
            connected: true,
            rtt_ms: (rtt * 1000.0) as f32,
            packet_loss: loss as f32,
            bytes_in_per_sec: bin,
            bytes_out_per_sec: bout,
            remote_clients: n,
        }
    }

    pub fn remote_slot_debug(&self) -> Vec<(u32, String)> {
        let Some(h) = &self.host else {
            return Vec::new();
        };
        h.client_slots
            .iter()
            .map(|(cid, slot)| {
                let addr = h
                    .transport
                    .client_addr(*cid)
                    .map(|a| a.to_string())
                    .unwrap_or_else(|| "?".into());
                (*slot, addr)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use renet::RenetClient;
    use renet_netcode::{ClientAuthentication, ConnectToken};
    use std::net::UdpSocket;

    use crate::{udp_demux::DemuxClientTransport, ServerEngine};

    const KEY: [u8; NETCODE_KEY_BYTES] = [42; NETCODE_KEY_BYTES];
    // Advance past netcode's packet-send interval without sleeping.
    const STEP: Duration = Duration::from_millis(300);

    fn listen(server: &mut ServerEngine) -> SocketAddr {
        server
            .network
            .listen(([127, 0, 0, 1], 0).into(), KEY)
            .unwrap();
        ([127, 0, 0, 1], server.network.listen_port().unwrap()).into()
    }

    fn poll(server: &mut ServerEngine) {
        // Loopback delivery is asynchronous on macOS, even on the same thread.
        std::thread::sleep(Duration::from_millis(2));
        let slots = server.players.slots();
        server.network.poll(STEP, &slots, None);
        for slot in std::mem::take(&mut server.network.pending_player_disconnect) {
            server.on_udp_player_disconnected(slot);
        }
        for slot in std::mem::take(&mut server.network.pending_player_connect) {
            server.on_udp_player_connected(slot);
        }
        std::thread::sleep(Duration::from_millis(2));
    }

    fn client(addr: SocketAddr, id: ClientId) -> (DemuxClientTransport, RenetClient) {
        let socket = UdpSocket::bind("127.0.0.1:0").unwrap();
        let time = SystemTime::now()
            .duration_since(SystemTime::UNIX_EPOCH)
            .unwrap();
        let connect_token =
            ConnectToken::generate(time, PROTOCOL_ID, 300, id, 15, vec![addr], None, &KEY).unwrap();
        let transport =
            DemuxClientTransport::new(time, ClientAuthentication::Secure { connect_token }, socket)
                .unwrap();
        (transport, RenetClient::new(ConnectionConfig::default()))
    }

    fn join(
        server: &mut ServerEngine,
        addr: SocketAddr,
        id: ClientId,
    ) -> (DemuxClientTransport, RenetClient) {
        let (mut transport, mut client) = client(addr, id);
        for _ in 0..8 {
            poll(server);
            if transport.update(STEP, &mut client).is_err() || client.is_connected() {
                break;
            }
        }
        (transport, client)
    }

    #[test]
    fn simulated_ping_delays_a_udp_round_trip() {
        let mut server = ServerEngine::new();
        server.configure_player_slots(1, false);
        let addr = listen(&mut server);
        let (mut transport, mut client) = join(&mut server, addr, 1);
        assert!(client.is_connected());
        transport.set_lag_simulation(100., 0., 0.);
        let step = Duration::from_millis(2);
        let start = std::time::Instant::now();
        client.send_message(DefaultChannel::Unreliable, b"ping".to_vec());
        transport.send_packets(&mut client).unwrap();
        let slots = server.players.slots();
        let mut sent = None;
        loop {
            assert!(start.elapsed() < Duration::from_secs(2), "no UDP echo");
            let (packets, _) = server.network.poll(step, &slots, None);
            for (slot, packet) in packets {
                assert_eq!(packet, b"ping");
                assert!(start.elapsed() >= Duration::from_millis(50));
                sent = Some(std::time::Instant::now());
                server
                    .network
                    .send_s2c_to_slot(slot, &[vec![SVC::Voice as u8, 42]]);
            }
            client.update(step);
            transport.update(step, &mut client).unwrap();
            transport.send_packets(&mut client).unwrap();
            if let Some(echo) = client.receive_message(DefaultChannel::Unreliable) {
                assert_eq!(&echo[..], &[SVC::Voice as u8, 42]);
                assert!(sent.unwrap().elapsed() >= Duration::from_millis(50));
                break;
            }
            std::thread::sleep(step);
        }
    }

    #[test]
    fn transport_enforces_listen_and_dedicated_map_capacities() {
        for max_players in [1, 2, 4] {
            for reserve_local in [false, true] {
                let mut server = ServerEngine::new();
                server.configure_player_slots(max_players, reserve_local);
                let addr = listen(&mut server);
                let first = u32::from(reserve_local);
                let mut remotes = Vec::new();
                for slot in first..max_players {
                    let (transport, client) = join(&mut server, addr, u64::from(slot));
                    assert!(client.is_connected(), "slot {slot} should accept a client");
                    let expected = transport.client_addr().unwrap().to_string();
                    assert!(server
                        .network
                        .remote_slot_debug()
                        .contains(&(slot, expected)));
                    remotes.push(transport);
                }
                let (_, overflow) = join(&mut server, addr, u64::from(max_players));
                assert!(
                    overflow.is_disconnected(),
                    "the transport must refuse a full map"
                );

                // The first remote arrived before the local client, but could not take its slot.
                if reserve_local {
                    assert_eq!(server.players.connect_local("local").unwrap().slot, 0);
                }
                assert_eq!(server.players.list().len(), max_players as usize);

                if let Some(transport) = remotes.first_mut() {
                    transport.disconnect();
                    poll(&mut server);
                    assert!(server.players.get(first).is_none());
                    let (transport, client) = join(&mut server, addr, u64::from(max_players + 1));
                    assert!(client.is_connected());
                    let expected = transport.client_addr().unwrap().to_string();
                    assert!(server
                        .network
                        .remote_slot_debug()
                        .contains(&(first, expected)));
                    assert_eq!(server.players.list().len(), max_players as usize);
                }
            }
        }
    }

    #[test]
    fn transport_reuses_a_slot_when_leave_and_join_arrive_together() {
        let mut server = ServerEngine::new();
        server.configure_player_slots(4, true);
        let addr = listen(&mut server);
        let (mut departing, old_client) = join(&mut server, addr, 1);
        assert!(old_client.is_connected());
        let (mut replacement, mut new_client) = client(addr, 2);
        replacement.update(STEP, &mut new_client).unwrap();
        poll(&mut server);
        departing.disconnect();
        replacement.update(STEP, &mut new_client).unwrap();
        poll(&mut server);
        let expected = replacement.client_addr().unwrap().to_string();
        assert_eq!(server.network.remote_slot_debug(), [(1, expected)]);
        assert!(server.players.get(1).is_some());
    }

    #[test]
    fn transport_rebind_releases_old_slots_and_keeps_map_capacity() {
        let mut server = ServerEngine::new();
        server.configure_player_slots(2, true);
        let addr = listen(&mut server);
        let (_old_transport, old_client) = join(&mut server, addr, 1);
        assert!(old_client.is_connected());
        assert!(server
            .network
            .apply_need_public_addr(([127, 0, 0, 2], addr.port()).into()));
        poll(&mut server);
        assert!(server.players.get(1).is_none());
        let (_new_transport, new_client) = join(&mut server, addr, 2);
        assert!(new_client.is_connected());
        let (_, overflow) = join(&mut server, addr, 3);
        assert!(overflow.is_disconnected());
    }
}

pub fn is_connect_to_local_listen(addr: SocketAddr, listen_port: u16) -> bool {
    if addr.port() != listen_port {
        return false;
    }
    match addr.ip() {
        IpAddr::V4(v4) => v4.is_loopback(),
        IpAddr::V6(v6) => v6.is_loopback(),
    }
}

pub fn parse_addr(s: &str, default_port: u16) -> Result<SocketAddr, String> {
    let s = s.trim();
    if s.is_empty() {
        return Err("empty address".into());
    }
    if let Ok(addr) = s.parse::<SocketAddr>() {
        return Ok(addr);
    }
    if let Some((host, port)) = s.rsplit_once(':') {
        let port: u16 = port.parse().map_err(|_| format!("bad port in '{s}'"))?;
        format!("{host}:{port}")
            .parse()
            .map_err(|e| format!("bad addr '{s}': {e}"))
    } else {
        format!("{s}:{default_port}")
            .parse()
            .map_err(|e| format!("bad addr '{s}': {e}"))
    }
}
