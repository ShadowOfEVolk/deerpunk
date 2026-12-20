//! Server UDP socket (bind + renet host). Game wire = `CLC` / `SVC` bytes.

use std::collections::HashMap;
use std::net::{IpAddr, SocketAddr};
use std::time::{Duration, SystemTime};

use deerpunk_engine_api::auth::AuthId;
use deerpunk_engine_common::network::lan::{LanAdvertiseState, DEFAULT_GAME_PORT};
use deerpunk_engine_common::network::protocol::SVC;
use renet::{ClientId, ConnectionConfig, DefaultChannel, RenetServer, ServerEvent};
use renet_netcode::{ServerAuthentication, ServerConfig, NETCODE_KEY_BYTES};

use crate::connect_auth;
use crate::net::NetHudStats;
use crate::udp_demux::DemuxServerTransport;

/// DEERPUN3 requires proof of identity before the field dictionary and join.
pub const PROTOCOL_ID: u64 = 0x4445_4552_5055_4e33;
/// Private transport envelope, never part of a game packet or demo.
pub const AUTH_FRAME: u8 = 0xff;

pub fn auth_frame(mut body: Vec<u8>) -> Vec<u8> {
    body.insert(0, AUTH_FRAME);
    body
}

pub struct Admission {
    pub slot: u32,
    connection: ClientId,
    auth_id: AuthId,
    local_name: Option<String>,
}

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
    pub auth: crate::auth::ServerAuth,
    local_name: Option<String>,
    pub local_auth_failed: bool,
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
            auth: Default::default(),
            local_name: None,
            local_auth_failed: false,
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
            self.pending_player_disconnect
                .extend(h.client_slots.into_values());
        }
        self.auth.clear();
        self.local_name = None;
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
            // A full map must still be able to authenticate a replacement for a lost link.
            max_clients: (self.max_players - self.first_remote_slot) as usize + 4,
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

        while let Some(event) = h.server.get_event() {
            match event {
                ServerEvent::ClientConnected { client_id } => {
                    if !h.server.is_connected(client_id) || client_id == 0 {
                        h.server.disconnect(client_id);
                        continue;
                    }
                    match self.auth.begin(client_id) {
                        Ok(challenge) => h.server.send_message(
                            client_id,
                            DefaultChannel::ReliableOrdered,
                            auth_frame(challenge),
                        ),
                        Err(_) => h.server.disconnect(client_id),
                    }
                }
                ServerEvent::ClientDisconnected { client_id, reason } => {
                    if client_id != 0 {
                        self.auth.cancel(client_id);
                    }
                    if let Some(slot) = h.client_slots.remove(&client_id) {
                        self.pending_player_disconnect.push(slot);
                        log::info!(
                            "[net] remote client {client_id} disconnected slot={slot}: {reason}"
                        );
                    }
                }
            }
        }

        for client_id in h.server.clients_id() {
            let slot = h.client_slots.get(&client_id).copied();
            while let Some(msg) = h
                .server
                .receive_message(client_id, DefaultChannel::Unreliable)
            {
                if let Some(slot) = slot {
                    if msg.first() != Some(&AUTH_FRAME) {
                        inbound_c2s.push((slot, msg.to_vec()));
                    }
                }
            }
            while let Some(msg) = h
                .server
                .receive_message(client_id, DefaultChannel::ReliableOrdered)
            {
                if let Some(slot) = slot {
                    if msg.first() != Some(&AUTH_FRAME) {
                        inbound_c2s.push((slot, msg.to_vec()));
                    }
                } else if !msg
                    .strip_prefix(&[AUTH_FRAME])
                    .is_some_and(|proof| self.auth.proof(client_id, proof))
                {
                    self.auth.cancel(client_id);
                    h.server.disconnect(client_id);
                    break;
                }
            }
        }

        h.transport.send_packets(&mut h.server);
        (inbound_c2s, need_public)
    }

    pub fn begin_local(&mut self, name: String) -> Result<Vec<u8>, String> {
        self.cancel_local();
        let challenge = self.auth.begin(0)?;
        self.local_name = Some(name);
        Ok(auth_frame(challenge))
    }

    pub fn cancel_local(&mut self) {
        self.auth.cancel(0);
        self.local_name = None;
        self.local_auth_failed = false;
    }

    pub fn local_proof(&mut self, body: &[u8]) {
        if self.local_name.is_some() && !self.auth.proof(0, body) {
            self.cancel_local();
            self.local_auth_failed = true;
        }
    }

    /// Call after draining leaves. Consume each admission before asking for another:
    /// a verified but silent old connection must leave before its successor joins.
    pub fn next_admission(&mut self, players: &crate::PlayerConnections) -> Option<Admission> {
        while let Some((connection, result)) = self.auth.take_result() {
            let duplicate = players.list().iter().find(|p| p.auth_id == result);
            if connection == 0 {
                if let (Some(auth_id), Some(name)) = (result, self.local_name.take()) {
                    if duplicate.is_none() && players.get(0).is_none() {
                        return Some(Admission {
                            slot: 0,
                            connection,
                            auth_id,
                            local_name: Some(name),
                        });
                    }
                }
                self.local_auth_failed = true;
                continue;
            }
            let Some(h) = self.host.as_mut() else {
                continue;
            };
            if !h.server.is_connected(connection) {
                continue;
            }
            let Some(auth_id) = result else {
                h.server.disconnect(connection);
                continue;
            };
            let slot = if let Some(old) = duplicate {
                // Never evict a healthy peer (including a listen host).
                let stale = h.client_slots.iter().find_map(|(&id, &slot)| {
                    (slot == old.slot
                        && h.transport
                            .receive_silence(id)
                            .is_some_and(|t| t >= Duration::from_secs(3)))
                    .then_some(id)
                });
                stale.map(|id| {
                    h.client_slots.remove(&id);
                    h.server.disconnect(id);
                    old.slot
                })
            } else {
                (self.first_remote_slot..self.max_players).find(|&slot| players.get(slot).is_none())
            };
            if let Some(slot) = slot {
                return Some(Admission {
                    slot,
                    connection,
                    auth_id,
                    local_name: None,
                });
            }
            log::info!("[net] join rejected: active identity or no free player slot");
            h.server.disconnect(connection);
        }
        None
    }

    pub fn attach(&mut self, players: &mut crate::PlayerConnections, join: Admission) {
        let slot = join.slot;
        if let Some(name) = join.local_name {
            players.connect_local(name);
        } else {
            let h = self.host.as_mut().expect("admitted UDP transport");
            h.client_slots.insert(join.connection, slot);
            players.connect_remote(slot, format!("player{slot}"));
        }
        players.get_mut(slot).expect("admitted player").auth_id = Some(join.auth_id);
    }

    pub fn broadcast_s2c(&mut self, packets: &[Vec<u8>]) {
        let Some(h) = &mut self.host else {
            return;
        };
        for packet in packets {
            let Some(&cmd) = packet.first() else {
                continue;
            };
            // Renet also contains peers waiting for authentication.
            if !h.client_slots.is_empty() {
                let bytes = renet::Bytes::copy_from_slice(packet);
                for &id in h.client_slots.keys() {
                    h.server
                        .send_message(id, channel_for_svc(cmd), bytes.clone());
                }
            }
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
        let mut rtt = 0.0f64;
        let mut loss = 0.0f64;
        let mut bin = 0.0f64;
        let mut bout = 0.0f64;
        let mut n = 0u32;
        for &id in h.client_slots.keys() {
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
        server.network.poll(STEP, None);
        for slot in std::mem::take(&mut server.network.pending_player_disconnect) {
            server.on_udp_player_disconnected(slot);
        }
        while let Some(join) = server.network.next_admission(&server.players) {
            if server.players.get(join.slot).is_some() {
                server.on_udp_player_disconnected(join.slot);
            }
            server.network.attach(&mut server.players, join);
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
        let profile = tempfile::tempdir().unwrap();
        let (transport, client) = client(addr, id);
        authenticate(server, id, transport, client, profile.path())
    }

    fn authenticate(
        server: &mut ServerEngine,
        id: ClientId,
        mut transport: DemuxClientTransport,
        mut client: RenetClient,
        profile: &std::path::Path,
    ) -> (DemuxClientTransport, RenetClient) {
        let mut auth = crate::auth::ClientAuth::default();
        for _ in 0..20 {
            poll(server);
            client.update(STEP);
            if transport.update(STEP, &mut client).is_err() || client.is_disconnected() {
                break;
            }
            if server
                .network
                .host
                .as_ref()
                .unwrap()
                .client_slots
                .contains_key(&id)
            {
                assert!(client.is_connected());
                return (transport, client);
            }
            if client.is_connected() {
                if let Some(msg) = client.receive_message(DefaultChannel::ReliableOrdered) {
                    auth.challenge(profile, id, msg.strip_prefix(&[AUTH_FRAME]).unwrap())
                        .unwrap();
                    client.send_message(
                        DefaultChannel::ReliableOrdered,
                        auth_frame(auth.take_proof().unwrap()),
                    );
                }
                let _ = transport.send_packets(&mut client);
            }
        }
        assert!(client.is_disconnected(), "join never completed");
        (transport, client)
    }

    #[test]
    fn proof_required_before_slot_and_broadcast() {
        let mut server = ServerEngine::new();
        let addr = listen(&mut server);
        let (mut transport, mut peer) = client(addr, 77);
        let mut challenged = false;
        for _ in 0..10 {
            poll(&mut server);
            server.network.broadcast_s2c(&[vec![SVC::InitDone as u8]]);
            peer.update(STEP);
            transport.update(STEP, &mut peer).unwrap();
            while let Some(msg) = peer.receive_message(DefaultChannel::ReliableOrdered) {
                assert_eq!(msg[0], AUTH_FRAME);
                challenged = true;
            }
        }
        assert!(challenged && server.players.list().is_empty());
        peer.send_message(DefaultChannel::ReliableOrdered, vec![AUTH_FRAME, 0]);
        transport.send_packets(&mut peer).unwrap();
        for _ in 0..5 {
            poll(&mut server);
            let _ = transport.update(STEP, &mut peer);
        }
        assert!(peer.is_disconnected());
        assert!(server.players.list().is_empty());
    }

    #[test]
    fn same_profile_rejects_live_duplicate_and_replaces_silent_connection_on_full_map() {
        let mut server = ServerEngine::new();
        server.configure_player_slots(1, false);
        let addr = listen(&mut server);
        let profile = tempfile::tempdir().unwrap();
        let (t, c) = client(addr, 10);
        let (old, _) = authenticate(&mut server, 10, t, c, profile.path());
        let auth_id = server.players.get(0).unwrap().auth_id.unwrap();
        server.players.set_entity(0, 123);
        let (t, c) = client(addr, 11);
        let (_, duplicate) = authenticate(&mut server, 11, t, c, profile.path());
        assert!(duplicate.is_disconnected());
        assert_eq!(server.players.get(0).unwrap().entity, Some(123));
        for _ in 0..11 {
            poll(&mut server);
        }
        let (t, c) = client(addr, 12);
        let (mut replacement, next) = authenticate(&mut server, 12, t, c, profile.path());
        assert!(next.is_connected());
        assert_eq!(server.players.get(0).unwrap().entity, None);
        assert_eq!(server.players.get(0).unwrap().auth_id, Some(auth_id));
        drop(old);
        poll(&mut server);
        assert_eq!(server.players.list().len(), 1);
        replacement.disconnect();
        poll(&mut server);
        assert!(server.players.list().is_empty());
        let (_other, _) = join(&mut server, addr, 13);
        assert_ne!(server.players.get(0).unwrap().auth_id, Some(auth_id));
    }

    #[test]
    fn udp_timeout_reauthenticates_but_user_disconnect_stays_offline() {
        let mut server = ServerEngine::new();
        let addr = listen(&mut server);
        let profile = tempfile::tempdir().unwrap();
        let mut net = crate::ClientNet::default();
        net.connect(addr).unwrap();
        let connect = |net: &mut crate::ClientNet, server: &mut ServerEngine| {
            for _ in 0..25 {
                for msg in net.poll(STEP) {
                    net.handle_challenge(profile.path(), msg.strip_prefix(&[AUTH_FRAME]).unwrap())
                        .unwrap();
                    let proof = net.auth.take_proof().unwrap();
                    net.send_c2s(auth_frame(proof));
                }
                poll(server);
                if let Some(player) = server.players.get(0) {
                    return player.auth_id.unwrap();
                }
            }
            panic!("no verified player");
        };
        let id = connect(&mut net, &mut server);
        // Advance both ends without delivering packets until netcode expires.
        for _ in 0..55 {
            net.poll(STEP);
        }
        assert!(net.finish_disconnect(true));
        assert!(net.is_active());
        for _ in 0..55 {
            poll(&mut server);
        }
        assert!(server.players.list().is_empty());
        assert_eq!(connect(&mut net, &mut server), id);
        net.disconnect();
        poll(&mut server);
        assert!(!net.finish_disconnect(true) && !net.is_active());
        assert!(server.players.list().is_empty());
        net.connect(addr).unwrap();
        assert_eq!(connect(&mut net, &mut server), id);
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
        let mut sent = None;
        loop {
            assert!(start.elapsed() < Duration::from_secs(2), "no UDP echo");
            let (packets, _) = server.network.poll(step, None);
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
                    let (transport, client) = join(&mut server, addr, u64::from(slot) + 10);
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
                    "verified peers must still respect map capacity"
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
        let profile = tempfile::tempdir().unwrap();
        let mut auth = crate::auth::ClientAuth::default();
        for _ in 0..10 {
            replacement.update(STEP, &mut new_client).unwrap();
            if let Some(msg) = new_client.receive_message(DefaultChannel::ReliableOrdered) {
                auth.challenge(profile.path(), 2, msg.strip_prefix(&[AUTH_FRAME]).unwrap())
                    .unwrap();
                break;
            }
            poll(&mut server);
        }
        new_client.send_message(
            DefaultChannel::ReliableOrdered,
            auth_frame(auth.take_proof().unwrap()),
        );
        replacement.send_packets(&mut new_client).unwrap();
        departing.disconnect();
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
