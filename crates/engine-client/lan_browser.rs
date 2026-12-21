//! Active connectionless LAN queries to the game UDP port.

use std::collections::hash_map::Entry;
use std::collections::HashMap;
use std::io;
use std::net::{Ipv4Addr, SocketAddr, UdpSocket};
use std::time::{Duration, Instant};

use deerpunk_engine_common::network::lan::{
    decode_info, LanServerInfo, DEFAULT_GAME_PORT, HEADER, QUERY_TAG,
};

const QUERY_INTERVAL: Duration = Duration::from_secs(2);
const SERVER_TTL: Duration = Duration::from_secs(8);
const MAX_SERVERS: usize = 256;

struct SeenServer {
    info: LanServerInfo,
    last_seen: Instant,
}

struct Discovery {
    socket: UdpSocket,
    port: u16,
    next_query: Instant,
    targets: Vec<Ipv4Addr>,
}

#[derive(Default)]
pub struct LanBrowser {
    discovery: Option<Discovery>,
    seen: HashMap<SocketAddr, SeenServer>,
}

impl LanBrowser {
    pub fn refresh(&mut self, port: u16) -> io::Result<()> {
        let port = if port == 0 { DEFAULT_GAME_PORT } else { port };
        let now = Instant::now();
        let targets = discovery_targets();
        match &mut self.discovery {
            Some(discovery) => {
                discovery.port = port;
                discovery.next_query = now;
                discovery.targets = targets;
            }
            None => {
                // Replies are unicast to the query's source port. Never share the
                // game port: doing so makes delivery of gameplay packets ambiguous.
                let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0))?;
                socket.set_nonblocking(true)?;
                socket.set_broadcast(true)?;
                self.discovery = Some(Discovery {
                    socket,
                    port,
                    next_query: now,
                    targets,
                });
            }
        }
        Ok(())
    }

    pub fn stop(&mut self) -> bool {
        self.discovery = None;
        let changed = !self.seen.is_empty();
        self.seen.clear();
        changed
    }

    /// Service the browser even if the menu receives no input.
    /// Returns true only when the visible list changes.
    pub fn poll(&mut self) -> bool {
        let Some(discovery) = &mut self.discovery else {
            return false;
        };
        let now = Instant::now();
        if now >= discovery.next_query {
            discovery.send_queries();
            discovery.next_query = now + QUERY_INTERVAL;
        }

        let mut changed = false;
        let mut buf = [0; 512];
        for _ in 0..64 {
            match discovery.socket.recv_from(&mut buf) {
                Ok((len, from)) => {
                    if from.port() != discovery.port && from.port() != DEFAULT_GAME_PORT {
                        continue;
                    }
                    let Some(mut info) = decode_info(&buf[..len]) else {
                        continue;
                    };
                    // A query reply is sent by the game socket itself.
                    if info.port != 0 && info.port != from.port() {
                        continue;
                    }
                    info.addr = from;
                    info.port = from.port();
                    let has_capacity = self.seen.len() < MAX_SERVERS;
                    match self.seen.entry(from) {
                        Entry::Occupied(mut entry) => {
                            let server = entry.get_mut();
                            server.last_seen = now;
                            if server.info != info {
                                server.info = info;
                                changed = true;
                            }
                        }
                        Entry::Vacant(entry) if has_capacity => {
                            entry.insert(SeenServer {
                                info,
                                last_seen: now,
                            });
                            changed = true;
                        }
                        Entry::Vacant(_) => {}
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e)
                    if matches!(
                        e.kind(),
                        io::ErrorKind::ConnectionReset | io::ErrorKind::Interrupted
                    ) => {}
                Err(e) => {
                    log::warn!(target: "lan", "receive discovery reply: {e}");
                    return self.stop();
                }
            }
        }
        self.expire(now) || changed
    }

    fn expire(&mut self, now: Instant) -> bool {
        let len = self.seen.len();
        self.seen
            .retain(|_, server| now.duration_since(server.last_seen) < SERVER_TTL);
        self.seen.len() != len
    }

    pub fn servers_json(&self) -> String {
        let mut servers: Vec<_> = self.seen.values().map(|server| &server.info).collect();
        // Keep each route's TTL independent so a vanished interface can fail
        // over. Prefer loopback for local games, then a stable address.
        servers.sort_unstable_by_key(|s| (s.listener_id, !s.addr.ip().is_loopback(), s.addr));
        servers.dedup_by(|a, b| a.listener_id.is_some() && a.listener_id == b.listener_id);
        servers.sort_unstable_by_key(|server| server.addr);
        let entries: Vec<_> = servers
            .into_iter()
            .map(|server| {
                serde_json::json!({
                    "addr": server.addr.to_string(),
                    "ip": server.addr.ip().to_string(),
                    "port": server.port,
                    "hostname": server.hostname,
                    "map": server.map,
                    "players": server.players,
                    "maxplayers": server.max_players,
                })
            })
            .collect();
        serde_json::Value::Array(entries).to_string()
    }
}

fn discovery_targets() -> Vec<Ipv4Addr> {
    let mut targets = Vec::new();
    // Directed broadcasts reach each active network instead of relying on
    // the system's route for the limited broadcast (which may be a VPN).
    match if_addrs::get_if_addrs() {
        Ok(interfaces) => {
            for iface in interfaces {
                if iface.is_oper_up() && !iface.is_loopback() {
                    if let if_addrs::IfAddr::V4(addr) = iface.addr {
                        if let Some(broadcast) = addr.broadcast {
                            targets.push(broadcast);
                        }
                    }
                }
            }
        }
        Err(e) => log::debug!(target: "lan", "list discovery interfaces: {e}"),
    }
    if targets.is_empty() {
        targets.push(Ipv4Addr::BROADCAST);
    }
    targets.push(Ipv4Addr::LOCALHOST);
    targets.sort_unstable();
    targets.dedup();
    targets
}

impl Discovery {
    fn send_queries(&self) {
        let mut packet = [0; HEADER.len() + QUERY_TAG.len()];
        packet[..HEADER.len()].copy_from_slice(HEADER);
        packet[HEADER.len()..].copy_from_slice(QUERY_TAG);
        for port in std::iter::once(self.port)
            .chain((self.port != DEFAULT_GAME_PORT).then_some(DEFAULT_GAME_PORT))
        {
            for &ip in &self.targets {
                if let Err(e) = self.socket.send_to(&packet, (ip, port)) {
                    log::debug!(target: "lan", "send discovery query to {ip}:{port}: {e}");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::network::lan::{encode_info, LanAdvertiseState};

    #[test]
    fn lan_browser_publishes_reply_then_expires_server() {
        let host = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let host_addr = host.local_addr().unwrap();
        let browser_socket = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        browser_socket.set_nonblocking(true).unwrap();
        let browser_addr = browser_socket.local_addr().unwrap();
        let now = Instant::now();
        let mut browser = LanBrowser {
            discovery: Some(Discovery {
                socket: browser_socket,
                port: host_addr.port(),
                next_query: now + QUERY_INTERVAL,
                targets: vec![Ipv4Addr::LOCALHOST],
            }),
            ..LanBrowser::default()
        };
        let packet = encode_info(
            &LanAdvertiseState {
                hostname: "A \"quoted\" LAN host".into(),
                map: "test_map".into(),
                port: host_addr.port(),
                players: 1,
                max_players: 4,
            },
            1,
        );
        host.send_to(&packet, browser_addr).unwrap();
        // The local UDP stack can deliver asynchronously.
        let received = (0..20).any(|_| {
            let changed = browser.poll();
            if !changed {
                std::thread::sleep(Duration::from_millis(5));
            }
            changed
        });
        assert!(received, "browser missed the game socket's unicast reply");

        let rows: serde_json::Value = serde_json::from_str(&browser.servers_json()).unwrap();
        assert_eq!(rows[0]["addr"], host_addr.to_string());
        assert_eq!(rows[0]["hostname"], "A \"quoted\" LAN host");
        assert_eq!(rows[0]["map"], "test_map");
        assert_eq!(rows[0]["players"], 1);

        assert!(browser.expire(Instant::now() + SERVER_TTL));
        assert_eq!(browser.servers_json(), "[]");
    }

    #[test]
    fn one_row_per_listener_not_per_interface_or_hostname() {
        let mut browser = LanBrowser::default();
        let packet = encode_info(&LanAdvertiseState::default(), 23);
        let legacy = &packet[..packet.len() - 8];
        let now = Instant::now();
        for (ip, bytes) in [
            ("10.0.0.1", packet.as_slice()),
            ("127.0.0.1", &packet),
            ("10.0.0.2", &encode_info(&LanAdvertiseState::default(), 24)),
            ("10.0.0.3", legacy),
            ("10.0.0.4", legacy),
        ] {
            let mut info = decode_info(bytes).unwrap();
            info.addr = SocketAddr::new(ip.parse().unwrap(), DEFAULT_GAME_PORT);
            browser.seen.insert(
                info.addr,
                SeenServer {
                    info,
                    last_seen: now,
                },
            );
        }
        let rows: Vec<serde_json::Value> = serde_json::from_str(&browser.servers_json()).unwrap();
        let ips: Vec<_> = rows.iter().map(|r| r["ip"].as_str().unwrap()).collect();
        assert_eq!(ips, ["10.0.0.2", "10.0.0.3", "10.0.0.4", "127.0.0.1"]);
    }
}
