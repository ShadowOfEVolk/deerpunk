//! Connectionless connect challenge → netcode `ConnectToken` (Secure handshake).
//!
//! ```text
//! challenge: ff ff ff ff "deerpunk_connect_ch" u64 client_id u64 protocol_id
//!            u8 addr_len + sockaddr bytes (v4: 4+2, v6: 16+2)
//! token:     ff ff ff ff "deerpunk_connect_tok" + ConnectToken::write()
//! ```

use std::io::Cursor;
use std::net::{IpAddr, Ipv4Addr, SocketAddr, UdpSocket};
use std::path::Path;
use std::time::{Duration, SystemTime};

use renet_netcode::generate_random_bytes;
use renet_netcode::{ConnectToken, NETCODE_KEY_BYTES};

use deerpunk_engine_common::network::lan::HEADER;

use crate::net::PROTOCOL_ID;
use crate::server_net::UdpAccess;

pub const CHALLENGE_TAG: &[u8] = b"deerpunk_connect_ch";
pub const TOKEN_TAG: &[u8] = b"deerpunk_connect_tok";

const TOKEN_EXPIRE_SECS: u64 = 300;
const CONNECT_TIMEOUT_SECS: i32 = 15;
const FETCH_TIMEOUT: Duration = Duration::from_secs(3);

pub fn key_path(gamedir: &Path) -> std::path::PathBuf {
    gamedir.join("netcode.key")
}

/// Load or create 32-byte netcode private key in gamedir.
pub fn load_or_create_private_key(gamedir: &Path) -> Result<[u8; NETCODE_KEY_BYTES], String> {
    let path = key_path(gamedir);
    if path.is_file() {
        let data = std::fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        if data.len() != NETCODE_KEY_BYTES {
            return Err(format!(
                "netcode.key must be {} bytes, got {}",
                NETCODE_KEY_BYTES,
                data.len()
            ));
        }
        let mut key = [0u8; NETCODE_KEY_BYTES];
        key.copy_from_slice(&data);
        return Ok(key);
    }
    let key = generate_random_bytes();
    std::fs::write(&path, key).map_err(|e| format!("write {}: {e}", path.display()))?;
    log::info!("[connect_auth] created {}", path.display());
    Ok(key)
}

/// Register actual local endpoints and the operator's WAN IP before accepting clients.
pub(crate) fn listen_public_addresses(
    bind: SocketAddr,
    access: UdpAccess,
    public_ip: Option<IpAddr>,
) -> Result<Vec<SocketAddr>, String> {
    let mut addresses = if bind.ip().is_unspecified() {
        if_addrs::get_if_addrs()
            .map_err(|e| format!("list network interfaces: {e}"))?
            .into_iter()
            .filter(|iface| iface.is_oper_up() || iface.is_loopback())
            .map(|iface| SocketAddr::new(iface.ip(), bind.port()))
            .filter(|addr| addr.is_ipv4() == bind.is_ipv4() && access.allows(addr.ip()))
            .collect()
    } else if access.allows(bind.ip()) {
        vec![bind]
    } else {
        return Err(format!("address {bind} is not allowed in LAN mode"));
    };
    if let (UdpAccess::Wan, Some(ip)) = (access, public_ip) {
        if ip.is_ipv4() != bind.is_ipv4()
            || ip.is_unspecified()
            || ip.is_multicast()
            || ip == IpAddr::V4(Ipv4Addr::BROADCAST)
        {
            return Err(format!("invalid sv_public_ip {ip} for listener {bind}"));
        }
        addresses.push(SocketAddr::new(ip, bind.port()));
    }
    addresses.sort_unstable();
    addresses.dedup();
    if addresses.is_empty() {
        return Err(format!("no usable local addresses for listener {bind}"));
    }
    Ok(addresses)
}

pub fn encode_challenge(client_id: u64, connect_addr: SocketAddr) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.extend_from_slice(HEADER);
    out.extend_from_slice(CHALLENGE_TAG);
    out.extend_from_slice(&client_id.to_le_bytes());
    out.extend_from_slice(&PROTOCOL_ID.to_le_bytes());
    encode_sockaddr(&mut out, connect_addr);
    out
}

fn encode_sockaddr(out: &mut Vec<u8>, addr: SocketAddr) {
    match addr {
        SocketAddr::V4(v4) => {
            out.push(4);
            out.extend_from_slice(&v4.ip().octets());
            out.extend_from_slice(&v4.port().to_le_bytes());
        }
        SocketAddr::V6(v6) => {
            out.push(6);
            out.extend_from_slice(&v6.ip().octets());
            out.extend_from_slice(&v6.port().to_le_bytes());
        }
    }
}

fn decode_sockaddr(buf: &[u8], i: usize) -> Option<(SocketAddr, usize)> {
    let fam = *buf.get(i)?;
    match fam {
        4 => {
            if i + 1 + 4 + 2 > buf.len() {
                return None;
            }
            let ip = Ipv4Addr::new(buf[i + 1], buf[i + 2], buf[i + 3], buf[i + 4]);
            let port = u16::from_le_bytes([buf[i + 5], buf[i + 6]]);
            Some((SocketAddr::from((ip, port)), i + 7))
        }
        6 => {
            if i + 1 + 16 + 2 > buf.len() {
                return None;
            }
            let mut oct = [0u8; 16];
            oct.copy_from_slice(&buf[i + 1..i + 17]);
            let port = u16::from_le_bytes([buf[i + 17], buf[i + 18]]);
            Some((
                SocketAddr::new(IpAddr::V6(std::net::Ipv6Addr::from(oct)), port),
                i + 19,
            ))
        }
        _ => None,
    }
}

pub fn decode_challenge(packet: &[u8]) -> Option<(u64, u64, SocketAddr)> {
    let min = HEADER.len() + CHALLENGE_TAG.len() + 16 + 7;
    if packet.len() < min {
        return None;
    }
    if &packet[..4] != HEADER || !packet[4..].starts_with(CHALLENGE_TAG) {
        return None;
    }
    let mut i = 4 + CHALLENGE_TAG.len();
    let client_id = u64::from_le_bytes(packet[i..i + 8].try_into().ok()?);
    i += 8;
    let protocol_id = u64::from_le_bytes(packet[i..i + 8].try_into().ok()?);
    i += 8;
    // Transport id zero is reserved for the in-process client.
    if client_id == 0 {
        return None;
    }
    if protocol_id != PROTOCOL_ID {
        log::debug!(
            "[connect_auth] incompatible protocol {protocol_id:#x}, expected {PROTOCOL_ID:#x}"
        );
        return None;
    }
    let (connect_addr, _) = decode_sockaddr(packet, i)?;
    Some((client_id, protocol_id, connect_addr))
}

pub fn encode_token_response(token: &ConnectToken) -> Result<Vec<u8>, String> {
    let mut body = Vec::new();
    token
        .write(&mut body)
        .map_err(|e| format!("token write: {e}"))?;
    let mut out = Vec::with_capacity(4 + TOKEN_TAG.len() + body.len());
    out.extend_from_slice(HEADER);
    out.extend_from_slice(TOKEN_TAG);
    out.extend(body);
    Ok(out)
}

pub fn decode_token_response(packet: &[u8]) -> Option<ConnectToken> {
    let header_len = HEADER.len() + TOKEN_TAG.len();
    if packet.len() <= header_len {
        return None;
    }
    if &packet[..4] != HEADER || !packet[4..].starts_with(TOKEN_TAG) {
        return None;
    }
    let mut cur = Cursor::new(&packet[header_len..]);
    ConnectToken::read(&mut cur).ok()
}

/// Host: answer only for a destination registered when this listener started.
pub(crate) fn try_answer_challenge(
    packet: &[u8],
    reply_to: SocketAddr,
    private_key: &[u8; NETCODE_KEY_BYTES],
    public_addresses: &[SocketAddr],
    listen_port: u16,
    access: UdpAccess,
    socket: &UdpSocket,
) {
    let Some((client_id, _proto, connect_addr)) = decode_challenge(packet) else {
        return;
    };
    if !access.allows(connect_addr.ip())
        || connect_addr.port() != listen_port
        || !public_addresses.contains(&connect_addr)
    {
        log::debug!("[connect_auth] reject unregistered destination {connect_addr}");
        return;
    }
    // This token only opens the transport. No game slot until proof verification.
    let now = SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default();
    let token = match ConnectToken::generate(
        now,
        PROTOCOL_ID,
        TOKEN_EXPIRE_SECS,
        client_id,
        CONNECT_TIMEOUT_SECS,
        vec![connect_addr],
        None,
        private_key,
    ) {
        Ok(t) => t,
        Err(e) => {
            log::warn!("[connect_auth] token generate: {:?}", e);
            return;
        }
    };
    match encode_token_response(&token) {
        Ok(pkt) => {
            let _ = socket.send_to(&pkt, reply_to);
            log::info!(
                "[connect_auth] token → {} client_id={client_id} connect={connect_addr}",
                reply_to
            );
        }
        Err(e) => log::warn!("[connect_auth] encode: {e}"),
    }
}

/// Non-blocking token exchange. A lost link must not stall the render thread
/// or prevent the user from cancelling a pending reconnect.
pub(crate) struct TokenRequest {
    pub socket: UdpSocket,
    pub addr: SocketAddr,
    id: u64,
    challenge: Vec<u8>,
    deadline: std::time::Instant,
    next_send: std::time::Instant,
}

impl TokenRequest {
    pub fn new(addr: SocketAddr, retry: bool) -> Result<Self, String> {
        let bind = if addr.is_ipv4() {
            "0.0.0.0:0"
        } else {
            "[::]:0"
        };
        let socket = UdpSocket::bind(bind).map_err(|e| format!("bind: {e}"))?;
        socket
            .set_nonblocking(true)
            .map_err(|e| format!("nonblocking: {e}"))?;
        let id = rand::Rng::gen_range(&mut rand::rngs::OsRng, 1..=u64::MAX);
        let now = std::time::Instant::now();
        let timeout = if retry {
            Duration::from_secs(30)
        } else {
            FETCH_TIMEOUT
        };
        Ok(Self {
            socket,
            addr,
            id,
            challenge: encode_challenge(id, addr),
            deadline: now + timeout,
            next_send: now,
        })
    }

    pub fn poll(&mut self) -> Result<Option<ConnectToken>, String> {
        let now = std::time::Instant::now();
        if now >= self.deadline {
            return Err("connect challenge timeout (no token)".into());
        }
        if now >= self.next_send {
            self.socket
                .send_to(&self.challenge, self.addr)
                .map_err(|e| format!("send challenge: {e}"))?;
            self.next_send = now + Duration::from_millis(400);
        }
        let mut buf = [0u8; 2048];
        for _ in 0..16 {
            match self.socket.recv_from(&mut buf) {
                Ok((n, from))
                    if from == self.addr
                        || (self.addr.ip().is_unspecified() && from.port() == self.addr.port()) =>
                {
                    if let Some(token) = decode_token_response(&buf[..n])
                        .filter(|t| t.client_id == self.id && t.protocol_id == PROTOCOL_ID)
                    {
                        return Ok(Some(token));
                    }
                }
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::Interrupted
                    ) => {}
                Err(e) => return Err(format!("recv: {e}")),
            }
        }
        Ok(None)
    }
}

#[test]
fn lan_listener_registers_only_its_local_endpoint() {
    let local = "127.0.0.1:28015".parse().unwrap();
    let external = "198.51.100.2".parse().unwrap();
    assert_eq!(
        listen_public_addresses(local, UdpAccess::Lan, Some(external)).unwrap(),
        vec![local],
    );
}

#[test]
fn rejects_unauthenticated_protocol_and_reserved_loopback_id_before_join() {
    let addr = "127.0.0.1:28015".parse().unwrap();
    let mut packet = encode_challenge(7, addr);
    assert_eq!(decode_challenge(&packet), Some((7, PROTOCOL_ID, addr)));
    let offset = HEADER.len() + CHALLENGE_TAG.len() + 8;
    packet[offset..offset + 8].copy_from_slice(&0x4445_4552_5055_4e32u64.to_le_bytes());
    assert!(decode_challenge(&packet).is_none());
    assert!(decode_challenge(&encode_challenge(0, addr)).is_none());
}
