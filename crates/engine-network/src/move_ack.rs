//! Server → client UserCmd acknowledgment (GoldSrc `incoming_acknowledged`).

use super::protocol::SVC;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UserCmdAckRpc {
    /// Last client `UserCmd::sequence` applied on the server this tick.
    pub ack_sequence: u32,
    /// Server simulation tick (monotonic, wraps).
    pub server_tick: u32,
    /// Paired authoritative feet position for `ack_sequence`, when known.
    pub position: Option<[f32; 3]>,
}

impl UserCmdAckRpc {
    pub const PAYLOAD_LEN: usize = 8;
    /// Optional trailing position (`position` when present).
    pub const POSITION_LEN: usize = 12;
    pub const PAYLOAD_LEN_WITH_POSITION: usize = Self::PAYLOAD_LEN + Self::POSITION_LEN;
    /// Upper bound for opaque game bytes riding on an ack.
    pub const MAX_GAME_PAYLOAD: usize = 512;

    pub fn encode_payload(&self) -> [u8; Self::PAYLOAD_LEN] {
        let mut out = [0u8; Self::PAYLOAD_LEN];
        out[0..4].copy_from_slice(&self.ack_sequence.to_le_bytes());
        out[4..8].copy_from_slice(&self.server_tick.to_le_bytes());
        out
    }

    pub fn decode_payload(payload: &[u8]) -> Option<Self> {
        let with_position = match payload.len() {
            Self::PAYLOAD_LEN => false,
            Self::PAYLOAD_LEN_WITH_POSITION => true,
            _ => return None,
        };
        let ack_sequence = u32::from_le_bytes(payload[0..4].try_into().ok()?);
        let server_tick = u32::from_le_bytes(payload[4..8].try_into().ok()?);
        let mut position = None;
        if with_position {
            let mut feet = [0.0f32; 3];
            for (i, v) in feet.iter_mut().enumerate() {
                let o = Self::PAYLOAD_LEN + i * 4;
                *v = f32::from_le_bytes(payload[o..o + 4].try_into().ok()?);
            }
            if !feet.iter().all(|v| v.is_finite()) {
                return None;
            }
            position = Some(feet);
        }
        Some(Self {
            ack_sequence,
            server_tick,
            position,
        })
    }

    /// One allocation; the position rides as trailing bytes when present.
    pub fn encode_packet(&self) -> Vec<u8> {
        self.packet(&[])
    }

    fn packet(&self, data: &[u8]) -> Vec<u8> {
        let len = 1 + if self.position.is_some() {
            Self::PAYLOAD_LEN_WITH_POSITION
        } else {
            Self::PAYLOAD_LEN
        };
        let extra = if data.is_empty() { 0 } else { 2 + data.len() };
        let mut pkt = Vec::with_capacity(len + extra);
        pkt.push(SVC::UserCmdAck as u8);
        pkt.extend_from_slice(&self.encode_payload());
        if let Some(p) = self.position {
            for v in p {
                pkt.extend_from_slice(&v.to_le_bytes());
            }
        }
        if !data.is_empty() {
            pkt.extend_from_slice(&(data.len() as u16).to_le_bytes());
            pkt.extend_from_slice(data);
        }
        pkt
    }

    pub fn decode_packet(packet: &[u8]) -> Option<Self> {
        let (&cmd, payload) = packet.split_first()?;
        if cmd != SVC::UserCmdAck as u8 {
            return None;
        }
        Self::decode_payload(payload)
    }

    /// Ack packet with bounded opaque game bytes appended. `data` longer than
    /// [`Self::MAX_GAME_PAYLOAD`] is rejected. Empty `data` produces bytes
    /// identical to [`Self::encode_packet`]; nonempty `data` requires a known
    /// position and appends a trailing little-endian `u16` length then the bytes.
    pub fn encode_packet_with_payload(&self, data: &[u8]) -> Option<Vec<u8>> {
        if data.len() > Self::MAX_GAME_PAYLOAD || (!data.is_empty() && self.position.is_none()) {
            return None;
        }
        Some(self.packet(data))
    }

    /// Decodes a packet from [`Self::encode_packet_with_payload`], returning the
    /// ack and a borrow of its trailing game bytes (empty when absent).
    pub fn decode_packet_with_payload(packet: &[u8]) -> Option<(Self, &[u8])> {
        const BASE: usize = 1 + UserCmdAckRpc::PAYLOAD_LEN_WITH_POSITION;
        if packet.len() <= BASE {
            return Some((Self::decode_packet(packet)?, &[]));
        }
        let (header, extra) = packet.split_at(BASE);
        let len = u16::from_le_bytes(extra.get(..2)?.try_into().ok()?) as usize;
        if !(1..=Self::MAX_GAME_PAYLOAD).contains(&len) || extra.len() != 2 + len {
            return None;
        }
        Some((Self::decode_packet(header)?, &extra[2..]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ack_roundtrip_without_position() {
        let rpc = UserCmdAckRpc {
            ack_sequence: 12,
            server_tick: 900,
            position: None,
        };
        let pkt = rpc.encode_packet();
        assert_eq!(UserCmdAckRpc::decode_packet(&pkt), Some(rpc));
    }

    #[test]
    fn ack_roundtrip_with_position() {
        let rpc = UserCmdAckRpc {
            ack_sequence: 12,
            server_tick: 900,
            position: Some([1.5, -2.0, 64.25]),
        };
        let pkt = rpc.encode_packet();
        assert_eq!(pkt.len(), 1 + UserCmdAckRpc::PAYLOAD_LEN_WITH_POSITION);
        assert_eq!(UserCmdAckRpc::decode_packet(&pkt), Some(rpc));
    }

    #[test]
    fn ack_rejects_bad_lengths_and_nan() {
        let rpc = UserCmdAckRpc {
            ack_sequence: 1,
            server_tick: 2,
            position: Some([0.0; 3]),
        };
        // Strict payload lengths: 8 or 20 bytes only.
        let full = rpc.encode_packet();
        assert!(UserCmdAckRpc::decode_payload(&full[1..10]).is_none());
        // A non-finite position rejects the entire ack.
        let bytes = UserCmdAckRpc {
            position: Some([f32::NAN, 0.0, 0.0]),
            ..rpc
        }
        .encode_packet();
        assert!(UserCmdAckRpc::decode_packet(&bytes).is_none());
        // Wrong SVC byte rejected.
        let mut bytes = full.clone();
        bytes[0] = 0xFF;
        assert!(UserCmdAckRpc::decode_packet(&bytes).is_none());
    }

    #[test]
    fn payload_roundtrip_legacy_and_empty() {
        let rpc = UserCmdAckRpc {
            ack_sequence: 7,
            server_tick: 4096,
            position: Some([1.0, 2.0, 3.0]),
        };
        // Empty payload: byte-for-byte identical to encode_packet.
        let empty = rpc.encode_packet_with_payload(&[]).unwrap();
        assert_eq!(empty, rpc.encode_packet());
        assert_eq!(
            UserCmdAckRpc::decode_packet_with_payload(&empty),
            Some((rpc, &[][..]))
        );
        // Legacy packets decode with an empty game slice.
        assert_eq!(
            UserCmdAckRpc::decode_packet_with_payload(&rpc.encode_packet()),
            Some((rpc, &[][..]))
        );
    }

    #[test]
    fn payload_roundtrip_with_bytes() {
        let rpc = UserCmdAckRpc {
            ack_sequence: 9,
            server_tick: 100,
            position: Some([0.5, -1.5, 32.0]),
        };
        let pkt = rpc.encode_packet_with_payload(&[0xAB, 0xCD, 0xEF]).unwrap();
        assert_eq!(
            UserCmdAckRpc::decode_packet_with_payload(&pkt),
            Some((rpc, &[0xABu8, 0xCD, 0xEF][..]))
        );
    }

    #[test]
    fn payload_rejects_over_max() {
        let rpc = UserCmdAckRpc {
            ack_sequence: 1,
            server_tick: 1,
            position: Some([0.0; 3]),
        };
        assert!(rpc
            .encode_packet_with_payload(&vec![0u8; UserCmdAckRpc::MAX_GAME_PAYLOAD + 1])
            .is_none());
        let ok = rpc
            .encode_packet_with_payload(&vec![1u8; UserCmdAckRpc::MAX_GAME_PAYLOAD])
            .unwrap();
        assert_eq!(
            UserCmdAckRpc::decode_packet_with_payload(&ok)
                .unwrap()
                .1
                .len(),
            UserCmdAckRpc::MAX_GAME_PAYLOAD
        );
    }

    #[test]
    fn payload_rejects_truncated_and_positionless() {
        let with_pos = UserCmdAckRpc {
            ack_sequence: 1,
            server_tick: 1,
            position: Some([0.0; 3]),
        };
        let no_pos = UserCmdAckRpc {
            ack_sequence: 1,
            server_tick: 1,
            position: None,
        };
        // Nonempty payload without a position never encodes.
        assert!(no_pos.encode_packet_with_payload(&[1, 2]).is_none());
        // Truncated length prefix rejected.
        let pkt = with_pos.encode_packet_with_payload(&[1, 2, 3]).unwrap();
        assert!(UserCmdAckRpc::decode_packet_with_payload(&pkt[..pkt.len() - 1]).is_none());
        assert!(UserCmdAckRpc::decode_packet_with_payload(&pkt[..pkt.len() - 3]).is_none());
        // Declared length longer than remaining bytes rejected.
        let mut bad = pkt.clone();
        let n = bad.len();
        bad[n - 5..n - 3].copy_from_slice(&999u16.to_le_bytes());
        assert!(UserCmdAckRpc::decode_packet_with_payload(&bad).is_none());
        bad[n - 5..n - 3].copy_from_slice(&2u16.to_le_bytes());
        assert!(UserCmdAckRpc::decode_packet_with_payload(&bad).is_none());
        bad[n - 5..n - 3].copy_from_slice(&513u16.to_le_bytes());
        bad.resize(n - 3 + 513, 0);
        assert!(UserCmdAckRpc::decode_packet_with_payload(&bad).is_none());
        // Legacy positionless acks decode fine with empty payload.
        let legacy = no_pos.encode_packet();
        assert_eq!(
            UserCmdAckRpc::decode_packet_with_payload(&legacy),
            Some((no_pos, &[][..]))
        );
    }
}
