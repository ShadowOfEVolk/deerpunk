//! Server → client performance telemetry (`SVC::ServerPerf`).
//!
//! Fixed LE body: `[f32 tps][f32 target][f32 tick_ms]` (12 bytes, no opcode —
//! `to_packet` prepends it). `target == 0` means the server is paused.

use super::protocol::SVC;

/// Server performance snapshot: actual tps, target tps (`0` = paused),
/// average tick cost in milliseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ServerPerfRpc {
    pub tps: f32,
    pub target: f32,
    pub tick_ms: f32,
}

impl ServerPerfRpc {
    pub fn to_packet(self) -> Vec<u8> {
        let mut p = Vec::with_capacity(1 + 12);
        p.push(SVC::ServerPerf as u8);
        p.extend_from_slice(&self.tps.to_le_bytes());
        p.extend_from_slice(&self.target.to_le_bytes());
        p.extend_from_slice(&self.tick_ms.to_le_bytes());
        p
    }

    /// Body only (opcode already stripped). Rejects non-finite and negative
    /// values; `target == 0` (paused) is valid.
    pub fn decode(payload: &[u8]) -> Option<Self> {
        if payload.len() != 12 {
            return None;
        }
        let rd = |i: usize| f32::from_le_bytes(payload[i * 4..i * 4 + 4].try_into().unwrap());
        let (tps, target, tick_ms) = (rd(0), rd(1), rd(2));
        if !(tps.is_finite() && target.is_finite() && tick_ms.is_finite())
            || tps < 0.0
            || target < 0.0
            || tick_ms < 0.0
        {
            return None;
        }
        Some(Self {
            tps,
            target,
            tick_ms,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let rpc = ServerPerfRpc {
            tps: 63.5,
            target: 64.0,
            tick_ms: 2.25,
        };
        let pkt = rpc.to_packet();
        assert_eq!(pkt[0], SVC::ServerPerf as u8);
        assert_eq!(pkt.len(), 13);
        assert_eq!(SVC::from_u8(pkt[0]), Some(SVC::ServerPerf));
        assert_eq!(ServerPerfRpc::decode(&pkt[1..]), Some(rpc));
    }

    #[test]
    fn paused_target_zero_is_valid() {
        let pkt = ServerPerfRpc {
            tps: 0.0,
            target: 0.0,
            tick_ms: 0.0,
        }
        .to_packet();
        assert_eq!(
            ServerPerfRpc::decode(&pkt[1..]).map(|r| r.target),
            Some(0.0)
        );
    }

    #[test]
    fn malformed_bodies_rejected() {
        let good = ServerPerfRpc {
            tps: 64.0,
            target: 64.0,
            tick_ms: 1.0,
        }
        .to_packet();
        let body = &good[1..];

        // Wrong length (truncated / oversized).
        assert_eq!(ServerPerfRpc::decode(&body[..11]), None);
        assert_eq!(ServerPerfRpc::decode(&body[..8]), None);
        assert_eq!(ServerPerfRpc::decode(&[]), None);

        // Non-finite in each field.
        for field in 0..3 {
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                let mut b = [0u8; 12];
                b.copy_from_slice(body);
                b[field * 4..field * 4 + 4].copy_from_slice(&bad.to_le_bytes());
                assert_eq!(ServerPerfRpc::decode(&b), None);
            }
        }

        // Negative in each field.
        for field in 0..3 {
            let mut b = [0u8; 12];
            b.copy_from_slice(body);
            b[field * 4..field * 4 + 4].copy_from_slice(&(-1.0f32).to_le_bytes());
            assert_eq!(ServerPerfRpc::decode(&b), None);
        }

        // Trailing garbage → strict length check.
        let mut padded = body.to_vec();
        padded.push(0);
        assert_eq!(ServerPerfRpc::decode(&padded), None);
    }
}
