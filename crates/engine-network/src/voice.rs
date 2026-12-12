//! Voice wire packets (unreliable, bounded): client → server (`CLC::Voice`)
//! and server → client (`SVC::Voice`). Payloads are opaque Opus frames —
//! the relay validates only bounds, never decodes.

use super::protocol::{CLC, SVC};

/// Max Opus frame bytes accepted on the wire (VOIP 20 ms mono fits well
/// below this; the cap is a bound, not a target).
pub const MAX_VOICE_OPUS_BYTES: usize = 512;
/// Opus samples per frame at the negotiated 48 kHz / 20 ms VOIP format.
pub const VOICE_FRAME_SAMPLES: usize = 960;
/// Fixed voice sample rate for capture, codec and playback.
pub const VOICE_SAMPLE_RATE: u32 = 48_000;

/// `CLC::Voice` packet: discriminant + `[u32 LE sequence][opus]`.
pub fn encode_clc_voice_packet(sequence: u32, opus: &[u8]) -> Option<Vec<u8>> {
    if opus.is_empty() || opus.len() > MAX_VOICE_OPUS_BYTES {
        return None;
    }
    let mut pkt = Vec::with_capacity(1 + 4 + opus.len());
    pkt.push(CLC::Voice as u8);
    pkt.extend_from_slice(&sequence.to_le_bytes());
    pkt.extend_from_slice(opus);
    Some(pkt)
}

/// Body after the `CLC::Voice` discriminant → `(sequence, opus)`.
pub fn decode_clc_voice_body(payload: &[u8]) -> Option<(u32, &[u8])> {
    if payload.len() < 4 || payload.len() > 4 + MAX_VOICE_OPUS_BYTES {
        return None;
    }
    let seq = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    Some((seq, &payload[4..]))
}

/// `SVC::Voice` packet: discriminant + `[u8 sender][u8 route][u32 LE sequence][opus]`.
pub fn encode_svc_voice_packet(
    sender_slot: u8,
    route: u8,
    sequence: u32,
    opus: &[u8],
) -> Option<Vec<u8>> {
    if opus.is_empty() || opus.len() > MAX_VOICE_OPUS_BYTES {
        return None;
    }
    let mut pkt = Vec::with_capacity(1 + 2 + 4 + opus.len());
    pkt.push(SVC::Voice as u8);
    pkt.push(sender_slot);
    pkt.push(route);
    pkt.extend_from_slice(&sequence.to_le_bytes());
    pkt.extend_from_slice(opus);
    Some(pkt)
}

/// Body after the `SVC::Voice` discriminant → `(sender_slot, route, sequence, opus)`.
pub fn decode_svc_voice_body(payload: &[u8]) -> Option<(u8, u8, u32, &[u8])> {
    if payload.len() < 6 || payload.len() > 6 + MAX_VOICE_OPUS_BYTES {
        return None;
    }
    let seq = u32::from_le_bytes([payload[2], payload[3], payload[4], payload[5]]);
    Some((payload[0], payload[1], seq, &payload[6..]))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clc_voice_roundtrip() {
        let pkt = encode_clc_voice_packet(7, &[1, 2, 3]).unwrap();
        assert_eq!(pkt[0], CLC::Voice as u8);
        let (seq, opus) = decode_clc_voice_body(&pkt[1..]).unwrap();
        assert_eq!(seq, 7);
        assert_eq!(opus, &[1, 2, 3]);
    }

    #[test]
    fn svc_voice_roundtrip() {
        let pkt = encode_svc_voice_packet(2, 1, u32::MAX, &[9; 512]).unwrap();
        assert_eq!(pkt[0], SVC::Voice as u8);
        let (sender, route, seq, opus) = decode_svc_voice_body(&pkt[1..]).unwrap();
        assert_eq!((sender, route, seq), (2, 1, u32::MAX));
        assert_eq!(opus.len(), MAX_VOICE_OPUS_BYTES);
    }

    #[test]
    fn oversized_payload_rejected() {
        assert!(encode_clc_voice_packet(1, &[0; MAX_VOICE_OPUS_BYTES + 1]).is_none());
        assert!(encode_svc_voice_packet(1, 1, 1, &[]).is_none());
        assert!(decode_clc_voice_body(&[0; 5 + MAX_VOICE_OPUS_BYTES]).is_none());
        assert!(decode_svc_voice_body(&[0; 7 + MAX_VOICE_OPUS_BYTES]).is_none());
    }

    #[test]
    fn truncated_body_rejected() {
        assert!(decode_clc_voice_body(&[0, 0, 0]).is_none());
        assert!(decode_svc_voice_body(&[1, 1, 1, 1, 1]).is_none());
    }
}
