//! Voice DSP core: Opus 48 kHz mono VOIP framing, capture-side level metering
//! and a deterministic receiver jitter/PLC pipeline. No devices, no network,
//! no logging of voice content — callers own transport and policy.
//!
//! Sequence numbers are assigned by the caller at encode time (one per
//! encoded frame, monotonic per capture session) and travel on the wire; the
//! jitter buffer is keyed by sender only (one decoder per sender, routes are
//! metadata).

use opus::{Application, Bitrate, Channels, Decoder, Encoder};

mod budget;
pub use budget::{VoiceBudget, VoiceQuality};

mod wsola;
pub use wsola::Wsola;

/// Fixed voice sample rate (capture, codec, playback).
pub const SAMPLE_RATE: u32 = 48_000;
/// Samples per frame: 20 ms at [`SAMPLE_RATE`].
pub const FRAME_SAMPLES: usize = 960;
/// Hard cap for one encoded frame on the wire.
pub const MAX_OPUS_BYTES: usize = 512;
/// Voice is speech: VoIP application profile with a bounded bitrate keeps a
/// 20 ms frame far below [`MAX_OPUS_BYTES`].
const VOIP_BITRATE_BPS: i32 = 32_000;
/// In-band FEC level the encoder starts with (~5% expected loss).
const DEFAULT_LOSS_PERCENT: i32 = 5;
/// Samples of capture backlog tolerated before the capture-side ring starts
/// dropping (~120 ms — a stuck caller must not grow memory).
pub const MAX_CAPTURE_FRAMES: usize = 6;
/// Receiver reorder window in frames (~240 ms). Anything older than the
/// next expected sequence is dropped as stale.
pub const MAX_JITTER_FRAMES: usize = 12;
/// A talkspurt starts after this many delivered frames of gap/PLC silence.
pub const TALKSPURT_GAP_FRAMES: u32 = 12;
/// Gaps up to this many frames are covered with PLC; larger gaps jump
/// forward instead of synthesising a long artificial pause.
const MAX_PLC_GAP: u32 = 4;

// ── Capture / encode ─────────────────────────────────────────

/// A capture callback need not end at an Opus frame boundary. Carry only
/// statistics across callbacks, never audio recorded while transmit is off.
#[derive(Default)]
struct MeterBlock {
    count: usize,
    energy: u64,
    peak: u16,
}

/// Encode side: accumulates capture samples, emits exactly-one-frame Opus
/// packets and meters input independently of the transmit queue.
/// Sequence numbers are assigned by the caller.
pub struct VoiceEncoder {
    enc: Encoder,
    quality: Option<VoiceQuality>,
    pending: Vec<i16>,
    meter: MeterBlock,
    level: Option<(f32, f32)>,
}

impl VoiceEncoder {
    pub fn new() -> Result<Self, String> {
        let enc = Encoder::new(SAMPLE_RATE, Channels::Mono, Application::Voip)
            .map_err(|e| format!("opus encoder: {}", e.description()))?;
        let mut encoder = Self {
            enc,
            quality: None,
            pending: Vec::new(),
            meter: MeterBlock::default(),
            level: None,
        };
        encoder.set_quality(VoiceQuality {
            kbps: VOIP_BITRATE_BPS / 1000,
            loss_percent: DEFAULT_LOSS_PERCENT,
        })?;
        Ok(encoder)
    }

    /// Meter and append capture samples, keeping only the latest backlog.
    pub fn push_samples(&mut self, samples: &[i16]) {
        self.meter_only(samples);
        const CAP: usize = FRAME_SAMPLES * MAX_CAPTURE_FRAMES;
        let tail = &samples[samples.len().saturating_sub(CAP)..];
        let excess = (self.pending.len() + tail.len()).saturating_sub(CAP);
        if excess != 0 {
            self.pending.drain(..excess);
        }
        self.pending.extend_from_slice(tail);
    }

    /// Peak of complete blocks awaiting transmission, excluding the partial tail.
    pub fn pending_peak(&self) -> f32 {
        let end = self.pending.len() / FRAME_SAMPLES * FRAME_SAMPLES;
        self.pending[..end]
            .iter()
            .map(|s| s.unsigned_abs())
            .max()
            .unwrap_or(0) as f32
            / 32768.0
    }

    /// Encodes exactly one frame from the backlog. `Err` means the codec
    /// rejected the block — the caller should reset the backlog rather than
    /// retry the same samples.
    pub fn encode_frame(&mut self) -> Option<Result<Vec<u8>, String>> {
        self.encode_frame_with(|_| {})
    }

    /// Like `encode_frame`, but exposes the source block for a successfully
    /// encoded packet. Meter-only samples never enter this queue.
    pub fn encode_frame_with(
        &mut self,
        on_encoded: impl FnOnce(&[i16; FRAME_SAMPLES]),
    ) -> Option<Result<Vec<u8>, String>> {
        let block = self.pending.first_chunk::<FRAME_SAMPLES>()?;
        let mut out = vec![0u8; MAX_OPUS_BYTES];
        let result = match self.enc.encode(block, &mut out) {
            Ok(len) => {
                on_encoded(block);
                out.truncate(len);
                Ok(out)
            }
            Err(e) => Err(format!("opus encode: {}", e.description())),
        };
        self.pending.drain(..FRAME_SAMPLES);
        Some(result)
    }

    /// Meter without queueing. Keep the loudest block in this update so a
    /// quiet block after a syllable cannot hide it on a slow render frame.
    pub fn meter_only(&mut self, mut samples: &[i16]) {
        let mut energy = 0;
        let mut peak = 0;
        let mut completed = false;
        while !samples.is_empty() {
            let n = samples.len().min(FRAME_SAMPLES - self.meter.count);
            for &sample in &samples[..n] {
                let magnitude = sample.unsigned_abs();
                self.meter.peak = self.meter.peak.max(magnitude);
                self.meter.energy += u64::from(magnitude) * u64::from(magnitude);
            }
            samples = &samples[n..];
            self.meter.count += n;
            if self.meter.count == FRAME_SAMPLES {
                energy = self.meter.energy.max(energy);
                peak = self.meter.peak.max(peak);
                completed = true;
                self.meter = MeterBlock::default();
            }
        }
        if completed {
            let rms = (energy as f32 / FRAME_SAMPLES as f32).sqrt();
            self.level = Some((rms / 32768.0, f32::from(peak) / 32768.0));
        }
    }

    /// Maximum RMS and peak of the most recent completed blocks, both in 0..1.
    pub fn level(&self) -> Option<(f32, f32)> {
        self.level
    }

    /// Drops queued samples without resetting the meter.
    pub fn reset(&mut self) {
        self.pending.clear();
    }

    /// Switches bitrate and in-band FEC to match a new network budget.
    /// Live encoder state (analyzed signal, backlog) is never reset; nothing
    /// changes on the wire for the already-queued frame.
    pub fn set_quality(&mut self, quality: VoiceQuality) -> Result<(), String> {
        if self.quality == Some(quality) {
            return Ok(());
        }
        if !(12..=64).contains(&quality.kbps) || !(0..=100).contains(&quality.loss_percent) {
            return Err("invalid voice quality".into());
        }
        self.quality = None;
        self.enc
            .set_bitrate(Bitrate::Bits(quality.kbps * 1000))
            .and_then(|_| self.enc.set_inband_fec(quality.loss_percent > 0))
            .and_then(|_| self.enc.set_packet_loss_perc(quality.loss_percent))
            .map_err(|e| format!("opus quality: {}", e.description()))?;
        self.quality = Some(quality);
        Ok(())
    }
}

// ── Receive / jitter ─────────────────────────────────────────

/// Per-sender receiver state: one decoder per sender (routes are metadata
/// riding on the packet, never a stream key).
pub struct VoiceJitter {
    dec: Decoder,
    buffered: std::collections::VecDeque<(u32, Vec<u8>)>,
    next_seq: Option<u32>,
    since_voice: u32,
}

impl VoiceJitter {
    pub fn new() -> Result<Self, String> {
        let dec = Decoder::new(SAMPLE_RATE, Channels::Mono)
            .map_err(|e| format!("opus decoder: {}", e.description()))?;
        Ok(Self {
            dec,
            buffered: std::collections::VecDeque::new(),
            next_seq: None,
            since_voice: u32::MAX, // first real frame is always a talkspurt
        })
    }

    /// Inserts a packet sorted by ascending sequence. Drops stale (already
    /// delivered or skipped), duplicates and — at capacity — the oldest
    /// buffered packet.
    pub fn push(&mut self, sequence: u32, packet: &[u8]) {
        if let Some(next) = self.next_seq {
            // `sequence.wrapping_sub(next)` treats the counter as circular;
            // "in the future" = forward distance below half the ring.
            if sequence.wrapping_sub(next) >= (1 << 31) {
                return; // stale
            }
        }
        if self.buffered.iter().any(|&(s, _)| s == sequence) {
            return;
        }
        let pos = self
            .buffered
            .iter()
            .position(|&(s, _)| s.wrapping_sub(sequence) < (1 << 31))
            .unwrap_or(self.buffered.len());
        self.buffered.insert(pos, (sequence, packet.to_vec()));
        while self.buffered.len() > MAX_JITTER_FRAMES {
            self.buffered.pop_front();
        }
    }

    /// Delivers the next frame in order into `out` (needs ≥ [`FRAME_SAMPLES`]
    /// capacity). Returns `(sequence, samples, talkspurt)`; a one-frame gap is
    /// recovered in place from the next packet's in-band FEC (the packet stays
    /// queued), longer gaps ≤ [`MAX_PLC_GAP`] get PLC then FEC for the last
    /// lost frame, and anything larger jumps forward (lost speech is never
    /// replayed later).
    pub fn pop(&mut self, out: &mut [i16]) -> Option<(u32, usize, bool)> {
        assert!(out.len() >= FRAME_SAMPLES, "read_pcm buffer too small");

        let front_seq = self.buffered.front().map(|&(s, _)| s);
        let next = self.next_seq;
        let out = &mut out[..FRAME_SAMPLES];

        // First-ever frame: adopt the sender's clock.
        let (seq, packet) = match (front_seq, next) {
            (Some(_), None) => self.buffered.pop_front().unwrap(),
            (Some(s), Some(n)) if s == n => self.buffered.pop_front().unwrap(),
            (Some(s), Some(n)) if s.wrapping_sub(n) < (1 << 31) => {
                // Gap: PLC it if small, otherwise jump (drop lost speech).
                let gap = s.wrapping_sub(n);
                if gap > MAX_PLC_GAP {
                    let (s2, pkt) = self.buffered.pop_front().unwrap();
                    // The skipped frames were silence for the listener; the
                    // first real frame after the jump re-arms the talkspurt.
                    self.since_voice = self.since_voice.max(TALKSPURT_GAP_FRAMES);
                    (s2, pkt)
                } else {
                    // Only the immediately following packet can carry this frame.
                    // Leave it queued for normal decoding on the next read.
                    let recovered = if gap == 1 {
                        self.dec
                            .decode(&self.buffered.front()?.1, out, true)
                            .ok()
                            .filter(|&n| n > 0)
                    } else {
                        None
                    };
                    let samples = recovered.or_else(|| self.dec.decode(&[], out, false).ok())?;
                    self.next_seq = Some(n.wrapping_add(1));
                    self.since_voice = self.since_voice.saturating_add(1);
                    return Some((n, samples, false));
                }
            }
            (Some(_), Some(_)) => {
                // Front is behind the clock: stale, drop and retry.
                self.buffered.pop_front();
                return self.pop(out);
            }
            (None, _) => return None, // nothing buffered
        };

        self.next_seq = Some(seq.wrapping_add(1));
        let samples = if packet.is_empty() {
            self.dec.decode(&[], out, false).ok()?
        } else {
            match self.dec.decode(&packet, out, false) {
                Ok(n) => n,
                Err(_) => self.dec.decode(&[], out, false).ok()?, // corrupt → PLC
            }
        };
        if samples == 0 {
            return None;
        }

        let talkspurt = !packet.is_empty() && self.since_voice >= TALKSPURT_GAP_FRAMES;
        if packet.is_empty() {
            self.since_voice = self.since_voice.saturating_add(1);
        } else {
            self.since_voice = 0;
        }
        Some((seq, samples, talkspurt))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capture_meter_keeps_split_syllables_without_transmitting_them() {
        let mut enc = VoiceEncoder::new().unwrap();
        enc.meter_only(&[128; FRAME_SAMPLES / 2]);
        assert_eq!(enc.level(), None);
        let mut tail = [0; FRAME_SAMPLES * 3 / 2];
        tail[..FRAME_SAMPLES / 2].fill(-128);
        enc.meter_only(&tail);
        assert_eq!(enc.level(), Some((1.0 / 256.0, 1.0 / 256.0)));
        enc.push_samples(&[0; FRAME_SAMPLES]);
        assert_eq!(enc.level(), Some((0.0, 0.0)));
        assert_eq!(enc.pending_peak(), 0.0);
        enc.encode_frame().unwrap().unwrap();
        assert!(enc.encode_frame().is_none());
        let mut batch = [0; FRAME_SAMPLES * 2];
        batch[FRAME_SAMPLES..].fill(i16::MIN);
        enc.push_samples(&batch);
        assert_eq!(enc.level(), Some((1.0, 1.0)));
    }

    #[test]
    fn peak_follows_complete_frames_across_capture_callbacks() {
        let mut enc = VoiceEncoder::new().unwrap();
        enc.push_samples(&[16384]);
        assert_eq!(enc.pending_peak(), 0.0);
        enc.push_samples(&[0; FRAME_SAMPLES - 1]);
        enc.push_samples(&[i16::MIN]);
        assert_eq!(enc.pending_peak(), 0.5);
        enc.encode_frame().unwrap().unwrap();
        assert_eq!(enc.pending_peak(), 0.0);
        enc.push_samples(&[0; FRAME_SAMPLES - 1]);
        assert_eq!(enc.pending_peak(), 1.0);
    }

    fn tone(buf: &mut [i16], freq: f32) {
        for (i, s) in buf.iter_mut().enumerate() {
            *s = (2.0 * std::f32::consts::PI * freq * i as f32 / SAMPLE_RATE as f32)
                .sin()
                .mul_add(12000.0, 0.0) as i16;
        }
    }

    fn encoded_frames(count: usize) -> (VoiceEncoder, Vec<Vec<u8>>) {
        let mut enc = VoiceEncoder::new().unwrap();
        let mut block = vec![0i16; FRAME_SAMPLES * count];
        tone(&mut block, 220.0);
        enc.push_samples(&block);
        let mut frames = Vec::new();
        while let Some(Ok(pkt)) = enc.encode_frame() {
            frames.push(pkt);
        }
        assert_eq!(frames.len(), count);
        (enc, frames)
    }

    #[test]
    fn roundtrip_produces_audible_samples() {
        let (_enc, frames) = encoded_frames(1);
        let mut jit = VoiceJitter::new().unwrap();
        jit.push(1, &frames[0]);
        let mut out = vec![0i16; FRAME_SAMPLES];
        let (seq, samples, talk) = jit.pop(&mut out).unwrap();
        assert_eq!((seq, samples), (1, FRAME_SAMPLES));
        assert!(talk, "first frame is a talkspurt");
        assert!(out.iter().any(|&s| s.abs() > 1000));
    }

    #[test]
    fn small_gap_is_plc_covered() {
        let (_enc, frames) = encoded_frames(2);
        let mut jit = VoiceJitter::new().unwrap();
        jit.push(1, &frames[0]);
        jit.push(3, &frames[1]);
        let mut out = vec![0i16; FRAME_SAMPLES];
        let (s1, _, t1) = jit.pop(&mut out).unwrap();
        assert_eq!((s1, t1), (1, true));
        let (s2, n2, t2) = jit.pop(&mut out).unwrap();
        assert_eq!((s2, n2, t2), (2, FRAME_SAMPLES, false)); // PLC for 2
        let (s3, _, _) = jit.pop(&mut out).unwrap();
        assert_eq!(s3, 3);
        assert!(jit.pop(&mut out).is_none());
    }

    #[test]
    fn large_gap_jumps_without_replaying_lost_speech() {
        let (_enc, frames) = encoded_frames(2);
        let mut jit = VoiceJitter::new().unwrap();
        jit.push(1, &frames[0]);
        jit.push(20, &frames[1]);
        let mut out = vec![0i16; FRAME_SAMPLES];
        assert_eq!(jit.pop(&mut out).unwrap().0, 1);
        assert_eq!(jit.pop(&mut out).unwrap().0, 20); // jump, no PLC storm
        assert!(jit.pop(&mut out).is_none());
    }

    #[test]
    fn reordered_packets_deliver_in_sequence_order() {
        let (_enc, frames) = encoded_frames(2);
        let mut jit = VoiceJitter::new().unwrap();
        jit.push(6, &frames[1]);
        jit.push(5, &frames[0]);
        let mut out = vec![0i16; FRAME_SAMPLES];
        assert_eq!(jit.pop(&mut out).unwrap().0, 5);
        assert_eq!(jit.pop(&mut out).unwrap().0, 6);
    }

    #[test]
    fn stale_and_duplicate_packets_are_dropped() {
        let (_enc, frames) = encoded_frames(3);
        let mut jit = VoiceJitter::new().unwrap();
        jit.push(1, &frames[0]);
        jit.push(2, &frames[1]);
        jit.push(1, &frames[0]); // duplicate
        let mut out = vec![0i16; FRAME_SAMPLES];
        assert_eq!(jit.pop(&mut out).unwrap().0, 1);
        jit.push(1, &frames[0]); // now stale (< next_seq = 2)
        assert_eq!(jit.pop(&mut out).unwrap().0, 2);
        assert!(jit.pop(&mut out).is_none());
    }

    #[test]
    fn talkspurt_rearms_after_silence() {
        let (_enc, frames) = encoded_frames(2);
        let mut jit = VoiceJitter::new().unwrap();
        jit.push(1, &frames[0]);
        let mut out = vec![0i16; FRAME_SAMPLES];
        assert!(jit.pop(&mut out).unwrap().2);
        // Big gap re-arms the talkspurt: next real frame after the jump
        // lands past the silence threshold.
        jit.push(TALKSPURT_GAP_FRAMES + 5, &frames[1]);
        assert!(jit.pop(&mut out).unwrap().2);
    }

    #[test]
    fn encoder_levels_stay_bounded_and_consistent() {
        let (mut enc, _) = encoded_frames(2);
        let (rms, peak) = enc.level().unwrap();
        assert!((0.0..=1.0).contains(&rms) && (0.0..=1.0).contains(&peak));
        assert!(peak >= rms);
        assert!(!enc.level().is_none());
    }

    #[test]
    fn encoder_backlog_is_bounded() {
        let mut enc = VoiceEncoder::new().unwrap();
        let mut block = vec![0i16; FRAME_SAMPLES * MAX_CAPTURE_FRAMES * 4];
        tone(&mut block, 300.0);
        enc.push_samples(&block);
        let mut frames = 0;
        while let Some(Ok(_)) = enc.encode_frame() {
            frames += 1;
        }
        assert!(frames <= MAX_CAPTURE_FRAMES);
    }

    #[test]
    fn encoder_rejects_undersized_frame_gracefully() {
        let mut enc = VoiceEncoder::new().unwrap();
        enc.push_samples(&[100i16; 10]);
        assert!(enc.encode_frame().is_none());
    }

    #[test]
    fn encoder_starts_at_32kbps_with_five_percent_fec() {
        let mut enc = VoiceEncoder::new().unwrap();
        assert_eq!(
            enc.enc.get_bitrate().unwrap(),
            Bitrate::Bits(VOIP_BITRATE_BPS)
        );
        assert!(enc.enc.get_inband_fec().unwrap());
        assert_eq!(enc.enc.get_packet_loss_perc().unwrap(), 5);
    }

    #[test]
    fn set_quality_updates_codec_settings_without_reset() {
        let mut enc = VoiceEncoder::new().unwrap();
        enc.push_samples(&[0; FRAME_SAMPLES]); // queued frame must survive
        enc.set_quality(VoiceQuality {
            kbps: 48,
            loss_percent: 0,
        })
        .unwrap();
        assert_eq!(enc.enc.get_bitrate().unwrap(), Bitrate::Bits(48_000));
        assert!(!enc.enc.get_inband_fec().unwrap());
        assert_eq!(enc.enc.get_packet_loss_perc().unwrap(), 0);
        assert!(enc.encode_frame().unwrap().is_ok());
        // Idempotent: same quality applies nothing but still succeeds.
        enc.set_quality(VoiceQuality {
            kbps: 48,
            loss_percent: 0,
        })
        .unwrap();
        assert_eq!(enc.enc.get_bitrate().unwrap(), Bitrate::Bits(48_000));
    }

    #[test]
    fn recovers_redundant_speech_without_consuming_the_next_packet() {
        let mut enc = VoiceEncoder::new().unwrap();
        enc.set_quality(VoiceQuality {
            kbps: 24,
            loss_percent: 25,
        })
        .unwrap();
        enc.enc.set_signal(opus::Signal::Voice).unwrap();
        let mut jitter = VoiceJitter::new().unwrap();
        let mut reference = Decoder::new(SAMPLE_RATE, Channels::Mono).unwrap();
        let mut plc = Decoder::new(SAMPLE_RATE, Channels::Mono).unwrap();
        let mut expected = [0; FRAME_SAMPLES];
        let mut concealed = [0; FRAME_SAMPLES];
        let mut actual = [0; FRAME_SAMPLES];
        let mut input = [0; FRAME_SAMPLES];
        for seq in 0..22 {
            tone(&mut input, 160. + seq as f32 * 5.);
            enc.push_samples(&input);
            let packet = enc.encode_frame().unwrap().unwrap();
            if seq == 20 {
                continue;
            }
            jitter.push(seq, &packet);
            if seq == 21 {
                reference.decode(&packet, &mut expected, true).unwrap();
                plc.decode(&[], &mut concealed, false).unwrap();
                assert_ne!(expected, concealed, "test packet must contain redundancy");
                assert_eq!(jitter.pop(&mut actual).unwrap().0, 20);
                assert_eq!(actual, expected);
            }
            reference.decode(&packet, &mut expected, false).unwrap();
            plc.decode(&packet, &mut concealed, false).unwrap();
            assert_eq!(jitter.pop(&mut actual).unwrap().0, seq);
            assert_eq!(actual, expected);
        }
    }

    #[test]
    fn two_frame_gap_plcs_then_fec_recovers_last_lost_frame() {
        let (_enc, frames) = encoded_frames(4);
        let mut jit = VoiceJitter::new().unwrap();
        jit.push(1, &frames[0]);
        jit.push(4, &frames[3]);
        let mut out = vec![0i16; FRAME_SAMPLES];
        assert_eq!(jit.pop(&mut out).unwrap().0, 1);
        assert_eq!(jit.pop(&mut out).unwrap().0, 2); // PLC
        let (s3, n3, _) = jit.pop(&mut out).unwrap();
        assert_eq!((s3, n3), (3, FRAME_SAMPLES)); // FEC from frame 4
        assert_eq!(jit.pop(&mut out).unwrap().0, 4);
    }

    #[test]
    fn sequence_gap_across_wrap_delivers_in_wrapped_order() {
        let (_enc, frames) = encoded_frames(2);
        let mut jit = VoiceJitter::new().unwrap();
        jit.push(u32::MAX, &frames[0]);
        jit.push(1, &frames[1]);
        let mut out = vec![0i16; FRAME_SAMPLES];
        assert_eq!(jit.pop(&mut out).unwrap().0, u32::MAX);
        let (s, n, _) = jit.pop(&mut out).unwrap(); // seq 0 lost, gap of one
        assert_eq!((s, n), (0, FRAME_SAMPLES));
        assert_eq!(jit.pop(&mut out).unwrap().0, 1);
    }

    #[test]
    fn corrupt_packet_falls_back_without_poisoning_the_stream() {
        let (_enc, frames) = encoded_frames(2);
        let mut jit = VoiceJitter::new().unwrap();
        jit.push(1, &frames[0][..3]); // truncated → decode error → PLC
        jit.push(2, &frames[1]);
        let mut out = vec![0i16; FRAME_SAMPLES];
        let (s1, n1, _) = jit.pop(&mut out).unwrap();
        assert_eq!(s1, 1);
        assert!((1..=FRAME_SAMPLES).contains(&n1));
        let (s2, n2, _) = jit.pop(&mut out).unwrap();
        assert_eq!((s2, n2), (2, FRAME_SAMPLES));
    }
}
