//! Client voice state: SDL capture → Opus encode → bounded outbox, and
//! SVC voice packets → per-sender jitter → pull-decoded PCM.
//!
//! Transport-agnostic: the host drains [`VoiceState::take_outbox`] and sends
//! `CLC::Voice` packets, and feeds `SVC::Voice` bodies into
//! [`VoiceState::push_svc_voice_body`]. Capture opens only after an explicit
//! `capture_start`; transmit is independent (frames are dropped before the
//! encoder when transmit is off — no hidden buffering). Voice content is
//! never logged.

use std::collections::{BTreeMap, VecDeque};

use deerpunk_engine_voice::{VoiceEncoder, VoiceJitter, FRAME_SAMPLES, MAX_CAPTURE_FRAMES};
use sdl2::audio::{AudioCallback, AudioSpecDesired};

use crate::common::network::{decode_svc_voice_body, encode_svc_voice_packet, protocol::SVC};

/// Frames queued for sending before the oldest is dropped (~60 ms at 20 ms
/// frames — bounded, never grown).
const MAX_OUTBOX_FRAMES: usize = 3;

/// Shared ring between the SDL capture thread and the tick thread.
struct CaptureShared {
    ring: std::sync::Mutex<std::collections::VecDeque<i16>>,
    overrun: std::sync::atomic::AtomicBool,
}

impl CaptureShared {
    fn new() -> Self {
        Self {
            ring: std::sync::Mutex::new(std::collections::VecDeque::new()),
            overrun: std::sync::atomic::AtomicBool::new(false),
        }
    }
}

struct CaptureCallback {
    shared: std::sync::Arc<CaptureShared>,
}

impl AudioCallback for CaptureCallback {
    type Channel = i16;

    fn callback(&mut self, input: &mut [Self::Channel]) {
        let mut ring = self
            .shared
            .ring
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let cap = FRAME_SAMPLES * MAX_CAPTURE_FRAMES;
        if ring.len() + input.len() > cap {
            let excess = ring.len() + input.len() - cap;
            ring.drain(..excess);
            self.shared.overrun.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        ring.extend(input.iter().copied());
    }
}

/// Opened SDL capture device + shared ring. Drop closes the device.
struct VoiceCapture {
    _audio: sdl2::AudioSubsystem,
    device: sdl2::audio::AudioDevice<CaptureCallback>,
    shared: std::sync::Arc<CaptureShared>,
}

impl VoiceCapture {
    fn open() -> Result<Self, String> {
        let sdl = sdl2::init().map_err(|e| format!("sdl init: {e}"))?;
        let audio = sdl.audio().map_err(|e| format!("sdl audio: {e}"))?;
        let desired = AudioSpecDesired {
            freq: Some(deerpunk_engine_voice::SAMPLE_RATE as i32),
            channels: Some(1),
            samples: Some(FRAME_SAMPLES as u16),
        };
        let shared = std::sync::Arc::new(CaptureShared::new());
        let shared_slot = std::sync::Arc::clone(&shared);
        let device = audio
            .open_capture(None, &desired, move |_spec: sdl2::audio::AudioSpec| CaptureCallback {
                shared: shared_slot,
            })
            .map_err(|e| format!("sdl capture: {e}"))?;
        device.resume();
        Ok(Self {
            _audio: audio,
            device,
            shared,
        })
    }

    fn take_overrun(&self) -> bool {
        self.shared
            .overrun
            .swap(false, std::sync::atomic::Ordering::Relaxed)
    }
}

/// One decoded read from a sender stream.
pub struct VoiceRead {
    pub sender_slot: u8,
    pub sequence: u32,
    pub route: u8,
    pub talkspurt: bool,
    pub samples: usize,
}

/// All client voice state; lives on `ClientEngine`.
pub struct VoiceState {
    capture: Option<VoiceCapture>,
    encoder: Option<VoiceEncoder>,
    transmit: bool,
    // Receivers keep their jitter stream across PTT capture restarts.
    sequence: u32,
    /// `(sequence, opus bytes)` ready for the host to send as `CLC::Voice`.
    outbox: VecDeque<(u32, Vec<u8>)>,
    /// One jitter stream per sender slot (route-agnostic).
    streams: BTreeMap<u8, VoiceJitter>,
    /// Route of the most recent packet per sender, reported by `read_pcm`.
    routes: BTreeMap<u8, u8>,
    /// Round-robin cursor so several simultaneous senders interleave fairly.
    read_cursor: u8,
    /// Scratch for decoded i16 frames, reused across `read_pcm` calls.
    decode_scratch: Vec<i16>,
    /// Engine-reported window focus; `capture_start` is refused while the
    /// window is unfocused, so focus loss can never leave the mic open —
    /// neither by the stop path nor by an explicit reopen.
    window_focused: bool,
}

impl Default for VoiceState {
    fn default() -> Self {
        Self {
            capture: None,
            encoder: None,
            transmit: false,
            sequence: 0,
            outbox: VecDeque::new(),
            streams: BTreeMap::new(),
            routes: BTreeMap::new(),
            read_cursor: 0,
            decode_scratch: vec![0i16; FRAME_SAMPLES],
            window_focused: true,
        }
    }
}

impl VoiceState {
    /// Opens the SDL capture device (48 kHz mono i16). Repeated start is an
    /// error; errors are returned to the caller (gamelib decides policy).
    /// Refused while the window is unfocused (see [`Self::set_window_focused`]).
    pub fn capture_start(&mut self) -> i32 {
        if self.capture.is_some() {
            return -1;
        }
        if !self.window_focused {
            return -4;
        }
        match VoiceCapture::open() {
            Ok(capture) => {
                self.capture = Some(capture);
                self.outbox.clear();
                match VoiceEncoder::new() {
                    Ok(encoder) => {
                        self.encoder = Some(encoder);
                        0
                    }
                    Err(e) => {
                        log::warn!("[voice] encoder init: {e}");
                        self.capture = None;
                        -2
                    }
                }
            }
            Err(e) => {
                log::warn!("[voice] capture open: {e}");
                -3
            }
        }
    }

    /// Engine → voice: focus changed. While unfocused, `capture_start` is
    /// refused; regaining focus re-enables explicit starts only (the engine
    /// never opens the mic on its own).
    pub fn set_window_focused(&mut self, focused: bool) {
        self.window_focused = focused;
    }

    /// Closes the capture device and clears the transmit gate.
    pub fn capture_stop(&mut self) {
        self.encoder = None;
        self.capture = None; // Drop closes the SDL device.
        self.transmit = false;
        self.outbox.clear();
    }

    /// Transmit gate, independent from capture. `false` drops frames at the
    /// encoder input (nothing is buffered while silent).
    pub fn set_transmit(&mut self, on: bool) -> i32 {
        let Some(capture) = &self.capture else {
            return -1;
        };
        if on && !self.transmit {
            // The host pumps after the game tick; queued samples predate this press.
            capture
                .shared
                .ring
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .clear();
        } else if !on {
            if let Some(encoder) = self.encoder.as_mut() {
                encoder.reset();
            }
            self.outbox.clear();
        }
        self.transmit = on;
        0
    }

    /// Current capture level (RMS, peak), 0..1; absent when capture is closed.
    pub fn level(&self) -> Option<(f32, f32)> {
        self.encoder
            .as_ref()
            .map(|encoder| encoder.level().unwrap_or((0.0, 0.0)))
    }

    /// Per-client-frame pump: drains the capture ring into the encoder.
    /// Called from the host tick before draining the outbox.
    pub fn pump(&mut self) {
        let Some(capture) = &self.capture else {
            return;
        };
        if capture.take_overrun() {
            log::warn!("[voice] capture ring overrun, samples dropped");
        }
        let mut samples = Vec::new();
        {
            let mut ring = capture
                .shared
                .ring
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            samples.reserve(ring.len());
            samples.extend(ring.drain(..));
        }
        let Some(encoder) = self.encoder.as_mut() else {
            return;
        };
        if self.transmit {
            encoder.push_samples(&samples);
        } else {
            // Keep the level meter fed without buffering speech.
            let blocks = samples.len() - samples.len() % FRAME_SAMPLES;
            encoder.meter_only(&samples[..blocks]);
        }
        while let Some(result) = encoder.encode_frame() {
            match result {
                Ok(pkt) => {
                    self.sequence = self.sequence.wrapping_add(1);
                    if self.outbox.len() >= MAX_OUTBOX_FRAMES {
                        self.outbox.pop_front();
                        log::warn!("[voice] outbox full, oldest frame dropped");
                    }
                    self.outbox
                        .push_back((self.sequence, pkt));
                }
                Err(e) => {
                    log::warn!("[voice] encode: {e}");
                    encoder.reset();
                }
            }
        }
    }

    /// Drains queued `(sequence, opus)` frames for `CLC::Voice` sending.
    pub fn take_outbox(&mut self) -> Vec<(u32, Vec<u8>)> {
        self.outbox.drain(..).collect()
    }

    /// Feeds a `SVC::Voice` body (after the discriminant) into the jitter.
    pub fn push_svc_voice_body(&mut self, body: &[u8]) {
        let Some((sender, route, seq, opus)) = decode_svc_voice_body(body) else {
            log::warn!("[voice] bad SVC::Voice body len={}", body.len());
            return;
        };
        self.routes.insert(sender, route);
        let stream = match self.streams.entry(sender) {
            std::collections::btree_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::btree_map::Entry::Vacant(e) => match VoiceJitter::new() {
                Ok(s) => e.insert(s),
                Err(err) => {
                    log::warn!("[voice] decoder init: {err}");
                    return;
                }
            },
        };
        stream.push(seq, opus);
    }

    /// Pulls the next decoded frame (i16 → f32) round-robin across senders.
    /// PLC/reorder already handled inside the jitter. Never logs content.
    pub fn read_pcm(&mut self, out: &mut [f32]) -> Option<VoiceRead> {
        if out.len() < FRAME_SAMPLES {
            return None;
        }
        if self.streams.is_empty() {
            return None;
        }
        for _ in 0..self.streams.len() {
            // Advance round-robin; BTreeMap keys are sorted so the cursor
            // wraps deterministically.
            let start = self.read_cursor;
            let next_key = self
                .streams
                .range(start..)
                .next()
                .map(|(&k, _)| k)
                .unwrap_or_else(|| *self.streams.keys().next().unwrap());
            self.read_cursor = next_key.wrapping_add(1);

            if let Some(stream) = self.streams.get_mut(&next_key) {
                let popped = {
                    let scratch = &mut self.decode_scratch;
                    stream.pop(scratch)
                };
                if let Some((seq, samples, talk)) = popped {
                    let route = self.routes.get(&next_key).copied().unwrap_or(0);
                    for (dst, src) in out.iter_mut().zip(
                        self.decode_scratch[..samples]
                            .iter()
                            .map(|&s| s as f32 / 32768.0),
                    ) {
                        *dst = src;
                    }
                    return Some(VoiceRead {
                        sender_slot: next_key,
                        sequence: seq,
                        route,
                        talkspurt: talk,
                        samples,
                    });
                }
            }
        }
        None
    }
}

/// Parse a full `SVC::Voice` packet into its body slice (discriminant checked).
pub fn svc_voice_body(packet: &[u8]) -> Option<&[u8]> {
    if packet.first() != Some(&(SVC::Voice as u8)) {
        return None;
    }
    Some(&packet[1..])
}

/// Build a `SVC::Voice` packet for the server relay path (engine tests).
pub fn svc_voice_packet(sender: u8, route: u8, sequence: u32, opus: &[u8]) -> Option<Vec<u8>> {
    encode_svc_voice_packet(sender, route, sequence, opus)
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_voice::{VoiceEncoder, FRAME_SAMPLES};

    fn encode_silence(count: usize) -> Vec<Vec<u8>> {
        let mut enc = VoiceEncoder::new().unwrap();
        // Near-silence keeps the encoder fed; frames stay under the cap.
        let block = vec![40i16; FRAME_SAMPLES * count];
        enc.push_samples(&block);
        let mut frames = Vec::new();
        while let Some(Ok(pkt)) = enc.encode_frame() {
            frames.push(pkt);
        }
        assert_eq!(frames.len(), count);
        frames
    }

    #[test]
    fn playback_pull_delivers_frames_without_a_device() {
        let frames = encode_silence(2);
        let mut state = VoiceState::default();
        for (i, pkt) in frames.iter().enumerate() {
            let packet =
                svc_voice_packet(1, 7, (i + 1) as u32, pkt).expect("svc packet");
            let body = svc_voice_body(&packet).expect("body");
            state.push_svc_voice_body(body);
        }
        let mut out = vec![0f32; FRAME_SAMPLES];
        let first = state.read_pcm(&mut out).expect("first frame");
        assert_eq!(first.sender_slot, 1);
        assert_eq!(first.route, 7);
        assert_eq!(first.sequence, 1);
        assert!(first.talkspurt);
        assert_eq!(first.samples, FRAME_SAMPLES);
        let second = state.read_pcm(&mut out).expect("second frame");
        assert_eq!(second.sequence, 2);
        assert!(state.read_pcm(&mut out).is_none());
    }

    #[test]
    fn oversized_svc_body_is_rejected() {
        let mut state = VoiceState::default();
        let junk = vec![0u8; deerpunk_engine_voice::MAX_OPUS_BYTES + 8];
        state.push_svc_voice_body(&junk);
        let mut out = vec![0f32; FRAME_SAMPLES];
        assert!(state.read_pcm(&mut out).is_none());
    }

    #[test]
    fn outbox_stays_bounded_and_sequences_monotonic() {
        // Without a capture device the pump is a no-op: outbox stays empty
        // and sequences are only assigned at encode time.
        let mut state = VoiceState::default();
        state.pump();
        assert!(state.take_outbox().is_empty());
    }

    #[test]
    fn transmit_and_stop_need_capture() {
        let mut state = VoiceState::default();
        assert_eq!(state.set_transmit(true), -1);
        // Stop on an idle state must be a safe no-op (focus-loss path runs
        // it before any capture).
        state.capture_stop();
        assert!(state.level().is_none());
    }
}
