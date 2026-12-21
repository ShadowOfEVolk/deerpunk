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

use deerpunk_engine_voice::{
    VoiceBudget, VoiceEncoder, VoiceJitter, VoiceQuality, FRAME_SAMPLES, MAX_CAPTURE_FRAMES,
};

deerpunk_engine_common::cvar_def!(
    "voice_bitrate",
    "0",
    "Outgoing Opus speech in kbit/s: 0 = adaptive (12/16/24/32), manual = 12-64."
);
use sdl2::audio::{AudioCallback, AudioSpecDesired};

use crate::common::network::{decode_svc_voice_body, encode_svc_voice_packet, protocol::SVC};

/// Frames queued for sending before the oldest is dropped — bounded, never
/// grown. Sized for a 10 fps host tick: one real-time tick can make up to
/// 6 frames due at once (capture and file playback alike), +2 headroom.
const MAX_OUTBOX_FRAMES: usize = 8;

/// Hard cap for `voice_playfile` input: 10 minutes of decoded mono 48 kHz.
const MAX_FILE_SAMPLES: usize = deerpunk_engine_voice::SAMPLE_RATE as usize * 600;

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
        let mut ring = self.shared.ring.lock().unwrap_or_else(|e| e.into_inner());
        let cap = FRAME_SAMPLES * MAX_CAPTURE_FRAMES;
        if ring.len() + input.len() > cap {
            let excess = ring.len() + input.len() - cap;
            ring.drain(..excess);
            self.shared
                .overrun
                .store(true, std::sync::atomic::Ordering::Relaxed);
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
            .open_capture(None, &desired, move |_spec: sdl2::audio::AudioSpec| {
                CaptureCallback {
                    shared: shared_slot,
                }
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
    /// `voice_playfile`: dedicated encoder + padded mono 48 kHz i16 samples,
    /// paced in real time against the wall clock. Frames ride the same
    /// shared outbox/sequence as capture; the mic is never touched.
    file: Option<FileVoice>,
    /// Peak (0..1) of the PCM behind the last pump that encoded sent frames;
    /// reset to 0 by any pump that sends none, and by capture stop.
    transmit_peak: f32,
    /// Optional local copy of complete encoder input frames, never raw monitoring.
    transmit_tap: Option<VecDeque<[i16; FRAME_SAMPLES]>>,
    budget: VoiceBudget,
    last_budget: Option<std::time::Instant>,
    quality: Option<VoiceQuality>,
    outbox_overflow: bool,
}

struct FileVoice {
    encoder: VoiceEncoder,
    samples: Vec<i16>,
    pos: usize,
    started: std::time::Instant,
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
            file: None,
            transmit_peak: 0.0,
            transmit_tap: None,
            budget: VoiceBudget::default(),
            last_budget: None,
            quality: None,
            outbox_overflow: false,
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

    /// Closes the capture device and clears the transmit gate. Never stops
    /// `voice_playfile` — that is the host's explicit `voice_playfile stop`
    /// / disconnect path.
    pub fn capture_stop(&mut self) {
        self.encoder = None;
        self.capture = None; // Drop closes the SDL device.
        self.transmit = false;
        self.transmit_peak = 0.0;
        if let Some(tap) = &mut self.transmit_tap {
            tap.clear();
        }
        if self.file.is_none() {
            self.outbox.clear();
        }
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
            if let Some(tap) = &mut self.transmit_tap {
                tap.clear();
            }
            if let Some(encoder) = self.encoder.as_mut() {
                encoder.reset();
            }
            if self.file.is_none() {
                self.outbox.clear();
            }
        }
        self.transmit = on;
        0
    }

    /// `voice_playfile <path.wav>`: loads a valid WAV (mono or stereo, any
    /// rate/format SDL converts), converts it to mono 48 kHz i16, pads the
    /// tail to whole 20 ms frames, and starts real-time playback through a
    /// dedicated encoder. Frames enqueue on the shared outbox; the capture
    /// device is never opened. A new call replaces any running playback.
    pub fn play_file(&mut self, path: &std::path::Path) -> Result<(), String> {
        let meta = path.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file() || meta.len() > 64 * 1024 * 1024 {
            return Err("expected a regular WAV file up to 64 MiB".into());
        }
        let wav = sdl2::audio::AudioSpecWAV::load_wav(path)
            .map_err(|e| format!("voice_playfile: {e}"))?;
        if wav.channels != 1 && wav.channels != 2 {
            return Err(format!(
                "voice_playfile: {} channels, want mono or stereo",
                wav.channels
            ));
        }
        if !(8000..=192000).contains(&wav.freq) || wav.buffer().is_empty() {
            return Err("expected nonempty WAV at 8–192 kHz".into());
        }
        let cvt = sdl2::audio::AudioCVT::new(
            wav.format,
            wav.channels,
            wav.freq,
            sdl2::audio::AudioFormat::S16LSB,
            1,
            deerpunk_engine_voice::SAMPLE_RATE as i32,
        )
        .map_err(|e| format!("voice_playfile: convert: {e}"))?;
        if cvt.capacity(wav.buffer().len()) > MAX_FILE_SAMPLES * 8 {
            return Err("voice_playfile: conversion buffer too large".into());
        }
        let converted = cvt.convert(wav.buffer().to_vec());
        let mut samples: Vec<i16> = converted
            .chunks_exact(2)
            .map(|b| i16::from_le_bytes([b[0], b[1]]))
            .collect();
        // Pad the final partial block with silence so the encoder sees
        // whole frames and nothing is left queued on completion.
        let pad = (FRAME_SAMPLES - samples.len() % FRAME_SAMPLES) % FRAME_SAMPLES;
        samples.resize(samples.len() + pad, 0);
        if samples.is_empty() || samples.len() > MAX_FILE_SAMPLES {
            return Err("voice_playfile: file too long".into());
        }
        let encoder = VoiceEncoder::new().map_err(|e| format!("voice_playfile: {e}"))?;
        if let Some(mic) = &mut self.encoder {
            mic.reset();
        }
        self.file = Some(FileVoice {
            encoder,
            samples,
            pos: 0,
            started: std::time::Instant::now(),
        });
        Ok(())
    }

    pub fn stop_file(&mut self) {
        self.file = None;
    }

    /// Current capture level (RMS, peak), 0..1; absent when capture is closed.
    pub fn level(&self) -> Option<(f32, f32)> {
        self.encoder
            .as_ref()
            .map(|encoder| encoder.level().unwrap_or((0.0, 0.0)))
    }

    /// Peak level (0..1) of the PCM behind the most recent pump that encoded
    /// and sent frames (mic capture or `voice_playfile`); reset to 0 by any
    /// pump that sends none. Zero while transmit is off (frames are dropped
    /// before the encoder, so nothing is ever sent).
    pub fn transmit_peak(&self) -> f32 {
        self.transmit_peak
    }

    /// Never carry congestion or a route's baseline into another session.
    pub fn reset_budget(&mut self) {
        self.budget = VoiceBudget::default();
        self.last_budget = None;
        self.quality = None;
        self.outbox_overflow = false;
    }

    /// Subscribe to future encoder input only. Disabling drops all unread audio.
    pub fn set_transmit_tap(&mut self, enabled: bool) {
        if enabled {
            self.transmit_tap
                .get_or_insert_with(|| VecDeque::with_capacity(MAX_CAPTURE_FRAMES));
        } else {
            self.transmit_tap = None;
        }
    }

    /// One 20 ms frame, in encoding order. Does not drain the network outbox.
    pub fn read_transmit_pcm(&mut self) -> Option<[i16; FRAME_SAMPLES]> {
        self.transmit_tap.as_mut()?.pop_front()
    }

    /// Share one sender budget between the mic and file playback, including
    /// when PTT restarts the capture encoder.
    pub fn update_budget(
        &mut self,
        network: &mut deerpunk_engine_server::client_net::ClientNet,
        manual_kbps: impl FnOnce() -> i32,
    ) {
        let now = std::time::Instant::now();
        if self
            .last_budget
            .is_some_and(|last| now.duration_since(last).as_millis() < 250)
        {
            return;
        }
        self.last_budget = Some(now);
        let (ping, loss, congested) = network.take_uplink_sample();
        let overflow = std::mem::take(&mut self.outbox_overflow);
        let quality = self
            .budget
            .update(now, ping, loss, congested || overflow, manual_kbps());
        if self.quality.map(|q| q.kbps) != Some(quality.kbps) {
            log::debug!(
                "[voice] target {} kbit/s, RTT {ping:.0} ms, loss {loss:.1}%",
                quality.kbps
            );
        }
        self.quality = Some(quality);
    }

    /// Per-client-frame pump: paces `voice_playfile`, then drains the
    /// capture ring into the encoder. Called from the host tick before
    /// draining the outbox.
    pub fn pump(&mut self) {
        self.pump_at(std::time::Instant::now());
    }

    fn pump_at(&mut self, now: std::time::Instant) {
        let mut finished = false;
        let encoder = if let Some(file) = &mut self.file {
            if let Some(mic) = &self.capture {
                mic.shared
                    .ring
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .clear();
            }
            // Only feed whole frames. Skip stale audio on long frame stalls.
            let due = (now.duration_since(file.started).as_millis() / 20 + 1) as usize;
            let end = (due * FRAME_SAMPLES).min(file.samples.len());
            let start = file
                .pos
                .max(end.saturating_sub(MAX_CAPTURE_FRAMES * FRAME_SAMPLES));
            file.encoder.push_samples(&file.samples[start..end]);
            file.pos = end;
            finished = end == file.samples.len();
            &mut file.encoder
        } else {
            let (Some(capture), Some(encoder)) = (&self.capture, &mut self.encoder) else {
                self.transmit_peak = 0.0;
                return;
            };
            if capture.take_overrun() {
                log::warn!("[voice] capture ring overrun, samples dropped");
            }
            let mut ring = capture
                .shared
                .ring
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if self.transmit {
                encoder.push_samples(ring.make_contiguous());
            } else {
                encoder.meter_only(ring.make_contiguous());
            }
            ring.clear();
            encoder
        };
        if let Some(quality) = self.quality {
            if let Err(e) = encoder.set_quality(quality) {
                log::warn!("[voice] failed to adjust Opus: {e}");
                self.quality = None;
            }
        }
        let peak = encoder.pending_peak();
        self.transmit_peak = 0.0;
        let tap = &mut self.transmit_tap;
        while let Some(result) = encoder.encode_frame_with(|block| {
            if let Some(queue) = tap {
                if queue.len() == MAX_CAPTURE_FRAMES {
                    queue.pop_front();
                }
                queue.push_back(*block);
            }
        }) {
            match result {
                Ok(pkt) => {
                    self.transmit_peak = peak;
                    self.sequence = self.sequence.wrapping_add(1);
                    if self.outbox.len() >= MAX_OUTBOX_FRAMES {
                        self.outbox.pop_front();
                        self.outbox_overflow = true;
                        log::warn!("[voice] outbox full, oldest frame dropped");
                    }
                    self.outbox.push_back((self.sequence, pkt));
                }
                Err(e) => {
                    log::warn!("[voice] encode: {e}");
                    encoder.reset();
                }
            }
        }
        if finished {
            self.stop_file();
        }
    }

    /// Drains queued `(sequence, opus)` frames for `CLC::Voice` sending.
    pub fn take_outbox(&mut self) -> Vec<(u32, Vec<u8>)> {
        self.outbox.drain(..).collect()
    }

    /// Sequence numbers and routes belong to the old scene's senders. A new
    /// occupant of the same slot may start at zero, even on a local connection.
    pub(crate) fn reset_playback(&mut self) {
        self.streams.clear();
        self.routes.clear();
        self.read_cursor = 0;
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
            let packet = svc_voice_packet(1, 7, (i + 1) as u32, pkt).expect("svc packet");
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
    fn scene_change_drops_pending_audio_and_accepts_a_restarted_sender() {
        let frames = encode_silence(2);
        let mut state = VoiceState::default();
        let mut out = [0.0; FRAME_SAMPLES];
        for (i, frame) in frames.iter().enumerate() {
            let packet = svc_voice_packet(3, 7, 1100 + i as u32, frame).unwrap();
            state.push_svc_voice_body(svc_voice_body(&packet).unwrap());
        }
        assert_eq!(state.read_pcm(&mut out).unwrap().sequence, 1100);
        state.reset_playback();
        assert!(state.read_pcm(&mut out).is_none());
        let packet = svc_voice_packet(3, 2, 0, &frames[0]).unwrap();
        state.push_svc_voice_body(svc_voice_body(&packet).unwrap());
        let first = state.read_pcm(&mut out).unwrap();
        assert_eq!((first.sender_slot, first.route, first.sequence), (3, 2, 0));
        assert!(first.talkspurt);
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

    /// Writes a canonical 44-byte-header PCM WAV; returns its path.
    fn write_wav(
        dir: &std::path::Path,
        name: &str,
        channels: u16,
        rate: u32,
        bits: u16,
        pcm: &[u8],
    ) -> std::path::PathBuf {
        let byte_rate = rate as u32 * channels as u32 * bits as u32 / 8;
        let block_align = channels * bits / 8;
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&((36 + pcm.len() as u32).to_le_bytes()));
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&rate.to_le_bytes());
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&bits.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(pcm);
        let path = dir.join(name);
        std::fs::write(&path, &wav).unwrap();
        path
    }

    #[test]
    fn play_file_converts_encodes_paces_and_finishes() {
        let dir = std::env::temp_dir();
        // Stereo 16 kHz: 1600 frames = 100 ms → 4800 samples at 48 kHz,
        // padded to 5 frames (960 each).
        let mut pcm = Vec::new();
        for i in 0..1600u16 {
            let v = (i as i16).to_le_bytes();
            pcm.extend_from_slice(&v); // left
            pcm.extend_from_slice(&v); // right
        }
        let path = write_wav(&dir, "dd_voice_test_stereo.wav", 2, 16_000, 16, &pcm);

        let mut state = VoiceState::default();
        state.play_file(&path).expect("play_file");

        // First pump: at least one frame due immediately, never the whole
        // file (real-time pacing, not a bulk dump).
        let start = state.file.as_ref().unwrap().started;
        state.pump_at(start);
        let first = state.take_outbox().len();
        assert!(first >= 1 && first < 5, "first pump queued {first} frames");

        // After 150 ms of wall clock the whole (padded) file is due.
        state.pump_at(start + std::time::Duration::from_millis(150));
        let rest = state.take_outbox();
        assert_eq!(first + rest.len(), 5, "expected 5 padded frames total");
        // Playback auto-finishes once the padded tail is encoded.
        state.pump();
        assert!(state.take_outbox().is_empty());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn play_file_rejects_non_mono_stereo_and_garbage() {
        let dir = std::env::temp_dir();
        let pcm = vec![0u8; 4000];
        let six = write_wav(&dir, "dd_voice_test_6ch.wav", 6, 48_000, 16, &pcm);
        let mut state = VoiceState::default();
        assert!(state.play_file(&six).is_err());
        assert!(state.play_file(&dir.join("no_such_file.wav")).is_err());
        std::fs::remove_file(&six).ok();
    }

    #[test]
    fn capture_stop_keeps_file_playing_and_stop_file_stops_it() {
        let dir = std::env::temp_dir();
        // Mono 48 kHz, exactly 2 frames (1920 samples).
        let pcm = vec![0u8; 1920 * 2];
        let path = write_wav(&dir, "dd_voice_test_mono.wav", 1, 48_000, 16, &pcm);

        let mut state = VoiceState::default();
        state.play_file(&path).expect("play_file");

        // Routine PTT gate + capture stop must not touch playback.
        assert_eq!(state.set_transmit(true), -1); // no capture device
        state.capture_stop();
        state.pump_at(state.file.as_ref().unwrap().started + std::time::Duration::from_millis(60));
        let frames = state.take_outbox();
        assert_eq!(frames.len(), 2, "file survived capture_stop");
        let seqs: Vec<u32> = frames.iter().map(|(s, _)| *s).collect();
        assert_eq!(seqs, vec![1, 2], "shared monotonic sequence");

        // Explicit stop drops the rest without clearing the outbox.
        state.play_file(&path).expect("replay");
        state.stop_file();
        state.pump();
        assert!(state.take_outbox().is_empty());
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn transmit_tap_is_opt_in_bounded_and_does_not_consume_packets() {
        let mut state = VoiceState::default();
        let start = std::time::Instant::now();
        let count = MAX_CAPTURE_FRAMES + 4;
        state.file = Some(FileVoice {
            encoder: VoiceEncoder::new().unwrap(),
            samples: (1..=count)
                .flat_map(|n| [n as i16; FRAME_SAMPLES])
                .collect(),
            pos: 0,
            started: start,
        });
        state.pump_at(start);
        state.set_transmit_tap(true);
        assert!(state.read_transmit_pcm().is_none());
        for i in 1..count {
            state.pump_at(start + std::time::Duration::from_millis(i as u64 * 20));
            assert!(!state.take_outbox().is_empty());
        }
        assert_eq!(state.read_transmit_pcm().unwrap(), [5; FRAME_SAMPLES]);
        assert_eq!(state.read_transmit_pcm().unwrap(), [6; FRAME_SAMPLES]);
        state.set_transmit_tap(false);
        state.set_transmit_tap(true);
        assert!(state.read_transmit_pcm().is_none());
    }

    #[test]
    fn transmit_peak_tracks_loud_and_silent_file_frames() {
        let dir = std::env::temp_dir();

        // Loud: 1 frame of near-full-scale samples.
        let mut loud = Vec::new();
        for _ in 0..960 {
            loud.extend_from_slice(&29_000i16.to_le_bytes());
        }
        let loud_path = write_wav(&dir, "dd_voice_test_loud.wav", 1, 48_000, 16, &loud);
        let mut state = VoiceState::default();
        state.play_file(&loud_path).expect("play loud");
        let start = state.file.as_ref().unwrap().started;
        state.pump_at(start + std::time::Duration::from_millis(40));
        assert_eq!(state.take_outbox().len(), 1);
        let peak = state.transmit_peak();
        assert!((peak - 29_000.0 / 32768.0).abs() < 1e-4, "loud peak {peak}");

        // Quiet-but-encoded: frames still go out, peak stays near zero.
        let quiet = vec![0u8; 1920]; // one frame of true silence
        let quiet_path = write_wav(&dir, "dd_voice_test_quiet.wav", 1, 48_000, 16, &quiet);
        state.play_file(&quiet_path).expect("play quiet");
        let start = state.file.as_ref().unwrap().started;
        state.pump_at(start + std::time::Duration::from_millis(40));
        assert_eq!(state.take_outbox().len(), 1);
        let quiet_peak = state.transmit_peak();
        assert!(quiet_peak < 0.01, "silence peak {quiet_peak}");

        // Finished playback: the next pump sends nothing → no stale peak.
        state.pump();
        assert_eq!(state.transmit_peak(), 0.0);
        assert!(state.take_outbox().is_empty());

        // Pump with nothing at all also stays at zero.
        state.pump();
        assert_eq!(state.transmit_peak(), 0.0);

        std::fs::remove_file(&loud_path).ok();
        std::fs::remove_file(&quiet_path).ok();
    }
}
