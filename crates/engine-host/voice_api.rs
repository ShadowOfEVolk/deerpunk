//! `v1:voice:*` client binds — capture control and PCM pull on the main
//! thread. Server-side `receive`/`send` live in `server_ctx` (facade ctx).
//! Slots in `read_pcm` results are engine-internal (0-based, same as
//! `pop_client_command`).

use deerpunk_engine_macro as methoddb;
use deerpunk_engine_voice::FRAME_SAMPLES;

use crate::Host;

#[methoddb::namespace(name = "v1:voice", on_host, scope = ["client"])]
impl Host {
    /// Open the microphone (SDL capture, 48 kHz mono → Opus 20 ms frames).
    /// Capture is explicit-only; there is no hidden activation.
    #[methoddb::bind(name = "capture_start")]
    pub fn api_voice_capture_start(&mut self) -> i32 {
        #[cfg(not(feature = "client"))]
        {
            return -1;
        }
        #[cfg(feature = "client")]
        {
            let Some(voice) = self.client_engine.as_mut().and_then(|c| c.voice.as_mut()) else {
                return -1;
            };
            voice.capture_start()
        }
    }

    /// Close the microphone. Also called by the engine on window focus loss.
    #[methoddb::bind(name = "capture_stop")]
    pub fn api_voice_capture_stop(&mut self) -> i32 {
        #[cfg(not(feature = "client"))]
        {
            return -1;
        }
        #[cfg(feature = "client")]
        {
            let Some(voice) = self.client_engine.as_mut().and_then(|c| c.voice.as_mut()) else {
                return -1;
            };
            voice.capture_stop();
            0
        }
    }

    /// Transmit gate, independent from capture; `false` drops frames at the
    /// encoder input (no buffering while silent).
    #[methoddb::bind(name = "set_transmit")]
    pub fn api_voice_set_transmit(&mut self, on: bool) -> i32 {
        #[cfg(not(feature = "client"))]
        {
            let _ = on;
            return -1;
        }
        #[cfg(feature = "client")]
        {
            let Some(voice) = self.client_engine.as_mut().and_then(|c| c.voice.as_mut()) else {
                return -1;
            };
            voice.set_transmit(on)
        }
    }

    /// Opt into a bounded local copy of outgoing PCM. Never opens a device.
    #[methoddb::bind(name = "set_transmit_tap")]
    pub fn api_voice_set_transmit_tap(&mut self, enabled: bool) -> i32 {
        #[cfg(feature = "client")]
        if let Some(voice) = self.client_engine.as_mut().and_then(|c| c.voice.as_mut()) {
            voice.set_transmit_tap(enabled);
            return 0;
        }
        #[cfg(not(feature = "client"))]
        let _ = enabled;
        -1
    }

    /// Copy one outgoing 48 kHz mono signed-16 native-endian block to caller
    /// storage. Capacity and return value are bytes. Zero means no new block.
    #[methoddb::bind(name = "read_transmit_pcm")]
    pub fn api_voice_read_transmit_pcm(&mut self, out: *mut u8, capacity: usize) -> i32 {
        const BYTES: usize = std::mem::size_of::<[i16; FRAME_SAMPLES]>();
        if out.is_null() || capacity < BYTES {
            return -1;
        }
        #[cfg(feature = "client")]
        if let Some(voice) = self.client_engine.as_mut().and_then(|c| c.voice.as_mut()) {
            let Some(block) = voice.read_transmit_pcm() else {
                return 0;
            };
            // SAFETY: the caller supplies at least BYTES writable bytes. The
            // owned stack block is disjoint and we require no output alignment.
            unsafe { std::ptr::copy_nonoverlapping(block.as_ptr().cast::<u8>(), out, BYTES) };
            return BYTES as i32;
        }
        -1
    }

    /// Peak of the last outgoing voice burst, independent of mic monitoring.
    #[methoddb::bind(name = "transmit_peak")]
    pub fn api_voice_transmit_peak(&mut self) -> f32 {
        #[cfg(feature = "client")]
        if let Some(voice) = self.client_engine.as_ref().and_then(|c| c.voice.as_ref()) {
            return voice.transmit_peak();
        }
        0.0
    }

    /// Current capture level into `(out_rms, out_peak)`, 0..1; `0` while
    /// capture is open (initially zero), `-1` otherwise.
    #[methoddb::bind(name = "level")]
    pub fn api_voice_level(&mut self, out_rms: *mut f32, out_peak: *mut f32) -> i32 {
        if out_rms.is_null() || out_peak.is_null() {
            return -1;
        }
        #[cfg(not(feature = "client"))]
        {
            return -1;
        }
        #[cfg(feature = "client")]
        {
            let Some(voice) = self.client_engine.as_ref().and_then(|c| c.voice.as_ref()) else {
                return -1;
            };
            let Some((rms, peak)) = voice.level() else {
                return -1;
            };
            unsafe {
                *out_rms = rms;
                *out_peak = peak;
            }
            0
        }
    }

    /// Pull one decoded voice frame into `out_pcm` (capacity
    /// `out_pcm_len` f32 samples, needs ≥ 960). Metadata: sender slot
    /// (engine-internal, 0-based), route byte, encode-time sequence,
    /// talkspurt flag. Returns the sample count, `0` when silent, negative
    /// on invalid args. Reorder/PLC already resolved — a lost packet is
    /// silence, never replayed from another sender.
    #[methoddb::bind(name = "read_pcm")]
    pub fn api_voice_read_pcm(
        &mut self,
        out_client: *mut f32,
        out_route: *mut f32,
        out_seq: *mut f32,
        out_talkspurt: *mut f32,
        out_pcm: *mut f32,
        out_pcm_len: usize,
    ) -> i32 {
        if out_client.is_null()
            || out_route.is_null()
            || out_seq.is_null()
            || out_talkspurt.is_null()
            || out_pcm.is_null()
        {
            return -1;
        }
        #[cfg(not(feature = "client"))]
        {
            return -1;
        }
        #[cfg(feature = "client")]
        {
            let Some(voice) = self.client_engine.as_mut().and_then(|c| c.voice.as_mut()) else {
                return -1;
            };
            // The jitter delivers at most one 960-sample frame per call;
            // keep the raw slice inside the caller-provided bounds.
            let out =
                unsafe { std::slice::from_raw_parts_mut(out_pcm, out_pcm_len.min(FRAME_SAMPLES)) };
            let Some(read) = voice.read_pcm(out) else {
                return 0;
            };
            unsafe {
                *out_client = read.sender_slot as f32;
                *out_route = read.route as f32;
                *out_seq = read.sequence as f32;
                *out_talkspurt = if read.talkspurt { 1.0 } else { 0.0 };
            }
            read.samples as i32
        }
    }
}
