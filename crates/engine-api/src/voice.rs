//! `v1:voice:*` — pull-based voice transport primitives.
//!
//! The engine owns capture (SDL), the Opus codec, bounded queues and the
//! jitter/PLC pipeline; the gamelib owns PTT policy, routing and mixing.
//! Methods resolve lazily: a server gamelib has no capture methods and a
//! client gamelib has no relay methods — unresolved ones report
//! [`VoiceError::Unsupported`] instead of panicking.
//!
//! Slots are engine-internal connection slots (0-based, same as
//! `pop_client_command`). The route byte is opaque engine-side: one decoder
//! per sender, so route is metadata for the game's playback policy.

use crate::Resolver;

/// Maximum RMS and peak across 20 ms blocks completed in the latest
/// capture update with new levels, both in 0..1.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceLevel {
    pub rms: f32,
    pub peak: f32,
}

/// One validated client frame polled from the server relay.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoicePacket {
    /// Engine-internal sender connection slot.
    pub sender: u8,
    /// Game-defined routing byte (opaque to the engine).
    pub route: u8,
    /// Encode-time sequence from the packet (wire-truthful, not a receive
    /// counter).
    pub sequence: u32,
    /// Opus bytes copied into the caller's buffer.
    pub len: u16,
}

/// One decoded frame pulled from a sender's jitter stream.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceFrame {
    /// Engine-internal sender connection slot.
    pub client: u8,
    /// Route byte of the most recent packet from this sender.
    pub route: u8,
    /// Encode-time sequence of the delivered frame (PLC frames deliver the
    /// missing sequence).
    pub sequence: u32,
    /// First frame after ≥ ~240 ms of silence.
    pub talkspurt: bool,
    /// Samples written to the caller's buffer (≤ 960).
    pub samples: u16,
}

/// Errors returned by unavailable/failing voice primitives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VoiceError {
    /// Method not present in this context (client-only or server-only).
    Unsupported(&'static str),
    /// The engine rejected the call (bad state or invalid argument).
    Failed(String),
}

type CaptureFn = extern "C" fn(*mut u8) -> i32;
type SetTransmitFn = extern "C" fn(*mut u8, i32) -> i32;
type LevelFn = extern "C" fn(*mut u8, *mut f32, *mut f32) -> i32;
type ReadPcmFn =
    extern "C" fn(*mut u8, *mut f32, *mut f32, *mut f32, *mut f32, *mut f32, usize) -> i32;
type ReceiveFn = extern "C" fn(*mut u8, *mut f32, *mut u8, usize) -> i32;
type SendFn = extern "C" fn(*mut u8, u8, u8, u8, u32, *const u8, usize) -> i32;

/// One outgoing 20 ms block, mono signed PCM at 48 kHz.
pub type TransmitPcm = [i16; 960];

#[deerpunk_engine_macro::api_table(VOICE_TAP_API_ABI)]
pub struct VoiceApi {
    ctx: *mut u8,
    capture_start_fn: Option<CaptureFn>,
    capture_stop_fn: Option<CaptureFn>,
    set_transmit_fn: Option<SetTransmitFn>,
    level_fn: Option<LevelFn>,
    transmit_peak_fn: Option<extern "C" fn(*mut u8) -> f32>,
    #[api("v1:voice:set_transmit_tap")]
    set_transmit_tap_fn: Option<extern "C" fn(*mut u8, i32) -> i32>,
    #[api("v1:voice:read_transmit_pcm")]
    read_transmit_pcm_fn: Option<extern "C" fn(*mut u8, *mut u8, usize) -> i32>,
    read_pcm_fn: Option<ReadPcmFn>,
    receive_fn: Option<ReceiveFn>,
    send_fn: Option<SendFn>,
}

unsafe impl Send for VoiceApi {}
unsafe impl Sync for VoiceApi {}

fn resolve_opt(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

fn opt_fn<T: Copy>(r: Resolver, name: &'static str) -> Option<T> {
    resolve_opt(r, name).map(|ptr| unsafe { crate::fn_from_erased::<T>(ptr) })
}

impl VoiceApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            capture_start_fn: opt_fn(r, "v1:voice:capture_start"),
            capture_stop_fn: opt_fn(r, "v1:voice:capture_stop"),
            set_transmit_fn: opt_fn(r, "v1:voice:set_transmit"),
            level_fn: opt_fn(r, "v1:voice:level"),
            transmit_peak_fn: opt_fn(r, "v1:voice:transmit_peak"),
            set_transmit_tap_fn: opt_fn(r, "v1:voice:set_transmit_tap"),
            read_transmit_pcm_fn: opt_fn(r, "v1:voice:read_transmit_pcm"),
            read_pcm_fn: opt_fn(r, "v1:voice:read_pcm"),
            receive_fn: opt_fn(r, "v1:voice:receive"),
            send_fn: opt_fn(r, "v1:voice:send"),
        }
    }

    /// CLIENT — opens the microphone (48 kHz mono, Opus 20 ms). Explicit
    /// start only; the engine also stops capture on window focus loss.
    pub fn capture_start(&self) -> Result<(), VoiceError> {
        let f = self
            .capture_start_fn
            .ok_or(VoiceError::Unsupported("v1:voice:capture_start"))?;
        self.rc("capture_start", f(self.ctx))
    }

    /// CLIENT — closes the microphone.
    pub fn capture_stop(&self) -> Result<(), VoiceError> {
        let f = self
            .capture_stop_fn
            .ok_or(VoiceError::Unsupported("v1:voice:capture_stop"))?;
        self.rc("capture_stop", f(self.ctx))
    }

    /// CLIENT — transmit gate, independent from capture; `false` drops
    /// frames at the encoder input (no buffering while silent).
    pub fn set_transmit(&self, on: bool) -> Result<(), VoiceError> {
        let f = self
            .set_transmit_fn
            .ok_or(VoiceError::Unsupported("v1:voice:set_transmit"))?;
        self.rc("set_transmit", f(self.ctx, on as i32))
    }

    /// CLIENT — peak of outgoing audio (mic or file), zero when silent.
    pub fn transmit_peak(&self) -> Option<f32> {
        self.transmit_peak_fn.map(|f| f(self.ctx))
    }

    /// CLIENT — copy future outgoing frames (mic after transmit gating or
    /// explicit file playback). Does not start capture. Disable to discard.
    pub fn set_transmit_tap(&self, enabled: bool) -> Result<(), VoiceError> {
        let f = self
            .set_transmit_tap_fn
            .ok_or(VoiceError::Unsupported("v1:voice:set_transmit_tap"))?;
        self.rc("set_transmit_tap", f(self.ctx, i32::from(enabled)))
    }

    /// CLIENT — drain one encoder input block; `false` if the queue is empty.
    pub fn read_transmit_pcm(&self, out: &mut TransmitPcm) -> Result<bool, VoiceError> {
        let f = self
            .read_transmit_pcm_fn
            .ok_or(VoiceError::Unsupported("v1:voice:read_transmit_pcm"))?;
        let bytes = std::mem::size_of_val(out);
        match f(self.ctx, out.as_mut_ptr().cast(), bytes) {
            0 => Ok(false),
            n if n == bytes as i32 => Ok(true),
            n => Err(VoiceError::Failed(format!(
                "v1:voice:read_transmit_pcm: {n} bytes"
            ))),
        }
    }

    /// CLIENT — current capture level (RMS, peak), 0..1; zero before the
    /// first block is metered, `None` when capture is closed.
    pub fn level(&self) -> Option<VoiceLevel> {
        let f = self.level_fn?;
        let mut level = VoiceLevel {
            rms: 0.0,
            peak: 0.0,
        };
        let rc = f(self.ctx, &mut level.rms, &mut level.peak);
        if rc == 0 {
            Some(level)
        } else {
            None
        }
    }

    /// CLIENT — pull one decoded frame (PLC/reorder resolved); `Ok(None)`
    /// when every jitter stream is empty. `out` needs ≥ 960 samples.
    pub fn read_pcm(&self, out: &mut [f32]) -> Result<Option<VoiceFrame>, VoiceError> {
        let f = self
            .read_pcm_fn
            .ok_or(VoiceError::Unsupported("v1:voice:read_pcm"))?;
        let mut client = 0.0f32;
        let mut route = 0.0f32;
        let mut seq = 0.0f32;
        let mut talkspurt = 0.0f32;
        let samples = f(
            self.ctx,
            &mut client,
            &mut route,
            &mut seq,
            &mut talkspurt,
            out.as_mut_ptr(),
            out.len(),
        );
        if samples < 0 {
            return Err(VoiceError::Failed("v1:voice:read_pcm failed".into()));
        }
        if samples == 0 {
            return Ok(None);
        }
        // f32 out-params are exact for the small values used here (slots,
        // routes, flags); sequence stays exact below 2^24 frames per
        // capture session.
        Ok(Some(VoiceFrame {
            client: client as u8,
            route: route as u8,
            sequence: seq as u32,
            talkspurt: talkspurt != 0.0,
            samples: samples as u16,
        }))
    }

    /// SERVER — poll one validated client frame; `buf` receives
    /// `[u32 LE sequence][opus]` (header + payload in one buffer).
    pub fn receive(&self, buf: &mut [u8]) -> Result<Option<VoicePacket>, VoiceError> {
        let f = self
            .receive_fn
            .ok_or(VoiceError::Unsupported("v1:voice:receive"))?;
        let mut sender = 0.0f32;
        let n = f(self.ctx, &mut sender, buf.as_mut_ptr(), buf.len());
        if n < 0 {
            return Err(VoiceError::Failed(format!("v1:voice:receive failed: {n}")));
        }
        if n == 0 {
            return Ok(None);
        }
        let n = n as usize;
        if buf.len() < n || n < 5 {
            return Err(VoiceError::Failed("v1:voice:receive short buf".into()));
        }
        Ok(Some(VoicePacket {
            sender: sender as u8,
            route: 0,
            sequence: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            len: (n - 4) as u16,
        }))
    }

    /// SERVER — relay one frame to `recipient` (engine-internal slot). The
    /// engine never decodes; a full delivery queue drops the packet.
    pub fn send(
        &self,
        sender: u8,
        recipient: u8,
        route: u8,
        sequence: u32,
        payload: &[u8],
    ) -> Result<(), VoiceError> {
        let f = self
            .send_fn
            .ok_or(VoiceError::Unsupported("v1:voice:send"))?;
        self.rc(
            "send",
            f(
                self.ctx,
                sender,
                recipient,
                route,
                sequence,
                payload.as_ptr(),
                payload.len(),
            ),
        )
    }

    fn rc(&self, what: &'static str, rc: i32) -> Result<(), VoiceError> {
        if rc == 0 {
            Ok(())
        } else {
            Err(VoiceError::Failed(format!("v1:voice:{what} failed: {rc}")))
        }
    }
}
