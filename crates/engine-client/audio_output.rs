//! SDL2 audio output — the one device every audio renderer feeds.
//!
//! The engine owns a single playback device (48 kHz, stereo, f32, 512-frame
//! blocks). Whoever produces audio plugs in behind an [`AudioOutputHandle`]:
//! the default kira backend installs itself as a [`SampleSource`], a gamelib
//! audio provider (`v1:audio:set_provider`) adds PCM through a [`MixFn`] —
//! both land in the same SDL callback, so there is exactly one mixer and one
//! device no matter which middleware is installed.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

/// Device format the engine asks SDL for (`allowed_changes = 0`, so the
/// callback always receives exactly this).
const SAMPLE_RATE: u32 = 48_000;
const CHANNELS: u32 = 2;
const BUFFER_FRAMES: u32 = 512;

/// Per-sample producer (the kira renderer).
pub trait SampleSource: Send {
    fn on_start_processing(&mut self);
    fn process(&mut self) -> [f32; 2];
}

/// Adds PCM into an interleaved-stereo block (gamelib provider).
pub type MixFn = Box<dyn FnMut(&mut [[f32; 2]]) + Send>;

/// Render state touched by the device callback (and swapped under the same
/// lock from the tick thread). One reusable block — no allocation in steady
/// state once the device settled on its block size.
struct RenderState {
    source: Option<Box<dyn SampleSource>>,
    mixer: Option<MixFn>,
    block: Vec<[f32; 2]>,
}

impl RenderState {
    /// Renders `out.len() / 2` interleaved-stereo frames: the source fills
    /// the block (zeroes where absent), the mixer adds on top. A plain
    /// function on the state so it is testable without a device.
    fn render(&mut self, out: &mut [f32], invalid: &AtomicBool) {
        let frames = out.len() / 2;
        if self.block.len() != frames {
            // No-op once the device callback settled on its block size.
            self.block.resize(frames, [0.0; 2]);
        }
        let block = &mut self.block[..frames];
        for slot in block.iter_mut() {
            *slot = [0.0; 2];
        }
        if let Some(source) = self.source.as_mut() {
            source.on_start_processing();
            for slot in block.iter_mut() {
                *slot = source.process();
            }
        }
        if let Some(mixer) = self.mixer.as_mut() {
            mixer(block);
        }
        // Validate the final sum, not individual sources. Never log on the device thread.
        let mut bad = false;
        for (dst, &sample) in out.iter_mut().zip(block.as_flattened()) {
            *dst = if sample.is_finite() {
                sample.clamp(-1.0, 1.0)
            } else {
                bad = true;
                0.0
            };
        }
        if bad {
            invalid.store(true, Ordering::Relaxed);
        }
    }
}

impl Default for RenderState {
    fn default() -> Self {
        Self {
            source: None,
            mixer: None,
            block: Vec::new(),
        }
    }
}

/// Format facts the device actually opened with.
#[derive(Clone, Copy)]
struct OutputSpec {
    sample_rate: u32,
    channels: u32,
    buffer_frames: u32,
}

struct Shared {
    spec: OutputSpec,
    state: Mutex<RenderState>,
    invalid: AtomicBool,
}

struct DeviceCallback {
    shared: Arc<Shared>,
}

impl sdl2::audio::AudioCallback for DeviceCallback {
    type Channel = f32;

    fn callback(&mut self, out: &mut [Self::Channel]) {
        // Swapping a provider must not block a hardware deadline.
        if let Ok(mut state) = self.shared.state.try_lock() {
            state.render(out, &self.shared.invalid);
        } else {
            out.fill(0.0);
        }
    }
}

/// Cloneable ticket into the shared render state.
#[derive(Clone)]
pub struct AudioOutputHandle {
    shared: Arc<Shared>,
}

impl AudioOutputHandle {
    pub fn sample_rate(&self) -> u32 {
        self.shared.spec.sample_rate
    }

    pub fn channels(&self) -> u32 {
        self.shared.spec.channels
    }

    pub fn buffer_frames(&self) -> u32 {
        self.shared.spec.buffer_frames
    }

    pub fn set_source(&self, source: Option<Box<dyn SampleSource>>) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.source = source;
    }

    pub fn set_mixer(&self, mixer: Option<MixFn>) {
        let mut state = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
        state.mixer = mixer;
    }

    /// Handle over state no device pulls from (tests, backends that never
    /// opened the output).
    pub(crate) fn detached() -> Self {
        Self {
            shared: Arc::new(Shared {
                spec: OutputSpec {
                    sample_rate: SAMPLE_RATE,
                    channels: CHANNELS,
                    buffer_frames: BUFFER_FRAMES,
                },
                state: Mutex::new(RenderState::default()),
                invalid: AtomicBool::new(false),
            }),
        }
    }

    #[cfg(test)]
    pub(crate) fn test_render(&self, out: &mut [f32]) {
        use sdl2::audio::AudioCallback;
        DeviceCallback {
            shared: self.shared.clone(),
        }
        .callback(out);
    }

    #[cfg(test)]
    pub(crate) fn test_mixer_attached(&self) -> bool {
        self.shared
            .state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .mixer
            .is_some()
    }
}

/// The opened SDL playback device. Drop closes it (and the audio subsystem
/// reference) — declared before the backend that borrowed its handle.
pub struct AudioOutput {
    _sdl: sdl2::Sdl,
    audio: sdl2::AudioSubsystem,
    device: sdl2::audio::AudioDevice<DeviceCallback>,
    shared: Arc<Shared>,
    spec: sdl2::audio::AudioSpec,
    warned_invalid: bool,
}

impl AudioOutput {
    pub fn open() -> Result<Self, String> {
        let sdl = sdl2::init()?;
        let audio = sdl.audio()?;
        let desired = sdl2::audio::AudioSpecDesired {
            freq: Some(SAMPLE_RATE as i32),
            channels: Some(CHANNELS as u8),
            samples: Some(BUFFER_FRAMES as u16),
        };
        // rust-sdl2 opens with `allowed_changes = 0`, so the callback closure
        // receives the spec we asked for; stash the shared state it built.
        let mut shared_slot: Option<Arc<Shared>> = None;
        let device = audio.open_playback(None, &desired, |obtained: sdl2::audio::AudioSpec| {
            let shared = Arc::new(Shared {
                spec: OutputSpec {
                    sample_rate: obtained.freq.max(1) as u32,
                    channels: obtained.channels.max(1) as u32,
                    buffer_frames: (obtained.samples as u32).max(1),
                },
                state: Mutex::new(RenderState::default()),
                invalid: AtomicBool::new(false),
            });
            shared_slot = Some(Arc::clone(&shared));
            DeviceCallback { shared }
        })?;
        let shared = shared_slot.expect("open_playback callback builds the shared state");
        let spec = device.spec().clone();
        device.resume();
        log::info!(
            "[client] audio output: driver='{}', {} Hz, {} ch, {} frames/block",
            audio.current_audio_driver(),
            shared.spec.sample_rate,
            shared.spec.channels,
            shared.spec.buffer_frames,
        );
        Ok(Self {
            _sdl: sdl,
            audio,
            device,
            warned_invalid: false,
            shared,
            spec,
        })
    }

    pub(crate) fn report_faults(&mut self) {
        if !self.warned_invalid && self.shared.invalid.load(Ordering::Relaxed) {
            self.warned_invalid = true;
            log::warn!("[client] non-finite audio in final mix; silenced affected samples");
        }
    }

    pub fn handle(&self) -> AudioOutputHandle {
        AudioOutputHandle {
            shared: Arc::clone(&self.shared),
        }
    }

    pub fn spec(&self) -> &sdl2::audio::AudioSpec {
        &self.spec
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Emits a running 1.0 / 0.5 stereo pattern.
    struct FixedSource;

    impl SampleSource for FixedSource {
        fn on_start_processing(&mut self) {}
        fn process(&mut self) -> [f32; 2] {
            [1.0, 0.5]
        }
    }

    #[test]
    fn renders_source_then_adds_mixer_interleaved() {
        let handle = AudioOutputHandle::detached();
        handle.set_source(Some(Box::new(FixedSource)));
        handle.set_mixer(Some(Box::new(|block: &mut [[f32; 2]]| {
            for frame in block.iter_mut() {
                frame[0] += 0.25;
                frame[1] += 0.25;
            }
        })));

        let mut out = vec![0.0f32; 10]; // 5 frames
        handle.test_render(&mut out);
        assert_eq!(
            out,
            vec![1.0, 0.75, 1.0, 0.75, 1.0, 0.75, 1.0, 0.75, 1.0, 0.75]
        );
    }

    #[test]
    fn device_isolates_bad_samples_and_never_waits_for_a_swap() {
        let handle = AudioOutputHandle::detached();
        handle.set_mixer(Some(Box::new(|block| {
            block.copy_from_slice(&[[f32::NAN, -0.25], [f32::INFINITY, -2.0]]);
        })));
        let mut out = [1.0; 4];
        let swap = handle.shared.state.lock().unwrap();
        handle.test_render(&mut out);
        assert_eq!(out, [0.0; 4]);
        drop(swap);
        handle.test_render(&mut out);
        assert_eq!(out, [0.0, -0.25, 0.0, -1.0]);
        assert!(handle.shared.invalid.load(Ordering::Relaxed));
    }

    #[test]
    fn absent_source_silences_the_block() {
        let handle = AudioOutputHandle::detached();
        let mut out = vec![1.0f32; 6];
        handle.test_render(&mut out);
        assert!(out.iter().all(|s| *s == 0.0));
    }

    #[test]
    fn swapping_source_and_mixer_under_the_handle_takes_effect() {
        let handle = AudioOutputHandle::detached();
        handle.set_source(Some(Box::new(FixedSource)));
        let mut out = [0.0f32; 4];
        handle.test_render(&mut out);
        assert_eq!(out, [1.0, 0.5, 1.0, 0.5]);

        handle.set_source(None);
        handle.test_render(&mut out);
        assert_eq!(out, [0.0, 0.0, 0.0, 0.0]);
    }
}
