//! Pitch-preserving playout correction for mono 48 kHz speech.
use crate::FRAME_SAMPLES;
use std::sync::Arc;

// One waveform-matched splice inside a packet. Its ends stay untouched, so
// switching between adjusted and unmodified packets needs no extra latency.
const OVERLAP: usize = 144;
const MIN_SHIFT: usize = 96;
const MAX_SHIFT: usize = 600;
const START: usize = (FRAME_SAMPLES - OVERLAP - MAX_SHIFT) / 2;

/// One controller per playback queue. Feed it on the producer side, not from
/// the audio callback. Reset at a new talkspurt or a playback discontinuity.
#[derive(Debug, Default)]
pub struct Wsola {
    fill: f32,
    debt: f32,
}

impl Wsola {
    /// `queued` is the number of unplayed samples before adding this frame.
    /// Average over callback bursts; allow a two-frame band around the target.
    /// Only transform when enough timing error has accrued for a speech period.
    pub fn adjust(&mut self, frame: Arc<[f32]>, queued: usize, target: usize) -> Arc<[f32]> {
        if frame.len() != FRAME_SAMPLES {
            return frame;
        }
        let error = (queued as f32 - target as f32) / FRAME_SAMPLES as f32;
        self.fill += (error - self.fill) * 0.125;
        let rate = (self.fill - self.fill.clamp(-1., 1.)) * 0.025;
        if rate == 0. {
            self.debt = 0.;
            return frame;
        }
        self.debt += rate.clamp(-0.05, 0.05) * FRAME_SAMPLES as f32;
        if self.debt.abs() < 240. || self.debt.signum() != rate.signum() {
            return frame;
        }
        // Coarse search with a short refinement. Squared difference penalizes
        // mismatched amplitude as well as phase, including unvoiced consonants.
        let score = |shift: usize, stride: usize| {
            (0..OVERLAP)
                .step_by(stride)
                .map(|i| {
                    let d = frame[START + i] - frame[START + shift + i];
                    d * d
                })
                .sum::<f32>()
        };
        let mut best = MIN_SHIFT;
        let mut cost = f32::INFINITY;
        for shift in (MIN_SHIFT..=MAX_SHIFT).step_by(4) {
            let value = score(shift, 4);
            if value < cost {
                best = shift;
                cost = value;
            }
        }
        cost = f32::INFINITY;
        for shift in (best - 3).max(MIN_SHIFT)..=(best + 3).min(MAX_SHIFT) {
            let value = score(shift, 1);
            if value < cost {
                best = shift;
                cost = value;
            }
        }
        let (left, right) = if self.debt > 0. {
            (START, START + best)
        } else {
            (START + best, START)
        };
        self.debt += left as f32 - right as f32;
        (0..FRAME_SAMPLES + left - right)
            .map(|i| {
                if i < left {
                    frame[i]
                } else if i < left + OVERLAP {
                    let weight = (i - left) as f32 / (OVERLAP - 1) as f32;
                    let a = frame[i];
                    a + (frame[right + i - left] - a) * weight
                } else {
                    frame[right + i - left]
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adapts_both_ways_without_pitch_shift_or_seam_clicks() {
        for queued in [0, 4, 8] {
            let mut w = Wsola::default();
            let mut audio = Vec::new();
            for n in 0..100 {
                let input: Arc<[f32]> = (0..FRAME_SAMPLES)
                    .map(|i| {
                        ((n * FRAME_SAMPLES + i) as f64 * std::f64::consts::TAU * 183. / 48000.)
                            .sin() as f32
                    })
                    .collect();
                let output = w.adjust(input.clone(), queued * FRAME_SAMPLES, 4 * FRAME_SAMPLES);
                if queued == 4 {
                    assert!(Arc::ptr_eq(&input, &output));
                }
                audio.extend_from_slice(&output);
            }
            let ratio = audio.len() as f32 / 96000.;
            match queued {
                0 => assert!((1.03..1.06).contains(&ratio)),
                8 => assert!((0.94..0.97).contains(&ratio)),
                _ => assert_eq!(ratio, 1.),
            }
            let cycles = audio.windows(2).filter(|x| x[0] <= 0. && x[1] > 0.).count();
            assert!((cycles as f32 * 48000. / audio.len() as f32 - 183.).abs() < 1.);
            assert!(audio.windows(2).all(|x| (x[0] - x[1]).abs() < 0.03));
        }
    }
}
