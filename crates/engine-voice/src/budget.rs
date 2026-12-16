//! Speech uplink controller, sampled at 4 Hz per connection.
use std::time::{Duration, Instant};

const RATES: [i32; 4] = [32, 24, 16, 12];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VoiceQuality {
    /// Opus target, in kilobits per second.
    pub kbps: i32,
    /// Expected packet loss for the Opus redundancy estimator, in percent.
    pub loss_percent: i32,
}

/// Per-sender link history. A stable long-distance link is not congestion.
#[derive(Default)]
pub struct VoiceBudget {
    step: usize,
    baseline: f32,
    last_ping: f32,
    jitter: f32,
    recovering: Option<Instant>,
}

impl VoiceBudget {
    /// Drop quickly, recover one step per ten stable seconds. Manual bitrate
    /// overrides the ladder without disabling loss-aware redundancy.
    pub fn update(
        &mut self,
        now: Instant,
        rtt_ms: f32,
        loss_percent: f32,
        congested: bool,
        manual_kbps: i32,
    ) -> VoiceQuality {
        if rtt_ms > 0. {
            if self.baseline == 0. {
                self.baseline = rtt_ms;
                self.last_ping = rtt_ms;
            }
            self.jitter += ((rtt_ms - self.last_ping).abs() - self.jitter) * 0.25;
            self.last_ping = rtt_ms;
            // Follow falling RTT immediately, but let a new stable route settle slowly.
            self.baseline = rtt_ms.min(self.baseline + (rtt_ms - self.baseline) / 32.);
        }
        let pressure = (rtt_ms - self.baseline).max(self.jitter * 3.);
        let target = if congested || loss_percent >= 12. || pressure >= 180. {
            3
        } else if loss_percent >= 5. || pressure >= 90. {
            2
        } else if loss_percent >= 2. || pressure >= 40. {
            1
        } else {
            0
        };
        if target >= self.step {
            self.step = target;
            self.recovering = None;
        } else if now.duration_since(*self.recovering.get_or_insert(now)) >= Duration::from_secs(10)
        {
            self.step -= 1;
            self.recovering = Some(now);
        }
        VoiceQuality {
            kbps: if manual_kbps > 0 {
                manual_kbps.clamp(12, 64)
            } else {
                RATES[self.step]
            },
            // Even a listen host with a perfect local uplink has remote listeners.
            loss_percent: loss_percent.round().clamp(5., 100.) as i32,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn steady_loss_selects_a_tier_not_a_perpetual_downgrade() {
        let mut b = VoiceBudget::default();
        let now = Instant::now();
        for (loss, rate) in [(0., 32), (2., 24), (5., 16), (15., 12)] {
            for _ in 0..8 {
                assert_eq!(b.update(now, 200., loss, false, 0).kbps, rate);
            }
        }
        for (seconds, rate) in [(0, 12), (9, 12), (10, 16), (20, 24), (30, 32)] {
            assert_eq!(
                b.update(now + Duration::from_secs(seconds), 200., 0., false, 0)
                    .kbps,
                rate
            );
        }
    }

    #[test]
    fn route_change_recovers_and_queue_pressure_yields_to_manual_rate() {
        let mut b = VoiceBudget::default();
        let mut now = Instant::now();
        b.update(now, 20., 0., false, 0);
        assert!(b.update(now, 200., 0., false, 0).kbps < 32);
        for _ in 0..240 {
            now += Duration::from_millis(250);
            b.update(now, 200., 0., false, 0);
        }
        assert_eq!(b.update(now, 200., 0., false, 0).kbps, 32);
        assert_eq!(b.update(now, 200., 0., true, 0).kbps, 12);
        for (manual, rate) in [(1, 12), (28, 28), (128, 64)] {
            assert_eq!(
                b.update(now, 200., 9., true, manual),
                VoiceQuality {
                    kbps: rate,
                    loss_percent: 9
                }
            );
        }
    }
}
