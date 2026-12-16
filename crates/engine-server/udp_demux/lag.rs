//! Per-link UDP lag simulation: delay + jitter + loss for client/server links.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::time::{Duration, Instant};

use rand::Rng;

/// Max packets buffered per link; further packets are dropped like on a real full queue.
const LINK_QUEUE_CAP: usize = 2048;

struct Queued {
    deadline: Instant,
    seq: u64,
    data: Box<[u8]>,
}

// Min-deadline first (heap is a max-heap), FIFO on equal deadlines.
impl Ord for Queued {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .deadline
            .cmp(&self.deadline)
            .then(other.seq.cmp(&self.seq))
    }
}

impl Eq for Queued {}

impl PartialEq for Queued {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl PartialOrd for Queued {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// One simulated network link (one direction).
#[derive(Default)]
pub(super) struct Link {
    queue: BinaryHeap<Queued>,
    next_seq: u64,
}

impl Link {
    /// Queue one direction with symmetric jitter around half the round trip.
    /// Returns `true` when the packet is queued or dropped by the link (caller must not send it),
    /// `false` when it bypasses simulation (no loss, no delay; caller sends immediately).
    pub(super) fn enqueue(
        &mut self,
        now: Instant,
        data: &[u8],
        half_rtt: Duration,
        jitter: Duration,
        loss_percent: f32,
    ) -> bool {
        // Loss roll happens even on zero-delay links.
        if loss_percent > 0.0 && rand::thread_rng().gen_bool(f64::from(loss_percent) / 100.) {
            return true; // dropped
        }
        if half_rtt.is_zero() && jitter.is_zero() {
            return false; // bypass, no allocation
        }
        if self.queue.len() >= LINK_QUEUE_CAP {
            return true; // dropped, queue full
        }
        let delay = if jitter.is_zero() {
            half_rtt
        } else {
            let spread = jitter.as_micros() as i64;
            let offset = rand::thread_rng().gen_range(-spread..=spread);
            Duration::from_micros((half_rtt.as_micros() as i64 + offset).max(0) as u64)
        };
        self.queue.push(Queued {
            deadline: now + delay,
            seq: self.next_seq,
            data: data.into(),
        });
        self.next_seq += 1;
        true
    }

    /// Earliest packet unconditionally, ignoring its deadline; used to drain on disable.
    pub(super) fn pop_next(&mut self) -> Option<Box<[u8]>> {
        self.queue.pop().map(|queued| queued.data)
    }

    /// Packet whose delivery deadline has passed, if any.
    pub(super) fn pop(&mut self, now: Instant) -> Option<Box<[u8]>> {
        if self
            .queue
            .peek()
            .is_some_and(|queued| queued.deadline <= now)
        {
            self.pop_next()
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    const HALF_RTT: Duration = Duration::from_millis(50);
    const RTT: Duration = Duration::from_millis(100);

    #[test]
    fn two_links_delay_independently() {
        let t0 = Instant::now();
        let mut a = Link::default();
        let mut b = Link::default();

        assert!(a.enqueue(t0, b"alpha", HALF_RTT, Duration::ZERO, 0.0));
        assert!(a.pop(t0 + HALF_RTT - Duration::from_millis(1)).is_none());
        let packet = a.pop(t0 + HALF_RTT).unwrap();
        assert!(b.enqueue(t0 + HALF_RTT, &packet, HALF_RTT, Duration::ZERO, 0.0));
        assert!(b.pop(t0 + RTT - Duration::from_millis(1)).is_none());
        assert_eq!(b.pop(t0 + RTT).as_deref(), Some(&b"alpha"[..]));
    }

    #[test]
    fn loss_100_percent_drops_without_queueing() {
        let t0 = Instant::now();
        let mut link = Link::default();

        assert!(link.enqueue(t0, b"lost", HALF_RTT, Duration::ZERO, 100.0));
        assert_eq!(link.pop_next(), None);
    }

    #[test]
    fn jitter_stays_in_bounds() {
        let t0 = Instant::now();
        let mut link = Link::default();
        let jitter = Duration::from_millis(30);

        for i in 0..32u8 {
            assert!(link.enqueue(t0, &[i], HALF_RTT, jitter, 0.0));
        }

        assert!(link
            .pop(t0 + HALF_RTT - jitter - Duration::from_micros(1))
            .is_none());
        let mut delivered = Vec::new();
        while let Some(packet) = link.pop(t0 + HALF_RTT + jitter) {
            delivered.push(packet[0]);
        }
        delivered.sort_unstable();
        assert_eq!(delivered, (0..32u8).collect::<Vec<_>>());
    }

    #[test]
    fn zero_delay_bypasses_after_loss_roll() {
        let t0 = Instant::now();
        let mut link = Link::default();

        assert!(link.enqueue(t0, b"lost", Duration::ZERO, Duration::ZERO, 100.0));
        assert!(!link.enqueue(t0, b"fast", Duration::ZERO, Duration::ZERO, 0.0));
        assert_eq!(link.pop_next(), None);
    }

    #[test]
    fn fifo_on_equal_deadlines() {
        let t0 = Instant::now();
        let mut link = Link::default();

        for i in 0..8u8 {
            assert!(link.enqueue(t0, &[i], HALF_RTT, Duration::ZERO, 0.0));
        }

        for i in 0..8u8 {
            assert_eq!(link.pop(t0 + RTT).as_deref(), Some(&[i][..]));
        }
        assert_eq!(link.pop(t0 + RTT), None);
    }

    #[test]
    fn pop_next_drains_beyond_deadline() {
        let t0 = Instant::now();
        let mut link = Link::default();

        assert!(link.enqueue(t0, b"early", HALF_RTT, Duration::ZERO, 0.0));
        assert!(link.enqueue(t0, b"later", HALF_RTT * 4, Duration::ZERO, 0.0));

        // Nothing due yet, but drain-on-disable must still extract both, earliest first.
        assert_eq!(link.pop(t0), None);
        assert_eq!(link.pop_next().as_deref(), Some(&b"early"[..]));
        assert_eq!(link.pop_next().as_deref(), Some(&b"later"[..]));
        assert_eq!(link.pop_next(), None);
    }
}
