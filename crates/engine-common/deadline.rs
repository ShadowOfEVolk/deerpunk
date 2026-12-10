//! Blocking waits to an absolute deadline, woken by the OS timer — no polling, no spinning.
//!
//! The server loop needs sub-millisecond pacing without a `sleep(200us)` poll
//! loop and without a spin crate: each platform sleeps on its own timer until
//! an absolute deadline ([`sleep_until`]), and [`Ticker`] lays the deadlines
//! out on an absolute grid so the rate cannot drift with the wake jitter.

use std::time::{Duration, Instant};

/// Sleeps until `deadline`; returns at once when it has passed.
pub fn sleep_until(deadline: Instant) {
    match deadline.checked_duration_since(Instant::now()) {
        Some(remaining) if !remaining.is_zero() => platform::sleep(remaining),
        _ => {}
    }
}

/// Fixed-rate tick clock on an absolute grid: the n-th tick is due at `start + n * period`.
///
/// A late wake skips the whole slots it missed — no catch-up. The grid starts
/// at the first [`Ticker::wait`], so a clock that was idle for a while does not
/// deliver a burst when it is first used.
pub struct Ticker {
    period: Duration,
    next: Option<Instant>,
}

impl Ticker {
    pub fn new(period: Duration) -> Self {
        Self { period, next: None }
    }

    /// Changes the period; the already-scheduled next slot stays where it is.
    pub fn set_period(&mut self, period: Duration) {
        self.period = period;
    }

    /// Waits for the next slot (the first call does not wait) and returns how
    /// many whole slots a late wake skipped.
    pub fn wait(&mut self) -> u32 {
        let Some(next) = self.next else {
            // First call: start the grid here rather than at construction, so
            // an idle ticker cannot accumulate deadlines while nothing runs.
            self.next = Some(Instant::now() + self.period);
            return 0;
        };
        sleep_until(next);
        let (next, skipped) = advance(next, self.period, Instant::now());
        self.next = Some(next);
        skipped
    }
}

/// Slot arithmetic, pure: the next deadline and the number of skipped slots
/// for a wake at `now`.
///
/// `next` is the deadline the caller was waiting for. A wake at or after it
/// moves the grid to the first slot strictly after `now`; every whole slot in
/// between is reported as skipped and never run (no catch-up). A wake before
/// `next` cannot happen through [`Ticker`] but keeps the grid unchanged.
fn advance(next: Instant, period: Duration, now: Instant) -> (Instant, u32) {
    let Some(elapsed) = now.checked_duration_since(next) else {
        return (next, 0);
    };
    let slots = elapsed.as_nanos() / period.as_nanos().max(1);
    let skipped = slots.min(u32::MAX as u128) as u32;
    (
        next + period.saturating_mul(skipped.saturating_add(1)),
        skipped,
    )
}

#[cfg(any(target_os = "macos", target_os = "ios"))]
mod platform {
    use std::time::Duration;

    #[repr(C)]
    struct MachTimebase {
        numer: u32,
        denom: u32,
    }

    // libc marks its mach bindings deprecated and lacks `mach_wait_until`
    // entirely, so the three calls we need are declared here.
    extern "C" {
        fn mach_absolute_time() -> u64;
        fn mach_timebase_info(info: *mut MachTimebase) -> i32;
        fn mach_wait_until(deadline: u64) -> i32;
    }

    pub fn sleep(remaining: Duration) {
        let mut timebase = MachTimebase { numer: 0, denom: 0 };
        // SAFETY: `timebase` is a valid, writable struct the call fills in.
        unsafe { mach_timebase_info(&mut timebase) };
        if timebase.numer == 0 || timebase.denom == 0 {
            // No usable conversion: the portable wait is the only option left.
            std::thread::sleep(remaining);
            return;
        }
        // Mach ticks are `numer / denom` nanoseconds; convert the remaining
        // time and add it to the current absolute time.
        let ticks = (remaining.as_nanos() * timebase.denom as u128 / timebase.numer as u128) as u64;
        // SAFETY: `mach_absolute_time` and `mach_wait_until` are thread-safe
        // and take no pointers.
        let deadline = unsafe { mach_absolute_time() }.saturating_add(ticks);
        // A spurious wake reports a non-zero status; retrying the same
        // absolute deadline is correct and returns at once once it is due.
        // The `deadline` check bounds the retries so this cannot spin forever.
        while unsafe { mach_wait_until(deadline) } != 0 {
            if unsafe { mach_absolute_time() } >= deadline {
                break;
            }
        }
    }
}

#[cfg(any(
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "netbsd"
))]
mod platform {
    use std::time::Duration;

    pub fn sleep(remaining: Duration) {
        let mut now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `now` is a valid, writable timespec.
        unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut now) };
        let mut deadline = libc::timespec {
            tv_sec: now.tv_sec + remaining.as_secs() as libc::time_t,
            tv_nsec: now.tv_nsec + remaining.subsec_nanos() as libc::c_long,
        };
        if deadline.tv_nsec >= 1_000_000_000 {
            deadline.tv_sec += 1;
            deadline.tv_nsec -= 1_000_000_000;
        }
        // An absolute deadline on the monotonic clock: `TIMER_ABSTIME` makes
        // the kernel wake us at the due time, and an `EINTR` retry cannot
        // stretch the wait because the deadline does not move.
        while unsafe {
            libc::clock_nanosleep(
                libc::CLOCK_MONOTONIC,
                libc::TIMER_ABSTIME,
                &deadline,
                std::ptr::null_mut(),
            )
        } == libc::EINTR
        {}
    }
}

#[cfg(windows)]
mod platform {
    use std::time::Duration;

    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Threading::{
        CreateWaitableTimerExW, SetWaitableTimer, WaitForSingleObject,
        CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS,
    };

    pub fn sleep(remaining: Duration) {
        // Negative due time = relative, in 100 ns units (at least one).
        let units = (remaining.as_nanos() / 100).min(i64::MAX as u128) as i64;
        let due = -units.max(1);
        // SAFETY: the arguments are null/plain values; the returned handle is
        // closed below on every path that succeeds.
        let mut timer = unsafe {
            CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                TIMER_ALL_ACCESS,
            )
        };
        if timer.is_null() {
            // High-resolution timers need Windows 10 1803+; the plain flag is
            // the documented fallback on older systems.
            timer = unsafe {
                CreateWaitableTimerExW(std::ptr::null(), std::ptr::null(), 0, TIMER_ALL_ACCESS)
            };
        }
        if timer.is_null() {
            // No usable timer: the portable wait is the only option left.
            std::thread::sleep(remaining);
            return;
        }
        // SAFETY: `timer` is a live handle from `CreateWaitableTimerExW`;
        // `due` outlives the call.
        let armed = unsafe { SetWaitableTimer(timer, &due, 0, None, std::ptr::null(), 0) };
        if armed != 0 {
            // SAFETY: `timer` is live; an infinite wait on a non-signaled
            // timer ends when the due time fires.
            let _ = unsafe { WaitForSingleObject(timer, u32::MAX) };
        }
        // SAFETY: `timer` is live and not used after this.
        unsafe { CloseHandle(timer) };
        if armed == 0 {
            std::thread::sleep(remaining);
        }
    }
}

#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android",
    target_os = "freebsd",
    target_os = "dragonfly",
    target_os = "netbsd",
    windows
)))]
mod platform {
    use std::time::Duration;

    pub fn sleep(remaining: Duration) {
        std::thread::sleep(remaining);
    }
}

#[cfg(test)]
mod tests {
    use super::{advance, sleep_until};
    use std::time::{Duration, Instant};

    const TICK: Duration = Duration::from_millis(40);

    #[test]
    fn on_time_wake_keeps_the_grid_and_skips_nothing() {
        let start = Instant::now();
        let (next, skipped) = advance(start, TICK, start);
        assert_eq!(skipped, 0);
        assert_eq!(next, start + TICK);
    }

    #[test]
    fn a_wake_before_the_deadline_skips_nothing() {
        let start = Instant::now();
        let next = start + TICK;
        let (out, skipped) = advance(next, TICK, start);
        assert_eq!(skipped, 0);
        assert_eq!(out, next);
    }

    #[test]
    fn a_wake_three_and_a_half_periods_late_skips_three() {
        let start = Instant::now();
        let (next, skipped) = advance(start, TICK, start + Duration::from_millis(140));
        assert_eq!(skipped, 3);
        // Lands on the first grid slot after the wake.
        assert_eq!(next, start + Duration::from_millis(160));
    }

    #[test]
    fn a_ten_minute_stall_at_30hz_skips_the_missed_slots() {
        let start = Instant::now();
        let tick = Duration::from_secs_f64(1.0 / 30.0);
        let (next, skipped) = advance(start, tick, start + Duration::from_secs(600));
        assert_eq!(skipped, 18_000);
        assert!(next > start + Duration::from_secs(600));
    }

    #[test]
    #[ignore = "diagnostic: run with --ignored --nocapture"]
    fn sleep_accuracy_diagnostic() {
        const DEADLINES: u32 = 300;
        const PERIOD: Duration = Duration::from_millis(33);

        let mut total = Duration::ZERO;
        let mut max = Duration::ZERO;
        let mut deadline = Instant::now() + PERIOD;
        for _ in 0..DEADLINES {
            sleep_until(deadline);
            let overshoot = Instant::now().saturating_duration_since(deadline);
            total += overshoot;
            max = max.max(overshoot);
            deadline += PERIOD;
        }
        println!(
            "sleep_until: {DEADLINES} deadlines {:.0}ms apart — average overshoot {:.1}us, max {:.1}us",
            PERIOD.as_secs_f64() * 1000.0,
            total.as_secs_f64() / DEADLINES as f64 * 1e6,
            max.as_secs_f64() * 1e6
        );
    }
}
