use crate::gamelib_abi::ScheduleSystemFn;
use crate::system_profiler;
use std::ffi::c_void;

pub trait System: Send {
    fn run(&mut self, delta_time: f32);
}

impl<F: FnMut(f32) + Send> System for F {
    fn run(&mut self, delta_time: f32) {
        self(delta_time);
    }
}

/// Gamelib-registered callback (`v1:schedule:add_system`).
pub struct CallbackSystem {
    func: ScheduleSystemFn,
    user_data: *mut c_void,
}

impl CallbackSystem {
    pub fn new(func: ScheduleSystemFn, user_data: *mut c_void) -> Self {
        Self { func, user_data }
    }
}

// Gamelib registers via `v1:schedule:add_system` on the host; user_data
// lifetime is gamelib-owned.
unsafe impl Send for CallbackSystem {}

impl System for CallbackSystem {
    fn run(&mut self, delta_time: f32) {
        (self.func)(delta_time, self.user_data);
    }
}
/// Runs the wrapped system at most `rate_hz` times per second: delta time
/// accumulates between runs and is handed to the inner system when the
/// interval elapses (the accumulated seconds, not the per-tick delta).
/// Skipped ticks cost one float add — the profiler zone for the entry is
/// still opened by [`Schedule::run`], so an idle rate-limited system shows
/// a near-zero self-time row in `sv_showsystems`.
struct RateSystem {
    inner: Box<dyn System>,
    interval: f32,
    accumulated: f32,
}

impl RateSystem {
    fn new(inner: Box<dyn System>, rate_hz: f32) -> Self {
        Self {
            inner,
            interval: 1.0 / rate_hz,
            accumulated: 0.0,
        }
    }
}

impl System for RateSystem {
    fn run(&mut self, delta_time: f32) {
        self.accumulated += delta_time;
        if self.accumulated < self.interval {
            return;
        }
        let dt = std::mem::take(&mut self.accumulated);
        self.inner.run(dt);
    }
}

struct NamedSystem {
    name: String,
    system: Box<dyn System>,
}

pub struct Schedule {
    systems: Vec<NamedSystem>,
}

impl Schedule {
    pub fn new() -> Self {
        Self {
            systems: Vec::new(),
        }
    }

    pub fn add_system<S: System + 'static>(&mut self, system: S) -> &mut Self {
        self.add_named("system", system)
    }

    pub fn add_named<S: System + 'static>(
        &mut self,
        name: impl Into<String>,
        system: S,
    ) -> &mut Self {
        self.systems.push(NamedSystem {
            name: name.into(),
            system: Box::new(system),
        });
        self
    }

    /// Add a named system that runs at most `rate_hz` times per second.
    /// Delta time accumulates between runs; the system receives the
    /// accumulated seconds when it fires. Non-finite or non-positive
    /// `rate_hz` logs a warning and does not register the system.
    pub fn add_named_rate<S: System + 'static>(
        &mut self,
        name: impl Into<String>,
        rate_hz: f32,
        system: S,
    ) -> &mut Self {
        let name = name.into();
        if !rate_hz.is_finite() || rate_hz <= 0.0 {
            log::warn!("[schedule] add_named_rate('{name}'): invalid rate {rate_hz} Hz, system not registered");
            return self;
        }
        self.systems.push(NamedSystem {
            name,
            system: Box::new(RateSystem::new(Box::new(system), rate_hz)),
        });
        self
    }

    pub fn clear(&mut self) {
        self.systems.clear();
    }

    pub fn names(&self) -> impl Iterator<Item = &str> + '_ {
        self.systems.iter().map(|s| s.name.as_str())
    }

    pub fn run(&mut self, delta_time: f32) {
        for entry in &mut self.systems {
            let _g = system_profiler::scope(&entry.name);
            let _g = crate::server_systems::scope(&entry.name);
            entry.system.run(delta_time);
        }
    }
}

impl Default for Schedule {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Default)]
    struct Runs(Arc<Mutex<Vec<f32>>>);

    impl System for Runs {
        fn run(&mut self, delta_time: f32) {
            self.0.lock().unwrap().push(delta_time);
        }
    }

    #[test]
    fn rate_system_fires_once_per_period_with_accumulated_dt() {
        let runs = Arc::new(Mutex::new(Vec::new()));
        let mut schedule = Schedule::new();
        schedule.add_named_rate("rate", 15.0, Runs(runs.clone()));

        // Four 60 Hz ticks ≈ 1/15 s period: three skipped, one fire.
        let tick = 1.0 / 60.0;
        for _ in 0..4 {
            schedule.run(tick);
        }
        let fired = runs.lock().unwrap().clone();
        assert_eq!(fired.len(), 1, "one fire per 15 Hz period, got {fired:?}");
        assert!(
            (fired[0] - 4.0 * tick).abs() < 1e-6,
            "system receives accumulated dt, got {}",
            fired[0]
        );

        // The accumulator restarted: another period is needed for one more fire.
        for _ in 0..3 {
            schedule.run(tick);
        }
        assert_eq!(runs.lock().unwrap().len(), 1);
        schedule.run(tick);
        assert_eq!(runs.lock().unwrap().len(), 2);
    }

    #[test]
    fn rate_system_catches_up_once_after_long_pause() {
        let runs = Arc::new(Mutex::new(Vec::new()));
        let mut schedule = Schedule::new();
        schedule.add_named_rate("rate", 15.0, Runs(runs.clone()));

        // A long pause accumulates, but only ONE fire happens per run() call —
        // no catch-up loops, the surplus is dropped.
        schedule.run(1.0);
        let fired = runs.lock().unwrap().clone();
        assert_eq!(fired, vec![1.0]);
    }

    #[test]
    fn add_named_rate_rejects_invalid_hz() {
        let runs = Arc::new(Mutex::new(Vec::new()));
        let mut schedule = Schedule::new();
        schedule.add_named_rate("zero", 0.0, Runs(runs.clone()));
        schedule.add_named_rate("negative", -10.0, Runs(runs.clone()));
        schedule.add_named_rate("nan", f32::NAN, Runs(runs.clone()));
        schedule.run(1.0);
        assert!(runs.lock().unwrap().is_empty());
        assert_eq!(schedule.names().count(), 0);
    }

    #[test]
    fn named_rate_rows_keep_their_name() {
        let mut schedule = Schedule::new();
        schedule.add_named_rate("dd.use_trace", 15.0, Runs::default());
        assert_eq!(schedule.names().collect::<Vec<_>>(), ["dd.use_trace"]);
    }
}
