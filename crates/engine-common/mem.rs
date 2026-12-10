//! Always-on memory accounting.
//!
//! [`CountingAllocator`] wraps [`std::alloc::System`] with a 16-byte header per
//! allocation that records the requested size and the [`Domain`] of the thread
//! that made the allocation. Counters are cache-line padded relaxed atomics, so
//! reading a [`snapshot`] never blocks a writer and the hot path is the system
//! allocator plus a handful of relaxed adds.
//!
//! The binary installs the allocator as the process `#[global_allocator]`. The
//! The main thread labels itself [`Domain::Client`] (everything not attributed
//! more specifically) and opens [`Domain::Render`]/[`Domain::Ui`]/
//! [`Domain::Inspector`] scopes around the renderer, CPU UI and inspector
//! seams; the server simulation thread labels itself [`Domain::Server`] and the
//! audio decode thread [`Domain::Audio`]; asset loading runs under a
//! [`domain_scope(Domain::Assets)`](domain_scope).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Attribution bucket for an allocation.
///
/// This is a `#[repr(usize)]`-style index into every per-domain array; the
/// declaration order is part of the contract (`ALL` and `COUNT` follow it).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Domain {
    Client,
    Server,
    Assets,
    Audio,
    Other,
    /// Main-thread renderer: extract through GPU submit/present.
    Render,
    /// Main-thread CPU UI: RmlUi document update and host Nuklear build.
    Ui,
    /// Main-thread inspector poll: JSON building and WS dispatch.
    Inspector,
    /// Log record formatting/dispatch in the host frame path.
    Log,
}

impl Domain {
    /// Number of domains; also the length of every per-domain array.
    pub const COUNT: usize = 9;

    /// Every domain in declaration order.
    pub const ALL: [Domain; Domain::COUNT] = [
        Domain::Client,
        Domain::Server,
        Domain::Assets,
        Domain::Audio,
        Domain::Other,
        Domain::Render,
        Domain::Ui,
        Domain::Inspector,
        Domain::Log,
    ];

    #[inline]
    const fn index(self) -> usize {
        self as usize
    }

    #[inline]
    const fn from_raw(raw: u8) -> Domain {
        match raw {
            0 => Domain::Client,
            1 => Domain::Server,
            2 => Domain::Assets,
            3 => Domain::Audio,
            4 => Domain::Other,
            5 => Domain::Render,
            6 => Domain::Ui,
            7 => Domain::Inspector,
            8 => Domain::Log,
            _ => Domain::Other,
        }
    }
}

/// Live/peak/cumulative counters for one domain (or a sum of domains).
///
/// `allocs` is the live allocation count, `total_allocs`/`total_bytes` are the
/// monotonic totals since process start (used by [`rates`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Usage {
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub allocs: u64,
    pub total_allocs: u64,
    pub total_bytes: u64,
}

/// Allocation rate for one domain over the last closed window.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Rates {
    pub allocs_per_sec: f64,
    pub bytes_per_sec: f64,
    pub allocs_per_frame: f64,
    pub bytes_per_frame: f64,
}

/// Process-wide view of every domain at one instant.
#[derive(Clone, Copy, Debug, Default)]
pub struct HeapSnapshot {
    pub total: Usage,
    pub domains: [Usage; Domain::COUNT],
}

/// Cache-line-padded counters so adjacent domains never share a line.
#[repr(align(64))]
struct Counters {
    live_bytes: AtomicU64,
    live_allocs: AtomicU64,
    peak_bytes: AtomicU64,
    total_allocs: AtomicU64,
    total_bytes: AtomicU64,
}

impl Counters {
    const fn new() -> Self {
        Self {
            live_bytes: AtomicU64::new(0),
            live_allocs: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            total_allocs: AtomicU64::new(0),
            total_bytes: AtomicU64::new(0),
        }
    }
}

static COUNTERS: [Counters; Domain::COUNT] = [const { Counters::new() }; Domain::COUNT];

// Per-thread attribution label read by the allocator; default `Domain::Other`.
thread_local! {
    static DOMAIN: Cell<u8> = const { Cell::new(Domain::Other as u8) };
}

#[inline]
fn current_domain() -> Domain {
    // `try_with` keeps the allocator from panicking when it runs during thread
    // teardown, after this TLS slot has been destroyed.
    DOMAIN
        .try_with(|c| c.get())
        .map(Domain::from_raw)
        .unwrap_or(Domain::Other)
}

/// Label every subsequent allocation of the calling thread as `domain`.
pub fn set_thread_domain(domain: Domain) {
    let _ = DOMAIN.try_with(|c| c.set(domain as u8));
}

/// RAII guard returned by [`domain_scope`]; restores the previous label on drop.
pub struct DomainGuard {
    prev: u8,
}

impl Drop for DomainGuard {
    fn drop(&mut self) {
        let _ = DOMAIN.try_with(|c| c.set(self.prev));
    }
}

/// Tag allocations made while the returned guard is alive as `domain`.
///
/// Re-entrant: a nested scope restores the label the enclosing scope set.
pub fn domain_scope(domain: Domain) -> DomainGuard {
    let prev = DOMAIN
        .try_with(|c| c.replace(domain as u8))
        .unwrap_or(Domain::Other as u8);
    DomainGuard { prev }
}

#[inline]
fn record_alloc(dom: usize, size: u64) {
    let c = &COUNTERS[dom];
    c.total_allocs.fetch_add(1, Ordering::Relaxed);
    c.total_bytes.fetch_add(size, Ordering::Relaxed);
    let live = c.live_bytes.fetch_add(size, Ordering::Relaxed) + size;
    c.peak_bytes.fetch_max(live, Ordering::Relaxed);
    c.live_allocs.fetch_add(1, Ordering::Relaxed);
}

#[inline]
fn record_free(dom: usize, size: u64) {
    let c = &COUNTERS[dom];
    c.live_bytes.fetch_sub(size, Ordering::Relaxed);
    c.live_allocs.fetch_sub(1, Ordering::Relaxed);
}

/// Header size: requested size (`u64`) plus domain id (`u8`), both stored in
/// the bytes immediately before the returned pointer.
const HEADER: usize = 16;
/// Minimum offset in front of the payload, so the header always fits.
const MIN_ALIGN: usize = HEADER;

/// Byte offset from the `System` block to the returned pointer: the requested
/// alignment (at least [`MIN_ALIGN`]). Offsetting by a multiple of the
/// alignment preserves it for the caller.
#[inline]
const fn payload_offset(align: usize) -> usize {
    if align < MIN_ALIGN {
        MIN_ALIGN
    } else {
        align
    }
}

/// The process allocator: [`System`] plus per-domain live/peak/total counters.
///
/// Each allocation reserves [`payload_offset`] front bytes holding the
/// requested size and the allocating domain; reading them back on `dealloc`
/// means a free outside the allocating scope (or on another thread) still
/// charges the right domain.
pub struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 0 {
            return System.alloc(layout);
        }
        let dom = current_domain().index();
        let offset = payload_offset(layout.align());
        let attrs = Layout::from_size_align_unchecked(layout.size() + offset, offset);
        let base = System.alloc(attrs);
        if base.is_null() {
            return base;
        }
        let out = base.add(offset);
        *(out.sub(HEADER) as *mut u64) = layout.size() as u64;
        *out.sub(8) = dom as u8;
        record_alloc(dom, layout.size() as u64);
        out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() == 0 {
            System.dealloc(ptr, layout);
            return;
        }
        let offset = payload_offset(layout.align());
        let dom = *ptr.sub(8) as usize;
        // A block this allocator did not hand out (its header is not ours — the
        // owner is another module's allocator, e.g. a gamelib DLL's). Freeing it
        // through `System` would corrupt the heap, so it is reported and leaked;
        // the report names the thread, the `Backtrace` names the owner.
        // shortcut: the cross-module free itself is not fixed, only survived;
        // upgrade to one process-wide allocator for gamelibs when it recurs.
        if dom >= Domain::COUNT {
            static REPORTS: core::sync::atomic::AtomicU32 = core::sync::atomic::AtomicU32::new(0);
            if REPORTS.fetch_add(1, Ordering::Relaxed) < 40 {
                let size_field = unsafe { *(ptr.sub(16) as *const u64) };
                let bt = std::backtrace::Backtrace::force_capture();
                log::error!(
                    "FOREIGN-FREE ptr={ptr:p} dom_byte={dom} size_field={size_field} layout_size={} align={} thread={:?}\n{bt}",
                    layout.size(),
                    layout.align(),
                    std::thread::current().name().map(|s| s.to_owned())
                );
            }
            return;
        }
        let attrs = Layout::from_size_align_unchecked(layout.size() + offset, offset);
        System.dealloc(ptr.sub(offset), attrs);
        record_free(dom, layout.size() as u64);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if layout.size() == 0 {
            return System.realloc(ptr, layout, new_size);
        }
        let offset = payload_offset(layout.align());
        let dom = *ptr.sub(8) as usize;
        let old_size = layout.size();
        let attrs = Layout::from_size_align_unchecked(old_size + offset, offset);
        let new_attrs = Layout::from_size_align_unchecked(new_size + offset, offset);
        let new_base = System.realloc(ptr.sub(offset), attrs, new_attrs.size());
        if new_base.is_null() {
            return new_base;
        }
        let out = new_base.add(offset);
        *(out.sub(HEADER) as *mut u64) = new_size as u64;
        *out.sub(8) = dom as u8;
        let c = &COUNTERS[dom];
        c.total_allocs.fetch_add(1, Ordering::Relaxed);
        c.total_bytes.fetch_add(new_size as u64, Ordering::Relaxed);
        if new_size >= old_size {
            let delta = (new_size - old_size) as u64;
            let live = c.live_bytes.fetch_add(delta, Ordering::Relaxed) + delta;
            c.peak_bytes.fetch_max(live, Ordering::Relaxed);
        } else {
            c.live_bytes
                .fetch_sub((old_size - new_size) as u64, Ordering::Relaxed);
        }
        out
    }
}

fn counter_usage(index: usize) -> Usage {
    let c = &COUNTERS[index];
    Usage {
        live_bytes: c.live_bytes.load(Ordering::Relaxed),
        peak_bytes: c.peak_bytes.load(Ordering::Relaxed),
        allocs: c.live_allocs.load(Ordering::Relaxed),
        total_allocs: c.total_allocs.load(Ordering::Relaxed),
        total_bytes: c.total_bytes.load(Ordering::Relaxed),
    }
}

fn counter_totals() -> [Usage; Domain::COUNT] {
    core::array::from_fn(counter_usage)
}

/// Lock-free snapshot of every domain plus their sum.
pub fn snapshot() -> HeapSnapshot {
    let domains = counter_totals();
    let mut total = Usage::default();
    for d in &domains {
        total.live_bytes += d.live_bytes;
        total.peak_bytes += d.peak_bytes;
        total.allocs += d.allocs;
        total.total_allocs += d.total_allocs;
        total.total_bytes += d.total_bytes;
    }
    HeapSnapshot { total, domains }
}

/// Set every domain's peak to its current live bytes.
pub fn reset_peaks() {
    for c in &COUNTERS {
        c.peak_bytes
            .store(c.live_bytes.load(Ordering::Relaxed), Ordering::Relaxed);
    }
}

// -- Windowed rates ---------------------------------------------------------

const WINDOW: Duration = Duration::from_secs(1);

/// Frames (server ticks / client frames) per domain in the current window.
static FRAMES: [AtomicU64; Domain::COUNT] = [const { AtomicU64::new(0) }; Domain::COUNT];

struct RateState {
    last_close: Option<Instant>,
    prev: [Usage; Domain::COUNT],
    rates: [Rates; Domain::COUNT],
}

impl RateState {
    const fn new() -> Self {
        const Z: Usage = Usage {
            live_bytes: 0,
            peak_bytes: 0,
            allocs: 0,
            total_allocs: 0,
            total_bytes: 0,
        };
        const ZERO: Rates = Rates {
            allocs_per_sec: 0.0,
            bytes_per_sec: 0.0,
            allocs_per_frame: 0.0,
            bytes_per_frame: 0.0,
        };
        Self {
            last_close: None,
            prev: [Z; Domain::COUNT],
            rates: [ZERO; Domain::COUNT],
        }
    }
}

static RATE_STATE: Mutex<RateState> = Mutex::new(RateState::new());

/// Pure window arithmetic: per-second and per-frame averages from the totals at
/// the previous close and at `now`, the frame count in the window, and its
/// duration in seconds.
fn close_window(
    prev: &[Usage; Domain::COUNT],
    now: &[Usage; Domain::COUNT],
    frames: &[u64; Domain::COUNT],
    secs: f64,
) -> [Rates; Domain::COUNT] {
    core::array::from_fn(|i| {
        let da = now[i].total_allocs.saturating_sub(prev[i].total_allocs) as f64;
        let db = now[i].total_bytes.saturating_sub(prev[i].total_bytes) as f64;
        let per_frame = |v: f64| {
            if frames[i] == 0 {
                0.0
            } else {
                v / frames[i] as f64
            }
        };
        Rates {
            allocs_per_sec: if secs > 0.0 { da / secs } else { 0.0 },
            bytes_per_sec: if secs > 0.0 { db / secs } else { 0.0 },
            allocs_per_frame: per_frame(da),
            bytes_per_frame: per_frame(db),
        }
    })
}

/// Call once per client frame on the main thread; closes a window roughly once
/// per second and records [`rates`].
pub fn tick(now: Instant) {
    let mut state = RATE_STATE.lock().unwrap_or_else(|p| p.into_inner());
    let Some(last) = state.last_close else {
        state.prev = counter_totals();
        state.last_close = Some(now);
        return;
    };
    let elapsed = now.saturating_duration_since(last);
    if elapsed < WINDOW {
        return;
    }
    let now_totals = counter_totals();
    let mut frames: [u64; Domain::COUNT] =
        core::array::from_fn(|i| FRAMES[i].swap(0, Ordering::Relaxed));
    // Only `Client` is marked once per host frame; every other main-thread
    // domain shares that frame count (the server marks its own ticks).
    let client_frames = frames[Domain::Client.index()];
    for d in Domain::ALL {
        if d != Domain::Server {
            frames[d.index()] = client_frames;
        }
    }
    state.rates = close_window(&state.prev, &now_totals, &frames, elapsed.as_secs_f64());
    state.prev = now_totals;
    state.last_close = Some(now);
}

/// Count one frame (client frame / server tick) for the per-frame averages.
///
/// The host calls this once per frame for [`Domain::Client`]; per-frame
/// averages for every other main-thread domain reuse that count.
pub fn mark_frame(domain: Domain) {
    FRAMES[domain.index()].fetch_add(1, Ordering::Relaxed);
}

/// The last closed window's rates; all zeros before the first window closes.
pub fn rates() -> [Rates; Domain::COUNT] {
    RATE_STATE.lock().unwrap_or_else(|p| p.into_inner()).rates
}

// -- Process RSS ------------------------------------------------------------

/// Resident set size of this process in bytes, or `None` when unavailable.
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub fn process_rss() -> Option<u64> {
    let mut info: libc::rusage_info_v4 = unsafe { core::mem::zeroed() };
    // SAFETY: RUSAGE_INFO_V4 asks the kernel to fill exactly a `rusage_info_v4`
    // (the buffer we pass); on success it is fully initialized.
    let rc = unsafe {
        libc::proc_pid_rusage(
            libc::getpid(),
            libc::RUSAGE_INFO_V4,
            &mut info as *mut _ as *mut libc::rusage_info_t,
        )
    };
    (rc == 0).then_some(info.ri_resident_size)
}

/// Resident set size of this process in bytes, or `None` when unavailable.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn process_rss() -> Option<u64> {
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let resident_pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    let page_size = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if page_size <= 0 {
        return None;
    }
    Some(resident_pages * page_size as u64)
}

/// Resident set size of this process in bytes, or `None` when unavailable.
#[cfg(windows)]
pub fn process_rss() -> Option<u64> {
    use windows_sys::Win32::System::ProcessStatus::{
        GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut counters = PROCESS_MEMORY_COUNTERS::default();
    counters.cb = core::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: `counters` is a live, correctly sized PROCESS_MEMORY_COUNTERS and
    // the pseudo-handle from `GetCurrentProcess` is always valid.
    let ok = unsafe { GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, counters.cb) };
    (ok != 0).then_some(counters.WorkingSetSize as u64)
}

/// Resident set size of this process in bytes, or `None` when unavailable.
#[cfg(not(any(
    target_os = "macos",
    target_os = "ios",
    target_os = "linux",
    target_os = "android",
    windows
)))]
pub fn process_rss() -> Option<u64> {
    None
}

// -- Tests ------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::alloc::GlobalAlloc;
    use std::ptr;

    fn domain_live(domain: Domain) -> u64 {
        snapshot().domains[domain.index()].live_bytes
    }

    /// Allocate/deallocate directly through the allocator for a spread of sizes
    /// and alignments; the header must round-trip and the pointer stay aligned.
    #[test]
    fn header_round_trip_sizes_and_aligns() {
        let _scope = domain_scope(Domain::Assets);
        for &size in &[1usize, 7, 64, 4096] {
            for align_log in 0..=6u32 {
                let align = 1usize << align_log;
                let layout = Layout::from_size_align(size, align).unwrap();
                let before = domain_live(Domain::Assets);
                // SAFETY: layout is non-zero and valid; the allocator owns it.
                let ptr = unsafe { CountingAllocator.alloc(layout) };
                assert!(!ptr.is_null());
                assert_eq!(ptr as usize % align, 0, "size {size} align {align}");
                assert_eq!(domain_live(Domain::Assets), before + size as u64);
                // Touch every byte so a wrong header would corrupt the heap.
                unsafe { ptr::write_bytes(ptr, 0xA5, size) };
                unsafe { CountingAllocator.dealloc(ptr, layout) };
                assert_eq!(domain_live(Domain::Assets), before);
            }
        }
    }

    /// A free that runs after the allocating scope has ended still charges the
    /// domain that allocated it (the header, not the current TLS label).
    #[test]
    fn free_outside_scope_decrements_original_domain() {
        let before_audio = domain_live(Domain::Audio);
        let layout = Layout::from_size_align(128, 16).unwrap();
        let ptr = {
            let _scope = domain_scope(Domain::Audio);
            unsafe { CountingAllocator.alloc(layout) }
        };
        assert_eq!(domain_live(Domain::Audio), before_audio + 128);
        // Now on the default `Other` label; the header still charges `Audio`.
        unsafe { CountingAllocator.dealloc(ptr, layout) };
        assert_eq!(domain_live(Domain::Audio), before_audio);
    }

    /// Nested scopes restore the enclosing label on drop.
    #[test]
    fn nested_scope_restores_previous_domain() {
        assert_eq!(current_domain(), Domain::Other);
        {
            let _outer = domain_scope(Domain::Server);
            assert_eq!(current_domain(), Domain::Server);
            {
                let _inner = domain_scope(Domain::Assets);
                assert_eq!(current_domain(), Domain::Assets);
            }
            assert_eq!(current_domain(), Domain::Server);
        }
        assert_eq!(current_domain(), Domain::Other);
    }

    /// Every domain is its own index and round-trips through `from_raw`.
    #[test]
    fn domain_table_is_consistent() {
        assert_eq!(Domain::ALL.len(), Domain::COUNT);
        for (index, domain) in Domain::ALL.iter().enumerate() {
            assert_eq!(*domain as usize, index);
            assert_eq!(Domain::from_raw(index as u8), *domain);
        }
    }

    /// Allocations inside `domain_scope` are charged to that domain; covers the
    /// main-thread renderer/UI/inspector/log buckets.
    #[test]
    fn new_domains_charge_own_scope() {
        let layout = Layout::from_size_align(192, 16).unwrap();
        for domain in [Domain::Render, Domain::Ui, Domain::Inspector, Domain::Log] {
            let before = domain_live(domain);
            let ptr = {
                let _scope = domain_scope(domain);
                unsafe { CountingAllocator.alloc(layout) }
            };
            assert_eq!(domain_live(domain), before + layout.size() as u64);
            assert_eq!(current_domain(), Domain::Other);
            unsafe { CountingAllocator.dealloc(ptr, layout) };
            assert_eq!(domain_live(domain), before);
        }
    }

    /// Peak follows live up and is reset by `reset_peaks`.
    #[test]
    fn peak_tracks_live_and_resets() {
        let _scope = domain_scope(Domain::Client);
        let layout = Layout::from_size_align(256, 16).unwrap();
        let ptr = unsafe { CountingAllocator.alloc(layout) };
        assert!(snapshot().domains[Domain::Client.index()].peak_bytes >= 256);
        unsafe { CountingAllocator.dealloc(ptr, layout) };
        assert_eq!(snapshot().domains[Domain::Client.index()].live_bytes, 0);
        // Peak survives the free, then reset drops it back to live (0).
        assert!(snapshot().domains[Domain::Client.index()].peak_bytes >= 256);
        reset_peaks();
        let after = snapshot();
        for d in Domain::ALL {
            assert_eq!(
                after.domains[d.index()].peak_bytes,
                after.domains[d.index()].live_bytes
            );
        }
    }

    /// Window arithmetic: per-second and per-frame averages, including the
    /// zero-frame window.
    #[test]
    fn close_window_arithmetic() {
        let mut prev = [Usage::default(); Domain::COUNT];
        let mut now = [Usage::default(); Domain::COUNT];
        let mut frames = [0u64; Domain::COUNT];
        let s = Domain::Server.index();
        prev[s].total_allocs = 10;
        prev[s].total_bytes = 100;
        now[s].total_allocs = 30;
        now[s].total_bytes = 500;
        frames[s] = 4;
        let r = close_window(&prev, &now, &frames, 2.0);
        assert_eq!(r[s].allocs_per_sec, 10.0);
        assert_eq!(r[s].bytes_per_sec, 200.0);
        assert_eq!(r[s].allocs_per_frame, 5.0);
        assert_eq!(r[s].bytes_per_frame, 100.0);

        // Zero frames in the window: per-frame averages are zero, not inf.
        frames[s] = 0;
        let r = close_window(&prev, &now, &frames, 2.0);
        assert_eq!(r[s].allocs_per_frame, 0.0);
        assert_eq!(r[s].bytes_per_frame, 0.0);
        assert_eq!(r[s].allocs_per_sec, 10.0);
    }

    /// Diagnostic: allocator overhead vs `System` (N alloc/free of 64–4096 B).
    /// Run explicitly: `cargo test -p deerpunk-engine-common -- --ignored --nocapture`.
    #[test]
    #[ignore]
    fn allocator_overhead_vs_system() {
        use std::hint::black_box;
        use std::time::Instant;
        let sizes = [64usize, 256, 1024, 4096];
        let iters = 200_000;
        let count = iters * sizes.len();

        let start = Instant::now();
        for _ in 0..iters {
            for &size in &sizes {
                let layout = Layout::from_size_align(size, 16).unwrap();
                let p = black_box(unsafe { CountingAllocator.alloc(layout) });
                unsafe { CountingAllocator.dealloc(black_box(p), layout) };
            }
        }
        let counting = start.elapsed();

        let start = Instant::now();
        for _ in 0..iters {
            for &size in &sizes {
                let layout = Layout::from_size_align(size, 16).unwrap();
                let p = black_box(unsafe { System.alloc(layout) });
                unsafe { System.dealloc(black_box(p), layout) };
            }
        }
        let system = start.elapsed();

        println!(
            "CountingAllocator: {counting:?}  System: {system:?}  n={count}  ratio={:.3}",
            counting.as_secs_f64() / system.as_secs_f64()
        );
    }
}
