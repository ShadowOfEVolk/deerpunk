//! Always-on memory accounting.
//!
//! [`CountingAllocator`] wraps [`std::alloc::System`] with a 16-byte header per
//! allocation that records the requested size, the [`Domain`] of the thread
//! that made the allocation, and a fixed 7-byte signature the `dealloc`/
//! `realloc` paths use to tell an owned block from a foreign one. Counters are
//! cache-line padded relaxed atomics, so reading a [`snapshot`] never blocks a
//! writer and the hot path is the system allocator plus a handful of relaxed
//! adds.
//!
//! This is the one allocator for the whole process. Gamelib DLLs link their own
//! Rust runtime and install a stateless proxy (see `deerpunk_engine_sdk::heap`)
//! that routes every allocation through [`host_alloc`]/[`host_realloc`]/
//! [`host_dealloc`]; the host's header is therefore the only one, a free from
//! either side is consistent, and gamelib blocks are charged the separate
//! `game` counters (the high bit of the header's domain byte).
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
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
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
    /// Client CPU light grid: gamelib `v1:lightgrid:*` uploads.
    LightGrid,
}

impl Domain {
    /// Number of domains; also the length of every per-domain array.
    pub const COUNT: usize = 10;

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
        Domain::LightGrid,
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
            9 => Domain::LightGrid,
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
    /// Gamelib-dll allocations, indexed by the domain of the allocating
    /// thread. Kept apart from [`Self::domains`] so the engine heap stays the
    /// engine's own; `memlist` reports it as the "game dll" section.
    pub game: [Usage; Domain::COUNT],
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
/// Gamelib-dll allocations, kept apart from [`COUNTERS`] (see the header's
/// domain byte: bit 7 marks a game block).
static GAME_COUNTERS: [Counters; Domain::COUNT] = [const { Counters::new() }; Domain::COUNT];

// Per-thread attribution label read by the allocator; default `Domain::Other`.
thread_local! {
    static DOMAIN: Cell<u8> = const { Cell::new(Domain::Other as u8) };
}

// Set for the duration of a gamelib allocator-proxy call; `alloc` reads it to
// charge [`GAME_COUNTERS`] instead of [`COUNTERS`].
thread_local! {
    static GAME: Cell<bool> = const { Cell::new(false) };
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
fn record_alloc(counters: &[Counters; Domain::COUNT], dom: usize, size: u64) {
    let c = &counters[dom];
    c.total_allocs.fetch_add(1, Ordering::Relaxed);
    c.total_bytes.fetch_add(size, Ordering::Relaxed);
    let live = c.live_bytes.fetch_add(size, Ordering::Relaxed) + size;
    c.peak_bytes.fetch_max(live, Ordering::Relaxed);
    c.live_allocs.fetch_add(1, Ordering::Relaxed);
}

/// Subtract `value` from `counter`, clamping at zero. A free with no matching
/// alloc (a foreign block, a double free) must never wrap the counter, or a
/// later [`snapshot`] sum would overflow. An accounting tool must not panic
/// the process.
#[inline]
fn saturating_sub(counter: &AtomicU64, value: u64) {
    let mut current = counter.load(Ordering::Relaxed);
    loop {
        let next = current.saturating_sub(value);
        match counter.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return,
            Err(actual) => current = actual,
        }
    }
}

#[inline]
fn record_free(counters: &[Counters; Domain::COUNT], dom: usize, size: u64) {
    let c = &counters[dom];
    saturating_sub(&c.live_bytes, size);
    saturating_sub(&c.live_allocs, 1);
}

/// Header size: requested size (`u64`), the domain byte (`u8`, high bit = game)
/// and a 7-byte signature, all stored immediately before the returned pointer.
const HEADER: usize = 16;
/// Minimum offset in front of the payload, so the header always fits.
const MIN_ALIGN: usize = HEADER;

/// Fixed signature at `ptr-7..ptr-1`. `dealloc`/`realloc` treat a block
/// without it as foreign — a plain-`System` block, e.g. a gamelib allocation
/// made before its proxy was installed — and release it as a raw pointer.
const MAGIC: [u8; 7] = *b"DRPKMEM";

/// Fill in the header for a block at payload `out`.
#[inline]
unsafe fn write_header(out: *mut u8, size: usize, dom: usize, game: bool) {
    let domain_byte = if game { dom as u8 | 0x80 } else { dom as u8 };
    *(out.sub(HEADER) as *mut u64) = size as u64;
    *out.sub(8) = domain_byte;
    std::ptr::copy_nonoverlapping(MAGIC.as_ptr(), out.sub(7), MAGIC.len());
}

/// Whether `ptr` points at a block this allocator handed out (signature
/// present). A false result means the block is foreign and must be freed as a
/// raw pointer, without touching the counters.
#[inline]
unsafe fn has_magic(ptr: *mut u8) -> bool {
    let magic = ptr.sub(7);
    MAGIC.iter().enumerate().all(|(i, b)| *magic.add(i) == *b)
}

/// Read the header back: the domain index and whether this is a game block.
#[inline]
unsafe fn read_header(ptr: *mut u8) -> (usize, bool) {
    let raw = *ptr.sub(8);
    ((raw & 0x7f) as usize, raw & 0x80 != 0)
}

/// Whether this thread is inside a gamelib allocator-proxy call.
#[inline]
fn in_game() -> bool {
    GAME.try_with(|g| g.get()).unwrap_or(false)
}

/// Set the game flag for the duration of `f`, restoring the previous value
/// afterwards (re-entrant: a nested call restores the outer value).
#[inline]
fn with_game<R>(f: impl FnOnce() -> R) -> R {
    let prev = GAME.try_with(|g| g.replace(true)).unwrap_or(false);
    let out = f();
    let _ = GAME.try_with(|g| g.set(prev));
    out
}

/// Capped `FOREIGN-FREE` report: a block freed through this allocator that it
/// did not allocate. The backtrace names the owner (another allocator or the
/// old cross-module free); the block itself is released by the caller.
unsafe fn report_foreign_free(ptr: *mut u8, layout: Layout) {
    static REPORTS: AtomicU32 = AtomicU32::new(0);
    if REPORTS.fetch_add(1, Ordering::Relaxed) >= 40 {
        return;
    }
    let size_field = *(ptr.sub(16) as *const u64);
    let bt = std::backtrace::Backtrace::force_capture();
    log::error!(
        "FOREIGN-FREE ptr={ptr:p} size_field={size_field} layout_size={} align={} thread={:?}\n{bt}",
        layout.size(),
        layout.align(),
        std::thread::current().name().map(|s| s.to_owned())
    );
}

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
/// requested size, the allocating domain and the [`MAGIC`] signature; reading
/// them back on `dealloc` means a free outside the allocating scope (or on
/// another thread) still charges the right domain, and a foreign block is
/// recognized instead of misread.
pub struct CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() == 0 {
            return System.alloc(layout);
        }
        let dom = current_domain().index();
        let game = in_game();
        let offset = payload_offset(layout.align());
        let attrs = Layout::from_size_align_unchecked(layout.size() + offset, offset);
        let base = System.alloc(attrs);
        if base.is_null() {
            return base;
        }
        let out = base.add(offset);
        write_header(out, layout.size(), dom, game);
        let counters = if game { &GAME_COUNTERS } else { &COUNTERS };
        record_alloc(counters, dom, layout.size() as u64);
        top_insert(out, layout.size(), layout.align(), dom, game);
        sample_alloc(out, dom, game, layout.size() as u64);
        out
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        if layout.size() == 0 {
            System.dealloc(ptr, layout);
            return;
        }
        if !has_magic(ptr) {
            // Foreign block: not ours. Free it as a raw pointer and leave the
            // counters alone (a plain-`System` block, e.g. a gamelib allocation
            // made before its proxy was installed). The report names the owner.
            report_foreign_free(ptr, layout);
            System.dealloc(ptr, layout);
            return;
        }
        let (dom, game) = read_header(ptr);
        let offset = payload_offset(layout.align());
        let attrs = Layout::from_size_align_unchecked(layout.size() + offset, offset);
        System.dealloc(ptr.sub(offset), attrs);
        if dom < Domain::COUNT {
            let counters = if game { &GAME_COUNTERS } else { &COUNTERS };
            record_free(counters, dom, layout.size() as u64);
        }
        top_remove(ptr);
        sample_free(ptr);
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if layout.size() == 0 {
            return System.realloc(ptr, layout, new_size);
        }
        if new_size == 0 {
            self.dealloc(ptr, layout);
            return layout.align() as *mut u8;
        }
        if !has_magic(ptr) {
            // Foreign block (see `dealloc`): keep it raw; the gamelib proxy
            // frees it through the same foreign path.
            return System.realloc(ptr, layout, new_size);
        }
        let (dom, game) = read_header(ptr);
        let offset = payload_offset(layout.align());
        let old_size = layout.size();
        let attrs = Layout::from_size_align_unchecked(old_size + offset, offset);
        let new_attrs = Layout::from_size_align_unchecked(new_size + offset, offset);
        let new_base = System.realloc(ptr.sub(offset), attrs, new_attrs.size());
        if new_base.is_null() {
            return new_base;
        }
        let out = new_base.add(offset);
        write_header(out, new_size, dom, game);
        if dom < Domain::COUNT {
            let counters = if game { &GAME_COUNTERS } else { &COUNTERS };
            let c = &counters[dom];
            c.total_allocs.fetch_add(1, Ordering::Relaxed);
            c.total_bytes.fetch_add(new_size as u64, Ordering::Relaxed);
            if new_size >= old_size {
                let delta = (new_size - old_size) as u64;
                let live = c.live_bytes.fetch_add(delta, Ordering::Relaxed) + delta;
                c.peak_bytes.fetch_max(live, Ordering::Relaxed);
            } else {
                saturating_sub(&c.live_bytes, (old_size - new_size) as u64);
            }
        }
        // Re-key the always-on top list: the old pointer is gone, the new one
        // carries the new size.
        top_remove(ptr);
        top_insert(out, new_size, layout.align(), dom, game);
        // A sampled block that grows/shrinks is dropped from the profiling
        // table: the new pointer is a different key, so its later free is a
        // no-op for the profiler (only its own new allocations are sampled).
        sample_free(ptr);
        out
    }
}

// -- Gamelib allocator-proxy entry points -----------------------------------

/// Allocate `size` bytes aligned to `align`, charging the game counters.
///
/// Called from the gamelib SDK's `#[global_allocator]` proxy through MethodDB
/// (`v1:mem:alloc`). An invalid alignment returns null; `size == 0` returns a
/// dangling pointer, per the [`GlobalAlloc`] contract, without allocating.
pub fn host_alloc(size: usize, align: usize) -> *mut u8 {
    if !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    if size == 0 {
        return align as *mut u8;
    }
    let Ok(layout) = Layout::from_size_align(size, align) else {
        return std::ptr::null_mut();
    };
    with_game(|| unsafe { CountingAllocator.alloc(layout) })
}

/// Reallocate a gamelib block to `new_size`, charging the game counters.
///
/// Called from the gamelib SDK's allocator proxy (`v1:mem:realloc`).
pub fn host_realloc(ptr: *mut u8, old_size: usize, align: usize, new_size: usize) -> *mut u8 {
    if !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    if new_size == 0 {
        host_dealloc(ptr, old_size, align);
        return align as *mut u8;
    }
    if old_size == 0 {
        return host_alloc(new_size, align);
    }
    let Ok(layout) = Layout::from_size_align(old_size, align) else {
        return std::ptr::null_mut();
    };
    with_game(|| unsafe { CountingAllocator.realloc(ptr, layout, new_size) })
}

/// Free a gamelib block. Called from the gamelib SDK's allocator proxy
/// (`v1:mem:dealloc`). A block without this allocator's signature is released
/// as a raw pointer (see [`CountingAllocator::dealloc`]).
pub fn host_dealloc(ptr: *mut u8, size: usize, align: usize) {
    if size == 0 || ptr.is_null() || !align.is_power_of_two() {
        return;
    }
    let Ok(layout) = Layout::from_size_align(size, align) else {
        return;
    };
    with_game(|| unsafe { CountingAllocator.dealloc(ptr, layout) });
}

fn counter_usage(counters: &[Counters; Domain::COUNT], index: usize) -> Usage {
    let c = &counters[index];
    Usage {
        live_bytes: c.live_bytes.load(Ordering::Relaxed),
        peak_bytes: c.peak_bytes.load(Ordering::Relaxed),
        allocs: c.live_allocs.load(Ordering::Relaxed),
        total_allocs: c.total_allocs.load(Ordering::Relaxed),
        total_bytes: c.total_bytes.load(Ordering::Relaxed),
    }
}

fn counter_totals(counters: &[Counters; Domain::COUNT]) -> [Usage; Domain::COUNT] {
    core::array::from_fn(|i| counter_usage(counters, i))
}

/// Lock-free snapshot of every domain plus their sum.
pub fn snapshot() -> HeapSnapshot {
    let domains = counter_totals(&COUNTERS);
    let game = counter_totals(&GAME_COUNTERS);
    let mut total = Usage::default();
    for d in &domains {
        total.live_bytes = total.live_bytes.saturating_add(d.live_bytes);
        total.peak_bytes = total.peak_bytes.saturating_add(d.peak_bytes);
        total.allocs = total.allocs.saturating_add(d.allocs);
        total.total_allocs = total.total_allocs.saturating_add(d.total_allocs);
        total.total_bytes = total.total_bytes.saturating_add(d.total_bytes);
    }
    HeapSnapshot {
        total,
        domains,
        game,
    }
}

/// Set every domain's peak to its current live bytes (engine and game).
pub fn reset_peaks() {
    for counters in [&COUNTERS, &GAME_COUNTERS] {
        for c in counters {
            c.peak_bytes
                .store(c.live_bytes.load(Ordering::Relaxed), Ordering::Relaxed);
        }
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
    prev_game: [Usage; Domain::COUNT],
    rates_game: [Rates; Domain::COUNT],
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
            prev_game: [Z; Domain::COUNT],
            rates_game: [ZERO; Domain::COUNT],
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
        state.prev = counter_totals(&COUNTERS);
        state.prev_game = counter_totals(&GAME_COUNTERS);
        state.last_close = Some(now);
        return;
    };
    let elapsed = now.saturating_duration_since(last);
    if elapsed < WINDOW {
        return;
    }
    let now_totals = counter_totals(&COUNTERS);
    let now_game = counter_totals(&GAME_COUNTERS);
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
    state.rates_game = close_window(&state.prev_game, &now_game, &frames, elapsed.as_secs_f64());
    state.prev = now_totals;
    state.prev_game = now_game;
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

/// The last closed window's gamelib rates, same window as [`rates`].
pub fn game_rates() -> [Rates; Domain::COUNT] {
    RATE_STATE
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .rates_game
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

// -- Sampled allocation profiler --------------------------------------------

/// Default sampling period (`memprof on` without an argument).
pub const MEMPROF_DEFAULT_EVERY: u32 = 32;

/// Default number of sites a `memprof` report lists.
pub const MEMPROF_DEFAULT_TOP: usize = 25;

/// Leading real frames that form a site key: enough to tell callers apart
/// without letting a deep shared stack merge unrelated sites.
const SITE_KEY_FRAMES: usize = 4;

/// Whether sampling is on. Read once per alloc/free, so the profiler costs one
/// relaxed load on those paths while off.
static PROFILING: AtomicBool = AtomicBool::new(false);
/// Sampling period: every allocation whose counter is a multiple of this is
/// captured.
static SAMPLE_EVERY: AtomicU32 = AtomicU32::new(MEMPROF_DEFAULT_EVERY);
/// Monotonic allocation counter driving the sampling decision.
static SAMPLE_COUNTER: AtomicU64 = AtomicU64::new(0);

/// One sampled call site.
struct SiteStat {
    /// Normalized backtrace, one frame per line (`normalize_backtrace`).
    frames: String,
    /// Domain of the first sample here; a site key ignores the domain, this is
    /// only the report annotation.
    domain: u8,
    /// Whether the first sample here came through the gamelib allocator proxy;
    /// annotation only, like `domain` (the report prints `.game` for these).
    game: bool,
    /// Number of samples and their total requested size (unweighted).
    samples: u64,
    sampled_bytes: u64,
    /// Bytes of sampled blocks still live at report time.
    live_bytes: u64,
}

/// Profiler tables; touched only on the sampled path and by reports.
struct ProfilerState {
    /// Site id by normalized backtrace, for dedup.
    by_frames: HashMap<String, u32>,
    sites: Vec<SiteStat>,
    /// Live sampled blocks: returned pointer -> (site id, requested size).
    live: HashMap<usize, (u32, u64)>,
}

impl ProfilerState {
    fn new() -> Self {
        Self {
            by_frames: HashMap::new(),
            sites: Vec::new(),
            live: HashMap::new(),
        }
    }

    /// Record one sampled allocation; `frames` is the normalized call site.
    /// The site key is the first [`SITE_KEY_FRAMES`] frames, so two callers of
    /// a shared std helper do not merge once their real frames diverge.
    fn record(&mut self, ptr: usize, domain: u8, game: bool, size: u64, frames: &str) {
        let key: String = frames
            .lines()
            .take(SITE_KEY_FRAMES)
            .collect::<Vec<_>>()
            .join("\n");
        let id = match self.by_frames.get(&key) {
            Some(&id) => id,
            None => {
                let id = self.sites.len() as u32;
                self.sites.push(SiteStat {
                    frames: frames.to_string(),
                    domain,
                    game,
                    samples: 0,
                    sampled_bytes: 0,
                    live_bytes: 0,
                });
                self.by_frames.insert(key, id);
                id
            }
        };
        let site = &mut self.sites[id as usize];
        site.samples += 1;
        site.sampled_bytes += size;
        site.live_bytes += size;
        self.live.insert(ptr, (id, size));
    }

    /// Drop a sampled block and charge its size off the owning site's live
    /// bytes. A pointer that was never sampled — or was dropped by `realloc` —
    /// is a no-op.
    fn release(&mut self, ptr: usize) {
        if let Some((id, size)) = self.live.remove(&ptr) {
            let site = &mut self.sites[id as usize];
            site.live_bytes = site.live_bytes.saturating_sub(size);
        }
    }
}

/// `None` until the first sample or command; the tables allocate lazily so the
/// static stays const-constructible.
static PROFILER: Mutex<Option<ProfilerState>> = Mutex::new(None);

// Reentrancy guard: capturing a backtrace and updating the tables allocates,
// which re-enters the allocator. Those inner allocations are still counted but
// must not be sampled (or the capture would recurse without end). It also
// covers everything that runs under the profiler lock, so the allocator can
// never re-enter that lock.
thread_local! {
    static IN_SAMPLE: Cell<bool> = const { Cell::new(false) };
}

/// Run `f` on the profiler tables. Allocations made under the lock are
/// suppressed from sampling, so the allocator cannot re-enter the lock.
fn with_profiler<R>(f: impl FnOnce(&mut ProfilerState) -> R) -> R {
    let was_sampling = IN_SAMPLE.try_with(|c| c.replace(true)).unwrap_or(true);
    let mut guard = PROFILER.lock().unwrap_or_else(|p| p.into_inner());
    let state = guard.get_or_insert_with(ProfilerState::new);
    let result = f(state);
    drop(guard);
    if !was_sampling {
        let _ = IN_SAMPLE.try_with(|c| c.set(false));
    }
    result
}

/// Whether allocation number `n` (0-based) is sampled at period `every`;
/// a period of zero behaves like one.
#[inline]
fn is_sampled(n: u64, every: u32) -> bool {
    n % every.max(1) as u64 == 0
}

/// Remove every `0x…` address so identical frames compare equal across calls.
fn strip_hex_addresses(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        if c == '0' && matches!(chars.peek(), Some('x') | Some('X')) {
            chars.next();
            while matches!(chars.peek(), Some(h) if h.is_ascii_hexdigit()) {
                chars.next();
            }
        } else {
            out.push(c);
        }
    }
    out
}

/// Frames belonging to the allocator or the std allocation machinery; dropped
/// from the top of a site so it starts at the first frame that is real code.
fn is_allocator_frame(frame: &str) -> bool {
    frame.contains("mem.rs")
        || frame.contains("deerpunk_engine_common::mem::")
        || frame.contains("__rust_")
        || frame.contains("backtrace")
        || frame.contains("RawVecInner::")
        || frame.contains("with_capacity_in")
        || frame.contains("alloc_impl_runtime")
        || frame.starts_with("alloc::")
        || frame.starts_with("core::alloc")
        || frame.starts_with("std::alloc")
}

/// Normalize a captured backtrace into a site key: addresses removed, each
/// frame collapsed to `symbol (file:line)`, and the leading allocator / std
/// allocation frames stripped so the site starts at real code.
fn normalize_backtrace(raw: &str) -> String {
    let text = strip_hex_addresses(raw);
    let mut frames: Vec<String> = Vec::new();
    let mut name: Option<String> = None;
    let mut location: Option<String> = None;
    let flush =
        |name: &mut Option<String>, location: &mut Option<String>, frames: &mut Vec<String>| {
            if let Some(name) = name.take() {
                match location.take() {
                    Some(loc) if !loc.is_empty() => frames.push(format!("{name} ({loc})")),
                    _ => frames.push(name),
                }
            }
        };
    for line in text.lines() {
        let line = line.trim();
        if let Some((index, rest)) = line.split_once(':') {
            if !index.is_empty() && index.bytes().all(|b| b.is_ascii_digit()) {
                flush(&mut name, &mut location, &mut frames);
                name = Some(rest.trim().to_string());
                continue;
            }
        }
        if let Some(loc) = line.strip_prefix("at ") {
            location = Some(loc.trim().to_string());
        } else if line == "at" {
            location = None;
        }
    }
    flush(&mut name, &mut location, &mut frames);
    let start = frames
        .iter()
        .position(|f| !is_allocator_frame(f))
        .unwrap_or(frames.len());
    frames[start..].join("\n")
}

/// Sample one allocation if the profiler is on and this allocation is a
/// multiple of the period. `ptr` is the returned (payload) pointer; `game`
/// marks an allocation that came through the gamelib allocator proxy.
#[inline]
fn sample_alloc(ptr: *mut u8, domain: usize, game: bool, size: u64) {
    if !PROFILING.load(Ordering::Relaxed) {
        return;
    }
    if IN_SAMPLE.try_with(|f| f.replace(true)).unwrap_or(true) {
        return;
    }
    let every = SAMPLE_EVERY.load(Ordering::Relaxed).max(1);
    let n = SAMPLE_COUNTER.fetch_add(1, Ordering::Relaxed);
    if is_sampled(n, every) {
        let frames = normalize_backtrace(&std::backtrace::Backtrace::force_capture().to_string());
        with_profiler(|state| state.record(ptr as usize, domain as u8, game, size, &frames));
    }
    let _ = IN_SAMPLE.try_with(|f| f.set(false));
}

/// Drop a sampled block from the profiler's live table, if it is there.
#[inline]
fn sample_free(ptr: *mut u8) {
    if !PROFILING.load(Ordering::Relaxed) {
        return;
    }
    if IN_SAMPLE.try_with(|f| f.replace(true)).unwrap_or(true) {
        return;
    }
    with_profiler(|state| state.release(ptr as usize));
    let _ = IN_SAMPLE.try_with(|f| f.set(false));
}

/// Start sampled allocation profiling and clear the tables. `every` is the
/// sampling period (one in every `every` allocations); zero means one.
pub fn memprof_start(every: u32) {
    SAMPLE_EVERY.store(every.max(1), Ordering::Relaxed);
    SAMPLE_COUNTER.store(0, Ordering::Relaxed);
    memprof_reset();
    PROFILING.store(true, Ordering::Relaxed);
}

/// Stop sampling; the tables are kept for a final report.
pub fn memprof_stop() {
    PROFILING.store(false, Ordering::Relaxed);
}

/// Clear the sampled tables and the allocation counter, keeping the on/off
/// state and the period.
pub fn memprof_reset() {
    SAMPLE_COUNTER.store(0, Ordering::Relaxed);
    with_profiler(|state| *state = ProfilerState::new());
}

/// Whether sampling is currently on.
pub fn memprof_is_on() -> bool {
    PROFILING.load(Ordering::Relaxed)
}

/// Current sampling period (what `memprof_start` was given, or the default).
pub fn memprof_every() -> u32 {
    SAMPLE_EVERY.load(Ordering::Relaxed).max(1)
}

/// One sampled call site in a [`MemProfReport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SiteReport {
    /// Normalized call site, one frame per line (allocator frames stripped).
    pub frames: String,
    /// Domain of the first sample at this site (annotation only).
    pub domain: Domain,
    /// First sample came through the gamelib allocator proxy (annotation only).
    pub game: bool,
    /// Estimated allocations: samples × period.
    pub allocs: u64,
    /// Estimated bytes: sampled bytes × period.
    pub bytes: u64,
    /// Sampled bytes still live at report time (not scaled).
    pub live_bytes: u64,
}

/// Snapshot of the sampled profiler for the `memprof` console command.
#[derive(Clone, Debug, Default)]
pub struct MemProfReport {
    pub sampling: bool,
    pub every: u32,
    /// Number of distinct sampled sites.
    pub sites: usize,
    /// Sites by estimated bytes, descending, capped to the requested top.
    pub allocated: Vec<SiteReport>,
    /// Sites by live bytes, descending, capped to the requested top.
    pub live: Vec<SiteReport>,
}

/// Snapshot the profiler: clone the per-site table under the lock, then do
/// every sort and field step outside it. `top` caps each table.
pub fn memprof_report(top: usize) -> MemProfReport {
    let every = memprof_every();
    let sampling = PROFILING.load(Ordering::Relaxed);
    let mut sites: Vec<SiteReport> = with_profiler(|state| {
        state
            .sites
            .iter()
            .map(|s| SiteReport {
                frames: s.frames.clone(),
                domain: Domain::from_raw(s.domain),
                game: s.game,
                allocs: s.samples * every as u64,
                bytes: s.sampled_bytes * every as u64,
                live_bytes: s.live_bytes,
            })
            .collect()
    });
    let count = sites.len();
    let mut live = sites.clone();
    sites.sort_by(|a, b| b.bytes.cmp(&a.bytes).then_with(|| a.frames.cmp(&b.frames)));
    sites.truncate(top);
    live.sort_by(|a, b| {
        b.live_bytes
            .cmp(&a.live_bytes)
            .then_with(|| a.frames.cmp(&b.frames))
    });
    live.truncate(top);
    MemProfReport {
        sampling,
        every,
        sites: count,
        allocated: sites,
        live,
    }
}

// -- Largest live blocks ----------------------------------------------------

/// How many of the largest live blocks are tracked, always on and independent
/// of the sampled profiler.
pub const TOP_BLOCKS: usize = 32;

/// One of the largest live allocations, as reported by [`top_blocks`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TopBlock {
    /// Payload pointer at report time; diagnostic only.
    pub ptr: usize,
    /// Requested size in bytes.
    pub size: u64,
    /// Requested alignment in bytes.
    pub align: usize,
    /// Allocation domain (the thread label, or the header's for a gamelib
    /// block).
    pub domain: Domain,
    /// Whether the block came through the gamelib allocator proxy.
    pub game: bool,
    /// Monotonic allocation number (report ordering aid).
    pub seq: u64,
}

/// One tracked block. `ptr` is a `usize` so the state stays `Send` for the
/// static mutex.
#[derive(Clone, Copy)]
struct TopEntry {
    ptr: usize,
    size: usize,
    align: usize,
    domain: u8,
    game: bool,
    seq: u64,
}

impl TopEntry {
    const EMPTY: TopEntry = TopEntry {
        ptr: 0,
        size: 0,
        align: 0,
        domain: 0,
        game: false,
        seq: 0,
    };
}

/// Fixed-capacity table of the largest live blocks, never allocating.
struct TopState {
    entries: [TopEntry; TOP_BLOCKS],
    len: usize,
}

impl TopState {
    const fn new() -> Self {
        Self {
            entries: [TopEntry::EMPTY; TOP_BLOCKS],
            len: 0,
        }
    }

    /// Smallest tracked size, or 0 while the table is not full; a new block
    /// must be larger than this to enter.
    fn min_size(&self) -> usize {
        if self.len < TOP_BLOCKS {
            return 0;
        }
        self.entries[..self.len]
            .iter()
            .map(|e| e.size)
            .min()
            .unwrap_or(0)
    }

    /// Whether `size` could enter the table; the hot path's test before paying
    /// for the lock.
    fn would_accept(&self, size: usize) -> bool {
        size > self.min_size()
    }

    /// Insert `entry`, evicting the current smallest when the table is full and
    /// `entry` does not fit. A block that does not beat the minimum is a no-op.
    fn insert(&mut self, entry: TopEntry) {
        if self.len < TOP_BLOCKS {
            self.entries[self.len] = entry;
            self.len += 1;
            return;
        }
        if !self.would_accept(entry.size) {
            return;
        }
        let min = self.min_size();
        let slot = self.entries[..self.len]
            .iter()
            .position(|e| e.size == min)
            .unwrap_or(0);
        self.entries[slot] = entry;
    }

    /// Drop the tracked block for `ptr`, if any; a pointer never tracked is a
    /// no-op.
    fn remove(&mut self, ptr: usize) {
        if let Some(slot) = self.entries[..self.len].iter().position(|e| e.ptr == ptr) {
            // Swap-remove; the table is unordered.
            self.entries[slot] = self.entries[self.len - 1];
            self.entries[self.len - 1] = TopEntry::EMPTY;
            self.len -= 1;
        }
    }

    fn blocks(&self) -> Vec<TopBlock> {
        self.entries[..self.len]
            .iter()
            .map(|e| TopBlock {
                ptr: e.ptr,
                size: e.size as u64,
                align: e.align,
                domain: Domain::from_raw(e.domain),
                game: e.game,
                seq: e.seq,
            })
            .collect()
    }
}

static TOP: Mutex<TopState> = Mutex::new(TopState::new());
/// Lock-free mirror of [`TopState::min_size`]: an ordinary small allocation
/// bails here on one relaxed load, so only a block that could enter takes the
/// lock.
static TOP_MIN: AtomicUsize = AtomicUsize::new(0);
/// Non-zero while at least one block is tracked, so a free skips the lock
/// before the first insert.
static TOP_LEN: AtomicUsize = AtomicUsize::new(0);
/// Monotonic allocation number stamped on each tracked block.
static TOP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Track `ptr` as a candidate for the largest-live-block table.
///
/// `try_lock`, never `lock`: contention (a report, another thread's insert)
/// simply skips this block, so the allocator can never block on the table or
/// deadlock with the profiler lock. Allocation-free: a fixed array and a
/// linear scan of at most [`TOP_BLOCKS`] entries.
#[inline]
fn top_insert(ptr: *mut u8, size: usize, align: usize, domain: usize, game: bool) {
    if size == 0 || size <= TOP_MIN.load(Ordering::Relaxed) {
        return;
    }
    // Re-entrancy guard: the std Mutex allocates its box on first lock, and
    // that allocation must not come back here (unbounded recursion).
    let was_in = IN_SAMPLE.try_with(|c| c.replace(true)).unwrap_or(true);
    if was_in {
        return;
    }
    if let Ok(mut state) = TOP.try_lock() {
        state.insert(TopEntry {
            ptr: ptr as usize,
            size,
            align,
            domain: domain as u8,
            game,
            seq: TOP_SEQ.fetch_add(1, Ordering::Relaxed),
        });
        TOP_MIN.store(state.min_size(), Ordering::Relaxed);
        TOP_LEN.store(state.len, Ordering::Relaxed);
    }
    let _ = IN_SAMPLE.try_with(|c| c.set(false));
}

/// Drop `ptr` from the largest-live-block table. `try_lock` like
/// [`top_insert`]; a skipped removal leaves one stale entry until it is
/// evicted or the block is freed again, which is acceptable for a diagnostic.
#[inline]
fn top_remove(ptr: *mut u8) {
    if TOP_LEN.load(Ordering::Relaxed) == 0 {
        return;
    }
    let was_in = IN_SAMPLE.try_with(|c| c.replace(true)).unwrap_or(true);
    if was_in {
        return;
    }
    if let Ok(mut state) = TOP.try_lock() {
        state.remove(ptr as usize);
        TOP_MIN.store(state.min_size(), Ordering::Relaxed);
        TOP_LEN.store(state.len, Ordering::Relaxed);
    }
    let _ = IN_SAMPLE.try_with(|c| c.set(false));
}

/// The largest live blocks seen so far, sorted by requested size descending.
///
/// Independent of the sampled profiler ([`memprof_start`]/[`memprof_reset`] do
/// not touch it) and always on; at most [`TOP_BLOCKS`] entries.
pub fn top_blocks() -> Vec<TopBlock> {
    let mut blocks = TOP.lock().unwrap_or_else(|p| p.into_inner()).blocks();
    blocks.sort_by(|a, b| b.size.cmp(&a.size).then_with(|| a.seq.cmp(&b.seq)));
    blocks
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
        // Peak survives the free, then reset drops it back to live (0). Only
        // `Client` is checked: concurrently running tests allocate other
        // domains, whose live bytes can move between the reset and the
        // snapshot, while this test is `Client`'s only user.
        assert!(snapshot().domains[Domain::Client.index()].peak_bytes >= 256);
        reset_peaks();
        let client = snapshot().domains[Domain::Client.index()];
        assert_eq!(client.peak_bytes, client.live_bytes);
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

    /// Sampling decision: every `every`-th allocation (0-based), period
    /// clamped to at least one.
    #[test]
    fn sampling_is_every_nth() {
        assert!(is_sampled(0, 4));
        assert!(!is_sampled(1, 4));
        assert!(!is_sampled(3, 4));
        assert!(is_sampled(4, 4));
        assert!(is_sampled(8, 4));
        assert!(!is_sampled(9, 4));
        assert!(is_sampled(0, 1) && is_sampled(7, 1));
        assert!(is_sampled(7, 0), "period 0 clamps to one");
    }

    /// Site normalization strips addresses and allocator frames, collapsing
    /// each frame to `symbol (file:line)`.
    #[test]
    fn site_key_normalizes_backtrace() {
        let raw = concat!(
            "   0: deerpunk_engine_common::mem::capture_site\n",
            "             at crates/engine-common/mem.rs:120:5\n",
            "   1: deerpunk_engine_common::mem::CountingAllocator::alloc\n",
            "             at crates/engine-common/mem.rs:210:9\n",
            "   2: __rust_alloc\n",
            "             at 0x0000000104a1b2c0\n",
            "   3: deerpunk_engine_common::foo::bar\n",
            "             at 0x0000000104c3d4e0\n",
            "   4: alloc::vec::Vec::push\n",
            "             at crates/alloc/src/vec/mod.rs:1902:9\n",
        );
        let normalized = normalize_backtrace(raw);
        assert!(!normalized.contains("0x"), "{normalized}");
        assert!(!normalized.contains("mem.rs"), "{normalized}");
        assert!(!normalized.contains("capture_site"), "{normalized}");
        assert!(!normalized.contains("__rust_alloc"), "{normalized}");
        assert_eq!(
            normalized.lines().collect::<Vec<_>>(),
            vec![
                "deerpunk_engine_common::foo::bar",
                "alloc::vec::Vec::push (crates/alloc/src/vec/mod.rs:1902:9)",
            ]
        );
    }

    /// The profiler's own `Backtrace::force_capture` frames are allocator
    /// frames, so a captured site starts at the real caller.
    #[test]
    fn backtrace_frames_are_allocator_frames() {
        assert!(is_allocator_frame(
            "std::backtrace::Backtrace::force_capture"
        ));
        assert!(is_allocator_frame("core::backtrace::Backtrace::capture"));
        // Std allocation machinery folds away with the allocator's own frames.
        assert!(is_allocator_frame("alloc::alloc::alloc"));
        assert!(is_allocator_frame("alloc::alloc::alloc_impl_runtime"));
        assert!(is_allocator_frame(
            "alloc::raw_vec::RawVecInner::try_allocate_in"
        ));
        assert!(is_allocator_frame("alloc::vec::Vec::with_capacity_in"));
        assert!(is_allocator_frame("alloc::sync::Arc::new"));
        assert!(is_allocator_frame("core::alloc::layout::Layout::array"));
        assert!(is_allocator_frame("__rust_alloc_zeroed"));
    }

    /// Leading std allocation machinery folds away so the site starts at the
    /// first real frame, not at the shared `Vec`/`RawVec` prefix.
    #[test]
    fn site_folds_leading_std_alloc_frames() {
        let raw = concat!(
            "   0: alloc::alloc::alloc\n",
            "             at crates/alloc/src/alloc.rs:99:9\n",
            "   1: alloc::alloc::alloc_impl_runtime\n",
            "   2: alloc::raw_vec::RawVecInner::try_allocate_in\n",
            "   3: alloc::vec::Vec::with_capacity_in\n",
            "   4: deerpunk_engine_renderer::mesh::MeshUploader::new\n",
            "   5: std::sync::OnceLock::get_or_init\n",
        );
        let normalized = normalize_backtrace(raw);
        assert_eq!(
            normalized.lines().next(),
            Some("deerpunk_engine_renderer::mesh::MeshUploader::new")
        );
        assert!(!normalized.contains("alloc::"), "{normalized}");
        assert!(normalized.contains("std::sync::OnceLock"), "{normalized}");
    }

    /// A site key is the first [`SITE_KEY_FRAMES`] real frames: two callers
    /// sharing that prefix stay one site, a different first frame splits, and
    /// the game flag is kept on the site.
    #[test]
    fn site_key_uses_first_real_frames_and_keeps_game_flag() {
        let mut state = ProfilerState::new();
        state.record(
            0x1,
            Domain::Client as u8,
            true,
            8,
            "a::b\nc::d\ne::f\ng::h\ni::j",
        );
        state.record(
            0x2,
            Domain::Client as u8,
            true,
            8,
            "a::b\nc::d\ne::f\ng::h\nk::l",
        );
        assert_eq!(state.sites.len(), 1);
        assert!(state.sites[0].game);
        state.record(
            0x3,
            Domain::Server as u8,
            false,
            8,
            "x::y\nc::d\ne::f\ng::h",
        );
        assert_eq!(state.sites.len(), 2);
        assert!(!state.sites[1].game);
    }

    /// A sampled block is removed on free and the site's live bytes return to
    /// zero; an unknown pointer is ignored and the domain does not key sites.
    #[test]
    fn sampled_table_releases_live_bytes() {
        let mut state = ProfilerState::new();
        state.record(0x1000, Domain::Client as u8, false, 64, "site A");
        state.record(0x2000, Domain::Client as u8, false, 128, "site A");
        state.record(0x3000, Domain::Server as u8, false, 32, "site B");
        assert_eq!(state.sites.len(), 2);
        assert_eq!(state.sites[0].samples, 2);
        assert_eq!(state.sites[0].sampled_bytes, 192);
        assert_eq!(state.sites[0].live_bytes, 192);
        state.release(0x1000);
        assert_eq!(state.sites[0].live_bytes, 128);
        assert!(state.live.contains_key(&0x2000));
        state.release(0x2000);
        state.release(0xDEAD); // never sampled: no-op
        assert_eq!(state.sites[0].live_bytes, 0);
        state.release(0x3000);
        assert_eq!(state.sites[1].live_bytes, 0);
        assert!(state.live.is_empty());
    }

    /// An owned block carries the signature; `dealloc` sees it.
    #[test]
    fn owned_block_carries_signature() {
        let layout = Layout::from_size_align(64, 16).unwrap();
        let ptr = unsafe { CountingAllocator.alloc(layout) };
        assert!(!ptr.is_null());
        assert!(unsafe { has_magic(ptr) });
        let magic = unsafe { std::slice::from_raw_parts(ptr.sub(7), MAGIC.len()) };
        assert_eq!(magic, &MAGIC);
        unsafe { CountingAllocator.dealloc(ptr, layout) };
    }

    /// A foreign (plain `System`) block freed through this allocator is
    /// released, and the counters are not charged the block's size. A live
    /// engine block keeps the counter non-zero so a wrong decrement would show
    /// instead of being clamped.
    #[test]
    fn foreign_system_block_freed_without_accounting() {
        let _scope = domain_scope(Domain::Server);
        let live_layout = Layout::from_size_align(1 << 20, 16).unwrap();
        let live = unsafe { CountingAllocator.alloc(live_layout) };
        let before = snapshot().domains[Domain::Server.index()].live_bytes;
        assert!(before >= 1 << 20);

        let layout = Layout::from_size_align(64 * 1024, 64).unwrap();
        let ptr = unsafe { System.alloc(layout) };
        assert!(!ptr.is_null());
        unsafe { ptr::write_bytes(ptr, 0x11, layout.size()) };
        // The FOREIGN-FREE report's own backtrace allocations are the only
        // additions to this thread's domain; the freed block must not subtract.
        unsafe { CountingAllocator.dealloc(ptr, layout) };
        let after = snapshot().domains[Domain::Server.index()].live_bytes;
        assert!(
            after >= before,
            "foreign free must not subtract {} B",
            layout.size()
        );
        assert!(after < before + (1 << 20), "counter wrapped");
        unsafe { CountingAllocator.dealloc(live, live_layout) };
    }

    /// `record_free` clamps at zero instead of wrapping.
    #[test]
    fn record_free_saturates_at_zero() {
        let counters: [Counters; Domain::COUNT] = [const { Counters::new() }; Domain::COUNT];
        record_free(&counters, 0, 4096);
        assert_eq!(counters[0].live_bytes.load(Ordering::Relaxed), 0);
        assert_eq!(counters[0].live_allocs.load(Ordering::Relaxed), 0);
    }

    /// A gamelib allocation is charged the game counters, not the engine's,
    /// and the header keeps the domain index in the low 7 bits.
    #[test]
    fn game_alloc_charges_game_counters_and_masks_bit() {
        let _scope = domain_scope(Domain::Audio);
        let before = snapshot().game[Domain::Audio.index()];
        let ptr = host_alloc(300, 16);
        assert!(!ptr.is_null());
        assert_eq!(unsafe { *ptr.sub(8) }, (Domain::Audio as u8) | 0x80);
        let after = snapshot().game[Domain::Audio.index()];
        assert_eq!(after.live_bytes, before.live_bytes + 300);
        assert_eq!(after.allocs, before.allocs + 1);
        host_dealloc(ptr, 300, 16);
        assert_eq!(
            snapshot().game[Domain::Audio.index()].live_bytes,
            before.live_bytes
        );
    }

    /// `realloc` keeps the signature and the game bit, and moves the game
    /// counters to the new size.
    #[test]
    fn realloc_preserves_signature_and_game_bit() {
        let _scope = domain_scope(Domain::Server);
        let base = snapshot().game[Domain::Server.index()].live_bytes;
        let ptr = host_alloc(128, 16);
        assert!(!ptr.is_null());
        let grown = host_realloc(ptr, 128, 16, 256);
        assert!(!grown.is_null());
        assert!(unsafe { has_magic(grown) });
        assert_eq!(unsafe { *grown.sub(8) }, (Domain::Server as u8) | 0x80);
        assert_eq!(
            snapshot().game[Domain::Server.index()].live_bytes,
            base + 256
        );
        host_dealloc(grown, 256, 16);
        assert_eq!(snapshot().game[Domain::Server.index()].live_bytes, base);
    }

    /// Build a tracked entry with a fixed align/domain so the state tests read
    /// clearly.
    fn entry(ptr: usize, size: usize, seq: u64) -> TopEntry {
        TopEntry {
            ptr,
            size,
            align: 16,
            domain: Domain::Client as u8,
            game: false,
            seq,
        }
    }

    /// The table keeps the largest sizes: filling it, a smaller block is
    /// ignored (`would_accept` is the lock-free hot-path test) and a larger one
    /// evicts the current minimum.
    #[test]
    fn top_list_keeps_largest_and_evicts_smallest() {
        let mut state = TopState::new();
        for i in 0..TOP_BLOCKS {
            state.insert(entry(0x1000 + i, (i + 1) * 1024, i as u64));
        }
        assert_eq!(state.len, TOP_BLOCKS);
        assert_eq!(state.min_size(), 1024);
        assert!(!state.would_accept(1024));
        assert!(state.would_accept(1025));

        // Below the minimum: untouched — the lock is never taken on this path.
        state.insert(entry(0x9999, 1024, 99));
        assert_eq!(state.len, TOP_BLOCKS);
        assert!(state.blocks().iter().all(|b| b.ptr != 0x9999));

        // Above the minimum: evicts the smallest (1024 at 0x1000).
        state.insert(entry(0xAAAA, 4096, 100));
        assert_eq!(state.len, TOP_BLOCKS);
        let blocks = state.blocks();
        assert!(blocks.iter().any(|b| b.ptr == 0xAAAA));
        assert!(blocks.iter().all(|b| b.ptr != 0x1000));
        assert_eq!(state.min_size(), 2048);
    }

    /// A free drops its entry; a realloc re-keys: the old pointer is gone and
    /// the new pointer carries the new size. Unknown pointers are no-ops.
    #[test]
    fn top_list_removes_and_rekeys() {
        let mut state = TopState::new();
        state.insert(entry(0xA, 4096, 0));
        assert_eq!(state.blocks()[0].ptr, 0xA);
        state.remove(0xA);
        assert!(state.blocks().is_empty());

        // realloc: drop the old pointer, insert the new one at the new size.
        state.insert(entry(0xB, 4096, 1));
        state.remove(0xB);
        state.insert(entry(0xC, 8192, 2));
        let blocks = state.blocks();
        assert_eq!(blocks.len(), 1);
        assert_eq!((blocks[0].ptr, blocks[0].size), (0xC, 8192));

        state.remove(0xDEAD); // never tracked: no-op
        assert_eq!(state.blocks().len(), 1);
    }

    /// End to end through the allocator: a large live block is tracked. Only
    /// this block's pointer is checked, so the shared table's other entries
    /// (other tests run in parallel) do not matter. `try_lock` may rarely miss
    /// a contended insert, so a handful of attempts is allowed.
    #[test]
    fn top_list_tracks_large_alloc() {
        // Larger than any other test's allocation, so it always beats the
        // table's minimum and is never evicted by a concurrent test.
        let layout = Layout::from_size_align(1 << 23, 16).unwrap();
        let mut tracked = false;
        for _ in 0..16 {
            let ptr = unsafe { CountingAllocator.alloc(layout) };
            assert!(!ptr.is_null());
            tracked = top_blocks().iter().any(|b| b.ptr == ptr as usize);
            unsafe { CountingAllocator.dealloc(ptr, layout) };
            if tracked {
                break;
            }
        }
        assert!(tracked, "large live block never tracked");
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
