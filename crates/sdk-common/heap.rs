//! Gamelib heap: a stateless proxy over the host's allocator.
//!
//! A gamelib links its own Rust runtime, so its `#[global_allocator]` is this
//! proxy. Once [`install_host_mem`] records the host's `v1:mem:*` entry points
//! (called from `install_engine`), every allocation goes through the host's one
//! counting allocator, which owns the only header in the process: a free from
//! either side is consistent and exactly counted, and gamelib blocks are
//! charged the host's separate "game" counters.
//!
//! Before install — or against an old host without `v1:mem` — the proxy falls
//! back to `System` with no header. The host recognizes those blocks by their
//! missing signature and releases them as raw pointers, so the fallback is
//! safe.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::OnceLock;

use deerpunk_engine_ffi::{GamelibHeapStats, GAMELIB_HEAP_STATS_VERSION};

/// Host allocator entry points, as resolved from `v1:mem:*`.
///
/// `ctx` is the leading engine pointer every MethodDB trampoline takes; the
/// arguments match the trampoline signatures exactly.
pub struct HostMemFns {
    pub ctx: *mut u8,
    pub alloc: unsafe extern "C" fn(*mut u8, usize, usize) -> usize,
    pub realloc: unsafe extern "C" fn(*mut u8, usize, usize, usize, usize) -> usize,
    pub dealloc: unsafe extern "C" fn(*mut u8, usize, usize, usize),
}

// SAFETY: the trampoline addresses are immutable for the life of the process
// and the `ctx` outlives the loaded DLL (the host owns it).
unsafe impl Send for HostMemFns {}
unsafe impl Sync for HostMemFns {}

/// The host allocator, or `None` while the gamelib runs on its own `System`
/// fallback. Set once by [`install_host_mem`]; the allocator reads it directly
/// rather than resolving lazily on the first allocation.
static HOST_MEM: OnceLock<HostMemFns> = OnceLock::new();

/// Record the host allocator entry points. Called once by `install_engine`,
/// only when all three `v1:mem:*` methods resolved.
pub(crate) fn install_host_mem(fns: HostMemFns) {
    let _ = HOST_MEM.set(fns);
}

/// The stateless gamelib allocator installed as the DLL's `#[global_allocator]`.
pub struct HostProxyAllocator;

#[global_allocator]
static HOST_PROXY: HostProxyAllocator = HostProxyAllocator;

unsafe impl GlobalAlloc for HostProxyAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        dispatch_alloc(HOST_MEM.get(), layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        dispatch_dealloc(HOST_MEM.get(), ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        dispatch_realloc(HOST_MEM.get(), ptr, layout, new_size)
    }
}

/// Allocate through the host, or `System` when there is none yet. `size == 0`
/// follows the `GlobalAlloc` contract (a dangling pointer) and never calls the
/// host.
unsafe fn dispatch_alloc(fns: Option<&HostMemFns>, layout: Layout) -> *mut u8 {
    if layout.size() == 0 {
        return layout.align() as *mut u8;
    }
    match fns {
        Some(f) => (f.alloc)(f.ctx, layout.size(), layout.align()) as *mut u8,
        None => System.alloc(layout),
    }
}

unsafe fn dispatch_dealloc(fns: Option<&HostMemFns>, ptr: *mut u8, layout: Layout) {
    if layout.size() == 0 {
        return;
    }
    match fns {
        Some(f) => (f.dealloc)(f.ctx, ptr as usize, layout.size(), layout.align()),
        None => System.dealloc(ptr, layout),
    }
}

unsafe fn dispatch_realloc(
    fns: Option<&HostMemFns>,
    ptr: *mut u8,
    layout: Layout,
    new_size: usize,
) -> *mut u8 {
    if new_size == 0 {
        dispatch_dealloc(fns, ptr, layout);
        return layout.align() as *mut u8;
    }
    if layout.size() == 0 {
        let grown = Layout::from_size_align_unchecked(new_size, layout.align());
        return dispatch_alloc(fns, grown);
    }
    match fns {
        Some(f) => {
            (f.realloc)(f.ctx, ptr as usize, layout.size(), layout.align(), new_size) as *mut u8
        }
        None => System.realloc(ptr, layout, new_size),
    }
}

/// Fill `out` with this DLL's heap counters. Returns 0 on success, -1 for a
/// null `out`.
///
/// Superseded: the host now counts gamelib allocations itself (`v1:mem`), so
/// this always reports zeros. The export is kept unchanged for the host's
/// loader ABI (old and new hosts must still resolve it).
#[no_mangle]
pub extern "C" fn deerpunk_gamelib_heap_stats(out: *mut GamelibHeapStats) -> i32 {
    if out.is_null() {
        return -1;
    }
    unsafe {
        out.write(GamelibHeapStats {
            struct_bytes: std::mem::size_of::<GamelibHeapStats>() as u32,
            version: GAMELIB_HEAP_STATS_VERSION,
            ..Default::default()
        })
    };
    0
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    /// One proxied call, as seen by the test host functions.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Call {
        kind: u8,
        ptr: usize,
        size: usize,
        align: usize,
        new_size: usize,
    }

    static CALLS: Mutex<Vec<Call>> = Mutex::new(Vec::new());
    /// Serializes the tests that inspect `CALLS` (they mutate shared state).
    static SERIAL: Mutex<()> = Mutex::new(());

    unsafe extern "C" fn test_alloc(ctx: *mut u8, size: usize, align: usize) -> usize {
        CALLS.lock().unwrap().push(Call {
            kind: 0,
            ptr: ctx as usize,
            size,
            align,
            new_size: 0,
        });
        0x1000
    }

    unsafe extern "C" fn test_realloc(
        _ctx: *mut u8,
        ptr: usize,
        old_size: usize,
        align: usize,
        new_size: usize,
    ) -> usize {
        CALLS.lock().unwrap().push(Call {
            kind: 1,
            ptr,
            size: old_size,
            align,
            new_size,
        });
        ptr + 1
    }

    unsafe extern "C" fn test_dealloc(_ctx: *mut u8, ptr: usize, size: usize, align: usize) {
        CALLS.lock().unwrap().push(Call {
            kind: 2,
            ptr,
            size,
            align,
            new_size: 0,
        });
    }

    fn fns() -> HostMemFns {
        HostMemFns {
            ctx: 0xABCD as *mut u8,
            alloc: test_alloc,
            realloc: test_realloc,
            dealloc: test_dealloc,
        }
    }

    /// Before install the proxy is a plain `System` allocator: a full
    /// alloc/realloc/dealloc round-trip works with no host calls.
    #[test]
    fn fallback_round_trips_through_system() {
        let _serial = SERIAL.lock().unwrap();
        let layout = Layout::from_size_align(64, 16).unwrap();
        let p = unsafe { dispatch_alloc(None, layout) };
        assert!(!p.is_null());
        unsafe { std::ptr::write_bytes(p, 0x5A, 64) };
        let grown = unsafe { dispatch_realloc(None, p, layout, 4096) };
        assert!(!grown.is_null());
        unsafe { std::ptr::write_bytes(grown, 0xA5, 4096) };
        unsafe { dispatch_dealloc(None, grown, Layout::from_size_align(4096, 16).unwrap()) };
        assert!(CALLS.lock().unwrap().is_empty());
    }

    /// With the host installed, every call reaches it with the exact
    /// arguments of the matching `v1:mem` method.
    #[test]
    fn install_routes_calls_to_host() {
        let _serial = SERIAL.lock().unwrap();
        CALLS.lock().unwrap().clear();
        let f = fns();
        let layout = Layout::from_size_align(100, 32).unwrap();
        let p = unsafe { dispatch_alloc(Some(&f), layout) };
        assert_eq!(p as usize, 0x1000);
        let grown = unsafe { dispatch_realloc(Some(&f), p, layout, 200) };
        assert_eq!(grown as usize, 0x1001);
        let new_layout = Layout::from_size_align(200, 32).unwrap();
        unsafe { dispatch_dealloc(Some(&f), grown, new_layout) };
        let calls = CALLS.lock().unwrap().clone();
        assert_eq!(
            calls,
            vec![
                Call {
                    kind: 0,
                    ptr: 0xABCD,
                    size: 100,
                    align: 32,
                    new_size: 0
                },
                Call {
                    kind: 1,
                    ptr: 0x1000,
                    size: 100,
                    align: 32,
                    new_size: 200
                },
                Call {
                    kind: 2,
                    ptr: 0x1001,
                    size: 200,
                    align: 32,
                    new_size: 0
                },
            ]
        );
    }

    /// A zero-size alloc/dealloc follows the contract and never reaches the
    /// host.
    #[test]
    fn size_zero_never_calls_the_host() {
        let _serial = SERIAL.lock().unwrap();
        CALLS.lock().unwrap().clear();
        let f = fns();
        let zero = Layout::from_size_align(0, 8).unwrap();
        assert_eq!(unsafe { dispatch_alloc(Some(&f), zero) } as usize, 8);
        unsafe { dispatch_dealloc(Some(&f), 0x1234 as *mut u8, zero) };
        assert!(CALLS.lock().unwrap().is_empty());
    }

    /// The retained export is inert: it reports zeros with the right
    /// version/struct size and rejects a null pointer.
    #[test]
    fn heap_stats_export_reports_zeros() {
        let mut out = GamelibHeapStats::default();
        assert_eq!(deerpunk_gamelib_heap_stats(&mut out), 0);
        assert_eq!(out.live_bytes, 0);
        assert_eq!(out.peak_bytes, 0);
        assert_eq!(out.allocs, 0);
        assert_eq!(
            out.struct_bytes,
            std::mem::size_of::<GamelibHeapStats>() as u32
        );
        assert_eq!(out.version, GAMELIB_HEAP_STATS_VERSION);
        assert_eq!(deerpunk_gamelib_heap_stats(std::ptr::null_mut()), -1);
    }
}
