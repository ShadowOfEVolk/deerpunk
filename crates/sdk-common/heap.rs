//! Gamelib heap accounting.
//!
//! A gamelib links its own copy of the Rust runtime, so the engine's counting
//! allocator never sees its heap. This module installs a `#[global_allocator]`
//! over `System` that counts the DLL's own live/peak bytes and allocations,
//! and exports the totals via [`deerpunk_gamelib_heap_stats`] for the host's
//! `memlist`.
//!
//! It carries no domains and allocator internals never allocate: only atomics
//! and `System` are touched.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicU64, Ordering};

use deerpunk_engine_ffi::{GamelibHeapStats, GAMELIB_HEAP_STATS_VERSION};

/// Per-allocation header (`[size, align]` of the caller's layout) placed just
/// before the returned pointer. The `System` pointer is `data - max(align,
/// HEADER)`, so the returned pointer keeps the caller's alignment.
const HEADER: usize = 2 * std::mem::size_of::<usize>();

pub struct HeapCountingAllocator {
    live_bytes: AtomicU64,
    peak_bytes: AtomicU64,
    allocs: AtomicU64,
}

impl HeapCountingAllocator {
    pub const fn new() -> Self {
        Self {
            live_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
            allocs: AtomicU64::new(0),
        }
    }

    fn read(&self) -> GamelibHeapStats {
        GamelibHeapStats {
            live_bytes: self.live_bytes.load(Ordering::Relaxed),
            peak_bytes: self.peak_bytes.load(Ordering::Relaxed),
            allocs: self.allocs.load(Ordering::Relaxed),
            struct_bytes: std::mem::size_of::<GamelibHeapStats>() as u32,
            version: GAMELIB_HEAP_STATS_VERSION,
        }
    }
}

impl Default for HeapCountingAllocator {
    fn default() -> Self {
        Self::new()
    }
}

#[global_allocator]
static GAMELIB_HEAP: HeapCountingAllocator = HeapCountingAllocator::new();

unsafe impl GlobalAlloc for HeapCountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let size = layout.size().max(1);
        // Align the `System` allocation to at least the header so the data
        // placed one `align` further stays aligned to the caller's request.
        let align = layout.align().max(HEADER);
        let sys_layout = match Layout::from_size_align(size + align, align) {
            Ok(l) => l,
            Err(_) => return std::ptr::null_mut(),
        };
        let base = System.alloc(sys_layout);
        if base.is_null() {
            return base;
        }
        let data = base.add(align);
        let header = data as *mut usize;
        header.sub(2).write(size);
        header.sub(1).write(layout.align());

        self.live_bytes.fetch_add(size as u64, Ordering::Relaxed);
        self.allocs.fetch_add(1, Ordering::Relaxed);
        self.peak_bytes
            .fetch_max(self.live_bytes.load(Ordering::Relaxed), Ordering::Relaxed);
        data
    }

    unsafe fn dealloc(&self, ptr: *mut u8, _layout: Layout) {
        let header = ptr as *mut usize;
        let size = header.sub(2).read();
        let align = header.sub(1).read().max(HEADER);
        System.dealloc(
            ptr.sub(align),
            Layout::from_size_align_unchecked(size + align, align),
        );
        self.live_bytes.fetch_sub(size as u64, Ordering::Relaxed);
        self.allocs.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Fill `out` with this DLL's heap counters. Returns 0 on success, -1 for a
/// null `out`. Reads plain atomics, so it is safe to call from any thread.
#[no_mangle]
pub extern "C" fn deerpunk_gamelib_heap_stats(out: *mut GamelibHeapStats) -> i32 {
    if out.is_null() {
        return -1;
    }
    unsafe { out.write(GAMELIB_HEAP.read()) };
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    // A local instance keeps the counters independent of the test harness's
    // own allocations through the global `GAMELIB_HEAP`.
    #[test]
    fn alloc_roundtrip_tracks_and_frees() {
        let a = HeapCountingAllocator::new();
        assert_eq!(a.read().live_bytes, 0);

        let layout = Layout::from_size_align(1234, 64).unwrap();
        let p = unsafe { a.alloc(layout) };
        assert!(!p.is_null());
        assert_eq!(p as usize % 64, 0, "requested alignment kept");
        unsafe { std::ptr::write_bytes(p, 0xAB, layout.size()) };

        let during = a.read();
        assert_eq!(during.live_bytes, 1234);
        assert_eq!(during.allocs, 1);
        assert_eq!(during.peak_bytes, 1234);

        unsafe { a.dealloc(p, layout) };
        let after = a.read();
        assert_eq!(after.live_bytes, 0);
        assert_eq!(after.allocs, 0);
        assert_eq!(after.peak_bytes, 1234, "peak survives frees");
    }

    #[test]
    fn alignment_and_size_edges_roundtrip() {
        let a = HeapCountingAllocator::new();
        for (size, align) in [(0usize, 1usize), (1, 1), (17, 8), (64, 16), (100, 4096)] {
            let layout = Layout::from_size_align(size, align).unwrap();
            let p = unsafe { a.alloc(layout) };
            assert!(!p.is_null(), "alloc({size}, {align})");
            assert_eq!(p as usize % align, 0, "alignment {align}");
            unsafe { std::ptr::write_bytes(p, 0x5A, size.max(1)) };
            unsafe { a.dealloc(p, layout) };
        }
        let s = a.read();
        assert_eq!(s.live_bytes, 0);
        assert_eq!(s.allocs, 0);
    }
}
