//! Gamelib heap-accounting ABI (retained).
//!
//! A gamelib is a separate dylib linking its own Rust runtime. Its allocations
//! now route through the host's process-wide allocator (`v1:mem`), which counts
//! them itself, so this export is superseded: the DLL reports zeros and only
//! keeps the export so the host's loader ABI still resolves it (see
//! `deerpunk_engine_sdk::heap`). The host no longer reads its numbers for
//! `memlist`.

/// One gamelib DLL's own heap totals. `version`/`struct_bytes` let the host
/// tell an incompatible export apart before trusting the fields.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GamelibHeapStats {
    pub live_bytes: u64,
    pub peak_bytes: u64,
    pub allocs: u64,
    pub struct_bytes: u32,
    pub version: u32,
}

/// Version of [`GamelibHeapStats`] this build writes.
pub const GAMELIB_HEAP_STATS_VERSION: u32 = 1;

/// `deerpunk_gamelib_heap_stats` as resolved from a gamelib DLL.
pub type GamelibHeapStatsFn = unsafe extern "C" fn(out: *mut GamelibHeapStats) -> i32;

/// Read a DLL's counters through its export. `None` when the DLL predates the
/// export (old builds must still load) or refuses the write.
pub fn read_gamelib_heap_stats(f: Option<GamelibHeapStatsFn>) -> Option<GamelibHeapStats> {
    let f = f?;
    let mut out = GamelibHeapStats::default();
    // SAFETY: the export writes a fully initialized `GamelibHeapStats` on 0.
    if unsafe { f(&mut out) } == 0 {
        Some(out)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" fn fake_stats(out: *mut GamelibHeapStats) -> i32 {
        unsafe {
            out.write(GamelibHeapStats {
                live_bytes: 7,
                peak_bytes: 9,
                allocs: 1,
                struct_bytes: std::mem::size_of::<GamelibHeapStats>() as u32,
                version: GAMELIB_HEAP_STATS_VERSION,
            });
        }
        0
    }

    extern "C" fn refusing_stats(_out: *mut GamelibHeapStats) -> i32 {
        -1
    }

    #[test]
    fn missing_export_reads_none() {
        assert_eq!(read_gamelib_heap_stats(None), None);
    }

    #[test]
    fn present_export_reads_stats() {
        let stats = read_gamelib_heap_stats(Some(fake_stats)).expect("stats");
        assert_eq!(stats.live_bytes, 7);
        assert_eq!(stats.peak_bytes, 9);
        assert_eq!(stats.allocs, 1);
    }

    #[test]
    fn refusing_export_reads_none() {
        assert_eq!(read_gamelib_heap_stats(Some(refusing_stats)), None);
    }
}
