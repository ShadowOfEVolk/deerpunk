//! Vendor-free profile capture contract over the active recorder.
//!
//! [`crate::puffin_lifecycle`] owns the recorder (puffin); this module is the
//! engine-side vocabulary the host console (`profile` command family) reads:
//! a capture window of decoded frames, each a per-thread tree of named
//! scopes. Nothing here mentions puffin types in its public surface.
//!
//! Contract:
//! - [`profile_capture_start`] begins collecting *completed* profiler frames
//!   into a bounded ring (oldest dropped past `max_frames`).
//! - [`profile_capture_take`] stops collecting and decodes everything held.
//! - [`profile_capture_cancel`] stops and discards.
//! - Without the `puffin` feature every function is a stub
//!   ([`profile_capture_available`] is `false`).
//!
//! A capture does not require the puffin viewer HTTP server: while it runs,
//! [`crate::profile_active`] is `true`, so `render_scope!` zones are
//! recorded even when the server failed to bind.
//!
//! Frame accounting rule (the host report states both counts): the recorder
//! hands a frame to sinks one host frame later (its scopes are sealed by the
//! next `new_frame`, which runs at the *begin* of the following host frame).
//! A capture therefore ends holding `frames` or `frames - 1` profiler
//! frames for a `frames`-long host window; the report prints both numbers
//! instead of hiding the skew.

/// One decoded profiler frame.
#[derive(Clone, Debug)]
pub struct ProfileFrame {
    /// Recorder frame counter (0-based, counts sealed frames).
    pub index: u64,
    /// Frame window start, recorder nanoseconds.
    pub start_ns: i64,
    /// Frame window end, recorder nanoseconds.
    pub end_ns: i64,
    /// One entry per thread that recorded anything, recorder order.
    pub threads: Vec<ProfileThread>,
}

/// One thread's scope forest within a [`ProfileFrame`].
#[derive(Clone, Debug)]
pub struct ProfileThread {
    /// Thread name as the recorder knows it.
    pub name: String,
    /// Top-level scopes, in start order.
    pub roots: Vec<ProfileNode>,
}

/// One named scope with its nested children.
#[derive(Clone, Debug)]
pub struct ProfileNode {
    /// Display name (may contain spaces).
    pub name: String,
    /// Scope start, recorder nanoseconds.
    pub start_ns: i64,
    /// Scope end, recorder nanoseconds (`end − start` is the total time).
    pub end_ns: i64,
    /// Direct children, in start order.
    pub children: Vec<ProfileNode>,
}

/// Whether the recorder contract is compiled in (`profiler_recorder`: debug
/// builds by default, `--features puffin` in release).
pub fn profile_capture_available() -> bool {
    #[cfg(profiler_recorder)]
    {
        true
    }
    #[cfg(not(profiler_recorder))]
    {
        false
    }
}

/// Begin collecting completed profiler frames into a ring of at most
/// `max_frames` entries (oldest dropped). Also starts the recorder if it was
/// not running yet, so a capture works on a quiet engine. A running capture
/// is replaced.
pub fn profile_capture_start(max_frames: usize) {
    #[cfg(profiler_recorder)]
    imp::start(max_frames);
    #[cfg(not(profiler_recorder))]
    let _ = max_frames; // no recorder in this build
}

/// Frames currently held by the capture.
pub fn profile_capture_len() -> usize {
    #[cfg(profiler_recorder)]
    {
        imp::len()
    }
    #[cfg(not(profiler_recorder))]
    {
        0
    }
}

/// Stop collecting and return everything held, decoded. Names are resolved
/// once here; frames outside a capture are never decoded.
pub fn profile_capture_take() -> Vec<ProfileFrame> {
    #[cfg(profiler_recorder)]
    {
        imp::take()
    }
    #[cfg(not(profiler_recorder))]
    {
        Vec::new()
    }
}

/// Decode what is held without stopping the capture (`profile top` on a
/// running capture). Empty when nothing is held.
pub fn profile_capture_snapshot() -> Vec<ProfileFrame> {
    #[cfg(profiler_recorder)]
    {
        imp::snapshot()
    }
    #[cfg(not(profiler_recorder))]
    {
        Vec::new()
    }
}

/// Stop collecting and discard everything held.
pub fn profile_capture_cancel() {
    #[cfg(profiler_recorder)]
    imp::cancel();
}

#[cfg(profiler_recorder)]
mod imp {
    use std::collections::VecDeque;
    use std::sync::{LazyLock, Mutex, OnceLock};

    use puffin::{FrameData, FrameSinkId, Reader, ScopeCollection, Stream};

    use super::{ProfileFrame, ProfileNode, ProfileThread};
    use crate::puffin_lifecycle::puffin_ensure_started;

    /// Scopes can nest arbitrarily deep through game code; past this the
    /// tree is cut (self-produced data, not untrusted input — the limit only
    /// keeps a runaway recursion from blowing the decode stack).
    const MAX_TREE_DEPTH: usize = 128;

    #[derive(Default)]
    struct CaptureState {
        collecting: bool,
        cap: usize,
        frames: VecDeque<std::sync::Arc<FrameData>>,
        /// Every scope the recorder has ever described. Fed from each frame's
        /// `scope_delta`, also while not capturing: a scope that stopped
        /// changing stops appearing in deltas, so a sink started late could
        /// never resolve it otherwise.
        scopes: ScopeCollection,
    }

    static CAPTURE: LazyLock<Mutex<CaptureState>> =
        LazyLock::new(|| Mutex::new(CaptureState::default()));
    static SINK_ID: OnceLock<FrameSinkId> = OnceLock::new();

    /// Register the one capture sink. Called once from
    /// [`puffin_ensure_started`](crate::puffin_lifecycle::puffin_ensure_started)
    /// — before any frame exists, so every scope's first appearance is seen.
    pub(crate) fn register_sink() {
        if SINK_ID.get().is_some() {
            return;
        }
        let mut profiler = puffin::GlobalProfiler::lock();
        let sink = Box::new(|frame: std::sync::Arc<FrameData>| on_frame(frame));
        let id = profiler.add_sink(sink);
        // Scopes registered before the sink existed (a recorder started by a
        // previous library in this process) still resolve.
        profiler.emit_scope_snapshot();
        let _ = SINK_ID.set(id);
    }

    fn on_frame(frame: std::sync::Arc<FrameData>) {
        // Runs on the recorder thread inside `new_frame`; `CAPTURE` is ours,
        // so this cannot re-enter the global profiler lock.
        let mut state = CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        for scope in &frame.scope_delta {
            state.scopes.insert(scope.clone());
        }
        if state.collecting {
            while state.frames.len() >= state.cap.max(1) {
                state.frames.pop_front();
            }
            state.frames.push_back(frame);
        }
    }

    pub fn start(max_frames: usize) {
        // The sink is registered by `puffin_ensure_started` (also called
        // here), so scopes recorded before this point already resolved.
        puffin_ensure_started();
        let mut state = CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        state.collecting = true;
        state.cap = max_frames.max(1);
        state.frames.clear();
    }

    pub fn len() -> usize {
        CAPTURE
            .lock()
            .map(|state| {
                if state.collecting {
                    state.frames.len()
                } else {
                    0
                }
            })
            .unwrap_or(0)
    }

    pub fn take() -> Vec<ProfileFrame> {
        let frames = {
            let mut state = CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
            state.collecting = false;
            std::mem::take(&mut state.frames)
        };
        decode_frames(&frames)
    }
    pub fn snapshot() -> Vec<ProfileFrame> {
        let frames: Vec<_> = CAPTURE
            .lock()
            .map(|state| state.frames.iter().cloned().collect())
            .unwrap_or_default();
        decode_frames(&frames)
    }

    pub fn cancel() {
        let mut state = CAPTURE.lock().unwrap_or_else(|p| p.into_inner());
        state.collecting = false;
        state.frames.clear();
    }

    fn decode_frames<'a>(
        frames: impl IntoIterator<Item = &'a std::sync::Arc<FrameData>>,
    ) -> Vec<ProfileFrame> {
        let scopes = CAPTURE
            .lock()
            .map(|state| state.scopes.clone())
            .unwrap_or_default();
        frames
            .into_iter()
            .filter_map(|frame| decode_frame(frame, &scopes))
            .collect()
    }

    /// `None` when the recorder failed to seal the frame — logged, not
    /// silently dropped.
    fn decode_frame(frame: &FrameData, scopes: &ScopeCollection) -> Option<ProfileFrame> {
        let unpacked = match frame.unpacked() {
            Ok(unpacked) => unpacked,
            Err(err) => {
                log::warn!(
                    "[profile] recorder frame {} unreadable: {err}",
                    frame.frame_index()
                );
                return None;
            }
        };
        let meta = unpacked.meta;
        // Puffin keys streams by `ThreadInfo` (name + first-scope start), so
        // one thread can appear several times per frame (every top-scope
        // close reports and resets the start time). Merge by name; entries
        // are `BTreeMap`-ordered by first start, so roots stay chronological.
        let mut merged: Vec<(String, Vec<ProfileNode>)> = Vec::new();
        for (info, stream) in &unpacked.thread_streams {
            let roots = decode_roots(&stream.stream, scopes);
            if let Some((_, roots_acc)) = merged.iter_mut().find(|(name, _)| *name == info.name) {
                roots_acc.extend(roots);
            } else {
                merged.push((info.name.clone(), roots));
            }
        }
        let threads = merged
            .into_iter()
            .map(|(name, roots)| ProfileThread { name, roots })
            .collect();
        Some(ProfileFrame {
            index: meta.frame_index,
            start_ns: meta.range_ns.0,
            end_ns: meta.range_ns.1,
            threads,
        })
    }

    fn decode_roots(stream: &Stream, scopes: &ScopeCollection) -> Vec<ProfileNode> {
        let reader = Reader::from_start(stream);
        match reader.read_top_scopes() {
            Ok(top) => top
                .iter()
                .map(|scope| decode_node(scope, stream, scopes, 0))
                .collect(),
            Err(_) => Vec::new(),
        }
    }

    fn decode_node(
        scope: &puffin::Scope<'_>,
        stream: &Stream,
        scopes: &ScopeCollection,
        depth: usize,
    ) -> ProfileNode {
        let name = scopes
            .fetch_by_id(&scope.id)
            .map(|details| details.name().clone().into_owned())
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| scope.record.data.to_string());
        let children = if depth >= MAX_TREE_DEPTH {
            Vec::new()
        } else {
            Reader::with_offset(stream, scope.child_begin_position)
                .map(|reader| match reader.read_top_scopes() {
                    Ok(children) => children
                        .iter()
                        .map(|child| decode_node(child, stream, scopes, depth + 1))
                        .collect(),
                    Err(_) => Vec::new(),
                })
                .unwrap_or_default()
        };
        ProfileNode {
            name,
            start_ns: scope.record.start_ns,
            end_ns: scope.record.start_ns + scope.record.duration_ns,
            children,
        }
    }
}

#[cfg(profiler_recorder)]
pub(crate) use imp::register_sink;

#[cfg(all(test, profiler_recorder))]
mod tests {
    use super::*;

    /// Single test: the global profiler is process-global, so everything
    /// (ring bound, decode, nesting, name resolution, ordering) is asserted
    /// in one pass. `puffin::profile_scope!` records onto the global
    /// profiler; `new_frame` seals the recorded batch and hands it to our
    /// sink, so each `seal()` call delivers one frame.
    #[test]
    fn capture_ring_and_decode() {
        crate::puffin_lifecycle::puffin_ensure_started();

        // Ring: cap 2, three frames delivered → the first is dropped.
        profile_capture_start(2);
        for _ in 0..3 {
            {
                puffin::profile_scope!("outer");
            }
            seal();
        }
        assert_eq!(profile_capture_len(), 2);
        let frames = profile_capture_take();
        assert_eq!(frames.len(), 2);
        assert_eq!(profile_capture_len(), 0);
        // Oldest dropped: consecutive indices starting past the first.
        let first = frames[0].index;
        assert_eq!(frames[1].index, first + 1);

        // Decode: nesting, names from the scope collection, start order.
        profile_capture_start(10);
        {
            puffin::profile_scope!("capture_test_middle_a");
            {
                puffin::profile_scope!("capture_test_leaf");
            }
            puffin::profile_scope!("capture_test_middle_b");
        }
        seal();
        let frames = profile_capture_take();
        assert_eq!(frames.len(), 1);
        let frame = &frames[0];
        assert!(frame.end_ns >= frame.start_ns);
        let roots = &frame
            .threads
            .iter()
            .find(|thread| thread.name.contains("capture_ring_and_decode"))
            .expect("test thread in decoded frame")
            .roots;
        // The sealed batch holds exactly the scopes recorded after the
        // capture started (earlier batches were consumed above); other
        // threads (e.g. the viewer server) are ignored. The three scopes'
        // bindings all live to the end of their block, so they nest:
        // middle_a { leaf, middle_b }.
        let names: Vec<&str> = roots.iter().map(|node| node.name.as_str()).collect();
        assert_eq!(names, vec!["capture_test_middle_a"]);
        let middle_a = &roots[0];
        let children: Vec<&str> = middle_a
            .children
            .iter()
            .map(|node| node.name.as_str())
            .collect();
        assert_eq!(children, vec!["capture_test_leaf", "capture_test_middle_b"]);
        let leaf = &middle_a.children[0];
        let middle_b = &middle_a.children[1];
        assert!(middle_b.children.is_empty());
        // Children start after their parent, siblings in start order.
        assert!(leaf.start_ns >= middle_a.start_ns);
        assert!(middle_b.start_ns >= leaf.end_ns);
    }

    /// Seal everything recorded so far into one delivered frame.
    fn seal() {
        puffin::GlobalProfiler::lock().new_frame();
    }
}
