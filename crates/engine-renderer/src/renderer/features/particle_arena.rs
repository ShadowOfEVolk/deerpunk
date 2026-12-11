//! Persistent particle instance arena: per-texture buckets + dirty spans.
//!
//! Pattern twin of [`crate::gpu_scene::GpuScene`]: the renderer keeps a CPU
//! mirror of the instance buffer alongside the GPU buffer; every frame the
//! packed snapshot payload is diffed against the mirror and only changed
//! byte ranges are uploaded, coalesced into one `write_buffer` per range.
//!
//! One bucket per sprite texture (`tex_uri`), its instances contiguous at a
//! stable offset. A texture whose packed bytes did not change uploads
//! nothing; a texture whose particles moved uploads only its own span.
//! Buckets reserve a power-of-two capacity so steady emission stays in
//! place; growth past it (or a dead bucket's space being needed) re-lays
//! the buckets out in frame order and re-uploads the used prefix — the
//! same recreate-and-upload-all rule the other persistent buffers use.

use std::collections::HashMap;
use std::sync::Arc;

use bytemuck::Zeroable;

use deerpunk_engine_common::particle_gpu::{GPU_PARTICLE_STRIDE, GpuParticle, ParticleFrame};

use crate::gpu_scene::DirtyRanges;

/// Pure arena state: mirror + bucket slots + dirty ranges. `wgpu`-free so
/// the sync plan is unit-testable; [`ParticleArena`] owns the GPU buffer.
pub(crate) struct ParticleArenaState {
    /// CPU mirror of the GPU instance buffer, `cap` instances long. Rows a
    /// bucket reserves past its live count (its capacity headroom) hold
    /// stale bytes — never drawn, only rewritten on relayout.
    mirror: Vec<GpuParticle>,
    /// Sprite texture → contiguous bucket.
    slots: HashMap<Arc<str>, ArenaSlot>,
    /// Next free instance offset (append-only; compaction happens on
    /// relayout, when dead buckets' space is reclaimed).
    high_water: usize,
    /// Instance capacity of the mirror.
    cap: usize,
    dirty: DirtyRanges,
}

/// One texture bucket's place in the arena.
#[derive(Clone, Copy)]
struct ArenaSlot {
    /// First instance of the bucket.
    base: u32,
    /// Live instances this frame.
    len: u32,
    /// Reserved instances; `len` may move within `cap` without moving the
    /// bucket. Always a power of two.
    cap: u32,
}

impl ParticleArenaState {
    pub fn new(cap: usize) -> Self {
        Self {
            mirror: vec![GpuParticle::zeroed(); cap],
            slots: HashMap::new(),
            high_water: 0,
            cap,
            dirty: DirtyRanges::default(),
        }
    }

    /// Instance capacity (mirror and buffer size contract).
    pub fn cap_instances(&self) -> usize {
        self.cap
    }

    /// Arena instance offset of a texture bucket (draw addressing).
    pub fn base(&self, uri: &str) -> Option<u32> {
        self.slots.get(uri).map(|slot| slot.base)
    }

    /// Coalesced dirty `[start, end)` instance ranges to upload.
    pub fn dirty_spans(&self) -> std::iter::Copied<std::slice::Iter<'_, (u32, u32)>> {
        (&self.dirty).into_iter()
    }

    pub fn clear_dirty(&mut self) {
        self.dirty.clear();
    }

    /// Mirror contents as bytes (the upload source).
    pub fn mirror_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.mirror)
    }

    /// Diff the frame payload into the mirror, marking changed spans.
    ///
    /// Steady frame (every bucket fits its slot): byte-compare per bucket,
    /// upload only what differs. Otherwise — a bucket outgrew its capacity
    /// or a new one does not fit the append area — re-lay all buckets out in
    /// frame order (dead buckets' space reclaimed) and mark the whole used
    /// prefix. When even the compact layout does not fit, capacity doubles
    /// first; the buffer is recreated by the caller off [`Self::cap_instances`].
    pub fn sync(&mut self, frame: &ParticleFrame) {
        let mut append_need = 0usize;
        let mut compact_need = 0usize;
        for range in &frame.ranges {
            match self.slots.get(&range.tex_uri) {
                Some(slot) if range.len as usize <= slot.cap as usize => {
                    compact_need += slot.cap as usize;
                }
                // New bucket, or one that outgrew its capacity: it will
                // append at the high-water mark.
                _ => {
                    let cap = Self::slot_cap(range.len);
                    compact_need += cap;
                    append_need += cap;
                }
            }
        }
        if self.high_water + append_need <= self.cap {
            self.sync_incremental(frame);
        } else {
            self.relayout(frame, compact_need);
        }
    }

    /// Every bucket stays at its offset: byte-compare against the mirror,
    /// copy + mark only what changed. A bucket outgrowing its capacity
    /// re-appends at the high-water mark (its old span becomes a hole that
    /// the next relayout reclaims).
    fn sync_incremental(&mut self, frame: &ParticleFrame) {
        for range in &frame.ranges {
            let len = range.len as usize;
            let src = &frame.instances[range.offset as usize..][..len];
            let Some(slot) = self
                .slots
                .get_mut(&range.tex_uri)
                .filter(|slot| len <= slot.cap as usize)
            else {
                self.append_bucket(&range.tex_uri, src, range.len);
                continue;
            };
            let base = slot.base as usize;
            let changed =
                len != slot.len as usize || span_differs(&self.mirror[base..base + len], src);
            if changed {
                self.mirror[base..base + len].copy_from_slice(src);
                self.dirty.mark(slot.base, range.len);
            }
            slot.len = range.len;
        }
    }

    /// Append a new bucket (or a grown one) at the high-water mark.
    fn append_bucket(&mut self, uri: &Arc<str>, src: &[GpuParticle], len: u32) {
        let cap = Self::slot_cap(len);
        let base = self.high_water;
        self.high_water += cap;
        self.mirror[base..base + len as usize].copy_from_slice(src);
        self.dirty.mark(base as u32, len);
        self.slots.insert(
            Arc::clone(uri),
            ArenaSlot {
                base: base as u32,
                len,
                cap: cap as u32,
            },
        );
    }

    /// Compact re-layout in frame order: dead buckets' space reclaimed,
    /// existing capacities kept (headroom survives churn), whole used
    /// prefix marked. Grows the capacity first when even the compact layout
    /// does not fit (`need`).
    fn relayout(&mut self, frame: &ParticleFrame, need: usize) {
        if need > self.cap {
            let mut cap = self.cap.max(1);
            while cap < need {
                cap *= 2;
            }
            self.cap = cap;
            self.mirror.resize(cap, GpuParticle::zeroed());
        }
        let mut slots = HashMap::with_capacity(frame.ranges.len());
        let mut cursor = 0usize;
        for range in &frame.ranges {
            let cap = match self.slots.get(&range.tex_uri) {
                Some(slot) => slot.cap as usize,
                None => Self::slot_cap(range.len),
            };
            let len = range.len as usize;
            let src = &frame.instances[range.offset as usize..][..len];
            let base = cursor;
            cursor += cap;
            self.mirror[base..base + len].copy_from_slice(src);
            slots.insert(
                Arc::clone(&range.tex_uri),
                ArenaSlot {
                    base: base as u32,
                    len: range.len,
                    cap: cap as u32,
                },
            );
        }
        self.slots = slots;
        self.high_water = cursor;
        self.dirty.mark(0, cursor as u32);
    }

    /// Bucket capacity: power-of-two headroom over the live count, so
    /// steady emission/decay stays in place instead of churning offsets.
    fn slot_cap(len: u32) -> usize {
        len.max(1).next_power_of_two() as usize
    }
}

/// GPU buffer + state wrapper: one place where upload bytes are counted.
pub(crate) struct ParticleArena {
    buf: wgpu::Buffer,
    buf_instances: usize,
    state: ParticleArenaState,
}

impl ParticleArena {
    pub fn new(device: &wgpu::Device, init_cap: usize) -> Self {
        let buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("particle instances"),
            size: (init_cap * GPU_PARTICLE_STRIDE as usize) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            buf,
            buf_instances: init_cap,
            state: ParticleArenaState::new(init_cap),
        }
    }

    /// Draw addressing: the instance buffer slice a texture bucket occupies.
    pub fn base(&self, uri: &str) -> Option<u32> {
        self.state.base(uri)
    }

    pub fn buffer(&self) -> &wgpu::Buffer {
        &self.buf
    }

    /// Mirror this frame's payload into the arena and upload the coalesced
    /// dirty spans. Returns the instance bytes uploaded (0 = idle scene).
    pub fn sync(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame: &ParticleFrame,
    ) -> u64 {
        self.state.sync(frame);
        if self.state.cap_instances() != self.buf_instances {
            self.buf = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("particle instances"),
                size: (self.state.cap_instances() * GPU_PARTICLE_STRIDE as usize) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.buf_instances = self.state.cap_instances();
        }
        let stride = GPU_PARTICLE_STRIDE as u64;
        let mut bytes = 0u64;
        for (start, end) in self.state.dirty_spans() {
            let lo = start as u64 * stride;
            let span = (end - start) as u64 * stride;
            queue.write_buffer(
                &self.buf,
                lo,
                &self.state.mirror_bytes()[lo as usize..(lo + span) as usize],
            );
            crate::render_profile::note_upload(span);
            bytes += span;
        }
        self.state.clear_dirty();
        bytes
    }
}

/// Byte-level compare: `GpuParticle` carries no `PartialEq`, and the packed
/// payload is a plain slab.
fn span_differs(a: &[GpuParticle], b: &[GpuParticle]) -> bool {
    bytemuck::cast_slice::<GpuParticle, u8>(a) != bytemuck::cast_slice::<GpuParticle, u8>(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use deerpunk_engine_common::particle_gpu::ParticleDrawRange;

    /// A frame with one contiguous bucket per texture, laid out in order.
    fn frame(buckets: &[(&str, Vec<GpuParticle>)]) -> ParticleFrame {
        let mut f = ParticleFrame::default();
        let mut offset = 0u32;
        for (uri, instances) in buckets {
            let len = instances.len() as u32;
            f.instances.extend_from_slice(instances);
            f.ranges.push(ParticleDrawRange {
                tex_uri: Arc::from(*uri),
                offset,
                len,
            });
            offset += len;
        }
        f
    }

    /// Distinct instances so any mix-up between buckets shows up in a diff.
    fn bucket(tag: f32, n: usize) -> Vec<GpuParticle> {
        (0..n)
            .map(|i| GpuParticle {
                center: [tag + i as f32, tag, tag],
                ..GpuParticle::zeroed()
            })
            .collect()
    }

    fn moved(bucket: &[GpuParticle], at: usize) -> Vec<GpuParticle> {
        let mut v = bucket.to_vec();
        v[at].center[0] += 100.0;
        v
    }

    /// Span bytes a renderer would upload for `state`'s pending spans.
    fn pending_bytes(state: &ParticleArenaState) -> u64 {
        state
            .dirty_spans()
            .map(|(s, e)| (e - s) as u64 * GPU_PARTICLE_STRIDE as u64)
            .sum()
    }

    #[test]
    fn idle_frame_uploads_nothing() {
        let mut state = ParticleArenaState::new(16);
        let f = frame(&[("leaf", bucket(1.0, 4)), ("smoke", bucket(2.0, 3))]);
        state.sync(&f);
        let first = pending_bytes(&state);
        assert_eq!(first, 7 * GPU_PARTICLE_STRIDE as u64);
        state.clear_dirty();
        // Same payload again (paused tick, second camera): nothing changed.
        state.sync(&f);
        assert_eq!(pending_bytes(&state), 0);
        assert_eq!(state.dirty_spans().count(), 0);
    }

    #[test]
    fn one_moved_system_uploads_only_its_range() {
        let mut state = ParticleArenaState::new(16);
        let a = bucket(1.0, 4);
        let b = bucket(2.0, 3);
        state.sync(&frame(&[("a", a.clone()), ("b", b.clone())]));
        state.clear_dirty();
        // Only `a`'s particles moved this frame.
        state.sync(&frame(&[("a", moved(&a, 1)), ("b", b)]));
        let spans: Vec<(u32, u32)> = state.dirty_spans().collect();
        assert_eq!(spans, vec![(0, 4)]);
        assert_eq!(pending_bytes(&state), 4 * GPU_PARTICLE_STRIDE as u64);
    }

    #[test]
    fn adjacent_dirty_buckets_coalesce_into_one_span() {
        let mut state = ParticleArenaState::new(16);
        let a = bucket(1.0, 2);
        let b = bucket(2.0, 2);
        let c = bucket(3.0, 4);
        state.sync(&frame(&[
            ("a", a.clone()),
            ("b", b.clone()),
            ("c", c.clone()),
        ]));
        state.clear_dirty();
        // All three moved and their live spans touch: one merged upload.
        state.sync(&frame(&[
            ("a", moved(&a, 0)),
            ("b", moved(&b, 1)),
            ("c", moved(&c, 0)),
        ]));
        let spans: Vec<(u32, u32)> = state.dirty_spans().collect();
        assert_eq!(spans, vec![(0, 8)]);
        // Middle bucket quiet (same bytes as the previous frame): its span
        // splits the upload in two.
        state.clear_dirty();
        state.sync(&frame(&[
            ("a", moved(&a, 1)),
            ("b", moved(&b, 1)),
            ("c", moved(&c, 1)),
        ]));
        let spans: Vec<(u32, u32)> = state.dirty_spans().collect();
        assert_eq!(spans, vec![(0, 2), (4, 8)]);
    }

    #[test]
    fn steady_growth_stays_in_place_until_capacity_runs_out() {
        let mut state = ParticleArenaState::new(16);
        let small = bucket(1.0, 4); // capacity 4 (next pow2)
        state.sync(&frame(&[("leaf", small)]));
        let base4 = state.base("leaf").unwrap();
        state.clear_dirty();
        // First growth (4 → 5) exceeds the initial capacity: one relocation
        // to a capacity-8 slot, uploading exactly the live span.
        let grown = bucket(1.0, 5);
        state.sync(&frame(&[("leaf", grown.clone())]));
        assert_eq!(state.dirty_spans().count(), 1);
        let base8 = state.base("leaf").unwrap();
        assert_ne!(base8, base4);
        state.clear_dirty();
        // Emission within the reserved capacity: same offset, only the
        // live span uploads.
        for n in 6..=8 {
            state.sync(&frame(&[("leaf", bucket(1.0, n))]));
            let spans: Vec<(u32, u32)> = state.dirty_spans().collect();
            assert_eq!(spans, vec![(base8, base8 + n as u32)], "n = {n}");
            assert_eq!(state.base("leaf"), Some(base8));
            state.clear_dirty();
        }
        // 8 → 9 relocates again (capacity 16).
        state.sync(&frame(&[("leaf", bucket(1.0, 9))]));
        assert_ne!(state.base("leaf"), Some(base8));
    }

    #[test]
    fn capacity_growth_recreates_and_uploads_everything() {
        let mut state = ParticleArenaState::new(8);
        let a = bucket(1.0, 4);
        state.sync(&frame(&[("a", a.clone())]));
        state.clear_dirty();
        // A new bucket (capacity 8) does not fit the append area and even
        // the compact layout exceeds the capacity: double it, re-lay both
        // buckets out in frame order, upload the whole used prefix.
        let b = bucket(2.0, 5);
        state.sync(&frame(&[("a", a.clone()), ("b", b.clone())]));
        assert_eq!(state.cap_instances(), 16);
        let spans: Vec<(u32, u32)> = state.dirty_spans().collect();
        assert_eq!(spans, vec![(0, 12)]);
        assert_eq!(pending_bytes(&state), 12 * GPU_PARTICLE_STRIDE as u64);
        assert_eq!((state.base("a").unwrap(), state.base("b").unwrap()), (0, 4));
        // And the next idle frame is free again.
        state.clear_dirty();
        state.sync(&frame(&[("a", a), ("b", b)]));
        assert_eq!(pending_bytes(&state), 0);
    }

    #[test]
    fn dead_bucket_space_is_reclaimed_on_relayout() {
        let mut state = ParticleArenaState::new(8);
        state.sync(&frame(&[("a", bucket(1.0, 4)), ("b", bucket(2.0, 4))]));
        state.clear_dirty();
        // `a` died: nothing uploads (its stale rows are never drawn).
        state.sync(&frame(&[("b", bucket(2.0, 4))]));
        assert_eq!(pending_bytes(&state), 0);
        assert_eq!(state.base("b"), Some(4));
        // A new bucket needs `b`'s old append area: compact relayout moves
        // `b` to the front and re-uploads the used prefix.
        let c = bucket(3.0, 4);
        state.sync(&frame(&[("b", bucket(2.0, 4)), ("c", c.clone())]));
        let spans: Vec<(u32, u32)> = state.dirty_spans().collect();
        assert_eq!(spans, vec![(0, 8)]);
        assert_eq!((state.base("b").unwrap(), state.base("c").unwrap()), (0, 4));
        state.clear_dirty();
        // Steady afterwards.
        state.sync(&frame(&[("b", bucket(2.0, 4)), ("c", c)]));
        assert_eq!(pending_bytes(&state), 0);
    }
}
