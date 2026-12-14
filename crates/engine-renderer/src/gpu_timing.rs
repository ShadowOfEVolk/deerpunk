//! GPU frame timestamps (wgpu `TIMESTAMP_QUERY`).
//!
//! The frame writes `frame_start` before the graph and `frame_end` after the
//! last command, plus one start marker per GPU group (`r_speeds 3`). The
//! timestamps resolve into a small mapping buffer that is read back
//! asynchronously a frame or two later, so a frame never waits on the GPU.
//!
//! Timestamps are optional: a backend without `TIMESTAMP_QUERY` leaves
//! [`GpuTimer::last`] `None` and the profile reports no GPU time rather than a
//! fabricated one. Where `TIMESTAMP_QUERY_INSIDE_ENCODERS` is also missing
//! (Apple Metal samples at stage boundaries only), a one-thread dispatch
//! backs each marker: Metal does not sample an empty compute pass.

use wgpu::{CommandEncoder, ComputePassDescriptor, ComputePassTimestampWrites};

/// Query slots: frame start, frame end, then one start marker per group.
const QUERY_FRAME_START: u32 = 0;
const QUERY_FRAME_END: u32 = 1;
const QUERY_GROUP_BASE: u32 = 2;
/// Groups in profile order: prepass, Hi-Z, AO, mesh, post.
pub const GROUP_COUNT: usize = 5;
const QUERY_COUNT: u32 = QUERY_GROUP_BASE + GROUP_COUNT as u32;

/// Frames in flight a readback may lag behind before timing is skipped. Bounded
/// so a stalled GPU cannot grow the readback set.
const TIMER_SLOTS: usize = 3;

/// One slot of timestamp results, `u64` per query.
const RESULT_BYTES: u64 = QUERY_COUNT as u64 * 8;

/// Completed GPU timings of one frame, milliseconds.
#[derive(Clone, Copy, Debug, Default)]
pub struct GpuTimings {
    pub total_ms: f64,
    /// Groups in profile order; `None` for a group the frame did not run.
    pub pass_ms: [Option<f64>; GROUP_COUNT],
}

#[derive(PartialEq, Eq, Clone, Copy)]
enum SlotState {
    Free,
    Encoding,
    Encoded,
    Submitted,
}

struct TimerSlot {
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    state: SlotState,
    /// Bit `g` set when group `g`'s start was written this frame.
    group_mask: u8,
    rx: Option<std::sync::mpsc::Receiver<Result<(), wgpu::BufferAsyncError>>>,
}

impl TimerSlot {
    fn new(device: &wgpu::Device) -> Self {
        let query_set = device.create_query_set(&wgpu::QuerySetDescriptor {
            label: Some("frame timestamps"),
            ty: wgpu::QueryType::Timestamp,
            count: QUERY_COUNT,
        });
        let resolve = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame timestamps resolve"),
            size: RESULT_BYTES,
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame timestamps readback"),
            size: RESULT_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Self {
            query_set,
            resolve,
            readback,
            state: SlotState::Free,
            group_mask: 0,
            rx: None,
        }
    }
}

/// Per-frame timestamp recording. Owned by the renderer while the frame graph
/// is encoded; [`GpuTimer`] keeps the slot's state and the readback.
pub struct GpuFrameTimer {
    slot: usize,
    query_set: wgpu::QuerySet,
    resolve: wgpu::Buffer,
    readback: wgpu::Buffer,
    level: u32,
    group_mask: u8,
    marker_pipeline: Option<wgpu::ComputePipeline>,
}

impl GpuFrameTimer {
    /// Write one query at the current command position; on Metal sample the
    /// end of the marker dispatch rather than the start of an encoder.
    fn write_marker(&self, encoder: &mut CommandEncoder, index: u32) {
        if let Some(pipeline) = &self.marker_pipeline {
            let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("gpu timestamp marker"),
                timestamp_writes: Some(ComputePassTimestampWrites {
                    query_set: &self.query_set,
                    beginning_of_pass_write_index: None,
                    end_of_pass_write_index: Some(index),
                }),
            });
            pass.set_pipeline(pipeline);
            pass.dispatch_workgroups(1, 1, 1);
        } else {
            encoder.write_timestamp(&self.query_set, index);
        }
    }

    /// Write the frame-start timestamp. Call once before any pass.
    pub fn write_start(&self, encoder: &mut CommandEncoder) {
        self.write_marker(encoder, QUERY_FRAME_START);
    }

    /// Mark the first running pass of `group` (`0..GROUP_COUNT`). Group starts
    /// are only written at `r_speeds 3`; a repeated group (multi-camera) is
    /// ignored so the start markers stay monotonic.
    pub fn mark_group(&mut self, encoder: &mut CommandEncoder, group: u8) {
        if self.level < 3 {
            return;
        }
        let bit = 1u8 << group;
        if self.group_mask & bit != 0 {
            return;
        }
        self.group_mask |= bit;
        self.write_marker(encoder, QUERY_GROUP_BASE + group as u32);
    }

    /// Write the frame-end timestamp and resolve the queries into the readback
    /// buffer. Returns the slot and its group mask so the timer can map it
    /// after submit.
    pub fn finish(self, encoder: &mut CommandEncoder) -> (usize, u8) {
        self.write_marker(encoder, QUERY_FRAME_END);
        encoder.resolve_query_set(&self.query_set, 0..QUERY_COUNT, &self.resolve, 0);
        encoder.copy_buffer_to_buffer(&self.resolve, 0, &self.readback, 0, RESULT_BYTES);
        (self.slot, self.group_mask)
    }
}

/// Optional GPU timestamp timer.
pub struct GpuTimer {
    slots: Vec<TimerSlot>,
    level: u32,
    timestamp_period: f32,
    marker_pipeline: Option<wgpu::ComputePipeline>,
    last: Option<GpuTimings>,
}

impl GpuTimer {
    /// Build the timer. `supported` is the device's `TIMESTAMP_QUERY`
    /// capability; `inside_encoders` its `TIMESTAMP_QUERY_INSIDE_ENCODERS`.
    /// When `supported` is false the timer never records.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        supported: bool,
        inside_encoders: bool,
    ) -> Self {
        let slots = if supported {
            (0..TIMER_SLOTS).map(|_| TimerSlot::new(device)).collect()
        } else {
            Vec::new()
        };
        let marker_pipeline = (supported && !inside_encoders).then(|| {
            let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some("gpu timestamp marker"),
                source: wgpu::ShaderSource::Wgsl("@compute @workgroup_size(1) fn main() {}".into()),
            });
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("gpu timestamp marker"),
                layout: None,
                module: &shader,
                entry_point: Some("main"),
                compilation_options: Default::default(),
                cache: None,
            })
        });
        Self {
            slots,
            level: 0,
            timestamp_period: queue.get_timestamp_period(),
            marker_pipeline,
            last: None,
        }
    }

    /// HUD level (`r_speeds`). `>= 2` records the frame total, `>= 3` the
    /// per-group breakdown.
    pub fn set_level(&mut self, level: u32) {
        self.level = level;
    }

    /// The last completed readback, if any.
    pub fn last(&self) -> Option<&GpuTimings> {
        self.last.as_ref()
    }

    /// Reserve a free slot and write the frame start. `None` when the timer is
    /// disabled, unsupported, or every slot still holds an in-flight readback.
    pub fn begin(&mut self, encoder: &mut CommandEncoder) -> Option<GpuFrameTimer> {
        if self.level < 2 || self.slots.is_empty() {
            return None;
        }
        let slot = self.slots.iter().position(|s| s.state == SlotState::Free)?;
        let s = &mut self.slots[slot];
        s.state = SlotState::Encoding;
        s.group_mask = 0;
        s.rx = None;
        let frame = GpuFrameTimer {
            slot,
            query_set: s.query_set.clone(),
            resolve: s.resolve.clone(),
            readback: s.readback.clone(),
            level: self.level,
            group_mask: 0,
            marker_pipeline: self.marker_pipeline.clone(),
        };
        frame.write_start(encoder);
        Some(frame)
    }

    /// The frame's command buffer is recorded; the slot waits for a submit.
    pub fn mark_encoded(&mut self, slot: usize, group_mask: u8) {
        let s = &mut self.slots[slot];
        s.group_mask = group_mask;
        s.state = SlotState::Encoded;
    }

    /// Map the readback for `slot`. Call only after the command buffer that
    /// holds the resolve has been submitted.
    pub fn commit(&mut self, slot: usize) {
        let s = &mut self.slots[slot];
        if s.state != SlotState::Encoded {
            return;
        }
        let (tx, rx) = std::sync::mpsc::channel();
        s.readback
            .slice(..)
            .map_async(wgpu::MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
        s.rx = Some(rx);
        s.state = SlotState::Submitted;
    }

    /// Free a slot whose command buffer will never be submitted (discard).
    pub fn discard(&mut self, slot: usize) {
        self.slots[slot].state = SlotState::Free;
        self.slots[slot].rx = None;
    }

    /// Drain completed readbacks into [`Self::last`]. Never blocks; the caller
    /// polls the device to fire the map callbacks.
    pub fn poll(&mut self) {
        let period = self.timestamp_period;
        for s in &mut self.slots {
            if s.state != SlotState::Submitted {
                continue;
            }
            let Some(rx) = s.rx.as_ref() else { continue };
            let Ok(res) = rx.try_recv() else { continue };
            s.rx = None;
            if res.is_ok() {
                if let Some(timing) = read_ticks(s).and_then(|t| compute(&t, s.group_mask, period))
                {
                    self.last = Some(timing);
                }
            }
            s.readback.unmap();
            s.state = SlotState::Free;
        }
    }
}

/// Copy the mapped query results out of the readback buffer. `None` when the
/// map is shorter than the resolve layout (never for our own buffers).
fn read_ticks(slot: &TimerSlot) -> Option<[u64; QUERY_COUNT as usize]> {
    let data = slot.readback.slice(..).get_mapped_range().ok()?;
    let mut ticks = [0u64; QUERY_COUNT as usize];
    for (i, tick) in ticks.iter_mut().enumerate() {
        let o = i * 8;
        *tick = u64::from_le_bytes(data[o..o + 8].try_into().ok()?);
    }
    Some(ticks)
}

/// Turn raw timestamp ticks into per-group milliseconds. Consecutive group
/// starts bound each group; the frame end bounds the last recorded group. A
/// group that did not run stays `None`, and the gap it left is folded into the
/// preceding group.
fn compute(
    ticks: &[u64; QUERY_COUNT as usize],
    group_mask: u8,
    period_ns: f32,
) -> Option<GpuTimings> {
    let ms = |t: u64| t as f64 * period_ns as f64 / 1e6;
    let first = ticks[QUERY_FRAME_START as usize];
    let last = ticks[QUERY_FRAME_END as usize];
    let total = last.checked_sub(first)?;
    if total == 0 || last == u64::MAX {
        return None;
    }

    let mut pass_ms = [None; GROUP_COUNT];
    let mut end = last;
    for g in (0..GROUP_COUNT).rev() {
        if group_mask & (1 << g) == 0 {
            continue;
        }
        let start = ticks[QUERY_GROUP_BASE as usize + g];
        if (first..=last).contains(&start) && (first..=last).contains(&end) {
            pass_ms[g] = end.checked_sub(start).map(ms);
        }
        end = start;
    }
    Some(GpuTimings {
        total_ms: ms(total),
        pass_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Ticks with a 1 ms period, so one tick is exactly one millisecond.
    const MS_PER_TICK: f32 = 1e6;

    fn ticks_from(groups: [u64; GROUP_COUNT]) -> [u64; QUERY_COUNT as usize] {
        let mut t = [0u64; QUERY_COUNT as usize];
        t[QUERY_FRAME_START as usize] = 0;
        for (g, v) in groups.iter().enumerate() {
            t[QUERY_GROUP_BASE as usize + g] = *v;
        }
        t
    }

    #[test]
    fn consecutive_group_starts_bound_each_pass() {
        let mut t = ticks_from([100, 300, 800, 1000, 3000]);
        t[QUERY_FRAME_END as usize] = 4000;
        let out = compute(&t, 0b11111, MS_PER_TICK).unwrap();
        assert_eq!(out.total_ms, 4000.0);
        assert_eq!(out.pass_ms[0], Some(200.0));
        assert_eq!(out.pass_ms[1], Some(500.0));
        assert_eq!(out.pass_ms[2], Some(200.0));
        assert_eq!(out.pass_ms[3], Some(2000.0));
        assert_eq!(out.pass_ms[4], Some(1000.0));
    }

    #[test]
    fn skipped_group_is_none_and_folds_into_previous() {
        // AO (group 2) did not run: Hi-Z spans to the mesh start.
        let mut t = ticks_from([100, 300, 0, 1000, 3000]);
        t[QUERY_FRAME_END as usize] = 4000;
        let out = compute(&t, 0b11011, MS_PER_TICK).unwrap();
        assert_eq!(out.pass_ms[1], Some(700.0));
        assert_eq!(out.pass_ms[2], None);
        assert_eq!(out.pass_ms[3], Some(2000.0));
    }

    #[test]
    fn frame_total_scales_with_timestamp_period() {
        let mut t = ticks_from([0; GROUP_COUNT]);
        t[QUERY_FRAME_START as usize] = 10;
        t[QUERY_FRAME_END as usize] = 30;
        // 20 ticks at 0.5 ms/tick = 10 ms.
        let out = compute(&t, 0, 0.5e6).unwrap();
        assert_eq!(out.total_ms, 10.0);
        assert_eq!(out.pass_ms, [None; GROUP_COUNT]);
    }

    #[test]
    fn reversed_timestamp_does_not_wrap_to_a_huge_duration() {
        let mut t = ticks_from([40, 30, 0, 0, 0]);
        t[QUERY_FRAME_START as usize] = 20;
        t[QUERY_FRAME_END as usize] = 10;
        assert!(compute(&t, 0, MS_PER_TICK).is_none());

        t[QUERY_FRAME_END as usize] = 50;
        let result = compute(&t, 0b11, MS_PER_TICK).unwrap();
        assert_eq!(result.total_ms, 30.0);
        assert_eq!(result.pass_ms[..2], [None, Some(20.0)]);
    }
}
