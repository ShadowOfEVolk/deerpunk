//! Frame ring: the one place that decides how many instances every per-frame
//! GPU resource has and which one the frame being encoded uses.
//!
//! Under the pipelined submit two frames are in flight: the CPU encodes
//! frame N+1 while the GPU still executes frame N. A resource written through
//! `Queue::write_buffer` (frame uniforms, cull params, sort positions) could
//! not be shared between them without losing all overlap — such a write is
//! ordered after the frame that still reads its target — and a resource
//! written by a pass (depth, the HiZ pyramid, the command arenas) would make
//! the next frame's first pass wait for the previous frame's last read. So
//! each of them exists once per slot ([`FRAME_RING_SLOTS`]) and is indexed
//! by [`crate::renderer::Renderer::frame_ring`].
//!
//! Build the per-slot instances with [`per_slot`], never with
//! `[0; N].map(|slot| …)`: every element of that array is zero, so every slot
//! would get the first instance.

/// Instances of each per-frame resource: the frame being encoded and the one
/// still in flight.
pub(crate) const FRAME_RING_SLOTS: usize = 2;

/// `[make(0), make(1), …]`: one resource per ring slot.
pub(crate) fn per_slot<T>(mut make: impl FnMut(usize) -> T) -> [T; FRAME_RING_SLOTS] {
    std::array::from_fn(|slot| make(slot))
}
