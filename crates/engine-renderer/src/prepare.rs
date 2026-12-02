//! Systems that append scene slots / skinned draws after extract, before
//! camera snapshots.
//!
//! [`PrepareDrawList::push_mesh`] adds a transient scene slot (rebuilt every
//! frame, exactly one index range); `batchable` slots join their shader's batch
//! in the mesh pass. Skinned draws stay on the per-frame geometry list.

use crate::gpu_scene::{GpuScene, SceneRecord, SceneSlot};
use crate::snapshot::{RenderScene, SceneGeometry, SkinnedMeshDraw};

/// Mutable scene access for one prepare pass.
pub struct PrepareDrawList<'a> {
    scene: &'a mut GpuScene,
    geometry: &'a mut SceneGeometry,
    added: bool,
}

impl<'a> PrepareDrawList<'a> {
    /// Add a transient static slot for this frame. `None` for an invalid mesh handle.
    pub fn push_mesh(&mut self, rec: SceneRecord<'_>) -> Option<SceneSlot> {
        let slot = self.scene.push_transient(rec);
        self.added |= slot.is_some();
        slot
    }

    pub fn push_skinned(&mut self, draw: SkinnedMeshDraw) {
        self.geometry.skinned_mesh_draws.push(draw);
        self.added = true;
    }
}

/// Run registered prepare systems, then refresh the cull serial if anything
/// was added. The caller owns the scene frame: `GpuScene::begin_frame` runs
/// once at frame start (before extract), never here — systems push this
/// frame's transient slots and they must survive into the snapshots.
pub fn run_prepare_systems(
    scene: &mut RenderScene,
    gpu_scene: &mut GpuScene,
    systems: &mut [Box<dyn for<'a> FnMut(&mut PrepareDrawList<'a>) + Send>],
) {
    if systems.is_empty() {
        return;
    }
    let added = {
        let mut draws = PrepareDrawList {
            scene: gpu_scene,
            geometry: &mut scene.geometry,
            added: false,
        };
        for system in systems.iter_mut() {
            system(&mut draws);
        }
        draws.added
    };
    if added {
        scene.geometry.refresh_cull_serial();
    }
}
