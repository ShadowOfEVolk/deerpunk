//! Zero-copy views over skinned draws and scene slots.

use crate::gpu_scene::{GpuScene, SceneEntry, SceneSlot};
use crate::snapshot::{RenderSnapshot, SceneGeometry, SkinnedMeshDraw};

pub struct SkinnedDrawListView<'a> {
    geo: Option<&'a SceneGeometry>,
    owned: &'a [SkinnedMeshDraw],
    indices: &'a [u32],
}

impl<'a> SkinnedDrawListView<'a> {
    pub fn new(snap: &'a RenderSnapshot, geo: Option<&'a SceneGeometry>) -> Self {
        if let Some(geo) = geo {
            if !snap.skinned_geometry_indices.is_empty() {
                return Self {
                    geo: Some(geo),
                    owned: &[],
                    indices: &snap.skinned_geometry_indices,
                };
            }
        }
        Self {
            geo: None,
            owned: &snap.skinned_mesh_draws,
            indices: &[],
        }
    }

    pub fn len(&self) -> usize {
        if self.geo.is_some() {
            self.indices.len()
        } else {
            self.owned.len()
        }
    }

    pub fn get(&self, i: usize) -> &SkinnedMeshDraw {
        if let Some(geo) = self.geo {
            let idx = self.indices[i] as usize;
            return &geo.skinned_mesh_draws[idx];
        }
        &self.owned[i]
    }
}

/// Skinned draws of one snapshot (geometry indices when the encode side has
/// geometry, owned vecs otherwise).
pub fn skinned_draw_count(snap: &RenderSnapshot, geo: Option<&SceneGeometry>) -> u32 {
    SkinnedDrawListView::new(snap, geo).len() as u32
}

/// Static scene slots of one camera: `visible_slots` resolved against
/// [`GpuScene`]. A slot removed between snapshot build and encode yields no
/// entry instead of panicking.
pub struct SceneSlotView<'a> {
    scene: &'a GpuScene,
    slots: &'a [SceneSlot],
}

impl<'a> SceneSlotView<'a> {
    pub fn new(scene: &'a GpuScene, slots: &'a [SceneSlot]) -> Self {
        Self { scene, slots }
    }

    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// Slot id at `i`, or `None` when out of range or no longer live.
    pub fn live_slot(&self, i: usize) -> Option<SceneSlot> {
        let slot = *self.slots.get(i)?;
        self.scene.is_live(slot).then_some(slot)
    }

    /// Mirror of the slot at `i`, or `None` when out of range or no longer live.
    pub fn entry(&self, i: usize) -> Option<&'a SceneEntry> {
        let slot = self.live_slot(i)?;
        Some(self.scene.entry(slot))
    }
}
