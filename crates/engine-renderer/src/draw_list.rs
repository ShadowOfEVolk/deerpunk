//! Zero-copy views over skinned draws.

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
