/// Out-param for `v1:physics:cast_capsule`. Must match engine-api layout.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CapsuleCastHitOut {
    pub hit: u32,
    pub start_solid: u32,
    pub toi: f32,
    pub normal: [f32; 3],
    pub point: [f32; 3],
    pub entity: u64,
}

impl CapsuleCastHitOut {
    /// # Safety
    /// Non-null `center` and `dir` must each point to three readable floats.
    pub(crate) unsafe fn cast(
        &mut self,
        physics: &mut dyn deerpunk_engine_common::physics::PhysicsBackend,
        center: *const f32,
        half_height: f32,
        radius: f32,
        dir: *const f32,
        max_dist: f32,
        exclude_entity: u64,
        mask: u32,
    ) -> i32 {
        if center.is_null() || dir.is_null() {
            return -1;
        }
        // SAFETY: the caller supplies both vectors for the duration of the bind.
        let (center, dir) = unsafe { (*center.cast::<[f32; 3]>(), *dir.cast::<[f32; 3]>()) };
        let Some(hit) = physics.cast_capsule_masked(
            center, half_height, radius, dir, max_dist, exclude_entity, mask,
        ) else {
            *self = Self::default();
            return 0;
        };
        *self = Self {
            hit: 1,
            start_solid: u32::from(hit.start_solid),
            toi: hit.toi,
            normal: hit.normal,
            point: hit.point,
            entity: hit.entity,
        };
        1
    }
}
