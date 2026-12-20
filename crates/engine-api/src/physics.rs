use crate::Resolver;
use std::ffi::c_void;

/// Max entity ids per `*_excluding` call. Enforced by the safe wrappers and
/// the host binds (trust boundary).
pub const MAX_EXCLUDED: usize = 4096;

fn resolve(r: Resolver, name: &str) -> *const () {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        panic!("[engine-api] unresolved method: {}", name);
    }
    ptr
}

/// Must match `deerpunk_engine_common::physics::ColliderPart` layout.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ColliderPart {
    pub shape: u32,
    pub local_pos: [f32; 3],
    /// Unit quaternion xyzw.
    pub local_rot: [f32; 4],
}

impl ColliderPart {
    pub fn identity(shape: u32) -> Self {
        Self {
            shape,
            local_pos: [0.0; 3],
            local_rot: [0.0, 0.0, 0.0, 1.0],
        }
    }

    pub fn with_pos(shape: u32, local_pos: [f32; 3]) -> Self {
        Self {
            shape,
            local_pos,
            local_rot: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Out-param for [`PhysicsApiResolved::cast_capsule`]. Must match host trampoline.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct CapsuleCastHit {
    pub hit: u32,
    pub start_solid: u32,
    pub toi: f32,
    pub normal: [f32; 3],
    pub point: [f32; 3],
    pub entity: u64,
}

type CreateShapeFn = extern "C" fn(*mut u8, *const u8, usize) -> u32;
type DestroyShapeFn = extern "C" fn(*mut u8, u32) -> i32;
type CreatePartsFn = extern "C" fn(*mut u8, *const ColliderPart, usize) -> u32;
type DestroyPartsFn = extern "C" fn(*mut u8, u32) -> i32;
type CastCapsuleFn =
    extern "C" fn(*mut u8, *const f32, f32, f32, *const f32, f32, u64, *mut CapsuleCastHit) -> i32;

type CastCapsuleMaskedFn = extern "C" fn(
    *mut u8,
    *const f32,
    f32,
    f32,
    *const f32,
    f32,
    u64,
    u32,
    *mut CapsuleCastHit,
) -> i32;

type TraceLineFn =
    extern "C" fn(*mut u8, f32, f32, f32, f32, f32, f32, u64, *mut PhysicsTraceResult) -> i32;

type CastCapsuleExcludingFn = extern "C" fn(
    *mut u8,
    *const f32,
    f32,
    f32,
    *const f32,
    f32,
    *const u64,
    usize,
    *mut CapsuleCastHit,
) -> i32;

type TraceLineExcludingFn = extern "C" fn(
    *mut u8,
    f32,
    f32,
    f32,
    f32,
    f32,
    f32,
    *const u64,
    usize,
    *mut PhysicsTraceResult,
) -> i32;

type SetBodyLinvelFn = extern "C" fn(*mut u8, u64, f32, f32, f32) -> i32;

/// Must match `deerpunk_engine_common::physics::PhysContactPair` layout.
///
/// One aggregated contact pair for a body that opted in via
/// [`PhysicsApiResolved::set_contact_events`]: unordered entity pair
/// (`entity_a <= entity_b`) deduplicated over the tick, plus the peak contact
/// force magnitude (solver scale, debug signal only). Entity `0` = world body.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysContactPair {
    pub entity_a: u64,
    pub entity_b: u64,
    pub force: f32,
}

type SetContactEventsFn = extern "C" fn(*mut u8, u64, u32) -> i32;
type PopContactsFn = extern "C" fn(*mut u8, *mut c_void, usize) -> i32;

/// Rapier segment trace (`v1:physics:trace_line`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct PhysicsTraceResult {
    pub hit: u32,
    pub entity: u64,
    pub fraction: f32,
    pub point: [f32; 3],
    pub normal: [f32; 3],
}

impl Default for PhysicsTraceResult {
    fn default() -> Self {
        Self {
            hit: 0,
            entity: 0,
            fraction: 1.0,
            point: [0.0; 3],
            normal: [0.0, 0.0, 1.0],
        }
    }
}

pub struct PhysicsApiResolved {
    ctx: *mut u8,
    create_shape_fn: CreateShapeFn,
    destroy_shape_fn: DestroyShapeFn,
    create_parts_fn: CreatePartsFn,
    destroy_parts_fn: DestroyPartsFn,
    cast_capsule_fn: CastCapsuleFn,
    cast_capsule_masked_fn: CastCapsuleMaskedFn,
    trace_line_fn: TraceLineFn,
    set_body_linvel_fn: SetBodyLinvelFn,
    /// Server contact-force events. Optional: absent on clients and on hosts
    /// built before the binds existed — the methods then degrade to no-op.
    set_contact_events_fn: Option<SetContactEventsFn>,
    pop_contacts_fn: Option<PopContactsFn>,
    /// Server-only multi-exclusion variants. Optional: absent on client scope
    /// and on hosts built before the binds existed — degrade to `None`.
    cast_capsule_excluding_fn: Option<CastCapsuleExcludingFn>,
    trace_line_excluding_fn: Option<TraceLineExcludingFn>,
}

unsafe impl Send for PhysicsApiResolved {}
unsafe impl Sync for PhysicsApiResolved {}

impl PhysicsApiResolved {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            create_shape_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:physics:create_shape"))
            },
            destroy_shape_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:physics:destroy_shape"))
            },
            create_parts_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:physics:create_parts"))
            },
            destroy_parts_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:physics:destroy_parts"))
            },
            cast_capsule_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:physics:cast_capsule"))
            },
            cast_capsule_masked_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:physics:cast_capsule_masked"))
            },
            trace_line_fn: unsafe { crate::fn_from_erased(resolve(r, "v1:physics:trace_line")) },
            set_body_linvel_fn: unsafe {
                crate::fn_from_erased(resolve(r, "v1:physics:set_body_linvel"))
            },
            set_contact_events_fn: crate::resolve_fn_opt(r, "v1:physics:set_contact_events")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            pop_contacts_fn: crate::resolve_fn_opt(r, "v1:physics:pop_contacts")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            cast_capsule_excluding_fn: crate::resolve_fn_opt(
                r,
                "v1:physics:cast_capsule_excluding",
            )
            .map(|p| unsafe { crate::fn_from_erased(p) }),
            trace_line_excluding_fn: crate::resolve_fn_opt(r, "v1:physics:trace_line_excluding")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
        }
    }

    /// Register shape ABI blob → arena handle (`0` = fail).
    pub fn create_shape(&self, abi: &[u8]) -> u32 {
        (self.create_shape_fn)(self.ctx, abi.as_ptr(), abi.len())
    }

    pub fn destroy_shape(&self, handle: u32) {
        let _ = (self.destroy_shape_fn)(self.ctx, handle);
    }

    /// Register compound parts list → parts handle (`0` = fail).
    pub fn create_parts(&self, parts: &[ColliderPart]) -> u32 {
        (self.create_parts_fn)(self.ctx, parts.as_ptr(), parts.len())
    }

    pub fn destroy_parts(&self, handle: u32) {
        let _ = (self.destroy_parts_fn)(self.ctx, handle);
    }

    /// Swept centered capsule. `dir` need not be unit; distance capped by `max_dist`.
    /// `exclude_entity` = 0 to exclude none.
    pub fn cast_capsule(
        &self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: u64,
    ) -> Option<CapsuleCastHit> {
        let mut out = CapsuleCastHit::default();
        let rc = (self.cast_capsule_fn)(
            self.ctx,
            center.as_ptr(),
            half_height,
            radius,
            dir.as_ptr(),
            max_dist,
            exclude_entity,
            &mut out,
        );
        if rc < 0 {
            return None;
        }
        if out.hit != 0 {
            Some(out)
        } else {
            None
        }
    }

    /// As [`Self::cast_capsule`], restricted to categories matching `mask`.
    pub fn cast_capsule_masked(
        &self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
        exclude_entity: u64,
        mask: u32,
    ) -> Option<CapsuleCastHit> {
        let mut out = CapsuleCastHit::default();
        let rc = (self.cast_capsule_masked_fn)(
            self.ctx,
            center.as_ptr(),
            half_height,
            radius,
            dir.as_ptr(),
            max_dist,
            exclude_entity,
            mask,
            &mut out,
        );
        (rc >= 0 && out.hit != 0).then_some(out)
    }

    /// Segment trace vs Rapier colliders (`exclude_entity` = 0 for none).
    pub fn trace_line(
        &self,
        origin: [f32; 3],
        end: [f32; 3],
        exclude_entity: u64,
    ) -> Option<PhysicsTraceResult> {
        let mut out = PhysicsTraceResult::default();
        let hit = (self.trace_line_fn)(
            self.ctx,
            origin[0],
            origin[1],
            origin[2],
            end[0],
            end[1],
            end[2],
            exclude_entity,
            &mut out,
        );
        if hit != 0 {
            Some(out)
        } else {
            None
        }
    }

    /// Swept centered capsule skipping every entity in `excluded`. Server-only:
    /// returns `None` on hosts without the excluding binds. `None` too when
    /// the list exceeds [`MAX_EXCLUDED`].
    pub fn cast_capsule_excluding(
        &self,
        center: [f32; 3],
        half_height: f32,
        radius: f32,
        dir: [f32; 3],
        max_dist: f32,
        excluded: &[u64],
    ) -> Option<CapsuleCastHit> {
        let f = self.cast_capsule_excluding_fn?;
        if excluded.len() > MAX_EXCLUDED {
            return None;
        }
        let mut out = CapsuleCastHit::default();
        let rc = (f)(
            self.ctx,
            center.as_ptr(),
            half_height,
            radius,
            dir.as_ptr(),
            max_dist,
            excluded.as_ptr(),
            excluded.len(),
            &mut out,
        );
        if rc < 0 {
            return None;
        }
        (out.hit != 0).then_some(out)
    }

    /// Segment trace skipping every entity in `excluded`. Server-only: returns
    /// `None` on hosts without the excluding binds. `None` too when the list
    /// exceeds [`MAX_EXCLUDED`] or nothing was hit.
    pub fn trace_line_excluding(
        &self,
        origin: [f32; 3],
        end: [f32; 3],
        excluded: &[u64],
    ) -> Option<PhysicsTraceResult> {
        let f = self.trace_line_excluding_fn?;
        if excluded.len() > MAX_EXCLUDED {
            return None;
        }
        let mut out = PhysicsTraceResult::default();
        let hit = (f)(
            self.ctx,
            origin[0],
            origin[1],
            origin[2],
            end[0],
            end[1],
            end[2],
            excluded.as_ptr(),
            excluded.len(),
            &mut out,
        );
        (hit != 0).then_some(out)
    }

    /// Set linear velocity for a dynamic Rapier body bound to `entity` (`0` = ok, `-1` = miss).
    pub fn set_body_linvel(&self, entity: u64, linvel: [f32; 3]) -> bool {
        (self.set_body_linvel_fn)(self.ctx, entity, linvel[0], linvel[1], linvel[2]) >= 0
    }

    /// Opt `entity`'s colliders into (`enabled`) or out of contact-force event
    /// reporting. The request persists across body rebuilds and may be made
    /// before the body exists. Returns `false` when the host has no server
    /// contact-event backend (client, or an older host).
    pub fn set_contact_events(&self, entity: u64, enabled: bool) -> bool {
        match self.set_contact_events_fn {
            Some(f) => f(self.ctx, entity, u32::from(enabled)) >= 0,
            None => false,
        }
    }

    /// Drain contact pairs aggregated since the last call into `out`, returning
    /// the number written (≤ `out.len()`). Call in a loop until it returns 0 to
    /// take a whole tick's pairs. Returns 0 when the host has no contact-event
    /// backend.
    pub fn pop_contacts(&self, out: &mut [PhysContactPair]) -> usize {
        match self.pop_contacts_fn {
            Some(f) => {
                let n = f(self.ctx, out.as_mut_ptr() as *mut c_void, out.len());
                if n > 0 {
                    n as usize
                } else {
                    0
                }
            }
            None => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    extern "C" fn noop() {}

    // Record calls separately for each parallel test.
    std::thread_local! {
        static LAST_EXCLUDED: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    extern "C" fn fake_cast_capsule_excluding(
        _ctx: *mut u8,
        _center: *const f32,
        _half_height: f32,
        _radius: f32,
        _dir: *const f32,
        _max_dist: f32,
        excluded: *const u64,
        excluded_len: usize,
        out: *mut CapsuleCastHit,
    ) -> i32 {
        unsafe {
            std::ptr::write(out, CapsuleCastHit::default());
            out.as_mut().unwrap().hit = 1;
        }
        let excluded = unsafe { std::slice::from_raw_parts(excluded, excluded_len) };
        LAST_EXCLUDED.set(excluded.to_vec());
        1
    }

    extern "C" fn fake_trace_line_excluding(
        _ctx: *mut u8,
        _ox: f32,
        _oy: f32,
        _oz: f32,
        _ex: f32,
        _ey: f32,
        _ez: f32,
        excluded: *const u64,
        excluded_len: usize,
        out: *mut PhysicsTraceResult,
    ) -> i32 {
        let excluded = unsafe { std::slice::from_raw_parts(excluded, excluded_len) };
        LAST_EXCLUDED.set(excluded.to_vec());
        // SAFETY: the wrapper passes a live, writable result for the call.
        unsafe { (*out).hit = 1 };
        1
    }

    /// Resolver missing one of the two names: the wrapper must degrade to
    /// `None` instead of panicking (client scope, older hosts).
    extern "C" fn resolve_missing(name: *const u8, len: usize) -> *const () {
        let name = unsafe { std::slice::from_raw_parts(name, len) };
        if name == b"v1:physics:cast_capsule_excluding"
            || name == b"v1:physics:trace_line_excluding"
        {
            std::ptr::null()
        } else {
            noop as *const ()
        }
    }

    extern "C" fn resolve_fake(name: *const u8, len: usize) -> *const () {
        let name = unsafe { std::slice::from_raw_parts(name, len) };
        if name == b"v1:physics:cast_capsule_excluding" {
            fake_cast_capsule_excluding as *const ()
        } else if name == b"v1:physics:trace_line_excluding" {
            fake_trace_line_excluding as *const ()
        } else {
            noop as *const ()
        }
    }

    fn api(r: Resolver) -> PhysicsApiResolved {
        PhysicsApiResolved::new(std::ptr::null_mut(), r)
    }

    #[test]
    fn oversize_exclusion_list_is_rejected_without_crossing_the_boundary() {
        let api = api(resolve_fake);
        let big = vec![7u64; MAX_EXCLUDED + 1];
        assert!(api
            .cast_capsule_excluding([0.0; 3], 0.5, 0.25, [0.0, 0.0, -1.0], 10.0, &big)
            .is_none());
        assert!(api
            .trace_line_excluding([0.0; 3], [1.0, 0.0, 0.0], &big)
            .is_none());
        assert!(LAST_EXCLUDED.take().is_empty());
    }

    #[test]
    fn exclusion_list_is_passed_through_and_empty_list_is_allowed() {
        let api = api(resolve_fake);
        let excluded = [11u64, 42];
        let hit = api
            .cast_capsule_excluding([0.0; 3], 0.5, 0.25, [0.0, 0.0, -1.0], 10.0, &excluded)
            .unwrap();
        assert_eq!(hit.hit, 1);
        assert_eq!(LAST_EXCLUDED.take(), excluded);
        let traced = api
            .trace_line_excluding([0.0; 3], [1.0, 0.0, 0.0], &[])
            .unwrap();
        assert_eq!(traced.hit, 1);
        assert!(LAST_EXCLUDED.take().is_empty());
    }

    #[test]
    fn missing_host_binds_degrade_to_none() {
        let api = api(resolve_missing);
        assert!(api
            .cast_capsule_excluding([0.0; 3], 0.5, 0.25, [0.0, 0.0, -1.0], 10.0, &[1])
            .is_none());
        assert!(api
            .trace_line_excluding([0.0; 3], [1.0, 0.0, 0.0], &[1])
            .is_none());
    }
}
