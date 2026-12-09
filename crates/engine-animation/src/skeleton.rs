//! Owned handle over a deserialized `ozz::animation::Skeleton`.

use std::ptr::NonNull;

use crate::error::AnimationError;
use crate::ffi::{self, SOA_ELEMENT_F32};
use crate::pose::Pose;

/// A skeleton: joint hierarchy, names and rest pose, loaded from the
/// `.ozz` skeleton archive produced by the offline ozz tools.
pub struct Skeleton {
    handle: NonNull<ffi::OzcSkeleton>,
    num_joints: usize,
    num_soa_joints: usize,
    /// Caller-order joint `i` lives at ozz position `caller_to_ozz[i]`.
    /// ozz stores joints in its own depth-first traversal order, while
    /// [`Skeleton::build`] accepts any topological parent order — the two
    /// differ whenever the caller's array is not already a DFS preorder
    /// (each node followed by its whole subtree before the next sibling).
    /// Identity for `from_bytes` archives: the archive order *is* the ozz
    /// order, so externally authored content is unaffected.
    caller_to_ozz: Vec<u32>,
}

/// Depth-first preorder of the joint tree described by `parents` (roots in
/// ascending caller order, children in ascending caller order): position k
/// of the preorder holds caller joint `order[k]`.
fn dfs_preorder(parents: &[i16]) -> Vec<u32> {
    let mut children: Vec<Vec<usize>> = vec![Vec::new(); parents.len()];
    for (i, &parent) in parents.iter().enumerate() {
        if parent >= 0 {
            children[parent as usize].push(i);
        }
    }
    let mut order = Vec::with_capacity(parents.len());
    // Recursion depth = tree depth; ozz caps joints at 256, so a stack
    // overflow is not reachable even for a fully linear skeleton.
    fn visit(root: usize, children: &[Vec<usize>], order: &mut Vec<u32>) {
        order.push(root as u32);
        for &child in &children[root] {
            visit(child, children, order);
        }
    }
    for (i, &parent) in parents.iter().enumerate() {
        if parent < 0 {
            visit(i, &children, &mut order);
        }
    }
    order
}

// The C++ skeleton is immutable through this API and touched only through
// shared references.
unsafe impl Send for Skeleton {}
unsafe impl Sync for Skeleton {}

impl Skeleton {
    /// Deserializes a skeleton from an in-memory `.ozz` archive.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, AnimationError> {
        let handle = ffi::skeleton_load(bytes)?;
        let num_joints = ffi::skeleton_num_joints(handle);
        Ok(Self {
            num_joints,
            num_soa_joints: ffi::skeleton_num_soa_joints(handle),
            // The archive stores ozz's own joint order; callers index it as-is.
            caller_to_ozz: (0..num_joints as u32).collect(),
            handle,
        })
    }

    /// Builds a skeleton at runtime from raw joint data instead of an `.ozz`
    /// archive: `parents` are parent indices in the caller's joint order (-1
    /// for a root; a parent index is always smaller than its child's — any
    /// topological order, not necessarily a DFS preorder — which is
    /// validated), `rest_soa` is the same SoA layout [`Skeleton::rest_pose`]
    /// reads (`ceil(joints / 4)` elements of 40 f32), `names` optionally
    /// names every joint. The caller's joint indices are preserved exactly
    /// ([`Skeleton::caller_to_ozz`] bridges to ozz's internal DFS order);
    /// joints past `num_joints` in the last SoA group get an identity rest
    /// pose (ozz semantics).
    pub fn build(
        parents: &[i16],
        rest_soa: &[f32],
        names: Option<&[&str]>,
    ) -> Result<Self, AnimationError> {
        let handle = match names {
            None => ffi::skeleton_build(parents, rest_soa, None)?,
            Some(names) => {
                if names.len() != parents.len() {
                    return Err(AnimationError::InvalidArgument);
                }
                // C strings for the FFI call; interior NUL bytes cannot cross
                // as C strings, so they are rejected up front.
                let owned: Vec<std::ffi::CString> = names
                    .iter()
                    .map(|name| {
                        std::ffi::CString::new(*name).map_err(|_| AnimationError::InvalidArgument)
                    })
                    .collect::<Result<_, _>>()?;
                let ptrs: Vec<*const std::ffi::c_char> =
                    owned.iter().map(|name| name.as_ptr()).collect();
                ffi::skeleton_build(parents, rest_soa, Some(&ptrs))?
            }
        };
        Ok(Self {
            num_joints: ffi::skeleton_num_joints(handle),
            num_soa_joints: ffi::skeleton_num_soa_joints(handle),
            caller_to_ozz: {
                let order = dfs_preorder(parents);
                let mut caller_to_ozz = vec![0u32; order.len()];
                for (ozz, &caller) in order.iter().enumerate() {
                    caller_to_ozz[caller as usize] = ozz as u32;
                }
                caller_to_ozz
            },
            handle,
        })
    }

    /// Caller joint index → ozz joint position: caller-order joint `i` lives
    /// at ozz position `caller_to_ozz()[i]`. Every caller-order payload —
    /// clip track indices, inverse-bind palettes, mesh `JOINTS_0`, additive
    /// override bones — must go through this remap when it meets ozz-ordered
    /// pose data. Identity for archive-loaded skeletons.
    pub fn caller_to_ozz(&self) -> &[u32] {
        &self.caller_to_ozz
    }

    pub(crate) fn handle(&self) -> NonNull<ffi::OzcSkeleton> {
        self.handle
    }

    pub fn num_joints(&self) -> usize {
        self.num_joints
    }

    /// Joints rounded up to SoA groups of 4.
    pub fn num_soa_joints(&self) -> usize {
        self.num_soa_joints
    }

    /// Parent index per joint (`-1` for the root). Joints are stored in
    /// depth-first order, so a parent index is always smaller than the child
    /// index.
    pub fn joint_parents(&self) -> Vec<i16> {
        let mut parents = vec![0i16; self.num_joints];
        ffi::skeleton_joint_parents(self.handle, &mut parents);
        parents
    }

    /// Name of a joint, or `None` when `index` is out of range.
    pub fn joint_name(&self, index: usize) -> Option<&str> {
        ffi::skeleton_joint_name(self.handle, index)
    }

    /// All joint names in joint order.
    pub fn joint_names(&self) -> Vec<&str> {
        (0..self.num_joints)
            .map(|i| self.joint_name(i).unwrap_or(""))
            .collect()
    }

    /// The rest pose as an SoA [`Pose`] (one allocation, typically done once
    /// at load time).
    pub fn rest_pose(&self) -> Result<Pose, AnimationError> {
        let mut pose = Pose::new(self.num_soa_joints)?;
        ffi::skeleton_rest_pose_soa(
            self.handle,
            &mut pose.as_mut_f32()[..self.num_soa_joints * SOA_ELEMENT_F32],
        );
        Ok(pose)
    }
}

impl Drop for Skeleton {
    fn drop(&mut self) {
        // SAFETY: handle is owned, dropped exactly once, and never used again.
        unsafe { ffi::skeleton_destroy(self.handle) };
    }
}

impl std::fmt::Debug for Skeleton {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Skeleton")
            .field("num_joints", &self.num_joints)
            .finish_non_exhaustive()
    }
}
