//! ABI-stable physics shape / collider descriptors (Flecs POD + arena handles).
//!
//! Geometry lives in a [`PhysicsBackend`] arena; [`Collider`] only stores a
//! [`PartsHandle`] (list of shape handles + local transforms). Compound-of-boxes
//! is simply several `box` parts — no special kind.

/// Wire / arena blob version.
pub const SHAPE_ABI_VERSION: u32 = 1;

pub const SHAPE_KIND_BOX: u32 = 1;
pub const SHAPE_KIND_BALL: u32 = 2;
pub const SHAPE_KIND_CONVEX: u32 = 3;
pub const SHAPE_KIND_HALFSPACE: u32 = 4;
pub const SHAPE_KIND_TRIMESH: u32 = 5;
/// Voxel volume: a chunk-sized cube of unit solid/empty cells, queried by DDA
/// (no Rapier colliders). See `encode_shape_voxel_volume`.
pub const SHAPE_KIND_VOXEL_VOLUME: u32 = 6;
pub const SHAPE_KIND_CYLINDER: u32 = 7;
pub const SHAPE_KIND_CAPSULE: u32 = 8;
/// Side length of a voxel volume (cells per axis).
pub const VOXEL_VOLUME_SIZE: usize = 16;
/// Bytes in the solid bitset of a voxel volume (`VOXEL_VOLUME_SIZE`³ / 8).
pub const VOXEL_VOLUME_BITSET_BYTES: usize =
    (VOXEL_VOLUME_SIZE * VOXEL_VOLUME_SIZE * VOXEL_VOLUME_SIZE) / 8;

pub const COLLIDER_FLAG_SENSOR: u32 = 1 << 0;

pub const BODY_TYPE_STATIC: u32 = 0;
pub const BODY_TYPE_DYNAMIC: u32 = 1;
pub const BODY_TYPE_KINEMATIC: u32 = 2;

/// Handle into the physics shape arena. `0` = invalid.
pub type ShapeHandle = u32;
pub const SHAPE_HANDLE_INVALID: ShapeHandle = 0;

/// Handle into the parts-list arena (`ColliderPart` slice). `0` = invalid.
pub type PartsHandle = u32;
pub const PARTS_HANDLE_INVALID: PartsHandle = 0;

/// One shape instance on a body (local transform relative to entity).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct ColliderPart {
    pub shape: ShapeHandle,
    pub local_pos: [f32; 3],
    /// Unit quaternion xyzw.
    pub local_rot: [f32; 4],
}

impl ColliderPart {
    pub fn identity(shape: ShapeHandle) -> Self {
        Self {
            shape,
            local_pos: [0.0; 3],
            local_rot: [0.0, 0.0, 0.0, 1.0],
        }
    }

    pub fn with_pos(shape: ShapeHandle, local_pos: [f32; 3]) -> Self {
        Self {
            shape,
            local_pos,
            local_rot: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Flecs component: rigid body params + parts handle (POD, no heap).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Collider {
    pub body_type: u32,
    pub category_bits: u32,
    pub mask_bits: u32,
    pub friction: f32,
    pub restitution: f32,
    pub density: f32,
    pub flags: u32,
    pub parts: PartsHandle,
}

impl Default for Collider {
    fn default() -> Self {
        Self {
            body_type: BODY_TYPE_STATIC,
            category_bits: 0,
            mask_bits: 0xFFFF,
            friction: 0.5,
            restitution: 0.0,
            density: 0.0,
            flags: 0,
            parts: PARTS_HANDLE_INVALID,
        }
    }
}

impl Collider {
    pub fn static_parts(parts: PartsHandle, category_bits: u32, mask_bits: u32) -> Self {
        Self {
            body_type: BODY_TYPE_STATIC,
            category_bits,
            mask_bits,
            friction: 0.5,
            restitution: 0.0,
            density: 0.0,
            flags: 0,
            parts,
        }
    }

    pub fn is_sensor(&self) -> bool {
        self.flags & COLLIDER_FLAG_SENSOR != 0
    }
}

/// One aggregated contact pair reported by `v1:physics:pop_contacts` for a body
/// that opted in via `v1:physics:set_contact_events`.
///
/// The entity pair is unordered (`entity_a <= entity_b`) and deduplicated over
/// the tick's substeps and collider parts; `force` is the peak
/// `total_force_magnitude` seen for the pair. Rapier reports forces in solver
/// (normalized) scale, so `force` is a debug signal — gameplay thresholds
/// belong in the game layer. Entity `0` = world / tile body.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PhysContactPair {
    pub entity_a: u64,
    pub entity_b: u64,
    pub force: f32,
}

/// Encode a box shape ABI blob (`half_extents` = full half-size XYZ).
pub fn encode_shape_box(half_extents: [f32; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * 5);
    out.extend_from_slice(&SHAPE_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&SHAPE_KIND_BOX.to_le_bytes());
    for v in half_extents {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encode a ball shape ABI blob.
pub fn encode_shape_ball(radius: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * 3);
    out.extend_from_slice(&SHAPE_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&SHAPE_KIND_BALL.to_le_bytes());
    out.extend_from_slice(&radius.to_le_bytes());
    out
}

/// Encode a Z-up cylinder ABI blob. `half_height` is the half extent along the
/// engine's +Z axis; the backend bakes the Y→Z quarter-turn (rapier cylinders
/// are Y-aligned) into the built shape, so authored cylinders need no part-local
/// rotation.
pub fn encode_shape_cylinder(radius: f32, half_height: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(&SHAPE_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&SHAPE_KIND_CYLINDER.to_le_bytes());
    out.extend_from_slice(&radius.to_le_bytes());
    out.extend_from_slice(&half_height.to_le_bytes());
    out
}

/// Encode a Z-up capsule ABI blob. The straight segment runs from
/// `-half_height` to `+half_height` along local Z; each hemispherical end adds
/// `radius` to the total length.
pub fn encode_shape_capsule(radius: f32, half_height: f32) -> Vec<u8> {
    let mut out = Vec::with_capacity(16);
    out.extend_from_slice(&SHAPE_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&SHAPE_KIND_CAPSULE.to_le_bytes());
    out.extend_from_slice(&radius.to_le_bytes());
    out.extend_from_slice(&half_height.to_le_bytes());
    out
}

/// Encode a half-space (`outward_normal` unit-ish; solid is the side opposite the normal).
pub fn encode_shape_halfspace(outward_normal: [f32; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 * 5);
    out.extend_from_slice(&SHAPE_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&SHAPE_KIND_HALFSPACE.to_le_bytes());
    for v in outward_normal {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encode a triangle mesh ABI blob (chunk-local or shape-local space).
///
/// `indices` are triangle corner indices into `vertices` (length must be a multiple of 3).
pub fn encode_shape_trimesh(vertices: &[[f32; 3]], indices: &[u32]) -> Vec<u8> {
    let tri_count = indices.len() / 3;
    let mut out = Vec::with_capacity(16 + vertices.len() * 12 + indices.len() * 4);
    out.extend_from_slice(&SHAPE_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&SHAPE_KIND_TRIMESH.to_le_bytes());
    out.extend_from_slice(&(vertices.len() as u32).to_le_bytes());
    out.extend_from_slice(&(tri_count as u32).to_le_bytes());
    for v in vertices {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    for i in indices {
        out.extend_from_slice(&i.to_le_bytes());
    }
    out
}

/// Encode a convex hull ABI blob (vertex list, world/local space of the shape).
pub fn encode_shape_convex(vertices: &[[f32; 3]]) -> Vec<u8> {
    let mut out = Vec::with_capacity(16 + vertices.len() * 12);
    out.extend_from_slice(&SHAPE_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&SHAPE_KIND_CONVEX.to_le_bytes());
    out.extend_from_slice(&(vertices.len() as u32).to_le_bytes());
    for v in vertices {
        for c in v {
            out.extend_from_slice(&c.to_le_bytes());
        }
    }
    out
}

/// Encode a voxel volume ABI blob. `origin` is the world-space min corner of the
/// chunk (cell (0,0,0) occupies `[origin, origin+1)`); `solid` is the bitset
/// produced by `voxel_solid_bitset` (bit `i = x + y*S + z*S*S`).
pub fn encode_shape_voxel_volume(
    origin: [i32; 3],
    solid: &[u8; VOXEL_VOLUME_BITSET_BYTES],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + 12 + VOXEL_VOLUME_BITSET_BYTES);
    out.extend_from_slice(&SHAPE_ABI_VERSION.to_le_bytes());
    out.extend_from_slice(&SHAPE_KIND_VOXEL_VOLUME.to_le_bytes());
    for v in origin {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out.extend_from_slice(solid);
    out
}

/// Decoded shape geometry (host-side; not an ECS component).
#[derive(Clone, Debug)]
pub enum ShapeGeom {
    Box {
        half_extents: [f32; 3],
    },
    Ball {
        radius: f32,
    },
    /// Solid cylinder, Z-up: the axis is the engine +Z axis, `half_height` the
    /// half extent along it.
    Cylinder {
        radius: f32,
        half_height: f32,
    },
    /// Z-up capsule with hemisphere centers at local `z = ±half_height`.
    Capsule {
        radius: f32,
        half_height: f32,
    },
    Convex {
        vertices: Vec<[f32; 3]>,
    },
    HalfSpace {
        outward_normal: [f32; 3],
    },
    TriMesh {
        vertices: Vec<[f32; 3]>,
        /// Triangle list (`len` is multiple of 3).
        indices: Vec<u32>,
    },
    /// Unit-cube voxel grid (`VOXEL_VOLUME_SIZE`³). `origin` is the world-space
    /// min corner (cell (0,0,0) center = origin + 0.5). `solid` is a bitset:
    /// bit `i` set ⇔ cell `i` is solid, `i = x + y*S + z*S*S`.
    VoxelVolume {
        origin: [i32; 3],
        solid: Box<[u8; VOXEL_VOLUME_BITSET_BYTES]>,
    },
}

/// Decode a shape ABI blob. Returns `None` for malformed data or an unknown version/kind.
pub fn decode_shape(abi: &[u8]) -> Option<ShapeGeom> {
    if abi.len() < 8 {
        return None;
    }
    let version = u32::from_le_bytes(abi[0..4].try_into().ok()?);
    if version != SHAPE_ABI_VERSION {
        return None;
    }
    let kind = u32::from_le_bytes(abi[4..8].try_into().ok()?);
    let rest = &abi[8..];
    match kind {
        SHAPE_KIND_BOX => {
            if rest.len() < 12 {
                return None;
            }
            Some(ShapeGeom::Box {
                half_extents: [
                    f32::from_le_bytes(rest[0..4].try_into().ok()?),
                    f32::from_le_bytes(rest[4..8].try_into().ok()?),
                    f32::from_le_bytes(rest[8..12].try_into().ok()?),
                ],
            })
        }
        SHAPE_KIND_BALL => {
            if rest.len() < 4 {
                return None;
            }
            Some(ShapeGeom::Ball {
                radius: f32::from_le_bytes(rest[0..4].try_into().ok()?),
            })
        }
        SHAPE_KIND_CYLINDER => {
            if rest.len() < 8 {
                return None;
            }
            let radius = f32::from_le_bytes(rest[0..4].try_into().ok()?);
            let half_height = f32::from_le_bytes(rest[4..8].try_into().ok()?);
            // Reject non-finite / degenerate geometry here so the parry shape
            // builders downstream never see untrusted parameters.
            if !radius.is_finite() || radius <= 0.0 || !half_height.is_finite() || half_height < 0.0
            {
                return None;
            }
            Some(ShapeGeom::Cylinder {
                radius,
                half_height,
            })
        }
        SHAPE_KIND_CAPSULE => {
            let radius = f32::from_le_bytes(rest.get(..4)?.try_into().ok()?);
            let half_height = f32::from_le_bytes(rest.get(4..8)?.try_into().ok()?);
            if !radius.is_finite() || radius <= 0.0 || !half_height.is_finite() || half_height <= 0.0
            {
                return None;
            }
            Some(ShapeGeom::Capsule {
                radius,
                half_height,
            })
        }
        SHAPE_KIND_CONVEX => {
            if rest.len() < 4 {
                return None;
            }
            let n = u32::from_le_bytes(rest[0..4].try_into().ok()?) as usize;
            let need = 4 + n * 12;
            if rest.len() < need {
                return None;
            }
            let mut vertices = Vec::with_capacity(n);
            let mut off = 4;
            for _ in 0..n {
                vertices.push([
                    f32::from_le_bytes(rest[off..off + 4].try_into().ok()?),
                    f32::from_le_bytes(rest[off + 4..off + 8].try_into().ok()?),
                    f32::from_le_bytes(rest[off + 8..off + 12].try_into().ok()?),
                ]);
                off += 12;
            }
            Some(ShapeGeom::Convex { vertices })
        }
        SHAPE_KIND_HALFSPACE => {
            if rest.len() < 12 {
                return None;
            }
            Some(ShapeGeom::HalfSpace {
                outward_normal: [
                    f32::from_le_bytes(rest[0..4].try_into().ok()?),
                    f32::from_le_bytes(rest[4..8].try_into().ok()?),
                    f32::from_le_bytes(rest[8..12].try_into().ok()?),
                ],
            })
        }
        SHAPE_KIND_TRIMESH => {
            if rest.len() < 8 {
                return None;
            }
            let n_verts = u32::from_le_bytes(rest[0..4].try_into().ok()?) as usize;
            let n_tris = u32::from_le_bytes(rest[4..8].try_into().ok()?) as usize;
            let vert_bytes = n_verts * 12;
            let idx_bytes = n_tris * 3 * 4;
            if rest.len() < 8 + vert_bytes + idx_bytes {
                return None;
            }
            let mut vertices = Vec::with_capacity(n_verts);
            let mut off = 8;
            for _ in 0..n_verts {
                vertices.push([
                    f32::from_le_bytes(rest[off..off + 4].try_into().ok()?),
                    f32::from_le_bytes(rest[off + 4..off + 8].try_into().ok()?),
                    f32::from_le_bytes(rest[off + 8..off + 12].try_into().ok()?),
                ]);
                off += 12;
            }
            let mut indices = Vec::with_capacity(n_tris * 3);
            for _ in 0..(n_tris * 3) {
                indices.push(u32::from_le_bytes(rest[off..off + 4].try_into().ok()?));
                off += 4;
            }
            Some(ShapeGeom::TriMesh { vertices, indices })
        }
        SHAPE_KIND_VOXEL_VOLUME => {
            if rest.len() < 12 + VOXEL_VOLUME_BITSET_BYTES {
                return None;
            }
            let origin = [
                i32::from_le_bytes(rest[0..4].try_into().ok()?),
                i32::from_le_bytes(rest[4..8].try_into().ok()?),
                i32::from_le_bytes(rest[8..12].try_into().ok()?),
            ];
            let mut solid = vec![0u8; VOXEL_VOLUME_BITSET_BYTES].into_boxed_slice();
            solid.copy_from_slice(&rest[12..12 + VOXEL_VOLUME_BITSET_BYTES]);
            // SAFETY: length is exactly VOXEL_VOLUME_BITSET_BYTES.
            let mut arr = [0u8; VOXEL_VOLUME_BITSET_BYTES];
            arr.copy_from_slice(&solid);
            Some(ShapeGeom::VoxelVolume {
                origin,
                solid: Box::new(arr),
            })
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capsule_abi_v1_layout() {
        let abi = [
            1, 0, 0, 0, // version
            8, 0, 0, 0, // capsule kind
            0, 0, 0xC0, 0x3F, // radius = 1.5
            0, 0, 0x20, 0x40, // half_height = 2.5
        ];
        assert_eq!(encode_shape_capsule(1.5, 2.5).as_slice(), &abi);

        let Some(ShapeGeom::Capsule {
            radius,
            half_height,
        }) = decode_shape(&abi)
        else {
            panic!("ABI v1 capsule did not decode");
        };
        assert_eq!(radius, 1.5);
        assert_eq!(half_height, 2.5);

        for len in 0..abi.len() {
            assert!(decode_shape(&abi[..len]).is_none(), "accepted {len} bytes");
        }
    }

    #[test]
    fn capsule_abi_rejects_nonpositive_and_nonfinite_dimensions() {
        for value in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            assert!(
                decode_shape(&encode_shape_capsule(value, 2.5)).is_none(),
                "accepted radius {value}"
            );
            assert!(
                decode_shape(&encode_shape_capsule(1.5, value)).is_none(),
                "accepted half_height {value}"
            );
        }
    }
}
