//! Build [`Mesh`] from gamelib FFI upload descriptors.

use deerpunk_engine_common::resource::mesh::Mesh;

/// Packed GPU buffer + caller-supplied AABB. No SoA `positions` and no bounds scan.
pub struct MeshPackedDesc {
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
    /// Storage quantum in bytes of the vertex bytes: the interleaved stride
    /// for a standard homogeneous mesh, or the LCM of the participating group
    /// strides for a mixed-layout mesh (with `vertex_byte_len` padded to a
    /// multiple of it so a pooled base address stays divisible by every
    /// stride). Only the divisibility `vertex_byte_len % vertex_size == 0` is
    /// enforced here; any nonzero quantum is accepted.
    pub vertex_size: u32,
    pub vertex_bytes: *const u8,
    pub vertex_byte_len: u32,
    pub indices: *const u32,
    pub index_count: u32,
    pub allocator_id: u32,
}

pub fn mesh_from_packed(desc: &MeshPackedDesc) -> Option<Mesh> {
    if desc.vertex_size == 0 || desc.vertex_bytes.is_null() || desc.vertex_byte_len == 0 {
        return None;
    }
    if desc.vertex_byte_len as usize % desc.vertex_size as usize != 0 {
        return None;
    }
    let mut mesh = Mesh::empty();
    mesh.positions.clear();
    mesh.vertex_size = desc.vertex_size;
    mesh.vertex_bytes =
        unsafe { std::slice::from_raw_parts(desc.vertex_bytes, desc.vertex_byte_len as usize) }
            .to_vec();
    if !desc.indices.is_null() && desc.index_count > 0 {
        mesh.indices =
            unsafe { std::slice::from_raw_parts(desc.indices, desc.index_count as usize).to_vec() };
    }
    mesh.bounds_min = desc.bounds_min;
    mesh.bounds_max = desc.bounds_max;
    mesh.allocator_id = desc.allocator_id;
    mesh.ensure_content_id();
    if !mesh.has_local_bounds() || !mesh.uses_prepacked_vertices() {
        return None;
    }
    Some(mesh)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mixed-layout quantum (LCM of strides 32 and 24) with padded byte
    /// count is accepted; a non-multiple byte count is rejected. Ordinary
    /// homogeneous meshes are just the stride-as-quantum case.
    #[test]
    fn mixed_storage_quantum_accepted() {
        let verts = [0u8; 960]; // 10 vertices at quantum 96 = LCM(32, 24).
        let desc = MeshPackedDesc {
            bounds_min: [0.0; 3],
            bounds_max: [1.0; 3],
            vertex_size: 96,
            vertex_bytes: verts.as_ptr(),
            vertex_byte_len: verts.len() as u32,
            indices: std::ptr::null(),
            index_count: 0,
            allocator_id: 0,
        };
        let mesh = mesh_from_packed(&desc).expect("multiples of the quantum are valid");
        assert_eq!(mesh.vertex_size, 96);

        let desc_bad = MeshPackedDesc {
            vertex_byte_len: 100, // 100 % 96 != 0
            ..desc
        };
        assert!(mesh_from_packed(&desc_bad).is_none());
    }
}
