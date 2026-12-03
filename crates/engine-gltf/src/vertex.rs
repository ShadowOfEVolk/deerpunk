//! glTF primitives → engine `Mesh` bytes.
//!
//! The `mesh` shader family reads position (loc 0), normal (loc 1) and uv
//! (loc 2), declared as `#@vertex position float3, normal float3, uv float2` —
//! 12 + 12 + 8 = 32-byte stride (`VertexLayoutSpec::legacy_basic`). Tangents
//! are skipped: `mesh.wgsl` builds the TBN frame from screen-space
//! derivatives, no tangent attribute is bound. Indices widen to `u32`.

/// `VertexLayoutSpec::legacy_basic().stride` — what `mesh.wgsl` binds.
pub(crate) const VERTEX_STRIDE: usize = 32;

/// One glTF primitive packed for `MeshApi::create_packed`.
pub(crate) struct PackedPrimitive {
    pub vertex_bytes: Vec<u8>,
    pub indices: Vec<u32>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

/// Pack one primitive from its accessor reader.
pub(crate) fn pack_primitive(
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
    uvs: Option<Vec<[f32; 2]>>,
    indices: Option<Vec<u32>>,
) -> PackedPrimitive {
    let vertex_count = positions.len();
    // glTF leaves shading flat when normals are absent: accumulate face
    // normals per vertex (spec "When normals are not specified, client
    // implementations SHOULD calculate flat normals").
    let seq_indices;
    let index_ref: &[u32] = match &indices {
        Some(v) => v,
        None => {
            seq_indices = (0..vertex_count as u32).collect::<Vec<u32>>();
            &seq_indices
        }
    };
    let normals = normals.unwrap_or_else(|| flat_normals(&positions, index_ref));
    let uvs = uvs.unwrap_or_else(|| vec![[0.0; 2]; vertex_count]);

    let mut out = PackedPrimitive {
        vertex_bytes: Vec::with_capacity(vertex_count * VERTEX_STRIDE),
        indices: indices.unwrap_or_else(|| (0..vertex_count as u32).collect()),
        bounds_min: [f32::INFINITY; 3],
        bounds_max: [f32::NEG_INFINITY; 3],
    };
    for i in 0..vertex_count {
        let p = positions[i];
        for (k, pk) in p.iter().enumerate() {
            out.bounds_min[k] = out.bounds_min[k].min(*pk);
            out.bounds_max[k] = out.bounds_max[k].max(*pk);
        }
        let n = normals[i];
        let uv = uvs[i];
        push_f32(&mut out.vertex_bytes, &p);
        push_f32(&mut out.vertex_bytes, &n);
        push_f32(&mut out.vertex_bytes, &uv);
    }
    out
}

fn push_f32(buf: &mut Vec<u8>, v: &[f32]) {
    for f in v {
        buf.extend_from_slice(&f.to_le_bytes());
    }
}

/// Flat per-vertex normals from the indexed triangles (degenerate triangles
/// contribute nothing; a vertex touched by none stays +Z).
pub(crate) fn flat_normals(positions: &[[f32; 3]], indices: &[u32]) -> Vec<[f32; 3]> {
    let mut acc = vec![[0.0f32; 3]; positions.len()];
    for tri in indices.as_chunks::<3>().0 {
        let (a, b, c) = (tri[0], tri[1], tri[2]);
        let (Some(pa), Some(pb), Some(pc)) = (
            positions.get(a as usize),
            positions.get(b as usize),
            positions.get(c as usize),
        ) else {
            continue;
        };
        let e1 = [pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]];
        let e2 = [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]];
        let n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        for v in [a, b, c] {
            let slot = &mut acc[v as usize];
            for k in 0..3 {
                slot[k] += n[k];
            }
        }
    }
    acc.iter()
        .map(|n| {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            if len > 1e-12 {
                [n[0] / len, n[1] / len, n[2] / len]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Packed stride matches `legacy_basic`: pos + normal + uv, 32 bytes.
    #[test]
    fn stride_and_content() {
        let packed = pack_primitive(
            vec![[1.0, 2.0, 3.0]],
            Some(vec![[0.0, 1.0, 0.0]]),
            Some(vec![[0.25, 0.75]]),
            None,
        );
        assert_eq!(packed.vertex_bytes.len(), VERTEX_STRIDE);
        assert_eq!(packed.indices, [0]);
        let f: Vec<f32> = packed
            .vertex_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(f, [1.0, 2.0, 3.0, 0.0, 1.0, 0.0, 0.25, 0.75]);
        assert_eq!(packed.bounds_min, [1.0, 2.0, 3.0]);
        assert_eq!(packed.bounds_max, [1.0, 2.0, 3.0]);
    }

    /// Index widening: callers hand in u16-sourced indices already widened;
    /// an explicit index list is kept as-is and bounds span all vertices.
    #[test]
    fn index_widening() {
        let positions: Vec<[f32; 3]> = (0..70_000).map(|i| [i as f32, 0.0, 0.0]).collect();
        // u16 source cannot address >65535 — widen before packing (the glTF
        // reader does `ReadIndices::into_u32`).
        let indices: Vec<u32> = vec![65_535u32, 69_999, 0];
        let packed = pack_primitive(positions, None, None, Some(indices.clone()));
        assert_eq!(packed.indices, indices);
        assert_eq!(packed.bounds_min[0], 0.0);
        assert_eq!(packed.bounds_max[0], 69_999.0);
    }

    /// Missing normals → flat shading across a shared vertex.
    #[test]
    fn flat_normals_accumulate() {
        let positions = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let indices = vec![0u32, 1, 2];
        let n = flat_normals(&positions, &indices);
        // XY triangle faces +Z; all three verts share it, unit length.
        for v in n {
            assert!((v[2] - 1.0).abs() < 1e-6);
        }
    }
}
