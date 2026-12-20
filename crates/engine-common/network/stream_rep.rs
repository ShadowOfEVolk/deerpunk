//! Entity streaming: visibility baseline (`stream.in`), leave (`stream.out`), batched hot updates.

use super::field_path::{Cursor, FieldPathId, FieldValue};
use super::field_table::{ReceiveTable, SendTable};
use super::prefab_net_registry::PrefabNetId;
use super::protocol::SVC;

/// Client spawns from registered [`PrefabNetId`] + cold/hot net fields (no prefab JSON on wire).
#[derive(Clone, Debug)]
pub struct StreamInRpc {
    pub net_id: u16,
    /// Bumps when the same `net_id` is reused after `stream.out` (anti-ghost).
    pub generation: u8,
    pub prefab_id: PrefabNetId,
    /// Cold snapshot (whole components + rare fields from [`NetworkEntity::cold`]).
    pub cold: Vec<(FieldPathId, FieldValue)>,
    pub hot: Vec<(FieldPathId, FieldValue)>,
}

/// Client drops shadow; server entity may still exist.
#[derive(Clone, Debug)]
pub struct StreamOutRpc {
    pub net_id: u16,
}

/// One reliable packet with hot-field changes for multiple streamed entities.
#[derive(Clone, Debug)]
pub struct StreamUpdateBatchRpc {
    pub updates: Vec<StreamEntityUpdate>,
}

#[derive(Clone, Debug)]
pub struct StreamEntityUpdate {
    pub net_id: u16,
    pub fields: Vec<(FieldPathId, FieldValue)>,
}

impl StreamInRpc {
    fn write(&self, out: &mut Vec<u8>, table: &SendTable) {
        out.extend_from_slice(&self.net_id.to_le_bytes());
        out.push(self.generation);
        out.extend_from_slice(&self.prefab_id.0.to_le_bytes());
        table.encode_fields(out, &self.cold);
        table.encode_fields(out, &self.hot);
    }

    pub fn encode(&self, table: &SendTable) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        self.write(&mut out, table);
        out
    }

    pub fn decode(payload: &[u8], table: &ReceiveTable) -> Option<Self> {
        let mut c = Cursor::new(payload);
        let net_id = c.u16()?;
        let generation = c.u8()?;
        let prefab_id = PrefabNetId(c.u16()?);
        let cold = table.decode_fields(&mut c)?;
        let hot = table.decode_fields(&mut c)?;
        (c.remaining() == 0).then_some(Self {
            net_id,
            generation,
            prefab_id,
            cold,
            hot,
        })
    }

    pub fn to_packet(&self, table: &SendTable) -> Vec<u8> {
        let mut p = Vec::with_capacity(64);
        p.push(SVC::StreamIn as u8);
        self.write(&mut p, table);
        p
    }
}

impl StreamOutRpc {
    pub fn encode(&self) -> Vec<u8> {
        self.net_id.to_le_bytes().to_vec()
    }

    pub fn decode(payload: &[u8]) -> Option<Self> {
        let mut c = Cursor::new(payload);
        Some(Self { net_id: c.u16()? })
    }

    pub fn to_packet(&self) -> Vec<u8> {
        let mut p = Vec::with_capacity(3);
        p.push(SVC::StreamOut as u8);
        p.extend_from_slice(&self.encode());
        p
    }
}

/// Encode one `SVC::StreamUpdate` packet from borrowed updates (at most 255).
/// Borrowing lets the server split a large delivery set per recipient without
/// cloning field values.
pub fn encode_update_batch_packet<'a>(
    updates: impl Iterator<Item = &'a StreamEntityUpdate>,
    table: &SendTable,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.push(SVC::StreamUpdate as u8);
    write_updates(&mut out, updates, table);
    out
}

fn write_updates<'a>(
    out: &mut Vec<u8>,
    updates: impl Iterator<Item = &'a StreamEntityUpdate>,
    table: &SendTable,
) {
    let count_pos = out.len();
    out.push(0);
    let mut count = 0u8;
    for u in updates {
        count = count.checked_add(1).expect("split batches at 255 updates");
        out.extend_from_slice(&u.net_id.to_le_bytes());
        table.encode_fields(out, &u.fields);
    }
    out[count_pos] = count;
}

impl StreamUpdateBatchRpc {
    pub fn encode(&self, table: &SendTable) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        write_updates(&mut out, self.updates.iter(), table);
        out
    }

    pub fn decode(payload: &[u8], table: &ReceiveTable) -> Option<Self> {
        let mut c = Cursor::new(payload);
        let count = c.u8()? as usize;
        let mut updates = Vec::with_capacity(count.min(64));
        for _ in 0..count {
            let net_id = c.u16()?;
            let fields = table.decode_fields(&mut c)?;
            updates.push(StreamEntityUpdate { net_id, fields });
        }
        (c.remaining() == 0).then_some(Self { updates })
    }

    pub fn to_packet(&self, table: &SendTable) -> Vec<u8> {
        encode_update_batch_packet(self.updates.iter(), table)
    }
}

#[cfg(test)]
mod batch_codec_tests {
    use super::*;
    use crate::property::PropertyId;

    /// The borrowed packet encoder reproduces `StreamUpdateBatchRpc::encode`
    /// byte-for-byte, including the count byte for a full 255-update batch.
    #[test]
    fn borrowed_batch_encoder_roundtrips_255() {
        // Well-known registered paths: a Vec3 memory field and a Quat one.
        let pos = PropertyId::TRANSFORM_POSITION;
        let rot = PropertyId::TRANSFORM_ROTATION;
        let updates: Vec<StreamEntityUpdate> = (0..255u16)
            .map(|i| StreamEntityUpdate {
                net_id: i.wrapping_add(1),
                fields: vec![
                    (pos, FieldValue::Vec3([i as f32, 1.0, 2.0])),
                    (rot, FieldValue::Quat([i as f32, 0.0, 0.0, 1.0])),
                ],
            })
            .collect();
        let table = SendTable::default();
        let expected = StreamUpdateBatchRpc {
            updates: updates.clone(),
        }
        .encode(&table);
        let got = encode_update_batch_packet(updates.iter(), &table);
        assert_eq!(got[0], SVC::StreamUpdate as u8);
        assert_eq!(got[1..], expected, "borrowed encode matches owned encode");
        let decoded =
            StreamUpdateBatchRpc::decode(&got[1..], &ReceiveTable::default()).expect("decode");
        assert_eq!(decoded.updates.len(), 255);
        for (d, u) in decoded.updates.iter().zip(&updates) {
            assert_eq!(d.net_id, u.net_id);
            assert_eq!(d.fields.len(), u.fields.len());
            for (dp, up) in d.fields.iter().zip(&u.fields) {
                assert_eq!(dp.0, up.0);
                match (dp.1.clone(), &up.1) {
                    (FieldValue::Vec3(a), FieldValue::Vec3(b)) => assert_eq!(a, *b),
                    (FieldValue::Quat(a), FieldValue::Quat(b)) => assert_eq!(a, *b),
                    (a, b) => panic!("kind mismatch: {a:?} vs {b:?}"),
                }
            }
        }
    }
}
