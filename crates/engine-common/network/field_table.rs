//! Ordered join dictionary for streamed fields. Only the server assigns indices;
//! the client resolves each entry independently, never by local registration order.

use std::collections::HashMap;

use super::field_path::{decode_wire, Cursor, FieldValue};
use super::protocol::SVC;
use crate::layout_meta::{FieldFlags, WireKind};
use crate::property::{PropertyDescriptor, PropertyId, PropertyRegistry};
use crate::util::name_hash;

// Built-ins keep their fixed indices. An explicit signature also covers dynamic
// fields registered after the first join without renumbering any live slot.
const FIRST: u16 = PropertyId::FIRST_DYNAMIC as u16;
const INLINE: u16 = u16::MAX;
const MAX_ENTRIES: usize = (INLINE - FIRST) as usize;
const ENTRY_BYTES: usize = 9;

fn write_signature(out: &mut Vec<u8>, field: &PropertyDescriptor) {
    out.extend_from_slice(&name_hash(&field.path).to_le_bytes());
    out.push(field.wire_kind() as u8);
}

/// One immutable dictionary per server map, shared by all recipients.
#[derive(Default)]
pub struct SendTable {
    indices: HashMap<PropertyId, u16>,
    packet: Vec<u8>,
}

impl SendTable {
    fn build(reg: &PropertyRegistry) -> Self {
        let mut fields: Vec<_> = reg
            .by_id
            .values()
            .filter(|d| {
                d.id.0 >= PropertyId::FIRST_DYNAMIC
                    && d.flags
                        .intersects(FieldFlags::REPLICATE_HOT | FieldFlags::REPLICATE_COLD)
            })
            .collect();
        fields.sort_unstable_by_key(|d| d.id.0);
        fields.truncate(MAX_ENTRIES);
        let mut indices = HashMap::with_capacity(fields.len());
        let mut packet = Vec::with_capacity(3 + fields.len() * ENTRY_BYTES);
        packet.push(SVC::FieldTable as u8);
        packet.extend_from_slice(&(fields.len() as u16).to_le_bytes());
        for (index, field) in (FIRST..INLINE).zip(fields) {
            indices.insert(field.id, index);
            write_signature(&mut packet, field);
        }
        Self { indices, packet }
    }

    /// Freeze at first join, after gamelib layouts have been registered.
    pub fn join_packet(&mut self) -> &[u8] {
        if self.packet.is_empty() {
            let reg = PropertyRegistry::global()
                .lock()
                .expect("property registry");
            *self = Self::build(&reg);
        }
        &self.packet
    }

    pub(super) fn encode_fields(&self, out: &mut Vec<u8>, fields: &[(PropertyId, FieldValue)]) {
        out.push(fields.len().min(255) as u8);
        for &(path, ref value) in fields.iter().take(255) {
            let index = if path.0 < PropertyId::FIRST_DYNAMIC {
                path.0 as u16
            } else {
                self.indices.get(&path).copied().unwrap_or(INLINE)
            };
            out.extend_from_slice(&index.to_le_bytes());
            if index == INLINE {
                let reg = PropertyRegistry::global()
                    .lock()
                    .expect("property registry");
                write_signature(out, reg.get(path).expect("unregistered outgoing property"));
            }
            // URI defaults carry an empty length tag, unlike whole components.
            if matches!(
                path,
                PropertyId::MESH3D_MESH | PropertyId::DRAW_MATERIAL_URI
            ) && matches!(value, FieldValue::PrefabDefault)
            {
                out.push(0);
            } else {
                value.encode(out);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Entry {
    local: Option<PropertyId>,
    wire: WireKind,
}

impl Entry {
    fn read(c: &mut Cursor<'_>, reg: &PropertyRegistry) -> Option<Self> {
        let hash = u64::from_le_bytes(c.take(8)?.try_into().ok()?);
        let wire = WireKind::from_u8(c.u8()?)?;
        let id = PropertyId::from_name_hash(hash);
        let local = reg
            .get(id)
            .filter(|d| name_hash(&d.path) == hash && d.wire_kind() == wire)
            .map(|d| d.id);
        Some(Self { local, wire })
    }
}

/// Remote stream indices, scoped to one client connection (also on listen hosts).
#[derive(Default)]
pub struct ReceiveTable(Vec<Entry>);

impl ReceiveTable {
    pub fn decode(payload: &[u8]) -> Option<Self> {
        let reg = PropertyRegistry::global().lock().ok()?;
        Self::resolve(payload, &reg)
    }

    fn resolve(payload: &[u8], reg: &PropertyRegistry) -> Option<Self> {
        let mut c = Cursor::new(payload);
        let count = usize::from(c.u16()?);
        if count > MAX_ENTRIES || c.remaining() != count * ENTRY_BYTES {
            return None;
        }
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            entries.push(Entry::read(&mut c, reg)?);
        }
        let skipped = entries.iter().filter(|e| e.local.is_none()).count();
        if skipped != 0 {
            log::warn!("[stream] skipping {skipped}/{count} unknown or incompatible fields");
        }
        Some(Self(entries))
    }

    pub(super) fn decode_fields(
        &self,
        c: &mut Cursor<'_>,
    ) -> Option<Vec<(PropertyId, FieldValue)>> {
        let count = c.u8()?;
        let mut fields = Vec::with_capacity(usize::from(count.min(32)));
        for _ in 0..count {
            let index = c.u16()?;
            if index < FIRST {
                let path = PropertyId(u32::from(index));
                fields.push((path, FieldValue::decode(path, c)?));
                continue;
            }
            let entry = if index == INLINE {
                let reg = PropertyRegistry::global().lock().ok()?;
                Entry::read(c, &reg)?
            } else {
                *self.0.get(usize::from(index - FIRST))?
            };
            if let Some(path) = entry.local {
                fields.push((path, decode_wire(entry.wire, c)?));
            } else {
                // Keep scalar parsing identical to known fields, but don't allocate
                // a string or byte vector for data this client cannot use.
                match entry.wire {
                    WireKind::Bytes | WireKind::Indirect => {
                        let len = usize::from(c.u8()?);
                        c.take(len)?;
                    }
                    _ => {
                        decode_wire(entry.wire, c)?;
                    }
                }
            }
        }
        Some(fields)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::layout_meta::transform_component_layout;
    use crate::network::{PrefabNetId, StreamEntityUpdate, StreamInRpc, StreamUpdateBatchRpc};

    fn register(reg: &mut PropertyRegistry, name: &str, wire: WireKind) -> PropertyId {
        let mut layout = transform_component_layout();
        layout.name = name.into();
        layout.fields.truncate(1);
        layout.fields[0].wire = wire;
        reg.register_layout(1, &layout);
        reg.resolve_path(&format!("{name}.position")).unwrap()
    }

    #[test]
    fn added_and_retyped_fields_preserve_spawn_and_next_entity() {
        let mut server = PropertyRegistry::new();
        let extra = register(&mut server, "Added", WireKind::Bytes);
        let shared = register(&mut server, "Shared", WireKind::Vec3);
        let changed = register(&mut server, "Changed", WireKind::Quat);
        let mut client = PropertyRegistry::new();
        register(&mut client, "Changed", WireKind::U32);
        register(&mut client, "OnlyHere", WireKind::Vec3);
        let local = register(&mut client, "Shared", WireKind::Vec3);

        let mut tx = SendTable::build(&server);
        let packet = tx.join_packet();
        assert_eq!(SVC::from_u8(packet[0]), Some(SVC::FieldTable));
        let rx = ReceiveTable::resolve(&packet[1..], &client).unwrap();
        let pose = [4., 5., 6.];
        let rpc = StreamInRpc {
            net_id: 7,
            generation: 1,
            prefab_id: PrefabNetId(2),
            cold: vec![
                (extra, FieldValue::Bytes(vec![42; 255])),
                (PropertyId::CHARACTER_CONTROLLER, FieldValue::PrefabDefault),
            ],
            hot: vec![
                (changed, FieldValue::Quat([0., 0., 0., 1.])),
                (shared, FieldValue::Vec3(pose)),
            ],
        };
        let bytes = rpc.encode(&tx);
        let spawn = StreamInRpc::decode(&bytes, &rx).unwrap();
        assert!(matches!(
            spawn.cold.as_slice(),
            [(PropertyId::CHARACTER_CONTROLLER, FieldValue::PrefabDefault)]
        ));
        assert!(matches!(
            spawn.hot.as_slice(),
            [(id, FieldValue::Vec3(v))] if *id == local && *v == pose
        ));
        let batch = StreamUpdateBatchRpc {
            updates: vec![
                StreamEntityUpdate {
                    net_id: 7,
                    fields: vec![(extra, FieldValue::Bytes(vec![1, 2, 3]))],
                },
                StreamEntityUpdate {
                    net_id: 9,
                    fields: rpc.hot,
                },
            ],
        };
        let data = batch.encode(&tx);
        let update = StreamUpdateBatchRpc::decode(&data, &rx).unwrap();
        assert!(update.updates[0].fields.is_empty());
        assert_eq!(update.updates[1].net_id, 9);
        assert!(matches!(
            update.updates[1].fields.as_slice(),
            [(id, FieldValue::Vec3(v))] if *id == local && *v == pose
        ));

        // A newer client must also understand the older server's different indices.
        let mut reverse = SendTable::build(&client);
        let rx = ReceiveTable::resolve(&reverse.join_packet()[1..], &server).unwrap();
        let mut out = Vec::new();
        reverse.encode_fields(&mut out, &[(local, FieldValue::Vec3(pose))]);
        assert_eq!(out.len(), 1 + 2 + 12);
        let back = rx.decode_fields(&mut Cursor::new(&out)).unwrap();
        assert!(matches!(
            back.as_slice(),
            [(id, FieldValue::Vec3(v))] if *id == shared && *v == pose
        ));
    }

    #[test]
    fn rejects_invalid_dictionary_indices_and_truncated_unknown_values() {
        let mut reg = PropertyRegistry::new();
        let id = register(&mut reg, "Optional", WireKind::Bytes);
        let mut tx = SendTable::build(&reg);
        let mut payload = tx.join_packet()[1..].to_vec();
        let rx = ReceiveTable::decode(&payload).unwrap();
        assert!(ReceiveTable::decode(&payload[..payload.len() - 1]).is_none());
        *payload.last_mut().unwrap() = 255;
        assert!(ReceiveTable::decode(&payload).is_none());
        let mut out = Vec::new();
        tx.encode_fields(&mut out, &[(id, FieldValue::Bytes(vec![1, 2]))]);
        assert!(ReceiveTable::default()
            .decode_fields(&mut Cursor::new(&out))
            .is_none());
        out.pop();
        assert!(rx.decode_fields(&mut Cursor::new(&out)).is_none());
    }

    #[test]
    fn inline_unknown_field_cannot_alias_a_matching_low_hash() {
        let mut reg = PropertyRegistry::new();
        let id = register(&mut reg, "Optional", WireKind::Vec3);
        let mut payload = vec![1, 0];
        write_signature(&mut payload, reg.get(id).unwrap());
        payload[9] ^= 1;
        let rx = ReceiveTable::resolve(&payload, &reg).unwrap();
        assert!(rx.0[0].local.is_none());
        let mut data = vec![2];
        data.extend_from_slice(&INLINE.to_le_bytes());
        data.extend_from_slice(&payload[2..]);
        FieldValue::Vec3([1., 2., 3.]).encode(&mut data);
        data.extend_from_slice(&(PropertyId::CHARACTER_CONTROLLER_GROUNDED.0 as u16).to_le_bytes());
        FieldValue::U32(1).encode(&mut data);
        let fields = rx.decode_fields(&mut Cursor::new(&data)).unwrap();
        assert!(matches!(
            fields.as_slice(),
            [(
                PropertyId::CHARACTER_CONTROLLER_GROUNDED,
                FieldValue::U32(1)
            )]
        ));
    }
}
