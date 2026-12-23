//! Prefab-driven replication wire packets (SVC payloads without command byte).
use super::field_path::{Cursor, FieldValue, PropertyId};
use super::field_table::{ReceiveTable, SendTable};
use super::prefab_net_registry::PrefabNetId;
use super::protocol::SVC;
use crate::scene::EntityDef;

/// Spawn a prefab on the client. `net_id == 0` → not a NetworkEntity (static/scene entity).
#[derive(Clone, Debug)]
pub struct SpawnPrefabRpc {
    pub net_id: u16,
    pub prefab: String,
    /// Cold overrides / markers (whole components as PrefabDefault).
    pub cold: Vec<(PropertyId, FieldValue)>,
    /// Hot snapshot so the entity appears in the correct pose immediately.
    pub hot: Vec<(PropertyId, FieldValue)>,
}

/// Hot-field delta for an existing NetworkEntity.
#[derive(Clone, Debug)]
pub struct NetDeltaRpc {
    pub net_id: u16,
    pub fields: Vec<(PropertyId, FieldValue)>,
}

/// Destroy a networked entity on the client.
#[derive(Clone, Debug)]
pub struct NetDestroyRpc {
    pub net_id: u16,
}

/// Server-authored prefab (`prefabs/{name}.prefab` body as JSON) + stable wire id.
#[derive(Clone, Debug)]
pub struct PrefabDefRpc<'a> {
    pub prefab_id: PrefabNetId,
    pub name: &'a str,
    pub def: EntityDef,
}

// Standalone RPCs do not depend on ordered stream initialization. An empty
// table uses fixed indices and inline signatures for game-defined properties.
impl SpawnPrefabRpc {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(&self.net_id.to_le_bytes());
        let name = self.prefab.as_bytes();
        let n = name.len().min(255);
        out.push(n as u8);
        out.extend_from_slice(&name[..n]);
        let table = SendTable::default();
        table.encode_fields(&mut out, &self.cold);
        table.encode_fields(&mut out, &self.hot);
        out
    }

    pub fn decode(payload: &[u8]) -> Option<Self> {
        let mut c = Cursor::new(payload);
        let net_id = c.u16()?;
        let prefab = c.string()?;
        let table = ReceiveTable::default();
        let cold = table.decode_fields(&mut c)?;
        let hot = table.decode_fields(&mut c)?;
        Some(Self {
            net_id,
            prefab,
            cold,
            hot,
        })
    }

    pub fn to_packet(&self) -> Vec<u8> {
        let mut p = Vec::with_capacity(64);
        p.push(SVC::SpawnPrefab as u8);
        p.extend_from_slice(&self.encode());
        p
    }
}

impl NetDeltaRpc {
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(32);
        out.extend_from_slice(&self.net_id.to_le_bytes());
        SendTable::default().encode_fields(&mut out, &self.fields);
        out
    }

    pub fn decode(payload: &[u8]) -> Option<Self> {
        let mut c = Cursor::new(payload);
        let net_id = c.u16()?;
        let fields = ReceiveTable::default().decode_fields(&mut c)?;
        Some(Self { net_id, fields })
    }

    pub fn to_packet(&self) -> Vec<u8> {
        let mut p = Vec::with_capacity(32);
        p.push(SVC::NetDelta as u8);
        p.extend_from_slice(&self.encode());
        p
    }
}

impl<'a> PrefabDefRpc<'a> {
    const MAX_JSON_BYTES: usize = 512 * 1024;

    pub fn decode(payload: &'a [u8]) -> Option<Self> {
        let mut c = Cursor::new(payload);
        let prefab_id = PrefabNetId(c.u16()?);
        let n = usize::from(c.u8()?);
        let name = std::str::from_utf8(c.take(n)?).ok()?;
        let jlen = c.u32()? as usize;
        if jlen > Self::MAX_JSON_BYTES || jlen != c.remaining() {
            return None;
        }
        let def = serde_json::from_slice(c.take(jlen)?).ok()?;
        Some(Self {
            prefab_id,
            name,
            def,
        })
    }

    /// Encode a complete definition, rejecting entries that do not fit on the wire.
    pub fn to_packet(&self) -> Option<Vec<u8>> {
        let n = u8::try_from(self.name.len()).ok()?;
        let mut out = Vec::with_capacity(64 + usize::from(n));
        out.push(SVC::PrefabDef as u8);
        out.extend_from_slice(&self.prefab_id.0.to_le_bytes());
        out.push(n);
        out.extend_from_slice(self.name.as_bytes());
        let length_offset = out.len();
        out.extend_from_slice(&[0; 4]);
        let json_offset = out.len();
        serde_json::to_writer(&mut out, &self.def).ok()?;
        let jlen = out.len() - json_offset;
        if jlen > Self::MAX_JSON_BYTES {
            return None;
        }
        out[length_offset..json_offset].copy_from_slice(&(jlen as u32).to_le_bytes());
        Some(out)
    }
}

impl NetDestroyRpc {
    pub fn encode(&self) -> Vec<u8> {
        self.net_id.to_le_bytes().to_vec()
    }

    pub fn decode(payload: &[u8]) -> Option<Self> {
        let mut c = Cursor::new(payload);
        Some(Self { net_id: c.u16()? })
    }

    pub fn to_packet(&self) -> Vec<u8> {
        let mut p = Vec::with_capacity(3);
        p.push(SVC::NetDestroy as u8);
        p.extend_from_slice(&self.encode());
        p
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network::prefab_net_registry::PrefabNetId;

    #[test]
    fn prefab_definition_packet_rejects_invalid_utf8_and_trailing_data() {
        let rpc = PrefabDefRpc {
            prefab_id: PrefabNetId(17),
            name: "door",
            def: serde_json::from_str(r#"{"components":{"NetworkEntity":{"interpolate":false}}}"#)
                .unwrap(),
        };
        let mut packet = rpc.to_packet().unwrap();
        let decoded = PrefabDefRpc::decode(&packet[1..]).unwrap();
        assert_eq!(decoded.prefab_id, PrefabNetId(17));
        assert_eq!(decoded.name, "door");
        assert!(decoded.def.interp_opt_out());

        packet.push(0);
        assert!(PrefabDefRpc::decode(&packet[1..]).is_none());
        packet.pop();
        packet[4] = 0xff;
        assert!(PrefabDefRpc::decode(&packet[1..]).is_none());
    }

    #[test]
    fn stream_in_roundtrip() {
        let rpc = super::super::stream_rep::StreamInRpc {
            net_id: 9,
            generation: 2,
            prefab_id: PrefabNetId(3),
            cold: vec![(
                PropertyId::TRANSFORM_POSITION,
                FieldValue::Vec3([0.0, 1.0, 0.0]),
            )],
            hot: vec![],
        };
        let bytes = rpc.encode(&SendTable::default());
        let decoded =
            super::super::stream_rep::StreamInRpc::decode(&bytes, &ReceiveTable::default())
                .unwrap();
        assert_eq!(decoded.net_id, 9);
        assert_eq!(decoded.generation, 2);
        assert_eq!(decoded.prefab_id.0, 3);
        assert_eq!(decoded.cold.len(), 1);
    }

    #[test]
    fn spawn_roundtrip() {
        let rpc = SpawnPrefabRpc {
            net_id: 7,
            prefab: "player".into(),
            cold: vec![
                (PropertyId::CAMERA_COMPONENT, FieldValue::PrefabDefault),
                (PropertyId::CHARACTER_CONTROLLER, FieldValue::PrefabDefault),
            ],
            hot: vec![(
                PropertyId::TRANSFORM_POSITION,
                FieldValue::Vec3([1.0, 2.0, 3.0]),
            )],
        };
        let decoded = SpawnPrefabRpc::decode(&rpc.encode()).unwrap();
        assert_eq!(decoded.net_id, 7);
        assert_eq!(decoded.prefab, "player");
        assert_eq!(decoded.cold.len(), 2);
        assert_eq!(decoded.hot.len(), 1);
        match &decoded.hot[0].1 {
            FieldValue::Vec3(v) => assert_eq!(*v, [1.0, 2.0, 3.0]),
            _ => panic!("expected vec3"),
        }
    }

    #[test]
    fn delta_destroy_roundtrip() {
        let d = NetDeltaRpc {
            net_id: 3,
            fields: vec![(
                PropertyId::TRANSFORM_ROTATION,
                FieldValue::Quat([0.0, 0.0, 0.0, 1.0]),
            )],
        };
        let d2 = NetDeltaRpc::decode(&d.encode()).unwrap();
        assert_eq!(d2.net_id, 3);
        assert_eq!(d2.fields.len(), 1);

        let x = NetDestroyRpc { net_id: 9 };
        assert_eq!(NetDestroyRpc::decode(&x.encode()).unwrap().net_id, 9);
    }
}
