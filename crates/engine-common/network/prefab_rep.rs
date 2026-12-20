//! Prefab-driven replication wire packets (SVC payloads without command byte).
use super::field_path::{Cursor, FieldValue, PropertyId};
use super::field_table::{ReceiveTable, SendTable};
use super::prefab_net_registry::PrefabNetId;
use super::protocol::SVC;
use crate::components::NetworkDirty;
use crate::scene::EntityDef;
use crate::world::{EntityId, World};

/// Mark `entity` for a hot-delta re-check on the next server replication tick.
///
/// Adds the [`NetworkDirty`] tag (O(1) bookkeeping; `ecs_add_id` fires `OnAdd`,
/// never `OnSet`, so the server's write observer cannot recurse). Worlds
/// without a running replication server simply carry the tag — only the
/// server's hot-delta system consumes it.
pub fn mark_replication_dirty(world: &World, entity: EntityId) {
    let dirty_id = world.component_init::<NetworkDirty>();
    if !world.has(entity, dirty_id) {
        world.add_component(entity, dirty_id);
    }
}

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
pub struct PrefabDefRpc {
    pub prefab_id: PrefabNetId,
    pub name: String,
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

impl PrefabDefRpc {
    pub fn encode(&self) -> Vec<u8> {
        let json = serde_json::to_vec(&self.def).unwrap_or_default();
        let name = self.name.as_bytes();
        let n = name.len().min(255);
        let jlen = json.len().min(512 * 1024);
        let mut out = Vec::with_capacity(10 + n + jlen);
        out.extend_from_slice(&self.prefab_id.0.to_le_bytes());
        out.push(n as u8);
        out.extend_from_slice(&name[..n]);
        out.extend_from_slice(&(jlen as u32).to_le_bytes());
        out.extend_from_slice(&json[..jlen]);
        out
    }

    pub fn decode(payload: &[u8]) -> Option<Self> {
        let mut c = Cursor::new(payload);
        let prefab_id = PrefabNetId(c.u16()?);
        let name = c.string()?;
        let jlen = {
            let s = c.take(4)?;
            u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as usize
        };
        let json = c.take(jlen)?;
        let def: EntityDef = serde_json::from_slice(json).ok()?;
        Some(Self {
            prefab_id,
            name,
            def,
        })
    }

    pub fn to_packet(&self) -> Vec<u8> {
        let mut p = Vec::with_capacity(64);
        p.push(SVC::PrefabDef as u8);
        p.extend_from_slice(&self.encode());
        p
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
