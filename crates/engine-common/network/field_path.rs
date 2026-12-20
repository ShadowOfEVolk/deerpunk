//! Wire values and decode cursor for network replication.

pub use crate::property::PropertyId;

pub type NetFieldId = PropertyId;
pub type FieldPathId = PropertyId;

/// Wire value for one replicated field.
#[derive(Clone, Debug)]
pub enum FieldValue {
    Vec3([f32; 3]),
    Quat([f32; 4]),
    /// UTF-8 string (mesh URI, material URI, …), max 255 bytes on wire (except mesh tag encoding).
    Str(String),
    /// Inline fixed-size byte array (`WireKind::Bytes`): short strings, names.
    /// Wire: `u8 len (≤255)` + bytes; decoded unpadded — apply zero-pads.
    Bytes(Vec<u8>),
    /// Marker: apply whole component from local prefab (no payload).
    PrefabDefault,
    U32(u32),
}

impl FieldValue {
    pub fn encode(&self, out: &mut Vec<u8>) {
        match self {
            Self::Vec3(v) => {
                for f in v {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
            Self::Quat(v) => {
                for f in v {
                    out.extend_from_slice(&f.to_le_bytes());
                }
            }
            Self::Str(s) => {
                let b = s.as_bytes();
                let n = b.len().min(255);
                out.push(n as u8);
                out.extend_from_slice(&b[..n]);
            }
            Self::Bytes(b) => {
                let n = b.len().min(255);
                out.push(n as u8);
                out.extend_from_slice(&b[..n]);
            }
            Self::PrefabDefault => {}
            Self::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        }
    }

    pub fn decode(field: PropertyId, data: &mut Cursor<'_>) -> Option<Self> {
        use crate::property::{PropertyRegistry, PropertyStorage};
        let reg = PropertyRegistry::global().lock().ok()?;
        let desc = reg.get(field)?;
        match &desc.storage {
            PropertyStorage::WholeComponent { .. } => Some(Self::PrefabDefault),
            PropertyStorage::Mesh3dUri | PropertyStorage::DrawMaterialUri => {
                let tag = data.u8()?;
                if tag == 0 {
                    Some(Self::PrefabDefault)
                } else {
                    let bytes = data.take(tag as usize)?;
                    Some(Self::Str(String::from_utf8_lossy(bytes).into_owned()))
                }
            }
            PropertyStorage::Memory { wire, .. } => decode_wire(*wire, data),
        }
    }
}

pub(super) fn decode_wire(
    wire: crate::layout_meta::WireKind,
    data: &mut Cursor<'_>,
) -> Option<FieldValue> {
    use crate::layout_meta::WireKind;
    match wire {
        WireKind::Vec3 => Some(FieldValue::Vec3([data.f32()?, data.f32()?, data.f32()?])),
        WireKind::Quat => Some(FieldValue::Quat([
            data.f32()?,
            data.f32()?,
            data.f32()?,
            data.f32()?,
        ])),
        WireKind::F32 | WireKind::U32 | WireKind::U16 | WireKind::U8 | WireKind::Bool => {
            let s = data.take(4)?;
            Some(FieldValue::U32(u32::from_le_bytes([
                s[0], s[1], s[2], s[3],
            ])))
        }
        WireKind::Indirect => Some(FieldValue::Str(data.string()?)),
        WireKind::Bytes => {
            let n = data.u8()? as usize;
            Some(FieldValue::Bytes(data.take(n)?.to_vec()))
        }
        WireKind::Void => Some(FieldValue::PrefabDefault),
        _ => None,
    }
}

#[cfg(test)]
#[test]
fn float_leaves_following_field_aligned() {
    use crate::layout_meta::WireKind;
    let mut data = [0u8; 5];
    data[..4].copy_from_slice(&0.625_f32.to_le_bytes());
    data[4] = 7;
    let mut cursor = Cursor::new(&data);
    let Some(FieldValue::U32(bits)) = decode_wire(WireKind::F32, &mut cursor) else {
        panic!("expected a scalar float");
    };
    assert_eq!(f32::from_bits(bits), 0.625);
    assert_eq!(cursor.u8(), Some(7));
    assert!(decode_wire(WireKind::F32, &mut Cursor::new(&data[..3])).is_none());
}

pub struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    pub fn u8(&mut self) -> Option<u8> {
        let b = *self.data.get(self.pos)?;
        self.pos += 1;
        Some(b)
    }

    pub fn u16(&mut self) -> Option<u16> {
        let s = self.take(2)?;
        Some(u16::from_le_bytes([s[0], s[1]]))
    }

    pub fn u32(&mut self) -> Option<u32> {
        let s = self.take(4)?;
        Some(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub fn f32(&mut self) -> Option<f32> {
        let s = self.take(4)?;
        Some(f32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    pub fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let slice = self.data.get(self.pos..self.pos + n)?;
        self.pos += n;
        Some(slice)
    }

    pub fn string(&mut self) -> Option<String> {
        let len = self.u8()? as usize;
        let bytes = self.take(len)?;
        Some(String::from_utf8_lossy(bytes).into_owned())
    }

    pub fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }
}
