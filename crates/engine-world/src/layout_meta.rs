//! **DPK1** — binary layout metadata for `#[repr(C)]` component structs.
//!
//! One blob per component type: field names, offsets, sizes, wire kinds, flags.
//! Inspector, replication, and runtime patch should read this table (not ad-hoc enums).
//!
//! Optional bridge: [`layout_to_json_schema`] maps the same fields to JSON Schema.

use std::collections::HashMap;
use std::sync::Mutex;

use serde_json::{json, Map, Value};

use crate::world::ComponentId;

pub const MAGIC: &[u8; 4] = b"DPK1";
pub const VERSION: u8 = 2;

/// Stable per-field id inside one component type (`0..n-1` or assigned explicitly).
pub type FieldId = u16;

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireKind {
    Void = 0,
    Bool = 1,
    U8 = 2,
    U16 = 3,
    U32 = 4,
    U64 = 5,
    I32 = 6,
    F32 = 7,
    /// Three `f32` (12 bytes).
    Vec3 = 8,
    /// Four `f32` (16 bytes).
    Quat = 9,
    /// Heap / indirect (size in layout is pointer width; patch via gamelib hook).
    Indirect = 10,
    /// Inline fixed-size byte array (`FieldMeta.size` bytes; short strings,
    /// names, ids). Wire: `u8 len (≤255)` + bytes; JSON: UTF-8 string.
    Bytes = 11,
}

impl WireKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::Void,
            1 => Self::Bool,
            2 => Self::U8,
            3 => Self::U16,
            4 => Self::U32,
            5 => Self::U64,
            6 => Self::I32,
            7 => Self::F32,
            8 => Self::Vec3,
            9 => Self::Quat,
            10 => Self::Indirect,
            11 => Self::Bytes,
            _ => return None,
        })
    }
}

bitflags::bitflags! {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct FieldFlags: u8 {
        const PREFAB = 1 << 0;
        /// No effect since inspect became the default: every field of a layout
        /// is inspectable unless it carries [`FieldFlags::NO_INSPECT`]. Kept so
        /// existing layouts keep compiling and decoding.
        const INSPECT = 1 << 1;
        const REPLICATE_HOT = 1 << 2;
        const REPLICATE_COLD = 1 << 3;
        /// Persist with world / entity save (layout-backed snapshot).
        const SAVE = 1 << 4;
        /// Console, scripts, cheats (future).
        const SCRIPT = 1 << 5;
        /// Client renders this hot field via snapshot interpolation
        /// (net apply captures snapshots; a sampling system lerps into the component).
        const INTERPOLATE = 1 << 6;
        /// Hide this field from the inspector (opt-out; inspect is the default).
        const NO_INSPECT = 1 << 7;
    }
}

/// Which worlds / replication stream may carry this component type.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ComponentRole {
    /// Server ECS only (sim, AI, physics authority). Never applied on client `StreamIn`.
    ServerOnly = 0,
    /// Client ECS only (view, FX). Server does not replicate; local spawn only.
    ClientOnly = 1,
    /// Registered on both worlds; net fields + client prefab spawn when listed in prefab.
    Replicated = 2,
}

impl ComponentRole {
    pub fn from_u8(v: u8) -> Option<Self> {
        Some(match v {
            0 => Self::ServerOnly,
            1 => Self::ClientOnly,
            2 => Self::Replicated,
            _ => return None,
        })
    }

    /// Should this component type be instantiated on the client from a replicated prefab spawn?
    pub fn client_prefab_spawn(self) -> bool {
        matches!(self, Self::Replicated | Self::ClientOnly)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FieldMeta {
    pub id: FieldId,
    pub name: String,
    pub offset: u32,
    pub size: u32,
    pub align: u32,
    pub wire: WireKind,
    pub flags: FieldFlags,
    pub doc: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutMeta {
    pub name: String,
    pub size: u32,
    pub align: u32,
    pub role: ComponentRole,
    pub fields: Vec<FieldMeta>,
}

impl LayoutMeta {
    pub fn field(&self, name: &str) -> Option<&FieldMeta> {
        self.fields.iter().find(|f| f.name == name)
    }

    pub fn field_by_id(&self, id: FieldId) -> Option<&FieldMeta> {
        self.fields.iter().find(|f| f.id == id)
    }

    /// `Component.field` or `field` when component name matches.
    pub fn resolve_path(&self, path: &str) -> Option<&FieldMeta> {
        let path = path.trim();
        if let Some((comp, field)) = path.split_once('.') {
            if comp != self.name {
                return None;
            }
            return self.field(field);
        }
        self.field(path)
    }
}

#[derive(Clone)]
pub struct RegisteredLayout {
    pub component_id: ComponentId,
    pub layout: LayoutMeta,
}

pub struct LayoutMetaRegistry {
    by_name: Mutex<HashMap<String, RegisteredLayout>>,
    by_id: Mutex<HashMap<ComponentId, RegisteredLayout>>,
}

impl Default for LayoutMetaRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl LayoutMetaRegistry {
    pub fn new() -> Self {
        Self {
            by_name: Mutex::new(HashMap::new()),
            by_id: Mutex::new(HashMap::new()),
        }
    }

    pub fn register(&self, component_id: ComponentId, layout: LayoutMeta) -> Result<(), String> {
        let entry = RegisteredLayout {
            component_id,
            layout,
        };
        let name = entry.layout.name.clone();
        let mut by_name = self
            .by_name
            .lock()
            .map_err(|_| "layout registry lock poisoned".to_string())?;
        let mut by_id = self
            .by_id
            .lock()
            .map_err(|_| "layout registry lock poisoned".to_string())?;
        by_name.insert(name, entry.clone());
        by_id.insert(component_id, entry);
        Ok(())
    }

    pub fn get_by_name(&self, name: &str) -> Option<LayoutMeta> {
        self.by_name
            .lock()
            .ok()
            .and_then(|m| m.get(name).map(|e| e.layout.clone()))
    }

    pub fn get_by_id(&self, component_id: ComponentId) -> Option<LayoutMeta> {
        self.by_id
            .lock()
            .ok()
            .and_then(|m| m.get(&component_id).map(|e| e.layout.clone()))
    }

    /// Resolve replication role for prefab filtering (`StreamIn` client spawn).
    pub fn prefab_role(&self, component_name: &str) -> ComponentRole {
        self.get_by_name(component_name)
            .map(|m| m.role)
            .unwrap_or_else(|| engine_default_component_role(component_name))
    }

    pub fn client_receives_prefab_component(&self, component_name: &str) -> bool {
        self.prefab_role(component_name).client_prefab_spawn()
    }
}

/// Fallback when a prefab component has no DPK1 registration on the client yet.
pub fn engine_default_component_role(name: &str) -> ComponentRole {
    match name {
        // Server simulation (never mirror on client replica).
        "PlayerMovement" | "PlayerUse" | "FallRescue" => ComponentRole::ServerOnly,
        // Engine / presentation replicated through prefab + net fields.
        "TransformComponent"
        | "NetworkEntity"
        | "Mesh3D"
        | "DrawMaterial"
        | "CharacterController"
        | "PointLight"
        | "SpotLight"
        | "CameraComponent" => ComponentRole::Replicated,
        // Gamelib types without layout blob default to server-only (safe).
        _ => ComponentRole::ServerOnly,
    }
}

// ── Encode / decode (DPK1) ─────────────────────────────────────────

pub fn encode(meta: &LayoutMeta) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.push(VERSION);
    write_str(&mut out, &meta.name);
    out.extend_from_slice(&meta.size.to_le_bytes());
    out.extend_from_slice(&meta.align.to_le_bytes());
    out.push(meta.role as u8);
    let n = meta.fields.len().min(0xffff);
    out.extend_from_slice(&(n as u16).to_le_bytes());
    for f in meta.fields.iter().take(n) {
        out.extend_from_slice(&f.id.to_le_bytes());
        write_str(&mut out, &f.name);
        out.extend_from_slice(&f.offset.to_le_bytes());
        out.extend_from_slice(&f.size.to_le_bytes());
        out.extend_from_slice(&f.align.to_le_bytes());
        out.push(f.wire as u8);
        out.push(f.flags.bits());
        write_opt_str(&mut out, f.doc.as_deref());
    }
    out
}

pub fn decode(bytes: &[u8]) -> Result<LayoutMeta, String> {
    if bytes.len() < 6 {
        return Err("layout meta: too short".into());
    }
    if bytes.get(0..4) != Some(MAGIC) {
        return Err("layout meta: bad magic".into());
    }
    let version = bytes[4];
    if version != 1 && version != VERSION {
        return Err(format!("layout meta: unsupported version {version}"));
    }
    let mut pos = 5usize;
    let name = read_str(bytes, &mut pos)?;
    let size = read_u32(bytes, &mut pos)?;
    let align = read_u32(bytes, &mut pos)?;
    let role = if version >= 2 {
        ComponentRole::from_u8(read_u8(bytes, &mut pos)?)
            .ok_or_else(|| "layout meta: bad component role".to_string())?
    } else {
        ComponentRole::Replicated
    };
    let n = read_u16(bytes, &mut pos)? as usize;
    let mut fields = Vec::with_capacity(n);
    for _ in 0..n {
        let id = read_u16(bytes, &mut pos)?;
        let fname = read_str(bytes, &mut pos)?;
        let offset = read_u32(bytes, &mut pos)?;
        let fsize = read_u32(bytes, &mut pos)?;
        let falign = read_u32(bytes, &mut pos)?;
        let wire = WireKind::from_u8(read_u8(bytes, &mut pos)?)
            .ok_or_else(|| format!("layout meta: bad wire kind at field {fname}"))?;
        let flags = FieldFlags::from_bits(read_u8(bytes, &mut pos)?)
            .ok_or_else(|| format!("layout meta: bad flags at field {fname}"))?;
        let doc = read_opt_str(bytes, &mut pos)?;
        fields.push(FieldMeta {
            id,
            name: fname,
            offset,
            size: fsize,
            align: falign,
            wire,
            flags,
            doc,
        });
    }
    Ok(LayoutMeta {
        name,
        size,
        align,
        role,
        fields,
    })
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    let b = s.as_bytes();
    let n = b.len().min(0xffff);
    out.extend_from_slice(&(n as u16).to_le_bytes());
    out.extend_from_slice(&b[..n]);
}

fn write_opt_str(out: &mut Vec<u8>, s: Option<&str>) {
    match s {
        None => out.push(0),
        Some(t) => {
            out.push(1);
            write_str(out, t);
        }
    }
}

fn read_u8(bytes: &[u8], pos: &mut usize) -> Result<u8, String> {
    let b = *bytes.get(*pos).ok_or("layout meta: unexpected eof")?;
    *pos += 1;
    Ok(b)
}

fn read_u16(bytes: &[u8], pos: &mut usize) -> Result<u16, String> {
    let s = bytes
        .get(*pos..*pos + 2)
        .ok_or("layout meta: unexpected eof")?;
    *pos += 2;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, String> {
    let s = bytes
        .get(*pos..*pos + 4)
        .ok_or("layout meta: unexpected eof")?;
    *pos += 4;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_str(bytes: &[u8], pos: &mut usize) -> Result<String, String> {
    let n = read_u16(bytes, pos)? as usize;
    let s = bytes
        .get(*pos..*pos + n)
        .ok_or("layout meta: unexpected eof")?;
    *pos += n;
    Ok(String::from_utf8_lossy(s).into_owned())
}

fn read_opt_str(bytes: &[u8], pos: &mut usize) -> Result<Option<String>, String> {
    let tag = read_u8(bytes, pos)?;
    match tag {
        0 => Ok(None),
        1 => Ok(Some(read_str(bytes, pos)?)),
        _ => Err("layout meta: bad optional string tag".into()),
    }
}

// ── JSON Schema bridge ───────────────────────────────────────────────

pub fn layout_to_json_schema(meta: &LayoutMeta) -> Value {
    let mut props = Map::new();
    let mut required = Vec::new();
    for f in &meta.fields {
        // Inspect is on by default; `NO_INSPECT` opts out. `Void`/`Indirect`
        // cannot be read by offset, so they carry no inspector value.
        if f.flags.contains(FieldFlags::NO_INSPECT) {
            continue;
        }
        if matches!(f.wire, WireKind::Void | WireKind::Indirect) {
            continue;
        }
        props.insert(f.name.clone(), wire_to_json_schema(f));
        required.push(Value::String(f.name.clone()));
    }
    json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": meta.name,
        "type": "object",
        "properties": props,
        "required": required,
        "additionalProperties": false,
        "x-deerpunk-layout": {
            "size": meta.size,
            "align": meta.align,
            "format": "DPK1",
        }
    })
}

fn wire_to_json_schema(f: &FieldMeta) -> Value {
    let mut obj = Map::new();
    if let Some(d) = &f.doc {
        obj.insert("description".into(), Value::String(d.clone()));
    }
    obj.insert(
        "x-deerpunk-field".into(),
        json!({
            "id": f.id,
            "offset": f.offset,
            "size": f.size,
            "align": f.align,
            "wire": f.wire as u8,
            "flags": f.flags.bits(),
        }),
    );
    let ty = match f.wire {
        WireKind::Bool => json!({ "type": "boolean" }),
        WireKind::U8 | WireKind::U16 | WireKind::U32 | WireKind::U64 | WireKind::I32 => {
            json!({ "type": "integer" })
        }
        WireKind::F32 => json!({ "type": "number" }),
        WireKind::Vec3 => {
            json!({ "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 })
        }
        WireKind::Quat => {
            json!({ "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4 })
        }
        WireKind::Indirect => json!({ "type": "string", "description": "indirect / handle" }),
        WireKind::Bytes => {
            json!({ "type": "string", "description": "inline byte array (fixed size)" })
        }
        WireKind::Void => json!({}),
    };
    if let Some(o) = ty.as_object() {
        for (k, v) in o {
            obj.insert(k.clone(), v.clone());
        }
    }
    Value::Object(obj)
}

/// Gamelib/engine provides one [`LayoutMeta`] per `#[repr(C)]` component type.
pub trait LayoutDescribe: 'static {
    fn layout_meta() -> LayoutMeta;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str, wire: WireKind, flags: FieldFlags) -> FieldMeta {
        FieldMeta {
            id: 0,
            name: name.into(),
            offset: 0,
            size: 4,
            align: 4,
            wire,
            flags,
            doc: None,
        }
    }

    /// Inspect is on by default: a flagless field is a schema property, a
    /// `NO_INSPECT` field and unreadable wire kinds are not.
    #[test]
    fn json_schema_defaults_inspect_on_and_hides_no_inspect() {
        let meta = LayoutMeta {
            name: "TestComponent".into(),
            size: 16,
            align: 4,
            role: ComponentRole::Replicated,
            fields: vec![
                field("plain", WireKind::U32, FieldFlags::empty()),
                field("hidden", WireKind::U32, FieldFlags::NO_INSPECT),
                field("handle", WireKind::Indirect, FieldFlags::empty()),
            ],
        };
        let schema = layout_to_json_schema(&meta);
        let props = schema["properties"].as_object().unwrap();
        assert!(props.contains_key("plain"));
        assert!(!props.contains_key("hidden"));
        assert!(!props.contains_key("handle"));
    }

    /// `NO_INSPECT` (and the other flags) survive a DPK1 encode/decode round-trip.
    #[test]
    fn no_inspect_flag_survives_round_trip() {
        let meta = LayoutMeta {
            name: "TestComponent".into(),
            size: 4,
            align: 4,
            role: ComponentRole::Replicated,
            fields: vec![field(
                "secret",
                WireKind::U32,
                FieldFlags::NO_INSPECT | FieldFlags::REPLICATE_COLD,
            )],
        };
        let decoded = decode(&encode(&meta)).expect("decode");
        assert_eq!(decoded, meta);
        assert!(decoded.fields[0].flags.contains(FieldFlags::NO_INSPECT));
    }
}
