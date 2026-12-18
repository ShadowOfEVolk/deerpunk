//! Inspector: JSON Schema (CBOR at register) + field dump (CBOR on read).

use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Mutex;

use serde_json::{json, Map, Value};

use crate::layout_meta::{FieldFlags, FieldMeta, LayoutMeta, WireKind};
use crate::prefab::{value_from_cbor, value_to_cbor};
use crate::world::{ComponentId, EntityId, World};

pub use deerpunk_engine_ffi::ComponentInspectDumpFn;

pub type NativeInspectDumpFn = fn(&World, EntityId, ComponentId) -> Result<Value, String>;

#[derive(Clone)]
enum InspectDumpKind {
    Native(NativeInspectDumpFn),
    Ffi {
        user: *mut c_void,
        dump: ComponentInspectDumpFn,
    },
}

#[derive(Clone)]
pub struct ComponentInspectMeta {
    pub component_id: ComponentId,
    /// JSON Schema (decoded from registration CBOR).
    pub schema: Value,
    kind: InspectDumpKind,
}

pub struct ComponentInspectRegistry {
    by_name: Mutex<HashMap<String, ComponentInspectMeta>>,
}

impl Default for ComponentInspectRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ComponentInspectRegistry {
    pub fn new() -> Self {
        Self {
            by_name: Mutex::new(HashMap::new()),
        }
    }

    pub fn register_native(
        &self,
        name: &str,
        component_id: ComponentId,
        schema_cbor: &[u8],
        dump: NativeInspectDumpFn,
    ) -> Result<(), String> {
        let schema = if schema_cbor.is_empty() {
            Value::Null
        } else {
            value_from_cbor(schema_cbor)?
        };
        let mut map = self
            .by_name
            .lock()
            .map_err(|_| "inspect registry lock poisoned".to_string())?;
        map.insert(
            name.to_string(),
            ComponentInspectMeta {
                component_id,
                schema,
                kind: InspectDumpKind::Native(dump),
            },
        );
        Ok(())
    }

    pub fn register_ffi(
        &self,
        name: &str,
        component_id: ComponentId,
        schema_cbor: &[u8],
        user: *mut c_void,
        dump: ComponentInspectDumpFn,
    ) -> Result<(), String> {
        if dump as usize == 0 {
            return Ok(());
        }
        let schema = if schema_cbor.is_empty() {
            Value::Null
        } else {
            value_from_cbor(schema_cbor)?
        };
        let mut map = self
            .by_name
            .lock()
            .map_err(|_| "inspect registry lock poisoned".to_string())?;
        map.insert(
            name.to_string(),
            ComponentInspectMeta {
                component_id,
                schema,
                kind: InspectDumpKind::Ffi { user, dump },
            },
        );
        Ok(())
    }

    pub fn get(&self, name: &str) -> Option<ComponentInspectMeta> {
        let base = name.rsplit('.').next().unwrap_or(name);
        let map = self.by_name.lock().ok()?;
        map.get(base).cloned()
    }

    pub fn contains(&self, name: &str) -> bool {
        // Entity listings need membership only, not a copy of the JSON schema.
        let base = name.rsplit('.').next().unwrap_or(name);
        self.by_name.lock().is_ok_and(|map| map.contains_key(base))
    }

    pub fn dump(
        &self,
        world: &World,
        entity: EntityId,
        component_slug: &str,
    ) -> Option<(Value, Value)> {
        let meta = self.get(component_slug)?;
        if !world.has(entity, meta.component_id) {
            return None;
        }
        let data = match meta.kind {
            InspectDumpKind::Native(dump) => dump(world, entity, meta.component_id).ok()?,
            InspectDumpKind::Ffi { user, dump } => {
                let mut buf = vec![0u8; 65536];
                let n = dump(user, entity, meta.component_id, buf.as_mut_ptr(), buf.len());
                if n < 0 {
                    return None;
                }
                buf.truncate(n as usize);
                value_from_cbor(&buf).ok()?
            }
        };
        Some((meta.schema, data))
    }
}

pub fn schema_cbor(schema: &Value) -> Result<Vec<u8>, String> {
    value_to_cbor(schema)
}

/// Read every inspectable field of `layout` off `entity` as `{ name: value }`.
///
/// `None` when this world has no component registered under `layout.name` or
/// the entity does not carry it. `NO_INSPECT` fields and wire kinds that cannot
/// be read by offset (`Void`, `Indirect`) are omitted.
pub fn layout_field_values(world: &World, entity: EntityId, layout: &LayoutMeta) -> Option<Value> {
    let component_id = world.component_lookup(&layout.name)?;
    if !world.has(entity, component_id) {
        return None;
    }
    // The layout is keyed by name and may have been overwritten by a later
    // registration (reloaded DLL, drifted hand-built layout) while flecs
    // resolves the id from the first registration of the symbol. Never read
    // past the storage actually registered in this world.
    let registered_size = world.component_size(component_id)?;
    let base = world.get_raw(entity, component_id);
    if base.is_null() {
        return None;
    }
    let mut values = Map::new();
    for field in &layout.fields {
        if field.flags.contains(FieldFlags::NO_INSPECT) {
            continue;
        }
        if field.offset as usize + field.size as usize > registered_size {
            continue;
        }
        if let Some(value) = read_field_json(base, field) {
            values.insert(field.name.clone(), value);
        }
    }
    Some(Value::Object(values))
}

/// Read one layout field by offset as a JSON value. `Void`/`Indirect` cannot
/// be read by offset and yield `None`.
fn read_field_json(base: *const c_void, field: &FieldMeta) -> Option<Value> {
    let p = unsafe { base.add(field.offset as usize) };
    Some(match field.wire {
        WireKind::Bool => Value::Bool(unsafe { *(p as *const u8) } != 0),
        WireKind::U8 => json!(unsafe { *(p as *const u8) }),
        WireKind::U16 => json!(unsafe { *(p as *const u16) }),
        WireKind::U32 => json!(unsafe { *(p as *const u32) }),
        WireKind::I32 => json!(unsafe { *(p as *const i32) }),
        WireKind::U64 => json!(unsafe { *(p as *const u64) }),
        WireKind::F32 => {
            let v = unsafe { *(p as *const f32) };
            if v.is_finite() {
                json!(v as f64)
            } else {
                Value::Null
            }
        }
        WireKind::Vec3 => {
            let mut v = [0f32; 3];
            for (i, e) in v.iter_mut().enumerate() {
                *e = unsafe { *(p.add(i * 4) as *const f32) };
            }
            json!(v)
        }
        WireKind::Quat => {
            let mut v = [0f32; 4];
            for (i, e) in v.iter_mut().enumerate() {
                *e = unsafe { *(p.add(i * 4) as *const f32) };
            }
            json!(v)
        }
        WireKind::Bytes => {
            let bytes = unsafe { std::slice::from_raw_parts(p as *const u8, field.size as usize) };
            let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
            Value::String(String::from_utf8_lossy(&bytes[..end]).into_owned())
        }
        WireKind::Void | WireKind::Indirect => return None,
    })
}
