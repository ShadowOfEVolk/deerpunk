//! Engine component inspector: JSON Schema + native field dumps.

use serde_json::{json, Value};

use crate::component_inspect::NativeInspectDumpFn;
use crate::components::{
    CameraComponent, EntityName, LuaScript, Mesh3D, MultiMesh3D, NetworkBaseline, NetworkEntity,
    PointLight, PrefabId, SkinnedMesh3D, SoundEmitter, SpotLight, TransformComponent,
    UiDocumentComponent, MULTIMESH_INLINE_MASK_WORDS,
};
use crate::material::DrawMaterial;
use crate::physics::{
    ArenaColliders, CharacterController, Collider, PhysBodyHandle, RigidBody, Velocity,
};
use crate::world::{ComponentId, EntityId, World};

fn reg(
    world: &World,
    name: &str,
    component_id: ComponentId,
    schema: Value,
    dump: NativeInspectDumpFn,
) {
    if let Err(e) = world.register_native_inspect(name, component_id, schema, dump) {
        log::warn!("[inspect] register {name}: {e}");
    }
}

fn dump_transform(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let t = world
        .get::<TransformComponent>(entity, comp)
        .ok_or("TransformComponent missing")?;
    Ok(json!({
        "position": [t.position.x, t.position.y, t.position.z],
        "rotation": [t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w],
        "scale": [t.scale.x, t.scale.y, t.scale.z],
    }))
}

fn dump_camera(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let c = world
        .get::<CameraComponent>(entity, comp)
        .ok_or("CameraComponent missing")?;
    Ok(json!({
        "fov_y": c.fov_y.to_degrees(),
        "near": c.near,
        "far": c.far,
    }))
}

fn dump_character_controller(
    world: &World,
    entity: EntityId,
    comp: ComponentId,
) -> Result<Value, String> {
    let cc = world
        .get::<CharacterController>(entity, comp)
        .ok_or("CharacterController missing")?;
    Ok(json!({
        "radius": cc.radius,
        "half_height": cc.half_height,
        "step_height": cc.step_height,
        "max_slope_deg": cc.max_slope_deg,
        "flags": cc.flags,
    }))
}

fn dump_lua(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let s = world
        .get::<LuaScript>(entity, comp)
        .ok_or("LuaScript missing")?;
    Ok(json!({
        "module": s.module_str(),
    }))
}

fn dump_ui_document(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let u = world
        .get::<UiDocumentComponent>(entity, comp)
        .ok_or("UiDocumentComponent missing")?;
    Ok(json!({
        "path": u.path_str(),
        "visible": u.visible != 0,
    }))
}

fn dump_point_light(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let l = world
        .get::<PointLight>(entity, comp)
        .ok_or("PointLight missing")?;
    Ok(json!({
        "color": l.color,
        "intensity": l.intensity,
        "range": l.range,
        "flags": l.flags.0,
        "shadow_strength": l.shadow_strength,
    }))
}

fn dump_spot_light(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let l = world
        .get::<SpotLight>(entity, comp)
        .ok_or("SpotLight missing")?;
    Ok(json!({
        "color": l.color,
        "intensity": l.intensity,
        "range": l.range,
        "inner_angle": l.inner_angle,
        "outer_angle": l.outer_angle,
        "cookie": l.cookie,
        "flags": l.flags.0,
        "shadow_strength": l.shadow_strength,
    }))
}

fn dump_sound_emitter(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let s = world
        .get::<SoundEmitter>(entity, comp)
        .ok_or("SoundEmitter missing")?;
    Ok(json!({
        "event": s.event_str(),
        "volume": s.volume,
    }))
}

fn dump_network_entity(
    world: &World,
    entity: EntityId,
    comp: ComponentId,
) -> Result<Value, String> {
    let n = world
        .get::<NetworkEntity>(entity, comp)
        .ok_or("NetworkEntity missing")?;
    let mut obj = json!({
        "net_id": n.net_id,
        "hot_count": n.hot_count,
        "cold_count": n.cold_count,
    });
    let prefab = n.prefab_str();
    if !prefab.is_empty() {
        obj.as_object_mut()
            .expect("network entity dump object")
            .insert("prefab".into(), json!(prefab));
    }
    Ok(obj)
}

fn dump_network_baseline(
    world: &World,
    entity: EntityId,
    comp: ComponentId,
) -> Result<Value, String> {
    let b = world
        .get::<NetworkBaseline>(entity, comp)
        .ok_or("NetworkBaseline missing")?;
    let count = (b.count as usize).min(b.entries.len());
    let entries: Vec<Value> = b.entries[..count]
        .iter()
        .map(|e| {
            json!({
                "path": e.path,
                "kind": e.kind,
                "vec": e.vec,
                "num": e.num,
            })
        })
        .collect();
    Ok(json!({
        "generation": b.generation,
        "count": b.count,
        "entries": entries,
    }))
}

fn dump_mesh3d(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let m = world.get::<Mesh3D>(entity, comp).ok_or("Mesh3D missing")?;
    Ok(json!({
        "uri": m.uri_str(),
        "mesh_handle": m.mesh.0,
        "mesh_valid": m.mesh.is_valid(),
    }))
}

fn dump_skinned_mesh3d(
    world: &World,
    entity: EntityId,
    comp: ComponentId,
) -> Result<Value, String> {
    let m = world
        .get::<SkinnedMesh3D>(entity, comp)
        .ok_or("SkinnedMesh3D missing")?;
    Ok(json!({
        "bone_buffer": m.bone_buffer,
    }))
}

fn dump_draw_material(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let dm = world
        .get::<DrawMaterial>(entity, comp)
        .ok_or("DrawMaterial missing")?;
    Ok(json!({
        "uri": dm.uri_str(),
        "material_handle": dm.handle.0,
        "material_valid": !dm.handle.is_none(),
    }))
}
fn dump_entity_name(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let n = world
        .get::<EntityName>(entity, comp)
        .ok_or("EntityName missing")?;
    Ok(json!({ "name": n.as_str() }))
}

fn dump_rigid_body(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let rb = world
        .get::<RigidBody>(entity, comp)
        .ok_or("RigidBody missing")?;
    let body_type = match rb.body_type {
        0 => "static",
        1 => "dynamic",
        2 => "kinematic",
        _ => "unknown",
    };
    Ok(json!({
        "body_type": body_type,
        "gravity_scale": rb.gravity_scale,
        "linear_damping": rb.linear_damping,
        "angular_damping": rb.angular_damping,
        "ccd": rb.ccd_enabled != 0,
        "can_sleep": rb.can_sleep != 0,
    }))
}

fn dump_collider(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let c = world
        .get::<Collider>(entity, comp)
        .ok_or("Collider missing")?;
    let shapes: Vec<Value> = c.shapes[..c.shape_count.min(4) as usize]
        .iter()
        .map(|s| {
            let pos = json!([s.local_pos[0], s.local_pos[1], s.local_pos[2]]);
            match s.kind {
                1 => json!({ "box": [s.params[0], s.params[1], s.params[2]], "pos": pos }),
                2 => json!({ "ball": s.params[0], "pos": pos }),
                3 => json!({ "capsule": { "half_height": s.params[0], "radius": s.params[1] }, "pos": pos }),
                _ => json!({ "unknown": s.kind }),
            }
        })
        .collect();
    Ok(json!({
        "shapes": shapes,
        "shape_count": c.shape_count,
        "category_bits": format!("0x{:08X}", c.category_bits),
        "mask_bits": format!("0x{:08X}", c.mask_bits),
        "friction": c.friction,
        "restitution": c.restitution,
        "density": c.density,
        "sensor": c.sensor != 0,
    }))
}

fn dump_arena_colliders(
    world: &World,
    entity: EntityId,
    comp: ComponentId,
) -> Result<Value, String> {
    let a = world
        .get::<ArenaColliders>(entity, comp)
        .ok_or("ArenaColliders missing")?;
    let count = (a.count as usize).min(a.entries.len());
    let entries: Vec<Value> = a.entries[..count]
        .iter()
        .map(|e| {
            json!({
                "parts": e.parts,
                "category_bits": e.category_bits,
                "mask_bits": e.mask_bits,
                "friction": e.friction,
                "restitution": e.restitution,
                "mass": e.mass,
                "contact_skin": e.contact_skin,
                "restitution_combine": e.restitution_combine,
            })
        })
        .collect();
    Ok(json!({ "count": a.count, "entries": entries }))
}

fn dump_velocity(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let v = world
        .get::<Velocity>(entity, comp)
        .ok_or("Velocity missing")?;
    Ok(json!({
        "linear": [v.linear[0], v.linear[1], v.linear[2]],
        "angular": [v.angular[0], v.angular[1], v.angular[2]],
    }))
}

fn dump_phys_body_handle(
    world: &World,
    entity: EntityId,
    comp: ComponentId,
) -> Result<Value, String> {
    let h = world
        .get::<PhysBodyHandle>(entity, comp)
        .ok_or("PhysBodyHandle missing")?;
    Ok(json!({
        "handle": h.0,
        "index": (h.0 as u32) as u64,
        "generation": (h.0 >> 32) as u32,
    }))
}

fn dump_multi_mesh_3d(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let ptr = world.get_raw(entity, comp);
    if ptr.is_null() {
        return Err("MultiMesh3D missing".into());
    }
    // SAFETY: registered with this exact layout (size 64, align 8); the
    // entity owns the bytes for the read.
    let m = unsafe { &*(ptr as *const MultiMesh3D) };
    // Pointer-form mask words are caller-owned per the component's lifetime
    // contract — valid exactly while the component is installed, which is
    // the only case this dump runs in (same trust level as the scene-sync
    // slot build reading the same words).
    let words = unsafe { m.mask_words_slice() };
    let groups = m.group_count as u64;
    let mut visible: u64 = 0;
    for (i, &w) in words.iter().enumerate() {
        let base = (i as u64) * 64;
        if base >= groups {
            break;
        }
        let bits = 64u64.min(groups - base);
        let mask = if bits == 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        visible += (w & mask).count_ones() as u64;
    }
    Ok(json!({
        "mesh": m.mesh.0,
        "mesh_valid": m.mesh.is_valid(),
        "group_count": m.group_count,
        "mask_words": m.mask_words,
        "mask_pointer_form": m.mask_words > MULTIMESH_INLINE_MASK_WORDS,
        "mask_words_hex": words.iter().map(|w| format!("0x{w:016X}")).collect::<Vec<_>>(),
        "visible_groups": visible,
        "hidden_groups": groups.saturating_sub(visible),
        "layer_mask": m.layer_mask,
    }))
}

fn dump_prefab_id(world: &World, entity: EntityId, comp: ComponentId) -> Result<Value, String> {
    let p = world
        .get::<PrefabId>(entity, comp)
        .ok_or("PrefabId missing")?;
    Ok(json!({ "id": p.id }))
}

pub fn register_engine_component_inspect(world: &World) {
    let id = world.component_init::<EntityName>();
    reg(
        world,
        "EntityName",
        id,
        json!({
            "type": "object",
            "properties": {
                "name": { "type": "string" },
            }
        }),
        dump_entity_name,
    );

    let id = world.component_init::<TransformComponent>();
    reg(
        world,
        "TransformComponent",
        id,
        json!({
            "type": "object",
            "properties": {
                "position": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                "rotation": { "type": "array", "items": { "type": "number" }, "minItems": 4, "maxItems": 4 },
                "scale": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
            }
        }),
        dump_transform,
    );

    let id = world.component_init::<CameraComponent>();
    reg(
        world,
        "CameraComponent",
        id,
        json!({
            "type": "object",
            "properties": {
                "fov_y": { "type": "number" },
                "near": { "type": "number" },
                "far": { "type": "number" },
            }
        }),
        dump_camera,
    );

    let id = world.component_init::<RigidBody>();
    reg(
        world,
        "RigidBody",
        id,
        json!({
            "type": "object",
            "properties": {
                "body_type": { "type": "string" },
                "gravity_scale": { "type": "number" },
                "linear_damping": { "type": "number" },
                "angular_damping": { "type": "number" },
                "ccd": { "type": "boolean" },
                "can_sleep": { "type": "boolean" },
            }
        }),
        dump_rigid_body,
    );

    let id = world.component_init::<Collider>();
    reg(
        world,
        "Collider",
        id,
        json!({
            "type": "object",
            "properties": {
                "shapes": { "type": "array" },
                "shape_count": { "type": "integer" },
                "category_bits": { "type": "string" },
                "mask_bits": { "type": "string" },
                "friction": { "type": "number" },
                "restitution": { "type": "number" },
                "density": { "type": "number" },
                "sensor": { "type": "boolean" },
            }
        }),
        dump_collider,
    );

    let id = world.component_init::<Velocity>();
    reg(
        world,
        "Velocity",
        id,
        json!({
            "type": "object",
            "properties": {
                "linear": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
                "angular": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3 },
            }
        }),
        dump_velocity,
    );

    let id = world.component_init::<PhysBodyHandle>();
    reg(
        world,
        "PhysBodyHandle",
        id,
        json!({
            "type": "object",
            "properties": {
                "handle": { "type": "integer" },
                "index": { "type": "integer" },
                "generation": { "type": "integer" },
            }
        }),
        dump_phys_body_handle,
    );

    let id = world.component_init::<CharacterController>();
    reg(
        world,
        "CharacterController",
        id,
        json!({ "type": "object" }),
        dump_character_controller,
    );

    let id = world.component_init::<LuaScript>();
    reg(
        world,
        "lua",
        id,
        json!({
            "type": "object",
            "properties": {
                "module": { "type": "string" },
            }
        }),
        dump_lua,
    );
    reg(
        world,
        "LuaScript",
        id,
        json!({ "type": "object" }),
        dump_lua,
    );

    let id = world.component_init::<UiDocumentComponent>();
    reg(
        world,
        "UiDocumentComponent",
        id,
        json!({ "type": "object" }),
        dump_ui_document,
    );

    let id = world.component_init::<PointLight>();
    reg(
        world,
        "PointLight",
        id,
        json!({ "type": "object" }),
        dump_point_light,
    );

    let id = world.component_init::<SpotLight>();
    reg(
        world,
        "SpotLight",
        id,
        json!({ "type": "object" }),
        dump_spot_light,
    );

    let id = world.component_init::<SoundEmitter>();
    reg(
        world,
        "SoundEmitter",
        id,
        json!({ "type": "object" }),
        dump_sound_emitter,
    );

    let id = world.component_init::<NetworkEntity>();
    reg(
        world,
        "NetworkEntity",
        id,
        json!({ "type": "object" }),
        dump_network_entity,
    );

    let id = world.component_init::<ArenaColliders>();
    reg(
        world,
        "ArenaColliders",
        id,
        json!({
            "type": "object",
            "properties": {
                "count": { "type": "integer" },
                "entries": { "type": "array" },
            }
        }),
        dump_arena_colliders,
    );

    let id = world.component_init::<NetworkBaseline>();
    reg(
        world,
        "NetworkBaseline",
        id,
        json!({
            "type": "object",
            "properties": {
                "generation": { "type": "integer" },
                "count": { "type": "integer" },
                "entries": { "type": "array" },
            }
        }),
        dump_network_baseline,
    );

    let id = world.component_init::<PrefabId>();
    reg(
        world,
        "PrefabId",
        id,
        json!({
            "type": "object",
            "properties": {
                "id": { "type": "integer" },
            }
        }),
        dump_prefab_id,
    );

    let id = world.component_init::<Mesh3D>();
    reg(
        world,
        "Mesh3D",
        id,
        json!({
            "type": "object",
            "properties": {
                "uri": { "type": "string" },
                "mesh_handle": { "type": "integer" },
                "mesh_valid": { "type": "boolean" },
            }
        }),
        dump_mesh3d,
    );

    let id = world.component_init::<SkinnedMesh3D>();
    reg(
        world,
        "SkinnedMesh3D",
        id,
        json!({ "type": "object" }),
        dump_skinned_mesh3d,
    );

    let id = world.component_init::<DrawMaterial>();
    reg(
        world,
        "DrawMaterial",
        id,
        json!({
            "type": "object",
            "properties": {
                "uri": { "type": "string" },
                "material_handle": { "type": "integer" },
            }
        }),
        dump_draw_material,
    );

    let id = world.component_init::<MultiMesh3D>();
    reg(
        world,
        "MultiMesh3D",
        id,
        json!({
            "type": "object",
            "properties": {
                "mesh": { "type": "integer" },
                "mesh_valid": { "type": "boolean" },
                "group_count": { "type": "integer" },
                "mask_words": { "type": "integer" },
                "mask_pointer_form": { "type": "boolean" },
                "mask_words_hex": { "type": "array", "items": { "type": "string" } },
                "visible_groups": { "type": "integer" },
                "hidden_groups": { "type": "integer" },
            }
        }),
        dump_multi_mesh_3d,
    );
}
