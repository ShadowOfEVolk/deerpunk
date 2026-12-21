use std::path::Path;

use crate::components::{
    CameraComponent, LuaScript, NetworkEntity, PointLight, SoundEmitter, SpotLight,
    TransformComponent, UiDocumentComponent,
};
use crate::network::field_path::NetFieldId;
use crate::physics::CharacterController;
use crate::resource::{MeshRegistry, ResourceManager};
use crate::world::{EntityId, World};
use glam::{Quat, Vec3};
use serde_json::Value;

fn network_paths(value: &Value, key: &str, dst: &mut [u32]) -> Result<u8, String> {
    let Some(fields) = value.get(key) else {
        return Ok(0);
    };
    let fields = fields
        .as_array()
        .ok_or_else(|| format!("NetworkEntity.{key} must be an array"))?;
    if fields.len() > dst.len() {
        return Err(format!(
            "NetworkEntity.{key} has {} fields, maximum is {}",
            fields.len(),
            dst.len()
        ));
    }
    for (field, slot) in fields.iter().zip(dst) {
        let path = field
            .as_str()
            .ok_or_else(|| format!("NetworkEntity.{key} entry must be string"))?;
        *slot = NetFieldId::parse(path)
            .ok_or_else(|| format!("NetworkEntity.{key} unknown path: {path}"))?
            .as_u32();
    }
    Ok(fields.len() as u8)
}

pub(super) fn network_entity(value: &Value) -> Result<NetworkEntity, String> {
    let dormant = value
        .get("dormant")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut net = NetworkEntity::from_prefab_paths(&[], &[], dormant);
    net.hot_count = network_paths(value, "hot", &mut net.hot)?;
    net.cold_count = network_paths(value, "cold", &mut net.cold)?;
    net.set_interp_opt_out(
        value.get("interpolate").and_then(Value::as_bool) == Some(false),
    );
    Ok(net)
}

#[test]
fn network_entity_rejects_overflow_instead_of_losing_updates() {
    let net = NetworkEntity::default();
    for (key, limit) in [("hot", net.hot.len()), ("cold", net.cold.len())] {
        let mut value = serde_json::json!({});
        value[key] = serde_json::json!(vec!["TransformComponent.position"; limit]);
        assert!(network_entity(&value).is_ok());
        value[key]
            .as_array_mut()
            .unwrap()
            .push(serde_json::json!("TransformComponent.rotation"));
        assert!(network_entity(&value).is_err());
    }
}

pub fn apply_component(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    name: &str,
    value: &Value,
) -> Result<(), String> {
    match name {
        "UiDocumentComponent" => {
            let path = value
                .get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "UiDocumentComponent.path missing".to_string())?;
            let visible = value
                .get("visible")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let mut comp = UiDocumentComponent::new(path);
            comp.visible = if visible { 1 } else { 0 };
            let id = world.component_init::<UiDocumentComponent>();
            world.set(entity, id, comp);
            Ok(())
        }
        "TransformComponent" => {
            let pos = read_vec3(value.get("position")).unwrap_or(Vec3::ZERO);
            let scale = read_vec3(value.get("scale")).unwrap_or(Vec3::ONE);
            let t = TransformComponent {
                position: pos,
                rotation: Quat::IDENTITY,
                scale,
            };
            let id = world.component_init::<TransformComponent>();
            world.set(entity, id, t);
            Ok(())
        }
        "CameraComponent" => {
            let mut cam = CameraComponent::default();
            if let Some(fov) = value.get("fov_y").and_then(|v| v.as_f64()) {
                // degrees in prefab → radians
                cam.fov_y = (fov as f32).to_radians();
            }
            if let Some(n) = value.get("near").and_then(|v| v.as_f64()) {
                cam.near = n as f32;
            }
            if let Some(f) = value.get("far").and_then(|v| v.as_f64()) {
                cam.far = f as f32;
            }
            let id = world.component_init::<CameraComponent>();
            world.set(entity, id, cam);
            Ok(())
        }
        "ViewCamera" | "ViewCameraTag" => {
            // Legacy prefab marker: lens comes from the `Camera` component block.
            Ok(())
        }
        "CharacterController" => {
            let mut cc = CharacterController::hl_standing();
            if let Some(r) = value.get("radius").and_then(|v| v.as_f64()) {
                cc.radius = r as f32;
            }
            if let Some(h) = value.get("half_height").and_then(|v| v.as_f64()) {
                cc.half_height = h as f32;
            }
            if let Some(s) = value.get("step_height").and_then(|v| v.as_f64()) {
                cc.step_height = s as f32;
            }
            if let Some(s) = value.get("max_slope_deg").and_then(|v| v.as_f64()) {
                cc.max_slope_deg = s as f32;
            }
            if let Some(f) = value.get("flags").and_then(|v| v.as_u64()) {
                cc.flags = f as u32;
            }
            if value
                .get("manual_move")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                cc.set_manual_move(true);
            }
            if value
                .get("noclip")
                .and_then(|v| v.as_bool())
                .unwrap_or(false)
            {
                cc.set_noclip(true);
            }
            let id = world.component_init::<CharacterController>();
            world.set(entity, id, cc);
            Ok(())
        }
        "SoundEmitter" => {
            let event = value.get("event").and_then(|v| v.as_str()).unwrap_or("");
            let volume = value.get("volume").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
            let autoplay = value
                .get("autoplay")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            let id = world.component_init::<SoundEmitter>();
            world.set(entity, id, SoundEmitter::new(event, volume, autoplay));
            Ok(())
        }
        // Prefab-declared Luau module (server attaches after map load).
        "lua" => {
            let module = value
                .get("module")
                .and_then(|v| v.as_str())
                .ok_or_else(|| "lua.module missing".to_string())?;
            let id = world.component_init::<LuaScript>();
            world.set(entity, id, LuaScript::new(module));
            Ok(())
        }
        "Mesh3D" => {
            let uri = value
                .get("uri")
                .or_else(|| value.get("mesh"))
                .and_then(|v| v.as_str())
                .unwrap_or("cube");
            let mesh_id = world.component_init::<crate::components::Mesh3D>();
            world.set(entity, mesh_id, crate::components::Mesh3D::with_uri(uri));
            Ok(())
        }
        "DrawMaterial" => {
            let uri = value
                .get("uri")
                .or_else(|| value.get("material"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            crate::scene::set_draw_material_uri(world, entity, uri);
            Ok(())
        }
        "PointLight" => {
            let mut light = PointLight::default();
            if let Some(c) = value.get("color").and_then(|v| v.as_array()) {
                if c.len() >= 3 {
                    light.color = [
                        c[0].as_f64().unwrap_or(1.0) as f32,
                        c[1].as_f64().unwrap_or(0.9) as f32,
                        c[2].as_f64().unwrap_or(0.55) as f32,
                    ];
                }
            }
            if let Some(i) = value.get("intensity").and_then(|v| v.as_f64()) {
                light.intensity = i as f32;
            }
            if let Some(r) = value.get("range").and_then(|v| v.as_f64()) {
                light.range = (r as f32).max(1.0);
            }
            if let Some(f) = value.get("flags").and_then(|v| v.as_u64()) {
                light.flags = crate::components::LightFlags(f as u32);
            }
            if let Some(s) = value.get("shadow_strength").and_then(|v| v.as_f64()) {
                light.shadow_strength = (s as f32).clamp(0.0, 1.0);
            }
            let id = world.component_init::<PointLight>();
            world.set(entity, id, light);
            Ok(())
        }
        "SpotLight" => {
            let mut light = SpotLight::default();
            if let Some(c) = value.get("color").and_then(|v| v.as_array()) {
                if c.len() >= 3 {
                    light.color = [
                        c[0].as_f64().unwrap_or(1.0) as f32,
                        c[1].as_f64().unwrap_or(0.95) as f32,
                        c[2].as_f64().unwrap_or(0.85) as f32,
                    ];
                }
            }
            if let Some(i) = value.get("intensity").and_then(|v| v.as_f64()) {
                light.intensity = i as f32;
            }
            if let Some(r) = value.get("range").and_then(|v| v.as_f64()) {
                light.range = (r as f32).max(1.0);
            }
            // Prefab cone angles are authored in degrees (screen-facing value);
            // the component stores radians.
            if let Some(a) = value.get("inner_angle").and_then(|v| v.as_f64()) {
                light.inner_angle = (a as f32).to_radians();
            }
            if let Some(a) = value.get("outer_angle").and_then(|v| v.as_f64()) {
                light.outer_angle = (a as f32).to_radians();
            }
            if let Some(f) = value.get("flags").and_then(|v| v.as_u64()) {
                light.flags = crate::components::LightFlags(f as u32);
            }
            if let Some(s) = value.get("shadow_strength").and_then(|v| v.as_f64()) {
                light.shadow_strength = (s as f32).clamp(0.0, 1.0);
            }
            let id = world.component_init::<SpotLight>();
            world.set(entity, id, light);
            Ok(())
        }
        "NetworkEntity" => {
            let ne = network_entity(value)?;
            let id = world.component_init::<NetworkEntity>();
            world.set(entity, id, ne);
            Ok(())
        }
        other => Err(format!("unknown component in prefab/scene: {other}")),
    }
}

/// Gamelib-registered applier first, then built-in engine prefab apply.
pub fn apply_prefab_component_value(
    world: &World,
    meshes: &mut MeshRegistry,
    gamedir: &Path,
    resources: &ResourceManager,
    entity: EntityId,
    comp_name: &str,
    value: &Value,
) -> Result<(), String> {
    match world.try_prefab_apply_registered(meshes, gamedir, resources, entity, comp_name, value) {
        Ok(true) => Ok(()),
        Ok(false) => apply_component(world, meshes, gamedir, resources, entity, comp_name, value),
        Err(e) => Err(e),
    }
}

fn read_vec3(v: Option<&Value>) -> Option<Vec3> {
    let a = v?.as_array()?;
    if a.len() < 3 {
        return None;
    }
    Some(Vec3::new(
        a[0].as_f64()? as f32,
        a[1].as_f64()? as f32,
        a[2].as_f64()? as f32,
    ))
}
