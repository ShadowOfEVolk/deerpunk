//! Built-in prefab appliers (engine). Registered on server/client world init.

use std::path::Path;

use crate::components::{
    CameraComponent, LuaScript, Mesh3D, NetworkEntity, PendingAlbedoAtlas, PointLight,
    SimpleEntity, SoundEmitter, SpotLight, Sprite3D, SpriteDepth, SpriteSizeMode,
    TransformComponent, UiDocumentComponent,
};
use crate::network::field_path::NetFieldId;
use crate::network::net_field::register_engine_layout_net_fields;
use crate::physics::{
    categories, CharacterController, Collider, ColliderShapeDesc, RigidBody, SHAPE_DESC_KIND_BALL,
    SHAPE_DESC_KIND_BOX, SHAPE_DESC_KIND_CAPSULE,
};
use crate::resource::{path_to_file_uri, MeshRegistry, ResourceManager};
use crate::world::{ComponentId, EntityId, NativePrefabApplyFn, World};
use glam::{Quat, Vec3};
use serde_json::Value;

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

fn apply_ui_document(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let path = value
        .get("path")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "UiDocumentComponent.path missing".to_string())?;
    let visible = value
        .get("visible")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let mut comp_val = UiDocumentComponent::new(path);
    comp_val.visible = if visible { 1 } else { 0 };
    world.set(entity, comp, comp_val);
    Ok(())
}

fn apply_transform(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let pos = read_vec3(value.get("position")).unwrap_or(Vec3::ZERO);
    let scale = read_vec3(value.get("scale")).unwrap_or(Vec3::ONE);
    world.set(
        entity,
        comp,
        TransformComponent {
            position: pos,
            rotation: Quat::IDENTITY,
            scale,
        },
    );
    Ok(())
}

fn apply_camera(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let mut cam = CameraComponent::default();
    if let Some(fov) = value.get("fov_y").and_then(|v| v.as_f64()) {
        cam.fov_y = (fov as f32).to_radians();
    }
    if let Some(n) = value.get("near").and_then(|v| v.as_f64()) {
        cam.near = n as f32;
    }
    if let Some(f) = value.get("far").and_then(|v| v.as_f64()) {
        cam.far = f as f32;
    }
    world.set(entity, comp, cam);
    Ok(())
}

fn apply_character_controller(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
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
    world.set(entity, comp, cc);
    Ok(())
}

/// Map a prefab category name to its collision bit. `None` = unknown name.
fn prefab_category_bit(name: &str) -> Option<u32> {
    match name {
        "terrain" => Some(categories::TERRAIN),
        "tank" => Some(categories::TANK),
        "projectile" => Some(categories::PROJECTILE),
        "sensor" => Some(categories::SENSOR),
        "player" => Some(categories::PLAYER),
        _ => None,
    }
}

/// OR together category bits from a JSON array of names. Hard error on
/// unknown names / non-string entries.
fn parse_category_bits(v: &Value, key: &str) -> Result<u32, String> {
    let arr = v
        .as_array()
        .ok_or_else(|| format!("Collider.{key} must be an array of names"))?;
    let mut bits = 0u32;
    for item in arr {
        let Some(s) = item.as_str() else {
            return Err(format!("Collider.{key} entry must be a string"));
        };
        let bit = prefab_category_bit(s)
            .ok_or_else(|| format!("Collider.{key} unknown category: {s}"))?;
        bits |= bit;
    }
    Ok(bits)
}

fn apply_rigid_body(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let body_type = match value.get("type").and_then(|v| v.as_str()) {
        Some("static") => 0,
        Some("dynamic") => 1,
        Some("kinematic") => 2,
        Some(other) => return Err(format!("RigidBody.type unsupported: {other}")),
        None => return Err("RigidBody.type missing (static|dynamic|kinematic)".to_string()),
    };
    let rb = RigidBody {
        body_type,
        gravity_scale: value
            .get("gravity_scale")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0) as f32,
        linear_damping: value
            .get("linear_damping")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32,
        angular_damping: value
            .get("angular_damping")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32,
        ccd_enabled: u32::from(value.get("ccd").and_then(|v| v.as_bool()).unwrap_or(false)),
        can_sleep: u32::from(
            value
                .get("can_sleep")
                .and_then(|v| v.as_bool())
                .unwrap_or(true),
        ),
    };
    world.set(entity, comp, rb);
    Ok(())
}

/// Parse one prefab shape entry into a `ColliderShapeDesc`. Hard error on
/// unsupported kinds / missing params.
fn parse_collider_shape(v: &Value) -> Result<ColliderShapeDesc, String> {
    if let Some(half_extents) = v.get("box") {
        let he = read_vec3(Some(half_extents))
            .ok_or_else(|| "Collider.shapes.box requires half_extents [x,y,z]".to_string())?;
        return Ok(ColliderShapeDesc {
            kind: SHAPE_DESC_KIND_BOX,
            params: [he.x, he.y, he.z, 0.0],
            local_pos: [0.0; 3],
        });
    }
    if let Some(radius) = v.get("ball").and_then(|v| v.as_f64()) {
        return Ok(ColliderShapeDesc {
            kind: SHAPE_DESC_KIND_BALL,
            params: [radius as f32, 0.0, 0.0, 0.0],
            local_pos: [0.0; 3],
        });
    }
    if let Some(capsule) = v.get("capsule") {
        let hh = capsule
            .get("half_height")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| "Collider.shapes.capsule requires half_height".to_string())?;
        let r = capsule
            .get("radius")
            .and_then(|v| v.as_f64())
            .ok_or_else(|| "Collider.shapes.capsule requires radius".to_string())?;
        return Ok(ColliderShapeDesc {
            kind: SHAPE_DESC_KIND_CAPSULE,
            params: [hh as f32, r as f32, 0.0, 0.0],
            local_pos: [0.0; 3],
        });
    }
    Err(
        "Collider.shapes entry must be {\"box\":[x,y,z]}, {\"ball\":r} or {\"capsule\":{...}}"
            .to_string(),
    )
}

fn apply_collider(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let shapes_json = value
        .get("shapes")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Collider.shapes missing (1..=4 shape entries)".to_string())?;
    if shapes_json.is_empty() || shapes_json.len() > 4 {
        return Err(format!(
            "Collider.shapes must contain 1..=4 entries, got {}",
            shapes_json.len()
        ));
    }
    let mut shapes = [ColliderShapeDesc {
        kind: SHAPE_DESC_KIND_BOX,
        params: [0.0; 4],
        local_pos: [0.0; 3],
    }; 4];
    for (i, sv) in shapes_json.iter().enumerate() {
        let mut desc = parse_collider_shape(sv)?;
        if let Some(pos) = read_vec3(sv.get("pos")) {
            desc.local_pos = [pos.x, pos.y, pos.z];
        }
        shapes[i] = desc;
    }
    let collider = Collider {
        shapes,
        shape_count: shapes_json.len() as u32,
        category_bits: match value.get("categories") {
            Some(v) => parse_category_bits(v, "categories")?,
            None => 0,
        },
        mask_bits: match value.get("masks") {
            Some(v) => parse_category_bits(v, "masks")?,
            None => 0xFFFF,
        },
        friction: value
            .get("friction")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.5) as f32,
        restitution: value
            .get("restitution")
            .and_then(|v| v.as_f64())
            .unwrap_or(0.0) as f32,
        density: value.get("density").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32,
        sensor: u32::from(
            value
                .get("sensor")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        ),
    };
    world.set(entity, comp, collider);
    Ok(())
}

fn apply_sound_emitter(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let event = value.get("event").and_then(|v| v.as_str()).unwrap_or("");
    let volume = value.get("volume").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let autoplay = value
        .get("autoplay")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    world.set(entity, comp, SoundEmitter::new(event, volume, autoplay));
    Ok(())
}

fn apply_lua_script(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let module = value
        .get("module")
        .and_then(|v| v.as_str())
        .ok_or_else(|| "lua.module missing".to_string())?;
    world.set(entity, comp, LuaScript::new(module));
    Ok(())
}

fn apply_mesh3d(
    world: &World,
    meshes: &mut MeshRegistry,
    gamedir: &Path,
    resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let kind = value
        .get("mesh")
        .or_else(|| value.get("uri"))
        .and_then(|v| v.as_str())
        .unwrap_or("cube");
    let uri = normalize_mesh_prefab_uri(gamedir, kind)?;
    world.set(entity, comp, Mesh3D::with_uri(&uri));
    if let Some(obj_path) = obj_path_for_mesh_uri(gamedir, kind) {
        if let Some(img) = crate::resource::obj::load_obj_diffuse_albedo(&obj_path) {
            let pending_id = world.component_init::<PendingAlbedoAtlas>();
            world.set(entity, pending_id, PendingAlbedoAtlas::new(img));
        }
    }
    let _ = meshes;
    let _ = resources;
    Ok(())
}

fn normalize_mesh_prefab_uri(gamedir: &Path, kind: &str) -> Result<String, String> {
    if kind.is_empty() || kind == "cube" {
        return Ok("cube".into());
    }
    if kind == "quad" {
        return Ok("quad".into());
    }
    if kind.starts_with("file://") {
        return Ok(kind.to_string());
    }
    if kind.ends_with(".fbx")
        || kind.ends_with(".obj")
        || kind.contains(".obj?")
        || kind.contains('/')
        || kind.contains('\\')
    {
        let p = gamedir.join(kind.replace('\\', "/"));
        return Ok(path_to_file_uri(&p));
    }
    Err(format!("Mesh3D.mesh unsupported: {kind}"))
}

fn obj_path_for_mesh_uri(gamedir: &Path, kind: &str) -> Option<std::path::PathBuf> {
    if !kind.contains(".obj") {
        return None;
    }
    let path_part = kind.split('?').next().unwrap_or(kind);
    Some(if path_part.starts_with("file://") {
        std::path::PathBuf::from(path_part.trim_start_matches("file://"))
    } else {
        gamedir.join(path_part.replace('\\', "/"))
    })
}

fn apply_point_light(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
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
    world.set(entity, comp, light);
    Ok(())
}

fn apply_spot_light(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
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
    // Prefab cone angles are authored in degrees; the component stores radians.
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
    world.set(entity, comp, light);
    Ok(())
}

/// `Sprite3D` prefab key: строка URI (`"Sprite3D": "sprite://cursor.spr"`)
/// или объект `{"uri": …, "tint": [r,g,b,a], "uv_rect": [u0,v0,u1,v1]}`.
/// Размер спрайта задаёт scale энтити; материализация в `Mesh3D`+`DrawMaterial`
/// — на клиенте (render extractor, шейдер `internal://shaders/sprite3d.wgsl`).
fn apply_sprite3d(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let mut sprite = if let Some(uri) = value.as_str() {
        Sprite3D::with_uri(uri)
    } else {
        Sprite3D::with_uri(value.get("uri").and_then(|v| v.as_str()).unwrap_or(""))
    };
    if let Some(t) = value.get("tint").and_then(|v| v.as_array()) {
        let mut tint = [1.0f32; 4];
        for (i, v) in t.iter().take(4).enumerate() {
            tint[i] = v.as_f64().unwrap_or(1.0) as f32;
        }
        sprite.tint = tint;
    }
    if let Some(r) = value.get("uv_rect").and_then(|v| v.as_array()) {
        let mut rect = [0.0f32, 0.0, 1.0, 1.0];
        for (i, v) in r.iter().take(4).enumerate() {
            rect[i] = v.as_f64().unwrap_or(0.0) as f32;
        }
        sprite.uv_rect = rect;
    }
    if let Some(blend) = value.get("blend") {
        sprite.additive = match blend.as_str() {
            Some("alpha") => 0,
            Some("additive") => 1,
            _ => return Err(format!("Sprite3D: unknown blend mode {blend}")),
        };
    }
    match value.get("size_mode").and_then(|v| v.as_str()) {
        Some("screen") => sprite.size_mode = SpriteSizeMode::Screen,
        Some("world") | None => {}
        Some(other) => return Err(format!("Sprite3D: unknown size_mode '{other}'")),
    }
    match value.get("depth").and_then(|v| v.as_str()) {
        Some("no_depth" | "nodepth") => sprite.depth = SpriteDepth::NoDepth,
        Some("normal") | None => {}
        Some(other) => return Err(format!("Sprite3D: unknown depth '{other}'")),
    }
    world.set(entity, comp, sprite);
    Ok(())
}

fn apply_network_entity(
    world: &World,
    _meshes: &mut MeshRegistry,
    _gamedir: &Path,
    _resources: &ResourceManager,
    entity: EntityId,
    comp: ComponentId,
    value: &Value,
) -> Result<(), String> {
    let mut hot = Vec::new();
    let mut cold = Vec::new();
    if let Some(arr) = value.get("hot").and_then(|v| v.as_array()) {
        for item in arr {
            let Some(s) = item.as_str() else {
                return Err("NetworkEntity.hot entry must be string".into());
            };
            let path = NetFieldId::parse(s)
                .ok_or_else(|| format!("NetworkEntity.hot unknown path: {s}"))?;
            hot.push(path);
        }
    }
    if let Some(arr) = value.get("cold").and_then(|v| v.as_array()) {
        for item in arr {
            let Some(s) = item.as_str() else {
                return Err("NetworkEntity.cold entry must be string".into());
            };
            let path = NetFieldId::parse(s)
                .ok_or_else(|| format!("NetworkEntity.cold unknown path: {s}"))?;
            cold.push(path);
        }
    }
    let dormant = value
        .get("dormant")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let mut ne = NetworkEntity::from_prefab_paths(&hot, &cold, dormant);
    ne.set_interp_opt_out(value.get("interpolate").and_then(|v| v.as_bool()) == Some(false));
    world.set(entity, comp, ne);
    Ok(())
}

fn attach<T: 'static>(world: &World, prefab_key: &str, apply: NativePrefabApplyFn) {
    let id = world.component_init::<T>();
    world.attach_native_prefab_applier(prefab_key, id, apply);
}

pub fn register_engine_prefab_appliers(world: &World) {
    register_engine_layout_net_fields(world);
    attach::<UiDocumentComponent>(world, "UiDocumentComponent", apply_ui_document);
    attach::<TransformComponent>(world, "TransformComponent", apply_transform);
    attach::<CameraComponent>(world, "CameraComponent", apply_camera);
    attach::<CharacterController>(world, "CharacterController", apply_character_controller);
    attach::<RigidBody>(world, "RigidBody", apply_rigid_body);
    attach::<Collider>(world, "Collider", apply_collider);
    attach::<SoundEmitter>(world, "SoundEmitter", apply_sound_emitter);
    attach::<LuaScript>(world, "lua", apply_lua_script);
    attach::<Mesh3D>(world, "Mesh3D", apply_mesh3d);
    attach::<PointLight>(world, "PointLight", apply_point_light);
    attach::<SpotLight>(world, "SpotLight", apply_spot_light);
    attach::<Sprite3D>(world, "Sprite3D", apply_sprite3d);
    attach::<NetworkEntity>(world, "NetworkEntity", apply_network_entity);

    // Types used by prefab appliers but not standalone prefab keys:
    world.component_init::<PendingAlbedoAtlas>();
    world.component_init::<SimpleEntity>();
}
