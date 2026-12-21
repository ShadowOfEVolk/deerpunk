//! Engine version and the host ⇄ gamelib ABI fingerprint.
//!
//! Gamelib DLLs are separate cdylibs that share `#[repr(C)]` engine types with
//! the host by raw memory: FFI payloads, ECS component columns written through
//! `v1:*_world:set`, dynamic-loader boxes. A DLL built against an older engine
//! therefore compiles different field layouts into the same structures — the
//! mismatch does not fail to load, it silently corrupts the host's heap
//! (garbage meshes, textures, transforms, random segfaults).
//! [`gamelib_abi_fingerprint`] hashes the size, alignment and
//! layout-defining fields of every shared type so the host can refuse a
//! mismatched DLL at load instead.

/// Crate version of the engine API.
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Manual revision of the shared-type surface. Bump when a shared type's
/// field order or semantics change while its size and alignment stay the
/// same — the automatic size/align hash below cannot see those.
pub const ABI_SCHEMA_VERSION: u64 = 1;

/// FNV-1a mix of one byte slice into the running hash.
fn mix(hash: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *hash ^= u64::from(b);
        *hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

fn mix_type(hash: &mut u64, name: &str, size: usize, align: usize, offsets: &[usize]) {
    mix(hash, name.as_bytes());
    mix(hash, &[0]);
    mix(hash, &size.to_le_bytes());
    mix(hash, &align.to_le_bytes());
    for offset in offsets {
        mix(hash, &offset.to_le_bytes());
    }
}

macro_rules! abi_type {
    ($hash:expr, $name:literal, $ty:ty) => {
        mix_type(
            $hash,
            $name,
            std::mem::size_of::<$ty>(),
            std::mem::align_of::<$ty>(),
            &[],
        );
    };
    ($hash:expr, $name:literal, $ty:ty, [$($off:expr),* $(,)?]) => {
        mix_type(
            $hash,
            $name,
            std::mem::size_of::<$ty>(),
            std::mem::align_of::<$ty>(),
            &[$(std::mem::offset_of!($ty, $off)),*],
        );
    };
}

/// Fingerprint of every type that crosses the host ⇄ gamelib FFI boundary as
/// raw memory: the ECS components games register by name and write through
/// `set` (the host reads them with its own compiled layout), the
/// dynamic-loader payload boxes (`DynamicLoad`, `Mesh`, `TextureImage`, …) and
/// the loader/init descriptors. Both sides compute it over **their own**
/// compiled layouts; the host compares the DLL's export against its own at
/// load (see `ClientDll::load` / `ServerDll::load`).
///
/// Not covered: `v1:*` method signatures (resolved by name through the typed
/// SDK wrappers, so a signature drift is a compile error, not silent memory
/// corruption).
pub fn gamelib_abi_fingerprint() -> u64 {
    use crate::dynamic_load::DynamicLoad;
    use crate::resources::ResourceLoaderDesc;
    use deerpunk_engine_common as common;
    use deerpunk_engine_common::material::component::DrawMaterial;
    use deerpunk_engine_ffi::GamelibInitData;

    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    mix(&mut hash, &ABI_SCHEMA_VERSION.to_le_bytes());

    // ECS components games own by name (engine + game prefab schema): the
    // host reads them back with its own compiled layout.
    abi_type!(
        &mut hash,
        "TransformComponent",
        common::components::TransformComponent,
        [position, rotation, scale]
    );
    abi_type!(
        &mut hash,
        "WorldTransformComponent",
        common::components::WorldTransformComponent
    );
    abi_type!(&mut hash, "Mesh3D", common::components::Mesh3D);
    abi_type!(&mut hash, "DrawMaterial", DrawMaterial);
    abi_type!(&mut hash, "Sprite3D", common::components::Sprite3D);
    abi_type!(
        &mut hash,
        "MeshDrawHidden",
        common::components::MeshDrawHidden
    );
    abi_type!(
        &mut hash,
        "CameraComponent",
        common::components::CameraComponent
    );
    abi_type!(
        &mut hash,
        "CharacterController",
        common::physics::CharacterController
    );
    abi_type!(
        &mut hash,
        "NetworkEntity",
        common::components::NetworkEntity
    );
    abi_type!(&mut hash, "PointLight", common::components::PointLight);
    abi_type!(&mut hash, "SpotLight", common::components::SpotLight);
    abi_type!(&mut hash, "RigidBody", common::physics::RigidBody);
    abi_type!(&mut hash, "Collider", common::physics::Collider);
    abi_type!(
        &mut hash,
        "ArenaCollider",
        common::physics::ArenaCollider,
        [
            parts,
            category_bits,
            mask_bits,
            friction,
            restitution,
            mass,
            contact_skin,
            restitution_combine,
        ]
    );
    abi_type!(
        &mut hash,
        "ArenaColliders",
        common::physics::ArenaColliders,
        [entries, count]
    );
    abi_type!(&mut hash, "Velocity", common::physics::Velocity);
    abi_type!(&mut hash, "PhysBodyHandle", common::physics::PhysBodyHandle);
    abi_type!(&mut hash, "PrefabId", common::components::PrefabId);
    abi_type!(
        &mut hash,
        "SkinnedMesh3D",
        common::components::SkinnedMesh3D
    );
    abi_type!(&mut hash, "EntityName", common::components::EntityName);
    abi_type!(&mut hash, "SimpleEntity", common::components::SimpleEntity);
    abi_type!(
        &mut hash,
        "UiDocumentComponent",
        common::components::UiDocumentComponent
    );
    abi_type!(&mut hash, "SoundEmitter", common::components::SoundEmitter);
    abi_type!(&mut hash, "LuaScript", common::components::LuaScript);
    abi_type!(
        &mut hash,
        "ParticleEmitter",
        common::components::ParticleEmitter
    );
    abi_type!(&mut hash, "Terrain", common::components::Terrain);
    abi_type!(
        &mut hash,
        "TerrainSplatMaterial",
        common::components::TerrainSplatMaterial
    );
    abi_type!(&mut hash, "MeshRenderer", common::components::MeshRenderer);
    abi_type!(
        &mut hash,
        "MeshTextureSlot",
        common::components::MeshTexture
    );
    abi_type!(
        &mut hash,
        "AnimationPlayer",
        common::components::AnimationPlayer,
        [skeleton, clips, clip, time, speed, upper]
    );
    abi_type!(
        &mut hash,
        "BoneBufferComponent",
        common::components::BoneBufferComponent
    );
    abi_type!(
        &mut hash,
        "NetReplicatedComponent",
        common::components::NetReplicatedComponent
    );
    abi_type!(
        &mut hash,
        "PendingAlbedoAtlas",
        common::components::PendingAlbedoAtlas
    );
    abi_type!(&mut hash, "AnimParams", common::components::AnimParams);
    abi_type!(&mut hash, "PoseOverride", common::components::PoseOverride);
    // MeshGroup is written by the game as a raw array behind
    // `MultiMesh3D::groups`; its field offsets changed with the new
    // per-group vertex layout, so it must be fingerprinted to refuse a stale
    // DLL (MultiMesh3D itself is the registered-by-name component).
    abi_type!(
        &mut hash,
        "MeshGroup",
        common::components::MeshGroup,
        [
            first_index,
            index_count,
            material,
            bounds_min,
            bounds_max,
            vertex_offset
        ]
    );
    abi_type!(&mut hash, "MultiMesh3D", common::components::MultiMesh3D);

    // Dynamic-loader payload types (`v1:resources:register` loaders hand
    // these to the host by raw pointer; the host reconstructs the box with
    // its own compiled layout).
    abi_type!(
        &mut hash,
        "DynamicLoad",
        DynamicLoad,
        [type_tag_ptr, data, drop_data]
    );
    abi_type!(
        &mut hash,
        "Mesh",
        common::resource::mesh::Mesh,
        [vertex_bytes, vertex_size, indices]
    );
    abi_type!(
        &mut hash,
        "TextureImage",
        common::resource::texture_image::TextureImage
    );
    abi_type!(
        &mut hash,
        "RgbaImage",
        common::resource::texture_image::RgbaImage,
        [pixels]
    );
    abi_type!(
        &mut hash,
        "CompressedImage",
        common::resource::texture_image::CompressedImage,
        [levels]
    );
    abi_type!(
        &mut hash,
        "MeshHandle",
        common::resource::mesh_handle::MeshHandle
    );

    // FFI descriptors.
    abi_type!(&mut hash, "ResourceLoaderDesc", ResourceLoaderDesc);
    abi_type!(
        &mut hash,
        "ComponentRegisterDesc",
        deerpunk_engine_ffi::ComponentRegisterDesc
    );
    abi_type!(&mut hash, "GamelibInitData", GamelibInitData);

    // Audio provider (`v1:audio:set_provider`) — the game hands the host a
    // vtable by raw pointer; the host reads it with its own compiled layout.
    use deerpunk_engine_ffi::audio_provider::{
        AudioProvider, AudioProviderAttached, AudioProviderInit, AudioProviderListener,
        AudioProviderParam,
    };
    abi_type!(
        &mut hash,
        "AudioProviderListener",
        AudioProviderListener,
        [position, forward, up]
    );
    abi_type!(
        &mut hash,
        "AudioProviderAttached",
        AudioProviderAttached,
        [key, origin]
    );
    abi_type!(
        &mut hash,
        "AudioProviderParam",
        AudioProviderParam,
        [name, name_len, value]
    );
    abi_type!(
        &mut hash,
        "AudioProviderInit",
        AudioProviderInit,
        [gamedir, gamedir_len, sample_rate, channels]
    );
    abi_type!(
        &mut hash,
        "AudioProvider",
        AudioProvider,
        [
            ctx,
            init,
            update,
            play_2d,
            play_3d,
            start_attached,
            stop_attached,
            stop_instance,
            set_world_scene,
            mix,
            list_events,
            shutdown
        ]
    );

    // `v1:audio:play_3d` parameter record: the gamelib-side `AudioApi::play_3d`
    // wrapper builds the slice in DLL memory; the host trampoline reads it back.
    abi_type!(
        &mut hash,
        "AudioParam",
        crate::audio::AudioParam,
        [name, name_len, value]
    );

    hash
}

/// Compare a gamelib DLL's fingerprint against this binary's own. `Ok(())`
/// means the layouts agree; `Err` names both hashes and the fix.
pub fn check_gamelib_abi(side: &str, dll_fingerprint: u64) -> Result<(), String> {
    let own = gamelib_abi_fingerprint();
    if own == dll_fingerprint {
        Ok(())
    } else {
        Err(format!(
            "{side} gamelib DLL ABI mismatch: dll {dll_fingerprint:#018x}, host {own:#018x} — \
             the DLL was built against a different engine layout; rebuild the game DLLs \
             (cargo build -p <game>-client -p <game>-server) and reinstall them into the gamedir"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::mix_type;
    use deerpunk_engine_common::components::AnimationPlayer;

    /// The layered `AnimationPlayer` must be fingerprinted by its field
    /// layout, not only its size: hashing the same size/align without the
    /// layer-field offsets (the pre-layer shape a gamelib DLL could still
    /// compile) must yield a different hash, so such a DLL is refused at
    /// load instead of corrupting the host's component columns.
    #[test]
    fn animation_player_fingerprint_tracks_layer_layout() {
        let size = std::mem::size_of::<AnimationPlayer>();
        let align = std::mem::align_of::<AnimationPlayer>();
        let mut layered = 0u64;
        mix_type(
            &mut layered,
            "AnimationPlayer",
            size,
            align,
            &[
                std::mem::offset_of!(AnimationPlayer, clip),
                std::mem::offset_of!(AnimationPlayer, time),
                std::mem::offset_of!(AnimationPlayer, upper),
            ],
        );
        let mut prefix_only = 0u64;
        mix_type(&mut prefix_only, "AnimationPlayer", size, align, &[]);
        assert_ne!(layered, prefix_only);
    }
}
