//! [`EngineApiMethod::flags`] for MethodDB / inspector.

/// Callable from the **server** gamelib DLL (`{game}_amd64`, dedicated host, listen-server server side).
pub const SCOPE_SERVER: u32 = 1 << 0;
/// Callable from the **client** gamelib DLL (`client_amd64`, listen-server client side).
pub const SCOPE_CLIENT: u32 = 1 << 1;

pub const SCOPE_BOTH: u32 = SCOPE_SERVER | SCOPE_CLIENT;
/// ABI tag of one trampoline parameter or return slot. Variant names must
/// stay in sync with the macro-side tag strings in
/// `engine-macro/src/methoddb.rs` (`abi_arg_tags` / `ret_tag`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AbiTy {
    Ctx,
    U8,
    U16,
    U32,
    U64,
    Usize,
    I16,
    I32,
    F32,
    Bool,
    PtrConstU8,
    PtrConstF32,
    PtrConstU64,
    PtrConstVoid,
    PtrMutU8,
    PtrMutU32,
    PtrMutU64,
    PtrMutF32,
    PtrMutVoid,
    ConstVoidPtrPtr,
    ComponentRegisterDesc,
    ResourceLoaderDesc,
    SceneSubmit,
    ColliderPart,
    AudioParam,
    AudioProvider,
    DataModelOp,
    TraceResultOut,
    CapsuleCastHitOut,
    UmHookFn,
    CmdCallback,
    WorldQueryCallback,
    ScheduleSystemFn,
    WorldProgressSystemFn,
    ParticleRaycastFn,
}

/// Declared ABI of an engine-api method: calling convention, parameter tags
/// (ctx pointer first) and return tag. Compared against the macro-generated
/// trampoline signatures by the engine-host test
/// `api_abi_matches_generated_trampolines`; a mismatch fails the check.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct AbiSignature {
    pub convention: &'static str,
    pub args: &'static [AbiTy],
    pub ret: AbiTy,
}

impl AbiSignature {
    pub const fn c(args: &'static [AbiTy], ret: AbiTy) -> Self {
        Self {
            convention: "C",
            args,
            ret,
        }
    }
}

/// Declared ABI of the SDK tables covered by the trampoline check.
pub fn api_abi_signatures() -> impl Iterator<Item = (&'static str, AbiSignature)> {
    crate::world::WORLD_API_ABI
        .iter()
        .chain(crate::client_world::CLIENT_WORLD_API_ABI.iter())
        .chain(crate::auth::AUTH_API_ABI.iter())
        .chain(crate::strings::STRINGS_API_ABI.iter())
        .chain(crate::resources::RESOURCES_API_ABI.iter())
        .chain(crate::voice::VOICE_TAP_API_ABI.iter())
        .copied()
}
