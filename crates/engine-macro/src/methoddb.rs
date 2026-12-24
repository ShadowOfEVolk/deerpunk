use proc_macro2::TokenStream;
use quote::{format_ident, quote};
use syn::{
    parse::{Parse, ParseStream},
    punctuated::Punctuated,
    Attribute, Expr, FnArg, Ident, ImplItem, ImplItemFn, ItemImpl, LitStr, Meta, ReturnType, Token,
    Type,
};

/// Which engine context a namespace's trampolines dereference `engine` as.
#[derive(Clone, Copy, PartialEq, Eq)]
enum CtxKind {
    /// Main-thread [`crate::Host`] (default).
    Host,
    /// Simulation-thread [`crate::server_ctx::ServerThreadCtx`] facade.
    ServerThread,
}

struct NamespaceAttr {
    name: LitStr,
    host_field: Option<Ident>,
    on_host: bool,
    scope_flags: u32,
    ctx: CtxKind,
}

fn parse_scope_flags(expr: &Expr) -> syn::Result<u32> {
    let Expr::Array(arr) = expr else {
        return Err(syn::Error::new_spanned(
            expr,
            "scope must be an array, e.g. scope = [\"server\", \"client\"]",
        ));
    };
    if arr.elems.is_empty() {
        return Err(syn::Error::new_spanned(
            expr,
            "scope array must not be empty",
        ));
    }
    let mut flags = 0u32;
    for elem in &arr.elems {
        let Expr::Lit(expr_lit) = elem else {
            return Err(syn::Error::new_spanned(
                elem,
                "scope entries must be string literals",
            ));
        };
        let syn::Lit::Str(s) = &expr_lit.lit else {
            return Err(syn::Error::new_spanned(
                &expr_lit.lit,
                "scope entries must be strings",
            ));
        };
        match s.value().as_str() {
            "server" => flags |= 1 << 0,
            "client" => flags |= 1 << 1,
            other => {
                return Err(syn::Error::new_spanned(
                    s,
                    format!("unknown scope `{other}` (expected \"server\" or \"client\")"),
                ));
            }
        }
    }
    Ok(flags)
}

impl Parse for NamespaceAttr {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut name: Option<LitStr> = None;
        let mut host_field: Option<Ident> = None;
        let mut on_host = false;
        let mut scope_flags: Option<u32> = None;
        let mut ctx = CtxKind::Host;

        let nested: Punctuated<Meta, Token![,]> = input.parse_terminated(Meta::parse, Token![,])?;
        for meta in nested {
            match &meta {
                Meta::NameValue(nv) if nv.path.is_ident("name") => {
                    if let Expr::Lit(expr_lit) = &nv.value {
                        if let syn::Lit::Str(s) = &expr_lit.lit {
                            name = Some(s.clone());
                        }
                    }
                }
                Meta::NameValue(nv) if nv.path.is_ident("host_field") => {
                    if let Expr::Lit(expr_lit) = &nv.value {
                        if let syn::Lit::Str(s) = &expr_lit.lit {
                            host_field = Some(Ident::new(&s.value(), s.span()));
                        }
                    }
                }
                Meta::NameValue(nv) if nv.path.is_ident("scope") => {
                    scope_flags = Some(parse_scope_flags(&nv.value)?);
                }
                Meta::NameValue(nv) if nv.path.is_ident("ctx") => {
                    if let Expr::Lit(expr_lit) = &nv.value {
                        if let syn::Lit::Str(s) = &expr_lit.lit {
                            ctx = match s.value().as_str() {
                                "host" => CtxKind::Host,
                                "server" => CtxKind::ServerThread,
                                other => {
                                    return Err(syn::Error::new_spanned(
                                        s,
                                        format!(
                                            "unknown ctx `{other}` (expected \"host\" or \"server\")"
                                        ),
                                    ));
                                }
                            };
                        }
                    }
                }
                Meta::Path(p) if p.is_ident("on_host") => on_host = true,
                _ => {}
            }
        }

        if !on_host && host_field.is_none() {
            return Err(syn::Error::new(
                input.span(),
                "use `host_field = \"cmd\"` or `on_host` for `impl Host`",
            ));
        }
        if ctx == CtxKind::ServerThread && host_field.is_some() {
            return Err(syn::Error::new(
                input.span(),
                "ctx = \"server\" namespaces bind methods on ServerThreadCtx directly (no host_field)",
            ));
        }

        Ok(NamespaceAttr {
            name: name.ok_or_else(|| syn::Error::new(input.span(), "missing `name = \"v1:…\"`"))?,
            host_field,
            on_host,
            scope_flags: scope_flags.ok_or_else(|| {
                syn::Error::new(
                    input.span(),
                    "missing `scope = [\"server\", \"client\"]` (or a subset)",
                )
            })?,
            ctx,
        })
    }
}

struct BindAttr {
    api_name: Option<String>,
}

fn attr_ends_with(attr: &Attribute, name: &str) -> bool {
    attr.path()
        .segments
        .last()
        .map(|s| s.ident == name)
        .unwrap_or(false)
}

fn parse_bind_attr(attrs: &[Attribute]) -> Option<BindAttr> {
    for attr in attrs {
        if !attr_ends_with(attr, "bind") {
            continue;
        }
        let mut api_name = None;
        let Ok(nested) = attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)
        else {
            continue;
        };
        for meta in nested {
            if let Meta::NameValue(nv) = meta {
                if nv.path.is_ident("name") {
                    if let Expr::Lit(expr_lit) = nv.value {
                        if let syn::Lit::Str(s) = expr_lit.lit {
                            api_name = Some(s.value());
                        }
                    }
                }
            }
        }
        return Some(BindAttr { api_name });
    }
    None
}

fn strip_methoddb_attrs(attrs: &[Attribute]) -> Vec<Attribute> {
    attrs
        .iter()
        .filter(|a| !attr_ends_with(a, "bind") && !attr_ends_with(a, "namespace"))
        .cloned()
        .collect()
}

enum AbiType {
    ConstU8Ptr,
    Str,
    Bytes,
    U64Slice,
    MutF32,
    MutTraceLineResult,
    ConstVoidPtr,
    MutVoidPtr,
    MutU8Ptr,
    MutF32Ptr,
    MutU32Ptr,
    MutU64Ptr,
    I16,
    U16,
    I32,
    U32,
    U64,
    U8,
    F32,
    Usize,
    Bool,
    UmHookFn,
    CmdCallback,
    WorldQueryCallback,
    ConstF32Ptr,
    ConstU64Ptr,
    ConstVoidPtrPtr,
    ConstColliderPartPtr,
    ConstAudioParamPtr,
    ConstDataModelOpPtr,
    ConstSceneSubmitPtr,
    ConstAudioProviderPtr,
    MutCapsuleCastHitOut,
    ConstResourceLoaderDescPtr,
    ConstComponentRegisterDescPtr,
    ScheduleSystemFn,
    WorldProgressSystemFn,
    ParticleRaycastFn,
}

fn path_last_ident(path: &syn::Path) -> Option<&Ident> {
    path.segments.last().map(|s| &s.ident)
}

fn is_c_void(path: &syn::Path) -> bool {
    path.is_ident("c_void")
}

fn classify_ty(ty: &Type) -> syn::Result<AbiType> {
    match ty {
        Type::Reference(r) => match &*r.elem {
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("str") => {
                Ok(AbiType::Str)
            }
            Type::Slice(slice) => {
                if matches!(&*slice.elem, Type::Path(p) if p.path.is_ident("u8")) {
                    Ok(AbiType::Bytes)
                } else if matches!(&*slice.elem, Type::Path(p) if p.path.is_ident("u64")) {
                    Ok(AbiType::U64Slice)
                } else {
                    Err(syn::Error::new_spanned(ty, "unsupported slice (only &[u8] / &[u64])"))
                }
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("f32") => {
                if r.mutability.is_some() {
                    Ok(AbiType::MutF32)
                } else {
                    Err(syn::Error::new_spanned(ty, "f32 must be `&mut f32` for out params"))
                }
            }
            Type::Path(syn::TypePath { qself: None, path, .. })
                if r.mutability.is_some()
                    && path_last_ident(path)
                    .map(|i| i == "PhysicsTraceResult")
                    .unwrap_or(false) =>
            {
                Ok(AbiType::MutTraceLineResult)
            }
            Type::Path(syn::TypePath { qself: None, path, .. })
                if r.mutability.is_some()
                    && path_last_ident(path)
                        .map(|i| i == "CapsuleCastHitOut")
                        .unwrap_or(false) =>
            {
                Ok(AbiType::MutCapsuleCastHitOut)
            }
            Type::Path(syn::TypePath { qself: None, path, .. })
                if path_last_ident(path)
                    .map(|i| i == "ResourceLoaderDesc")
                    .unwrap_or(false) =>
            {
                Ok(AbiType::ConstResourceLoaderDescPtr)
            }
            Type::Path(syn::TypePath { qself: None, path, .. })
                if path_last_ident(path)
                    .map(|i| i == "ComponentRegisterDesc")
                    .unwrap_or(false) =>
            {
                Ok(AbiType::ConstComponentRegisterDescPtr)
            }
            _ => Err(syn::Error::new_spanned(
                ty,
                "unsupported reference (use &str, &[u8], &[u64], &mut f32, or &mut PhysicsTraceResult)",
            )),
        },
         Type::Ptr(ptr) => match &*ptr.elem {
             Type::Path(syn::TypePath { qself: None, path, .. })
                 if ptr.mutability.is_none()
                     && path_last_ident(path).is_some_and(|i| i == "ResourceLoaderDesc") =>
             {
                 Ok(AbiType::ConstResourceLoaderDescPtr)
             }
             Type::Path(syn::TypePath { qself: None, path, .. })
                 if ptr.mutability.is_none()
                     && path_last_ident(path)
                         .map(|i| i == "ComponentRegisterDesc")
                        .unwrap_or(false) =>
            {
                Ok(AbiType::ConstComponentRegisterDescPtr)
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if is_c_void(path) => {
                if ptr.mutability.is_some() {
                    Ok(AbiType::MutVoidPtr)
                } else {
                    Ok(AbiType::ConstVoidPtr)
                }
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("u8") => {
                if ptr.mutability.is_some() {
                    Ok(AbiType::MutU8Ptr)
                } else {
                    Ok(AbiType::ConstU8Ptr)
                }
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("f32") => {
                if ptr.mutability.is_some() {
                    Ok(AbiType::MutF32Ptr)
                } else {
                    Ok(AbiType::ConstF32Ptr)
                }
            }
            Type::Path(syn::TypePath { qself: None, path, .. })
                if ptr.mutability.is_none()
                    && path_last_ident(path)
                        .map(|i| i == "ColliderPart")
                        .unwrap_or(false) =>
            {
                Ok(AbiType::ConstColliderPartPtr)
            }
            Type::Path(syn::TypePath { qself: None, path, .. })
                if ptr.mutability.is_none()
                    && path_last_ident(path)
                        .map(|i| i == "AudioParam")
                        .unwrap_or(false) =>
            {
                Ok(AbiType::ConstAudioParamPtr)
            }
            Type::Path(syn::TypePath { qself: None, path, .. })
                if ptr.mutability.is_none()
                    && path_last_ident(path)
                        .map(|i| i == "DataModelOp")
                        .unwrap_or(false) =>
            {
                Ok(AbiType::ConstDataModelOpPtr)
            }
            Type::Path(syn::TypePath { qself: None, path, .. })
                if ptr.mutability.is_none()
                    && path_last_ident(path)
                        .map(|i| i == "SceneSubmit")
                        .unwrap_or(false) =>
            {
                Ok(AbiType::ConstSceneSubmitPtr)
            }
            Type::Path(syn::TypePath { qself: None, path, .. })
                if ptr.mutability.is_none()
                    && path_last_ident(path)
                        .map(|i| i == "AudioProvider")
                        .unwrap_or(false) =>
            {
                // Forwarded untouched: a null pointer means "unregister".
                Ok(AbiType::ConstAudioProviderPtr)
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("u64") => {
                if ptr.mutability.is_some() {
                    Ok(AbiType::MutU64Ptr)
                } else {
                    Ok(AbiType::ConstU64Ptr)
                }
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("u32") => {
                if ptr.mutability.is_some() {
                    Ok(AbiType::MutU32Ptr)
                } else {
                    Err(syn::Error::new_spanned(ty, "expected `*mut u32`"))
                }
            }
            Type::Ptr(inner2)
                if ptr.mutability.is_none() && inner2.mutability.is_some() =>
            {
                match &*inner2.elem {
                    Type::Path(syn::TypePath { qself: None, path, .. }) if is_c_void(path) => {
                        Ok(AbiType::ConstVoidPtrPtr)
                    }
                    _ => Err(syn::Error::new_spanned(ty, "unsupported raw pointer type")),
                }
            }
            _ => Err(syn::Error::new_spanned(ty, "unsupported raw pointer type")),
        },
        Type::Path(syn::TypePath { qself: None, path, .. }) => {
            if path.is_ident("i16") {
                Ok(AbiType::I16)
            } else if path.is_ident("u16") {
                Ok(AbiType::U16)
            } else if path.is_ident("i32") {
                Ok(AbiType::I32)
            } else if path.is_ident("u32") {
                Ok(AbiType::U32)
            } else if path.is_ident("u64") {
                Ok(AbiType::U64)
            } else if path.is_ident("u8") {
                Ok(AbiType::U8)
            } else if path.is_ident("usize") {
                Ok(AbiType::Usize)
            } else if path.is_ident("f32") {
                Ok(AbiType::F32)
            } else if path.is_ident("bool") {
                Ok(AbiType::Bool)
            } else if path_last_ident(path).map(|i| i == "UmHookFn").unwrap_or(false) {
                Ok(AbiType::UmHookFn)
            } else if path_last_ident(path).map(|i| i == "CmdCallback").unwrap_or(false) {
                Ok(AbiType::CmdCallback)
            } else if path_last_ident(path)
                .map(|i| i == "WorldQueryCallback")
                .unwrap_or(false)
            {
                Ok(AbiType::WorldQueryCallback)
            } else if path_last_ident(path)
                .map(|i| i == "ScheduleSystemFn")
                .unwrap_or(false)
            {
                Ok(AbiType::ScheduleSystemFn)
            } else if path
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .any(|i| i == "WorldProgressSystemFn")
            {
                Ok(AbiType::WorldProgressSystemFn)
            } else if path
                .segments
                .iter()
                .map(|s| s.ident.to_string())
                .any(|i| i == "ParticleRaycastFn")
            {
                Ok(AbiType::ParticleRaycastFn)
            } else {
                Err(syn::Error::new_spanned(ty, "unsupported type for methoddb bind"))
            }
        }
        _ => Err(syn::Error::new_spanned(ty, "unsupported type for methoddb bind")),
    }
}

enum ReturnMode {
    StatusI32,
    RawI32,
    RawU32,
    RawU64,
    RawUsize,
    RawMutVoid,
    RawConstU8,
    RawBool,
    RawF32,
}

fn classify_return(output: &ReturnType) -> syn::Result<ReturnMode> {
    match output {
        ReturnType::Default => Ok(ReturnMode::StatusI32),
        ReturnType::Type(_, ty) => match &**ty {
            Type::Tuple(t) if t.elems.is_empty() => Ok(ReturnMode::StatusI32),
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("i32") => {
                Ok(ReturnMode::RawI32)
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("u32") => {
                Ok(ReturnMode::RawU32)
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("u64") => {
                Ok(ReturnMode::RawU64)
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("usize") => {
                Ok(ReturnMode::RawUsize)
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("bool") => {
                Ok(ReturnMode::RawBool)
            }
            Type::Path(syn::TypePath { qself: None, path, .. }) if path.is_ident("f32") => {
                 Ok(ReturnMode::RawF32)
             }
             Type::Ptr(ptr) => match &*ptr.elem {
                 Type::Path(syn::TypePath { qself: None, path, .. })
                     if ptr.const_token.is_some() && path.is_ident("u8") =>
                {
                    Ok(ReturnMode::RawConstU8)
                }
                Type::Path(syn::TypePath { qself: None, path, .. })
                    if ptr.mutability.is_some() && is_c_void(path) =>
                {
                    Ok(ReturnMode::RawMutVoid)
                }
                _ => Err(syn::Error::new_spanned(ty, "unsupported pointer return")),
            },
            _ => Err(syn::Error::new_spanned(
                ty,
                "methoddb: supported returns: `()`, `i32`, `u32`, `u64`, `usize`, `bool`, `f32`, `*mut c_void`",
            )),
        },
    }
}

/// ABI tag names per [`AbiType`], mirroring `deerpunk_engine_api::methoddb::AbiTy`
/// variants. Multi-element slices cover one logical arg expanding to several
/// ffi params (ptr + len).
fn abi_arg_tags(abi: &AbiType) -> &'static [&'static str] {
    use AbiType as A;
    match abi {
        A::ConstU8Ptr => &["PtrConstU8"],
        A::Str | A::Bytes => &["PtrConstU8", "Usize"],
        A::U64Slice => &["PtrConstU64", "Usize"],
        A::I16 => &["I16"],
        A::U16 => &["U16"],
        A::I32 | A::Bool => &["I32"],
        A::U32 => &["U32"],
        A::U64 => &["U64"],
        A::U8 => &["U8"],
        A::Usize => &["Usize"],
        A::F32 => &["F32"],
        A::MutF32 | A::MutF32Ptr => &["PtrMutF32"],
        A::MutTraceLineResult => &["TraceResultOut"],
        A::ConstVoidPtr => &["PtrConstVoid"],
        A::MutVoidPtr => &["PtrMutVoid"],
        A::MutU8Ptr => &["PtrMutU8"],
        A::MutU32Ptr => &["PtrMutU32"],
        A::MutU64Ptr => &["PtrMutU64"],
        A::MutCapsuleCastHitOut => &["CapsuleCastHitOut"],
        A::UmHookFn => &["UmHookFn"],
        A::CmdCallback => &["CmdCallback"],
        A::WorldQueryCallback => &["WorldQueryCallback"],
        A::ConstF32Ptr => &["PtrConstF32"],
        A::ConstU64Ptr => &["PtrConstU64"],
        A::ConstVoidPtrPtr => &["ConstVoidPtrPtr"],
        A::ConstColliderPartPtr => &["ColliderPart"],
        A::ConstAudioParamPtr => &["AudioParam"],
        A::ConstDataModelOpPtr => &["DataModelOp"],
        A::ConstSceneSubmitPtr => &["SceneSubmit"],
        A::ConstAudioProviderPtr => &["AudioProvider"],
        A::ConstResourceLoaderDescPtr => &["ResourceLoaderDesc"],
        A::ConstComponentRegisterDescPtr => &["ComponentRegisterDesc"],
        A::ScheduleSystemFn => &["ScheduleSystemFn"],
        A::WorldProgressSystemFn => &["WorldProgressSystemFn"],
        A::ParticleRaycastFn => &["ParticleRaycastFn"],
    }
}

fn ret_tag(mode: ReturnMode) -> &'static str {
    match mode {
        ReturnMode::StatusI32 | ReturnMode::RawI32 => "I32",
        ReturnMode::RawU32 => "U32",
        ReturnMode::RawU64 => "U64",
        ReturnMode::RawUsize => "Usize",
        ReturnMode::RawBool => "Bool",
        ReturnMode::RawF32 => "F32",
        ReturnMode::RawMutVoid => "PtrMutVoid",
        ReturnMode::RawConstU8 => "PtrConstU8",
    }
}

fn read_str_expr(idx: usize) -> TokenStream {
    let ptr = format_ident!("__arg{}_ptr", idx);
    let len = format_ident!("__arg{}_len", idx);
    quote! {
        {
            if #ptr.is_null() || #len == 0 {
                String::new()
            } else {
                unsafe {
                    let bytes = std::slice::from_raw_parts(#ptr, #len);
                    String::from_utf8_lossy(bytes).into_owned()
                }
            }
        }
    }
}

fn generate_tramp(
    ns: &NamespaceAttr,
    bind: &BindAttr,
    method: &ImplItemFn,
    cfg_attrs: &[syn::Attribute],
) -> syn::Result<TokenStream> {
    let api_suffix = bind
        .api_name
        .clone()
        .unwrap_or_else(|| method.sig.ident.to_string());
    let full_name = format!("{}:{}", ns.name.value(), api_suffix);
    let tramp_ident = format_ident!("__methoddb_tramp_{}", full_name.replace([':', '.'], "_"));
    // Server-ctx tramps register in a separate collector so the host MethodDB
    // table (and the inspector `methoddb` JSON) stays byte-identical; the
    // facade table overrides the same names with these tramps.
    let tramp_ident = if ns.ctx == CtxKind::ServerThread {
        format_ident!(
            "__methoddb_server_tramp_{}",
            full_name.replace([':', '.'], "_")
        )
    } else {
        tramp_ident
    };
    let rust_method = &method.sig.ident;
    let scope_flags = ns.scope_flags;
    let receiver = method.sig.receiver().ok_or_else(|| {
        syn::Error::new_spanned(
            method,
            "methoddb bind requires a receiver (`&self` or `&mut self`)",
        )
    })?;
    let self_mut = receiver.mutability.is_some();

    let mut ffi_params: Vec<TokenStream> = vec![quote! { engine: *mut u8 }];
    let mut rust_args: Vec<TokenStream> = Vec::new();
    let mut pre_call: Vec<TokenStream> = Vec::new();

    let mut arg_idx = 0usize;
    for input in method.sig.inputs.iter().skip(1) {
        let FnArg::Typed(pt) = input else {
            return Err(syn::Error::new_spanned(input, "expected typed argument"));
        };
        let abi = classify_ty(&pt.ty)?;
        match abi {
            AbiType::Str => {
                let ptr = format_ident!("__arg{}_ptr", arg_idx);
                let len = format_ident!("__arg{}_len", arg_idx);
                ffi_params.push(quote! { #ptr: *const u8 });
                ffi_params.push(quote! { #len: usize });
                let s = format_ident!("__s{}", arg_idx);
                let read = read_str_expr(arg_idx);
                pre_call.push(quote! { let #s = #read; });
                rust_args.push(quote! { &#s });
                arg_idx += 1;
            }
            AbiType::I32 => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: i32 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::U32 => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: u32 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::U64 => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: u64 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::U8 => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: u8 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::Usize => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: usize });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::F32 => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: f32 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::Bool => {
                let n = format_ident!("__arg{}", arg_idx);
                let b = format_ident!("__b{}", arg_idx);
                ffi_params.push(quote! { #n: i32 });
                pre_call.push(quote! { let #b = #n != 0; });
                rust_args.push(quote! { #b });
                arg_idx += 1;
            }
            AbiType::I16 => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: i16 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::U16 => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: u16 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::MutF32 => {
                let ptr = format_ident!("__arg{}", arg_idx);
                let out_ref = format_ident!("__out{}", arg_idx);
                ffi_params.push(quote! { #ptr: *mut f32 });
                pre_call.push(quote! {
                    if #ptr.is_null() {
                        return -1;
                    }
                    let #out_ref = unsafe { &mut *#ptr };
                });
                rust_args.push(quote! { #out_ref });
                arg_idx += 1;
            }
            AbiType::Bytes => {
                let ptr = format_ident!("__arg{}_ptr", arg_idx);
                let len = format_ident!("__arg{}_len", arg_idx);
                let slice = format_ident!("__bytes{}", arg_idx);
                ffi_params.push(quote! { #ptr: *const u8 });
                ffi_params.push(quote! { #len: usize });
                pre_call.push(quote! {
                    let #slice: &[u8] = if #ptr.is_null() || #len == 0 {
                        &[]
                    } else {
                        unsafe { std::slice::from_raw_parts(#ptr, #len) }
                    };
                });
                rust_args.push(quote! { #slice });
                arg_idx += 1;
            }
            AbiType::U64Slice => {
                let ptr = format_ident!("__arg{}_ptr", arg_idx);
                let len = format_ident!("__arg{}_len", arg_idx);
                let slice = format_ident!("__u64s{}", arg_idx);
                ffi_params.push(quote! { #ptr: *const u64 });
                ffi_params.push(quote! { #len: usize });
                pre_call.push(quote! {
                    let #slice: &[u64] = if #ptr.is_null() || #len == 0 {
                        &[]
                    } else {
                        unsafe { std::slice::from_raw_parts(#ptr, #len) }
                    };
                });
                rust_args.push(quote! { #slice });
                arg_idx += 1;
            }
            AbiType::ConstVoidPtr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *const std::ffi::c_void });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::MutVoidPtr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *mut std::ffi::c_void });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::MutU8Ptr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *mut u8 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::ConstU8Ptr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *const u8 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::MutF32Ptr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *mut f32 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::MutU64Ptr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *mut u64 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::MutU32Ptr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *mut u32 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::MutTraceLineResult => {
                let ptr = format_ident!("__arg{}", arg_idx);
                let out_ref = format_ident!("__trace_out{}", arg_idx);
                ffi_params.push(quote! { #ptr: *mut crate::physics_trace::PhysicsTraceResult });
                pre_call.push(quote! {
                    if #ptr.is_null() {
                        return -1;
                    }
                    let #out_ref = unsafe { &mut *#ptr };
                });
                rust_args.push(quote! { #out_ref });
                arg_idx += 1;
            }
            AbiType::UmHookFn => {
                let cb = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #cb: extern "C" fn(*const u8, usize, *const u8, usize) });
                rust_args.push(quote! { #cb });
                arg_idx += 1;
            }
            AbiType::CmdCallback => {
                let cb = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #cb: extern "C" fn(i32, *const *const u8, *const usize, *mut std::ffi::c_void)
                });
                rust_args.push(quote! { #cb });
                arg_idx += 1;
            }
            AbiType::WorldQueryCallback => {
                let cb = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #cb: extern "C" fn(u64, *const *const std::ffi::c_void, usize, *mut std::ffi::c_void)
                });
                rust_args.push(quote! { #cb });
                arg_idx += 1;
            }
            AbiType::ConstF32Ptr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *const f32 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::ConstU64Ptr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *const u64 });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::ConstVoidPtrPtr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! { #n: *const *mut std::ffi::c_void });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::ConstResourceLoaderDescPtr => {
                let ptr = format_ident!("__arg{}", arg_idx);
                let desc_ref = format_ident!("__desc{}", arg_idx);
                ffi_params.push(quote! {
                    #ptr: *const deerpunk_engine_api::resources::ResourceLoaderDesc
                });
                pre_call.push(quote! {
                    if #ptr.is_null() {
                        return -1;
                    }
                    let #desc_ref = unsafe { &*#ptr };
                });
                rust_args.push(quote! { #desc_ref });
                arg_idx += 1;
            }
            AbiType::ConstComponentRegisterDescPtr => {
                let ptr = format_ident!("__arg{}", arg_idx);
                let desc_ref = format_ident!("__desc{}", arg_idx);
                ffi_params.push(quote! {
                    #ptr: *const deerpunk_engine_ffi::ComponentRegisterDesc
                });
                pre_call.push(quote! {
                    if #ptr.is_null() {
                        return 0;
                    }
                    let #desc_ref = unsafe { &*#ptr };
                });
                rust_args.push(quote! { #desc_ref });
                arg_idx += 1;
            }
            AbiType::ScheduleSystemFn => {
                let cb = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #cb: extern "C" fn(f32, *mut std::ffi::c_void)
                });
                rust_args.push(quote! { #cb });
                arg_idx += 1;
            }
            AbiType::WorldProgressSystemFn => {
                let cb = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #cb: extern "C" fn(
                        *const u64,
                        u32,
                        *const *const std::ffi::c_void,
                        u32,
                        *const usize,
                        f32,
                        *mut std::ffi::c_void,
                    )
                });
                rust_args.push(quote! { #cb });
                arg_idx += 1;
            }
            AbiType::ParticleRaycastFn => {
                let cb = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #cb: extern "C-unwind" fn(
                        *const f32,
                        *const f32,
                        f32,
                        *mut f32,
                        *mut std::ffi::c_void,
                    ) -> i32
                });
                rust_args.push(quote! { #cb });
                arg_idx += 1;
            }
            AbiType::ConstSceneSubmitPtr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #n: *const deerpunk_engine_common::scene_submit::SceneSubmit
                });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::ConstColliderPartPtr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #n: *const deerpunk_engine_common::physics::ColliderPart
                });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::ConstAudioParamPtr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #n: *const deerpunk_engine_api::audio::AudioParam
                });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::ConstAudioProviderPtr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #n: *const deerpunk_engine_ffi::audio_provider::AudioProvider
                });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::ConstDataModelOpPtr => {
                let n = format_ident!("__arg{}", arg_idx);
                ffi_params.push(quote! {
                    #n: *const deerpunk_engine_common::data_model_op::DataModelOp
                });
                rust_args.push(quote! { #n });
                arg_idx += 1;
            }
            AbiType::MutCapsuleCastHitOut => {
                let ptr = format_ident!("__arg{}", arg_idx);
                let out_ref = format_ident!("__caps_out{}", arg_idx);
                ffi_params.push(quote! {
                    #ptr: *mut crate::engine_api::physics::CapsuleCastHitOut
                });
                pre_call.push(quote! {
                    if #ptr.is_null() {
                        return -1;
                    }
                    let #out_ref = unsafe { &mut *#ptr };
                });
                rust_args.push(quote! { #out_ref });
                arg_idx += 1;
            }
        }
    }

    let host_ref = if ns.ctx == CtxKind::ServerThread {
        // Simulation-thread facade: the server DLL's ctx is a
        // ServerThreadCtx, never the main-thread Host.
        if self_mut {
            quote! { let ctx = unsafe { &mut *(engine as *mut crate::server_ctx::ServerThreadCtx) }; }
        } else {
            quote! { let ctx = unsafe { &*(engine as *const crate::server_ctx::ServerThreadCtx) }; }
        }
    } else if self_mut {
        quote! { let host = unsafe { &mut *(engine as *mut crate::Host) }; }
    } else {
        quote! { let host = unsafe { &*(engine as *const crate::Host) }; }
    };

    let invoke = if ns.ctx == CtxKind::ServerThread {
        quote! { ctx.#rust_method(#(#rust_args,)*) }
    } else if ns.on_host {
        quote! { host.#rust_method(#(#rust_args,)*) }
    } else {
        let field = ns.host_field.as_ref().expect("host_field");
        quote! { host.#field.#rust_method(#(#rust_args,)*) }
    };

    let invoke = if method.sig.unsafety.is_some() {
        quote! {
            // SAFETY: The C caller must uphold the bound method's pointer contract.
            unsafe { #invoke }
        }
    } else {
        invoke
    };
    let return_mode = classify_return(&method.sig.output)?;
    let return_stmt = match return_mode {
        ReturnMode::StatusI32 => {
            if matches!(&method.sig.output, ReturnType::Type(_, ty) if {
                matches!(&**ty, Type::Path(p) if p.path.is_ident("i32"))
            }) {
                quote! { #invoke }
            } else {
                quote! {
                    #invoke;
                    0
                }
            }
        }
        ReturnMode::RawI32 => quote! { #invoke },
        ReturnMode::RawBool => quote! { #invoke },
        ReturnMode::RawF32 => quote! { #invoke },
        ReturnMode::RawU64 => quote! { #invoke },
        ReturnMode::RawU32 => quote! { #invoke },
        ReturnMode::RawUsize => quote! { #invoke },
        ReturnMode::RawMutVoid | ReturnMode::RawConstU8 => quote! { #invoke },
    };

    let ffi_ret = match return_mode {
        ReturnMode::RawU64 => quote! { u64 },
        ReturnMode::RawU32 => quote! { u32 },
        ReturnMode::RawUsize => quote! { usize },
        ReturnMode::RawMutVoid => quote! { *mut std::ffi::c_void },
        ReturnMode::RawConstU8 => quote! { *const u8 },
        ReturnMode::RawBool => quote! { bool },
        ReturnMode::RawF32 => quote! { f32 },
        _ => quote! { i32 },
    };

    // Signature contract for the engine-host `api_abi_matches_generated_trampolines`
    // check: tags mirror the tramp's ffi params exactly (ctx ptr first).
    let mut sig_arg_tags: Vec<&'static str> = vec!["Ctx"];
    for input in method.sig.inputs.iter().skip(1) {
        let FnArg::Typed(pt) = input else {
            return Err(syn::Error::new_spanned(input, "expected typed argument"));
        };
        sig_arg_tags.extend_from_slice(abi_arg_tags(&classify_ty(&pt.ty)?));
    }
    let sig_arg_idents: Vec<_> = sig_arg_tags.iter().map(|t| format_ident!("{t}")).collect();
    let sig_ret_ident = format_ident!("{}", ret_tag(return_mode));

    let signature_submit = quote! {
        ::inventory::submit! {
            crate::engine_api::engine_api::EngineApiSignature {
                name: #full_name,
                signature: deerpunk_engine_api::methoddb::AbiSignature {
                    convention: "C",
                    args: &[#(deerpunk_engine_api::methoddb::AbiTy::#sig_arg_idents,)*],
                    ret: deerpunk_engine_api::methoddb::AbiTy::#sig_ret_ident,
                },
            }
        }
    };
    let inventory_submit = if ns.ctx == CtxKind::ServerThread {
        quote! {
            #(#cfg_attrs)*
            ::inventory::submit! {
                crate::engine_api::engine_api::EngineApiServerMethod {
                    name: #full_name,
                    callback: #tramp_ident as *const (),
                }
            }
            #signature_submit
        }
    } else {
        quote! {
            #(#cfg_attrs)*
            ::inventory::submit! {
                crate::engine_api::engine_api::EngineApiMethod {
                    name: #full_name,
                    callback: #tramp_ident as *const (),
                    flags: #scope_flags,
                }
            }
            #signature_submit
        }
    };

    Ok(quote! {
        #(#cfg_attrs)*
        #[doc(hidden)]
        #[allow(non_snake_case, clippy::not_unsafe_ptr_arg_deref)]
        pub extern "C" fn #tramp_ident(#(#ffi_params,)*) -> #ffi_ret {
            #host_ref
            #(#pre_call)*
            #return_stmt
        }

        #inventory_submit
    })
}

pub fn bind_attr(_attr: TokenStream, item: TokenStream) -> TokenStream {
    item
}

pub fn namespace_attr(attr: TokenStream, item: TokenStream) -> TokenStream {
    match namespace_impl(attr, item) {
        Ok(ts) => ts,
        Err(e) => e.to_compile_error(),
    }
}

fn namespace_impl(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let ns: NamespaceAttr = syn::parse2(attr)?;
    let mut impl_item: ItemImpl = syn::parse2(item)?;

    let mut tramps = Vec::new();

    for impl_item_inner in &mut impl_item.items {
        if let ImplItem::Fn(method) = impl_item_inner {
            let bind = parse_bind_attr(&method.attrs);
            if bind.is_none() {
                continue;
            }
            let bind = bind.unwrap();
            // `#[cfg(...)]` on a bound method gates both the Rust method and
            // its FFI trampoline + registration (e.g. client-only APIs are
            // absent from the method table in dedicated builds).
            let cfg_attrs: Vec<_> = method
                .attrs
                .iter()
                .filter(|a| a.path().is_ident("cfg"))
                .cloned()
                .collect();
            tramps.push(generate_tramp(&ns, &bind, method, &cfg_attrs)?);
            method.attrs = strip_methoddb_attrs(&method.attrs);
        }
    }

    Ok(quote! {
        #impl_item
        #(#tramps)*
    })
}

/// `#[methoddb::api_table(CONST_NAME)]` on a struct whose fields are
/// `#[api("v1:...")] name: extern "C" fn(...) -> ...`. Emits the struct with
/// the `#[api]` attributes stripped plus
/// `pub(crate) const CONST_NAME: &[(&str, AbiSignature)]` derived
/// structurally from the actual field types at compile time — the hand-list
/// cannot drift from the wrapper. The engine-host test
/// `api_abi_matches_generated_trampolines` then checks it against the
/// macro-generated trampoline signatures.
pub fn api_table_attr(attr: TokenStream, item: TokenStream) -> TokenStream {
    match api_table_impl(attr, item) {
        Ok(ts) => ts,
        Err(e) => e.to_compile_error(),
    }
}

fn api_table_impl(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let const_name: Ident = syn::parse2(attr)?;
    let mut s: syn::ItemStruct = syn::parse2(item)?;
    let api_path = |field: &syn::Field| {
        field
            .attrs
            .iter()
            .find(|a| a.path().is_ident("api"))
            .cloned()
    };

    let mut rows = Vec::new();
    for field in s.fields.iter_mut() {
        let Some(attr) = api_path(field) else {
            continue;
        };
        field.attrs.retain(|a| !a.path().is_ident("api"));
        let name: LitStr = attr.parse_args()?;
        // `Option<extern "C" fn ...>` fields are allowed (methods that may be
        // absent on some hosts): the derive strips the Option, so the inner
        // fn type stays the ABI source of truth.
        let ty = match &field.ty {
            Type::Path(syn::TypePath { qself: None, path })
                if path.segments.len() == 1 && path.segments[0].ident == "Option" =>
            {
                let syn::PathArguments::AngleBracketed(args) = &path.segments[0].arguments else {
                    return Err(syn::Error::new_spanned(
                        &field.ty,
                        "api_table Option field needs an explicit fn type",
                    ));
                };
                let syn::GenericArgument::Type(inner) = args.args.first().unwrap() else {
                    return Err(syn::Error::new_spanned(
                        &field.ty,
                        "api_table Option field needs an explicit fn type",
                    ));
                };
                inner
            }
            t => t,
        };
        let syn::Type::BareFn(bare) = ty else {
            return Err(syn::Error::new_spanned(
                ty,
                "api_table field must be an `extern \"C\" fn` pointer type",
            ));
        };
        if bare.unsafety.is_some() {
            return Err(syn::Error::new_spanned(ty, "api_table fn must be safe"));
        }
        if bare.variadic.is_some() || bare.lifetimes.is_some() {
            return Err(syn::Error::new_spanned(
                ty,
                "api_table fn cannot be variadic or generic",
            ));
        }
        match &bare.abi {
            Some(syn::Abi {
                name: Some(lit), ..
            }) if lit.value() == "C" => {}
            _ => {
                return Err(syn::Error::new_spanned(
                    ty,
                    "api_table fn must be declared `extern \"C\"`",
                ))
            }
        }

        // Mirrors generate_tramp's signature contract: the ctx pointer is
        // the first fn parameter of every field, tagged `Ctx` (the wrapper
        // dereferences it separately from the resolved fn).
        let mut inputs = bare.inputs.iter();
        inputs.next();
        let mut tags: Vec<&'static str> = vec!["Ctx"];
        for input in inputs {
            tags.extend_from_slice(abi_arg_tags(&classify_ty(&input.ty)?));
        }
        let tag_idents: Vec<_> = tags.iter().map(|t| format_ident!("{t}")).collect();
        let ret_ident = format_ident!("{}", ret_tag(classify_return(&bare.output)?));
        // Only usable inside `deerpunk_engine_api` itself: emits
        // `crate::methoddb` paths (proc macros cannot do `$crate`).
        rows.push(quote! {
            (#name, crate::methoddb::AbiSignature::c(
                &[#(crate::methoddb::AbiTy::#tag_idents,)*],
                crate::methoddb::AbiTy::#ret_ident,
            ))
        });
    }

    Ok(quote! {
        #s
        #[rustfmt::skip]
        pub(crate) const #const_name: &[(&str, crate::methoddb::AbiSignature)] = &[
            #(#rows,)*
        ];
    })
}
