use proc_macro2::TokenStream;
use quote::{format_ident, quote, ToTokens};
use syn::{
    parse::Parse, parse::ParseStream, punctuated::Punctuated, spanned::Spanned, Data, DeriveInput,
    Expr, Fields, Lit, Meta, Token, Type,
};

struct Attrs {
    client: bool,
    both: bool,
    name: Option<String>,
    prefab: bool,
    inspect: bool,
    schema: Option<Expr>,
    layout: Option<Type>,
    /// Bare `layout`: describe this struct from its own fields.
    bare_layout: bool,
}

impl Parse for Attrs {
    fn parse(input: ParseStream) -> syn::Result<Self> {
        let mut client = false;
        let mut both = false;
        let mut name = None;
        let mut prefab = false;
        let mut inspect = false;
        let mut schema = None;
        let mut layout = None;
        let mut bare_layout = false;
        let metas = Punctuated::<Meta, Token![,]>::parse_terminated(input)?;
        for meta in metas {
            match meta {
                Meta::Path(p) if p.is_ident("client") => client = true,
                Meta::Path(p) if p.is_ident("both") => both = true,
                Meta::Path(p) if p.is_ident("prefab") => prefab = true,
                Meta::Path(p) if p.is_ident("inspect") => inspect = true,
                Meta::Path(p) if p.is_ident("layout") => bare_layout = true,
                Meta::NameValue(nv) if nv.path.is_ident("name") => {
                    let Expr::Lit(expr_lit) = nv.value else {
                        return Err(syn::Error::new_spanned(
                            nv.value,
                            "name must be a string literal",
                        ));
                    };
                    let Lit::Str(s) = expr_lit.lit else {
                        return Err(syn::Error::new_spanned(
                            expr_lit,
                            "name must be a string literal",
                        ));
                    };
                    name = Some(s.value());
                }
                Meta::NameValue(nv) if nv.path.is_ident("schema") => schema = Some(nv.value),
                Meta::NameValue(nv) if nv.path.is_ident("layout") => {
                    let mut tokens = TokenStream::new();
                    nv.value.to_tokens(&mut tokens);
                    layout = Some(syn::parse2(tokens)?);
                }
                other => {
                    return Err(syn::Error::new_spanned(
                        other,
                        "unknown game_component attribute (client, both, prefab, inspect, name, schema, layout)",
                    ));
                }
            }
        }
        if client && both {
            return Err(syn::Error::new(
                input.span(),
                "use either `client` or `both`, not both",
            ));
        }
        if bare_layout && layout.is_some() {
            return Err(syn::Error::new(
                input.span(),
                "use either bare `layout` (describe this struct) or `layout = T` (describer type), not both",
            ));
        }
        Ok(Attrs {
            client,
            both,
            name,
            prefab,
            inspect,
            schema,
            layout,
            bare_layout,
        })
    }
}

fn inventory_submit(ident: &syn::Ident, name: &str, both: bool, client: bool) -> TokenStream {
    let worlds = if both {
        quote! { deerpunk_engine_sdk::GameComponentWorlds::Both }
    } else if client {
        quote! { deerpunk_engine_sdk::GameComponentWorlds::Client }
    } else {
        quote! { deerpunk_engine_sdk::GameComponentWorlds::Server }
    };
    quote! {
        ::inventory::submit! {
            deerpunk_engine_sdk::GameComponentRegistrar {
                name: #name,
                register: #ident::register,
                worlds: #worlds,
            }
        }
    }
}

/// One field's parsed `#[layout(...)]` items.
#[derive(Default)]
struct FieldAttrs {
    skip: bool,
    flags: Vec<syn::Ident>,
    wire: Option<syn::Ident>,
    doc: Option<String>,
}

/// Parse every `#[layout(...)]` on one field. Unknown items are compile errors
/// so a typo cannot silently drop a flag, size, or wire kind.
fn field_attrs(field: &syn::Field) -> syn::Result<FieldAttrs> {
    let mut out = FieldAttrs::default();
    for attr in &field.attrs {
        if !attr.path().is_ident("layout") {
            continue;
        }
        let metas = attr.parse_args_with(Punctuated::<Meta, Token![,]>::parse_terminated)?;
        for meta in &metas {
            match meta {
                Meta::Path(path) => {
                    let Some(ident) = path.get_ident() else {
                        return Err(syn::Error::new_spanned(
                            path,
                            "unsupported #[layout(...)] item",
                        ));
                    };
                    let variant = match ident.to_string().as_str() {
                        "skip" => {
                            out.skip = true;
                            continue;
                        }
                        "prefab" => "PREFAB",
                        "interpolate" => "INTERPOLATE",
                        "save" => "SAVE",
                        "script" => "SCRIPT",
                        "no_inspect" => "NO_INSPECT",
                        other => {
                            return Err(syn::Error::new_spanned(
                                ident,
                                format!(
                                    "unknown #[layout(...)] item `{other}` (expected prefab, \
                                     replicate(cold|hot), interpolate, save, script, no_inspect, \
                                     wire = ..., doc = ...)"
                                ),
                            ))
                        }
                    };
                    out.flags.push(syn::Ident::new(variant, ident.span()));
                }
                Meta::List(list) if list.path.is_ident("replicate") => {
                    let arg = list.parse_args::<syn::Ident>()?;
                    let variant = match arg.to_string().as_str() {
                        "cold" => "REPLICATE_COLD",
                        "hot" => "REPLICATE_HOT",
                        other => {
                            return Err(syn::Error::new_spanned(
                                &arg,
                                format!("replicate expects `cold` or `hot`, got `{other}`"),
                            ))
                        }
                    };
                    out.flags.push(syn::Ident::new(variant, arg.span()));
                }
                Meta::NameValue(nv) if nv.path.is_ident("wire") => {
                    let Expr::Path(path) = &nv.value else {
                        return Err(syn::Error::new_spanned(
                            &nv.value,
                            "wire expects a WireKind variant, e.g. `wire = WireKind::Indirect`",
                        ));
                    };
                    let Some(segment) = path.path.segments.last() else {
                        return Err(syn::Error::new_spanned(
                            &nv.value,
                            "wire expects a WireKind variant",
                        ));
                    };
                    out.wire = Some(segment.ident.clone());
                }
                Meta::NameValue(nv) if nv.path.is_ident("doc") => {
                    let Expr::Lit(lit) = &nv.value else {
                        return Err(syn::Error::new_spanned(
                            &nv.value,
                            "doc expects a string literal",
                        ));
                    };
                    let Lit::Str(s) = &lit.lit else {
                        return Err(syn::Error::new_spanned(
                            &nv.value,
                            "doc expects a string literal",
                        ));
                    };
                    out.doc = Some(s.value());
                }
                other => {
                    return Err(syn::Error::new_spanned(
                        other,
                        "unsupported #[layout(...)] item",
                    ))
                }
            }
        }
    }
    Ok(out)
}

/// `///` lines joined with a newline, each trimmed; `None` when there is no doc.
fn doc_comment(attrs: &[syn::Attribute]) -> Option<String> {
    let lines: Vec<String> = attrs
        .iter()
        .filter(|attr| attr.path().is_ident("doc"))
        .filter_map(|attr| match &attr.meta {
            Meta::NameValue(nv) => match &nv.value {
                Expr::Lit(lit) => match &lit.lit {
                    Lit::Str(s) => Some(s.value().trim().to_owned()),
                    _ => None,
                },
                _ => None,
            },
            _ => None,
        })
        .collect();
    (!lines.is_empty()).then(|| lines.join("\n"))
}

fn is_u8(ty: &Type) -> bool {
    matches!(ty, Type::Path(path)
        if path.qself.is_none()
            && path.path.segments.last().is_some_and(|s| s.ident == "u8" && s.arguments.is_empty()))
}

/// `WireKind` for a Rust field type, by last path segment / array shape.
/// `None` means the macro cannot guess and the caller must ask for `wire = ...`.
fn wire_for_type(ty: &Type) -> Option<syn::Ident> {
    if let Type::Array(array) = ty {
        if is_u8(&array.elem) {
            return Some(syn::Ident::new("Bytes", array.span()));
        }
        // `[f32; 3]` / `[f32; 4]`: the plain-array spellings of `Vec3` / `Quat`.
        let elem_is_f32 = matches!(&*array.elem,
            Type::Path(p) if p.path.segments.last().is_some_and(|s| s.ident == "f32"));
        let len = match &array.len {
            Expr::Lit(lit) => match &lit.lit {
                Lit::Int(int) => int.base10_parse::<u8>().ok(),
                _ => None,
            },
            _ => None,
        };
        if elem_is_f32 {
            if let Some(len) = len {
                let variant = match len {
                    3 => "Vec3",
                    4 => "Quat",
                    _ => return None,
                };
                return Some(syn::Ident::new(variant, array.span()));
            }
        }
    }
    if let Type::Path(path) = ty {
        if path.qself.is_none() {
            if let Some(segment) = path.path.segments.last() {
                let variant = match segment.ident.to_string().as_str() {
                    "bool" => "Bool",
                    "u8" => "U8",
                    "u16" => "U16",
                    "u32" => "U32",
                    "u64" => "U64",
                    "i32" => "I32",
                    "f32" => "F32",
                    "Vec3" => "Vec3",
                    "Quat" => "Quat",
                    _ => return None,
                };
                return Some(syn::Ident::new(variant, segment.ident.span()));
            }
        }
    }
    None
}

fn has_repr_c(attrs: &[syn::Attribute]) -> bool {
    attrs.iter().any(|attr| {
        if !attr.path().is_ident("repr") {
            return false;
        }
        let mut found = false;
        let _ = attr.parse_nested_meta(|meta| {
            if meta.path.is_ident("C") {
                found = true;
            }
            Ok(())
        });
        found
    })
}

/// Does any field carry the `#[layout(...)]` helper attribute?
fn has_field_layout_attrs(input: &DeriveInput) -> bool {
    if let Data::Struct(data) = &input.data {
        if let Fields::Named(named) = &data.fields {
            return named.named.iter().any(|field| {
                field
                    .attrs
                    .iter()
                    .any(|attr| attr.path().is_ident("layout"))
            });
        }
    }
    false
}

/// Drop the `#[layout(...)]` helper attributes before re-emitting the struct.
fn strip_field_layout_attrs(input: &mut DeriveInput) {
    if let Data::Struct(data) = &mut input.data {
        if let Fields::Named(named) = &mut data.fields {
            for field in &mut named.named {
                field.attrs.retain(|attr| !attr.path().is_ident("layout"));
            }
        }
    }
}

/// The `LayoutDescribe` impl generated by the bare `layout` form: `name` and
/// `role` come from the macro's args, fields from the struct.
fn describe_impl(
    input: &DeriveInput,
    name: &str,
    both: bool,
    client: bool,
) -> syn::Result<TokenStream> {
    let ident = &input.ident;
    let Data::Struct(data) = &input.data else {
        return Err(syn::Error::new_spanned(
            ident,
            "bare `layout` requires a struct with named fields",
        ));
    };
    let Fields::Named(named) = &data.fields else {
        return Err(syn::Error::new_spanned(
            ident,
            "bare `layout` requires a struct with named fields (not a tuple or unit struct)",
        ));
    };
    if !has_repr_c(&input.attrs) {
        return Err(syn::Error::new_spanned(
            ident,
            "bare `layout` requires #[repr(C)] so the field offsets are stable",
        ));
    }
    let role = if both {
        quote! { deerpunk_engine_common::layout_meta::ComponentRole::Replicated }
    } else if client {
        quote! { deerpunk_engine_common::layout_meta::ComponentRole::ClientOnly }
    } else {
        quote! { deerpunk_engine_common::layout_meta::ComponentRole::ServerOnly }
    };

    let mut fields = Vec::new();
    let mut index: u16 = 0;
    for field in &named.named {
        let parsed = field_attrs(field)?;
        if parsed.skip {
            continue;
        }
        let field_ident = field.ident.as_ref().expect("named field has an ident");
        let ty = &field.ty;
        let field_name = field_ident.to_string();
        let wire = match parsed.wire {
            Some(variant) => {
                quote! { deerpunk_engine_common::layout_meta::WireKind::#variant }
            }
            None => wire_for_type(ty)
                .map(|variant| {
                    quote! { deerpunk_engine_common::layout_meta::WireKind::#variant }
                })
                .ok_or_else(|| {
                    syn::Error::new_spanned(
                        field,
                        format!(
                            "bare `layout` cannot map `{}` to a WireKind; add \
                             #[layout(wire = WireKind::...)] or #[layout(skip)]",
                            ty.to_token_stream()
                        ),
                    )
                })?,
        };
        let flags = if parsed.flags.is_empty() {
            quote! { deerpunk_engine_common::layout_meta::FieldFlags::empty() }
        } else {
            let variants = parsed.flags.iter().map(|variant| {
                quote! { deerpunk_engine_common::layout_meta::FieldFlags::#variant }
            });
            quote! { #(#variants)|* }
        };
        let doc = match parsed.doc.or_else(|| doc_comment(&field.attrs)) {
            Some(doc) => quote! { ::core::option::Option::Some(#doc.to_owned()) },
            None => quote! { ::core::option::Option::None },
        };
        let id = index;
        fields.push(quote! {
            deerpunk_engine_common::layout_meta::FieldMeta {
                id: #id,
                name: #field_name.to_owned(),
                offset: ::core::mem::offset_of!(#ident, #field_ident) as u32,
                size: ::core::mem::size_of::<#ty>() as u32,
                align: ::core::mem::align_of::<#ty>() as u32,
                wire: #wire,
                flags: #flags,
                doc: #doc,
            }
        });
        index += 1;
    }

    Ok(quote! {
        impl deerpunk_engine_common::layout_meta::LayoutDescribe for #ident {
            fn layout_meta() -> deerpunk_engine_common::layout_meta::LayoutMeta {
                deerpunk_engine_common::layout_meta::LayoutMeta {
                    name: #name.to_owned(),
                    size: ::core::mem::size_of::<#ident>() as u32,
                    align: ::core::mem::align_of::<#ident>() as u32,
                    role: #role,
                    fields: ::std::vec![#(#fields),*],
                }
            }
        }
    })
}

pub fn expand(attr: TokenStream, item: TokenStream) -> syn::Result<TokenStream> {
    let attrs: Attrs = syn::parse2(attr)?;
    let input: DeriveInput = syn::parse2(item)?;
    let ident = &input.ident;
    let name = attrs.name.unwrap_or_else(|| ident.to_string());
    let both = attrs.both;
    let client = attrs.client;
    let inv = inventory_submit(ident, &name, both, client);
    let prefab = attrs.prefab;
    let inspect = attrs.inspect;

    if !input.generics.params.is_empty() {
        return Err(syn::Error::new_spanned(
            &input.generics,
            "game_component does not support generic structs",
        ));
    }

    if !matches!(input.data, Data::Struct(_)) {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "game_component requires a struct",
        ));
    }

    if has_field_layout_attrs(&input) && !attrs.bare_layout {
        return Err(syn::Error::new_spanned(
            &input.ident,
            "field #[layout(...)] attributes require the bare `layout` argument: use #[game_component(..., layout)]",
        ));
    }
    let layout_impl = if attrs.bare_layout {
        describe_impl(&input, &name, both, client)?
    } else {
        quote! {}
    };
    let mut cleaned = input.clone();
    strip_field_layout_attrs(&mut cleaned);

    let has_layout = attrs.layout.is_some() || attrs.bare_layout;
    let layout = attrs
        .layout
        .map(|t| quote! { #t })
        .unwrap_or_else(|| quote! { #ident });

    let size_align = quote! {
        let __size = ::core::mem::size_of::<#layout>();
        let __align = ::core::mem::align_of::<#layout>();
    };

    // The inherent `register` fills the slot; inherent wins over the trait
    // method here, so the trait fn calling `Self::register` is not recursive.
    let trait_impl = quote! {
        impl deerpunk_engine_sdk::Component for #ident {
            const NAME: &'static str = #name;

            fn slot() -> &'static ::std::sync::OnceLock<deerpunk_engine_sdk::ComponentId> {
                static INDEX: ::std::sync::OnceLock<deerpunk_engine_sdk::ComponentId> =
                    ::std::sync::OnceLock::new();
                &INDEX
            }

            fn register(api: &deerpunk_engine_sdk::EngineApi) -> deerpunk_engine_sdk::ComponentId {
                Self::register(api)
            }
        }
    };

    let index_fn = quote! {
        pub fn index() -> deerpunk_engine_sdk::ComponentId {
            <Self as deerpunk_engine_sdk::Component>::index()
        }
    };

    let register_simple = quote! {
        #size_align
        let __name = Self::COMPONENT_NAME;
        let __id = if #both {
            let server_id = api.world.register_component(__name, __size, __align).unwrap_or(0);
            // Client DLL: `api.world` is a dropped no-op (id 0); fall back to
            // the world this DLL actually owns.
            if server_id != 0 {
                server_id
            } else {
                api.client_world.register_component(__name, __size, __align).unwrap_or(0)
            }
        } else if #client {
            api.client_world.register_component(__name, __size, __align).unwrap_or(0)
        } else {
            api.world.register_component(__name, __size, __align).unwrap_or(0)
        };
        if __id != 0 {
            let _ = <Self as deerpunk_engine_sdk::Component>::slot().set(__id);
        }
        __id
    };

    let world_api = if both || !client {
        quote! { api.world }
    } else {
        quote! { api.client_world }
    };

    let json_trait = quote! { deerpunk_engine_sdk::InspectDump };

    if !prefab && !inspect && !has_layout {
        return Ok(quote! {
            #cleaned
            #layout_impl

            impl #ident {
                pub const COMPONENT_NAME: &'static str = #name;

                pub fn register(api: &deerpunk_engine_sdk::EngineApi) -> deerpunk_engine_sdk::ComponentId {
                    #register_simple
                }

                #index_fn
            }

            #trait_impl

            #inv
        });
    }

    let apply_fn = format_ident!("__apply_{}", ident.to_string().to_lowercase());
    let dump_fn = format_ident!("__inspect_dump_{}", ident.to_string().to_lowercase());

    let apply_fn_impl = if prefab {
        quote! {
            extern "C" fn #apply_fn(
                user: *mut ::std::ffi::c_void,
                entity: u64,
                component_id: u64,
                cbor_ptr: *const u8,
                cbor_len: usize,
            ) -> i32 {
                let Some(api) = deerpunk_engine_sdk::try_engine() else {
                    return -1;
                };
                let _ = user;
                let value = if cbor_ptr.is_null() || cbor_len == 0 {
                    ::serde_json::Value::Object(::serde_json::Map::new())
                } else {
                    let bytes = unsafe { ::std::slice::from_raw_parts(cbor_ptr, cbor_len) };
                    match deerpunk_engine_sdk::prefab::value_from_cbor(bytes) {
                        Ok(v) => v,
                        Err(e) => {
                            log::error!("[prefab] {} CBOR: {e}", #name);
                            return -1;
                        }
                    }
                };
                let component =
                    <Self as deerpunk_engine_sdk::PrefabFromValue>::from_prefab_value(&value);
                if #both {
                    deerpunk_engine_sdk::prefab::set_component_copy(
                        api,
                        entity,
                        component_id,
                        component,
                    );
                } else {
                    #world_api.set(entity, component_id, component);
                }
                0
            }
        }
    } else {
        quote! {}
    };

    let dump_fn_impl = if inspect {
        quote! {
            extern "C" fn #dump_fn(
                user: *mut ::std::ffi::c_void,
                entity: u64,
                component_id: u64,
                out_ptr: *mut u8,
                out_cap: usize,
            ) -> i32 {
                if out_ptr.is_null() || out_cap == 0 {
                    return -1;
                }
                let Some(api) = deerpunk_engine_sdk::try_engine() else {
                    return -1;
                };
                let _ = user;
                // By reference: heap-owning components (`Vec`, `HashMap`) are not `Copy`.
                let ptr: *const ::std::ffi::c_void = if #both {
                    match deerpunk_engine_sdk::prefab::component_ptr(api, entity, component_id) {
                        Some(p) => p,
                        None => return -1,
                    }
                } else {
                    match #world_api.get_raw(entity, component_id) {
                        Some(p) => p,
                        None => return -1,
                    }
                };
                if ptr.is_null() {
                    return -1;
                }
                let component: &Self = unsafe { &*(ptr as *const Self) };
                let json = <Self as #json_trait>::to_inspect_json(component);
                let cbor = match deerpunk_engine_sdk::prefab::value_to_cbor(&json) {
                    Ok(b) => b,
                    Err(_) => return -1,
                };
                if cbor.len() > out_cap {
                    return -1;
                }
                unsafe {
                    ::std::ptr::copy_nonoverlapping(cbor.as_ptr(), out_ptr, cbor.len());
                }
                cbor.len() as i32
            }
        }
    } else {
        quote! {}
    };

    let schema_static = if inspect {
        if let Some(schema_expr) = &attrs.schema {
            let cbor_init = if let Expr::Lit(expr_lit) = schema_expr {
                if let Lit::Str(s) = &expr_lit.lit {
                    let raw = s.value();
                    quote! {
                        static CBOR: ::std::sync::LazyLock<Vec<u8>> = ::std::sync::LazyLock::new(|| {
                            let value: ::serde_json::Value =
                                ::serde_json::from_str(#raw).expect("game_component schema JSON");
                            deerpunk_engine_sdk::prefab::value_to_cbor(&value)
                                .expect("game_component schema CBOR")
                        });
                    }
                } else {
                    quote! {
                        static CBOR: ::std::sync::LazyLock<Vec<u8>> = ::std::sync::LazyLock::new(|| {
                            deerpunk_engine_sdk::prefab::value_to_cbor(&(#schema_expr))
                                .expect("game_component schema CBOR")
                        });
                    }
                }
            } else {
                quote! {
                    static CBOR: ::std::sync::LazyLock<Vec<u8>> = ::std::sync::LazyLock::new(|| {
                        deerpunk_engine_sdk::prefab::value_to_cbor(&(#schema_expr))
                            .expect("game_component schema CBOR")
                    });
                }
            };
            quote! {
                fn __inspect_schema_cbor() -> &'static [u8] {
                    #cbor_init
                    CBOR.as_slice()
                }
            }
        } else {
            quote! {
                fn __inspect_schema_cbor() -> &'static [u8] {
                    static CBOR: ::std::sync::LazyLock<Vec<u8>> = ::std::sync::LazyLock::new(|| {
                        deerpunk_engine_sdk::inspect::schema_cbor::<#ident>()
                    });
                    CBOR.as_slice()
                }
            }
        }
    } else {
        quote! {
            fn __inspect_schema_cbor() -> &'static [u8] {
                &[]
            }
        }
    };

    let apply_fn_ptr = if prefab {
        quote! { Some(Self::#apply_fn) }
    } else {
        quote! { deerpunk_engine_sdk::no_prefab_apply() }
    };

    let dump_fn_ptr = if inspect {
        quote! { Some(Self::#dump_fn) }
    } else {
        quote! { deerpunk_engine_sdk::no_inspect_dump() }
    };

    let (layout_meta_setup, layout_meta_desc) = if has_layout {
        let component_role = if both {
            quote! { deerpunk_engine_common::layout_meta::ComponentRole::Replicated }
        } else if client {
            quote! { deerpunk_engine_common::layout_meta::ComponentRole::ClientOnly }
        } else {
            quote! { deerpunk_engine_common::layout_meta::ComponentRole::ServerOnly }
        };
        (
            quote! {
                static __LAYOUT_META: ::std::sync::LazyLock<Vec<u8>> = ::std::sync::LazyLock::new(|| {
                    let mut meta = <#layout as deerpunk_engine_common::layout_meta::LayoutDescribe>::layout_meta();
                    meta.role = #component_role;
                    // The ECS name can override the describer's own name
                    // (`name = "..."`), so property paths match the registered type.
                    meta.name = #ident::COMPONENT_NAME.to_owned();
                    deerpunk_engine_common::layout_meta::encode(&meta)
                });
            },
            quote! {
                layout_meta_ptr: __LAYOUT_META.as_ptr(),
                layout_meta_len: __LAYOUT_META.len(),
            },
        )
    } else {
        (
            quote! {},
            quote! {
                layout_meta_ptr: ::std::ptr::null(),
                layout_meta_len: 0,
            },
        )
    };

    let register_full = quote! {
        #size_align
        #layout_meta_setup
        let schema = Self::__inspect_schema_cbor();
        // Prefab apply uses [`deerpunk_engine_sdk::engine()`]; `user_data` unused.
        let desc = deerpunk_engine_sdk::ComponentRegisterDesc {
            name_ptr: Self::COMPONENT_NAME.as_ptr(),
            name_len: Self::COMPONENT_NAME.len(),
            size: __size,
            align: __align,
            user_data: ::std::ptr::null_mut(),
            apply_fn: #apply_fn_ptr,
            inspect_schema_ptr: schema.as_ptr(),
            inspect_schema_len: schema.len(),
            inspect_dump_user: ::std::ptr::null_mut(),
            inspect_dump_fn: #dump_fn_ptr,
            #layout_meta_desc
        };
        let __id = if #both {
            let server_id = api.world.component_register(&desc).unwrap_or(0);
            // Client DLL: `api.world` is a dropped no-op (id 0); fall back to
            // the world this DLL actually owns.
            if server_id != 0 {
                server_id
            } else {
                api.client_world.component_register(&desc).unwrap_or(0)
            }
        } else if #client {
            api.client_world.component_register(&desc).unwrap_or(0)
        } else {
            api.world.component_register(&desc).unwrap_or(0)
        };
        if __id != 0 {
            let _ = <Self as deerpunk_engine_sdk::Component>::slot().set(__id);
        }
        __id
    };

    let register_client_fn = if both {
        quote! {
            pub fn register_client(api: &deerpunk_engine_sdk::EngineApi) -> deerpunk_engine_sdk::ComponentId {
                #size_align
                #layout_meta_setup
                let schema = Self::__inspect_schema_cbor();
                let desc = deerpunk_engine_sdk::ComponentRegisterDesc {
                    name_ptr: Self::COMPONENT_NAME.as_ptr(),
                    name_len: Self::COMPONENT_NAME.len(),
                    size: __size,
                    align: __align,
                    user_data: ::std::ptr::null_mut(),
                    apply_fn: #apply_fn_ptr,
                    inspect_schema_ptr: schema.as_ptr(),
                    inspect_schema_len: schema.len(),
                    inspect_dump_user: ::std::ptr::null_mut(),
                    inspect_dump_fn: #dump_fn_ptr,
                    #layout_meta_desc
                };
                let __id = api.client_world.component_register(&desc).unwrap_or(0);
                if __id != 0 {
                    let _ = <Self as deerpunk_engine_sdk::Component>::slot().set(__id);
                }
                __id
            }
        }
    } else {
        quote! {}
    };

    Ok(quote! {
        #cleaned
        #layout_impl

        impl #ident {
            pub const COMPONENT_NAME: &'static str = #name;

            #apply_fn_impl
            #dump_fn_impl
            #schema_static

            pub fn register(api: &deerpunk_engine_sdk::EngineApi) -> deerpunk_engine_sdk::ComponentId {
                #register_full
            }

            #register_client_fn

            #index_fn
        }

        #trait_impl

        #inv
    })
}
