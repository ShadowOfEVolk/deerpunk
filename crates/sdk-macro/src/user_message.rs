use proc_macro2::{Span, TokenStream};
use quote::quote;
use syn::ext::IdentExt;
use syn::parse::{Parse, ParseStream};
use syn::{Error, Expr, Fields, Ident, Item, ItemStruct, LitStr, Result, Token, Type};

#[derive(Default)]
pub struct Options {
    custom: bool,
    fallible: bool,
    name: Option<LitStr>,
    size: Option<Expr>,
}

impl Parse for Options {
    fn parse(input: ParseStream<'_>) -> Result<Self> {
        let mut options = Self::default();
        while !input.is_empty() {
            let option: Ident = input.parse()?;
            match option.to_string().as_str() {
                "custom" if !options.custom => options.custom = true,
                "fallible" if !options.fallible => options.fallible = true,
                "name" if options.name.is_none() => {
                    input.parse::<Token![=]>()?;
                    options.name = Some(input.parse()?);
                }
                "size" if options.size.is_none() => {
                    input.parse::<Token![=]>()?;
                    options.size = Some(input.parse()?);
                }
                _ => {
                    return Err(Error::new(
                        option.span(),
                        "unknown or duplicate UserMessage option",
                    ));
                }
            }
            if !input.is_empty() {
                input.parse::<Token![,]>()?;
            }
        }
        Ok(options)
    }
}

pub fn expand(options: Options, item: Item) -> Result<TokenStream> {
    let Options {
        custom,
        fallible,
        name: wire_name,
        size,
    } = options;
    let (name, vis, attrs, generics, derived) = match &item {
        Item::Struct(item) => (
            &item.ident,
            &item.vis,
            &item.attrs,
            &item.generics,
            (!custom).then_some(item),
        ),
        Item::Enum(item) if custom => (&item.ident, &item.vis, &item.attrs, &item.generics, None),
        _ => {
            return Err(Error::new_spanned(
                item,
                "UserMessage requires a struct or a custom enum",
            ));
        }
    };
    if fallible && !custom {
        return Err(Error::new_spanned(name, "`fallible` requires `custom`"));
    }
    if custom && size.is_none() {
        return Err(Error::new_spanned(
            name,
            "`custom` requires an explicit `size`",
        ));
    }

    let wire_name =
        wire_name.unwrap_or_else(|| LitStr::new(&name.unraw().to_string(), name.span()));
    let cfg = attrs.iter().filter(|attr| attr.path().is_ident("cfg"));
    let (impl_generics, ty_generics, where_clause) = generics.split_for_impl();
    let (expected_size, fixed) = match derived {
        Some(item) => (
            quote!(::core::option::Option::Some(Self::__USER_MESSAGE_SIZE)),
            fixed_codec(item)?,
        ),
        None => (quote!(::core::option::Option::None), TokenStream::new()),
    };
    let registration_size = match size {
        Some(size) => {
            let valid = if custom {
                quote!(size >= -1 && size <= ::core::primitive::i16::MAX as ::core::primitive::i128)
            } else {
                quote!(size == -1 || size == Self::__USER_MESSAGE_SIZE as ::core::primitive::i128)
            };
            quote! {
                const {
                    let size = (#size) as ::core::primitive::i128;
                    ::core::assert!(#valid, "invalid UserMessage registration size");
                    size as ::core::primitive::i16
                }
            }
        }
        None => quote!(Self::__USER_MESSAGE_SIZE as ::core::primitive::i16),
    };

    let check_slot = quote! {
        if slot >= ::core::primitive::i32::MAX as ::core::primitive::u32 {
            return ::core::result::Result::Err(::std::string::String::from(
                "user message slot too large",
            ));
        }
    };
    let encode = if fallible {
        quote! {
            self.encode().ok_or_else(|| ::std::format!(
                "invalid payload for user message '{}'", Self::__USER_MESSAGE_NAME,
            ))?
        }
    } else {
        quote!(self.encode())
    };
    let encoded_sends = custom.then(|| {
        quote! {
            /// Send already-encoded payload bytes to a zero-based client slot.
            #vis fn send_encoded_to(
                api: &::deerpunk_engine_sdk::EngineApi,
                slot: ::core::primitive::u32,
                bytes: &[::core::primitive::u8],
            ) -> ::core::result::Result<(), ::std::string::String> {
                #check_slot
                api.net.um_send_slot(slot, Self::__USER_MESSAGE_NAME, bytes)
            }

            /// Send already-encoded payload bytes to all clients.
            #vis fn broadcast_encoded(
                api: &::deerpunk_engine_sdk::EngineApi,
                bytes: &[::core::primitive::u8],
            ) -> ::core::result::Result<(), ::std::string::String> {
                api.net.um_broadcast(Self::__USER_MESSAGE_NAME, bytes)
            }
        }
    });

    Ok(quote! {
        #item

        #(#cfg)*
        impl #impl_generics #name #ty_generics #where_clause {
            #[doc(hidden)]
            #vis const __USER_MESSAGE_NAME: &'static ::core::primitive::str = #wire_name;

            #[doc(hidden)]
            #vis const __USER_MESSAGE_EXPECTED_SIZE: ::core::option::Option<::core::primitive::usize>
                = #expected_size;

            #fixed

            /// Register this message on the server before sending it.
            #vis fn register(api: &::deerpunk_engine_sdk::EngineApi)
                -> ::core::result::Result<::core::primitive::u16, ::std::string::String>
            {
                api.net.um_register(Self::__USER_MESSAGE_NAME, #registration_size)
            }

            /// Send this message to a zero-based client slot.
            #vis fn send_to(
                &self,
                api: &::deerpunk_engine_sdk::EngineApi,
                slot: ::core::primitive::u32,
            ) -> ::core::result::Result<(), ::std::string::String> {
                #check_slot
                let bytes = #encode;
                api.net.um_send_slot(slot, Self::__USER_MESSAGE_NAME, ::core::convert::AsRef::as_ref(&bytes))
            }

            /// Send this message to all clients.
            #vis fn broadcast(&self, api: &::deerpunk_engine_sdk::EngineApi)
                -> ::core::result::Result<(), ::std::string::String>
            {
                let bytes = #encode;
                api.net.um_broadcast(Self::__USER_MESSAGE_NAME, ::core::convert::AsRef::as_ref(&bytes))
            }

            #encoded_sends
        }
    })
}

fn fixed_codec(item: &ItemStruct) -> Result<TokenStream> {
    let vis = &item.vis;
    if !item.generics.params.is_empty() || item.generics.where_clause.is_some() {
        return Err(Error::new_spanned(
            &item.generics,
            "UserMessage structs cannot have generics",
        ));
    }
    let Fields::Named(fields) = &item.fields else {
        return Err(Error::new_spanned(
            &item.fields,
            "UserMessage requires named fields",
        ));
    };
    let output = Ident::new("output", Span::mixed_site());
    let input = Ident::new("input", Span::mixed_site());
    let mut sizes = Vec::new();
    let mut writes = Vec::new();
    let mut reads = Vec::new();
    for field in &fields.named {
        if let Some(attr) = field
            .attrs
            .iter()
            .find(|attr| attr.path().is_ident("cfg") || attr.path().is_ident("cfg_attr"))
        {
            return Err(Error::new_spanned(
                attr,
                "UserMessage fields must have the same layout in every build",
            ));
        }
        let field_name = &field.ident;
        let ty = &field.ty;
        let (write, read) = codec(ty, quote!(&self.#field_name), &output, &input)?;
        sizes.push(quote!(::core::mem::size_of::<#ty>()));
        writes.push(write);
        reads.push(quote!(#field_name: #read));
    }

    let encode = if fields.named.is_empty() {
        quote!([])
    } else {
        quote! {
            let mut bytes = [0; Self::__USER_MESSAGE_SIZE];
            let mut #output = &mut bytes[..];
            #(#writes)*
            debug_assert!(#output.is_empty());
            bytes
        }
    };
    let decode = if fields.named.is_empty() {
        quote!(Self {})
    } else {
        quote! {{
            let mut #input = data;
            let message = Self { #(#reads,)* };
            debug_assert!(#input.is_empty());
            message
        }}
    };

    Ok(quote! {
        #[doc(hidden)]
        #vis const __USER_MESSAGE_SIZE: ::core::primitive::usize = {
            let size = 0 #(+ #sizes)*;
            ::core::assert!(size <= ::core::primitive::i16::MAX as ::core::primitive::usize,
                "UserMessage payload exceeds the engine's i16 registration size");
            size
        };

        /// Encode this message into its fixed-size little-endian payload.
        #vis fn encode(&self) -> [::core::primitive::u8; Self::__USER_MESSAGE_SIZE] {
            #encode
        }

        /// Decode exactly one payload, rejecting missing or trailing bytes.
        #vis fn decode(data: &[::core::primitive::u8]) -> ::core::option::Option<Self> {
            if data.len() != Self::__USER_MESSAGE_SIZE {
                return ::core::option::Option::None;
            }
            ::core::option::Option::Some(#decode)
        }
    })
}

fn codec(
    ty: &Type,
    value: TokenStream,
    output: &Ident,
    input: &Ident,
) -> Result<(TokenStream, TokenStream)> {
    if let Type::Array(array) = ty {
        let element = Ident::new("element", Span::mixed_site());
        let (write, read) = codec(&array.elem, quote!(#element), output, input)?;
        return Ok((
            quote! { for #element in #value { #write } },
            quote! { ::core::array::from_fn(|_| #read) },
        ));
    }
    let primitive = match ty {
        Type::Path(path) if path.qself.is_none() => path.path.get_ident(),
        _ => None,
    };
    let Some(primitive) = primitive.filter(|ident| {
        matches!(
            ident.to_string().as_str(),
            "u8" | "u16"
                | "u32"
                | "u64"
                | "u128"
                | "i8"
                | "i16"
                | "i32"
                | "i64"
                | "i128"
                | "f32"
                | "f64"
        )
    }) else {
        return Err(Error::new_spanned(
            ty,
            "expected a fixed-width numeric primitive or a fixed-size array",
        ));
    };
    Ok((
        quote! {{
            let (bytes, rest) = #output.split_first_chunk_mut().expect("fixed UserMessage width");
            *bytes = ::core::primitive::#primitive::to_le_bytes(*#value);
            #output = rest;
        }},
        quote! {{
            let (bytes, rest) = #input.split_first_chunk().expect("fixed UserMessage width");
            #input = rest;
            ::core::primitive::#primitive::from_le_bytes(*bytes)
        }},
    ))
}
