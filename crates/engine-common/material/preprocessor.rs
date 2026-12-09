//! Shader preprocessor — extracts `#@` metadata and applies `#define`/`#ifdef`
//! / `#include` before handing clean WGSL to naga.
//!
//! Line-based, single pass on expanded source. Jobs:
//! 1. Expand `#include "path"` (relative to the including file; each file once)
//! 2. Parse `#@shader` and `#@prop` directives → [`ShaderMeta`] (root file only)
//! 3. Apply `#define` / `#ifdef` / `#ifndef` / `#else` / `#endif`
//! 4. Strip all `#@` and preprocessor lines → clean WGSL for naga
//!
//! `#@prop` lines queue up and attach, in order, to the next binding-carrying
//! lines (`@binding(M)`), which may sit inside an `#include`: N consecutive
//! props bind to the next N binding lines. A prop that never reaches a
//! binding line is a `DanglingProp` error. `#@prop_free` is the escape for
//! props whose data rides the materials SSBO row (or shader constants)
//! instead of an individual binding: the value lands in [`ShaderMeta`]
//! immediately with `binding: None`, no queue.

use std::collections::{HashSet, VecDeque};
use std::path::{Component, Path, PathBuf};

use crate::material::shader_meta::{
    BlendMode, CullMode, CvarDefine, PropDefault, PropertyKind, RenderPass, ShaderDepth,
    ShaderMeta, ShaderPropertyMeta, TextureFilter,
};

/// Error during shader preprocessing.
#[derive(Debug)]
pub enum ShaderError {
    /// `#@shader` line with unknown key.
    UnknownShaderKey(String),
    /// `#@shader define=` pair malformed (expected `NAME:cvar`).
    CvarDefineParse(String),
    /// `#@prop` line malformed.
    PropParse(String),
    /// `#@prop` not followed by a binding (dangling).
    DanglingProp(String),
    /// `#ifdef` without `#endif`.
    UnclosedIfdef,
    /// Unknown `#@` directive.
    UnknownDirective(String),
    /// `#include` without a base directory (use [`ShaderPreprocessor::process_at`]).
    IncludeNoBase,
    /// Malformed `#include` line.
    IncludeSyntax(String),
    /// Included path escapes the shader tree (`..`).
    IncludePathEscape(String),
    /// `#include` target not found.
    IncludeNotFound(String),
    /// Circular `#include` chain.
    IncludeCycle(String),
    /// Failed to read an included file.
    IncludeIo(String),
    /// `#@` directives are not allowed inside included files.
    IncludeHasMetadata(String),
}

impl std::fmt::Display for ShaderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownShaderKey(s) => write!(f, "unknown #@shader key: {s}"),
            Self::CvarDefineParse(s) => write!(f, "#@shader define= expects NAME:cvar, got '{s}'"),
            Self::PropParse(s) => write!(f, "#@prop parse error: {s}"),
            Self::DanglingProp(s) => write!(f, "#@prop '{s}' not followed by a binding"),
            Self::UnclosedIfdef => write!(f, "#ifdef without #endif"),
            Self::UnknownDirective(s) => write!(f, "unknown #@ directive: {s}"),
            Self::IncludeNoBase => write!(f, "#include requires a base path (process_at)"),
            Self::IncludeSyntax(s) => write!(f, "#include syntax: {s}"),
            Self::IncludePathEscape(s) => write!(f, "#include path escapes base: {s}"),
            Self::IncludeNotFound(s) => write!(f, "#include not found: {s}"),
            Self::IncludeCycle(s) => write!(f, "#include cycle: {s}"),
            Self::IncludeIo(s) => write!(f, "#include read error: {s}"),
            Self::IncludeHasMetadata(s) => write!(f, "#@ in included file: {s}"),
        }
    }
}

impl std::error::Error for ShaderError {}

/// Screen dither variant for [`internal://shaders/inc/dither.wgsl`].
///
/// `mode` matches game `r_dither`: 0 = Bayer, 1 = blue interleaved, 2 = white hash.
pub fn screen_dither_preprocessor_defines(mode: i32) -> Vec<String> {
    match mode {
        1 => vec!["DEERPUNK_DITHER_BLUE".to_string()],
        2 => vec!["DEERPUNK_DITHER_WHITE".to_string()],
        _ => Vec::new(),
    }
}

/// Result of preprocessing: metadata + cleaned WGSL.
pub struct PreprocessedShader {
    pub meta: ShaderMeta,
    pub wgsl: String,
}

/// Line-based shader preprocessor.
pub struct ShaderPreprocessor;

impl ShaderPreprocessor {
    /// Process raw `.wgsl` with optional defines. `#include` is not resolved
    /// (use [`Self::process_at`] when the source may include other files).
    pub fn process(source: &str, defines: &[String]) -> Result<PreprocessedShader, ShaderError> {
        Self::process_at(source, defines, None)
    }

    /// Like [`process`], but `base` is the directory of the root shader file
    /// (`parent` of `file://…/shaders/foo.wgsl`). Required for `#include`.
    pub fn process_at(
        source: &str,
        defines: &[String],
        base: Option<&Path>,
    ) -> Result<PreprocessedShader, ShaderError> {
        let define_set: HashSet<&str> = defines.iter().map(|s| s.as_str()).collect();
        let expanded = expand_includes(source, &define_set, base, true)?;
        Self::process_expanded(&expanded, &define_set)
    }

    /// Parent directory for `#include`, using the same rules as [`ShaderLoader`]
    /// (`content_root` = gamedir, URI path = `shaders/foo.wgsl` → `gamedir/shaders`).
    pub fn shader_include_base(content_root: &Path, shader_uri: &str) -> Option<PathBuf> {
        let rel = shader_uri.strip_prefix("file://").unwrap_or(shader_uri);
        let file = resolve_content_path(content_root, rel);
        file.parent().map(Path::to_path_buf)
    }

    fn process_expanded(
        source: &str,
        define_set: &HashSet<&str>,
    ) -> Result<PreprocessedShader, ShaderError> {
        let mut meta = ShaderMeta::default();
        let mut output = String::with_capacity(source.len());

        let mut pending_props: VecDeque<(String, PropertyKind, PropDefault)> = VecDeque::new();
        let mut ifdef_stack: Vec<(bool, bool)> = Vec::new();
        // Every shader declares `#@vertex`, even if only to say `none`.
        let mut vertex_declared = false;

        for line in source.lines() {
            let trimmed = line.trim();

            if let Some(rest) = trimmed.strip_prefix("#ifdef ") {
                let name = rest.trim();
                let defined = define_set.contains(name);
                let emitting = ifdef_stack.iter().all(|(_, e)| *e) && defined;
                ifdef_stack.push((defined, emitting));
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("#ifndef ") {
                let name = rest.trim();
                let defined = define_set.contains(name);
                let emitting = ifdef_stack.iter().all(|(_, e)| *e) && !defined;
                ifdef_stack.push((!defined, emitting));
                continue;
            }
            if trimmed == "#else" {
                let (defined, _) = ifdef_stack.pop().ok_or(ShaderError::UnclosedIfdef)?;
                let parent_emitting = ifdef_stack.iter().all(|(_, e)| *e);
                let emitting = parent_emitting && !defined;
                ifdef_stack.push((defined, emitting));
                continue;
            }
            if trimmed == "#endif" {
                ifdef_stack.pop().ok_or(ShaderError::UnclosedIfdef)?;
                continue;
            }
            if trimmed.starts_with("#define ") || trimmed == "#define" {
                continue;
            }
            if trimmed.starts_with("#include") {
                return Err(ShaderError::IncludeSyntax(
                    "unexpanded #include (missing base path?)".into(),
                ));
            }

            let emitting = ifdef_stack.iter().all(|(_, e)| *e);
            if !emitting {
                continue;
            }

            if let Some(directive) = trimmed.strip_prefix("#@") {
                let directive = directive.trim();

                if let Some(rest) = directive.strip_prefix("shader ") {
                    parse_shader_line(rest, &mut meta)?;
                } else if let Some(rest) = directive.strip_prefix("vertex") {
                    if vertex_declared {
                        return Err(ShaderError::PropParse(
                            "duplicate #@vertex directive".into(),
                        ));
                    }
                    vertex_declared = true;
                    // `none`: no vertex buffer, or the engine builds the layout in code.
                    let rest = rest.trim();
                    meta.vertex_layout = if rest == "none" {
                        None
                    } else {
                        Some(
                            super::vertex_layout::VertexLayoutSpec::parse_vertex_line(rest)
                                .map_err(ShaderError::PropParse)?,
                        )
                    };
                } else if let Some(rest) = directive.strip_prefix("prop ") {
                    if let Some((name, kind, default)) = parse_prop_line(rest)? {
                        pending_props.push_back((name, kind, default));
                    }
                } else if let Some(rest) = directive.strip_prefix("prop_free ") {
                    // Binding-free prop: data rides the materials SSBO row
                    // (custom params) or a shader constant — no `@binding`
                    // line follows it, so it never joins the FIFO queue.
                    if let Some((name, kind, default)) = parse_prop_line(rest)? {
                        meta.properties.push(ShaderPropertyMeta {
                            name,
                            kind,
                            default,
                            binding: None,
                        });
                    }
                } else {
                    return Err(ShaderError::UnknownDirective(directive.to_string()));
                }
                continue;
            }

            // One binding-carrying line consumes one queued property (FIFO);
            // lines without a binding leave the queue untouched.
            if !pending_props.is_empty() {
                if let Some(binding) = extract_binding_index(trimmed) {
                    let (name, kind, default) =
                        pending_props.pop_front().expect("queue checked non-empty");
                    meta.properties.push(ShaderPropertyMeta {
                        name,
                        kind,
                        default,
                        binding: Some(binding),
                    });
                }
            }

            output.push_str(line);
            output.push('\n');
        }

        if !ifdef_stack.is_empty() {
            return Err(ShaderError::UnclosedIfdef);
        }

        if let Some((name, _, _)) = pending_props.front() {
            return Err(ShaderError::DanglingProp(name.clone()));
        }

        if !vertex_declared {
            return Err(ShaderError::PropParse(
                "missing #@vertex line (write '#@vertex none' for a shader without a vertex buffer)".into(),
            ));
        }

        Ok(PreprocessedShader { meta, wgsl: output })
    }
}

struct IncludeState {
    /// Open `#include` chain (cycle detection).
    stack: Vec<PathBuf>,
    /// Each file expanded at most once (WGSL has no link step).
    once: HashSet<PathBuf>,
}

fn expand_includes(
    source: &str,
    define_set: &HashSet<&str>,
    base: Option<&Path>,
    is_root: bool,
) -> Result<String, ShaderError> {
    let mut state = IncludeState {
        stack: Vec::new(),
        once: HashSet::new(),
    };
    if !is_root {
        return expand_includes_inner(source, define_set, base, &mut state, false);
    }
    // A base is only needed for file-relative includes; `internal://` targets
    // resolve against the embedded asset table and need no base.
    if base.is_none()
        && source
            .lines()
            .any(|l| parse_include_path(l.trim()).is_some_and(|p| !p.starts_with("internal://")))
    {
        return Err(ShaderError::IncludeNoBase);
    }
    expand_includes_inner(source, define_set, base, &mut state, true)
}

fn expand_includes_inner(
    source: &str,
    define_set: &HashSet<&str>,
    base: Option<&Path>,
    state: &mut IncludeState,
    allow_metadata: bool,
) -> Result<String, ShaderError> {
    let mut output = String::with_capacity(source.len());
    let mut ifdef_stack: Vec<(bool, bool)> = Vec::new();

    for line in source.lines() {
        let trimmed = line.trim();

        if let Some(rest) = trimmed.strip_prefix("#ifdef ") {
            let name = rest.trim();
            let defined = define_set.contains(name);
            let emitting = ifdef_stack.iter().all(|(_, e)| *e) && defined;
            ifdef_stack.push((defined, emitting));
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("#ifndef ") {
            let name = rest.trim();
            let defined = define_set.contains(name);
            let emitting = ifdef_stack.iter().all(|(_, e)| *e) && !defined;
            ifdef_stack.push((!defined, emitting));
            continue;
        }
        if trimmed == "#else" {
            let (defined, _) = ifdef_stack.pop().ok_or(ShaderError::UnclosedIfdef)?;
            let parent_emitting = ifdef_stack.iter().all(|(_, e)| *e);
            ifdef_stack.push((defined, parent_emitting && !defined));
            continue;
        }
        if trimmed == "#endif" {
            ifdef_stack.pop().ok_or(ShaderError::UnclosedIfdef)?;
            continue;
        }
        if trimmed.starts_with("#define ") || trimmed == "#define" {
            continue;
        }

        let emitting = ifdef_stack.iter().all(|(_, e)| *e);
        if !emitting {
            continue;
        }

        if let Some(path_str) = parse_include_path(trimmed) {
            if let Some(internal_rel) = path_str.strip_prefix("internal://") {
                let key = crate::resource::normalize_internal_path(internal_rel);
                let canonical = PathBuf::from(format!("internal://{key}"));
                if state.stack.iter().any(|p| p == &canonical) {
                    return Err(ShaderError::IncludeCycle(key.clone()));
                }
                if state.once.contains(&canonical) {
                    continue;
                }
                let text = crate::resource::internal_asset(&key)
                    .ok_or_else(|| ShaderError::IncludeNotFound(format!("internal://{key}")))?;
                state.stack.push(canonical.clone());
                state.once.insert(canonical);
                let chunk = expand_includes_inner(text, define_set, base, state, false)?;
                state.stack.pop();
                if !chunk.is_empty() {
                    if !output.is_empty() && !output.ends_with('\n') {
                        output.push('\n');
                    }
                    output.push_str(&chunk);
                    if !chunk.ends_with('\n') {
                        output.push('\n');
                    }
                }
                continue;
            }

            let parent = base.ok_or(ShaderError::IncludeNoBase)?;
            let resolved = resolve_include_path(parent, path_str)?;
            let canonical = resolved
                .canonicalize()
                .map_err(|e| ShaderError::IncludeIo(format!("{}: {e}", resolved.display())))?;

            if state.stack.iter().any(|p| p == &canonical) {
                return Err(ShaderError::IncludeCycle(canonical.display().to_string()));
            }
            if state.once.contains(&canonical) {
                continue;
            }

            let text = std::fs::read_to_string(&resolved).map_err(|e| {
                ShaderError::IncludeNotFound(format!("{}: {e}", resolved.display()))
            })?;

            state.stack.push(canonical.clone());
            state.once.insert(canonical);

            let child_base = resolved.parent();
            let chunk = expand_includes_inner(&text, define_set, child_base, state, false)?;
            state.stack.pop();

            if !chunk.is_empty() {
                if !output.is_empty() && !output.ends_with('\n') {
                    output.push('\n');
                }
                output.push_str(&chunk);
                if !chunk.ends_with('\n') {
                    output.push('\n');
                }
            }
            continue;
        }

        if trimmed.starts_with("#@") {
            if allow_metadata {
                output.push_str(line);
                output.push('\n');
                continue;
            }
            return Err(ShaderError::IncludeHasMetadata(trimmed.to_string()));
        }

        output.push_str(line);
        output.push('\n');
    }

    if !ifdef_stack.is_empty() {
        return Err(ShaderError::UnclosedIfdef);
    }

    Ok(output)
}

/// `#include "inc/foo.wgsl"` or `#include "foo.wgsl"`.
fn parse_include_path(trimmed: &str) -> Option<&str> {
    let rest = trimmed.strip_prefix("#include")?;
    let rest = rest.trim();
    if let Some(body) = rest.strip_prefix('"') {
        let end = body.find('"')?;
        return Some(&body[..end]);
    }
    if let Some(body) = rest.strip_prefix('<') {
        let end = body.find('>')?;
        return Some(&body[..end]);
    }
    None
}

/// Resolve a URI path segment against gamedir (mirrors `engine_resource::resolve_content_path`).
fn resolve_content_path(base_dir: &Path, path: &str) -> PathBuf {
    let p = Path::new(path);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    if path.len() >= 2 && path.as_bytes().get(1) == Some(&b':') {
        return PathBuf::from(path);
    }
    base_dir.join(path)
}

fn resolve_include_path(base: &Path, rel: &str) -> Result<PathBuf, ShaderError> {
    let rel = rel.trim();
    if rel.is_empty() {
        return Err(ShaderError::IncludeSyntax("empty path".into()));
    }
    let mut out = PathBuf::from(base);
    for comp in Path::new(rel).components() {
        match comp {
            Component::ParentDir => {
                if !out.pop() {
                    return Err(ShaderError::IncludePathEscape(rel.into()));
                }
            }
            Component::Normal(seg) => out.push(seg),
            Component::CurDir => {}
            _ => return Err(ShaderError::IncludePathEscape(rel.into())),
        }
    }
    Ok(out)
}

/// Parse `#@shader pass=mesh_opaque queue=1000` → fill ShaderMeta.
fn parse_shader_line(rest: &str, meta: &mut ShaderMeta) -> Result<(), ShaderError> {
    for token in rest.split_whitespace() {
        if token == "skinned" {
            meta.skinned = true;
            continue;
        }
        if let Some((key, val)) = token.split_once('=') {
            match key.trim() {
                "pass" => {
                    meta.pass = Some(
                        RenderPass::parse(val)
                            .ok_or_else(|| ShaderError::UnknownShaderKey(format!("pass={val}")))?,
                    );
                }
                "queue" => {
                    meta.queue = val.trim().parse().unwrap_or(0);
                }
                "skinned" => {
                    meta.skinned = matches!(val.trim(), "1" | "true" | "yes");
                }
                "blend" => {
                    meta.blend = BlendMode::parse(val)
                        .ok_or_else(|| ShaderError::UnknownShaderKey(format!("blend={val}")))?;
                }
                "filter" => {
                    meta.texture_filter = TextureFilter::parse(val)
                        .ok_or_else(|| ShaderError::UnknownShaderKey(format!("filter={val}")))?;
                }
                "cull" => {
                    meta.cull = CullMode::parse(val)
                        .ok_or_else(|| ShaderError::UnknownShaderKey(format!("cull={val}")))?;
                }
                "depth" => {
                    meta.depth = ShaderDepth::parse(val)
                        .ok_or_else(|| ShaderError::UnknownShaderKey(format!("depth={val}")))?;
                }
                // `define=NAME:cvar` — cvar-driven shader permutation(s);
                // multiple bindings comma-separated in one key, no spaces
                // (`#@shader` keys are whitespace-tokenized); repeated
                // `define=` keys accumulate the same way.
                "define" => {
                    for pair in val.split(',') {
                        let Some((define, cvar)) = pair.trim().split_once(':') else {
                            return Err(ShaderError::CvarDefineParse(val.to_string()));
                        };
                        if define.is_empty() || cvar.is_empty() {
                            return Err(ShaderError::CvarDefineParse(val.to_string()));
                        }
                        meta.cvar_defines.push(CvarDefine {
                            define: define.to_string(),
                            cvar: cvar.to_string(),
                        });
                    }
                }
                _ => return Err(ShaderError::UnknownShaderKey(key.to_string())),
            }
        }
    }
    Ok(())
}

/// Parse `#@prop _BaseColor color [1,1,1,1]` → (name, kind, default).
fn parse_prop_line(rest: &str) -> Result<Option<(String, PropertyKind, PropDefault)>, ShaderError> {
    let rest = rest.trim();
    if rest.is_empty() {
        return Ok(None);
    }

    let mut parts = rest.splitn(3, char::is_whitespace);
    let name = parts
        .next()
        .ok_or_else(|| ShaderError::PropParse(rest.into()))?;
    let kind_str = parts
        .next()
        .ok_or_else(|| ShaderError::PropParse(rest.into()))?;
    let default_str = parts.next().unwrap_or("").trim();

    let kind = PropertyKind::parse(kind_str)
        .ok_or_else(|| ShaderError::PropParse(format!("unknown kind '{kind_str}'")))?;

    let default = parse_default(default_str, kind)
        .ok_or_else(|| ShaderError::PropParse(format!("bad default '{default_str}'")))?;

    Ok(Some((name.to_string(), kind, default)))
}

fn parse_default(s: &str, kind: PropertyKind) -> Option<PropDefault> {
    let s = s.trim();
    match kind {
        PropertyKind::Float => {
            let v: f32 = s.parse().ok()?;
            Some(PropDefault::Float(v))
        }
        PropertyKind::Color | PropertyKind::Vec4 => {
            let arr = parse_float_array(s, 4)?;
            Some(PropDefault::Color([arr[0], arr[1], arr[2], arr[3]]))
        }
        PropertyKind::Vec3 => {
            let arr = parse_float_array(s, 3)?;
            Some(PropDefault::Vec3([arr[0], arr[1], arr[2]]))
        }
        PropertyKind::Texture2d | PropertyKind::TextureCube => {
            let name = s.trim_matches('"').to_string();
            if name.is_empty() {
                Some(PropDefault::Texture("white".into()))
            } else {
                Some(PropDefault::Texture(name))
            }
        }
    }
}

fn parse_float_array(s: &str, n: usize) -> Option<Vec<f32>> {
    let s = s.trim().trim_start_matches('[').trim_end_matches(']');
    let parts: Vec<&str> = s.split(',').map(|p| p.trim()).collect();
    if parts.len() != n {
        return None;
    }
    parts.iter().map(|p| p.parse::<f32>().ok()).collect()
}

fn extract_binding_index(line: &str) -> Option<u32> {
    let mut rest = line;
    while let Some(pos) = rest.find("@binding(") {
        let after = &rest[pos + "@binding(".len()..];
        if let Some(end) = after.find(')') {
            let num_str = &after[..end];
            if let Ok(n) = num_str.parse::<u32>() {
                return Some(n);
            }
        }
        rest = &rest[pos + 1..];
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU32, Ordering};

    static TMP_SEQ: AtomicU32 = AtomicU32::new(0);

    fn temp_shader_dir() -> PathBuf {
        let n = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("deerpunk_shader_test_{n}"));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parse_skinned_flag() {
        let src = r#"#@shader pass=mesh_opaque queue=1000 skinned
#@vertex position float3
@group(0) @binding(0) var<uniform> u: f32;
"#;
        let result = ShaderPreprocessor::process(src, &[]).unwrap();
        assert!(result.meta.skinned);
    }

    #[test]
    fn parse_basic_shader() {
        let src = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3

#@prop _BaseColor color [1,1,1,1]
@group(0) @binding(0) var<uniform> u_material: MaterialUniform;

#@prop _BaseMap texture2d white
@group(0) @binding(1) var base_map: texture_2d<f32>;

@group(0) @binding(4) var samp: sampler;
"#;
        let result = ShaderPreprocessor::process(src, &[]).unwrap();
        assert_eq!(result.meta.pass, Some(RenderPass::MeshOpaque));
        assert_eq!(result.meta.queue, 1000);
        assert_eq!(result.meta.properties.len(), 2);
        assert!(!result.wgsl.contains("#@"));
    }

    #[test]
    fn ifdef_excludes_block() {
        let src = r#"#@shader pass=mesh_opaque queue=0
#@vertex position float3
#ifdef ALPHA_MASK
@group(1) @binding(0) var<uniform> alpha_mask: f32;
#endif
@group(0) @binding(0) var<uniform> u: f32;
"#;
        let without = ShaderPreprocessor::process(src, &[]).unwrap();
        assert!(!without.wgsl.contains("alpha_mask"));

        let with = ShaderPreprocessor::process(src, &["ALPHA_MASK".into()]).unwrap();
        assert!(with.wgsl.contains("alpha_mask"));
    }

    #[test]
    fn dangling_prop_errors() {
        let src = "#@prop _Foo float 1.0\n// no binding here\n";
        let result = ShaderPreprocessor::process(src, &[]);
        assert!(result.is_err());
    }

    /// `#@vertex` is mandatory in every shader; `none` declares no layout.
    #[test]
    fn vertex_line_is_mandatory() {
        let vs = "@vertex fn vs() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }\n";
        for pass in ["mesh_transparent", "fullscreen"] {
            let err = match ShaderPreprocessor::process(&format!("#@shader pass={pass}\n{vs}"), &[])
            {
                Ok(_) => panic!("a {pass} shader without #@vertex must be rejected"),
                Err(err) => err,
            };
            assert!(
                matches!(&err, ShaderError::PropParse(msg) if msg.contains("missing #@vertex line")),
                "{err:?}"
            );
        }

        let out = ShaderPreprocessor::process(
            &format!("#@shader pass=fullscreen\n#@vertex none\n{vs}"),
            &[],
        )
        .expect("#@vertex none is a valid declaration");
        assert!(out.meta.vertex_layout.is_none());
    }

    /// N consecutive `#@prop` lines attach, in order, to the next N
    /// binding-carrying lines (the texture-set include layout).
    #[test]
    fn consecutive_props_attach_in_order() {
        let src = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3
#@prop _Metallic float 0.0
#@prop _BaseMap texture2d white
#@prop _Roughness float 0.5
@group(1) @binding(0) var<storage, read> materials: array<MaterialData>;
@group(1) @binding(1) var albedo: texture_2d_array<f32>;
@group(1) @binding(2) var samp: sampler;
"#;
        let result = ShaderPreprocessor::process(src, &[]).unwrap();
        let props: Vec<(String, Option<u32>)> = result
            .meta
            .properties
            .iter()
            .map(|p| (p.name.clone(), p.binding))
            .collect();
        assert_eq!(
            props,
            vec![
                ("_Metallic".to_string(), Some(0)),
                ("_BaseMap".to_string(), Some(1)),
                ("_Roughness".to_string(), Some(2)),
            ]
        );
    }

    /// A prop left with fewer binding lines than props still fails.
    #[test]
    fn second_prop_without_binding_errors() {
        let src = "#@prop _A float 1.0\n#@prop _B float 2.0\n@group(0) @binding(0) var x: f32;\n";
        let result = ShaderPreprocessor::process(src, &[]);
        match result {
            Err(ShaderError::DanglingProp(name)) => assert_eq!(name, "_B"),
            Err(other) => panic!("expected DanglingProp(_B), got {other:?}"),
            Ok(_) => panic!("expected DanglingProp(_B), got Ok"),
        }
    }

    /// `#@prop_free` never queues: it lands in the meta immediately with
    /// `binding: None` and needs no binding line, in any position relative
    /// to queued props (source order between free props is preserved — the
    /// custom-param packing of `fill_draw_fields` relies on it).
    #[test]
    fn free_props_need_no_binding() {
        let src = "#@shader pass=mesh_opaque queue=1000\n\
                   #@vertex position float3\n\
                   #@prop _A float 1.0\n\
                   #@prop_free _F1 float 0.5\n\
                   #@prop _B color [1,1,1,1]\n\
                   #@prop_free _F2 float 2.5\n\
                   @group(0) @binding(0) var x: f32;\n\
                   @group(0) @binding(1) var y: f32;\n";
        let result = ShaderPreprocessor::process(src, &[]).unwrap();
        let props: Vec<(String, Option<u32>)> = result
            .meta
            .properties
            .iter()
            .map(|p| (p.name.clone(), p.binding))
            .collect();
        assert_eq!(
            props,
            vec![
                ("_F1".to_string(), None),
                ("_F2".to_string(), None),
                ("_A".to_string(), Some(0)),
                ("_B".to_string(), Some(1)),
            ]
        );
    }

    /// Lines without a binding (comments, structs) do not consume a queued prop.
    #[test]
    fn non_binding_lines_do_not_consume_props() {
        let src = r#"#@shader pass=mesh_opaque queue=1000
#@vertex position float3
#@prop _BaseColor color [1,1,1,1]
// a comment, not a binding
struct Foo {
    x: f32,
}
#@prop _BaseMap texture2d white
@group(1) @binding(3) var u_tex: texture_2d<f32>;
@group(1) @binding(4) var samp: sampler;
"#;
        let result = ShaderPreprocessor::process(src, &[]).unwrap();
        let props: Vec<(String, Option<u32>)> = result
            .meta
            .properties
            .iter()
            .map(|p| (p.name.clone(), p.binding))
            .collect();
        assert_eq!(
            props,
            vec![
                ("_BaseColor".to_string(), Some(3)),
                ("_BaseMap".to_string(), Some(4))
            ]
        );
    }

    #[test]
    fn include_inlines_once() {
        let dir = temp_shader_dir();
        fs::write(dir.join("common.wgsl"), "const FOO: f32 = 1.0;\n").unwrap();
        let root = r#"#@vertex none
#include "common.wgsl"
#include "common.wgsl"
fn main() {}
"#;
        let out = ShaderPreprocessor::process_at(root, &[], Some(&dir))
            .unwrap()
            .wgsl;
        assert_eq!(out.matches("const FOO").count(), 1);
        assert!(out.contains("fn main"));
    }

    #[test]
    fn include_nested_and_relative() {
        let dir = temp_shader_dir();
        fs::create_dir_all(dir.join("inc")).unwrap();
        fs::write(dir.join("inc/a.wgsl"), "#include \"../b.wgsl\"\n").unwrap();
        fs::write(dir.join("b.wgsl"), "const B: f32 = 2.0;\n").unwrap();
        let root = "#@vertex none\n#include \"inc/a.wgsl\"\n";
        let out = ShaderPreprocessor::process_at(root, &[], Some(&dir))
            .unwrap()
            .wgsl;
        assert!(out.contains("const B"));
    }

    #[test]
    fn include_cycle_errors() {
        let dir = temp_shader_dir();
        fs::write(dir.join("a.wgsl"), "#include \"b.wgsl\"\n").unwrap();
        fs::write(dir.join("b.wgsl"), "#include \"a.wgsl\"\n").unwrap();
        let err = ShaderPreprocessor::process_at("#include \"a.wgsl\"\n", &[], Some(&dir))
            .err()
            .expect("expected cycle error");
        assert!(matches!(err, ShaderError::IncludeCycle(_)));
    }

    #[test]
    fn include_internal_embedded() {
        let root = r#"#@vertex none
#include "internal://shaders/inc/dither.wgsl"
fn main() {}
"#;
        let out = ShaderPreprocessor::process_at(root, &[], Some(Path::new("/unused")))
            .unwrap()
            .wgsl;
        assert!(out.contains("fn dither_threshold"));
        assert!(out.contains("fn main()"));
    }

    #[test]
    fn include_no_base_errors() {
        let err = ShaderPreprocessor::process("#include \"x.wgsl\"\n", &[])
            .err()
            .expect("expected no-base error");
        assert!(matches!(err, ShaderError::IncludeNoBase));
    }

    #[test]
    fn shader_include_base_gamedir_relative() {
        let dir = temp_shader_dir();
        fs::create_dir_all(dir.join("shaders/inc")).unwrap();
        fs::write(dir.join("shaders/foo.wgsl"), "").unwrap();
        let base = ShaderPreprocessor::shader_include_base(&dir, "file://shaders/foo.wgsl")
            .unwrap()
            .canonicalize()
            .unwrap();
        let expect = dir.join("shaders").canonicalize().unwrap();
        assert_eq!(base, expect);
    }
}

#[cfg(test)]
mod particle_shader_tests {
    use super::*;

    /// Shader meta parsing on an inline source shaped like the engine's
    /// instanced particle shader: pass/blend tags, vertex layout stride,
    /// include expansion of the Bayer dither.
    #[test]
    fn particle_billboard_shader_meta() {
        let src = r#"
#@shader pass=mesh_transparent blend=additive
#@vertex position float3, ext_float2_0 float2, uv float2, atlas_rect float4, baked_color unorm8x4
#include "internal://shaders/inc/dither.wgsl"
@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }
"#;
        let out =
            ShaderPreprocessor::process_at(src, &[], Some(Path::new("/"))).expect("preprocess");
        assert_eq!(out.meta.pass, Some(RenderPass::MeshTransparent));
        assert_eq!(out.meta.blend, BlendMode::Additive);
        let layout = out.meta.vertex_layout.expect("#@vertex layout declared");
        assert_eq!(
            layout.stride, 48,
            "center f3 + corner f2 + uv f2 + atlas_rect f4 + color unorm8x4"
        );
        assert!(out.wgsl.contains("vs_main"));
        assert!(out.wgsl.contains("dither_keep"), "Bayer include expanded");
    }

    /// `#@shader cull=` overrides the per-pass face culling; the default is
    /// `Auto`, and any other value is an unknown key. A `#@shader` line
    /// inside a non-emitting `#ifdef` branch is skipped, so an ubershader
    /// can pick `cull=none` under a define.
    #[test]
    fn shader_cull_key() {
        let src_for = |cull: &str| {
            format!(
                "#@shader pass=mesh_opaque {cull}\n#@vertex position float3\n@vertex fn vs_main() -> @builtin(position) vec4<f32> {{ return vec4<f32>(0.0); }}"
            )
        };
        let out = ShaderPreprocessor::process_at(&src_for("cull=none"), &[], Some(Path::new("/")))
            .expect("preprocess");
        assert_eq!(out.meta.cull, CullMode::None);

        let out = ShaderPreprocessor::process_at(&src_for("cull=front"), &[], Some(Path::new("/")))
            .expect("preprocess");
        assert_eq!(out.meta.cull, CullMode::Front);

        let out = ShaderPreprocessor::process_at(&src_for(""), &[], Some(Path::new("/")))
            .expect("preprocess");
        assert_eq!(out.meta.cull, CullMode::Auto);

        let err = ShaderPreprocessor::process_at(&src_for("cull=both"), &[], Some(Path::new("/")));
        assert!(matches!(err, Err(ShaderError::UnknownShaderKey(_))));

        let ifdef_src = "#ifdef DOUBLE_SIDED\n#@shader pass=mesh_opaque cull=none\n#else\n#@shader pass=mesh_opaque\n#endif\n#@vertex position float3\n@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }";
        let out = ShaderPreprocessor::process_at(
            ifdef_src,
            &["DOUBLE_SIDED".into()],
            Some(Path::new("/")),
        )
        .expect("preprocess");
        assert_eq!(out.meta.cull, CullMode::None);
        let out = ShaderPreprocessor::process_at(ifdef_src, &[], Some(Path::new("/")))
            .expect("preprocess");
        assert_eq!(out.meta.cull, CullMode::Auto);
    }

    /// `#@shader filter=` picks the texture sampling of the materials; the
    /// default is nearest, and any other value is an unknown key.
    #[test]
    fn shader_filter_key() {
        let out = ShaderPreprocessor::process_at(
            "#@shader pass=mesh_opaque filter=linear\n#@vertex position float3\n@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
            &[],
            Some(Path::new("/")),
        )
        .expect("preprocess");
        assert_eq!(out.meta.texture_filter, TextureFilter::Linear);

        let out = ShaderPreprocessor::process_at(
            "#@shader pass=mesh_opaque\n#@vertex position float3\n@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
            &[],
            Some(Path::new("/")),
        )
        .expect("preprocess");
        assert_eq!(out.meta.texture_filter, TextureFilter::Nearest);

        let err = ShaderPreprocessor::process_at(
            "#@shader pass=mesh_opaque filter=crisp\n#@vertex position float3\n@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }",
            &[],
            Some(Path::new("/")),
        )
        .err()
        .expect("unknown filter value");
        assert!(matches!(err, ShaderError::UnknownShaderKey(k) if k == "filter=crisp"));
    }

    /// `#@shader define=NAME:cvar` binds a preprocessor define to a cvar
    /// (cvar-driven shader permutations): comma-separated pairs in one key,
    /// repeated `define=` keys accumulate; anything without a `NAME:cvar`
    /// shape is a parse error.
    #[test]
    fn shader_define_key() {
        let src_for = |define: &str| {
            format!(
                "#@shader pass=mesh_opaque {define}\n#@vertex position float3\n@vertex fn vs_main() -> @builtin(position) vec4<f32> {{ return vec4<f32>(0.0); }}"
            )
        };
        let out = ShaderPreprocessor::process_at(
            &src_for("define=FULLBRIGHT:r_fullbright"),
            &[],
            Some(Path::new("/")),
        )
        .expect("preprocess");
        assert_eq!(
            out.meta.cvar_defines,
            vec![CvarDefine {
                define: "FULLBRIGHT".into(),
                cvar: "r_fullbright".into()
            }]
        );

        // Multiple bindings comma-separated in one key (no spaces —
        // `#@shader` keys are whitespace-tokenized).
        let out = ShaderPreprocessor::process_at(
            &src_for("define=FULLBRIGHT:r_fullbright,ALPHA_CUT:r_alphacut"),
            &[],
            Some(Path::new("/")),
        )
        .expect("preprocess");
        assert_eq!(
            out.meta.cvar_defines,
            vec![
                CvarDefine {
                    define: "FULLBRIGHT".into(),
                    cvar: "r_fullbright".into()
                },
                CvarDefine {
                    define: "ALPHA_CUT".into(),
                    cvar: "r_alphacut".into()
                },
            ]
        );

        // Repeated `define=` keys accumulate.
        let out = ShaderPreprocessor::process_at(
            &src_for("define=FULLBRIGHT:r_fullbright define=AO:r_ao"),
            &[],
            Some(Path::new("/")),
        )
        .expect("preprocess");
        assert_eq!(out.meta.cvar_defines.len(), 2);

        for bad in [
            "define=FULLBRIGHT",
            "define=:r_fullbright",
            "define=FULLBRIGHT:",
        ] {
            let err = ShaderPreprocessor::process_at(&src_for(bad), &[], Some(Path::new("/")));
            assert!(
                matches!(err, Err(ShaderError::CvarDefineParse(_))),
                "{bad} must be rejected"
            );
        }

        // A `define=` inside a non-emitting `#ifdef` branch is skipped, like
        // every other `#@shader` key (ubershader pattern).
        let ifdef_src = "#ifdef DOUBLE_SIDED\n#@shader pass=mesh_opaque define=FULLBRIGHT:r_fullbright\n#else\n#@shader pass=mesh_opaque\n#endif\n#@vertex position float3\n@vertex fn vs_main() -> @builtin(position) vec4<f32> { return vec4<f32>(0.0); }";
        let out = ShaderPreprocessor::process_at(ifdef_src, &[], Some(Path::new("/")))
            .expect("preprocess");
        assert!(out.meta.cvar_defines.is_empty());
    }
}
