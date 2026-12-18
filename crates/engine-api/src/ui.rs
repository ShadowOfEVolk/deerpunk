use std::ffi::CString;

use crate::Resolver;

fn resolve(r: Resolver, name: &str) -> Option<*const ()> {
    let bytes = name.as_bytes();
    let ptr = r(bytes.as_ptr(), bytes.len());
    if ptr.is_null() {
        None
    } else {
        Some(ptr)
    }
}

type StrFn = extern "C" fn(*mut u8, *const u8, usize) -> i32;
type DocFieldBoolFn = extern "C" fn(*mut u8, *const u8, usize, *const u8, usize, i32) -> i32;
type DocFieldF32Fn = extern "C" fn(*mut u8, *const u8, usize, *const u8, usize, f32) -> i32;
type DocFieldStrFn =
    extern "C" fn(*mut u8, *const u8, usize, *const u8, usize, *const u8, usize) -> i32;

/// Value for [`UiApi::data_model_set`] (RmlUi `data-model` field).
#[derive(Clone, Debug)]
pub enum DataModelValue {
    Bool(bool),
    Number(f64),
    String(String),
}

/// One batched write for [`UiApi::data_model_apply`] (path semantics mirror
/// `rmlui_data_model_op_t` in `3rdparty/rmlui-sys/api.h`).
#[derive(Clone, Debug)]
pub struct DataModelOp {
    /// Dotted path (`health`, `rows.2.icon`); digit-only segments are 1-based
    /// Lua array indices, others are string keys. The root must be a variable
    /// name.
    pub path: String,
    pub value: DataModelOpValue,
}

/// Value payload for [`DataModelOp`].
#[derive(Clone, Debug)]
pub enum DataModelOpValue {
    Bool(bool),
    Number(f64),
    String(String),
    /// Set the length of the Lua array at the op path (grow → empty tables).
    Resize(usize),
}

type DataModelApplyFn = extern "C" fn(
    *mut u8,
    *const u8,
    usize,
    *const deerpunk_engine_common::data_model_op::DataModelOp,
    usize,
) -> i32;

/// Client UI widget list API (`v1:ui:*`).
pub struct UiApi {
    ctx: *mut u8,
    // Client UI: a dedicated host omits these methods, so every field
    // resolves lazily (`None`) and `new` never fails.
    load_fn: Option<StrFn>,
    unload_fn: Option<StrFn>,
    show_fn: Option<StrFn>,
    hide_fn: Option<StrFn>,
    lua_eval_fn: Option<StrFn>,
    data_model_set_bool_fn: Option<DocFieldBoolFn>,
    data_model_set_number_fn: Option<DocFieldF32Fn>,
    data_model_set_string_fn: Option<DocFieldStrFn>,
    data_model_apply_fn: Option<DataModelApplyFn>,
    alloc_texture_fn: Option<extern "C" fn(*mut u8) -> u32>,
}

unsafe impl Send for UiApi {}
unsafe impl Sync for UiApi {}

impl UiApi {
    pub fn new(ctx: *mut u8, r: Resolver) -> Self {
        Self {
            ctx,
            load_fn: resolve(r, "v1:ui:load").map(|p| unsafe { crate::fn_from_erased(p) }),
            unload_fn: resolve(r, "v1:ui:unload").map(|p| unsafe { crate::fn_from_erased(p) }),
            show_fn: resolve(r, "v1:ui:show").map(|p| unsafe { crate::fn_from_erased(p) }),
            hide_fn: resolve(r, "v1:ui:hide").map(|p| unsafe { crate::fn_from_erased(p) }),
            lua_eval_fn: resolve(r, "v1:ui:lua_eval").map(|p| unsafe { crate::fn_from_erased(p) }),
            data_model_set_bool_fn: resolve(r, "v1:ui:data_model_set_bool")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            data_model_set_number_fn: resolve(r, "v1:ui:data_model_set_number")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            data_model_set_string_fn: resolve(r, "v1:ui:data_model_set_string")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            data_model_apply_fn: resolve(r, "v1:ui:data_model_apply")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
            alloc_texture_fn: resolve(r, "v1:ui:alloc_texture")
                .map(|p| unsafe { crate::fn_from_erased(p) }),
        }
    }

    /// Claims a UI texture id without an upload. A camera-texture preview
    /// does not need this: its handle doubles as the UI texture id (the
    /// renderer links `preview://<handle>` automatically). Returns 1 (white
    /// fallback) when the UI runtime is down.
    pub fn alloc_texture(&self) -> u32 {
        (crate::optional_fn(&self.alloc_texture_fn, "v1:ui:alloc_texture"))(self.ctx)
    }

    fn doc_field_call_bool(
        f: DocFieldBoolFn,
        ctx: *mut u8,
        doc: &str,
        field: &str,
        v: bool,
    ) -> Result<(), String> {
        let doc_b = doc.as_bytes();
        let field_b = field.as_bytes();
        let rc = f(
            ctx,
            doc_b.as_ptr(),
            doc_b.len(),
            field_b.as_ptr(),
            field_b.len(),
            v as i32,
        );
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("data_model_set_bool failed: {doc}.{field}"))
        }
    }

    fn doc_field_call_f32(
        f: DocFieldF32Fn,
        ctx: *mut u8,
        doc: &str,
        field: &str,
        v: f32,
    ) -> Result<(), String> {
        let doc_b = doc.as_bytes();
        let field_b = field.as_bytes();
        let rc = f(
            ctx,
            doc_b.as_ptr(),
            doc_b.len(),
            field_b.as_ptr(),
            field_b.len(),
            v,
        );
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("data_model_set_number failed: {doc}.{field}"))
        }
    }

    fn doc_field_call_str(
        f: DocFieldStrFn,
        ctx: *mut u8,
        doc: &str,
        field: &str,
        value: &str,
    ) -> Result<(), String> {
        let doc_b = doc.as_bytes();
        let field_b = field.as_bytes();
        let val_b = value.as_bytes();
        let rc = f(
            ctx,
            doc_b.as_ptr(),
            doc_b.len(),
            field_b.as_ptr(),
            field_b.len(),
            val_b.as_ptr(),
            val_b.len(),
        );
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("data_model_set_string failed: {doc}.{field}"))
        }
    }

    fn call(f: StrFn, ctx: *mut u8, id: &str) -> Result<(), String> {
        let bytes = id.as_bytes();
        let rc = f(ctx, bytes.as_ptr(), bytes.len());
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("ui op failed: {id}"))
        }
    }

    /// Load document into the widget list (hidden). Id: `main_menu` or `widgets/main_menu.rml`.
    pub fn load(&self, id: &str) -> Result<(), String> {
        Self::call(
            crate::optional_fn(&self.load_fn, "v1:ui:load"),
            self.ctx,
            id,
        )
    }

    pub fn unload(&self, id: &str) -> Result<(), String> {
        Self::call(
            crate::optional_fn(&self.unload_fn, "v1:ui:unload"),
            self.ctx,
            id,
        )
    }

    pub fn show(&self, id: &str) -> Result<(), String> {
        Self::call(
            crate::optional_fn(&self.show_fn, "v1:ui:show"),
            self.ctx,
            id,
        )
    }

    pub fn hide(&self, id: &str) -> Result<(), String> {
        Self::call(
            crate::optional_fn(&self.hide_fn, "v1:ui:hide"),
            self.ctx,
            id,
        )
    }

    /// Execute Lua in the RmlUi interpreter (content-owned HUD / menus).
    pub fn lua_eval(&self, code: &str) -> Result<(), String> {
        Self::call(
            crate::optional_fn(&self.lua_eval_fn, "v1:ui:lua_eval"),
            self.ctx,
            code,
        )
    }

    /// Set a field on the widget document's `data-model` (`data-bind` / `data-class-*` names).
    pub fn data_model_set(
        &self,
        document: &str,
        field: &str,
        value: DataModelValue,
    ) -> Result<(), String> {
        match value {
            DataModelValue::Bool(v) => Self::doc_field_call_bool(
                crate::optional_fn(&self.data_model_set_bool_fn, "v1:ui:data_model_set_bool"),
                self.ctx,
                document,
                field,
                v,
            ),
            DataModelValue::Number(v) => Self::doc_field_call_f32(
                crate::optional_fn(
                    &self.data_model_set_number_fn,
                    "v1:ui:data_model_set_number",
                ),
                self.ctx,
                document,
                field,
                v as f32,
            ),
            DataModelValue::String(v) => Self::doc_field_call_str(
                crate::optional_fn(
                    &self.data_model_set_string_fn,
                    "v1:ui:data_model_set_string",
                ),
                self.ctx,
                document,
                field,
                &v,
            ),
        }
    }

    /// Apply a batch of path writes to the widget document's `data-model`.
    /// Ops apply in order; the first failed op stops the batch (earlier ops
    /// stay applied) and the failure is logged host-side with the op index.
    /// A missing/unknown `data-model` surfaces as `Err` mentioning op 0 —
    /// check the host log to tell them apart.
    pub fn data_model_apply(&self, document: &str, ops: &[DataModelOp]) -> Result<(), String> {
        // NUL buffers stay address-stable (boxed) and alive until the call.
        let mut strings: Vec<Box<CString>> = Vec::with_capacity(ops.len());
        let mut raw: Vec<deerpunk_engine_common::data_model_op::DataModelOp> =
            Vec::with_capacity(ops.len());
        for (i, op) in ops.iter().enumerate() {
            let path_c = CString::new(op.path.as_str())
                .map_err(|_| format!("data_model_apply: op {i}: path contains NUL"))?;
            strings.push(Box::new(path_c));
            let path_ptr = strings.last().unwrap().as_ptr();
            let mut value = deerpunk_engine_common::data_model_op::DataModelOpValue { num: 0.0 };
            let tag = match &op.value {
                DataModelOpValue::Bool(v) => {
                    value.b = *v as i32;
                    deerpunk_engine_common::data_model_op::DATA_MODEL_OP_BOOL
                }
                DataModelOpValue::Number(v) => {
                    value.num = *v;
                    deerpunk_engine_common::data_model_op::DATA_MODEL_OP_NUMBER
                }
                DataModelOpValue::String(v) => {
                    let value_c = CString::new(v.as_str())
                        .map_err(|_| format!("data_model_apply: op {i}: value contains NUL"))?;
                    strings.push(Box::new(value_c));
                    value.string = strings.last().unwrap().as_ptr();
                    deerpunk_engine_common::data_model_op::DATA_MODEL_OP_STRING
                }
                DataModelOpValue::Resize(len) => {
                    value.len = *len as i64;
                    deerpunk_engine_common::data_model_op::DATA_MODEL_OP_RESIZE
                }
            };
            raw.push(deerpunk_engine_common::data_model_op::DataModelOp {
                path: path_ptr,
                tag,
                _pad: [0; 7],
                value,
            });
        }
        let doc_b = document.as_bytes();
        let rc = (crate::optional_fn(&self.data_model_apply_fn, "v1:ui:data_model_apply"))(
            self.ctx,
            doc_b.as_ptr(),
            doc_b.len(),
            raw.as_ptr(),
            raw.len(),
        );
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("data_model_apply failed: {document} (rc {rc})"))
        }
    }
}
