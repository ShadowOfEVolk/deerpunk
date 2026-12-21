//! Client-side UI widget list (not ECS). Load via UI assets / RmlUi; show/hide toggles visibility.

use std::collections::HashMap;
use std::ffi::CStr;

use deerpunk_ui::{DataModelOp, DataModelValue, UiDocument, UiRuntime};

struct Widget {
    /// Path used for load, e.g. `widgets/main_menu.rml`
    path: String,
    doc: UiDocument,
    visible: bool,
}

/// Manages loaded RmlUi documents. Id is a short name (`main_menu`) or relative path.
pub struct UiController {
    widgets: HashMap<String, Widget>,
    /// Host-synced `ui_log_widgets`; gates the `[ui]` widget lifecycle logs.
    log_widgets: bool,
}

impl UiController {
    pub fn new() -> Self {
        Self {
            widgets: HashMap::new(),
            log_widgets: false,
        }
    }

    /// Control the `[ui]` widget lifecycle logs (host syncs `ui_log_widgets`).
    pub fn set_log_widgets(&mut self, on: bool) {
        self.log_widgets = on;
    }

    /// Resolve id → asset path under `{gamedir}/ui`.
    pub fn resolve_path(id: &str) -> String {
        let id = id.trim().trim_start_matches('/');
        if id.is_empty() {
            return String::new();
        }
        if id.contains('/') || id.ends_with(".rml") {
            return id.to_string();
        }
        format!("widgets/{id}.rml")
    }

    /// Load document asset into the widget list (hidden until [`Self::show`]).
    /// Idempotent if already loaded with the same path.
    pub fn load(&mut self, ui: &UiRuntime, id: &str) -> Result<(), String> {
        let path = Self::resolve_path(id);
        if path.is_empty() {
            return Err("empty widget id".into());
        }
        let key = id.trim().to_string();
        if let Some(w) = self.widgets.get(&key) {
            if w.path == path {
                return Ok(());
            }
            self.widgets.remove(&key);
        }
        let doc = ui
            .load_document(&path)
            .ok_or_else(|| format!("failed to load ui document: {path}"))?;
        if self.log_widgets {
            log::info!("[ui] load id={key} path={path}");
        }
        self.widgets.insert(
            key,
            Widget {
                path,
                doc,
                visible: false,
            },
        );
        Ok(())
    }

    pub fn unload(&mut self, id: &str) -> Result<(), String> {
        let key = id.trim();
        if self.widgets.remove(key).is_some() {
            if self.log_widgets {
                log::info!("[ui] unload id={key}");
            }
            Ok(())
        } else {
            Err(format!("widget not loaded: {key}"))
        }
    }

    /// Close every loaded document (before RmlUi shutdown).
    pub fn clear(&mut self) {
        if self.widgets.is_empty() {
            return;
        }
        if self.log_widgets {
            log::info!("[ui] clear {} widgets", self.widgets.len());
        }
        self.widgets.clear();
    }

    pub fn show(&mut self, id: &str) -> Result<(), String> {
        let key = id.trim();
        let w = self
            .widgets
            .get_mut(key)
            .ok_or_else(|| format!("widget not loaded: {key}"))?;
        w.doc.show();
        w.visible = true;
        if self.log_widgets {
            log::info!("[ui] show id={key}");
        }
        Ok(())
    }

    pub fn hide(&mut self, id: &str) -> Result<(), String> {
        let key = id.trim();
        let w = self
            .widgets
            .get_mut(key)
            .ok_or_else(|| format!("widget not loaded: {key}"))?;
        w.doc.hide();
        w.visible = false;
        if self.log_widgets {
            log::info!("[ui] hide id={key}");
        }
        Ok(())
    }

    pub fn is_loaded(&self, id: &str) -> bool {
        self.widgets.contains_key(id.trim())
    }

    pub fn is_visible(&self, id: &str) -> bool {
        self.widgets
            .get(id.trim())
            .map(|w| w.visible)
            .unwrap_or(false)
    }

    /// True if any loaded document is shown (skip RmlUi update when false — saves CPU).
    pub fn any_visible(&self) -> bool {
        self.widgets.values().any(|w| w.visible)
    }

    pub(crate) fn dispatch_event(&self, event: &CStr) {
        for widget in self.widgets.values().filter(|widget| widget.visible) {
            widget.doc.dispatch_event(event);
        }
    }

    /// Set a variable on the widget document's `data-model` (field name from RML `data-bind`).
    pub fn data_model_set(
        &self,
        widget_id: &str,
        field: &str,
        value: DataModelValue,
    ) -> Result<(), String> {
        let key = widget_id.trim();
        let w = self
            .widgets
            .get(key)
            .ok_or_else(|| format!("widget not loaded: {key}"))?;
        if w.doc.data_model_set(field, value) {
            Ok(())
        } else {
            Err(format!(
                "data_model_set failed: widget={key} field={field} (no data-model or unknown model)"
            ))
        }
    }

    /// Apply a batch of path writes to the widget document's `data-model`.
    pub fn data_model_apply(&self, widget_id: &str, ops: &[DataModelOp]) -> Result<(), String> {
        let key = widget_id.trim();
        let w = self
            .widgets
            .get(key)
            .ok_or_else(|| format!("widget not loaded: {key}"))?;
        w.doc
            .data_model_apply(ops)
            .map_err(|e| format!("data_model_apply failed: widget={key}: {e}"))
    }
}

impl Default for UiController {
    fn default() -> Self {
        Self::new()
    }
}
