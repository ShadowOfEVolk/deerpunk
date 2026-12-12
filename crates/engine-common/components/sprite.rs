//! `Sprite3D` — world-space billboard sprite (generic engine component).
//!
//! Текстуру задаёт `uri` (ресурс-лоадер, например `sprite://cursor.spr`),
//! тон — `tint`, подоброканваса — `uv_rect` (спрайт-листы: рисуем кусок
//! текстуры, а не весь лист; по умолчанию весь). Размер задаёт scale
//! энтити (квадрат-примитив ±0.5).
//!
//! Рендер: клиентский sprite-sync (`engine-client`) материализует на энтити
//! `Mesh3D` (quad с UV, вписанными в `uv_rect`) + `DrawMaterial` (internal
//! шейдер `sprite3d.wgsl`, билборд в vertex-стадии) — вся механика мешей
//! (куллинг, сортировка, прозрачность) переиспользуется как есть.

/// Максимальный размер URI спрайта в байтах (NUL-padded).
pub const SPRITE3D_URI_MAX: usize = 256;

/// Режим размера спрайта.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SpriteSizeMode {
    /// `scale` энтити = размер в мировых юнитах (квадрат ±0.5 × scale).
    #[default]
    World,
    /// Постоянный экранный размер: смещение билборда масштабируется глубиной
    ///.view — NDC-размер не зависит от дистанции, `scale` становится
    /// относительным множителем (1.0 ≈ базовый калибровочный размер).
    Screen,
}

/// Отношение к буферу глубины.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum SpriteDepth {
    /// Обычный: тест глубины (`LessEqual`), затенение глубиной работает.
    #[default]
    Normal,
    /// Игнорирует буфер глубины: всегда рисуется поверх, глубину не пишет
    /// (маркеры, HUD-оподобные оверлеи в мире).
    NoDepth,
}

/// World-space billboard: texture URI + UV sub-rect + tint; размер — scale
/// энтити.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sprite3D {
    /// Texture URI (loader route, NUL-padded).
    pub uri: [u8; SPRITE3D_URI_MAX],
    pub uri_len: u16,
    /// Blend flag in the former padding word: 0 = alpha, 1 = additive.
    pub additive: u16,
    /// Sub-rect of the texture to draw: `(u0, v0, u1, v1)`, `v = 0` — верх
    /// изображения. Default `(0, 0, 1, 1)` = весь канвас (спрайт-листы
    /// рисуют кусок через этот прямоугольник).
    pub uv_rect: [f32; 4],
    /// Linear RGBA tint, multiplied over the texture.
    pub tint: [f32; 4],
    /// Режим размера: мировые юниты или постоянный экранный размер.
    pub size_mode: SpriteSizeMode,
    /// Тест/запись глубины: обычный или полный игнор.
    pub depth: SpriteDepth,
}

impl Default for Sprite3D {
    fn default() -> Self {
        Self {
            uri: [0; SPRITE3D_URI_MAX],
            uri_len: 0,
            additive: 0,
            uv_rect: [0.0, 0.0, 1.0, 1.0],
            tint: [1.0, 1.0, 1.0, 1.0],
            size_mode: SpriteSizeMode::World,
            depth: SpriteDepth::Normal,
        }
    }
}

impl Sprite3D {
    pub fn with_uri(uri: &str) -> Self {
        let mut s = Self::default();
        s.set_uri(uri);
        s
    }

    pub fn set_uri(&mut self, uri: &str) {
        let bytes = uri.as_bytes();
        let n = bytes.len().min(SPRITE3D_URI_MAX);
        self.uri[..n].copy_from_slice(&bytes[..n]);
        if n < SPRITE3D_URI_MAX {
            self.uri[n..].fill(0);
        }
        self.uri_len = n as u16;
    }

    pub fn uri_str(&self) -> &str {
        let n = (self.uri_len as usize).min(SPRITE3D_URI_MAX);
        std::str::from_utf8(&self.uri[..n]).unwrap_or("")
    }

    pub fn with_uv_rect(mut self, rect: [f32; 4]) -> Self {
        self.uv_rect = rect;
        self
    }

    pub fn with_tint(mut self, tint: [f32; 4]) -> Self {
        self.tint = tint;
        self
    }

    pub fn with_screen_size(mut self) -> Self {
        self.size_mode = SpriteSizeMode::Screen;
        self
    }

    pub fn with_no_depth(mut self) -> Self {
        self.depth = SpriteDepth::NoDepth;
        self
    }
}
