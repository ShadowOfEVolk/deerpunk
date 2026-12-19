//! wgpu instance handles. Surface, depth targets, and passes live on [`crate::renderer::Renderer`].

use std::borrow::Cow;

pub(crate) const COOKIE_SLOTS: u32 = crate::renderer::MAX_SPOT_LIGHTS as u32;
const MIN_TEXTURE_PAGE_SIZE: u32 = 4 + 4 + COOKIE_SLOTS; // Defaults and one full material.
const MAX_TEXTURE_PAGE_SIZE: u32 = 4096;

// Shadow, AO, two DDGI atlases, scene color, and the decal buffer.
const MESH_OTHER_SAMPLED_TEXTURES: u32 = 6;

/// Device features the GPU-driven scene path is built on.
///
/// There is no fallback renderer: mesh shaders index a texture page's binding
/// array by page-local slot, multi-draw indirect addresses
/// scene slots through `first_instance`, and line rasterization draws the
/// wireframe mode.
const REQUIRED_FEATURES: wgpu::Features = wgpu::Features::POLYGON_MODE_LINE
    .union(wgpu::Features::INDIRECT_FIRST_INSTANCE)
    .union(wgpu::Features::TEXTURE_BINDING_ARRAY)
    .union(wgpu::Features::SAMPLED_TEXTURE_AND_STORAGE_BUFFER_ARRAY_NON_UNIFORM_INDEXING);

/// Block-compression families the texture pool may upload, enabled when
/// the adapter decodes them (Apple GPUs: both; desktop: at least BC).
/// Compressed textures from machines without a family degrade to the white
/// slot with a logged error instead of failing the device request.
const COMPRESSION_FEATURES: wgpu::Features =
    wgpu::Features::TEXTURE_COMPRESSION_BC.union(wgpu::Features::TEXTURE_COMPRESSION_ASTC);

/// Adapter capability below the WebGPU baseline that the scene path needs:
/// `INDIRECT_EXECUTION` carries multi-draw indirect and compute dispatch.
const REQUIRED_DOWNLEVEL: wgpu::DownlevelFlags = wgpu::DownlevelFlags::INDIRECT_EXECUTION;

/// Optional frame-timestamp features (`r_speeds` GPU ms). `TIMESTAMP_QUERY` is
/// the capability the timer needs; `TIMESTAMP_QUERY_INSIDE_ENCODERS` selects the
/// direct `write_timestamp` path. Apple Metal has the former but not the
/// latter (it samples at stage boundaries only), so the timer then writes each
/// marker with an otherwise empty compute pass carrying `timestamp_writes`.
const TIMESTAMP_QUERY: wgpu::Features = wgpu::Features::TIMESTAMP_QUERY;
const TIMESTAMP_QUERY_INSIDE_ENCODERS: wgpu::Features =
    wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS;

fn texture_page_size_from_limits(limits: &wgpu::Limits) -> u32 {
    // wgpu validates arrays separately, and Metal binds the array via one
    // argument buffer. Still budget the complete stage's sampled textures
    // so a large advertised array limit cannot dominate the device request.
    limits
        .max_sampled_textures_per_shader_stage
        .saturating_sub(MESH_OTHER_SAMPLED_TEXTURES)
        .min(limits.max_binding_array_elements_per_shader_stage)
        .min(MAX_TEXTURE_PAGE_SIZE)
}

/// Texture capacity per renderer page, including space for spotlight cookies.
pub fn texture_page_size(device: &wgpu::Device) -> u32 {
    texture_page_size_from_limits(&device.limits())
}

fn required_limits(page_size: u32) -> wgpu::Limits {
    wgpu::Limits {
        max_binding_array_elements_per_shader_stage: page_size,
        max_sampled_textures_per_shader_stage: page_size + MESH_OTHER_SAMPLED_TEXTURES,
        ..wgpu::Limits::default()
    }
}

pub(crate) fn specialize_texture_page_wgsl<'a>(
    device: &wgpu::Device,
    wgsl: &'a str,
) -> Cow<'a, str> {
    // Use fixed WGSL arrays: Naga can emit a runtime descriptor array type
    // for an unsized declaration, but wgpu's Vulkan path doesn't enable it.
    const PAGE_SIZE_DECL: &str = "const TEXTURE_PAGE_SIZE: u32 = 40u;";
    let Some((before, after)) = wgsl.split_once(PAGE_SIZE_DECL) else {
        return Cow::Borrowed(wgsl);
    };
    let size = texture_page_size(device);
    Cow::Owned(format!(
        "{before}const TEXTURE_PAGE_SIZE: u32 = {size}u;{after}"
    ))
}

/// Adapter, device, and queue for one renderer.
///
/// Swapchain surface and depth textures stay on the renderer: they follow the window
/// and the camera targets, not the device lifetime.
pub struct Gpu {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// `DownlevelFlags::INDIRECT_EXECUTION` — multi-draw indirect draws
    /// (wgpu 30 carries this as a downlevel capability, not a device feature).
    pub multi_draw_indirect: bool,
    /// `Features::INDIRECT_FIRST_INSTANCE`.
    pub indirect_first_instance: bool,
    /// `TIMESTAMP_QUERY` is enabled; GPU frame timestamps can be recorded.
    /// False on backends without it.
    pub timestamps: bool,
    /// `TIMESTAMP_QUERY_INSIDE_ENCODERS` is enabled: the timer writes markers
    /// directly into the encoder. False on Metal, where each marker is an
    /// empty compute pass with `timestamp_writes`.
    pub timestamps_inside_encoders: bool,
}

impl Gpu {
    /// Pick an adapter compatible with `compatible_surface` when one is given.
    ///
    /// # Panics
    ///
    /// Panics when no adapter is available, or when the adapter lacks any
    /// capability in [`REQUIRED_FEATURES`], [`REQUIRED_DOWNLEVEL`] or
    /// [`required_limits`]. The renderer has no second path for weaker devices.
    pub fn new(instance: &wgpu::Instance, compatible_surface: Option<&wgpu::Surface<'_>>) -> Self {
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            compatible_surface,
            ..Default::default()
        }))
        .expect("no adapter for wgpu");
        let info = adapter.get_info();
        let missing_features = REQUIRED_FEATURES.difference(adapter.features());
        if !missing_features.is_empty() {
            panic!(
                "adapter {} [{:?}] lacks device features required by the renderer: {missing_features:?}",
                info.name, info.backend
            );
        }
        let missing_downlevel =
            REQUIRED_DOWNLEVEL.difference(adapter.get_downlevel_capabilities().flags);
        if !missing_downlevel.is_empty() {
            panic!(
                "adapter {} [{:?}] lacks downlevel capabilities required by the renderer: {missing_downlevel:?}",
                info.name, info.backend
            );
        }
        let adapter_limits = adapter.limits();
        let page_size = texture_page_size_from_limits(&adapter_limits);
        let required_limits = required_limits(page_size.max(MIN_TEXTURE_PAGE_SIZE));
        let mut exceeded = Vec::new();
        required_limits.check_limits_with_fail_fn(&adapter_limits, false, |name, needed, has| {
            exceeded.push(format!("{name}: need {needed}, adapter has {has}"));
        });
        if !exceeded.is_empty() {
            panic!(
                "adapter {} [{:?}] lacks device limits required by the renderer: {}",
                info.name,
                info.backend,
                exceeded.join(", ")
            );
        }
        let features = adapter.features();
        let timestamps = features.contains(TIMESTAMP_QUERY);
        let timestamps_inside_encoders = features.contains(TIMESTAMP_QUERY_INSIDE_ENCODERS);
        let (device, queue) = pollster::block_on(
            adapter.request_device(&wgpu::DeviceDescriptor {
                required_features: REQUIRED_FEATURES
                    .union(COMPRESSION_FEATURES.intersection(features))
                    .union(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY.intersection(features))
                    .union(TIMESTAMP_QUERY.intersection(features))
                    .union(TIMESTAMP_QUERY_INSIDE_ENCODERS.intersection(features)),
                required_limits,
                ..Default::default()
            }),
        )
        .expect("no device for wgpu");
        // Compact one-time initialization report: actual device, backend/
        // driver, enabled optional capabilities vs. what the adapter offers,
        // and the render paths they select. Emitted here (device creation),
        // never on surface resize.
        let device_features = device.features();
        let adapter_features = adapter.features();
        let timestamp_ui = if !timestamps {
            "off"
        } else if timestamps_inside_encoders {
            "in-encoder"
        } else {
            "pass-boundary"
        };
        let driver = if info.driver.is_empty() {
            "?".to_string()
        } else {
            info.driver.clone()
        };
        log::info!(
            "[gpu] {} [{:?} driver={} type={:?}]: required features ok; optional enabled/available: BC {}/{} ASTC {}/{} timestamps {}/{}; texture page {} ({} cookie slots, partial {}), sampled/stage {}, binding-array/stage {}",
            info.name,
            info.backend,
            driver,
            info.device_type,
            device_features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
            adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_BC),
            device_features.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC),
            adapter_features.contains(wgpu::Features::TEXTURE_COMPRESSION_ASTC),
            timestamp_ui,
            adapter_features.contains(TIMESTAMP_QUERY),
            texture_page_size(&device),
            COOKIE_SLOTS,
            device_features.contains(wgpu::Features::PARTIALLY_BOUND_BINDING_ARRAY),
            adapter_limits.max_sampled_textures_per_shader_stage,
            adapter_limits.max_binding_array_elements_per_shader_stage,
        );
        // Validation errors must never vanish silently: the default handler
        // only routes through the log crate, which may not be wired in every
        // host — surface them explicitly.
        device.on_uncaptured_error(std::sync::Arc::new(|e| {
            log::error!("[wgpu] uncaptured: {e}");
        }));
        let multi_draw_indirect = adapter
            .get_downlevel_capabilities()
            .flags
            .contains(wgpu::DownlevelFlags::INDIRECT_EXECUTION);
        let indirect_first_instance = adapter
            .features()
            .contains(wgpu::Features::INDIRECT_FIRST_INSTANCE);
        Self {
            adapter,
            device,
            queue,
            multi_draw_indirect,
            indirect_first_instance,
            timestamps,
            timestamps_inside_encoders,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texture_page_fits_fragment_stage_and_array_limits() {
        for (sampled, array, expected) in [
            (96, 1_000_000, 90), // macOS Metal
            (128, 64, 64),       // Binding array is the tighter limit.
            (8192, 8192, 4096),  // Do not request needlessly large pages.
            (46, 40, 40),        // Exactly enough for defaults, one material, and cookies.
            (45, 40, 39),        // The requested minimum will be rejected.
            (4, 100, 0),         // No stage capacity remains.
        ] {
            let limits = wgpu::Limits {
                max_sampled_textures_per_shader_stage: sampled,
                max_binding_array_elements_per_shader_stage: array,
                ..wgpu::Limits::default()
            };
            assert_eq!(texture_page_size_from_limits(&limits), expected);
            let requested = required_limits(expected.max(MIN_TEXTURE_PAGE_SIZE));
            assert_eq!(
                requested.check_limits(&limits),
                expected >= MIN_TEXTURE_PAGE_SIZE
            );
            assert_eq!(
                texture_page_size_from_limits(&requested),
                expected.max(MIN_TEXTURE_PAGE_SIZE),
            );
        }
    }
}
