//! wgpu instance handles. Surface, depth targets, and passes live on [`crate::renderer::Renderer`].

use crate::texture_pool::MAX_TEXTURE_SET_ENTRIES;

/// Device features the GPU-driven scene path is built on.
///
/// There is no fallback renderer: every mesh texture is one entry of a single
/// flat binding array sampled by slot index, multi-draw indirect addresses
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

/// Device limits above the WebGPU baseline: the mesh fragment stage binds
/// one [`MAX_TEXTURE_SET_ENTRIES`]-entry flat texture array. The array
/// travels as a single bindless argument buffer (Metal: one pointer-table
/// slot), so only the array length hits
/// `max_binding_array_elements_per_shader_stage`; the few non-array textures
/// of the same stage (shadow map, AO, DDGI atlases) count separately toward
/// `max_sampled_textures_per_shader_stage`. The value is Metal's per-stage
/// floor for Apple GPUs.
fn required_limits() -> wgpu::Limits {
    wgpu::Limits {
        max_binding_array_elements_per_shader_stage: MAX_TEXTURE_SET_ENTRIES,
        max_sampled_textures_per_shader_stage: MAX_TEXTURE_SET_ENTRIES,
        ..wgpu::Limits::default()
    }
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
        let required_limits = required_limits();
        let mut exceeded = Vec::new();
        required_limits.check_limits_with_fail_fn(&adapter.limits(), false, |name, needed, has| {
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
                    .union(TIMESTAMP_QUERY.intersection(features))
                    .union(TIMESTAMP_QUERY_INSIDE_ENCODERS.intersection(features)),
                required_limits,
                ..Default::default()
            }),
        )
        .expect("no device for wgpu");
        // Startup diagnostic: which timestamp path the timer will use.
        log::info!(
            "[gpu] {} [{:?}]: gpu timestamps {}",
            info.name,
            info.backend,
            if !timestamps {
                "off"
            } else if timestamps_inside_encoders {
                "in-encoder"
            } else {
                "pass-boundary"
            }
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
