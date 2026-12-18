//! GPU light grid parity: the compute sampling pass must reproduce the CPU
//! sampler (`LightGrid::sample`) — the same trilinear semantics, seam
//! renormalization, negative coordinates, slot (lightstyle) updates without a
//! probe reupload, and the missing-vs-valid-black distinction.
//!
//! Skips when the host has no usable GPU adapter. Readback is test-only.

use deerpunk_engine_client::lightgrid::LightGrid;
use deerpunk_engine_common::cvar::CvarSystem;
use deerpunk_engine_ffi::lightgrid::{
    LightGridChunkCoord, LightGridLayer, LightGridRgb, LightGridSample, LIGHTGRID_FILTER_TRILINEAR,
};
use deerpunk_engine_renderer::lightgrid_gpu::LightGridGpu;
use deerpunk_engine_renderer::Gpu;

fn rgb(r: f32, g: f32, b: f32) -> LightGridRgb {
    LightGridRgb { r, g, b }
}

fn coord(x: i32, y: i32, z: i32) -> LightGridChunkCoord {
    LightGridChunkCoord { x, y, z }
}

fn layer(slot: u32, probes: &[LightGridRgb]) -> LightGridLayer {
    LightGridLayer {
        slot,
        probes: probes.as_ptr(),
        probe_count: probes.len(),
    }
}

const POSITIONS: [[f32; 3]; 6] = [
    [0.5, 0.5, 0.5],   // chunk 0, on the slot-0/slot-1 sum
    [1.5, 0.5, 0.5],   // chunk 0, probe center
    [2.0, 0.5, 0.5],   // seam between chunk 0 and the black chunk 1
    [-0.5, 0.5, 0.5],  // negative coordinate → chunk -1
    [2.5, 0.5, 0.5],   // present black chunk 1 (valid, rgb 0)
    [100.0, 0.5, 0.5], // absent chunk → miss
];

/// Apply the pending CPU export, submit `POSITIONS`, run the sampling pass,
/// and read back `(cpu_samples, gpu_results)` in submit order.
fn run_round(
    gpu: &Gpu,
    cpu_grid: &mut LightGrid,
    gpu_grid: &mut LightGridGpu,
) -> (Vec<LightGridSample>, Vec<[f32; 4]>) {
    let export = cpu_grid.take_gpu_export().expect("pending export");
    let queue = &gpu.queue;
    assert!(
        gpu_grid.sync(queue, Some(&export), true),
        "grid should be active after a non-empty export"
    );

    let indices: Vec<u32> = POSITIONS
        .iter()
        .map(|p| gpu_grid.submit(*p).expect("submit"))
        .collect();
    let cpu: Vec<LightGridSample> = POSITIONS
        .iter()
        .map(|p| cpu_grid.sample(*p, LIGHTGRID_FILTER_TRILINEAR))
        .collect();

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("lightgrid_parity"),
        });
    gpu_grid.encode(queue, &mut encoder, 0);
    let size = gpu_grid.result_buffer().size();
    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("lightgrid_readback"),
        size,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(gpu_grid.result_buffer(), 0, &staging, 0, size);
    queue.submit([encoder.finish()]);

    let slice = staging.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    gpu.device
        .poll(wgpu::PollType::wait_indefinitely())
        .expect("device poll");
    rx.recv().expect("map callback").expect("map");

    let data = slice.get_mapped_range().expect("mapped range");
    let results: &[[f32; 4]] = bytemuck::cast_slice(&data[..]);
    let picked: Vec<[f32; 4]> = indices.iter().map(|&i| results[i as usize]).collect();
    drop(data);
    (cpu, picked)
}

fn assert_close(pos: [f32; 3], gpu: [f32; 4], cpu: LightGridSample) {
    if cpu.valid {
        assert!(
            gpu[3] > 0.5,
            "position {pos:?}: CPU valid but GPU invalid {gpu:?}"
        );
        let expected = [cpu.rgb.r, cpu.rgb.g, cpu.rgb.b];
        for k in 0..3 {
            let diff = (gpu[k] - expected[k]).abs();
            assert!(
                diff <= 1e-5 * expected[k].abs().max(1.0),
                "position {pos:?} channel {k}: GPU {} vs CPU {}",
                gpu[k],
                expected[k]
            );
        }
    } else {
        assert!(
            gpu[3] <= 0.5,
            "position {pos:?}: CPU miss but GPU valid {gpu:?}"
        );
    }
}

#[test]
fn gpu_light_grid_matches_cpu_sampler() {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor::new_without_display_handle());
    if pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions::default()))
        .is_err()
    {
        eprintln!("[lightgrid parity] no GPU adapter; skipping");
        return;
    }
    let gpu = Gpu::new(&instance, None);

    // 2 probes per axis at spacing 1 in a 2-unit chunk: small enough to
    // enumerate the probe lattice by hand.
    let cvar = CvarSystem::new();
    cvar.ensure_initialized();
    cvar.set("r_lightgrid_chunk_size", "2");
    cvar.set("r_lightgrid_probe_spacing", "1");
    let mut cpu_grid = LightGrid::new();
    assert!(
        cpu_grid.apply_config(&cvar),
        "config change resets the grid"
    );
    assert!(cpu_grid.set_slot(1, rgb(1.0, 1.0, 1.0)));

    let red = vec![rgb(1.0, 0.0, 0.0); 8];
    let green = vec![rgb(0.0, 1.0, 0.0); 8];
    let black = vec![rgb(0.0, 0.0, 0.0); 8];
    let blue = vec![rgb(0.0, 0.0, 1.0); 8];
    assert!(cpu_grid.upload_chunk(coord(0, 0, 0), &[layer(0, &red), layer(1, &green)]));
    assert!(cpu_grid.upload_chunk(coord(1, 0, 0), &[layer(0, &black)]));
    assert!(cpu_grid.upload_chunk(coord(-1, 0, 0), &[layer(0, &blue)]));

    let mut gpu_grid = LightGridGpu::new(&gpu.device);

    // Round 1: initial data.
    let (cpu, gpu_results) = run_round(&gpu, &mut cpu_grid, &mut gpu_grid);
    for (i, pos) in POSITIONS.iter().enumerate() {
        assert_close(*pos, gpu_results[i], cpu[i]);
    }

    // Round 2: a lightstyle-style slot update must rescale the sample without
    // any probe reupload (the export carries slots only).
    assert!(cpu_grid.set_slot(1, rgb(0.5, 0.25, 2.0)));
    let (cpu, gpu_results) = run_round(&gpu, &mut cpu_grid, &mut gpu_grid);
    for (i, pos) in POSITIONS.iter().enumerate() {
        assert_close(*pos, gpu_results[i], cpu[i]);
    }
}
