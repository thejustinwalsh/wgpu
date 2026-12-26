use wgpu::{
    util::DeviceExt, ComputePassTimestampWrites, Features, InstanceFlags,
    QUERY_RESOLVE_BUFFER_ALIGNMENT,
};
use wgpu_test::{
    apply, gpu_test, FailureCase, GpuTestConfiguration, GpuTestInitializer, TestParameters,
    TestingContext,
};

pub fn all_tests(vec: &mut Vec<GpuTestInitializer>) {
    vec.push(TIMESTAMP_QUERY);
    vec.push(TIMESTAMP_QUERY_RESOLVE_AFTER_PASS);
}

const SHADER: &str = r#"
@compute @workgroup_size(1)
fn main() {
    return;
}
"#;

const ITERATIONS: u32 = 10;

const QUERIES_PER_ITERATION: u32 = 2;
const TOTAL_QUERIES: u32 = QUERIES_PER_ITERATION * ITERATIONS;

#[apply(gpu_test!)]
static TIMESTAMP_QUERY: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .expect_fail(FailureCase::webgl2())
            .test_features_limits()
            .features(Features::TIMESTAMP_QUERY)
            // Ensure timestamp normalization functions correctly
            .instance_flags(InstanceFlags::AUTOMATIC_TIMESTAMP_NORMALIZATION),
    )
    .run_sync(timestamp_query);

fn timestamp_query(ctx: TestingContext) {
    // Setup pipeline using a simple shader with hardcoded vertices
    let shader = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("timestamp query shader"),
            source: wgpu::ShaderSource::Wgsl(SHADER.into()),
        });

    let pipeline = ctx
        .device
        .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Pipeline"),
            layout: None,
            module: &shader,
            entry_point: None,
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

    // Create timestamp query set
    let query_set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("Query set"),
        ty: wgpu::QueryType::Timestamp,
        count: TOTAL_QUERIES,
    });

    let mut encoder = ctx
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());

    for i in 0..ITERATIONS {
        let base_index = i * QUERIES_PER_ITERATION;

        let mut compute_pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("compute pass"),
            timestamp_writes: Some(ComputePassTimestampWrites {
                query_set: &query_set,
                beginning_of_pass_write_index: Some(base_index),
                end_of_pass_write_index: Some(base_index + 1),
            }),
        });
        compute_pass.set_pipeline(&pipeline);

        compute_pass.dispatch_workgroups(1, 1, 1);
    }

    let buffer_size = QUERY_RESOLVE_BUFFER_ALIGNMENT * TOTAL_QUERIES as u64;
    let init_constant = 0x0123_4567_89AB_CDEFu64;

    let init_data = vec![init_constant; buffer_size as usize / 8];

    // Resolve query set to buffer
    let query_buffer = ctx
        .device
        .create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Query buffer"),
            contents: bytemuck::cast_slice(&init_data),
            usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        });

    for i in 0..ITERATIONS {
        let start_query = i * QUERIES_PER_ITERATION;
        let end_query = start_query + QUERIES_PER_ITERATION;
        let buffer_offset = i as u64 * QUERY_RESOLVE_BUFFER_ALIGNMENT;

        encoder.resolve_query_set(
            &query_set,
            start_query..end_query,
            &query_buffer,
            buffer_offset,
        );
    }

    let mapping_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("Mapping buffer"),
        size: query_buffer.size(),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    encoder.copy_buffer_to_buffer(&query_buffer, 0, &mapping_buffer, 0, query_buffer.size());

    ctx.queue.submit(Some(encoder.finish()));

    mapping_buffer
        .slice(..)
        .map_async(wgpu::MapMode::Read, |_| ());
    ctx.device
        .poll(wgpu::PollType::wait_indefinitely())
        .unwrap();
    let query_buffer_view = mapping_buffer.slice(..).get_mapped_range().unwrap();
    let query_data: &[u64] = bytemuck::cast_slice(&query_buffer_view);

    for i in 0..ITERATIONS {
        // The byte and query offset for the current iteration
        let byte_offset = i as u64 * QUERY_RESOLVE_BUFFER_ALIGNMENT;
        let query_offset = byte_offset / 8;

        // The byte and query offset for the next iteration
        let next_byte_offset = (i + 1) as u64 * QUERY_RESOLVE_BUFFER_ALIGNMENT;
        let next_query_offset = next_byte_offset / 8;

        // The range of queries that should still be the value they were initialized to.
        let untouched_query_start = query_offset + QUERIES_PER_ITERATION as u64;
        let untouched_query_end = next_query_offset;

        // WebGPU does not define the value of the timestamp queries. They unfortunately
        // can be `0` in some situations. However, we should expect that some value
        // has been written, and the odds of it being exactly `init_constant` are vanishingly low.
        for query in 0..QUERIES_PER_ITERATION {
            let query_index = query_offset + query as u64;
            assert_ne!(query_data[query_index as usize], init_constant);
        }

        // Validate that the queries that were not written to are still the value they were initialized to.
        for query in untouched_query_start..untouched_query_end {
            assert_eq!(query_data[query as usize], init_constant);
        }
    }
}

const SLOW_SHADER: &str = r#"
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    return vec4f(vec2f(f32((i << 1u) & 2u), f32(i & 2u)) * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main(@builtin(position) position: vec4f) -> @location(0) vec4f {
    var value = position / 64.0;
    for (var i = 0; i < 100; i++) {
        value = sin(value * 1.7 + value.yzwx) + sqrt(abs(value.wzyx));
    }
    return value;
}
"#;

/// Resolving in the same command buffer must see the end of a slow render pass.
#[apply(gpu_test!)]
static TIMESTAMP_QUERY_RESOLVE_AFTER_PASS: GpuTestConfiguration = GpuTestConfiguration::new()
    .parameters(
        TestParameters::default()
            .expect_fail(FailureCase::webgl2())
            .test_features_limits()
            .features(Features::TIMESTAMP_QUERY)
            .instance_flags(InstanceFlags::AUTOMATIC_TIMESTAMP_NORMALIZATION),
    )
    .run_sync(timestamp_query_resolve_after_pass);

fn timestamp_query_resolve_after_pass(ctx: TestingContext) {
    let shader = ctx
        .device
        .create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(SLOW_SHADER.into()),
        });
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let pipeline = ctx
        .device
        .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: None,
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: None,
                compilation_options: Default::default(),
                targets: &[Some(format.into())],
            }),
            multiview_mask: None,
            cache: None,
        });
    let view = ctx
        .device
        .create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d {
                width: 1024,
                height: 1024,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
            texture_binding_view_dimension: None,
        })
        .create_view(&Default::default());
    let query_set = ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: None,
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let query_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });

    // From the second time on, a resolve that comes too early sees the previous end.
    for _ in 0..3 {
        let mut encoder = ctx.device.create_command_encoder(&Default::default());
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations::default(),
            })],
            timestamp_writes: Some(wgpu::RenderPassTimestampWrites {
                query_set: &query_set,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
            ..Default::default()
        });
        pass.set_pipeline(&pipeline);
        pass.draw(0..3, 0..1);
        drop(pass);
        encoder.resolve_query_set(&query_set, 0..2, &query_buffer, 0);

        let mapping_buffer = ctx.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: 16,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        encoder.copy_buffer_to_buffer(&query_buffer, 0, &mapping_buffer, 0, 16);
        ctx.queue.submit(Some(encoder.finish()));
        mapping_buffer
            .slice(..)
            .map_async(wgpu::MapMode::Read, |_| ());
        ctx.device
            .poll(wgpu::PollType::wait_indefinitely())
            .unwrap();
        let view = mapping_buffer.slice(..).get_mapped_range().unwrap();
        let times: &[u64] = bytemuck::cast_slice(&view);
        assert!(
            times[1] > times[0],
            "the pass began at {} and ended at {}",
            times[0],
            times[1]
        );
    }
}
