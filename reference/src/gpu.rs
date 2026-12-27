//! gear-ocio's shader on a graphics card or a software driver, beside its mirror on the processor.

use crate::{Pair, SHADER, Worst, apart, colours, holds_light, nan_control, unsettled};
use anyhow::{Context, Result};
use gear_ocio::{build, program::Programs, program::WGSL};
use wgpu::util::DeviceExt;

pub struct Gpu {
    pub name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
}

impl Gpu {
    /// The driver wgpu picks (`WGPU_BACKEND` and `VK_DRIVER_FILES` choose another).
    pub fn new() -> Result<Gpu> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::from_env().unwrap_or(wgpu::Backends::PRIMARY),
            flags: wgpu::InstanceFlags::from_build_config().with_env(),
            memory_budget_thresholds: Default::default(),
            backend_options: wgpu::BackendOptions::from_env_or_default(),
            display: None,
        });
        let adapter = pollster::block_on(instance.request_adapter(&Default::default()))?;
        let limits = wgpu::Limits {
            max_storage_buffer_binding_size: adapter.limits().max_storage_buffer_binding_size,
            max_buffer_size: adapter.limits().max_buffer_size,
            ..Default::default()
        };
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_limits: limits,
            ..Default::default()
        }))?;
        let source = format!(
            "@group(0) @binding(0) var<storage, read> OP: array<f32>;
@group(0) @binding(1) var<storage, read_write> IO: array<vec4<f32>>;
{WGSL}
@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3<u32>) {{
    if (id.x < arrayLength(&IO)) {{ IO[id.x] = vec4<f32>(ocio_run(0u, IO[id.x].rgb), 1.0); }}
}}"
        );
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: None,
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: None,
            layout: None,
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let info = adapter.get_info();
        Ok(Gpu {
            name: format!("{} ({:?})", info.name, info.backend),
            device,
            queue,
            pipeline,
        })
    }

    fn run(&self, program: &Programs, px: &[[f32; 3]]) -> Result<Vec<[f32; 4]>> {
        // (a buffer of nothing is not allowed)
        let data: Vec<f32> = program.data.iter().copied().chain([0.0]).collect();
        let io: Vec<[f32; 4]> = px.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect();
        let size = (io.len() * 16) as u64;
        let buffer = |contents: &[u8], usage| {
            self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: None,
                contents,
                usage,
            })
        };
        let ops = buffer(bytemuck::cast_slice(&data), wgpu::BufferUsages::STORAGE);
        let io_buffer = buffer(bytemuck::cast_slice(&io), wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC);
        let back = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ops.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: io_buffer.as_entire_binding(),
                },
            ],
        });
        let mut commands = self.device.create_command_encoder(&Default::default());
        {
            let mut pass = commands.begin_compute_pass(&Default::default());
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(io.len().div_ceil(64) as u32, 1, 1);
        }
        commands.copy_buffer_to_buffer(&io_buffer, 0, &back, 0, size);
        self.queue.submit([commands.finish()]);
        back.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        self.device.poll(wgpu::PollType::wait_indefinitely())?;
        let out = back.slice(..).get_mapped_range().context("reading back")?;
        Ok(bytemuck::cast_slice(&out).to_vec())
    }

    /// The largest difference between shader and mirror over every `every`-th transform, in 10-bit
    /// codes, and how many transforms ran.
    pub fn check(&self, pair: &Pair, every: usize) -> Result<(usize, Worst)> {
        let (light, code) = (colours(true), colours(false));
        let (mut n, mut worst) = (0, Worst::default());
        for case in pair.cases().into_iter().step_by(every) {
            let Ok(ops) = pair.ops(&case) else { continue };
            let ops = build::optimize(ops);
            if ops.is_empty() || nan_control(&case) {
                continue;
            }
            let from = match &case {
                crate::Case::Space(a, _) | crate::Case::View(a, ..) => a,
            };
            let px = if holds_light(&pair.ours, from) { &light } else { &code };
            // (an op the shader does not have)
            let Ok(program) = Programs::single(&ops) else { continue };
            for (x, got) in px.iter().zip(self.run(&program, px)?) {
                let want = program.run(0, *x);
                let mut by = apart([got[0], got[1], got[2]], want);
                if by > SHADER {
                    by -= unsettled(*x, |n| n.iter().map(|x| program.run(0, *x)).collect());
                }
                worst.see(by as f64, || format!("{case} at {x:?}: {got:?}, the mirror {want:?}"));
            }
            n += 1;
        }
        Ok((n, worst))
    }
}
