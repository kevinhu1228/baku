//! Small explicit layer over `wgpu` compute: named buffers, kernels, bind groups.
use crate::SnowResult;
use ba_fluid_gpu::gpu_context::GpuContext;
use wgpu::{Buffer, BufferUsages as Usage};

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Access {
    Uniform,
    Read,
    Write,
}

pub(crate) struct Kernel {
    pub pipeline: wgpu::ComputePipeline,
    pub layout: wgpu::BindGroupLayout,
}

fn layout_entry(binding: u32, access: Access, dynamic: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: match access {
                Access::Uniform => wgpu::BufferBindingType::Uniform,
                Access::Read => wgpu::BufferBindingType::Storage { read_only: true },
                Access::Write => wgpu::BufferBindingType::Storage { read_only: false },
            },
            has_dynamic_offset: dynamic,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(crate) fn dynamic_layout(ctx: &GpuContext) -> wgpu::BindGroupLayout {
    ctx.device
        .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("snow substep"),
            entries: &[layout_entry(0, Access::Uniform, true)],
        })
}

impl Kernel {
    pub fn new(
        ctx: &GpuContext,
        module: &wgpu::ShaderModule,
        entry: &str,
        bindings: &[(u32, Access)],
        substep: Option<&wgpu::BindGroupLayout>,
    ) -> Self {
        let entries: Vec<_> = bindings
            .iter()
            .map(|&(b, a)| layout_entry(b, a, false))
            .collect();
        let layout = ctx
            .device
            .create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some(entry),
                entries: &entries,
            });
        let mut groups = vec![Some(&layout)];
        groups.extend(substep.map(Some));
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(entry),
                bind_group_layouts: &groups,
                immediate_size: 0,
            });
        let pipeline = ctx
            .device
            .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                module,
                entry_point: Some(entry),
                compilation_options: wgpu::PipelineCompilationOptions {
                    zero_initialize_workgroup_memory: true,
                    ..Default::default()
                },
                cache: None,
            });
        Self { pipeline, layout }
    }

    pub fn bind(&self, ctx: &GpuContext, buffers: &[(u32, &Buffer)]) -> wgpu::BindGroup {
        let entries: Vec<_> = buffers
            .iter()
            .map(|&(binding, buffer)| wgpu::BindGroupEntry {
                binding,
                resource: buffer.as_entire_binding(),
            })
            .collect();
        ctx.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &self.layout,
            entries: &entries,
        })
    }
}

/// The solver's own shaders index only buffers they sized, so the generated
/// bounds checks and loop guards are left out of optimised builds.
pub(crate) fn shader(ctx: &GpuContext, label: &str, source: &str) -> wgpu::ShaderModule {
    if cfg!(debug_assertions) {
        return ctx.create_shader(label, source);
    }
    let descriptor = wgpu::ShaderModuleDescriptor {
        label: Some(label),
        source: wgpu::ShaderSource::Wgsl(source.into()),
    };
    // SAFETY: every index is derived from counts that the passes clamp to the
    // capacity of the buffer they address, and every loop is bounded by them.
    unsafe {
        ctx.device
            .create_shader_module_trusted(descriptor, wgpu::ShaderRuntimeChecks::unchecked())
    }
}

pub(crate) fn storage(
    ctx: &GpuContext,
    label: &'static str,
    bytes: u64,
    extra: Usage,
) -> SnowResult<Buffer> {
    let size = bytes.max(16).next_multiple_of(16);
    let limit = ctx
        .summary
        .max_storage_buffer_binding_size
        .min(ctx.summary.max_buffer_size);
    if size > limit {
        return Err(crate::SnowError::Overflow {
            kind: label,
            needed: size,
            capacity: limit,
        });
    }
    Ok(ctx.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size,
        usage: Usage::STORAGE | Usage::COPY_DST | Usage::COPY_SRC | extra,
        mapped_at_creation: false,
    }))
}

/// Optional per-pass GPU times, summed by label. Enabled by `BA_SNOW_TIMINGS=1`.
pub(crate) struct Clock {
    queries: wgpu::QuerySet,
    ticks: Buffer,
    labels: std::sync::Mutex<Vec<&'static str>>,
}

const QUERIES: u32 = 4096;

impl Clock {
    pub fn new(ctx: &GpuContext) -> Option<Self> {
        if !ctx
            .device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            || std::env::var_os("BA_SNOW_TIMINGS").is_none()
        {
            return None;
        }
        Some(Self {
            queries: ctx.device.create_query_set(&wgpu::QuerySetDescriptor {
                label: Some("snow timing"),
                ty: wgpu::QueryType::Timestamp,
                count: QUERIES,
            }),
            ticks: ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("snow timing"),
                size: u64::from(QUERIES) * 8,
                usage: Usage::QUERY_RESOLVE | Usage::COPY_SRC,
                mapped_at_creation: false,
            }),
            labels: Default::default(),
        })
    }

    pub fn begin(&self) {
        self.labels
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    pub fn writes(&self, label: &'static str) -> Option<wgpu::ComputePassTimestampWrites<'_>> {
        let mut labels = self.labels.lock().unwrap_or_else(|e| e.into_inner());
        let i = labels.len() as u32 * 2;
        if i + 2 > QUERIES {
            return None;
        }
        labels.push(label);
        Some(wgpu::ComputePassTimestampWrites {
            query_set: &self.queries,
            beginning_of_pass_write_index: Some(i),
            end_of_pass_write_index: Some(i + 1),
        })
    }

    pub fn resolve(&self, encoder: &mut wgpu::CommandEncoder) {
        let n = self.labels.lock().unwrap_or_else(|e| e.into_inner()).len() as u32 * 2;
        if n > 0 {
            encoder.resolve_query_set(&self.queries, 0..n, &self.ticks, 0);
        }
    }

    pub fn read(&self, ctx: &GpuContext) -> SnowResult<Vec<(&'static str, f64)>> {
        let labels = self.labels.lock().unwrap_or_else(|e| e.into_inner());
        let ticks = ctx.read_buffer_typed::<u64>(&self.ticks, labels.len() * 2)?;
        let ms = f64::from(ctx.queue.get_timestamp_period()) * 1e-6;
        let mut out: Vec<(&'static str, f64)> = Vec::new();
        for (label, t) in labels.iter().zip(ticks.as_chunks::<2>().0) {
            let spent = t[1].saturating_sub(t[0]) as f64 * ms;
            match out.iter_mut().find(|(l, _)| l == label) {
                Some((_, sum)) => *sum += spent,
                None => out.push((label, spent)),
            }
        }
        Ok(out)
    }
}
