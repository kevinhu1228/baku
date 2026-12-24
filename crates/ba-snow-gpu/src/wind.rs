//! Resolved wind around solids.
use crate::{SnowResult, SnowSolver, WindConfig};

pub(crate) const SAMPLE: &str =
    "fn wind_at(x: vec3<f32>) -> vec3<f32> { return wind_grid.mean.xyz + wind_field[0].xyz; }\n";

pub(crate) struct Wind {
    field: wgpu::Buffer,
    uniform: wgpu::Buffer,
}

impl Wind {
    pub fn new(solver: &SnowSolver, cfg: &WindConfig) -> SnowResult<Self> {
        let make = |usage| {
            solver.ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: 64,
                usage,
                mapped_at_creation: false,
            })
        };
        let s = Self {
            field: make(wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST),
            uniform: make(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST),
        };
        let v = cfg.velocity;
        solver.ctx.queue.write_buffer(
            &s.uniform,
            32,
            bytemuck::cast_slice(&[v[0], v[1], v[2], 0.0f32]),
        );
        Ok(s)
    }

    pub fn encode(
        &mut self,
        _: &SnowSolver,
        _: &mut wgpu::CommandEncoder,
        _: u32,
    ) -> SnowResult<()> {
        Ok(())
    }

    pub fn field(&self) -> &wgpu::Buffer {
        &self.field
    }

    pub fn uniform(&self) -> &wgpu::Buffer {
        &self.uniform
    }
}
