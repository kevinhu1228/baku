//! Everything airborne: wind, falling crystals and powder torn off the snow.
use crate::{AirborneSnow, SnowResult, SnowSolver};

/// Moving air around the scene's solids.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WindConfig {
    /// Mean wind, m/s.
    pub velocity: [f32; 3],
    /// Relative strength of slow gusts, 0..1.
    pub gust: f32,
    /// Speed of unresolved eddies, m/s.
    pub turbulence: f32,
    /// Size of the largest unresolved eddies, metres.
    pub eddy: f32,
    /// Air grid cell, metres; 0 picks one from the bounds.
    pub cell: f32,
    pub seed: u32,
}

impl Default for WindConfig {
    fn default() -> Self {
        Self {
            velocity: [0.0; 3],
            gust: 0.25,
            turbulence: 0.35,
            eddy: 0.8,
            cell: 0.0,
            seed: 1,
        }
    }
}

/// Falling snow.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowfallConfig {
    /// Flakes in the air at any time.
    pub flakes: u32,
    /// Maximum dimension range, metres.
    pub size: [f32; 2],
    /// Relative shares: dendrites, plates, graupel, aggregates.
    pub mix: [f32; 4],
    /// Millimetres of fresh snow the landing flakes build up per second.
    /// Real storms reach 0.03; film time wants more. Zero: flakes vanish on landing.
    pub accumulation: f32,
    /// Material of the snow they build.
    pub material: u32,
    pub seed: u32,
}

impl Default for SnowfallConfig {
    fn default() -> Self {
        Self {
            flakes: 20_000,
            size: [0.002, 0.007],
            mix: [0.35, 0.1, 0.1, 0.45],
            accumulation: 0.0,
            material: 0,
            seed: 1,
        }
    }
}

/// Fine snow thrown up by motion.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PowderConfig {
    /// Most grains alive at once.
    pub capacity: u32,
    /// Surface speed that starts to shed grains, m/s.
    pub threshold: f32,
    /// Grains shed per point and second at twice the threshold.
    pub rate: f32,
    /// Grain radius range, metres.
    pub radius: [f32; 2],
    pub seed: u32,
}

impl Default for PowderConfig {
    fn default() -> Self {
        Self {
            capacity: 400_000,
            threshold: 0.6,
            rate: 14.0,
            radius: [0.0003, 0.0014],
            seed: 1,
        }
    }
}

pub struct AirField;

impl AirField {
    pub fn new(
        _solver: &SnowSolver,
        _wind: Option<WindConfig>,
        _fall: Option<SnowfallConfig>,
        _powder: Option<PowderConfig>,
    ) -> SnowResult<Option<Self>> {
        Ok(None)
    }

    pub fn step(&mut self, _solver: &mut SnowSolver) -> SnowResult<()> {
        Ok(())
    }

    pub fn read(&self, _solver: &SnowSolver) -> SnowResult<Vec<AirborneSnow>> {
        Ok(Vec::new())
    }
}
