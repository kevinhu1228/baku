use glam::Vec3;

use crate::{SnowError, SnowResult};
use ba_fluid_gpu::collider::{Collider, ColliderKeyframe, ColliderPose, ColliderShape};

/// Density of ice, the hard limit of compaction.
pub const ICE_DENSITY: f32 = 917.0;

/// Mechanical state of one kind of snow. Stiffness is softened against field
/// measurements so that explicit steps stay long; strengths are not.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SnowMaterial {
    /// kg/m3 of the undisturbed snow.
    pub density: f32,
    /// Pascal.
    pub youngs: f32,
    pub poisson: f32,
    /// Growth of stiffness with log density.
    pub stiffening: f32,
    /// Pressure that starts to collapse the pores, pascal.
    pub crush: f32,
    /// Growth of the crushing pressure with log density.
    pub crush_hardening: f32,
    /// Pascal.
    pub tensile: f32,
    /// Shear strength without load, pascal.
    pub cohesion: f32,
    /// Growth of the bond strengths with log density.
    pub strength_hardening: f32,
    pub friction_deg: f32,
    /// Crack opening that breaks every bond, metres.
    pub crack_opening: f32,
    /// Slip that breaks every bond, metres.
    pub crack_slip: f32,
    /// Bond share restored per unit of log compaction.
    pub healing: f32,
    /// Seconds for broken bonds to sinter while pressed together; infinite for never.
    pub sinter_time: f32,
    /// Share of the bond strength that broken snow keeps.
    pub residual: f32,
    /// How much loaded snow flows aside instead of losing pore space, 0..1.
    /// Raises the rim around prints.
    pub displacement: f32,
    /// Fraction of the local velocity gradient lost per second.
    pub damping: f32,
    /// Relative spread of strength between neighbouring points.
    pub variation: f32,
    /// 0 dry, 1 soaked. Drives shading only.
    pub wetness: f32,
}

impl SnowMaterial {
    /// Fresh, dry, light. Collapses under a boot and bursts into dust.
    pub fn powder() -> Self {
        Self {
            density: 130.0,
            youngs: 2.4e4,
            poisson: 0.2,
            stiffening: 2.6,
            crush: 700.0,
            crush_hardening: 3.4,
            tensile: 180.0,
            cohesion: 260.0,
            strength_hardening: 3.0,
            friction_deg: 24.0,
            crack_opening: 0.0012,
            crack_slip: 0.006,
            healing: 4.0,
            sinter_time: f32::INFINITY,
            residual: 0.08,
            displacement: 0.15,
            damping: 1.0,
            variation: 0.45,
            wetness: 0.0,
        }
    }

    /// Settled, cohesive winter snow: crisp prints, clean cut walls, blocks.
    pub fn packed() -> Self {
        Self {
            density: 260.0,
            youngs: 1.0e5,
            poisson: 0.22,
            stiffening: 3.0,
            crush: 2.6e3,
            crush_hardening: 3.0,
            tensile: 1.3e3,
            cohesion: 1.9e3,
            strength_hardening: 3.0,
            friction_deg: 29.0,
            crack_opening: 0.0016,
            crack_slip: 0.006,
            healing: 3.0,
            sinter_time: 40.0,
            residual: 0.14,
            displacement: 0.45,
            damping: 1.0,
            variation: 0.4,
            wetness: 0.05,
        }
    }

    /// Wet and heavy: sticks, clumps and flows without cracking.
    pub fn slush() -> Self {
        Self {
            density: 480.0,
            youngs: 6.0e4,
            poisson: 0.3,
            stiffening: 2.0,
            crush: 1.8e3,
            crush_hardening: 5.0,
            tensile: 1.6e3,
            cohesion: 1.1e3,
            strength_hardening: 1.5,
            friction_deg: 17.0,
            crack_opening: 0.012,
            crack_slip: 0.05,
            healing: 10.0,
            sinter_time: 0.6,
            residual: 0.55,
            displacement: 0.7,
            damping: 4.0,
            variation: 0.2,
            wetness: 0.85,
        }
    }

    /// Wind slab or refrozen crust: stiff, brittle, breaks into plates.
    pub fn crust() -> Self {
        Self {
            density: 380.0,
            youngs: 2.2e5,
            poisson: 0.22,
            stiffening: 1.6,
            crush: 1.6e4,
            crush_hardening: 4.0,
            tensile: 6.0e3,
            cohesion: 9.0e3,
            strength_hardening: 2.0,
            friction_deg: 31.0,
            crack_opening: 0.0006,
            crack_slip: 0.002,
            healing: 0.5,
            sinter_time: f32::INFINITY,
            residual: 0.04,
            displacement: 0.4,
            damping: 1.0,
            variation: 0.5,
            wetness: 0.15,
        }
    }

    pub fn named(name: &str) -> SnowResult<Self> {
        match name {
            "powder" => Ok(Self::powder()),
            "packed" => Ok(Self::packed()),
            "slush" => Ok(Self::slush()),
            "crust" => Ok(Self::crust()),
            _ => Err(SnowError::InvalidConfig(format!(
                "unknown snow '{name}'; expected powder, packed, slush or crust"
            ))),
        }
    }

    /// Log compaction at which the pores are gone.
    pub fn ice_limit(&self) -> f32 {
        (ICE_DENSITY / self.density).ln()
    }

    /// Log compaction beyond which stiffness stops growing. Real snow keeps
    /// stiffening; following it would only shorten the step.
    pub fn stiff_limit(&self) -> f32 {
        (600.0 / self.density).ln().max(0.0)
    }

    pub fn bulk(&self) -> f32 {
        self.youngs / (3.0 * (1.0 - 2.0 * self.poisson))
    }

    pub fn shear(&self) -> f32 {
        self.youngs / (2.0 * (1.0 + self.poisson))
    }

    /// Fastest elastic wave over every state between fresh snow and ice, m/s.
    pub fn wave_speed(&self) -> f32 {
        let modulus = self.bulk() + 4.0 / 3.0 * self.shear();
        let gain = ((self.stiffening - 1.0) * self.stiff_limit())
            .exp()
            .max(1.0);
        (modulus * gain / self.density).sqrt()
    }

    pub fn validate(&self) -> SnowResult<()> {
        let positive = [
            ("density", self.density),
            ("youngs", self.youngs),
            ("crush", self.crush),
            ("crack_opening", self.crack_opening),
            ("crack_slip", self.crack_slip),
            ("sinter_time", self.sinter_time),
        ];
        for (name, value) in positive {
            if value.is_nan() || value <= 0.0 {
                return Err(SnowError::InvalidConfig(format!(
                    "{name} must be positive, got {value}"
                )));
            }
        }
        let unsigned = [
            ("stiffening", self.stiffening),
            ("crush_hardening", self.crush_hardening),
            ("tensile", self.tensile),
            ("cohesion", self.cohesion),
            ("strength_hardening", self.strength_hardening),
            ("healing", self.healing),
            ("damping", self.damping),
        ];
        for (name, value) in unsigned {
            if !value.is_finite() || value < 0.0 {
                return Err(SnowError::InvalidConfig(format!(
                    "{name} must be zero or more, got {value}"
                )));
            }
        }
        if self.density >= ICE_DENSITY {
            return Err(SnowError::InvalidConfig(format!(
                "density {} is not below ice ({ICE_DENSITY})",
                self.density
            )));
        }
        if !(0.0..0.5).contains(&self.poisson)
            || !(0.0..90.0).contains(&self.friction_deg)
            || !(0.0..=1.0).contains(&self.variation)
            || !(0.0..=1.0).contains(&self.residual)
            || !(0.0..1.0).contains(&self.displacement)
            || !(0.0..=1.0).contains(&self.wetness)
        {
            return Err(SnowError::InvalidConfig(
                "poisson, friction_deg, variation, residual, displacement or wetness is out of range".into(),
            ));
        }
        Ok(())
    }
}

/// A solid the snow meets. Any mesh or analytic shape, still or keyframed.
#[derive(Debug, Clone)]
pub struct SnowCollider {
    pub solid: Collider,
    pub friction: f32,
    /// Bond strength between snow and this surface, pascal. A slab of depth
    /// `h` lets go once it is pulled harder than `adhesion / (density * h)`.
    pub adhesion: f32,
    /// Half thickness given to open sheets, metres. Zero picks half a cell.
    pub shell: f32,
}

impl SnowCollider {
    pub fn new(id: impl Into<String>, shape: ColliderShape) -> Self {
        Self {
            solid: Collider {
                id: id.into(),
                shape,
                linear_velocity: [0.0; 3],
                angular_velocity: [0.0; 3],
                keyframes: Vec::new(),
                pivot: None,
                sticky: false,
                friction_override: None,
                adhesion_override: None,
                enabled: true,
            },
            friction: 0.35,
            adhesion: 60.0,
            shell: 0.0,
        }
    }

    pub fn keys(mut self, keyframes: Vec<ColliderKeyframe>) -> Self {
        self.solid.keyframes = keyframes;
        self
    }

    pub fn pivot(mut self, pivot: [f32; 3]) -> Self {
        self.solid.pivot = Some(pivot);
        self
    }

    pub fn grip(mut self, friction: f32, adhesion: f32) -> Self {
        self.friction = friction;
        self.adhesion = adhesion;
        self
    }

    pub(crate) fn pose(&self, frame: f64, frame_dt: f32) -> ColliderPose {
        self.solid.pose(frame, frame_dt)
    }

    /// Largest distance of any point from the rotation pivot, metres.
    pub(crate) fn radius(&self) -> Option<f32> {
        let pivot = Vec3::from(self.solid.pivot.unwrap_or_default());
        let far = |p: [f32; 3], r: f32| Vec3::from(p).distance(pivot) + r;
        match &self.solid.shape {
            ColliderShape::Plane { .. } => None,
            ColliderShape::Box {
                center,
                half_extents,
            } => Some(far(*center, Vec3::from(*half_extents).length())),
            ColliderShape::Sphere { center, radius } => Some(far(*center, *radius)),
            ColliderShape::Capsule { a, b, radius } => Some(far(*a, *radius).max(far(*b, *radius))),
            ColliderShape::Cylinder {
                center,
                radius,
                half_height,
            } => Some(far(*center, radius.hypot(*half_height))),
            ColliderShape::TriangleMesh(mesh) => {
                mesh.vertices.iter().map(|v| far(*v, 0.0)).reduce(f32::max)
            }
        }
    }
}

#[derive(Debug, Clone)]
pub struct SnowConfig {
    /// Grid cell, metres. Points sit at half this pitch.
    pub cell: f32,
    pub fps: f32,
    /// World bounds. Snow leaving them is removed and counted.
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub gravity: [f32; 3],
    pub materials: Vec<SnowMaterial>,
    pub colliders: Vec<SnowCollider>,
    /// Steps per frame; 0 derives them from stiffness and collider speed.
    pub substeps: u32,
    /// Share of the elastic stability limit used per step.
    pub courant: f32,
    /// Snow slower than this may rest, m/s.
    pub rest_speed: f32,
    /// Frames without motion before a block rests.
    pub rest_frames: u32,
    /// Accumulate the contact impulse on every collider.
    pub measure_contact: bool,
}

impl Default for SnowConfig {
    fn default() -> Self {
        Self {
            cell: 0.02,
            fps: 24.0,
            min: [-1.0, -1.0, -0.2],
            max: [1.0, 1.0, 1.5],
            gravity: [0.0, 0.0, -9.81],
            materials: vec![SnowMaterial::packed()],
            colliders: Vec::new(),
            substeps: 0,
            courant: 0.45,
            rest_speed: 0.03,
            rest_frames: 5,
            measure_contact: false,
        }
    }
}

impl SnowConfig {
    pub fn spacing(&self) -> f32 {
        self.cell * 0.5
    }

    pub fn validate(&self) -> SnowResult<()> {
        let bad = |what: &str| Err(SnowError::InvalidConfig(what.into()));
        if !self.cell.is_finite() || self.cell <= 0.0 {
            return bad("cell must be positive");
        }
        if !self.fps.is_finite() || self.fps <= 0.0 {
            return bad("fps must be positive");
        }
        if !self.gravity.iter().all(|g| g.is_finite()) {
            return bad("gravity must be finite");
        }
        if !(self.courant > 0.0 && self.courant <= 1.0) {
            return bad("courant must be within (0, 1]");
        }
        if !self.rest_speed.is_finite() || self.rest_speed < 0.0 {
            return bad("rest_speed must be zero or more");
        }
        if self.materials.is_empty() || self.materials.len() > 256 {
            return bad("between 1 and 256 materials are required");
        }
        for (lo, hi) in self.min.iter().zip(&self.max) {
            if !lo.is_finite() || !hi.is_finite() || hi <= lo {
                return bad("bounds must be finite and max must exceed min");
            }
        }
        for m in &self.materials {
            m.validate()?;
        }
        for c in &self.colliders {
            c.solid.validate()?;
            if !(c.friction.is_finite()
                && c.friction >= 0.0
                && c.adhesion.is_finite()
                && c.adhesion >= 0.0)
                || !c.shell.is_finite()
                || c.shell < 0.0
            {
                return bad("collider friction, adhesion and shell must be zero or more");
            }
        }
        Ok(())
    }

    /// Fastest surface point of any collider during the step that ends at `frame`, m/s.
    pub(crate) fn collider_speed(&self, frame: u32) -> f32 {
        let span = Vec3::from(self.max).distance(self.min.into());
        self.colliders
            .iter()
            .filter(|c| c.solid.enabled)
            .map(|c| {
                let pose = c.pose(f64::from(frame), 1.0 / self.fps);
                pose.linear_velocity.length()
                    + pose.angular_velocity.length() * c.radius().unwrap_or(span).min(span)
            })
            .fold(0.0, f32::max)
    }
}
