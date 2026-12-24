//! Native GPU snow sources. Frames are cached as `.bsnow` files keyed by the
//! full configuration so a shot simulates once and renders many times.
use super::*;
use ba_fluid_gpu::{
    collider::{ColliderKeyframe, ColliderShape, TriangleMeshData},
    gas_solver::{GasBrickData, GasVolumeFrame},
    vdb_writer,
};
use ba_snow_gpu::{
    AirKind, AirborneSnow, Cover, PowderConfig, SnowCollider, SnowConfig, SnowFrame, SnowMaterial,
    SnowSceneConfig, SnowSession, SnowStats as CoreStats, SnowfallConfig, Surface, Volume,
    VolumeShape, WindConfig, cache, cover::CoverConfig,
};
use glam::{Quat, Vec3};
use std::path::PathBuf;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowMaterial {
    pub density: f32,
    pub youngs: f32,
    pub poisson: f32,
    pub stiffening: f32,
    pub crush: f32,
    pub crush_hardening: f32,
    pub tensile: f32,
    pub cohesion: f32,
    pub strength_hardening: f32,
    pub friction_deg: f32,
    pub crack_opening: f32,
    pub crack_slip: f32,
    pub healing: f32,
    pub sinter_time: f32,
    pub residual: f32,
    pub displacement: f32,
    pub damping: f32,
    pub variation: f32,
    pub wetness: f32,
}

impl Default for BaSnowMaterial {
    fn default() -> Self {
        Self::from(SnowMaterial::powder())
    }
}

impl From<SnowMaterial> for BaSnowMaterial {
    fn from(m: SnowMaterial) -> Self {
        Self {
            density: m.density,
            youngs: m.youngs,
            poisson: m.poisson,
            stiffening: m.stiffening,
            crush: m.crush,
            crush_hardening: m.crush_hardening,
            tensile: m.tensile,
            cohesion: m.cohesion,
            strength_hardening: m.strength_hardening,
            friction_deg: m.friction_deg,
            crack_opening: m.crack_opening,
            crack_slip: m.crack_slip,
            healing: m.healing,
            sinter_time: m.sinter_time,
            residual: m.residual,
            displacement: m.displacement,
            damping: m.damping,
            variation: m.variation,
            wetness: m.wetness,
        }
    }
}

impl From<BaSnowMaterial> for SnowMaterial {
    fn from(m: BaSnowMaterial) -> Self {
        Self {
            density: m.density,
            youngs: m.youngs,
            poisson: m.poisson,
            stiffening: m.stiffening,
            crush: m.crush,
            crush_hardening: m.crush_hardening,
            tensile: m.tensile,
            cohesion: m.cohesion,
            strength_hardening: m.strength_hardening,
            friction_deg: m.friction_deg,
            crack_opening: m.crack_opening,
            crack_slip: m.crack_slip,
            healing: m.healing,
            sinter_time: m.sinter_time,
            residual: m.residual,
            displacement: m.displacement,
            damping: m.damping,
            variation: m.variation,
            wetness: m.wetness,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowConfig {
    pub cell: f32,
    pub fps: f32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub gravity: [f32; 3],
    pub substeps: u32,
    pub courant: f32,
    pub rest_speed: f32,
    pub rest_frames: u32,
    pub measure_contact: u32,
    pub last_frame: u32,
}

impl Default for BaSnowConfig {
    fn default() -> Self {
        let c = SnowConfig::default();
        Self {
            cell: c.cell,
            fps: c.fps,
            min: c.min,
            max: c.max,
            gravity: c.gravity,
            substeps: c.substeps,
            courant: c.courant,
            rest_speed: c.rest_speed,
            rest_frames: c.rest_frames,
            measure_contact: 0,
            last_frame: 24,
        }
    }
}

pub const BA_SNOW_SOLID_MESH: u32 = 0;
pub const BA_SNOW_SOLID_PLANE: u32 = 1;
pub const BA_SNOW_SOLID_BOX: u32 = 2;
pub const BA_SNOW_SOLID_SPHERE: u32 = 3;
pub const BA_SNOW_SOLID_CAPSULE: u32 = 4;
pub const BA_SNOW_SOLID_CYLINDER: u32 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowSolid {
    pub id: u32,
    pub kind: u32,
    pub p0: [f32; 3],
    pub p1: [f32; 3],
    pub r: f32,
    pub h: f32,
    pub friction: f32,
    pub adhesion: f32,
    pub shell: f32,
}

impl Default for BaSnowSolid {
    fn default() -> Self {
        Self {
            id: 0,
            kind: BA_SNOW_SOLID_MESH,
            p0: [0.0; 3],
            p1: [0.0; 3],
            r: 0.0,
            h: 0.0,
            friction: 0.35,
            adhesion: 60.0,
            shell: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowCover {
    pub depth_m: f32,
    pub min: [f32; 2],
    pub max: [f32; 2],
    pub max_slope_deg: f32,
    pub edge_rounding_m: f32,
    pub overhang_m: f32,
    pub undulation: f32,
    pub undulation_scale_m: f32,
    pub grain: f32,
    pub clearance_m: f32,
    pub sky_exposure: f32,
    pub wind: [f32; 2],
    pub material: u32,
    pub seed: u32,
    pub first_receiver: u32,
    pub receiver_count: u32,
    /// `receiver_count` flags; null lets every receiver hold snow.
    pub holds: *const u32,
}

impl Default for BaSnowCover {
    fn default() -> Self {
        let c = CoverConfig::default();
        Self {
            depth_m: c.depth_m,
            min: c.min,
            max: c.max,
            max_slope_deg: c.max_slope_deg,
            edge_rounding_m: c.edge_rounding_m,
            overhang_m: c.overhang_m,
            undulation: c.undulation,
            undulation_scale_m: c.undulation_scale_m,
            grain: c.grain,
            clearance_m: c.clearance_m,
            sky_exposure: c.sky_exposure,
            wind: c.wind,
            material: c.material,
            seed: c.seed,
            first_receiver: 0,
            receiver_count: 0,
            holds: std::ptr::null(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaSnowVolumeKind {
    Box = 0,
    Ball = 1,
    Mesh = 2,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BaSnowVolume {
    pub kind: u32,
    pub id: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    pub center: [f32; 3],
    pub radius: f32,
    pub velocity: [f32; 3],
    pub material: u32,
    pub at_rest: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowWind {
    pub velocity: [f32; 3],
    pub gust: f32,
    pub turbulence: f32,
    pub eddy: f32,
    pub cell: f32,
    pub seed: u32,
}

impl Default for BaSnowWind {
    fn default() -> Self {
        let w = WindConfig::default();
        Self {
            velocity: w.velocity,
            gust: w.gust,
            turbulence: w.turbulence,
            eddy: w.eddy,
            cell: w.cell,
            seed: w.seed,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowFall {
    pub flakes: u32,
    pub size: [f32; 2],
    pub mix: [f32; 4],
    pub accumulation: f32,
    pub material: u32,
    pub seed: u32,
}

impl Default for BaSnowFall {
    fn default() -> Self {
        let f = SnowfallConfig::default();
        Self {
            flakes: f.flakes,
            size: f.size,
            mix: f.mix,
            accumulation: f.accumulation,
            material: f.material,
            seed: f.seed,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowPowder {
    pub capacity: u32,
    pub threshold: f32,
    pub rate: f32,
    pub radius: [f32; 2],
    pub seed: u32,
}

impl Default for BaSnowPowder {
    fn default() -> Self {
        let p = PowderConfig::default();
        Self {
            capacity: p.capacity,
            threshold: p.threshold,
            rate: p.rate,
            radius: p.radius,
            seed: p.seed,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct BaSnowLook {
    pub snow_material: u32,
    pub flake_material: u32,
    pub powder_material: u32,
    pub show_powder_mesh: u32,
    pub mist_density: f32,
    pub mist_cell: f32,
}

impl Default for BaSnowLook {
    fn default() -> Self {
        Self {
            snow_material: u32::MAX,
            flake_material: u32::MAX,
            powder_material: u32::MAX,
            show_powder_mesh: 1,
            mist_density: 0.0,
            mist_cell: 0.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BaSnowStats {
    pub frame: u32,
    pub substeps: u32,
    pub sorts: u32,
    pub particles: u32,
    pub active: u32,
    pub blocks: u32,
    pub active_blocks: u32,
    pub grid_blocks: u32,
    pub escaped: u32,
    pub limited: u32,
    pub max_speed: f32,
}

impl From<&CoreStats> for BaSnowStats {
    fn from(s: &CoreStats) -> Self {
        Self {
            frame: s.frame,
            substeps: s.substeps,
            sorts: s.sorts,
            particles: s.particles,
            active: s.active,
            blocks: s.blocks,
            active_blocks: s.active_blocks,
            grid_blocks: s.grid_blocks,
            escaped: s.escaped,
            limited: s.limited,
            max_speed: s.max_speed,
        }
    }
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<BaSnowMaterial>() == 76);
    assert!(size_of::<BaSnowConfig>() == 68);
    assert!(size_of::<BaSnowSolid>() == 52);
    assert!(size_of::<BaSnowCover>() == 88);
    assert!(size_of::<BaSnowVolume>() == 68);
    assert!(size_of::<BaSnowWind>() == 32);
    assert!(size_of::<BaSnowFall>() == 40);
    assert!(size_of::<BaSnowPowder>() == 24);
    assert!(size_of::<BaSnowLook>() == 24);
    assert!(size_of::<BaSnowStats>() == 44);
};

struct ConfigHasher(blake3::Hasher);

impl ConfigHasher {
    fn new() -> Self {
        let mut h = blake3::Hasher::new();
        h.update(b"ba_scene_snow_v1");
        Self(h)
    }
    fn u32(&mut self, v: u32) {
        self.0.update(&v.to_le_bytes());
    }
    fn i32(&mut self, v: i32) {
        self.0.update(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.update(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.update(&v.to_bits().to_le_bytes());
    }
    fn bool(&mut self, v: bool) {
        self.0.update(&[u8::from(v)]);
    }
    fn len(&mut self, n: usize) -> anyhow::Result<()> {
        self.u64(u64::try_from(n).map_err(|_| anyhow::anyhow!("snow input length overflow"))?);
        Ok(())
    }
    fn vec2(&mut self, v: [f32; 2]) {
        for x in v {
            self.f32(x);
        }
    }
    fn vec3(&mut self, v: [f32; 3]) {
        for x in v {
            self.f32(x);
        }
    }
    fn vec4(&mut self, v: [f32; 4]) {
        for x in v {
            self.f32(x);
        }
    }
    fn opt_f32(&mut self, v: Option<f32>) {
        self.bool(v.is_some());
        if let Some(x) = v {
            self.f32(x);
        }
    }
    fn opt_vec3(&mut self, v: Option<[f32; 3]>) {
        self.bool(v.is_some());
        if let Some(x) = v {
            self.vec3(x);
        }
    }
    fn str(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.update(s.as_bytes());
    }
    fn finish(self) -> [u8; 32] {
        *self.0.finalize().as_bytes()
    }
}

fn hash_surface(h: &mut ConfigHasher, s: &Surface) -> anyhow::Result<()> {
    h.bool(s.holds_snow);
    h.len(s.vertices.len())?;
    for v in &s.vertices {
        h.vec3(*v);
    }
    h.len(s.triangles.len())?;
    for t in &s.triangles {
        for i in *t {
            h.u32(i);
        }
    }
    Ok(())
}

fn hash_scene_config(
    config: &SnowSceneConfig,
    look: &BaSnowLook,
    last_frame: u32,
) -> anyhow::Result<ConfigHasher> {
    let mut h = ConfigHasher::new();
    let c = &config.solver;
    h.f32(c.cell);
    h.f32(c.fps);
    h.vec3(c.min);
    h.vec3(c.max);
    h.vec3(c.gravity);
    h.u32(c.substeps);
    h.f32(c.courant);
    h.f32(c.rest_speed);
    h.u32(c.rest_frames);
    h.bool(c.measure_contact);
    h.u32(last_frame);
    h.u32(c.materials.len() as u32);
    for m in &c.materials {
        for v in [
            m.density,
            m.youngs,
            m.poisson,
            m.stiffening,
            m.crush,
            m.crush_hardening,
            m.tensile,
            m.cohesion,
            m.strength_hardening,
            m.friction_deg,
            m.crack_opening,
            m.crack_slip,
            m.healing,
            m.sinter_time,
            m.residual,
            m.displacement,
            m.damping,
            m.variation,
            m.wetness,
        ] {
            h.f32(v);
        }
    }
    h.u32(c.colliders.len() as u32);
    for col in &c.colliders {
        let s = &col.solid;
        h.str(&s.id);
        h.vec3(s.linear_velocity);
        h.vec3(s.angular_velocity);
        h.bool(s.sticky);
        h.opt_f32(s.friction_override);
        h.opt_f32(s.adhesion_override);
        h.bool(s.enabled);
        h.opt_vec3(s.pivot);
        h.u32(s.keyframes.len() as u32);
        for k in &s.keyframes {
            h.i32(k.frame);
            h.vec3(k.translation);
            h.vec4(k.rotation);
        }
        match &s.shape {
            ColliderShape::Plane { normal, offset } => {
                h.u32(0);
                h.vec3(*normal);
                h.f32(*offset);
            }
            ColliderShape::Box {
                center,
                half_extents,
            } => {
                h.u32(1);
                h.vec3(*center);
                h.vec3(*half_extents);
            }
            ColliderShape::Sphere { center, radius } => {
                h.u32(2);
                h.vec3(*center);
                h.f32(*radius);
            }
            ColliderShape::Capsule { a, b, radius } => {
                h.u32(3);
                h.vec3(*a);
                h.vec3(*b);
                h.f32(*radius);
            }
            ColliderShape::Cylinder {
                center,
                radius,
                half_height,
            } => {
                h.u32(4);
                h.vec3(*center);
                h.f32(*radius);
                h.f32(*half_height);
            }
            ColliderShape::TriangleMesh(mesh) => {
                h.u32(5);
                h.u32(mesh.vertices.len() as u32);
                for v in &mesh.vertices {
                    h.vec3(*v);
                }
                h.u32(mesh.triangles.len() as u32);
                for t in &mesh.triangles {
                    for i in *t {
                        h.u32(i);
                    }
                }
            }
        }
        h.f32(col.friction);
        h.f32(col.adhesion);
        h.f32(col.shell);
    }
    h.u32(config.covers.len() as u32);
    for cover in &config.covers {
        let cc = &cover.config;
        h.f32(cc.depth_m);
        h.vec2(cc.min);
        h.vec2(cc.max);
        h.f32(cc.max_slope_deg);
        h.f32(cc.edge_rounding_m);
        h.f32(cc.overhang_m);
        h.f32(cc.undulation);
        h.f32(cc.undulation_scale_m);
        h.f32(cc.grain);
        h.f32(cc.clearance_m);
        h.f32(cc.sky_exposure);
        h.vec2(cc.wind);
        h.u32(cc.material);
        h.u32(cc.seed);
        h.u32(cover.surfaces.len() as u32);
        for s in &cover.surfaces {
            hash_surface(&mut h, s)?;
        }
    }
    h.u32(config.volumes.len() as u32);
    for v in &config.volumes {
        match &v.shape {
            VolumeShape::Box { min, max } => {
                h.u32(0);
                h.vec3(*min);
                h.vec3(*max);
            }
            VolumeShape::Ball { center, radius } => {
                h.u32(1);
                h.vec3(*center);
                h.f32(*radius);
            }
            VolumeShape::Mesh(s) => {
                h.u32(2);
                hash_surface(&mut h, s)?;
            }
        }
        h.vec3(v.velocity);
        h.u32(v.material);
        h.bool(v.at_rest);
    }
    match &config.wind {
        Some(w) => {
            h.bool(true);
            h.vec3(w.velocity);
            h.f32(w.gust);
            h.f32(w.turbulence);
            h.f32(w.eddy);
            h.f32(w.cell);
            h.u32(w.seed);
        }
        None => h.bool(false),
    }
    match &config.fall {
        Some(f) => {
            h.bool(true);
            h.u32(f.flakes);
            h.vec2(f.size);
            h.vec4(f.mix);
            h.f32(f.accumulation);
            h.u32(f.material);
            h.u32(f.seed);
        }
        None => h.bool(false),
    }
    match &config.powder {
        Some(p) => {
            h.bool(true);
            h.u32(p.capacity);
            h.f32(p.threshold);
            h.f32(p.rate);
            h.vec2(p.radius);
            h.u32(p.seed);
        }
        None => h.bool(false),
    }
    h.u32(look.snow_material);
    h.u32(look.flake_material);
    h.u32(look.powder_material);
    h.u32(look.show_powder_mesh);
    h.f32(look.mist_density);
    h.f32(look.mist_cell);
    Ok(h)
}

type MeshData = (Vec<[f32; 3]>, Vec<[u32; 3]>);

fn world_mesh(scene: &Scene, id: u32) -> Result<MeshData> {
    let (tri, _) = model::world_in(scene, id)?;
    Ok((tri.positions, tri.indices))
}

fn solid_from_c(
    d: &mut Document,
    solid: BaSnowSolid,
    index: usize,
    last_frame: u32,
) -> Result<SnowCollider> {
    if ![
        solid.r,
        solid.h,
        solid.friction,
        solid.adhesion,
        solid.shell,
        solid.p0[0],
        solid.p0[1],
        solid.p0[2],
        solid.p1[0],
        solid.p1[1],
        solid.p1[2],
    ]
    .into_iter()
    .all(f32::is_finite)
    {
        return Err(invalid("non-finite snow solid"));
    }
    let mut keys = Vec::new();
    let mut moving_pivot = false;
    let shape = match solid.kind {
        BA_SNOW_SOLID_MESH => {
            if d.scene.meshes.get(solid.id as usize).is_none() {
                return Err(invalid("snow solid mesh index"));
            }
            let s0 = d.film.geometry(&d.scene, 0)?;
            let obj = s0
                .meshes
                .get(solid.id as usize)
                .ok_or_else(|| invalid("snow solid mesh index"))?;
            let local = model::unpack(&obj.geometry);
            let base = obj.transform.clone();
            let mut poses = Vec::with_capacity(last_frame as usize + 1);
            for frame in 0..=last_frame {
                let s = if frame == 0 {
                    std::borrow::Cow::Borrowed(&*s0)
                } else {
                    d.film.geometry(&d.scene, frame)?
                };
                let o = s
                    .meshes
                    .get(solid.id as usize)
                    .ok_or_else(|| invalid("snow solid mesh index"))?;
                let matrix = scene::mat4_from_transform(&o.transform).map_err(engine)?;
                let (scale, rotation, translation) = matrix.to_scale_rotation_translation();
                poses.push((o.transform.clone(), translation, rotation, scale));
            }
            let changed = poses.iter().any(|(t, _, _, _)| {
                t.location != base.location || t.rotation != base.rotation || t.scale != base.scale
            });
            if !changed {
                let (world, _) = world_mesh(&s0, solid.id)?;
                ColliderShape::TriangleMesh(TriangleMeshData {
                    vertices: world,
                    triangles: local.indices,
                })
            } else {
                let scale = Vec3::from(base.scale);
                let vertices = local
                    .positions
                    .iter()
                    .map(|p| (Vec3::from(*p) * scale).to_array())
                    .collect();
                if last_frame > i32::MAX as u32 {
                    return Err(invalid("snow last_frame exceeds keyframe range"));
                }
                let mut prev: Option<Quat> = None;
                for (frame, (_, translation, rotation, _)) in poses.iter().enumerate() {
                    let mut q = rotation.normalize();
                    if let Some(p) = prev
                        && p.dot(q) < 0.0
                    {
                        q = -q;
                    }
                    prev = Some(q);
                    keys.push(ColliderKeyframe {
                        frame: i32::try_from(frame)
                            .map_err(|_| invalid("snow keyframe overflow"))?,
                        translation: translation.to_array(),
                        rotation: q.to_array(),
                    });
                }
                moving_pivot = true;
                ColliderShape::TriangleMesh(TriangleMeshData {
                    vertices,
                    triangles: local.indices,
                })
            }
        }
        BA_SNOW_SOLID_PLANE => {
            let normal = Vec3::from(solid.p1);
            if normal.length_squared() <= 1e-12 || !normal.is_finite() {
                return Err(invalid("snow plane normal"));
            }
            let n = normal.normalize();
            ColliderShape::Plane {
                normal: n.to_array(),
                offset: n.dot(Vec3::from(solid.p0)),
            }
        }
        BA_SNOW_SOLID_BOX => ColliderShape::Box {
            center: solid.p0,
            half_extents: solid.p1,
        },
        BA_SNOW_SOLID_SPHERE => ColliderShape::Sphere {
            center: solid.p0,
            radius: solid.r,
        },
        BA_SNOW_SOLID_CAPSULE => ColliderShape::Capsule {
            a: solid.p0,
            b: solid.p1,
            radius: solid.r,
        },
        BA_SNOW_SOLID_CYLINDER => ColliderShape::Cylinder {
            center: solid.p0,
            radius: solid.r,
            half_height: solid.h,
        },
        _ => return Err(invalid("unknown snow solid kind")),
    };
    let mut collider = SnowCollider::new(format!("SnowSolid.{index}"), shape);
    collider.friction = solid.friction;
    collider.adhesion = solid.adhesion;
    collider.shell = solid.shell;
    if !keys.is_empty() {
        collider.solid.keyframes = keys;
    }
    if moving_pivot {
        collider.solid.pivot = Some([0.0; 3]);
    }
    Ok(collider)
}

fn cover_config(c: &BaSnowCover) -> CoverConfig {
    CoverConfig {
        depth_m: c.depth_m,
        min: c.min,
        max: c.max,
        max_slope_deg: c.max_slope_deg,
        edge_rounding_m: c.edge_rounding_m,
        overhang_m: c.overhang_m,
        undulation: c.undulation,
        undulation_scale_m: c.undulation_scale_m,
        grain: c.grain,
        clearance_m: c.clearance_m,
        sky_exposure: c.sky_exposure,
        wind: c.wind,
        material: c.material,
        seed: c.seed,
    }
}

fn volume_from_c(scene: &Scene, v: BaSnowVolume, index: usize) -> Result<Volume> {
    if ![
        v.min[0],
        v.min[1],
        v.min[2],
        v.max[0],
        v.max[1],
        v.max[2],
        v.center[0],
        v.center[1],
        v.center[2],
        v.radius,
        v.velocity[0],
        v.velocity[1],
        v.velocity[2],
    ]
    .into_iter()
    .all(f32::is_finite)
    {
        return Err(invalid("non-finite snow volume"));
    }
    let shape = match v.kind {
        0 => VolumeShape::Box {
            min: v.min,
            max: v.max,
        },
        1 => VolumeShape::Ball {
            center: v.center,
            radius: v.radius,
        },
        2 => {
            let (positions, triangles) =
                world_mesh(scene, v.id).map_err(|_| invalid("snow volume mesh index"))?;
            VolumeShape::Mesh(Surface {
                vertices: positions,
                triangles,
                holds_snow: true,
            })
        }
        _ => return Err(invalid(&format!("snow volume {index} has unknown kind"))),
    };
    Ok(Volume {
        shape,
        velocity: v.velocity,
        material: v.material,
        at_rest: v.at_rest != 0,
    })
}

// TODO_CRYSTAL: replace this stub with ba_snow_gpu::crystal once its module lands.
mod crystal {
    use super::*;

    pub struct AirMesh {
        pub positions: Vec<[f32; 3]>,
        pub normals: Vec<[f32; 3]>,
        pub indices: Vec<u32>,
        pub velocities: Vec<[f32; 3]>,
        pub shade: Vec<[f32; 4]>,
    }

    pub struct Mist {
        pub min: [f32; 3],
        pub cell: f32,
        pub dims: [u32; 3],
        pub density: Vec<f32>,
    }

    pub fn mesh(_air: &[AirborneSnow], _eye: &[f32; 3], _pixel_angle: f32) -> AirMesh {
        AirMesh {
            positions: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            velocities: Vec::new(),
            shade: Vec::new(),
        }
    }

    pub fn density_grid(_air: &[AirborneSnow], _cell: f32) -> Mist {
        Mist {
            min: [0.0; 3],
            cell: 0.0,
            dims: [0; 3],
            density: Vec::new(),
        }
    }

    pub fn mist_frame(mist: &Mist) -> GasVolumeFrame {
        let [nx, ny, nz] = mist.dims;
        let mut active_bricks = Vec::new();
        if mist.cell > 0.0 && nx > 0 && ny > 0 && nz > 0 {
            let brick = ba_fluid_gpu::config::BRICK_DIM;
            let bx = nx.div_ceil(brick);
            let by = ny.div_ceil(brick);
            let bz = nz.div_ceil(brick);
            for z in 0..bz {
                for y in 0..by {
                    for x in 0..bx {
                        let mut data = GasBrickData::new([x, y, z], 0.0);
                        let mut any = false;
                        for lz in 0..brick {
                            for ly in 0..brick {
                                for lx in 0..brick {
                                    let (gx, gy, gz) =
                                        (x * brick + lx, y * brick + ly, z * brick + lz);
                                    if gx < nx && gy < ny && gz < nz {
                                        let idx = ((gz * ny + gy) * nx + gx) as usize;
                                        let value = mist.density.get(idx).copied().unwrap_or(0.0);
                                        if value != 0.0 {
                                            any = true;
                                        }
                                        data.density[GasBrickData::voxel_index(lx, ly, lz)] = value;
                                    }
                                }
                            }
                        }
                        if any {
                            active_bricks.push(data);
                        }
                    }
                }
            }
        }
        GasVolumeFrame {
            frame: 0,
            resolution: mist.dims,
            domain_min: mist.min,
            voxel_size: mist.cell,
            active_bricks,
            total_density: 0.0,
            max_temp_k: 0.0,
            step_ms: 0.0,
        }
    }
}

#[derive(Clone, Copy)]
struct ResolvedLook {
    snow_material: u32,
    flake_material: u32,
    powder_material: u32,
    show_powder_mesh: bool,
    mist_density: f32,
    mist_cell: f32,
}

impl ResolvedLook {
    fn new(d: &Document, look: BaSnowLook) -> Result<Self> {
        let resolve = |m: u32, what: &str| -> Result<u32> {
            if m == u32::MAX {
                Ok(0)
            } else {
                d.scene
                    .materials
                    .get(m as usize)
                    .ok_or_else(|| invalid(&format!("snow {what} material index")))?;
                Ok(m)
            }
        };
        if !look.mist_density.is_finite()
            || look.mist_density < 0.0
            || !look.mist_cell.is_finite()
            || look.mist_cell < 0.0
        {
            return Err(invalid("invalid snow mist parameters"));
        }
        Ok(Self {
            snow_material: resolve(look.snow_material, "surface")?,
            flake_material: resolve(look.flake_material, "flake")?,
            powder_material: resolve(look.powder_material, "powder")?,
            show_powder_mesh: look.show_powder_mesh != 0,
            mist_density: look.mist_density,
            mist_cell: look.mist_cell,
        })
    }
}

pub(super) struct MistVolume {
    pub index: usize,
    pub bytes: Vec<u8>,
    pub density: f32,
}

pub(super) fn emit_mist(
    graph: &mut ba_scene_graph::Scene,
    ordinal: usize,
    mist: &MistVolume,
) -> anyhow::Result<()> {
    ba_core::blend_bridge::add_smoke_ex(
        graph,
        scene::id(7, ordinal),
        &format!("Snow.{}.Mist", mist.index),
        mist.bytes.clone(),
        [0.88, 0.92, 0.96],
        mist.density,
        0.4,
        0.0,
        [1.0; 3],
        0.0,
        [1.0; 3],
        1000.0,
    )
}

pub(super) struct Source {
    scene_config: SnowSceneConfig,
    config_hash: [u8; 32],
    cache_dir: Option<PathBuf>,
    look: ResolvedLook,
    fps: f32,
    last_frame: u32,
    solid_count: usize,
    session: Option<SnowSession>,
    stats: BaSnowStats,
    #[cfg(test)]
    sim_steps: u64,
}

impl Source {
    fn new(
        scene_config: SnowSceneConfig,
        config_hash: [u8; 32],
        cache_dir: Option<PathBuf>,
        look: ResolvedLook,
        last_frame: u32,
        solid_count: usize,
    ) -> Self {
        let fps = scene_config.solver.fps;
        Self {
            scene_config,
            config_hash,
            cache_dir,
            look,
            fps,
            last_frame,
            solid_count,
            session: None,
            stats: BaSnowStats::default(),
            #[cfg(test)]
            sim_steps: 0,
        }
    }

    #[cfg(test)]
    pub(super) fn sim_steps(&self) -> u64 {
        self.sim_steps
    }

    fn cache_key_dir(&self) -> Option<PathBuf> {
        let dir = self.cache_dir.as_ref()?;
        let hex = hex::encode(&self.config_hash[..8]);
        Some(dir.join(hex))
    }

    fn read_cached(&self, frame: u32) -> anyhow::Result<Option<SnowFrame>> {
        let Some(dir) = self.cache_key_dir() else {
            return Ok(None);
        };
        match cache::read_frame(&dir, frame) {
            Ok(cached) => {
                if cached.frame != frame {
                    return Err(anyhow::anyhow!(
                        "cached snow frame has index {} instead of {frame}",
                        cached.frame
                    ));
                }
                Ok(Some(cached))
            }
            Err(ba_snow_gpu::SnowError::Io(e)) if e.kind() == std::io::ErrorKind::NotFound => {
                Ok(None)
            }
            Err(e) => Err(anyhow::anyhow!(e)),
        }
    }

    fn write_cached(&self, frame: &SnowFrame) -> anyhow::Result<()> {
        let Some(dir) = self.cache_key_dir() else {
            return Ok(());
        };
        cache::write_frame(&dir, frame).map_err(|e| anyhow::anyhow!(e))?;
        Ok(())
    }

    fn solve(&mut self, target: u32) -> anyhow::Result<SnowFrame> {
        if self.session.is_none() {
            self.session =
                Some(SnowSession::new(self.scene_config.clone()).map_err(|e| anyhow::anyhow!(e))?);
        }
        if self.session.as_ref().unwrap().current_frame() > target {
            self.session =
                Some(SnowSession::new(self.scene_config.clone()).map_err(|e| anyhow::anyhow!(e))?);
        }
        let mut solved: Option<SnowFrame> = None;
        if target == 0 || self.cache_dir.is_some() {
            let session = self.session.as_mut().unwrap();
            if session.current_frame() == 0 {
                let frame = session.frame().map_err(|e| anyhow::anyhow!(e))?;
                self.stats = BaSnowStats::from(session.solver().stats());
                self.write_cached(&frame)?;
                solved = Some(frame);
            }
        }
        loop {
            let session = self.session.as_mut().unwrap();
            if session.current_frame() >= target {
                break;
            }
            session.step().map_err(|e| anyhow::anyhow!(e))?;
            #[cfg(test)]
            {
                self.sim_steps += 1;
            }
            let current = session.current_frame();
            let frame = session.frame().map_err(|e| anyhow::anyhow!(e))?;
            if frame.frame != current {
                return Err(anyhow::anyhow!("snow session frame mismatch"));
            }
            self.stats = BaSnowStats::from(session.solver().stats());
            self.write_cached(&frame)?;
            solved = Some(frame);
        }
        let frame = match solved {
            Some(frame) if frame.frame == target => frame,
            _ => {
                let session = self.session.as_mut().unwrap();
                let frame = session.frame().map_err(|e| anyhow::anyhow!(e))?;
                self.stats = BaSnowStats::from(session.solver().stats());
                self.write_cached(&frame)?;
                frame
            }
        };
        if frame.frame != target {
            return Err(anyhow::anyhow!(
                "snow frame {} does not match requested {target}",
                frame.frame
            ));
        }
        Ok(frame)
    }

    fn frame(&mut self, target: u32) -> anyhow::Result<SnowFrame> {
        if let Some(frame) = self.read_cached(target)? {
            return Ok(frame);
        }
        self.solve(target)
    }

    pub fn append(
        &mut self,
        frame: u32,
        index: usize,
        sample: &mut film::Sample<'_>,
    ) -> anyhow::Result<()> {
        if frame > self.last_frame {
            return Err(anyhow::anyhow!(
                "snow frame {frame} exceeds last_frame {}",
                self.last_frame
            ));
        }
        let snow = self.frame(frame)?;
        let look = self.look;
        let fps = self.fps;
        let eye = sample.scene.camera.location;
        let pixel_angle = 36.0 / (sample.scene.lens.max(1.0) * 1920.0);
        type Attribute = (&'static str, Vec<[f32; 4]>);
        type AddMesh<'a> = dyn FnMut(
                &str,
                Vec<[f32; 3]>,
                Vec<[f32; 3]>,
                Vec<u32>,
                Vec<[f32; 3]>,
                u32,
                Option<Attribute>,
            ) -> anyhow::Result<()>
            + 'a;
        let mut add_mesh = |label: &str,
                            positions: Vec<[f32; 3]>,
                            normals: Vec<[f32; 3]>,
                            indices: Vec<u32>,
                            velocities: Vec<[f32; 3]>,
                            material: u32,
                            attribute: Option<Attribute>|
         -> anyhow::Result<()> {
            if indices.is_empty() {
                return Ok(());
            }
            let scene = sample.scene.to_mut();
            let name = format!("Snow.{index}.{label}");
            anyhow::ensure!(
                !scene.meshes.iter().any(|m| m.name == name),
                "duplicate mesh {name}"
            );
            let mut geometry =
                film::triangles(positions, indices).map_err(|(_, msg)| anyhow::anyhow!(msg))?;
            geometry.material_indices = vec![material as i32; geometry.face_offsets.len() - 1];
            let mesh_index = scene.meshes.len();
            if let Some((attr, values)) = attribute {
                anyhow::ensure!(
                    values.len() == geometry.positions.len(),
                    "snow attribute length mismatch"
                );
                sample.rain.push((mesh_index, attr, values));
            }
            if velocities.len() == geometry.positions.len() && !velocities.is_empty() {
                sample.velocity.insert(mesh_index, (fps, velocities));
            }
            if normals.len() == geometry.positions.len() {
                sample.normals.push((mesh_index, normals));
            }
            scene.meshes.push(MeshObject {
                name,
                geometry,
                ..Default::default()
            });
            Ok(())
        };

        add_mesh(
            "Surface",
            snow.mesh.positions.clone(),
            snow.mesh.normals.clone(),
            snow.mesh.indices.clone(),
            snow.mesh.velocities.clone(),
            look.snow_material,
            Some((".cycles.attr.snow_state", snow.mesh.surface.clone())),
        )?;

        let flakes: Vec<AirborneSnow> = snow
            .air
            .iter()
            .copied()
            .filter(|a| a.kind != AirKind::Powder as u32)
            .collect();
        let powder: Vec<AirborneSnow> = snow
            .air
            .iter()
            .copied()
            .filter(|a| a.kind == AirKind::Powder as u32)
            .collect();
        let emit_air = |label: &str,
                        air: &[AirborneSnow],
                        material: u32,
                        add_mesh: &mut AddMesh<'_>|
         -> anyhow::Result<()> {
            if air.is_empty() {
                return Ok(());
            }
            let mesh = crystal::mesh(air, &eye, pixel_angle);
            if mesh.indices.is_empty() {
                return Ok(());
            }
            anyhow::ensure!(
                mesh.positions.len() == mesh.shade.len(),
                "flake shade length mismatch"
            );
            add_mesh(
                label,
                mesh.positions,
                mesh.normals,
                mesh.indices,
                mesh.velocities,
                material,
                Some((".cycles.attr.flake_shade", mesh.shade)),
            )
        };
        emit_air("Flakes", &flakes, look.flake_material, &mut add_mesh)?;
        if look.show_powder_mesh {
            emit_air("Powder", &powder, look.powder_material, &mut add_mesh)?;
        }

        if look.mist_density > 0.0 && !snow.air.is_empty() {
            let grid = crystal::density_grid(&snow.air, look.mist_cell);
            if !grid.density.is_empty() {
                let frame = crystal::mist_frame(&grid);
                if !frame.is_empty() {
                    let bytes = vdb_writer::write_vdb_bytes(&frame, false)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    sample.snow_mist.push(MistVolume {
                        index,
                        bytes,
                        density: look.mist_density,
                    });
                }
            }
        }
        Ok(())
    }
}

/// # Safety
/// cfg, materials, solids, covers, receivers, volumes, look and out follow baku.h.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow(
    scene: u64,
    cfg: *const BaSnowConfig,
    materials: *const BaSnowMaterial,
    material_count: usize,
    solids: *const BaSnowSolid,
    solid_count: usize,
    covers: *const BaSnowCover,
    cover_count: usize,
    receivers: *const u32,
    receiver_count: usize,
    volumes: *const BaSnowVolume,
    volume_count: usize,
    wind: *const BaSnowWind,
    fall: *const BaSnowFall,
    powder: *const BaSnowPowder,
    look: *const BaSnowLook,
    cache_dir: *const c_char,
    out: *mut u32,
) -> BaStatus {
    film::edit(scene, |d| {
        let c = unsafe { pointer(cfg.cast_mut())?.read() };
        let look_raw = unsafe { pointer(look.cast_mut())?.read() };
        let out = pointer(out)?;
        let materials = unsafe { slice(materials, material_count)? };
        let solids = unsafe { slice(solids, solid_count)? };
        let covers = unsafe { slice(covers, cover_count)? };
        let receivers = unsafe { slice(receivers, receiver_count)? };
        let volumes = unsafe { slice(volumes, volume_count)? };
        if !c
            .gravity
            .into_iter()
            .chain(c.min)
            .chain(c.max)
            .chain([c.cell, c.fps, c.courant, c.rest_speed])
            .all(f32::is_finite)
        {
            return Err(invalid("non-finite snow config"));
        }
        let mats: Vec<SnowMaterial> = if materials.is_empty() {
            vec![SnowMaterial::packed()]
        } else {
            materials.iter().map(|m| SnowMaterial::from(*m)).collect()
        };
        for m in &mats {
            m.validate().map_err(|e| invalid(&e.to_string()))?;
        }

        let mut colliders = Vec::with_capacity(solids.len());
        for (i, solid) in solids.iter().enumerate() {
            colliders.push(solid_from_c(d, *solid, i, c.last_frame)?);
        }

        let s0 = d.film.geometry(&d.scene, 0)?;
        let mut snow_covers = Vec::with_capacity(covers.len());
        for (ci, cover) in covers.iter().enumerate() {
            let start = cover.first_receiver as usize;
            let count = cover.receiver_count as usize;
            let end = start
                .checked_add(count)
                .ok_or_else(|| invalid("snow cover receiver range overflow"))?;
            if end > receivers.len() {
                return Err(invalid("snow cover receiver range"));
            }
            let holds = if cover.holds.is_null() || count == 0 {
                None
            } else {
                Some(unsafe { std::slice::from_raw_parts(cover.holds, count) })
            };
            let mut surfaces = Vec::with_capacity(count);
            for (offset, &id) in receivers[start..end].iter().enumerate() {
                let (vertices, triangles) = world_mesh(&s0, id)
                    .map_err(|_| invalid(&format!("snow cover {ci} receiver mesh {id}")))?;
                surfaces.push(Surface {
                    vertices,
                    triangles,
                    holds_snow: holds.is_none_or(|h| h[offset] != 0),
                });
            }
            snow_covers.push(Cover {
                surfaces,
                config: cover_config(cover),
            });
        }

        let mut snow_volumes = Vec::with_capacity(volumes.len());
        for (i, v) in volumes.iter().enumerate() {
            snow_volumes.push(volume_from_c(&s0, *v, i)?);
        }
        drop(s0);

        let wind_cfg = if wind.is_null() {
            None
        } else {
            let w = unsafe { pointer(wind.cast_mut())?.read() };
            if !w
                .velocity
                .into_iter()
                .chain([w.gust, w.turbulence, w.eddy, w.cell])
                .all(f32::is_finite)
            {
                return Err(invalid("non-finite snow wind"));
            }
            Some(WindConfig {
                velocity: w.velocity,
                gust: w.gust,
                turbulence: w.turbulence,
                eddy: w.eddy,
                cell: w.cell,
                seed: w.seed,
            })
        };
        let fall_cfg = if fall.is_null() {
            None
        } else {
            let f = unsafe { pointer(fall.cast_mut())?.read() };
            if !f
                .size
                .into_iter()
                .chain(f.mix)
                .chain([f.accumulation])
                .all(f32::is_finite)
            {
                return Err(invalid("non-finite snow fall"));
            }
            Some(SnowfallConfig {
                flakes: f.flakes,
                size: f.size,
                mix: f.mix,
                accumulation: f.accumulation,
                material: f.material,
                seed: f.seed,
            })
        };
        let powder_cfg = if powder.is_null() {
            None
        } else {
            let p = unsafe { pointer(powder.cast_mut())?.read() };
            if ![p.threshold, p.rate, p.radius[0], p.radius[1]]
                .into_iter()
                .all(f32::is_finite)
            {
                return Err(invalid("non-finite snow powder"));
            }
            Some(PowderConfig {
                capacity: p.capacity,
                threshold: p.threshold,
                rate: p.rate,
                radius: p.radius,
                seed: p.seed,
            })
        };
        let resolved_look = ResolvedLook::new(d, look_raw)?;
        let scene_config = SnowSceneConfig {
            solver: SnowConfig {
                cell: c.cell,
                fps: c.fps,
                min: c.min,
                max: c.max,
                gravity: c.gravity,
                materials: mats,
                colliders,
                substeps: c.substeps,
                courant: c.courant,
                rest_speed: c.rest_speed,
                rest_frames: c.rest_frames,
                measure_contact: c.measure_contact != 0,
            },
            covers: snow_covers,
            volumes: snow_volumes,
            wind: wind_cfg,
            fall: fall_cfg,
            powder: powder_cfg,
        };
        scene_config
            .solver
            .validate()
            .map_err(|e| invalid(&e.to_string()))?;
        let hash = hash_scene_config(&scene_config, &look_raw, c.last_frame).map_err(engine)?;
        let config_hash = hash.finish();
        let cache = if cache_dir.is_null() {
            None
        } else {
            Some(PathBuf::from(unsafe { path_text(cache_dir)? }))
        };
        let index = u32::try_from(d.film.snow.len()).map_err(|_| invalid("snow count"))?;
        unsafe { out.write(index) };
        let solid_count = scene_config.solver.colliders.len();
        d.film.snow.push(Arc::new(Mutex::new(Source::new(
            scene_config,
            config_hash,
            cache,
            resolved_look,
            c.last_frame,
            solid_count,
        ))));
        Ok(())
    })
}

/// # Safety
/// out points to one writable BaSnowStats.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow_stats(
    scene: u64,
    index: u32,
    out: *mut BaSnowStats,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        with(&SCENES, scene, |d| {
            let source = d
                .film
                .snow
                .get(index as usize)
                .ok_or_else(|| invalid("snow index"))?;
            let guard = source.lock().map_err(|_| engine("snow source poisoned"))?;
            unsafe { out.write(guard.stats) };
            Ok(())
        })
    })
}

/// # Safety
/// out points to six writable floats: linear then angular impulse.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_scene_snow_contact(
    scene: u64,
    index: u32,
    solid: u32,
    out: *mut f32,
) -> BaStatus {
    boundary(|| {
        let out = pointer(out)?;
        with(&SCENES, scene, |d| {
            let source = d
                .film
                .snow
                .get(index as usize)
                .ok_or_else(|| invalid("snow index"))?;
            let guard = source.lock().map_err(|_| engine("snow source poisoned"))?;
            if solid as usize >= guard.solid_count {
                return Err(invalid("snow solid index"));
            }
            let load = guard
                .session
                .as_ref()
                .and_then(|s| s.solver().contact().get(solid as usize).copied())
                .unwrap_or_default();
            let values = [
                load.impulse[0],
                load.impulse[1],
                load.impulse[2],
                load.angular_impulse[0],
                load.angular_impulse[1],
                load.angular_impulse[2],
            ];
            unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), out.as_ptr(), values.len()) };
            Ok(())
        })
    })
}

/// # Safety
/// name is a NUL-terminated UTF-8 preset; out receives the material.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ba_snow_material(
    name: *const c_char,
    out: *mut BaSnowMaterial,
) -> BaStatus {
    boundary(|| {
        let name = unsafe { text(name)? };
        let out = pointer(out)?;
        let material = SnowMaterial::named(&name).map_err(|e| invalid(&e.to_string()))?;
        unsafe { out.write(BaSnowMaterial::from(material)) };
        Ok(())
    })
}
#[cfg(test)]
mod tests {
    use super::*;

    fn gpu() -> bool {
        let ok = ba_fluid_gpu::gpu_context::gpu_available();
        if !ok {
            eprintln!("no GPU adapter; skipped");
        }
        ok
    }

    fn scene() -> u64 {
        let mut s = 0u64;
        assert_eq!(unsafe { ba_scene_new(&mut s) }, BaStatus::Ok);
        s
    }

    fn base_config(last_frame: u32) -> BaSnowConfig {
        BaSnowConfig {
            cell: 0.04,
            fps: 24.0,
            min: [-0.5, -0.5, -0.1],
            max: [0.5, 0.5, 1.0],
            gravity: [0.0, 0.0, -9.81],
            substeps: 2,
            courant: 0.45,
            rest_speed: 0.03,
            rest_frames: 5,
            measure_contact: 0,
            last_frame,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn snow_args(
        _s: u64,
        scene_id: u64,
        cfg: &BaSnowConfig,
        materials: &[BaSnowMaterial],
        solids: &[BaSnowSolid],
        covers: &[BaSnowCover],
        receivers: &[u32],
        volumes: &[BaSnowVolume],
        look: &BaSnowLook,
        cache: Option<&std::ffi::CStr>,
    ) -> BaStatus {
        let mut out = 0u32;
        unsafe {
            ba_scene_snow(
                scene_id,
                cfg,
                materials.as_ptr(),
                materials.len(),
                solids.as_ptr(),
                solids.len(),
                covers.as_ptr(),
                covers.len(),
                receivers.as_ptr(),
                receivers.len(),
                volumes.as_ptr(),
                volumes.len(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                look,
                cache.map_or(std::ptr::null(), |c| c.as_ptr()),
                &mut out,
            )
        }
    }

    #[test]
    fn snow_material_and_null_or_bad_arguments() {
        let mut material = BaSnowMaterial {
            density: 0.0,
            ..Default::default()
        };
        assert_eq!(
            unsafe { ba_snow_material(c"powder".as_ptr(), &mut material) },
            BaStatus::Ok
        );
        assert_eq!(material.density, 130.0);
        assert_eq!(
            unsafe { ba_snow_material(c"crunchy".as_ptr(), &mut material) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_snow_material(std::ptr::null(), &mut material) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_snow_material(c"packed".as_ptr(), std::ptr::null_mut()) },
            BaStatus::InvalidArgument
        );
        let s = scene();
        let cfg = base_config(0);
        let mat = [BaSnowMaterial::default()];
        let look = BaSnowLook::default();
        let mut out = 99u32;
        assert_eq!(
            unsafe {
                ba_scene_snow(
                    s,
                    std::ptr::null(),
                    mat.as_ptr(),
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &look,
                    std::ptr::null(),
                    &mut out,
                )
            },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe {
                ba_scene_snow(
                    s,
                    &cfg,
                    std::ptr::null(),
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &look,
                    std::ptr::null(),
                    &mut out,
                )
            },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe {
                ba_scene_snow(
                    s,
                    &cfg,
                    mat.as_ptr(),
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &mut out,
                )
            },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe {
                ba_scene_snow(
                    s,
                    &cfg,
                    mat.as_ptr(),
                    1,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    0,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    &look,
                    std::ptr::null(),
                    std::ptr::null_mut(),
                )
            },
            BaStatus::InvalidArgument
        );
        let bad_solid = BaSnowSolid {
            kind: BA_SNOW_SOLID_MESH,
            id: 99,
            ..Default::default()
        };
        assert_eq!(
            snow_args(s, s, &cfg, &mat, &[bad_solid], &[], &[], &[], &look, None),
            BaStatus::InvalidArgument
        );
        let cover = BaSnowCover {
            first_receiver: 0,
            receiver_count: 1,
            ..Default::default()
        };
        assert_eq!(
            snow_args(s, s, &cfg, &mat, &[], &[cover], &[99], &[], &look, None),
            BaStatus::InvalidArgument
        );
        let bad_volume = BaSnowVolume {
            kind: 2,
            id: 99,
            ..Default::default()
        };
        assert_eq!(
            snow_args(s, s, &cfg, &mat, &[], &[], &[], &[bad_volume], &look, None),
            BaStatus::InvalidArgument
        );
        let bad_look = BaSnowLook {
            snow_material: 7,
            ..Default::default()
        };
        assert_eq!(
            snow_args(s, s, &cfg, &mat, &[], &[], &[], &[], &bad_look, None),
            BaStatus::InvalidArgument
        );
        let solid = BaSnowSolid {
            kind: BA_SNOW_SOLID_PLANE,
            p1: [0.0, 0.0, 1.0],
            ..Default::default()
        };
        snow_args(s, s, &cfg, &mat, &[solid], &[], &[], &[], &look, None);
        let mut stats = BaSnowStats::default();
        assert_eq!(
            unsafe { ba_scene_snow_stats(s, 0, &mut stats) },
            BaStatus::Ok
        );
        assert_eq!(stats.particles, 0);
        assert_eq!(
            unsafe { ba_scene_snow_stats(s, 0, std::ptr::null_mut()) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_scene_snow_stats(s, 5, &mut stats) },
            BaStatus::InvalidArgument
        );
        let mut contact = [0.0f32; 6];
        assert_eq!(
            unsafe { ba_scene_snow_contact(s, 0, 0, contact.as_mut_ptr()) },
            BaStatus::Ok
        );
        assert_eq!(
            unsafe { ba_scene_snow_contact(s, 0, 1, contact.as_mut_ptr()) },
            BaStatus::InvalidArgument
        );
        assert_eq!(
            unsafe { ba_scene_snow_contact(s, 0, 0, std::ptr::null_mut()) },
            BaStatus::InvalidArgument
        );
        assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::Ok);
    }

    type SurfaceFrame = (Vec<[f32; 3]>, Vec<u32>, Vec<[f32; 4]>, u64, u32);

    fn surface_frame(s: u64, frame: u32) -> SurfaceFrame {
        with(&SCENES, s, |d| {
            let sample = d.film.sample(&d.scene, frame)?;
            let (idx, mesh) = sample
                .scene
                .meshes
                .iter()
                .enumerate()
                .find(|(_, m)| m.name == "Snow.0.Surface")
                .ok_or_else(|| invalid("missing Snow.0.Surface"))?;
            assert!(!mesh.geometry.positions.is_empty());
            assert!(!mesh.geometry.face_offsets.is_empty());
            let attr = sample
                .rain
                .iter()
                .find(|(i, label, _)| *i == idx && *label == ".cycles.attr.snow_state")
                .ok_or_else(|| invalid("missing snow_state attribute"))?;
            assert_eq!(attr.2.len(), mesh.geometry.positions.len());
            assert!(sample.normals.iter().any(|(i, _)| *i == idx));
            let a = mesh.geometry.positions.clone();
            let b = mesh
                .geometry
                .corner_verts
                .iter()
                .map(|&v| v as u32)
                .collect();
            let attr_values = attr.2.clone();
            let guard = d.film.snow[0].lock().map_err(|_| engine("snow poisoned"))?;
            let steps = guard.sim_steps();
            let current = guard
                .session
                .as_ref()
                .map_or(u32::MAX, |s| s.current_frame());
            Ok((a, b, attr_values, steps, current))
        })
        .unwrap()
    }

    #[test]
    fn snow_box_on_plane_bakes_exports_and_caches() {
        if !gpu() {
            return;
        }
        let dir = tempfile::tempdir().unwrap();
        let cache = CString::new(dir.path().to_str().unwrap()).unwrap();
        let cfg = base_config(3);
        let mat = [BaSnowMaterial::from(SnowMaterial::packed())];
        let solid = BaSnowSolid {
            kind: BA_SNOW_SOLID_PLANE,
            p1: [0.0, 0.0, 1.0],
            ..Default::default()
        };
        let volume = BaSnowVolume {
            kind: 0,
            min: [-0.12, -0.12, 0.12],
            max: [0.12, 0.12, 0.28],
            velocity: [0.0; 3],
            material: 0,
            at_rest: 0,
            ..Default::default()
        };
        let look = BaSnowLook::default();
        let s = scene();
        assert_eq!(
            snow_args(
                s,
                s,
                &cfg,
                &mat,
                &[solid],
                &[],
                &[],
                &[volume],
                &look,
                Some(&cache),
            ),
            BaStatus::Ok
        );
        let (pos2, idx2, attr2, steps2, cur2) = surface_frame(s, 2);
        assert_eq!(steps2, 2);
        assert_eq!(cur2, 2);
        assert_eq!(attr2.len(), pos2.len());
        assert!(pos2.iter().all(|p| p.iter().all(|v| v.is_finite())));
        let mut stats = BaSnowStats::default();
        assert_eq!(
            unsafe { ba_scene_snow_stats(s, 0, &mut stats) },
            BaStatus::Ok
        );
        assert_eq!(stats.frame, 2);
        assert!(stats.particles > 0);
        with(&SCENES, s, |d| {
            let (descriptor, arena) = d.export(2, 64, 64, 1)?;
            assert!(!descriptor.is_empty() && !arena.is_empty());
            Ok(())
        })
        .unwrap();

        let (pos0, _, _, steps0, _) = surface_frame(s, 0);
        assert_eq!(steps0, 2, "cached frame 0 must not rebuild the session");
        assert!(!pos0.is_empty());
        assert_ne!(pos0, pos2);

        let s2 = scene();
        assert_eq!(
            snow_args(
                s2,
                s2,
                &cfg,
                &mat,
                &[solid],
                &[],
                &[],
                &[volume],
                &look,
                Some(&cache),
            ),
            BaStatus::Ok
        );
        let (warm2, warm_idx2, _, warm_steps2, _) = surface_frame(s2, 2);
        assert_eq!(warm_steps2, 0, "cache hit must execute zero steps");
        let cached2 = with(&SCENES, s, |d| {
            let guard = d.film.snow[0].lock().map_err(|_| engine("snow poisoned"))?;
            let dir = guard
                .cache_key_dir()
                .ok_or_else(|| invalid("missing cache dir"))?;
            let frame = cache::read_frame(&dir, 2).map_err(engine)?;
            Ok(frame.mesh.positions)
        })
        .unwrap();
        assert_eq!(warm2, cached2);
        assert_eq!(warm_idx2, idx2);
        let s3 = scene();
        assert_eq!(
            snow_args(
                s3,
                s3,
                &cfg,
                &mat,
                &[solid],
                &[],
                &[],
                &[volume],
                &look,
                None
            ),
            BaStatus::Ok
        );
        let (_, _, _, steps_forward, cur_forward) = surface_frame(s3, 2);
        assert_eq!(steps_forward, 2);
        assert_eq!(cur_forward, 2);
        let (back0, _, _, steps_back, cur_back) = surface_frame(s3, 0);
        assert!(!back0.is_empty());
        assert_ne!(back0, pos2);
        assert_eq!(steps_back, steps_forward);
        assert_eq!(cur_back, 0, "backward seek without cache rebuilds session");

        assert_eq!(unsafe { ba_scene_free(s3) }, BaStatus::Ok);
        assert_eq!(unsafe { ba_scene_free(s2) }, BaStatus::Ok);
        assert_eq!(unsafe { ba_scene_free(s) }, BaStatus::Ok);
    }
}
