//! Sparse GPU material-point snow.
//!
//! One particle field carries every state of snow: resting cover of any depth
//! on any mesh, compacted prints and their raised rims, shovelled clumps and
//! shedding slabs. Blocks at rest cost nothing; only moving snow is stepped.
//! Loose grains and falling flakes leave that field and rejoin it on landing,
//! so mass is conserved between the two.

pub mod air;
pub mod cache;
pub mod config;
pub mod cover;
pub mod crystal;
pub mod error;
mod gpu;
mod mesher;
pub mod sdf;
pub mod session;
pub mod solver;
pub mod types;
mod wind;

pub use air::{PowderConfig, SnowfallConfig, WindConfig};
pub use config::{SnowCollider, SnowConfig, SnowMaterial};
pub use error::{SnowError, SnowResult};
pub use session::{Cover, SnowSceneConfig, SnowSession, Surface, Volume, VolumeShape};
pub use solver::{ContactLoad, SnowSolver, SnowStats};
pub use types::*;
