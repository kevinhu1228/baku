//! Sparse GPU material-point snow.
//!
//! One particle field carries every state of snow: resting cover of any depth
//! on any mesh, compacted prints and their raised rims, shovelled clumps and
//! shedding slabs. Blocks at rest cost nothing; only moving snow is stepped.
//! Loose grains and falling flakes leave that field and rejoin it on landing,
//! so mass is conserved between the two.

pub mod cache;
pub mod cover;
pub mod error;
pub mod sdf;
pub mod types;

pub use error::{SnowError, SnowResult};
pub use types::*;
