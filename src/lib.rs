//! # Aura Core
//!
//! Ultra-fast cognitive memory engine based on Sparse Distributed Representations (SDR).
//!
//! Aura Core provides a biologically-inspired memory system that encodes text into
//! high-dimensional sparse binary vectors and retrieves similar memories using
//! Tanimoto similarity with inverted bitmap indexing.
//!
//! ## Performance
//! - SDR encoding: ~17us per text
//! - Retrieval: ~74us (top-5 from 10K records)
//! - Ingestion: ~100K records/sec (batch mode)
//!
//! ## Quick Start
//! ```rust,no_run
//! use aura_core::AuraMemory;
//!
//! let mem = AuraMemory::new("./my_brain").unwrap();
//! mem.process("Rust is a systems programming language").unwrap();
//! mem.process("Python is great for data science").unwrap();
//!
//! let results = mem.retrieve("programming language", 5).unwrap();
//! for text in results {
//!     println!("{}", text);
//! }
//! ```

mod types;
pub mod sdr;
pub mod storage;
pub mod index;
mod memory;

pub use types::{AuraSynapse, Pulse, Flux};
pub use sdr::SDRInterpreter;
pub use storage::{AuraStorage, StoredRecord, StoredHeader};
pub use index::InvertedIndex;
pub use memory::AuraMemory;
