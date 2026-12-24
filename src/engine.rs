//! Batch hashing and incremental multi-stream operations.
//!
//! MD5 is for legacy interoperability and non-adversarial checksums only.

use crate::backend;
use crate::md5::Md5;
use crate::multibuf;
use crate::simd;
use crate::state::Md5State;
#[cfg(feature = "std")]
use alloc::string::String;

/// Batch MD5 engine. Construct once and reuse.
#[derive(Clone, Copy, Debug, Default)]
pub struct Md5Engine;

impl Md5Engine {
    /// Create an engine using the process-default backend.
    #[inline]
    pub const fn new() -> Self {
        Self
    }

    /// Active single-stream backend name.
    #[inline]
    pub fn backend_name(self) -> &'static str {
        backend::backend_name()
    }

    /// Multi-buffer kernel label (`none` unless feature `simd` is on and active).
    #[inline]
    pub fn simd_name(self) -> &'static str {
        simd::simd_name()
    }

    /// Effective batch width for `hash_many`.
    ///
    /// Maximum usable SIMD width, or 2 for the experimental scalar pair
    /// path, or 1 for sequential hashing. Individual calls may use fewer lanes.
    #[inline]
    pub fn lanes(self) -> usize {
        let s = simd::runtime_lanes();
        if s > 1 {
            s
        } else if multibuf::pair_path_active() {
            2
        } else {
            1
        }
    }

    /// Hash independent messages into `outputs`.
    ///
    /// Contiguous equal-length runs may use SIMD when enabled and available.
    /// Lengths 1–55 can share a run because each needs one padded block.
    /// Other inputs use the active single-stream backend. Order is preserved;
    /// extra output slots are left unchanged. No allocation or thread spawning.
    ///
    /// # Panics
    /// Panics if `outputs.len() < inputs.len()`.
    #[inline]
    pub fn hash_many(self, inputs: &[&[u8]], outputs: &mut [[u8; 16]]) {
        simd::hash_many_dispatch(inputs, outputs);
    }

    /// Hash messages after grouping equal lengths while restoring output order.
    ///
    /// This is for callers that own an object scheduling queue and can pay one
    /// index allocation and sort to expose non-adjacent equal-length runs.
    /// Batch input and output scratch space has a fixed size on the stack.
    /// The original [`Self::hash_many`] remains allocation-free and preserves
    /// the input order during dispatch. Both paths use the same SIMD eligibility
    /// and scalar fallback policy, with results restored to caller order.
    ///
    /// # Panics
    /// Panics if `outputs.len() < inputs.len()`.
    #[cfg(feature = "std")]
    pub fn hash_many_grouped(self, inputs: &[&[u8]], outputs: &mut [[u8; 16]]) {
        simd::hash_many_grouped_dispatch(inputs, outputs);
    }

    /// Hash independent messages to lowercase hex (ETag-shaped).
    ///
    /// # Panics
    /// Panics if `outputs.len() < inputs.len()`.
    #[cfg(feature = "std")]
    pub fn hash_many_hex(self, inputs: &[&[u8]], outputs: &mut [String]) {
        assert!(
            outputs.len() >= inputs.len(),
            "outputs.len() ({}) < inputs.len() ({})",
            outputs.len(),
            inputs.len()
        );
        let mut digests = std::vec![[0u8; 16]; inputs.len()];
        self.hash_many(inputs, &mut digests);
        for (d, output) in digests.iter().zip(outputs.iter_mut()) {
            *output = crate::md5::hex_encode(d);
        }
    }

    /// Hash one message via the active single-stream path.
    #[inline]
    pub fn hash_one(self, input: &[u8]) -> [u8; 16] {
        backend::hash(input)
    }

    /// Append `inputs[i]` to `states[i]` for independent streams.
    ///
    /// Inputs may have different lengths, including zero. With SIMD available,
    /// four or more streams in a scheduling window can share complete blocks.
    /// Partial blocks and small groups use the single-stream backend.
    ///
    /// # Panics
    /// Panics if `states.len() != inputs.len()`.
    #[inline]
    pub fn update_many(self, states: &mut [Md5State], inputs: &[&[u8]]) {
        assert_eq!(states.len(), inputs.len(), "states.len() != inputs.len()");
        simd::update_many(states, inputs);
    }

    /// Snapshot several streams without consuming them or changing spare outputs.
    ///
    /// # Panics
    /// Panics if `outputs.len() < states.len()`.
    #[inline]
    pub fn finalize_many(self, states: &[Md5State], outputs: &mut [[u8; 16]]) {
        assert!(
            outputs.len() >= states.len(),
            "outputs.len() ({}) < states.len() ({})",
            outputs.len(),
            states.len()
        );
        simd::finalize_many(states, outputs);
    }

    /// Streaming hasher on the active backend.
    #[inline]
    pub fn hasher(self) -> Md5 {
        Md5::new()
    }
}

/// Hash many independent messages with the process-default engine.
#[inline]
pub fn md5_many(inputs: &[&[u8]], outputs: &mut [[u8; 16]]) {
    Md5Engine::new().hash_many(inputs, outputs);
}
