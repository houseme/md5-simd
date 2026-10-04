//! Batch hashing and scalar incremental multi-stream operations.
//!
//! MD5 is for legacy interoperability and non-adversarial checksums only.

use crate::backend;
use crate::md5::Md5;
use crate::multibuf;
use crate::simd;
use crate::state::Md5State;
#[cfg(feature = "std")]
use alloc::string::String;
#[cfg(feature = "std")]
use alloc::vec::Vec;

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
    /// the input order during dispatch. Grouping is used only when the sorted
    /// workload contains a run eligible for the active SIMD backend; otherwise
    /// this falls back to [`Self::hash_many`].
    ///
    /// # Panics
    /// Panics if `outputs.len() < inputs.len()`.
    #[cfg(feature = "std")]
    pub fn hash_many_grouped(self, inputs: &[&[u8]], outputs: &mut [[u8; 16]]) {
        assert!(
            outputs.len() >= inputs.len(),
            "outputs.len() ({}) < inputs.len() ({})",
            outputs.len(),
            inputs.len()
        );
        let lanes = simd::runtime_lanes();
        if !grouping_may_help(inputs, lanes) {
            self.hash_many(inputs, outputs);
            return;
        }

        let mut order: Vec<usize> = (0..inputs.len()).collect();
        order.sort_unstable_by_key(|&index| inputs[index].len());
        let same_length = |&a: &usize, &b: &usize| inputs[a].len() == inputs[b].len();
        if !order
            .chunk_by(same_length)
            .any(|run| simd::pick_batch(run.len(), lanes, inputs[run[0]].len()) != 0)
        {
            self.hash_many(inputs, outputs);
            return;
        }

        const CAPACITY: usize = simd::simd_lanes() * simd::MAX_GROUPS;
        let mut batch_inputs: [&[u8]; CAPACITY] = [&[]; CAPACITY];
        let mut batch_outputs = [[0u8; 16]; CAPACITY];
        for mut run in order.chunk_by(same_length) {
            while !run.is_empty() {
                let batch = simd::pick_batch(run.len(), lanes, inputs[run[0]].len());
                if batch == 0 {
                    for &index in run {
                        outputs[index] = backend::hash(inputs[index]);
                    }
                    break;
                }
                let (indices, remaining) = run.split_at(batch);
                for (&index, input) in indices.iter().zip(&mut batch_inputs) {
                    *input = inputs[index];
                }
                self.hash_many(&batch_inputs[..batch], &mut batch_outputs[..batch]);
                for (&index, &output) in indices.iter().zip(&batch_outputs) {
                    outputs[index] = output;
                }
                run = remaining;
            }
        }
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

    /// Increment several independent streams through the scalar backend.
    ///
    /// # Panics
    /// Panics if `states.len() != inputs.len()`.
    #[inline]
    pub fn update_many(self, states: &mut [Md5State], inputs: &[&[u8]]) {
        assert_eq!(states.len(), inputs.len());
        for (state, input) in states.iter_mut().zip(inputs.iter()) {
            state.update(input);
        }
    }

    /// Snapshot-finalize several streams sequentially (states are not consumed).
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
        for (state, output) in states.iter().zip(outputs.iter_mut()) {
            *output = state.finalize();
        }
    }

    /// Streaming hasher on the active backend.
    #[inline]
    pub fn hasher(self) -> Md5 {
        Md5::new()
    }
}

#[cfg(feature = "std")]
fn grouping_may_help(inputs: &[&[u8]], lanes: usize) -> bool {
    if inputs.len() < 4 || lanes < 4 {
        return false;
    }
    let mut ascending = true;
    let mut descending = true;
    let mut unbatched_candidate = false;
    let mut start = 0;
    while start < inputs.len() {
        let len = inputs[start].len();
        let mut end = start + 1;
        while end < inputs.len() && inputs[end].len() == len {
            end += 1;
        }
        unbatched_candidate |= simd::pick_batch(end - start, lanes, len) == 0
            && simd::pick_batch(inputs.len(), lanes, len) != 0;
        if end < inputs.len() {
            ascending &= len < inputs[end].len();
            descending &= len > inputs[end].len();
        }
        start = end;
    }
    // Monotonic lengths already collect every equal-length run. Only unbatched
    // messages that could reach a SIMD crossover can benefit from regrouping.
    unbatched_candidate && !ascending && !descending
}

/// Hash many independent messages with the process-default engine.
#[inline]
pub fn md5_many(inputs: &[&[u8]], outputs: &mut [[u8; 16]]) {
    Md5Engine::new().hash_many(inputs, outputs);
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::grouping_may_help;

    #[test]
    fn adjacent_run_does_not_hide_scattered_candidates() {
        let large = [0u8; 1024];
        let a = [0u8; 64];
        let b = [0u8; 128];
        let inputs: [&[u8]; 12] = [
            &large, &large, &large, &large, &a, &b, &a, &b, &a, &b, &a, &b,
        ];
        assert!(grouping_may_help(&inputs, 8));
    }

    #[test]
    fn grouping_skips_unusable_and_already_grouped_inputs() {
        let short = [0u8; 16];
        let a = [0u8; 64];
        let b = [0u8; 128];
        let scattered: [&[u8]; 8] = [&a, &b, &a, &b, &a, &b, &a, &b];
        assert!(!grouping_may_help(&scattered, 1));
        assert!(!grouping_may_help(&[&short, &[], &short, &[]], 8));
        assert!(!grouping_may_help(&[&a, &a, &a, &a, &b, &b, &b, &b], 8));
        assert!(!grouping_may_help(
            &[&a, &a, &a, &a, &short, &[], &short, &[]],
            8
        ));
        assert!(!grouping_may_help(&[&b, &a, &short, &[]], 8));
    }
}
