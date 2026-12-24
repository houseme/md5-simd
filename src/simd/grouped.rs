//! Index grouping for the shared batch scheduler.

use alloc::vec::Vec;

use super::{MAX_GROUPS, hash_equal_run, hash_many_with_lanes, pick_batch, platform, run_key};

pub(crate) fn hash_many_grouped_dispatch(inputs: &[&[u8]], outputs: &mut [[u8; 16]]) {
    assert!(
        outputs.len() >= inputs.len(),
        "outputs.len() ({}) < inputs.len() ({})",
        outputs.len(),
        inputs.len()
    );
    let lanes = platform::lanes();
    if !grouping_may_help(inputs, lanes) {
        hash_many_with_lanes(inputs, outputs, lanes);
        return;
    }

    let mut order: Vec<usize> = (0..inputs.len()).collect();
    let key = |&index: &usize| run_key(inputs[index].len());
    order.sort_unstable_by_key(key);
    const CAPACITY: usize = platform::COMPILE_MAX * MAX_GROUPS;
    let mut batch_inputs: [&[u8]; CAPACITY] = [&[]; CAPACITY];
    let mut batch_outputs = [[0u8; 16]; CAPACITY];
    for run in order.chunk_by(|a, b| key(a) == key(b)) {
        // Use the scheduler's maximum batch size, including its scalar tail.
        for indices in run.chunks(lanes * MAX_GROUPS) {
            let count = indices.len();
            for (&index, input) in indices.iter().zip(&mut batch_inputs) {
                *input = inputs[index];
            }
            hash_equal_run(&batch_inputs[..count], &mut batch_outputs[..count], lanes);
            for (&index, &output) in indices.iter().zip(&batch_outputs) {
                outputs[index] = output;
            }
        }
    }
}

fn grouping_may_help(inputs: &[&[u8]], lanes: usize) -> bool {
    if inputs.len() < 4 || lanes < 4 {
        return false;
    }
    let mut ascending = true;
    let mut descending = true;
    let mut unbatched_candidate = false;
    let mut short_count = 0;
    let mut start = 0;
    while start < inputs.len() {
        let len = run_key(inputs[start].len());
        let mut end = start + 1;
        while end < inputs.len() && run_key(inputs[end].len()) == len {
            end += 1;
        }
        // Full batches can leave scalar tails that regrouping can combine.
        let remainder = (end - start) % (lanes * MAX_GROUPS);
        if len == 55 && remainder < 8 {
            short_count += remainder;
            unbatched_candidate |= short_count >= 8;
        } else {
            unbatched_candidate |= remainder != 0
                && pick_batch(remainder, lanes, len) == 0
                && pick_batch(inputs.len(), lanes, len) != 0;
        }
        if end < inputs.len() {
            ascending &= len < run_key(inputs[end].len());
            descending &= len > run_key(inputs[end].len());
        }
        if unbatched_candidate && !ascending && !descending {
            return true;
        }
        start = end;
    }
    // Monotonic lengths already collect every equal-length run. Only unbatched
    // messages that could reach a SIMD crossover can benefit from regrouping.
    false
}

#[cfg(test)]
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
    fn full_batches_do_not_hide_scalar_tails() {
        let a = [0u8; 64];
        let b = [0u8; 128];
        for lanes in [4, 8, 16] {
            for tail in 1..4 {
                let inputs: alloc::vec::Vec<&[u8]> = (0..4)
                    .flat_map(|_| {
                        core::iter::repeat_n(a.as_slice(), lanes * super::MAX_GROUPS + tail)
                            .chain(core::iter::repeat_n(b.as_slice(), 4))
                    })
                    .collect();
                assert!(
                    grouping_may_help(&inputs, lanes),
                    "lanes={lanes}, tail={tail}"
                );
            }
        }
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
