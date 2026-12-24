//! Multi-buffer engine API consistency.

use md5_simd::{Md5Engine, Md5State, digest, hex_encode};

mod common;
use common::run_with_large_stack;

#[test]
fn hash_many_matches_single() {
    let engine = Md5Engine::new();
    for n in 1..=16usize {
        let storage: Vec<Vec<u8>> = (0..n)
            .map(|lane| {
                let len = 64 + lane * 37;
                (0..len).map(|i| (lane * 13 + i) as u8).collect()
            })
            .collect();
        let inputs: Vec<&[u8]> = storage.iter().map(|v| v.as_slice()).collect();
        let mut outputs = vec![[0u8; 16]; n];
        engine.hash_many(&inputs, &mut outputs);
        for (input, output) in inputs.iter().zip(outputs.iter()) {
            assert_eq!(*output, digest(input));
        }
    }
}

#[test]
fn hash_many_mixed_lengths() {
    let engine = Md5Engine::new();
    let storage: [&[u8]; 6] = [
        b"",
        b"abc",
        &[0x5au8; 55],
        &[0xa5u8; 64],
        &[0x3cu8; 129],
        &[0x7eu8; 500],
    ];
    let mut outputs = [[0u8; 16]; 6];
    engine.hash_many(&storage, &mut outputs);
    for (input, output) in storage.iter().zip(outputs.iter()) {
        assert_eq!(*output, digest(input), "len={}", input.len());
    }
}

#[test]
fn update_finalize_many_snapshot() {
    let engine = Md5Engine::new();
    let messages: [Vec<u8>; 4] = [
        b"alpha beta gamma".to_vec(),
        b"".to_vec(),
        vec![1u8; 200],
        b"object-etag".to_vec(),
    ];
    let mut states = [Md5State::new(); 4];

    engine.update_many(
        &mut states,
        &[
            &messages[0][..5],
            &messages[1],
            &messages[2][..64],
            &messages[3][..4],
        ],
    );
    engine.update_many(
        &mut states,
        &[
            &messages[0][5..],
            &messages[1],
            &messages[2][64..],
            &messages[3][4..],
        ],
    );

    let mut finals = [[0u8; 16]; 4];
    engine.finalize_many(&states, &mut finals);
    for (msg, out) in messages.iter().zip(finals.iter()) {
        assert_eq!(*out, digest(msg));
        assert_eq!(hex_encode(out), hex_encode(&digest(msg)));
    }

    // Snapshot finalize must not consume state: append more data and re-finalize.
    engine.update_many(&mut states, &[b"!", b"x", b"yy", b"zzz"]);
    let mut finals2 = [[0u8; 16]; 4];
    engine.finalize_many(&states, &mut finals2);
    let expect: Vec<Vec<u8>> = messages
        .iter()
        .zip([
            b"!".as_slice(),
            b"x".as_slice(),
            b"yy".as_slice(),
            b"zzz".as_slice(),
        ])
        .map(|(msg, extra)| {
            let mut v = msg.clone();
            v.extend_from_slice(extra);
            v
        })
        .collect();
    for (msg, out) in expect.iter().zip(finals2.iter()) {
        assert_eq!(*out, digest(msg));
    }
}

#[test]
#[should_panic]
fn hash_many_short_outputs_panics() {
    let engine = Md5Engine::new();
    let mut outputs = [[0u8; 16]; 1];
    engine.hash_many(&[b"a", b"b"], &mut outputs);
}

#[test]
fn equal_runs_cover_lane_group_padding_and_alignment_boundaries() {
    run_with_large_stack(equal_runs_cover_lane_group_padding_and_alignment_boundaries_body);
}

fn equal_runs_cover_lane_group_padding_and_alignment_boundaries_body() {
    use md5::Digest;
    let engine = Md5Engine::new();
    for count in [
        0, 1, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 129,
    ] {
        for len in [0, 31, 32, 55, 56, 63, 64, 65, 119, 120, 127, 128, 129, 1025] {
            let storage: Vec<Vec<u8>> = (0..count)
                .map(|lane| {
                    (0..len + 1)
                        .map(|i| (i as u8).wrapping_mul(31).wrapping_add(lane as u8))
                        .collect()
                })
                .collect();
            // Offset each slice by one byte; vector reads must allow this.
            let inputs: Vec<&[u8]> = storage.iter().map(|msg| &msg[1..]).collect();
            let sentinel = [0xa5; 16];
            let mut outputs = vec![sentinel; count + 2];
            engine.hash_many(&inputs, &mut outputs);
            for (input, output) in inputs.iter().zip(&outputs) {
                assert_eq!(
                    output.as_slice(),
                    md5::Md5::digest(input).as_slice(),
                    "count={count}, len={len}"
                );
            }
            assert_eq!(&outputs[count..], &[sentinel; 2]);
        }
    }
}

#[test]
fn mixed_batch_preserves_equal_run_order_and_tail() {
    run_with_large_stack(mixed_batch_preserves_equal_run_order_and_tail_body);
}

fn mixed_batch_preserves_equal_run_order_and_tail_body() {
    use md5::Digest;
    let lengths = [55, 56, 63, 64, 65, 127, 128, 129];
    let storage: Vec<Vec<u8>> = lengths
        .into_iter()
        .enumerate()
        .flat_map(|(run, len)| {
            (0..(run * 9 + 1)).map(move |lane| vec![(run * 13 + lane) as u8; len])
        })
        .collect();
    let inputs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let mut outputs = vec![[0; 16]; inputs.len()];
    Md5Engine::new().hash_many(&inputs, &mut outputs);
    for (input, output) in inputs.iter().zip(outputs) {
        assert_eq!(output.as_slice(), md5::Md5::digest(input).as_slice());
    }
}

#[cfg(feature = "std")]
#[test]
fn grouped_batch_restores_original_order() {
    let lengths = [1024usize, 64, 1024, 32, 64, 1024, 32, 1024, 64, 32, 64, 32];
    let storage: Vec<Vec<u8>> = lengths
        .iter()
        .enumerate()
        .map(|(index, &len)| vec![(index as u8).wrapping_mul(17); len])
        .collect();
    let inputs: Vec<&[u8]> = storage.iter().map(Vec::as_slice).collect();
    let mut outputs = vec![[0u8; 16]; inputs.len()];
    Md5Engine::new().hash_many_grouped(&inputs, &mut outputs);
    for (input, output) in inputs.iter().zip(outputs.iter()) {
        assert_eq!(*output, digest(input));
    }
}

#[cfg(feature = "std")]
#[test]
fn grouped_batch_covers_scratch_tails_and_scalar_fallbacks() {
    run_with_large_stack(|| {
        for count in [0, 3, 4, 7, 8, 33, 65] {
            for lengths in [[0, 31], [32, 55], [56, 63], [64, 65], [119, 120]] {
                let lengths: Vec<usize> = (0..count).flat_map(|_| lengths).collect();
                assert_grouped_matches_oracle(&lengths);
            }
        }
    });
}

#[cfg(feature = "std")]
#[test]
fn grouped_batch_handles_adjacent_and_scattered_runs() {
    run_with_large_stack(|| {
        let lengths: Vec<usize> = core::iter::repeat_n(1024, 4)
            .chain((0..65).flat_map(|_| [64, 128, 129]))
            .chain([1, 7, 31, 32, 63])
            .collect();
        assert_grouped_matches_oracle(&lengths);
        let distinct: Vec<usize> = (0..67).map(|i| 64 + (i * 31) % 67).collect();
        assert_grouped_matches_oracle(&distinct);
    });
}

#[cfg(feature = "std")]
#[test]
fn grouped_batch_combines_tails_after_full_batches() {
    run_with_large_stack(|| {
        let capacity = md5_simd::runtime_lanes().max(4) * 4;
        for tail in 1..8 {
            for sizes in [[32, 48], [64, 128], [119, 120], [1024, 2048]] {
                let lengths: Vec<usize> = (0..4)
                    .flat_map(|_| {
                        core::iter::repeat_n(sizes[0], capacity + tail)
                            .chain(core::iter::repeat_n(sizes[1], 8))
                    })
                    .collect();
                assert_grouped_matches_oracle(&lengths);
            }
        }
    });
}

#[cfg(feature = "std")]
fn assert_grouped_matches_oracle(lengths: &[usize]) {
    use md5::Digest;

    let storage: Vec<Vec<u8>> = lengths
        .iter()
        .enumerate()
        .map(|(lane, &len)| {
            (0..=len)
                .map(|offset| (lane as u8).wrapping_mul(37).wrapping_add(offset as u8))
                .collect()
        })
        .collect();
    let inputs: Vec<&[u8]> = storage.iter().map(|bytes| &bytes[1..]).collect();
    let sentinel = [0xa5; 16];
    let mut outputs = vec![sentinel; inputs.len() + 2];
    Md5Engine::new().hash_many_grouped(&inputs, &mut outputs);
    for (index, (input, output)) in inputs.iter().zip(&outputs).enumerate() {
        assert_eq!(
            output.as_slice(),
            md5::Md5::digest(input).as_slice(),
            "index={index}, len={}",
            input.len()
        );
    }
    assert_eq!(&outputs[inputs.len()..], &[sentinel; 2]);
}

#[cfg(feature = "std")]
#[test]
#[should_panic(expected = "outputs.len() (1) < inputs.len() (2)")]
fn grouped_batch_rejects_short_outputs() {
    Md5Engine::new().hash_many_grouped(&[b"a", b"b"], &mut [[0u8; 16]; 1]);
}

#[test]
fn incremental_batches_preserve_counts_tails_and_snapshots() {
    run_with_large_stack(|| {
        use md5::Digest;
        let engine = Md5Engine::new();
        for n in [0, 1, 7, 8, 9, 15, 16, 17, 24, 32, 33, 63, 64, 65, 129] {
            let mut states = vec![Md5State::new(); n];
            let mut reference = vec![md5::Md5::new(); n];
            let mut counts = vec![0; n];
            let mut out = vec![[0xa5; 16]; n + 2];
            // Distinct chaining words and counts, including a buffered first lane.
            for (i, state) in states.iter_mut().enumerate() {
                let prefix = vec![i as u8; 64 * (i % 5) + usize::from(i == 0)];
                state.update(&prefix);
                reference[i].update(&prefix);
                counts[i] = prefix.len() as u64;
            }
            for (round, len) in [1024, 55, 1, 7, 1, 4096, 0, 128, 191, 64]
                .into_iter()
                .enumerate()
            {
                let storage: Vec<Vec<u8>> = (0..n)
                    .map(|i| {
                        let extra = if round == 7 { i % 64 } else { 0 };
                        (0..1 + len + extra)
                            .map(|j| (i * 17 + j * 31 + round) as u8)
                            .collect()
                    })
                    .collect();
                let inputs: Vec<_> = storage.iter().map(|s| &s[1..]).collect();
                engine.update_many(&mut states, &inputs);
                for i in 0..n {
                    reference[i].update(inputs[i]);
                    counts[i] += inputs[i].len() as u64;
                }
                for _ in 0..2 {
                    engine.finalize_many(&states, &mut out);
                    for i in 0..n {
                        assert_eq!(states[i].bytes_hashed(), counts[i]);
                        assert_eq!(out[i], states[i].finalize());
                        assert_eq!(
                            out[i].as_slice(),
                            reference[i].clone().finalize().as_slice(),
                            "n={n} lane={i} round={round}"
                        );
                    }
                    assert_eq!(&out[n..], &[[0xa5; 16]; 2]);
                }
            }
        }
    });
}

#[test]
fn mixed_short_batches_encode_each_length() {
    run_with_large_stack(|| {
        use md5::Digest;
        let storage: Vec<Vec<u8>> = (0..150)
            .map(|i| {
                let len = match i {
                    34 => 0,
                    68 => 56,
                    101 => 64,
                    _ => 1 + (i * 17) % 55,
                };
                vec![i as u8; len]
            })
            .collect();
        let inputs: Vec<_> = storage.iter().map(Vec::as_slice).collect();
        let mut out = vec![[0xa5; 16]; inputs.len() + 1];
        let verify = |out: &[[u8; 16]]| {
            for (message, hash) in inputs.iter().zip(out) {
                assert_eq!(hash.as_slice(), md5::Md5::digest(message).as_slice());
            }
            assert_eq!(out[inputs.len()], [0xa5; 16]);
        };
        let engine = Md5Engine::new();
        engine.hash_many(&inputs, &mut out);
        verify(&out);
        #[cfg(feature = "std")]
        {
            out.fill([0xa5; 16]);
            engine.hash_many_grouped(&inputs, &mut out);
            verify(&out);
        }
    });
}

#[test]
fn incremental_shape_errors_leave_caller_storage_unchanged() {
    use std::panic::{AssertUnwindSafe, catch_unwind};

    let engine = Md5Engine::new();
    let mut states = [Md5State::new(); 9];
    let inputs = [[1_u8; 64]; 8];
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            engine.update_many(&mut states, &inputs.each_ref().map(|b| b.as_slice()));
        }))
        .is_err()
    );
    assert!(states.iter().all(Md5State::is_empty));

    let mut out = [[0xa5; 16]; 8];
    assert!(
        catch_unwind(AssertUnwindSafe(|| {
            engine.finalize_many(&states, &mut out);
        }))
        .is_err()
    );
    assert_eq!(out, [[0xa5; 16]; 8]);
}
