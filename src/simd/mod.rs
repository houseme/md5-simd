//! Single-stream assembly / aarch64 opt core and multi-message SIMD dispatch.
//!
//! ```text
//! single_stream.rs + single_x86.rs / single_aarch.rs   single-stream opt
//! wide.rs                            fused multi-buffer kernel
//! neon / neon8 / avx2 / avx512       batch ISA adapters
//! platform.rs                        CPUID + equal-length dispatch
//! mod.rs                             one-shot and incremental scheduling
//! ```
//!
//! Single-stream uses `opt` on x86_64 (asm) and little-endian aarch64
//! (fast-md5-adapted kernel); compatible batch runs use fused SIMD
//! groups (see `docs/performance.md`).

use crate::Md5State;
use crate::backend;
use crate::multibuf;
const MAX_GROUPS: usize = 4;

#[cfg(feature = "std")]
mod grouped;
mod platform;
#[cfg(feature = "std")]
pub(crate) use grouped::hash_many_grouped_dispatch;
#[cfg(all(
    feature = "simd",
    target_endian = "little",
    any(target_arch = "aarch64", target_arch = "x86_64"),
    not(feature = "force-portable")
))]
mod wide;

/// Vendored single-stream asm body (feature `opt`, x86_64).
#[cfg(all(
    feature = "opt",
    target_arch = "x86_64",
    not(feature = "force-portable")
))]
mod single_x86;

/// Vendored single-stream aarch64 body (feature `opt`).
#[cfg(all(
    feature = "opt",
    target_arch = "aarch64",
    target_endian = "little",
    not(feature = "force-portable")
))]
mod single_aarch;

/// Vendored single-stream entry (`transform`).
#[cfg(all(
    feature = "opt",
    any(
        target_arch = "x86_64",
        all(target_arch = "aarch64", target_endian = "little")
    ),
    not(feature = "force-portable")
))]
pub mod single_stream;

#[cfg(all(
    feature = "simd",
    target_endian = "little",
    target_arch = "aarch64",
    not(feature = "force-portable")
))]
mod neon;

#[cfg(all(
    feature = "simd",
    target_endian = "little",
    target_arch = "aarch64",
    not(feature = "force-portable")
))]
mod neon8;

#[cfg(all(
    feature = "simd",
    target_endian = "little",
    target_arch = "x86_64",
    not(feature = "force-portable")
))]
mod avx2;

#[cfg(all(
    feature = "simd",
    target_endian = "little",
    target_arch = "x86_64",
    not(feature = "force-portable")
))]
mod avx512;

/// Compile-time max SIMD width for this target (runtime CPUID may be lower).
#[inline]
pub const fn simd_lanes() -> usize {
    platform::COMPILE_MAX
}

/// Best usable batch width on this process (cached CPUID on x86_64).
#[inline]
pub fn runtime_lanes() -> usize {
    platform::lanes()
}

/// Whether SIMD multi-buffer can run on this process.
#[inline]
pub fn simd_active() -> bool {
    platform::lanes() > 1
}

/// Best SIMD kernel label for reports.
#[inline]
pub fn simd_name() -> &'static str {
    platform::name()
}

/// Hash adjacent runs using the configured SIMD selection policy.
pub fn hash_many_dispatch(inputs: &[&[u8]], outputs: &mut [[u8; 16]]) {
    assert!(
        outputs.len() >= inputs.len(),
        "outputs.len() ({}) < inputs.len() ({})",
        outputs.len(),
        inputs.len()
    );

    hash_many_with_lanes(inputs, outputs, platform::lanes());
}

/// Nonempty messages that fit in one padded block can share a batch.
#[inline]
fn run_key(len: usize) -> usize {
    if (1..=55).contains(&len) { 55 } else { len }
}

fn hash_many_with_lanes(inputs: &[&[u8]], outputs: &mut [[u8; 16]], max: usize) {
    if max <= 1 {
        multibuf::hash_many_dispatch(inputs, outputs);
        return;
    }

    let mut i = 0;
    while i < inputs.len() {
        let key = run_key(inputs[i].len());
        let mut run = 1usize;
        while i + run < inputs.len() && run_key(inputs[i + run].len()) == key {
            run += 1;
        }

        hash_equal_run(&inputs[i..i + run], &mut outputs[i..i + run], max);
        i += run;
    }
}

/// Execute a nonempty run with a previously detected SIMD width.
#[inline]
fn hash_equal_run(inputs: &[&[u8]], outputs: &mut [[u8; 16]], max: usize) {
    debug_assert!(!inputs.is_empty());
    debug_assert!(outputs.len() >= inputs.len());
    let len = inputs[0].len();
    let mut done = 0;
    while done < inputs.len() {
        let batch = pick_batch(inputs.len() - done, max, len);
        if batch == 0 {
            // A shorter remainder cannot cross a SIMD threshold either.
            for (input, output) in inputs[done..].iter().zip(&mut outputs[done..]) {
                *output = backend::hash(input);
            }
            break;
        }
        platform::dispatch(Batch::Hash(
            &inputs[done..done + batch],
            &mut outputs[done..done + batch],
        ));
        done += batch;
    }
}

/// Work passed to a single ISA entry after checking the lane count.
enum Batch<'a> {
    Hash(&'a [&'a [u8]], &'a mut [[u8; 16]]),
    Update(&'a mut [Md5State], &'a [&'a [u8]]),
    Finalize(&'a [Md5State], &'a mut [[u8; 16]]),
}

// x86 executes groups sequentially. NEON interleaves up to four groups.
const UPDATE_GROUPS: usize = if cfg!(target_arch = "x86_64") {
    1
} else {
    MAX_GROUPS
};

pub(crate) fn update_many(states: &mut [Md5State], inputs: &[&[u8]]) {
    let lanes = platform::lanes();
    if lanes < 4 || states.len() < 4 {
        for (state, input) in states.iter_mut().zip(inputs) {
            state.update(input);
        }
        return;
    }

    let window = lanes * UPDATE_GROUPS;
    for (states, inputs) in states.chunks_mut(window).zip(inputs.chunks(window)) {
        let blocks = inputs[0].len() / 64;
        if states.len() < 4 || inputs.iter().filter(|s| s.len() >= 64).take(4).count() < 4 {
            for (state, input) in states.iter_mut().zip(inputs) {
                state.update(input);
            }
        } else if blocks != 0
            && states
                .iter()
                .zip(inputs)
                .all(|(state, input)| state.raw.buf_len == 0 && input.len() / 64 == blocks)
        {
            // No packing or indexing scratch on the common lockstep path.
            platform::dispatch(Batch::Update(states, inputs));
        } else {
            update_window(states, inputs);
        }
    }
}

/// Complete partial blocks first, then compact live streams in each round.
/// Every vector round exhausts the full blocks of at least one stream.
fn update_window(states: &mut [Md5State], inputs: &[&[u8]]) {
    const CAPACITY: usize = platform::COMPILE_MAX * UPDATE_GROUPS;
    let mut rest: [&[u8]; CAPACITY] = [&[]; CAPACITY];
    let rest = &mut rest[..states.len()];
    for ((state, &input), slot) in states.iter_mut().zip(inputs).zip(rest.iter_mut()) {
        let buffered = state.raw.buf_len as usize;
        let head = if buffered == 0 {
            0
        } else {
            (64 - buffered).min(input.len())
        };
        if head != 0 {
            state.update(&input[..head]);
        }
        *slot = &input[head..];
    }

    let mut live = [0; CAPACITY];
    let mut packed = [Md5State::new(); CAPACITY];
    let mut blocks: [&[u8]; CAPACITY] = [&[]; CAPACITY];
    loop {
        let mut count = 0;
        let mut common = usize::MAX;
        for (i, input) in rest.iter().enumerate() {
            if input.len() >= 64 {
                live[count] = i;
                count += 1;
                common = common.min(input.len() / 64);
            }
        }
        if count < 4 {
            break;
        }
        let bytes = common * 64;
        for (slot, &i) in live[..count].iter().enumerate() {
            packed[slot] = states[i];
            (blocks[slot], rest[i]) = rest[i].split_at(bytes);
        }
        platform::dispatch(Batch::Update(&mut packed[..count], &blocks[..count]));
        for (slot, &i) in live[..count].iter().enumerate() {
            states[i] = packed[slot];
        }
    }
    for (state, input) in states.iter_mut().zip(rest) {
        if !input.is_empty() {
            state.update(input);
        }
    }
}

pub(crate) fn finalize_many(states: &[Md5State], outputs: &mut [[u8; 16]]) {
    let lanes = platform::lanes();
    let mut i = 0;
    for run in states.chunk_by(|a, b| a.raw.buf_len == b.raw.buf_len) {
        for group in run.chunks(lanes * MAX_GROUPS) {
            let out = &mut outputs[i..i + group.len()];
            if lanes >= 8 && group.len() >= 8 {
                platform::dispatch(Batch::Finalize(group, out));
            } else {
                for (state, output) in group.iter().zip(out) {
                    *output = state.finalize();
                }
            }
            i += group.len();
        }
    }
}

/// Equal-run size handed to one fused SIMD call.
///
/// `0` → sequential `backend::hash` (inherits `opt`).
///
/// Measured crossovers (aarch64 NEON + x86 AVX probe):
/// - Empty messages have a constant digest.
/// - `n = 4..7` and `msg_len < 64`: SIMD loses on aarch64 NEON8
#[inline]
fn pick_batch(left: usize, max: usize, msg_len: usize) -> usize {
    if left < 4 || max < 4 || msg_len == 0 {
        return 0;
    }
    if left < 8 && msg_len < 64 {
        return 0;
    }
    left.min(max * MAX_GROUPS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn runtime_lanes_valid() {
        let l = runtime_lanes();
        assert!(l == 1 || l == 4 || l == 8 || l == 16, "lanes={l}");
        let _ = simd_name();
        let _ = simd_lanes();
        let _ = simd_active();
    }

    #[test]
    fn incremental_counts_wrap_independently() {
        let mut states = [Md5State::new(); 9];
        states[0].raw.count = u64::MAX - 63;
        let mut expected = states;
        let blocks = core::array::from_fn::<_, 9, _>(|i| [i as u8; 64]);
        let inputs = blocks.each_ref().map(|b| b.as_slice());
        update_many(&mut states, &inputs);
        let mut out = [[0; 16]; 9];
        finalize_many(&states, &mut out);
        for i in 0..9 {
            expected[i].update(inputs[i]);
            assert_eq!(states[i].bytes_hashed(), expected[i].bytes_hashed());
            assert_eq!(out[i], expected[i].finalize());
        }
        assert_eq!(states[0].bytes_hashed(), 0);
    }

    #[test]
    fn pick_batch_policy() {
        assert_eq!(pick_batch(3, 8, 1024), 0);
        assert_eq!(pick_batch(8, 8, 0), 0);
        assert_eq!(pick_batch(8, 8, 16), 8);
        assert_eq!(pick_batch(4, 8, 32), 0); // small n × short msg: scalar
        assert_eq!(pick_batch(4, 8, 63), 0);
        assert_eq!(pick_batch(4, 8, 64), 4);
        assert_eq!(pick_batch(8, 8, 32), 8); // larger n may use 32-byte SIMD
        assert_eq!(pick_batch(8, 8, 4096), 8);
        assert_eq!(pick_batch(9, 8, 1024), 9);
        assert_eq!(pick_batch(32, 8, 1024), 32);
        assert_eq!(pick_batch(40, 8, 1024), 32); // 8 * MAX_GROUPS
        #[cfg(all(target_arch = "x86_64", feature = "simd"))]
        {
            assert_eq!(pick_batch(8, 16, 1024), 8);
            assert_eq!(pick_batch(32, 16, 1024), 32);
            assert_eq!(pick_batch(80, 16, 1024), 64); // 16 * MAX_GROUPS
        }
        assert_eq!(pick_batch(8, 1, 1024), 0);
    }

    #[test]
    fn mixed_lengths_match_backend() {
        let storage: Vec<Vec<u8>> = vec![
            Vec::new(),
            vec![1u8; 3],
            vec![2u8; 64],
            vec![3u8; 65],
            vec![4u8; 256],
            vec![5u8; 128],
        ];
        let inputs: Vec<&[u8]> = storage.iter().map(|v| v.as_slice()).collect();
        let mut outputs = vec![[0u8; 16]; inputs.len()];
        hash_many_dispatch(&inputs, &mut outputs);
        for (msg, out) in storage.iter().zip(outputs.iter()) {
            assert_eq!(*out, backend::hash(msg));
        }
    }

    #[test]
    fn simd_hash_many_matches_backend() {
        #[cfg(feature = "std")]
        let handle = std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(simd_hash_many_matches_backend_body)
            .expect("spawn test thread");
        #[cfg(feature = "std")]
        handle.join().expect("test thread");
        #[cfg(not(feature = "std"))]
        simd_hash_many_matches_backend_body();
    }

    fn simd_hash_many_matches_backend_body() {
        for count in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 24, 32] {
            for len in [0usize, 1, 55, 64, 65, 256, 1024] {
                let storage: Vec<Vec<u8>> = (0..count)
                    .map(|lane| {
                        (0..len)
                            .map(|i| (i as u8).wrapping_add((lane as u8).wrapping_mul(17)))
                            .collect()
                    })
                    .collect();
                let inputs: Vec<&[u8]> = storage.iter().map(|v| v.as_slice()).collect();
                let mut outputs = vec![[0u8; 16]; count];
                hash_many_dispatch(&inputs, &mut outputs);
                for (msg, out) in storage.iter().zip(outputs.iter()) {
                    assert_eq!(*out, backend::hash(msg), "count={count} len={len}");
                }
            }
        }
    }

    #[cfg(feature = "opt")]
    #[test]
    fn opt_profile_batch_matches_single_stream() {
        #[cfg(feature = "std")]
        let handle = std::thread::Builder::new()
            .stack_size(8 * 1024 * 1024)
            .spawn(opt_profile_batch_matches_single_stream_body)
            .expect("spawn test thread");
        #[cfg(feature = "std")]
        handle.join().expect("test thread");
        #[cfg(not(feature = "std"))]
        opt_profile_batch_matches_single_stream_body();
    }

    #[cfg(feature = "opt")]
    fn opt_profile_batch_matches_single_stream_body() {
        let count = runtime_lanes().max(4);
        let len = 200usize;
        let storage: Vec<Vec<u8>> = (0..count)
            .map(|l| (0..len).map(|i| (i as u8).wrapping_add(l as u8)).collect())
            .collect();
        let inputs: Vec<&[u8]> = storage.iter().map(|v| v.as_slice()).collect();
        let mut outputs = vec![[0u8; 16]; count];
        hash_many_dispatch(&inputs, &mut outputs);
        for (msg, out) in storage.iter().zip(outputs.iter()) {
            assert_eq!(*out, backend::hash(msg));
        }
    }
}
