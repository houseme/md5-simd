//! Shared multi-buffer MD5 kernel — **one** schedule, **one** fused batch path.
//!
//! ```text
//! Wide trait      ISA vector ops + gather_block (hardware transpose when available)
//! compress_wide   unrolled 64-step (consts::{K,S,MSG,DEST})
//! hash_equal_wide fused batches with compatible block counts
//! ```
//!
//! Fused groups: each block index gathers active groups, then compresses them.
//! aarch64 NEON with 2+ groups interleaves 64-step chains and pipelines the
//! next gather; x86 keeps compress inside `#[target_feature]` (sequential).
//!
//! Compiled only alongside the enabled ISA adapters.

#![allow(clippy::needless_range_loop)]

use super::{Batch, MAX_GROUPS};
use crate::Md5State;
use crate::consts::{DEST, K, MSG, S, STATE_INIT};
use crate::frame::build_final_blocks;

/// Scratch space for the widest adapter on this target.
pub(crate) const MAX_LANES: usize = super::platform::COMPILE_MAX;

/// Architecture-specific u32 vector ops + block gather.
pub(crate) trait Wide {
    const LANES: usize;
    type V: Copy;

    fn splat(x: u32) -> Self::V;
    fn splat_ref(value: &u32) -> Self::V;
    fn add(a: Self::V, b: Self::V) -> Self::V;
    fn xor(a: Self::V, b: Self::V) -> Self::V;
    fn and(a: Self::V, b: Self::V) -> Self::V;
    fn or(a: Self::V, b: Self::V) -> Self::V;
    fn not(a: Self::V) -> Self::V;
    fn rotl(a: Self::V, r: u32) -> Self::V;
    fn from_lanes(words: &[u32; MAX_LANES]) -> Self::V;
    fn to_lanes(v: Self::V, out: &mut [u32]);

    /// Gather one 64-byte block from each of `n` pointers (`1..=LANES`).
    /// Unused lanes reuse the last valid pointer.
    ///
    /// # Safety
    /// The adapter's ISA must be available. `1 <= n <= LANES`, `ptrs.len() >= n`,
    /// and `ptrs[0..n]` each point to at least 64 readable bytes.
    unsafe fn gather_block(ptrs: &[*const u8], n: usize) -> [Self::V; 16];
}

/// One MD5 step; `step` is a literal at each unrolled call site.
///
/// Debug builds reuse one step's stack frame instead of accumulating temporary
/// vectors across all 64 expanded steps. Release builds inline into the ISA
/// entry point so the message index and rotate amount remain constants.
#[cfg_attr(debug_assertions, inline(never))]
#[cfg_attr(not(debug_assertions), inline(always))]
fn wide_step_with_k<W: Wide>(v: &mut [W::V; 4], m: &[W::V; 16], step: usize, kv: W::V) {
    let dest = DEST[step & 3];
    let x = v[(dest + 1) & 3];
    let y = v[(dest + 2) & 3];
    let z = v[(dest + 3) & 3];
    let mix = match step >> 4 {
        0 => W::xor(z, W::and(x, W::xor(y, z))),
        1 => W::xor(y, W::and(z, W::xor(x, y))),
        2 => W::xor(W::xor(x, y), z),
        _ => W::xor(y, W::or(x, W::not(z))),
    };
    let t = W::add(W::add(W::add(v[dest], mix), kv), m[MSG[step]]);
    v[dest] = W::add(x, W::rotl(t, S[step]));
}

#[inline(always)]
fn wide_step<W: Wide>(v: &mut [W::V; 4], m: &[W::V; 16], step: usize) {
    wide_step_with_k::<W>(v, m, step, W::splat_ref(&K[step]));
}

/// 64-step MD5 compression — unrolled so `S[step]` is a literal.
#[inline(always)]
pub(crate) fn compress_wide<W: Wide>(state: &mut [W::V; 4], m: &[W::V; 16]) {
    let mut v = *state;
    macro_rules! st {
        ($i:expr) => {
            wide_step::<W>(&mut v, m, $i)
        };
    }
    st!(0);
    st!(1);
    st!(2);
    st!(3);
    st!(4);
    st!(5);
    st!(6);
    st!(7);
    st!(8);
    st!(9);
    st!(10);
    st!(11);
    st!(12);
    st!(13);
    st!(14);
    st!(15);
    st!(16);
    st!(17);
    st!(18);
    st!(19);
    st!(20);
    st!(21);
    st!(22);
    st!(23);
    st!(24);
    st!(25);
    st!(26);
    st!(27);
    st!(28);
    st!(29);
    st!(30);
    st!(31);
    st!(32);
    st!(33);
    st!(34);
    st!(35);
    st!(36);
    st!(37);
    st!(38);
    st!(39);
    st!(40);
    st!(41);
    st!(42);
    st!(43);
    st!(44);
    st!(45);
    st!(46);
    st!(47);
    st!(48);
    st!(49);
    st!(50);
    st!(51);
    st!(52);
    st!(53);
    st!(54);
    st!(55);
    st!(56);
    st!(57);
    st!(58);
    st!(59);
    st!(60);
    st!(61);
    st!(62);
    st!(63);
    state[0] = W::add(v[0], state[0]);
    state[1] = W::add(v[1], state[1]);
    state[2] = W::add(v[2], state[2]);
    state[3] = W::add(v[3], state[3]);
}

#[inline(always)]
fn iv_state<W: Wide>() -> [W::V; 4] {
    [
        W::splat(STATE_INIT[0]),
        W::splat(STATE_INIT[1]),
        W::splat(STATE_INIT[2]),
        W::splat(STATE_INIT[3]),
    ]
}

#[inline(always)]
fn store_digests<W: Wide>(state: &[W::V; 4], outputs: &mut [[u8; 16]]) {
    let mut words = [[0u32; MAX_LANES]; 4];
    for w in 0..4 {
        W::to_lanes(state[w], &mut words[w][..W::LANES]);
    }
    for lane in 0..outputs.len() {
        let mut out = [0u8; 16];
        for w in 0..4 {
            out[w * 4..w * 4 + 4].copy_from_slice(&words[w][lane].to_le_bytes());
        }
        outputs[lane] = out;
    }
}

/// Gather one 64-byte block index for every active SIMD group.
///
/// Must stay `#[inline(always)]` on x86 so gathers run inside
/// `#[target_feature]` entries. Compression steps remain out of line in debug
/// builds to bound their temporary stack storage.
///
/// # Safety
/// For each group, every active lane pointer at `start` has 64 readable bytes.
#[inline(always)]
unsafe fn gather_groups_at<W: Wide>(
    inputs: &[&[u8]],
    start: usize,
    n: usize,
    lanes: usize,
    ngroups: usize,
) -> [[W::V; 16]; MAX_GROUPS] {
    let mut ms = [[W::splat(0); 16]; MAX_GROUPS];
    for g in 0..ngroups {
        let lo = g * lanes;
        let hi = (lo + lanes).min(n);
        let mut ptrs = [core::ptr::null(); MAX_LANES];
        for (i, lane) in (lo..hi).enumerate() {
            // SAFETY: start identifies a complete 64-byte input block.
            ptrs[i] = unsafe { inputs[lane].as_ptr().add(start) };
        }
        // SAFETY: every active pointer has 64 readable bytes; 1 <= hi-lo <= lanes.
        ms[g] = unsafe { W::gather_block(&ptrs, hi - lo) };
    }
    ms
}

/// Compress multi-group blocks with instruction-level step interleaving.
///
/// Independent 64-step chains are advanced together so rotate/add latency on
/// one group is covered by other groups' vector ops.
#[inline(never)]
fn compress_groups_interleaved<W: Wide, const GROUPS: usize>(
    states: &mut [[W::V; 4]; MAX_GROUPS],
    ms: &[[W::V; 16]; MAX_GROUPS],
) {
    debug_assert!(GROUPS >= 2 && GROUPS <= MAX_GROUPS);
    let mut vs = [[W::splat(0); 4]; MAX_GROUPS];
    vs[..GROUPS].copy_from_slice(&states[..GROUPS]);
    macro_rules! st {
        ($step:literal) => {{
            // One K broadcast serves every independent group in this block.
            let kv = W::splat_ref(&K[$step]);
            for g in 0..GROUPS {
                wide_step_with_k::<W>(&mut vs[g], &ms[g], $step, kv);
            }
        }};
    }
    st!(0);
    st!(1);
    st!(2);
    st!(3);
    st!(4);
    st!(5);
    st!(6);
    st!(7);
    st!(8);
    st!(9);
    st!(10);
    st!(11);
    st!(12);
    st!(13);
    st!(14);
    st!(15);
    st!(16);
    st!(17);
    st!(18);
    st!(19);
    st!(20);
    st!(21);
    st!(22);
    st!(23);
    st!(24);
    st!(25);
    st!(26);
    st!(27);
    st!(28);
    st!(29);
    st!(30);
    st!(31);
    st!(32);
    st!(33);
    st!(34);
    st!(35);
    st!(36);
    st!(37);
    st!(38);
    st!(39);
    st!(40);
    st!(41);
    st!(42);
    st!(43);
    st!(44);
    st!(45);
    st!(46);
    st!(47);
    st!(48);
    st!(49);
    st!(50);
    st!(51);
    st!(52);
    st!(53);
    st!(54);
    st!(55);
    st!(56);
    st!(57);
    st!(58);
    st!(59);
    st!(60);
    st!(61);
    st!(62);
    st!(63);
    for g in 0..GROUPS {
        states[g][0] = W::add(vs[g][0], states[g][0]);
        states[g][1] = W::add(vs[g][1], states[g][1]);
        states[g][2] = W::add(vs[g][2], states[g][2]);
        states[g][3] = W::add(vs[g][3], states[g][3]);
    }
}

/// Whether multi-group full blocks should interleave 64-step chains.
///
/// Measured: NEON8 benefits at `ngroups >= 2`; x86 AVX must keep every
/// compress inside `#[target_feature]` entries, so it stays sequential.
const fn prefer_group_interleave() -> bool {
    cfg!(all(target_arch = "aarch64", target_endian = "little"))
}

/// Keep the full-block loop inside the selected target-feature entry on x86.
#[inline(always)]
fn compress_full<W: Wide>(states: &mut [[W::V; 4]; MAX_GROUPS], inputs: &[&[u8]], nfull: usize) {
    let n = inputs.len();
    let lanes = W::LANES;
    let ngroups = n.div_ceil(lanes);
    debug_assert!(inputs.iter().all(|input| input.len() / 64 == nfull));
    if nfull > 0 {
        if ngroups == 1 {
            // Single-group tight loop.
            for bi in 0..nfull {
                let start = bi * 64;
                let mut ptrs = [core::ptr::null(); MAX_LANES];
                for (i, lane) in (0..n).enumerate() {
                    // SAFETY: start identifies a complete 64-byte input block.
                    ptrs[i] = unsafe { inputs[lane].as_ptr().add(start) };
                }
                // SAFETY: every pointer has 64 readable bytes.
                let m = unsafe { W::gather_block(&ptrs, n) };
                compress_wide::<W>(&mut states[0], &m);
            }
        } else if prefer_group_interleave() && ngroups >= 2 {
            // aarch64 NEON only: share K broadcasts across groups, interleave
            // chains, and pipeline the next block's gather.
            // SAFETY: block 0 is a complete 64-byte block in every lane.
            let mut cur = unsafe { gather_groups_at::<W>(inputs, 0, n, lanes, ngroups) };
            for bi in 0..nfull {
                let next = if bi + 1 < nfull {
                    // SAFETY: start identifies a complete 64-byte input block.
                    Some(unsafe { gather_groups_at::<W>(inputs, (bi + 1) * 64, n, lanes, ngroups) })
                } else {
                    None
                };
                match ngroups {
                    2 => compress_groups_interleaved::<W, 2>(states, &cur),
                    3 => compress_groups_interleaved::<W, 3>(states, &cur),
                    4 => compress_groups_interleaved::<W, 4>(states, &cur),
                    _ => unreachable!("group count exceeds MAX_GROUPS"),
                }
                match next {
                    Some(ms) => cur = ms,
                    None => break,
                }
            }
        } else {
            // Sequential per-group compress on x86.
            for bi in 0..nfull {
                let start = bi * 64;
                // SAFETY: start identifies a complete 64-byte input block.
                let ms = unsafe { gather_groups_at::<W>(inputs, start, n, lanes, ngroups) };
                for g in 0..ngroups {
                    compress_wide::<W>(&mut states[g], &ms[g]);
                }
            }
        }
    }
}

#[inline(always)]
fn load_states<W: Wide>(streams: &[Md5State]) -> [W::V; 4] {
    core::array::from_fn(|w| {
        let mut words = [0; MAX_LANES];
        for (word, stream) in words.iter_mut().zip(streams) {
            *word = stream.raw.state[w];
        }
        W::from_lanes(&words)
    })
}

/// All lanes need the same number of padding blocks, each with its own length.
#[inline(always)]
fn finish_group<'a, W: Wide>(
    state: &mut [W::V; 4],
    outputs: &mut [[u8; 16]],
    tail: impl Fn(usize) -> (u64, &'a [u8]),
) {
    let n = outputs.len();
    let mut pad = [[[0u8; 64]; 2]; MAX_LANES];
    let (count, rem) = tail(0);
    // The adapters repeat the last pointer. One block suffices when every
    // lane starts padding at a block boundary with the same byte count.
    let distinct = if rem.is_empty() && (1..n).all(|i| tail(i).0 == count) {
        1
    } else {
        n
    };
    let used = build_final_blocks(count, rem, &mut pad[0]);
    for i in 1..distinct {
        let (count, rem) = tail(i);
        let blocks = build_final_blocks(count, rem, &mut pad[i]);
        debug_assert_eq!(blocks, used);
    }
    for pi in 0..used {
        let mut ptrs = [core::ptr::null(); MAX_LANES];
        for i in 0..distinct {
            ptrs[i] = pad[i][pi].as_ptr();
        }
        // SAFETY: each of the 1..=LANES pointers addresses a complete local block.
        let m = unsafe { W::gather_block(&ptrs, distinct) };
        compress_wide::<W>(state, &m);
    }
    store_digests::<W>(state, outputs);
}

/// Shared kernel for full messages, unbuffered updates and snapshot finalization.
#[inline(always)]
pub(super) fn hash_equal_wide<W: Wide>(batch: Batch<'_>) {
    let lanes = W::LANES;
    match batch {
        Batch::Hash(inputs, outputs) => {
            let len = inputs[0].len();
            let full = len / 64;
            let mut states = [iv_state::<W>(); MAX_GROUPS];
            compress_full::<W>(&mut states, inputs, full);
            for (g, out) in outputs.chunks_mut(lanes).enumerate() {
                finish_group::<W>(&mut states[g], out, |i| {
                    let input = inputs[g * lanes + i];
                    (input.len() as u64, &input[full * 64..])
                });
            }
        }
        Batch::Update(streams, inputs) => {
            let full = inputs[0].len() / 64;
            let mut states = [iv_state::<W>(); MAX_GROUPS];
            for (g, group) in streams.chunks(lanes).enumerate() {
                states[g] = load_states::<W>(group);
            }
            compress_full::<W>(&mut states, inputs, full);
            for (g, group) in streams.chunks_mut(lanes).enumerate() {
                for w in 0..4 {
                    let mut words = [0; MAX_LANES];
                    W::to_lanes(states[g][w], &mut words[..lanes]);
                    for (stream, word) in group.iter_mut().zip(words) {
                        stream.raw.state[w] = word;
                    }
                }
            }
            let bytes = full * 64;
            for (stream, input) in streams.iter_mut().zip(inputs) {
                stream.raw.count = stream.raw.count.wrapping_add(bytes as u64);
                if input.len() > bytes {
                    stream.update(&input[bytes..]);
                }
            }
        }
        Batch::Finalize(streams, outputs) => {
            for (group, out) in streams.chunks(lanes).zip(outputs.chunks_mut(lanes)) {
                let mut state = load_states::<W>(group);
                finish_group::<W>(&mut state, out, |i| {
                    let raw = &group[i].raw;
                    (raw.count, &raw.buf[..raw.buf_len as usize])
                });
            }
        }
    }
}
