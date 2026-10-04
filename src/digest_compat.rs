//! RustCrypto `digest` 0.11 compatibility (feature = `"digest"`).
//!
//! Uses the same compressor and padding as [`crate::Md5`], while the Digest
//! wrapper owns the partial-block buffer.

use core::fmt;

use crate::backend;
use crate::consts::STATE_INIT;
use digest::block_api::{
    AlgorithmName, Block, BlockSizeUser, Buffer, BufferKindUser, Eager, FixedOutputCore,
    OutputSizeUser, Reset, UpdateCore,
};
use digest::typenum::{U16, U64};
use digest::{HashMarker, Output};

/// Core MD5 state for the Digest trait wrapper.
#[derive(Clone)]
pub struct Md5Core {
    state: [u32; 4],
    count: u64,
}

impl Default for Md5Core {
    #[inline]
    fn default() -> Self {
        Self {
            state: STATE_INIT,
            count: 0,
        }
    }
}

impl HashMarker for Md5Core {}

impl BlockSizeUser for Md5Core {
    type BlockSize = U64;
}

impl BufferKindUser for Md5Core {
    type BufferKind = Eager;
}

impl OutputSizeUser for Md5Core {
    type OutputSize = U16;
}

impl UpdateCore for Md5Core {
    #[inline]
    fn update_blocks(&mut self, blocks: &[Block<Self>]) {
        let data = Block::<Self>::slice_as_flattened(blocks);
        backend::compress_blocks(&mut self.state, data);
        self.count = self.count.wrapping_add(data.len() as u64);
    }
}

impl FixedOutputCore for Md5Core {
    #[inline]
    fn finalize_fixed_core(&mut self, buffer: &mut Buffer<Self>, out: &mut Output<Self>) {
        let tail = buffer.get_data();
        let digest = crate::frame::finalize_with(
            self.state,
            self.count.wrapping_add(tail.len() as u64),
            tail,
            backend::compress_block,
        );
        out.copy_from_slice(&digest);
    }
}

impl Reset for Md5Core {
    #[inline]
    fn reset(&mut self) {
        *self = Self::default();
    }
}

impl AlgorithmName for Md5Core {
    fn write_alg_name(f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Md5")
    }
}

impl fmt::Debug for Md5Core {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Md5Core { .. }")
    }
}

digest::buffer_fixed!(
    /// Streaming MD5 hasher compatible with RustCrypto `Digest` (0.11).
    pub struct Md5(Md5Core);
    impl: BaseFixedTraits AlgorithmName Default Clone HashMarker Reset FixedOutputReset;
);

#[cfg(test)]
mod tests {
    use super::Md5;
    use digest::Digest;

    #[test]
    fn clones_can_diverge_with_complete_and_buffered_blocks() {
        let prefix = [0xa5; 65];
        let first_tail = [0x17; 63];
        let second_tail = [0x38; 64];
        let mut first = Md5::new();
        Digest::update(&mut first, prefix);
        let mut second = first.clone();

        Digest::update(&mut first, first_tail);
        Digest::update(&mut second, second_tail);

        assert_eq!(
            first.finalize(),
            ::md5::Md5::new()
                .chain_update(prefix)
                .chain_update(first_tail)
                .finalize()
        );
        assert_eq!(
            second.finalize(),
            ::md5::Md5::new()
                .chain_update(prefix)
                .chain_update(second_tail)
                .finalize()
        );
    }
}
