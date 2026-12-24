# Changelog

## 0.3.0 — 2026-12-24

### Performance

- [PR #1](https://github.com/houseme/md5-simd/pull/1) extends
  `Md5Engine::update_many` to batch live uploads with unequal chunk sizes,
  partial blocks and stalls. A window can use SIMD once four streams have
  complete blocks. Regular chunks retain a direct path. No API changes or
  heap allocations are required. Thanks to @reatang for the contribution.

- Batch incremental updates and non-consuming snapshots across compatible
  streams. Share padding for block-aligned lanes with identical counts.
  Adjacent messages of 1–55 bytes can also use SIMD together. Scalar fallback,
  output order and feature defaults are preserved.

- Account for scalar remainders after full SIMD batches when deciding whether
  grouping can help. Repeated over-capacity runs can combine their tails into
  additional SIMD batches. Add scheduling regression and padding-boundary
  benchmark coverage.

- Consolidate adjacent and grouped batches behind one SIMD scheduler and shared
  equal-run executor. Remove repeated sorting-eligibility scans and recursive
  dispatcher entry, retain bounded scratch and scalar tails, and stop the
  allocation-free preflight as soon as regrouping could help. Compared with the
  preceding implementation, stable aarch64 scattered workloads measured about
  3-4% faster; stable guard workloads stayed within the 3% regression limit.
  Retain inconclusive measurements separately from performance claims.

- Reduce grouped hashing from three full-batch heap allocations to one index
  allocation with bounded stack scratch, reusing the existing SIMD crossover
  policy. Skip sorting when SIMD is unavailable, messages are all too short, or
  adjacent runs already cover the useful batches. Allow scattered messages to
  benefit even when an adjacent SIMD run already exists.
- Add grouped scheduling benchmarks that observe every output. Same-host
  aarch64 ABBA measured 1.734x for the adjacent/scattered workload and 1.099x for
  short scalar messages; other accepted workloads remained near parity. Large
  object and force-portable timing remained unstable and support no speedup
  claim. Retain all rounds and failed gates in the curated performance evidence.
- Align architecture notes with the existing two-or-more-group NEON schedule;
  compression kernels, public APIs, and default features are unchanged.

### Changed

- Remove the unused native tail buffer from the Digest adapter. On the validated
  aarch64 host, `Md5Core` shrinks from 96 to 24 bytes and `DigestMd5` from 160 to
  88 bytes while retaining shared compression, framing, and clone/reset behavior.

### Fixed

- Retain native state clearing after the last use of a hasher with volatile
  writes, including the optional `zeroize` drop path. Cover the full stale
  buffer, independent clones, and reset/reuse without expanding the documented
  best-effort clearing guarantee.

### Validation

- Add the `streaming_uploads` example, seven differential tests against
  RustCrypto and incremental Criterion benchmarks that observe every lane.
  The [post-merge Spot comparison](docs/performance.md#live-upload-scheduling)
  measured 6.56× on x86_64 and 2.25× on aarch64 for 16 uneven streams with
  chunks up to 4 KiB, relative to the pre-merge `7860a01` implementation.

- Add a native benchmark and [x86_64 and aarch64 results](docs/performance.md)
  for 22 workloads per architecture. Compared with `abb6e84`, 16 independent
  streams receiving four 4 KiB chunks each measured 9.29× on x86_64 and
  2.85× on aarch64. Single-stream throughput stayed near baseline.

- Make Digest benchmarks conditional on the `digest` feature and compile the
  std-only, std/portable, and std/optimized benchmark profiles in CI.

- Reject missing, malformed, nonpositive, nonfinite, or overflowing ABBA
  estimates, clear stale acceptance markers on revalidation, and exercise
  measurement guard failures in CI.

## 0.2.0 — 2026-09-20

### Performance follow-up

- Added the optimized little-endian AArch64 scalar backend while retaining
  shared framing, portable fallbacks, and third-party attribution.
- Added `Md5Engine::hash_many_grouped` for object schedulers that need to group
  non-adjacent equal-length messages while restoring caller output order.
- Added AArch64 NEON multi-group shared-K scheduling and static 64-step expansion
  to remove repeated constant broadcasts and runtime step control flow.
- Unified `Md5State` and `DigestMd5` complete-block updates with the optimized
  bulk paths while preserving portable fallbacks.
- Added mixed-length, tail-batch, grouped-scheduler, and Digest streaming
  benchmarks with same-host ABBA evidence.
- Current Apple Silicon evidence shows about 3.10× for eight independent 1 MiB
  messages and 4.22× for sixteen; single-message AArch64 remains near
  RustCrypto `md-5` parity and is not advertised as a large speedup.
- Specialized the multi-group kernel for 2/3/4 groups without inlining the full
  compressor into the caller; fresh 16×1 MiB ABBA reached 4.22×.

### Validation and release tooling

- Bound debug SIMD compression stack usage by reusing one round's stack frame;
  retain release-mode inlining. Add a 1 MiB thread-stack regression check for
  batch sizes and padding boundaries, including the Windows README example path.
- Added immutable before/after executable comparisons to the ABBA runner.
- Added independent RustCrypto checks for 1 MiB unaligned inputs, final padding
  boundaries, and the streaming APIs. Single-message instruction-scheduling
  experiments did not meet the promotion threshold; the production kernel was
  retained.
- Included the curated performance evidence referenced by the documentation in
  version control so clean-checkout release packages retain those records.
- Moved wide-SIMD integration tests to explicit 8 MiB test stacks so debug
  x86_64 validation no longer fails from the test runner's default stack size.

## 0.1.0 — 2026-09-20

Initial release candidate.

### APIs

- One-shot MD5 and streaming `Md5` with independent clones, snapshots, and reset.
- RustCrypto Digest 0.11 adapter through `DigestMd5`.
- Ordered batch hashing and incremental per-message state APIs.
- Reader and `std::io::Write` support, allocating hex helpers, and fixed-buffer hex.
- `no_std` support with `alloc` for allocating helpers.

### Backends

- x86_64 scalar assembly, portable scalar, and textbook reference compressors.
- Runtime-selected AVX2/AVX-512 batches and little-endian aarch64 NEON batches.
- Shared constants, padding, and SIMD framing, with conservative scalar fallback.

### Correctness and packaging

- Full-slice hexadecimal encoding, interrupted-read retries, and complete-block
  validation for raw compression.
- Differential coverage of padding, streaming, snapshots, batch boundaries,
  unaligned input, Digest reset, and byte-count wrapping.
- Runnable README examples, documented feature behavior, and package file allowlist.
- Retained third-party attribution and reproducible development lockfile.
