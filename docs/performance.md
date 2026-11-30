# Performance

[Overview](../README.md) · [Examples](examples.md) · [Guide](guide.md) · [Behaviour](behaviour.md) · [Verification](verification.md) · **Performance** · [Credits](credits.md)

---

- [Benchmarks](#benchmarks)
- [4-wide vectorisation and `nightly-simd`](#4-wide-vectorisation-and-nightly-simd)
- [Comparison with the originals](#comparison-with-the-originals)

## Benchmarks

Throughput for a 512 × 512 image (16,384 blocks) on a two-core x86-64 machine, in thousands
of blocks per second, best of three runs. Reproduce the table on your own hardware with
`cargo run --release --example bench`.

The encoders' lookup tables are built once per process (or at compile time under `#![no_std]`)
and are excluded from these figures.

| Configuration | One thread | Two threads |
|---|---|---|
| BC1, level 5 | 3,160 | 5,000 |
| BC1, level 18 | 60 | 101 |
| BC3, level 10 | 136 | 290 |
| BC4 | 175 | 288 |
| BC5 | 113 | 192 |
| BC7, `bc7enc`, uber 0 | 169 | 310 |
| BC7, `bc7enc`, uber 4 | 72 | 132 |
| BC7, `bc7e`, `ultrafast` | 302 | 551 |
| BC7, `bc7e`, `basic` | 33 | 64 |
| BC7, `bc7e`, `slowest` | 8.2 | 15 |
| BC7, `bc7e` `basic`, with the rate-distortion pass | 9.8 | 20 |
| BC6H, `veryfast` | 1,200 | 1,890 |
| BC6H, `basic` | 80 | 153 |
| BC6H, `veryslow` | 6.5 | 12 |

## 4-wide vectorisation and `nightly-simd`

`src/lanes.rs` provides 4-lane float (`F4`) and 32-bit integer (`I4`) vector types used
across the 16-texel inner loops of `bc7e`, `bc7enc`, `bc6h_enc` and `rgbcx` (including
palette/selector squared-error evaluation, colour-cell PCA dot products, non-fused multiply-add
matching scalar IEEE-754 rounding, and left-to-right ordered float reductions).

On stable Rust (`default`), `F4` and `I4` wrap `[f32; 4]` and `[i32; 4]` arrays structured so
LLVM auto-vectorises each 4-pixel step cleanly into SSE2/NEON/Wasm SIMD128 instructions. With
a nightly compiler, enabling the `nightly-simd` feature switches `F4` and `I4` directly to
`core::simd::{f32x4, i32x4}` with identical method signatures and bit-for-bit identical
output across all golden test suites:

```text
cargo +nightly build --release --features nightly-simd
```

`core::simd` (`portable_simd`) is not yet stable, so `nightly-simd` is opt-in and excluded
from default features and `docs.rs` builds.

## Comparison with the originals

On one thread of the same machine:

- `bc7e` takes about 80% of the time of the strict SSE2 build of `bc7e.ispc`, and about 20%
  longer than its AVX2 fast-math build.

- BC6H takes about 50% longer than the strict SSE2 build of Intel's encoder, which processes
  four blocks at a time.

These figures are indicative only: one machine, synthetic pixels.
