# Guide

[Overview](../README.md) · [Examples](examples.md) · **Guide** · [Behaviour](behaviour.md) · [Verification](verification.md) · [Performance](performance.md) · [Credits](credits.md)

---

- [Module reference](#module-reference)
- [Selecting a BC7 encoder](#selecting-a-bc7-encoder)
- [Normal maps and alpha-cutout mipmaps](#normal-maps-and-alpha-cutout-mipmaps)
- [Rate-distortion optimisation](#rate-distortion-optimisation)
- [Threading](#threading)
- [Suitability](#suitability)

## Module reference

### Ports

Each port is verified byte for byte against its original (see
[Verification](verification.md)).

| Module | Ported from | Purpose |
|---|---|---|
| `rgbcx` | bc7enc_rdo, `rgbcx.cpp` | BC1, BC3, BC4 and BC5 encoding and decoding (plus signed `BC4_SNORM`/`BC5_SNORM` and 3D unit-normal `encode_bc5_normal` / `encode_bc5s_normal`) |
| `bc7decomp` | bc7enc_rdo, `bc7decomp.cpp` | BC7 decoding, all modes |
| `bc7enc` | bc7enc_rdo, `bc7enc.cpp` | Compact, fast BC7 encoder: modes 1 and 6 for opaque blocks; modes 5, 6 and 7 for blocks with alpha |
| `bc7e` | Binomial's `bc7e.ispc` | Exhaustive BC7 encoder: all eight modes, seven quality profiles |
| `ert` | bc7enc_rdo, `ert.cpp` | Rate-distortion pass over encoded LDR (`reduce_entropy`) and HDR (`reduce_entropy_hdr`) blocks |
| `rdo_bc_encoder` | bc7enc_rdo, `rdo_bc_encoder.cpp` | Whole-image encoding to BC1, BC2, BC3, BC4, BC5 (unsigned or signed) or BC7 with the rate-distortion pass |
| `bc6h` (decoding) | [bcdec](https://github.com/iOrange/bcdec), `bcdec.h` | BC6H decoding, signed and unsigned, to half or full floats |
| `bc6h` (encoding) | Intel's [ISPC Texture Compressor](https://github.com/GameTechDev/ISPCTextureCompressor), `kernel.ispc` | Unsigned BC6H encoding, five profiles |
| `bc6h_enc` | [bc6h_enc](https://github.com/0xc0de/bc6h_enc), the single-file form of DirectXTex's BC6H encoder | Signed and unsigned BC6H encoding; exhaustive and slow |

### Ports in crates of their own

The image files and the supercompression of `.ktx2` are ports too, each a crate of its own
under its original's licence, verified against its original in its own repository. rustbcx
uses them and gives them again under the names they had in it.

| Module | Crate | Ported from | Purpose |
|---|---|---|---|
| `miniz` | [miniz_nrp](https://github.com/nrp-foundry/miniz_nrp) | Rich Geldreich's [miniz](https://github.com/richgel999/miniz): compressor, decompressor and checksums | zlib and deflate in both directions, for ZLIB-supercompressed `.ktx2` files |
| `zstd` | [zstd_nrp](https://github.com/nrp-foundry/zstd_nrp) | [zstd](https://github.com/facebook/zstd): the compressor, every strategy, and the reference decoder | Zstandard in both directions, for Zstandard-supercompressed `.ktx2` files, at every level, the negative ones to 22 |
| `stb_image` | [stb_image_nrp](https://github.com/nrp-foundry/stb_image_nrp) | Sean Barrett's [stb](https://github.com/nothings/stb), `stb_image.h`: every reader and the zlib decoder | Decodes `.png`, `.bmp`, `.jpg`, `.tga`, `.psd`, `.gif` (every frame), `.pgm`, `.ppm` and Radiance `.hdr`, at 8 or 16 bits per channel or as floats, plus `ColorSpace` metadata |
| `stb_image_write` | [stb_image_write_nrp](https://github.com/nrp-foundry/stb_image_write_nrp) | stb, `stb_image_write.h`: the PNG, BMP and JPEG writers | Encodes 8-bit and 16-bit pixels to `.png`, `.bmp` and `.jpg` |
| `tinyexr` | [tinyexr_nrp](https://github.com/nrp-foundry/tinyexr_nrp) | Syoyo Fujita's [tinyexr](https://github.com/syoyo/tinyexr), `tinyexr.h`: the reader and writer | Reads and writes `.exr` as half, float or integer channels: scanlines or tiles, mip and rip levels, uncompressed or RLE, ZIP, PIZ, PXR24, B44, DWAA, DWAB or tinyexr's ZFP; single-part and multi-part files; reads deep images |

tinyexr_nrp in turn uses [openexr_nrp](https://github.com/nrp-foundry/openexr_nrp), the port
of OpenEXR 3.5's DWAA and DWAB with the libdeflate it comes with
([libdeflate_nrp](https://github.com/nrp-foundry/libdeflate_nrp)), and
[zfp_nrp](https://github.com/nrp-foundry/zfp_nrp), the port of the zfp library's block coder.

### Original code

These modules have no upstream counterpart.

| Module | Purpose |
|---|---|
| `bc2` | BC2 (DXT3), which none of the originals provides. Colour is encoded by `rgbcx` as for BC3; alpha is stored at four bits per pixel. The decoder is verified against bcdec |
| `image` | `Image` (8-bit RGBA) and `HdrImage` (half-float RGB), with mip-level generation (`MipFilter`, `MipOptions`) and alpha-test coverage preservation (`alpha_coverage`, `scale_alpha_to_coverage`, `generate_mips_with_options`). `Image::load` and `Image::load_with_color_space` read every format `stb_image` reads, and `save` writes `.png`, `.bmp` and `.jpg`; `HdrImage::load` reads `.exr` and `.hdr`, and `save` writes `.exr` |
| `texture` | `Texture`: a format (`Bc1`–`Bc7` or uncompressed `Rgba8`, `Srgba8`, `Bgra8`, `Rgba16F`, `R8`, `Rg8`), dimensions and the payloads of every mip level, for a single image, a texture array, a cube map or a volume texture. `compress`, `compress_with_mip_options`, `compress_normal_map`, `from_image_uncompressed`, `from_hdr_uncompressed`, `compress_hdr`, `compress_hdr_thorough` and `compress_hdr_signed` build textures from images; `decode_mip` and `decode_hdr_mip` decode mips back; `load` and `save` handle files within a configurable byte budget (`MAX_TEXTURE_BYTES`, `read_with_limit`) |
| `dds` | `.dds` reading and writing (in memory or streamed via `read_from` / `write_to`), supporting legacy FourCCs, legacy 32-bit `DDPF_RGB` RGBA/BGRA bitmasks with custom row pitch, and DX10 headers for both compressed and uncompressed formats |
| `ktx` | `.ktx` (KTX 1, including 4-byte `GL_UNPACK_ALIGNMENT` row padding) and `.ktx2` (KTX 2, with Khronos DFDs for compressed and uncompressed formats) reading and writing; `.ktx2` levels may be stored raw or supercompressed in parallel with zlib or Zstandard |

## Selecting a BC7 encoder

- **`bc7e`** where quality is the priority. With access to every mode, it handles blocks that
  the two or three modes of `bc7enc` represent poorly. Its profiles are those of the
  original, fastest first: `ultrafast`, `veryfast`, `fast`, `basic`, `slow`, `veryslow`,
  `slowest`. `RdoBcParams` uses it unless `use_bc7e` is disabled, mirroring bc7enc_rdo when
  built with it.

- **`bc7enc`** where output must match bc7enc_rdo built without ISPC, or where a compact
  encoder with few settings is preferred.

The two encoders produce different blocks from the same pixels; each matches its own
original.

## Normal maps and alpha-cutout mipmaps

- **Tangent-space normal maps (`BC5`)**: Standard `encode_bc5` / `encode_bc5_hq` optimises X
  and Y channels independently for 2D scalar MSE. For unit normal maps where the shader
  reconstructs `nz = sqrt(max(0.0, 1.0 - nx^2 - ny^2))`, `rgbcx::encode_bc5_normal` (and
  signed `encode_bc5s_normal`, or whole-texture `texture::compress_normal_map`) refines X/Y
  endpoint pairs and chooses X/Y 3-bit selectors **jointly** to minimise 3D chordal squared
  error `(nx - tx)^2 + (ny - ty)^2 + (nz - tz)^2`, pairing automatically with
  `MipFilter::NormalMap` when generating mipmaps.

- **Alpha-cutout mipmaps (`MipOptions`)**: Box-filtering foliage, fences or grates causes
  high mip levels to fade out or thicken under a fixed shader `alpha_cutoff`. Pass
  `MipOptions { filter: MipFilter::AlphaWeighted, alpha_cutoff: Some(0.5) }` to
  `Image::generate_mips_with_options` or `texture::compress_with_mip_options` to binary-search
  each mip's alpha scale so its alpha-test coverage matches mip 0.

## Rate-distortion optimisation

Encoded textures are usually compressed again for storage or distribution (zip, zstd, LZMA).
The bc7enc_rdo pass revisits the encoded blocks and, where the cost in quality is low,
reuses byte sequences from preceding blocks, which is precisely the redundancy such
compressors exploit.

Set `RdoBcParams::rdo_lambda` above 0 to enable it (or pass `HdrRdoParams` to
`texture::compress_hdr_rdo` for BC6H HDR textures). Values of roughly 0.5 to 2 give a modest
trade-off; higher values yield smaller files and more visible error. Smooth regions, where
changes are most conspicuous, are protected automatically.

One setting affects the output and is easily overlooked. An image of 4,096 blocks or more is
processed in `rdo_max_threads` independent strips (clamped to at most 256 and the block
count), and a strip cannot reference the one before it. The default is 128 on every machine,
so a given image always produces the same texture. (The bc7enc_rdo command line instead
derives this value from the core count.)

## Threading

Whole-image encoding (`texture::compress`, `texture::compress_with_mip_options`,
`texture::compress_normal_map`, `texture::compress_many`, `texture::compress_hdr`,
`RdoBcEncoder`), `.ktx2` mip supercompression (`ktx::write_ktx2_with`), and batch block
encoding (`Bc7e::compress_blocks`, `bc6h::compress_blocks_bc6h`,
`rgbcx::encode_bc5_normal_blocks`) use every available core when the `std` feature is enabled.

To restrict them, set `RdoBcParams::threads`, pass a thread count to `compress_hdr`, or call
the `_on` variants of the batch functions. A value of 1 keeps the work on the calling
thread. The output is identical for any thread count.

Threads come from the standard library and exist only for the duration of the call.

## Suitability

Rust already offers several routes to these formats, including bindings to the C++ and ISPC
encoders themselves, such as [rgbcx-sys](https://crates.io/crates/rgbcx-sys) and
[intel_tex_2](https://crates.io/crates/intel_tex_2). If building C++ or ISPC as part of your
project is acceptable and per-core throughput is the priority, one of those may serve you
better: the ISPC encoders process several blocks at once with wide SIMD, whereas rustbcx
processes one block at a time on each core (using 4-pixel-wide intra-block vectorisation).

rustbcx addresses a narrower requirement:

- You are migrating a C++ project that uses bc7enc_rdo to Rust, and its textures must not
  change.

- You require identical blocks on every machine and from every build, which the customary
  fast-math builds of the ISPC encoders do not guarantee.

- You want a self-contained texture compressor with no `unsafe`, and either pure-Rust image
  and container support by default or a `#![no_std]` (`alloc`) build with zero external crate
  dependencies via `--no-default-features` (optionally adding `dds` and/or `ktx` without `std`).

The crate was written for Noolith, a project whose C++ code compressed its textures with
bc7enc_rdo and whose Rust rewrite had to produce exactly the same blocks.
