//! Deterministic 500+ input fuzz-smoke suite for `.dds`, `.ktx`, `.ktx2` containers and
//! BC1–BC7 / BC6H decoders, plus integration coverage for Phase 2 features (uncompressed pixel
//! formats, 3D unit-normal `BC5` encoding, alpha-test coverage mipmaps, and `ColorSpace` I/O).

#![forbid(unsafe_code)]
#![allow(clippy::too_many_lines)]

use rustbcx::dds;
use rustbcx::image::{HdrImage, Image, MipFilter, MipOptions};
use rustbcx::ktx::{self, Supercompression};
use rustbcx::rdo_bc_encoder::{BlockFormat, RdoBcParams};
use rustbcx::rgbcx::{self, Bc1ApproxMode};
use rustbcx::texture::{self, Texture, TextureFormat};
use rustbcx::{bc2, bc6h, bc7decomp};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn fill(&mut self, buf: &mut [u8]) {
        for chunk in buf.chunks_mut(8) {
            let bytes = self.next_u64().to_le_bytes();
            chunk.copy_from_slice(&bytes[..chunk.len()]);
        }
    }
}

fn exercise_fuzz_input(data: &[u8]) {
    const BUDGET: usize = 512 * 1024;
    if let Ok(tex) = Texture::from_file_bytes_with_limit(data, BUDGET) {
        assert!(tex.is_valid());
        let _ = tex.decode_mip(0);
        let _ = tex.decode_hdr_mip(0);
    }
    let _ = dds::read_with_limit(data, BUDGET);
    let _ = ktx::read_ktx1_with_limit(data, BUDGET);
    let _ = ktx::read_ktx2_with_limit(data, BUDGET);

    if let Ok(b8) = <[u8; 8]>::try_from(data.get(..8).unwrap_or(&[])) {
        let mut rgba = [[0u8; 4]; 16];
        let _ = rgbcx::unpack_bc1(&b8, &mut rgba, true, Bc1ApproxMode::Ideal);
        let _ = rgbcx::unpack_bc1(&b8, &mut rgba, false, Bc1ApproxMode::NVidia);
        let mut ch = [0u8; 16];
        rgbcx::unpack_bc4(&b8, &mut ch, 1);
        let mut ch_s = [0i8; 16];
        rgbcx::unpack_bc4s(&b8, &mut ch_s, 1);
    }

    if let Ok(b16) = <[u8; 16]>::try_from(data.get(..16).unwrap_or(&[])) {
        let mut rgba = [[0u8; 4]; 16];
        bc2::unpack_bc2(&b16, &mut rgba, Bc1ApproxMode::Ideal);
        let _ = rgbcx::unpack_bc3(&b16, &mut rgba, Bc1ApproxMode::Amd);
        let mut rg = [0u8; 32];
        rgbcx::unpack_bc5(&b16, &mut rg, 0, 1, 2);
        let mut rg_s = [0i8; 32];
        rgbcx::unpack_bc5s(&b16, &mut rg_s, 0, 1, 2);
        let _ = bc6h::unpack_bc6h_half(&b16, false);
        let _ = bc6h::unpack_bc6h_half(&b16, true);
        let _ = bc7decomp::unpack_bc7(&b16, &mut rgba);
    }
}

#[test]
fn deterministic_fuzz_smoke_600_inputs() {
    let mut rng = SplitMix64(0x2026_BC57_A1FA_510D);
    let mut seeds: Vec<Vec<u8>> = Vec::new();

    // Build seed corpus across compressed and uncompressed DDS, KTX1, and KTX2 containers.
    let formats = [
        TextureFormat::Bc1,
        TextureFormat::Bc2,
        TextureFormat::Bc3,
        TextureFormat::Bc4,
        TextureFormat::Bc4Signed,
        TextureFormat::Bc5,
        TextureFormat::Bc5Signed,
        TextureFormat::Bc6hUnsigned,
        TextureFormat::Bc6hSigned,
        TextureFormat::Bc7,
        TextureFormat::Rgba8,
        TextureFormat::Srgba8,
        TextureFormat::Bgra8,
        TextureFormat::Rgba16F,
        TextureFormat::R8,
        TextureFormat::Rg8,
    ];
    for fmt in formats {
        let mut tex = Texture::new(fmt, 5, 3, Vec::new());
        let size = tex.level_bytes(0);
        let mut payload = vec![0u8; size];
        rng.fill(&mut payload);
        tex.levels.push(payload);
        seeds.push(dds::write(&tex, false).unwrap());
        seeds.push(dds::write(&tex, true).unwrap());
        seeds.push(ktx::write_ktx1(&tex).unwrap());
        seeds.push(ktx::write_ktx2(&tex).unwrap());
    }
    seeds.push(
        ktx::write_ktx2_with(
            &dds::read(&seeds[0]).unwrap(),
            Supercompression::Zlib(rustbcx::miniz::Level::FASTEST),
        )
        .unwrap(),
    );
    seeds.push(
        ktx::write_ktx2_with(
            &dds::read(&seeds[40]).unwrap(),
            Supercompression::Zstd(rustbcx::zstd::Level::new(1).unwrap()),
        )
        .unwrap(),
    );

    let mut total_inputs = 0usize;

    // 1. Valid seed corpus round-trips cleanly.
    for seed in &seeds {
        exercise_fuzz_input(seed);
        total_inputs += 1;
    }

    // 2. Prefix truncations and single/multi-byte header/payload mutations (450 inputs).
    for i in 0..450usize {
        let base = &seeds[i % seeds.len()];
        let mut mutated = base.clone();
        match i % 3 {
            0 => {
                let cut = (rng.next_u64() as usize) % (mutated.len() + 1);
                mutated.truncate(cut);
            }
            1 => {
                let flips = 1 + ((rng.next_u64() as usize) % 6);
                for _ in 0..flips {
                    if !mutated.is_empty() {
                        let idx = (rng.next_u64() as usize) % mutated.len();
                        mutated[idx] ^= (rng.next_u64() as u8).max(1);
                    }
                }
            }
            _ => {
                // Splice header fields with extreme u32 values (0, u32::MAX, 65537).
                if mutated.len() >= 64 {
                    let word_idx = ((rng.next_u64() as usize) % 15) * 4;
                    let val = match (rng.next_u64() as usize) % 4 {
                        0 => 0u32,
                        1 => u32::MAX,
                        2 => 65_537,
                        _ => rng.next_u64() as u32,
                    };
                    mutated[word_idx..word_idx + 4].copy_from_slice(&val.to_le_bytes());
                }
            }
        }
        exercise_fuzz_input(&mutated);
        total_inputs += 1;
    }

    // 3. Pure pseudo-random byte buffers covering arbitrary block bit patterns (120 inputs).
    for _ in 0..120 {
        let len = (rng.next_u64() as usize) % 256;
        let mut buf = vec![0u8; len];
        rng.fill(&mut buf);
        exercise_fuzz_input(&buf);
        total_inputs += 1;
    }

    assert!(total_inputs >= 600, "ran {total_inputs} fuzz-smoke inputs");
}

#[test]
fn uncompressed_textures_roundtrip_and_decode() {
    let mut img = Image::new(7, 5);
    for (i, px) in img.pixels.iter_mut().enumerate() {
        *px = [
            (i * 19) as u8,
            (250usize.wrapping_sub(i * 5)) as u8,
            (i * 37) as u8,
            (180 + (i % 75)) as u8,
        ];
    }

    for srgb in [false, true] {
        let tex = Texture::from_image_uncompressed(&img, srgb, true, MipFilter::SrgbLinear);
        assert_eq!(
            tex.format,
            if srgb {
                TextureFormat::Srgba8
            } else {
                TextureFormat::Rgba8
            }
        );
        assert!(!tex.format.is_compressed());
        assert_eq!(tex.format.bytes_per_pixel(), Some(4));
        assert!(tex.is_valid());
        assert_eq!(tex.decode_mip(0).as_ref(), Some(&img));

        for bytes in [
            dds::write(&tex, false).unwrap(),
            dds::write(&tex, true).unwrap(),
            ktx::write_ktx1(&tex).unwrap(),
            ktx::write_ktx2(&tex).unwrap(),
        ] {
            let back = Texture::from_file_bytes(&bytes).unwrap();
            assert_eq!(back, tex);
            assert_eq!(back.decode_mip(0).as_ref(), Some(&img));
        }
    }

    // BGRA8 via from_uncompressed: swaps R and B when decoded to Image.
    let bgra_bytes: Vec<u8> = img
        .pixels
        .iter()
        .flat_map(|&[r, g, b, a]| [b, g, r, a])
        .collect();
    let bgra_tex = Texture::from_uncompressed(TextureFormat::Bgra8, 7, 5, bgra_bytes).unwrap();
    assert_eq!(bgra_tex.decode_mip(0).as_ref(), Some(&img));
    assert_eq!(
        dds::read(&dds::write(&bgra_tex, false).unwrap()).unwrap(),
        bgra_tex
    );
    assert_eq!(
        ktx::read_ktx1(&ktx::write_ktx1(&bgra_tex).unwrap()).unwrap(),
        bgra_tex
    );
    assert_eq!(
        ktx::read_ktx2(&ktx::write_ktx2(&bgra_tex).unwrap()).unwrap(),
        bgra_tex
    );

    // HDR Rgba16F round-trips losslessly through DDS, KTX1, and KTX2.
    let floats: Vec<f32> = (0..5 * 3 * 3).map(|i| (i as f32 - 10.0) * 0.25).collect();
    let hdr = HdrImage::from_rgb_f32_signed(5, 3, &floats).unwrap();
    let hdr_tex = Texture::from_hdr_uncompressed(&hdr, true);
    assert_eq!(hdr_tex.format, TextureFormat::Rgba16F);
    assert_eq!(hdr_tex.format.bytes_per_pixel(), Some(8));
    assert_eq!(hdr_tex.decode_hdr_mip(0).as_ref(), Some(&hdr));
    assert!(hdr_tex.decode_mip(0).is_none());
    for bytes in [
        dds::write(&hdr_tex, false).unwrap(),
        ktx::write_ktx1(&hdr_tex).unwrap(),
        ktx::write_ktx2(&hdr_tex).unwrap(),
    ] {
        let back = Texture::from_file_bytes(&bytes).unwrap();
        assert_eq!(back, hdr_tex);
        assert_eq!(back.decode_hdr_mip(0).as_ref(), Some(&hdr));
    }
}

#[test]
fn bc5_normal_reduces_3d_chordal_error_and_matches_across_threads() {
    let mut img = Image::new(32, 32);
    for y in 0..32u32 {
        for x in 0..32u32 {
            // Grazing tangent-space normals where nz = sqrt(1 - nx^2 - ny^2) is sensitive.
            let angle = (x as f32 * 0.37) + (y as f32 * 0.23);
            let radius = 0.72 + 0.24 * ((x + y) as f32 / 62.0);
            let nx = radius * angle.cos();
            let ny = radius * angle.sin();
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            let to_u8 = |v: f32| ((v * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            img.pixels[(x + y * 32) as usize] = [to_u8(nx), to_u8(ny), to_u8(nz), 255];
        }
    }

    let chordal_err_block = |blk: &[u8; 16], src: &[[u8; 4]; 16]| -> f32 {
        let mut dec = [0u8; 32];
        rgbcx::unpack_bc5(blk, &mut dec, 0, 1, 2);
        let mut sum = 0.0f32;
        for i in 0..16 {
            let tx = f32::from(src[i][0]) * (2.0 / 255.0) - 1.0;
            let ty = f32::from(src[i][1]) * (2.0 / 255.0) - 1.0;
            let tz = (1.0 - tx * tx - ty * ty).max(0.0).sqrt();
            let nx = f32::from(dec[i * 2]) * (2.0 / 255.0) - 1.0;
            let ny = f32::from(dec[i * 2 + 1]) * (2.0 / 255.0) - 1.0;
            let nz = (1.0 - nx * nx - ny * ny).max(0.0).sqrt();
            sum += (nx - tx).powi(2) + (ny - ty).powi(2) + (nz - tz).powi(2);
        }
        sum
    };

    let mut plain_err = 0.0f32;
    let mut hq_err = 0.0f32;
    let mut normal_err = 0.0f32;
    let mut rg_tiles = Vec::new();
    for by in 0..8 {
        for bx in 0..8 {
            let tile = img.get_block(bx, by);
            let mut b_plain = [0u8; 16];
            let mut b_hq = [0u8; 16];
            let mut b_norm = [0u8; 16];
            rgbcx::encode_bc5(&mut b_plain, tile.as_flattened(), 0, 1, 4);
            rgbcx::encode_bc5_hq(
                &mut b_hq,
                tile.as_flattened(),
                0,
                1,
                4,
                rgbcx::BC4_DEFAULT_SEARCH_RAD,
                rgbcx::BC4_USE_ALL_MODES,
            );
            rgbcx::encode_bc5_normal(&mut b_norm, tile.as_flattened(), 0, 1);
            let e_plain = chordal_err_block(&b_plain, &tile);
            let e_hq = chordal_err_block(&b_hq, &tile);
            let e_norm = chordal_err_block(&b_norm, &tile);
            assert!(
                e_norm <= e_hq + 1e-6,
                "block ({bx},{by}): normal {e_norm} > hq {e_hq}"
            );
            plain_err += e_plain;
            hq_err += e_hq;
            normal_err += e_norm;
            rg_tiles.push(tile.map(|px| [px[0], px[1]]));
        }
    }
    assert!(normal_err < plain_err);
    assert!(normal_err < hq_err);

    // Multi-threaded batch matches single-threaded batch bit-for-bit.
    let mut mt_blocks = vec![[0u8; 16]; rg_tiles.len()];
    let mut st_blocks = vec![[0u8; 16]; rg_tiles.len()];
    rgbcx::encode_bc5_normal_blocks(&mut mt_blocks, &rg_tiles).unwrap();
    rgbcx::encode_bc5_normal_blocks_on(1, &mut st_blocks, &rg_tiles).unwrap();
    assert_eq!(mt_blocks, st_blocks);

    // Signed BC5_SNORM normal encoding also matches across threads and compress_normal_map works.
    let signed_tiles: Vec<[[i8; 2]; 16]> = rg_tiles
        .iter()
        .map(|t| t.map(|[x, y]| [(i16::from(x) - 128) as i8, (i16::from(y) - 128) as i8]))
        .collect();
    let mut smt = vec![[0u8; 16]; signed_tiles.len()];
    let mut sst = vec![[0u8; 16]; signed_tiles.len()];
    rgbcx::encode_bc5s_normal_blocks(&mut smt, &signed_tiles).unwrap();
    rgbcx::encode_bc5s_normal_blocks_on(1, &mut sst, &signed_tiles).unwrap();
    assert_eq!(smt, sst);

    let tex_u = texture::compress_normal_map(&img, true, false);
    assert!(tex_u.is_valid() && tex_u.format == TextureFormat::Bc5 && tex_u.levels.len() == 6);
    let tex_s = texture::compress_normal_map(&img, true, true);
    assert!(
        tex_s.is_valid() && tex_s.format == TextureFormat::Bc5Signed && tex_s.levels.len() == 6
    );
}

#[test]
fn alpha_coverage_preservation_and_color_space_helpers() {
    let mut cutout = Image::new(32, 32);
    for (i, px) in cutout.pixels.iter_mut().enumerate() {
        let a = if (i * 7 + i / 32 * 3) % 5 < 2 {
            210
        } else {
            30
        };
        *px = [60, 160, 50, a];
    }
    let cutoff = 0.5f32;
    let base_cov = cutout.alpha_coverage(cutoff);
    assert!(base_cov > 0.25 && base_cov < 0.65);

    let unpreserved = cutout.generate_mips_with_options(MipOptions {
        filter: MipFilter::Box,
        alpha_cutoff: None,
    });
    let preserved = cutout.generate_mips_with_options(MipOptions {
        filter: MipFilter::AlphaWeighted,
        alpha_cutoff: Some(cutoff),
    });
    assert_eq!(preserved.len(), 6);
    // By mip 2 (8x8 = 64 texels), preserved alpha coverage stays within ~2 texels of base_cov,
    // whereas unpreserved box filtering collapses to 0.0!
    assert_eq!(unpreserved[2].alpha_coverage(cutoff), 0.0);
    assert!((preserved[2].alpha_coverage(cutoff) - base_cov).abs() <= 0.05);

    let mut params = RdoBcParams::new();
    params.bc7_uber_level = 0;
    let tex = texture::compress_with_mip_options(
        &cutout,
        BlockFormat::Bc7,
        &params,
        MipOptions {
            filter: MipFilter::AlphaWeighted,
            alpha_cutoff: Some(cutoff),
        },
    )
    .unwrap();
    assert!(tex.is_valid() && tex.levels.len() == 6);

    // ColorSpace helper on PNG bytes.
    let png = cutout.to_png().unwrap();
    let (decoded, cs) = Image::from_bytes_with_color_space(&png).unwrap();
    assert_eq!(decoded, cutout);
    assert_eq!(cs, rustbcx::stb_image::ColorSpace::default());
}
