//! Integration tests for Step 2 container hardening, OOM budgets, overflow guards, signed
//! BC4/BC5, HDR BC6H RDO, `MipFilter`, `compress_hdr_thorough`, streaming container I/O, and
//! modular Cargo features.

use std::collections::HashSet;

use rustbcx::bc6h::{self, Bc6hEncSettings};
use rustbcx::bc6h_enc;
use rustbcx::ert::{self, ReduceEntropyParams};
use rustbcx::image::{HdrImage, Image, MipFilter};
use rustbcx::rdo_bc_encoder::{BlockFormat, EncodeError, RdoBcEncoder, RdoBcParams};
use rustbcx::rgbcx::{self, Bc1ApproxMode};
use rustbcx::texture::{
    self, Dimension, HdrRdoParams, Layout, Texture, TextureFormat, UnsupportedBlockFormat,
};

#[test]
fn zero_sized_and_overflowing_images_do_not_panic_or_wrap() {
    let empty = Image::default();
    assert_eq!(empty.half(), Image::default());
    assert_eq!(empty.half_filtered(MipFilter::Box), Image::default());
    assert_eq!(empty.half_filtered(MipFilter::SrgbLinear), Image::default());
    assert_eq!(
        empty.half_filtered(MipFilter::AlphaWeighted),
        Image::default()
    );
    assert_eq!(empty.half_filtered(MipFilter::NormalMap), Image::default());
    assert_eq!(empty.flipped_y(), Image::default());

    let empty_hdr = HdrImage::default();
    assert_eq!(empty_hdr.half(), HdrImage::default());
    assert_eq!(empty_hdr.get_block(0, 0), [[0u16; 3]; 16]);

    let one_hdr = HdrImage::from_rgb_f32(2, 2, &[1.0; 12]).unwrap();
    assert_eq!(
        one_hdr.get_block(u32::MAX, u32::MAX),
        [[bc6h::float_to_half(1.0); 3]; 16]
    );

    // 0x8000_0000 * 0x8000_0000 * 4 == 2^64 == 0 on 64-bit usize; 32768 * 32768 * 4 == 0 on 32-bit.
    assert!(Image::from_rgba8(0x8000_0000, 0x8000_0000, &[]).is_none());
    assert!(Image::from_rgba8(32768, 32768, &[]).is_none());
    assert!(Image::from_pixels(65536, 65536, Vec::new()).is_none());
    assert!(HdrImage::from_rgb_f32(u32::MAX, u32::MAX, &[]).is_none());
    assert!(HdrImage::from_rgb_f32_signed(u32::MAX, u32::MAX, &[]).is_none());
    assert!(Image::try_new(u32::MAX, u32::MAX).is_none());
    assert!(HdrImage::try_new(u32::MAX, u32::MAX).is_none());

    let malformed = Image {
        width: 0x8000_0000,
        height: 0x8000_0000,
        pixels: Vec::new(),
    };
    assert!(texture::compress(&malformed, &RdoBcParams::new(), false).is_none());
    #[cfg(feature = "image-io")]
    {
        assert!(malformed.to_png().is_none());
        assert!(malformed.to_bmp().is_none());
        assert!(malformed.to_jpg(85).is_none());
    }
}

#[test]
#[should_panic(expected = "out of bounds")]
fn image_pixel_rejects_out_of_bounds_x() {
    let img = Image::new(4, 4);
    let _ = img.pixel(4, 0);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn hdr_image_pixel_rejects_out_of_bounds_x() {
    let img = HdrImage::new(4, 4);
    let _ = img.pixel(4, 0);
}

#[test]
fn texture_overflow_guards_reject_wrap_to_zero() {
    // On 64-bit: (u32::MAX.div_ceil(4))^2 * 16 == 2^30 * 2^30 * 16 == 2^64 (wraps to 0 without checked_mul!).
    let wrapping_64 = Texture::new(TextureFormat::Bc7, u32::MAX, u32::MAX, vec![Vec::new()]);
    assert_eq!(wrapping_64.checked_image_bytes(0), None);
    assert_eq!(wrapping_64.checked_level_bytes(0), None);
    assert_eq!(wrapping_64.image_bytes(0), usize::MAX);
    assert_eq!(wrapping_64.level_bytes(0), usize::MAX);
    assert!(!wrapping_64.is_valid());
    assert_eq!(wrapping_64.image(0, 0), None);

    // Huge layer * cube * depth overflow.
    let huge_array = Texture {
        format: TextureFormat::Bc7,
        srgb: false,
        width: 65536,
        height: 65536,
        depth: 0,
        layers: u32::MAX,
        cube: true,
        levels: vec![Vec::new()],
    };
    assert_eq!(huge_array.checked_level_bytes(0), None);
    assert!(!huge_array.is_valid());
    assert_eq!(huge_array.image(0, usize::MAX), None);
}

#[test]
fn rdo_encoder_validates_channels_threads_nan_and_mode_masks() {
    let mut img = Image::new(16, 16);
    for (i, px) in img.pixels.iter_mut().enumerate() {
        *px = [
            (i * 3) as u8,
            (i * 7) as u8,
            (i * 11) as u8,
            255 - (i % 200) as u8,
        ];
    }

    // Bad channels return EncodeError::BadChannel instead of panicking on worker threads.
    for format in [
        BlockFormat::Bc4,
        BlockFormat::Bc4Signed,
        BlockFormat::Bc5,
        BlockFormat::Bc5Signed,
    ] {
        let mut params = RdoBcParams::new();
        params.format = format;
        params.bc45_channel0 = 4;
        let mut enc = RdoBcEncoder::new();
        enc.init(&img, &params);
        assert_eq!(enc.encode(), Err(EncodeError::BadChannel(4)));
    }
    for format in [BlockFormat::Bc5, BlockFormat::Bc5Signed] {
        let mut params = RdoBcParams::new();
        params.format = format;
        params.bc45_channel0 = 0;
        params.bc45_channel1 = 9;
        let mut enc = RdoBcEncoder::new();
        enc.init(&img, &params);
        assert_eq!(enc.encode(), Err(EncodeError::BadChannel(9)));
    }

    // Mismatched Image::pixels length or overflowing dimensions fail cleanly with NoImage.
    let bad_img = Image {
        width: 8,
        height: 8,
        pixels: vec![[0; 4]; 10],
    };
    let mut enc = RdoBcEncoder::new();
    enc.init(&bad_img, &RdoBcParams::new());
    assert_eq!(enc.encode(), Err(EncodeError::NoImage));

    let overflow_dim = Image {
        width: u32::MAX,
        height: 4,
        pixels: Vec::new(),
    };
    enc.init(&overflow_dim, &RdoBcParams::new());
    assert_eq!(enc.encode(), Err(EncodeError::NoImage));

    // NaN rdo_lambda is treated as off, and Debug + into_blocks work.
    let mut nan_params = RdoBcParams::new();
    nan_params.format = BlockFormat::Bc1;
    nan_params.bc1_quality_level = 2;
    nan_params.rdo_lambda = f32::NAN;
    enc.init(&img, &nan_params);
    enc.encode().unwrap();
    assert!(format!("{enc:?}").contains("RdoBcEncoder"));
    assert_eq!(enc.total_modified(), [0, 0]);
    assert_eq!(enc.prerdo_blocks(), enc.blocks());
    assert_eq!(enc.total_texels(), 256);
    assert_eq!(enc.total_blocks_size_in_bytes(), 16 * 8);
    let copied = enc.blocks().to_vec();
    assert_eq!(enc.into_blocks(), copied);

    // rdo_max_threads = u32::MAX on >= 4096 blocks clamps to 256 instead of allocating 64 GiB.
    let mut big = Image::new(256, 256);
    for (i, px) in big.pixels.iter_mut().enumerate() {
        let v = ((i / 4) % 251) as u8;
        *px = [v, v.wrapping_add(13), 80, 255];
    }
    let mut mt_params = RdoBcParams::new();
    mt_params.format = BlockFormat::Bc1;
    mt_params.bc1_quality_level = 1;
    mt_params.rdo_lambda = 1.5;
    mt_params.rdo_max_threads = u32::MAX;
    let mut mt_enc = RdoBcEncoder::new();
    mt_enc.init(&big, &mt_params);
    mt_enc.encode().unwrap();
    assert_eq!(mt_enc.total_blocks(), 4096);
}

#[test]
fn rdo_bc4_mode_mask_and_selected_channel_options_are_honored() {
    let mut img = Image::new(16, 16);
    for (i, px) in img.pixels.iter_mut().enumerate() {
        *px = [
            (i * 3) as u8,
            (i * 7) as u8,
            (i * 11) as u8,
            255 - (i % 200) as u8,
        ];
    }

    // BC4 6/8-color mode mask is strictly preserved through RDO.
    for (mask, expect_mode8) in [
        (rgbcx::BC4_USE_MODE8_FLAG, true),
        (rgbcx::BC4_USE_MODE6_FLAG, false),
    ] {
        let mut bc4_params = RdoBcParams::new();
        bc4_params.format = BlockFormat::Bc4;
        bc4_params.use_hq_bc345 = true;
        bc4_params.bc345_mode_mask = mask;
        bc4_params.rdo_lambda = 8.0;
        let mut bc4_enc = RdoBcEncoder::new();
        bc4_enc.init(&img, &bc4_params);
        bc4_enc.encode().unwrap();
        for block in bc4_enc.blocks().as_chunks::<8>().0 {
            if expect_mode8 {
                assert!(block[0] > block[1], "expected mode 8 block, got {block:?}");
            } else {
                assert!(block[0] <= block[1], "expected mode 6 block, got {block:?}");
            }
        }
    }

    // Opt-in rdo_use_selected_bc45_channels evaluates distortion against the selected channel.
    let mut ch_img = Image::new(32, 32);
    for (i, px) in ch_img.pixels.iter_mut().enumerate() {
        let x = i % 32;
        // Red is constant 0, alpha alternates 20 and 230 every 8 pixels horizontally.
        *px = [0, 0, 0, if (x / 8) % 2 == 0 { 20 } else { 230 }];
    }
    let mut sel_params = RdoBcParams::new();
    sel_params.format = BlockFormat::Bc4;
    sel_params.bc45_channel0 = 3;
    sel_params.rdo_lambda = 2.0;
    sel_params.rdo_use_selected_bc45_channels = true;
    let tex_sel = texture::compress(&ch_img, &sel_params, false).unwrap();
    let unpacked_sel = tex_sel.unpack_level(0, Bc1ApproxMode::Ideal).unwrap();
    assert!((i32::from(unpacked_sel.pixel(0, 0)[0]) - 20).abs() <= 5);
    assert!((i32::from(unpacked_sel.pixel(8, 0)[0]) - 230).abs() <= 5);
}

#[test]
fn ert_validates_dimensions_slices_and_zero_blocks_debug() {
    let params = ReduceEntropyParams {
        debug_output: true,
        ..ReduceEntropyParams::new()
    };
    let mut modified = 0;
    let mut blocks = [0u8; 32];
    let pixels = [[0u8; 4]; 32];

    let mut check = |bw: u32,
                     bh: u32,
                     blk: &mut [u8],
                     px: &[[u8; 4]],
                     p: &ReduceEntropyParams,
                     scales: Option<&[f32]>| {
        ert::reduce_entropy(
            blk,
            2,
            16,
            16,
            bw,
            bh,
            4,
            px,
            p,
            &mut modified,
            |_, _, _| true,
            scales,
        )
    };

    // Zero block dimensions and u32 overflow dimensions return false.
    assert!(!check(0, 4, &mut blocks, &pixels, &params, None));
    assert!(!check(65536, 65536, &mut blocks, &pixels, &params, None));

    // Short blocks, short pixels, short scales, and NaN lambda return false instead of panicking.
    assert!(!check(4, 4, &mut blocks[..31], &pixels, &params, None));
    assert!(!check(4, 4, &mut blocks, &pixels[..31], &params, None));
    assert!(!check(4, 4, &mut blocks, &pixels, &params, Some(&[1.0])));
    let nan_params = ReduceEntropyParams {
        lambda: f32::NAN,
        ..params
    };
    assert!(!check(4, 4, &mut blocks, &pixels, &nan_params, None));

    // Zero blocks with debug_output = true succeeds cleanly without dividing by zero.
    assert!(ert::reduce_entropy(
        &mut [],
        0,
        16,
        16,
        4,
        4,
        4,
        &[],
        &params,
        &mut modified,
        |_, _, _| true,
        Some(&[]),
    ));
}

#[test]
fn mip_filters_handle_polyphase_srgb_alpha_and_normals() {
    // 1. Odd-dimension 5x1 polyphase Box preserves the 5th column (2, 2, 1) and (1, 2, 2).
    let odd = Image::from_pixels(
        5,
        1,
        vec![
            [0, 0, 0, 255],
            [0, 0, 0, 255],
            [0, 0, 0, 255],
            [0, 0, 0, 255],
            [200, 0, 0, 255],
        ],
    )
    .unwrap();
    let box_odd = odd.half_filtered(MipFilter::Box);
    assert_eq!((box_odd.width, box_odd.height), (2, 1));
    assert_eq!(box_odd.pixel(0, 0)[0], 0);
    // (0 * 1 + 0 * 2 + 200 * 2) / 5 = 80.
    assert_eq!(box_odd.pixel(1, 0)[0], 80);

    // 2. SrgbLinear averages black (0) and white (255) to 0.5 linear light (~188 sRGB, not 128).
    let bw = Image::from_pixels(
        2,
        2,
        vec![
            [0, 0, 0, 255],
            [255, 255, 255, 255],
            [0, 0, 0, 255],
            [255, 255, 255, 255],
        ],
    )
    .unwrap();
    let srgb_half = bw.half_filtered(MipFilter::SrgbLinear);
    assert_eq!(srgb_half.pixel(0, 0), [188, 188, 188, 255]);

    // 3. AlphaWeighted prevents zero-alpha texels from bleeding colour into opaque edges.
    let cutout = Image::from_pixels(
        2,
        2,
        vec![
            [250, 10, 20, 255],
            [0, 255, 0, 0],
            [250, 10, 20, 255],
            [0, 255, 0, 0],
        ],
    )
    .unwrap();
    let alpha_half = cutout.half_filtered(MipFilter::AlphaWeighted);
    assert_eq!(alpha_half.pixel(0, 0), [250, 10, 20, 128]);

    // 4. NormalMap averages symmetric tilted normals (+X/+Z and -X/+Z) and renormalizes to +Z (128, 128, 255).
    let n_pos = [218, 128, 218, 255]; // ~(+0.707, 0, +0.707)
    let n_neg = [37, 128, 218, 255]; // ~(-0.707, 0, +0.707)
    let normals = Image::from_pixels(2, 2, vec![n_pos, n_neg, n_pos, n_neg]).unwrap();
    let norm_half = normals.half_filtered(MipFilter::NormalMap);
    let p = norm_half.pixel(0, 0);
    assert!((i32::from(p[0]) - 128).abs() <= 1 && (i32::from(p[1]) - 128).abs() <= 1);
    assert_eq!(p[2], 255);

    // Full mipmap compression with MipFilter (2D and 3D Volume).
    let mut params = RdoBcParams::new();
    params.format = BlockFormat::Bc7;
    params.bc7_uber_level = 0;
    let filtered_tex =
        texture::compress_with_mip_filter(&Image::new(9, 7), &params, MipFilter::SrgbLinear)
            .unwrap();
    assert!(filtered_tex.is_valid());
    assert_eq!(filtered_tex.levels.len(), 4);

    let vol_slices = vec![cutout.clone(), cutout.clone(), cutout];
    let vol_tex = texture::compress_many_with_mip_filter(
        &vol_slices,
        Layout::Volume,
        &params,
        MipFilter::AlphaWeighted,
    )
    .unwrap();
    assert!(vol_tex.is_valid());
    assert_eq!(vol_tex.dimension(), Dimension::Volume);
}

#[test]
fn traits_and_format_conversions_work_across_all_types() {
    let mut dims = HashSet::new();
    dims.extend([
        Dimension::D2,
        Dimension::Array,
        Dimension::Cube,
        Dimension::CubeArray,
        Dimension::Volume,
    ]);
    assert_eq!(dims.len(), 5);

    for block_fmt in [
        BlockFormat::Bc1,
        BlockFormat::Bc2,
        BlockFormat::Bc3,
        BlockFormat::Bc4,
        BlockFormat::Bc4Signed,
        BlockFormat::Bc5,
        BlockFormat::Bc5Signed,
        BlockFormat::Bc7,
    ] {
        let tex_fmt = TextureFormat::from(block_fmt);
        assert_eq!(BlockFormat::try_from(tex_fmt), Ok(block_fmt));
    }
    assert_eq!(
        BlockFormat::try_from(TextureFormat::Bc6hUnsigned),
        Err(UnsupportedBlockFormat(TextureFormat::Bc6hUnsigned))
    );
    assert_eq!(
        BlockFormat::try_from(TextureFormat::Bc6hSigned),
        Err(UnsupportedBlockFormat(TextureFormat::Bc6hSigned))
    );
}

#[test]
fn signed_bc4_and_bc5_encode_unpack_and_round_trip_containers() {
    let bc4_src: Vec<i8> = (0..12 * 8)
        .map(|i| ((i % 12) * 20 + (i / 12) * 3 - 120) as i8)
        .collect();
    let bc4_tex = texture::compress_bc4_signed(12, 8, &bc4_src, true, 0).unwrap();
    assert!(bc4_tex.is_valid());
    assert_eq!(bc4_tex.format, TextureFormat::Bc4Signed);
    let bc4_back = bc4_tex.unpack_level_bc4_signed(0).unwrap();
    for (&a, &b) in bc4_src.iter().zip(&bc4_back) {
        assert!((i32::from(a) - i32::from(b)).abs() <= 6, "{a} vs {b}");
    }

    let bc5_src: Vec<[i8; 2]> = (0..12 * 8)
        .map(|i| [(-120 + i * 2) as i8, (120 - i * 2) as i8])
        .collect();
    let bc5_tex = texture::compress_bc5_signed(12, 8, &bc5_src, true, 0).unwrap();
    assert!(bc5_tex.is_valid());
    assert_eq!(bc5_tex.format, TextureFormat::Bc5Signed);
    let bc5_back = bc5_tex.unpack_level_bc5_signed(0).unwrap();
    for (&[a0, a1], &[b0, b1]) in bc5_src.iter().zip(&bc5_back) {
        assert!((i32::from(a0) - i32::from(b0)).abs() <= 6);
        assert!((i32::from(a1) - i32::from(b1)).abs() <= 6);
    }

    #[cfg(feature = "dds")]
    for tex in [&bc4_tex, &bc5_tex] {
        let legacy = rustbcx::dds::write(tex, false).unwrap();
        let expected_fourcc = if tex.format == TextureFormat::Bc4Signed {
            b"BC4S"
        } else {
            b"BC5S"
        };
        assert_eq!(&legacy[84..88], expected_fourcc);
        assert_eq!(&rustbcx::dds::read(&legacy).unwrap(), tex);

        let dx10 = rustbcx::dds::write(tex, true).unwrap();
        let expected_dxgi = if tex.format == TextureFormat::Bc4Signed {
            81u32
        } else {
            84u32
        };
        assert_eq!(
            u32::from_le_bytes(dx10[128..132].try_into().unwrap()),
            expected_dxgi
        );
        assert_eq!(&rustbcx::dds::read(&dx10).unwrap(), tex);
    }

    #[cfg(feature = "ktx")]
    for tex in [&bc4_tex, &bc5_tex] {
        let ktx1 = rustbcx::ktx::write_ktx1(tex).unwrap();
        let expected_gl = if tex.format == TextureFormat::Bc4Signed {
            0x8DBCu32
        } else {
            0x8DBEu32
        };
        assert_eq!(
            u32::from_le_bytes(ktx1[28..32].try_into().unwrap()),
            expected_gl
        );
        assert_eq!(&rustbcx::ktx::read_ktx1(&ktx1).unwrap(), tex);

        let ktx2 = rustbcx::ktx::write_ktx2(tex).unwrap();
        let expected_vk = if tex.format == TextureFormat::Bc4Signed {
            140u32
        } else {
            142u32
        };
        assert_eq!(
            u32::from_le_bytes(ktx2[12..16].try_into().unwrap()),
            expected_vk
        );
        // Check DFD signed flag (0x40 in top byte of sample word 0) and [i32::MIN, i32::MAX] bounds.
        let dfd_at = u32::from_le_bytes(ktx2[48..52].try_into().unwrap()) as usize;
        let sample_w0 = u32::from_le_bytes(ktx2[dfd_at + 28..dfd_at + 32].try_into().unwrap());
        let sample_lo = u32::from_le_bytes(ktx2[dfd_at + 36..dfd_at + 40].try_into().unwrap());
        let sample_hi = u32::from_le_bytes(ktx2[dfd_at + 40..dfd_at + 44].try_into().unwrap());
        assert_ne!(sample_w0 & (0x40 << 24), 0);
        assert_eq!((sample_lo, sample_hi), (i32::MIN as u32, i32::MAX as u32));
        assert_eq!(&rustbcx::ktx::read_ktx2(&ktx2).unwrap(), tex);
    }
}

#[test]
fn thorough_bc6h_and_hdr_rdo_shrink_supercompressed_textures() {
    // 64x64 HDR texture with repeated tile structure + per-pixel micro-grain so plain blocks
    // are not byte-identical beforehand while RDO finds strong near-matches across blocks.
    let (w, h) = (64u32, 64u32);
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    let mut state = 0x9E37_79B9u32;
    for y in 0..h {
        for x in 0..w {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let grain = ((state >> 24) as f32 - 128.0) * 0.0002;
            let tx = x % 8;
            let ty = y % 8;
            rgb.extend_from_slice(&[
                0.35 + tx as f32 * 0.25 + grain,
                0.5 + ty as f32 * 0.2 - grain,
                1.2 + ((tx + ty) as f32) * 0.1 + grain * 0.5,
            ]);
        }
    }
    let hdr = HdrImage::from_rgb_f32(w, h, &rgb).unwrap();

    // Thorough unsigned BC6H matches DirectXTex bc6h_enc::encode_bc6hu block for block.
    let small = HdrImage::from_rgb_f32(4, 4, &rgb[..48]).unwrap();
    let thorough = texture::compress_hdr_thorough(&small, false, 1).unwrap();
    let mut expected_block = [0u8; 16];
    let block_floats = small.get_block(0, 0).map(|px| {
        [
            bc6h::half_to_float(px[0]),
            bc6h::half_to_float(px[1]),
            bc6h::half_to_float(px[2]),
            1.0,
        ]
    });
    bc6h_enc::encode_bc6hu(&mut expected_block, &block_floats);
    assert_eq!(&thorough.levels[0][..], &expected_block[..]);

    // HDR RDO reduces compressed size substantially while preserving image fidelity.
    let plain = texture::compress_hdr(&hdr, &Bc6hEncSettings::fast(), true, 0).unwrap();
    let rdo_tex = texture::compress_hdr_rdo(
        &hdr,
        &Bc6hEncSettings::fast(),
        &HdrRdoParams::new(2.5),
        true,
        0,
    )
    .unwrap();
    assert!(rdo_tex.is_valid());
    assert_ne!(plain.levels[0], rdo_tex.levels[0]);

    // Determinism across thread counts.
    let rdo_st = texture::compress_hdr_rdo(
        &hdr,
        &Bc6hEncSettings::fast(),
        &HdrRdoParams::new(2.5),
        true,
        1,
    )
    .unwrap();
    assert_eq!(rdo_tex, rdo_st);

    // Decoded HDR values remain close to source.
    let unpacked = rdo_tex.unpack_level_hdr(0).unwrap().to_rgb_f32();
    for (&src, &got) in rgb.iter().zip(&unpacked) {
        assert!((src - got).abs() <= 0.15 + src * 0.12, "{src} vs {got}");
    }

    #[cfg(all(feature = "ktx", feature = "zstd"))]
    {
        use rustbcx::ktx::{self, Supercompression};
        assert_eq!(Supercompression::default(), Supercompression::None);
        let zstd_lvl = rustbcx::zstd::Level::DEFAULT;
        let plain_ktx2 = ktx::write_ktx2_with(&plain, Supercompression::Zstd(zstd_lvl)).unwrap();
        let rdo_ktx2 = ktx::write_ktx2_with(&rdo_tex, Supercompression::Zstd(zstd_lvl)).unwrap();
        assert!(
            rdo_ktx2.len() * 100 < plain_ktx2.len() * 80,
            "expected >=20% shrink: plain={} rdo={}",
            plain_ktx2.len(),
            rdo_ktx2.len()
        );
        assert_eq!(ktx::read_ktx2(&rdo_ktx2).unwrap(), rdo_tex);
    }
}

#[cfg(all(feature = "dds", feature = "ktx"))]
#[test]
fn container_spec_invariants_and_oom_budgets_are_enforced() {
    use rustbcx::texture::{MAX_TEXTURE_BYTES, TextureError};
    use rustbcx::{dds, ktx};

    let mut params = RdoBcParams::new();
    params.format = BlockFormat::Bc1;
    params.bc1_quality_level = 2;
    let tex = texture::compress(&Image::new(8, 8), &params, true).unwrap();

    // 1. read_with_limit rejects when budget is below total unpacked bytes (32 + 8 + 8 + 8 = 56).
    let dds_bytes = dds::write(&tex, true).unwrap();
    let ktx1_bytes = ktx::write_ktx1(&tex).unwrap();
    let ktx2_bytes = ktx::write_ktx2(&tex).unwrap();
    assert!(matches!(
        texture::read_with_limit(&dds_bytes, 55),
        Err(TextureError::Unsupported(
            "the texture exceeds the byte budget"
        ))
    ));
    assert_eq!(texture::read_with_limit(&dds_bytes, 56).unwrap(), tex);
    assert!(matches!(
        ktx::read_ktx1_with_limit(&ktx1_bytes, 55),
        Err(TextureError::Unsupported(
            "the texture exceeds the byte budget"
        ))
    ));
    assert!(matches!(
        ktx::read_ktx2_with_limit(&ktx2_bytes, 55),
        Err(TextureError::Unsupported(
            "the texture exceeds the byte budget"
        ))
    ));

    // 2. Crafted tiny KTX2 header claiming 65536 x 65536 x 4 layers BC7 (16 GiB > MAX_TEXTURE_BYTES).
    let mut bomb = ktx2_bytes.clone();
    bomb[20..24].copy_from_slice(&65536u32.to_le_bytes()); // width
    bomb[24..28].copy_from_slice(&65536u32.to_le_bytes()); // height
    bomb[32..36].copy_from_slice(&4u32.to_le_bytes()); // layers
    bomb[40..44].copy_from_slice(&1u32.to_le_bytes()); // 1 level
    const {
        assert!(MAX_TEXTURE_BYTES < 16 * 1024 * 1024 * 1024);
    };
    assert_eq!(
        ktx::read_ktx2(&bomb),
        Err(TextureError::Unsupported(
            "the texture exceeds the byte budget"
        ))
    );

    // 3. DDS DX10 arraySize == 0 is rejected.
    let mut zero_array = dds_bytes.clone();
    zero_array[140..144].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        dds::read(&zero_array),
        Err(TextureError::Invalid("an array size of nothing"))
    );

    // 4. KTX1 key_value_bytes % 4 != 0 and out-of-bounds key_value_bytes are rejected.
    let mut unaligned_kv = ktx1_bytes.clone();
    unaligned_kv[60..64].copy_from_slice(&3u32.to_le_bytes());
    assert_eq!(
        ktx::read_ktx1(&unaligned_kv),
        Err(TextureError::Invalid(
            "key-value data is not a multiple of four bytes"
        ))
    );
    let mut huge_kv = ktx1_bytes.clone();
    huge_kv[60..64].copy_from_slice(&0xFFFF_FFFCu32.to_le_bytes());
    assert_eq!(
        ktx::read_ktx1(&huge_kv),
        Err(TextureError::Invalid("the file is cut short"))
    );

    // 5. KTX2 typeSize != 1, offset into header, bad DFD/KVD/SGD, and uncompressed != size when supercompression == 0.
    let mut bad_type_size = ktx2_bytes.clone();
    bad_type_size[16..20].copy_from_slice(&4u32.to_le_bytes());
    assert_eq!(
        ktx::read_ktx2(&bad_type_size),
        Err(TextureError::Invalid(
            "typeSize is not 1 for a block format"
        ))
    );

    let mut level_in_header = ktx2_bytes.clone();
    level_in_header[80..88].copy_from_slice(&16u64.to_le_bytes());
    assert_eq!(
        ktx::read_ktx2(&level_in_header),
        Err(TextureError::Invalid("a level points into the header"))
    );

    let mut bad_kvd = ktx2_bytes.clone();
    bad_kvd[56..60].copy_from_slice(&100u32.to_le_bytes()); // non-zero kvdByteOffset with kvdByteLength == 0
    assert_eq!(
        ktx::read_ktx2(&bad_kvd),
        Err(TextureError::Invalid("a header section is out of bounds"))
    );

    let mut bad_sgd = ktx2_bytes.clone();
    bad_sgd[64..72].copy_from_slice(&100u64.to_le_bytes()); // non-zero sgdByteOffset with sgdByteLength == 0
    assert_eq!(
        ktx::read_ktx2(&bad_sgd),
        Err(TextureError::Invalid("a header section is out of bounds"))
    );

    let mut mismatch_uncompressed = ktx2_bytes.clone();
    mismatch_uncompressed[96..104].copy_from_slice(&999u64.to_le_bytes());
    assert_eq!(
        ktx::read_ktx2(&mismatch_uncompressed),
        Err(TextureError::Invalid(
            "a level is not the size its pixels need"
        ))
    );
}

#[cfg(all(feature = "std", feature = "dds", feature = "ktx"))]
#[test]
fn streaming_container_readers_and_writers_match_byte_for_byte() {
    use rustbcx::{dds, ktx};
    use std::io::Read;

    struct ChunkedReader<'a> {
        data: &'a [u8],
        chunk: usize,
    }
    impl Read for ChunkedReader<'_> {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            let n = buf.len().min(self.chunk).min(self.data.len());
            buf[..n].copy_from_slice(&self.data[..n]);
            self.data = &self.data[n..];
            Ok(n)
        }
    }

    let faces: Vec<Image> = (0..6u8)
        .map(|f| Image::from_pixels(8, 8, vec![[f * 35, 100, 200 - f * 20, 255]; 64]).unwrap())
        .collect();
    let mut params = RdoBcParams::new();
    params.format = BlockFormat::Bc3;
    params.bc1_quality_level = 3;
    let cube = texture::compress_many(&faces, Layout::Cube, &params, true).unwrap();
    let vol = texture::compress_many(&faces[..4], Layout::Volume, &params, true).unwrap();

    for tex in [&cube, &vol] {
        for dx10 in [false, true] {
            let expected = dds::write(tex, dx10).unwrap();
            let mut streamed = Vec::new();
            dds::write_to(tex, dx10, &mut streamed).unwrap();
            assert_eq!(streamed, expected);

            let read_back = dds::read_from(ChunkedReader {
                data: &streamed,
                chunk: 13,
            })
            .unwrap();
            assert_eq!(&read_back, tex);
        }

        let expected_ktx1 = ktx::write_ktx1(tex).unwrap();
        let mut streamed_ktx1 = Vec::new();
        ktx::write_ktx1_to(tex, &mut streamed_ktx1).unwrap();
        assert_eq!(streamed_ktx1, expected_ktx1);

        let expected_ktx2 = ktx::write_ktx2(tex).unwrap();
        let mut streamed_ktx2 = Vec::new();
        ktx::write_ktx2_to(tex, &mut streamed_ktx2).unwrap();
        assert_eq!(streamed_ktx2, expected_ktx2);

        #[cfg(feature = "zstd")]
        {
            let sc = ktx::Supercompression::Zstd(rustbcx::zstd::Level::DEFAULT);
            let expected_sc = ktx::write_ktx2_with(tex, sc).unwrap();
            let mut streamed_sc = Vec::new();
            ktx::write_ktx2_with_to(tex, sc, &mut streamed_sc).unwrap();
            assert_eq!(streamed_sc, expected_sc);
        }
    }

    // Streaming reader enforces byte budget before reading payload from an infinite stream!
    let mut header_bomb = dds::write(&cube, true).unwrap()[..148].to_vec();
    header_bomb[12..16].copy_from_slice(&65536u32.to_le_bytes());
    header_bomb[16..20].copy_from_slice(&65536u32.to_le_bytes());
    let infinite = header_bomb.as_slice().chain(std::io::repeat(0xAA));
    let err = dds::read_from(infinite).unwrap_err();
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
}
