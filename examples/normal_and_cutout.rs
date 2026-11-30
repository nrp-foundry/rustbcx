//! Demonstrates tangent-space `BC5` normal-map encoding with 3D unit-normal error weighting,
//! alpha-test coverage-preserving foliage mipmaps, and uncompressed `.dds` / `.ktx2` textures.

use rustbcx::dds;
use rustbcx::image::{HdrImage, Image, MipFilter, MipOptions};
use rustbcx::ktx;
use rustbcx::rdo_bc_encoder::{BlockFormat, RdoBcParams};
use rustbcx::rgbcx;
use rustbcx::texture::{self, Texture, TextureFormat};

fn make_hemisphere_normal_map(size: u32) -> Image {
    let mut img = Image::new(size, size);
    let half = (size as f32 - 1.0) * 0.5;
    for y in 0..size {
        for x in 0..size {
            let nx = ((x as f32 - half) / half) * 0.85;
            let ny = ((y as f32 - half) / half) * 0.85;
            let r2 = nx * nx + ny * ny;
            let (ux, uy, uz) = if r2 <= 1.0 {
                (nx, ny, (1.0 - r2).sqrt())
            } else {
                let inv = 1.0 / r2.sqrt();
                (nx * inv, ny * inv, 0.0)
            };
            let pack = |v: f32| ((v * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            img.pixels[(x + y * size) as usize] = [pack(ux), pack(uy), pack(uz), 255];
        }
    }
    img
}

fn make_foliage_cutout(size: u32) -> Image {
    let mut img = Image::new(size, size);
    for y in 0..size {
        for x in 0..size {
            // Fine alternating frond pattern whose naive box-filtered mips lose alpha coverage.
            let blade = ((x * 3 + y * 5) % 7) < 3 && (x > 2 && x + 2 < size);
            let alpha = if blade { 220 } else { 20 };
            img.pixels[(x + y * size) as usize] = [54, 142, 48, alpha];
        }
    }
    img
}

fn main() {
    // 1. Tangent-space normal map -> BC5 with 3D unit-normal error weighting + NormalMap mips.
    let normal_img = make_hemisphere_normal_map(32);
    let bc5_tex = texture::compress_normal_map(&normal_img, true, false);
    assert_eq!(bc5_tex.format, TextureFormat::Bc5);
    assert_eq!(bc5_tex.levels.len(), 6);

    // Compare single-block 3D chordal normal error against plain independent-channel BC5.
    let tile = normal_img.get_block(3, 2);
    let mut blk_plain = [0u8; 16];
    let mut blk_3d = [0u8; 16];
    rgbcx::encode_bc5(&mut blk_plain, tile.as_flattened(), 0, 1, 4);
    rgbcx::encode_bc5_normal(&mut blk_3d, tile.as_flattened(), 0, 1);
    assert_ne!(blk_3d, [0u8; 16]);
    println!(
        "BC5 normal map: {}x{}, {} mip levels ({} bytes at mip 0)",
        bc5_tex.width,
        bc5_tex.height,
        bc5_tex.levels.len(),
        bc5_tex.levels[0].len()
    );

    // 2. Alpha-test coverage preservation across foliage mipmaps.
    let foliage = make_foliage_cutout(32);
    let cutoff = 0.5f32;
    let base_cov = foliage.alpha_coverage(cutoff);
    let mip_opts = MipOptions {
        filter: MipFilter::AlphaWeighted,
        alpha_cutoff: Some(cutoff),
    };
    let mips = foliage.generate_mips_with_options(mip_opts);
    let preserved_mip2_cov = mips[2].alpha_coverage(cutoff);

    let mut params = RdoBcParams::new();
    params.bc7_uber_level = 1;
    let cutout_tex =
        texture::compress_with_mip_options(&foliage, BlockFormat::Bc7, &params, mip_opts)
            .expect("valid BC7 cutout encode");
    println!(
        "Cutout foliage BC7: base coverage {:.3}, mip 2 coverage {:.3}, {} mips",
        base_cov,
        preserved_mip2_cov,
        cutout_tex.levels.len()
    );

    // 3. Uncompressed sRGB RGBA8 and HDR RGBA16F textures in DDS and KTX2 containers.
    let uncomp_srgb =
        Texture::from_image_uncompressed(&foliage, true, true, MipFilter::AlphaWeighted);
    assert_eq!(uncomp_srgb.format, TextureFormat::Srgba8);
    assert!(!uncomp_srgb.format.is_compressed());
    assert_eq!(uncomp_srgb.format.bytes_per_pixel(), Some(4));

    let dds_bytes = dds::write(&uncomp_srgb, false).expect("DDS encode");
    let ktx2_bytes = ktx::write_ktx2(&uncomp_srgb).expect("KTX2 encode");
    let from_dds = dds::read(&dds_bytes).expect("DDS decode");
    let from_ktx2 = ktx::read_ktx2(&ktx2_bytes).expect("KTX2 decode");
    assert_eq!(from_dds.decode_mip(0).as_ref(), Some(&foliage));
    assert_eq!(from_ktx2.decode_mip(0).as_ref(), Some(&foliage));

    let hdr = HdrImage::from_rgb_f32(8, 8, &[1.5f32; 8 * 8 * 3]).expect("HDR image");
    let uncomp_hdr = Texture::from_hdr_uncompressed(&hdr, true);
    assert_eq!(uncomp_hdr.format, TextureFormat::Rgba16F);
    let hdr_ktx2 = ktx::write_ktx2(&uncomp_hdr).expect("RGBA16F KTX2 encode");
    let hdr_back = ktx::read_ktx2(&hdr_ktx2)
        .expect("RGBA16F KTX2 decode")
        .decode_hdr_mip(0)
        .expect("RGBA16F mip 0");
    assert_eq!(hdr_back, hdr);
    println!(
        "Uncompressed Srgba8 ({} B DDS, {} B KTX2) & Rgba16F ({} B KTX2) verified.",
        dds_bytes.len(),
        ktx2_bytes.len(),
        hdr_ktx2.len()
    );
}
