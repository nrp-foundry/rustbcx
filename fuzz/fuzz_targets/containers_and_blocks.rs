#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use rustbcx::rgbcx::Bc1ApproxMode;
use rustbcx::texture::Texture;
use rustbcx::{bc2, bc6h, bc7decomp, dds, ktx, rgbcx};

const FUZZ_BYTE_BUDGET: usize = 4 * 1024 * 1024;

fuzz_target!(|data: &[u8]| {
    if let Ok(tex) = Texture::from_file_bytes_with_limit(data, FUZZ_BYTE_BUDGET) {
        let _ = tex.decode_mip(0);
        let _ = tex.decode_hdr_mip(0);
    }
    let _ = dds::read_with_limit(data, FUZZ_BYTE_BUDGET);
    let _ = ktx::read_ktx1_with_limit(data, FUZZ_BYTE_BUDGET);
    let _ = ktx::read_ktx2_with_limit(data, FUZZ_BYTE_BUDGET);

    if let Ok(block8) = <[u8; 8]>::try_from(data.get(..8).unwrap_or(&[])) {
        let mut rgba = [[0u8; 4]; 16];
        let _ = rgbcx::unpack_bc1(&block8, &mut rgba, true, Bc1ApproxMode::Ideal);
        let mut ch = [0u8; 16];
        rgbcx::unpack_bc4(&block8, &mut ch, 1);
        let mut ch_s = [0i8; 16];
        rgbcx::unpack_bc4s(&block8, &mut ch_s, 1);
    }

    if let Ok(block16) = <[u8; 16]>::try_from(data.get(..16).unwrap_or(&[])) {
        let mut rgba = [[0u8; 4]; 16];
        bc2::unpack_bc2(&block16, &mut rgba, Bc1ApproxMode::Ideal);
        let _ = rgbcx::unpack_bc3(&block16, &mut rgba, Bc1ApproxMode::Ideal);
        let mut rg = [0u8; 32];
        rgbcx::unpack_bc5(&block16, &mut rg, 0, 1, 2);
        let mut rg_s = [0i8; 32];
        rgbcx::unpack_bc5s(&block16, &mut rg_s, 0, 1, 2);
        let _ = bc6h::unpack_bc6h_half(&block16, false);
        let _ = bc6h::unpack_bc6h_half(&block16, true);
        let _ = bc7decomp::unpack_bc7(&block16, &mut rgba);
    }
});
