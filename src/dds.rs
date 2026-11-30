//! `.dds` files, DirectDraw Surface: the container Direct3D tools read and write.
//!
//! [`write()`] for one level, without sRGB, gives the bytes `bc7enc_rdo`'s `save_dds`
//! (`utils.cpp`) writes. Mip levels, sRGB, BC2, BC6H, uncompressed pixel formats, cube maps,
//! arrays, volume textures and [`read()`] are the crate's own.
//!
//! A `.dds` file holds a texture of several images image by image, each with all its mip
//! levels (a volume texture level by level, each with all its slices); [`Texture`] holds it
//! level by level, and the two here put it one way and the other.

#[cfg(feature = "std")]
use alloc::vec;
use alloc::vec::Vec;

use crate::texture::{
    MAX_TEXTURE_BYTES, Reader, Texture, TextureError, TextureFormat, texture_from_header,
};

const DDSD_CAPS: u32 = 0x1;
const DDSD_HEIGHT: u32 = 0x2;
const DDSD_WIDTH: u32 = 0x4;
const DDSD_PITCH: u32 = 0x8;
const DDSD_PIXELFORMAT: u32 = 0x1000;
const DDSD_MIPMAPCOUNT: u32 = 0x2_0000;
const DDSD_LINEARSIZE: u32 = 0x8_0000;
const DDSD_DEPTH: u32 = 0x80_0000;
const DDPF_ALPHAPIXELS: u32 = 0x1;
const DDPF_FOURCC: u32 = 0x4;
const DDPF_RGB: u32 = 0x40;
const DDSCAPS_COMPLEX: u32 = 0x8;
const DDSCAPS_TEXTURE: u32 = 0x1000;
const DDSCAPS_MIPMAP: u32 = 0x40_0000;
const DDSCAPS2_CUBEMAP: u32 = 0x200;
/// The six faces of a cube map, each with its own flag.
const DDSCAPS2_CUBEMAP_ALLFACES: u32 = 0xFC00;
const DDSCAPS2_VOLUME: u32 = 0x20_0000;
const D3D10_RESOURCE_DIMENSION_TEXTURE2D: u32 = 3;
const D3D10_RESOURCE_DIMENSION_TEXTURE3D: u32 = 4;
const DDS_RESOURCE_MISC_TEXTURECUBE: u32 = 0x4;
const D3DFMT_A16B16G16R16F: u32 = 113;

const fn fourcc(code: [u8; 4]) -> u32 {
    u32::from_le_bytes(code)
}

/// The format's number in DXGI.
fn dxgi_format(format: TextureFormat, srgb: bool) -> u32 {
    match (format, srgb) {
        (TextureFormat::Bc1, false) => 71,
        (TextureFormat::Bc1, true) => 72,
        (TextureFormat::Bc2, false) => 74,
        (TextureFormat::Bc2, true) => 75,
        (TextureFormat::Bc3, false) => 77,
        (TextureFormat::Bc3, true) => 78,
        (TextureFormat::Bc4, _) => 80,
        (TextureFormat::Bc4Signed, _) => 81,
        (TextureFormat::Bc5, _) => 83,
        (TextureFormat::Bc5Signed, _) => 84,
        (TextureFormat::Bc6hUnsigned, _) => 95,
        (TextureFormat::Bc6hSigned, _) => 96,
        (TextureFormat::Bc7, false) => 98,
        (TextureFormat::Bc7, true) => 99,
        (TextureFormat::Rgba8, _) => 28,
        (TextureFormat::Srgba8, _) => 29,
        (TextureFormat::Bgra8, _) => 87,
        (TextureFormat::Rgba16F, _) => 10,
        (TextureFormat::R8, _) => 61,
        (TextureFormat::Rg8, _) => 49,
    }
}

#[derive(Clone, Copy)]
enum HeaderPixelFormat {
    FourCc(u32),
    Rgb32 {
        r_mask: u32,
        g_mask: u32,
        b_mask: u32,
        a_mask: u32,
    },
    Dx10,
}

/// Builds the 128-byte (or 148-byte DX10) `.dds` header into a fixed stack buffer.
#[allow(clippy::too_many_lines)]
fn encode_header(texture: &Texture, force_dx10_header: bool) -> Option<([u8; 148], usize)> {
    if !texture.is_valid() {
        return None;
    }
    let levels = u32::try_from(texture.levels.len()).ok()?;
    let srgb = (texture.srgb && texture.format.can_be_srgb())
        || matches!(texture.format, TextureFormat::Srgba8);

    let (size_flag, pitch_or_linear) = if let Some(bpp) = texture.format.bytes_per_pixel() {
        let row_bytes = usize::try_from(texture.width).ok()?.checked_mul(bpp)?;
        (DDSD_PITCH, u32::try_from(row_bytes).ok()?)
    } else {
        (
            DDSD_LINEARSIZE,
            u32::try_from(texture.checked_image_bytes(0)?).ok()?,
        )
    };

    let pf = match texture.format {
        _ if force_dx10_header || srgb || texture.layers != 0 => HeaderPixelFormat::Dx10,
        TextureFormat::Bc1 => HeaderPixelFormat::FourCc(fourcc(*b"DXT1")),
        TextureFormat::Bc2 => HeaderPixelFormat::FourCc(fourcc(*b"DXT3")),
        TextureFormat::Bc3 => HeaderPixelFormat::FourCc(fourcc(*b"DXT5")),
        TextureFormat::Bc4 => HeaderPixelFormat::FourCc(fourcc(*b"ATI1")),
        TextureFormat::Bc4Signed => HeaderPixelFormat::FourCc(fourcc(*b"BC4S")),
        TextureFormat::Bc5 => HeaderPixelFormat::FourCc(fourcc(*b"ATI2")),
        TextureFormat::Bc5Signed => HeaderPixelFormat::FourCc(fourcc(*b"BC5S")),
        TextureFormat::Rgba8 => HeaderPixelFormat::Rgb32 {
            r_mask: 0x0000_00FF,
            g_mask: 0x0000_FF00,
            b_mask: 0x00FF_0000,
            a_mask: 0xFF00_0000,
        },
        TextureFormat::Bgra8 => HeaderPixelFormat::Rgb32 {
            r_mask: 0x00FF_0000,
            g_mask: 0x0000_FF00,
            b_mask: 0x0000_00FF,
            a_mask: 0xFF00_0000,
        },
        TextureFormat::Bc6hUnsigned
        | TextureFormat::Bc6hSigned
        | TextureFormat::Bc7
        | TextureFormat::Srgba8
        | TextureFormat::Rgba16F
        | TextureFormat::R8
        | TextureFormat::Rg8 => HeaderPixelFormat::Dx10,
    };

    let mut desc = [0u32; 31];
    desc[0] = 124;
    desc[1] = DDSD_WIDTH | DDSD_HEIGHT | DDSD_PIXELFORMAT | DDSD_CAPS | size_flag;
    desc[2] = texture.height;
    desc[3] = texture.width;
    desc[4] = pitch_or_linear;
    if texture.depth != 0 {
        desc[1] |= DDSD_DEPTH;
        desc[5] = texture.depth;
    }
    if levels > 1 {
        desc[1] |= DDSD_MIPMAPCOUNT;
        desc[6] = levels;
    }
    desc[18] = 32;
    match pf {
        HeaderPixelFormat::FourCc(code) => {
            desc[19] = DDPF_FOURCC;
            desc[20] = code;
        }
        HeaderPixelFormat::Rgb32 {
            r_mask,
            g_mask,
            b_mask,
            a_mask,
        } => {
            desc[19] = DDPF_RGB | DDPF_ALPHAPIXELS;
            desc[21] = 32;
            desc[22] = r_mask;
            desc[23] = g_mask;
            desc[24] = b_mask;
            desc[25] = a_mask;
        }
        HeaderPixelFormat::Dx10 => {
            desc[19] = DDPF_FOURCC;
            desc[20] = fourcc(*b"DX10");
        }
    }
    desc[26] = DDSCAPS_TEXTURE
        | if levels > 1 { DDSCAPS_MIPMAP } else { 0 }
        | if levels > 1 || texture.cube || texture.depth != 0 || texture.layers > 1 {
            DDSCAPS_COMPLEX
        } else {
            0
        };
    desc[27] = if texture.cube {
        DDSCAPS2_CUBEMAP | DDSCAPS2_CUBEMAP_ALLFACES
    } else {
        0
    } | if texture.depth != 0 {
        DDSCAPS2_VOLUME
    } else {
        0
    };

    let mut header = [0u8; 148];
    header[..4].copy_from_slice(b"DDS ");
    for (i, value) in desc.into_iter().enumerate() {
        header[4 + i * 4..8 + i * 4].copy_from_slice(&value.to_le_bytes());
    }
    let mut len = 128;
    if matches!(pf, HeaderPixelFormat::Dx10) {
        let dimension = if texture.depth != 0 {
            D3D10_RESOURCE_DIMENSION_TEXTURE3D
        } else {
            D3D10_RESOURCE_DIMENSION_TEXTURE2D
        };
        let dx10 = [
            dxgi_format(texture.format, srgb),
            dimension,
            if texture.cube {
                DDS_RESOURCE_MISC_TEXTURECUBE
            } else {
                0
            },
            texture.layers.max(1),
            0,
        ];
        for (i, value) in dx10.into_iter().enumerate() {
            header[128 + i * 4..132 + i * 4].copy_from_slice(&value.to_le_bytes());
        }
        len = 148;
    }
    Some((header, len))
}

/// The bytes of a `.dds` file for a texture.
///
/// BC1, BC2, BC3, BC4 and BC5 (including signed `BC4S` and `BC5S`) get the old header with a
/// FourCC (`DXT1`, `DXT3`, `DXT5`, `ATI1`, `BC4S`, `ATI2`, `BC5S`), and linear non-array
/// `Rgba8` / `Bgra8` get the legacy 32-bit `DDPF_RGB` bitmask header, unless
/// `force_dx10_header` is set; BC7, BC6H, `Srgba8`, `Rgba16F`, `R8`, `Rg8`, anything marked
/// sRGB and every texture array get the DX10 header. A cube map and a volume texture fit
/// either header.
///
/// None when the texture is not whole ([`Texture::is_valid`]) or its first image exceeds
/// `u32::MAX` bytes.
#[must_use]
pub fn write(texture: &Texture, force_dx10_header: bool) -> Option<Vec<u8>> {
    let (header, header_len) = encode_header(texture, force_dx10_header)?;
    let mut total_payload = 0usize;
    for level in &texture.levels {
        total_payload = total_payload.checked_add(level.len())?;
    }
    let total_len = header_len.checked_add(total_payload)?;
    let mut file = Vec::with_capacity(total_len);
    file.extend_from_slice(&header[..header_len]);
    if texture.depth != 0 {
        for level in &texture.levels {
            file.extend_from_slice(level);
        }
    } else {
        for image in 0..texture.checked_images_per_level(0)? {
            for level in 0..texture.levels.len() {
                file.extend_from_slice(texture.image(level, image)?);
            }
        }
    }
    Some(file)
}

/// Streams a `.dds` file for `texture` directly to `writer` without building an intermediate
/// whole-file buffer.
///
/// # Errors
///
/// Returns `InvalidInput` if `!texture.is_valid()` or the first image exceeds `u32::MAX` bytes,
/// and propagates any I/O error from `writer`.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn write_to(
    texture: &Texture,
    force_dx10_header: bool,
    mut writer: impl std::io::Write,
) -> std::io::Result<()> {
    let (header, header_len) = encode_header(texture, force_dx10_header).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "the texture is not valid for a .dds file",
        )
    })?;
    writer.write_all(&header[..header_len])?;
    if texture.depth != 0 {
        for level in &texture.levels {
            writer.write_all(level)?;
        }
    } else {
        let images = texture.checked_images_per_level(0).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the texture is not valid for a .dds file",
            )
        })?;
        for image in 0..images {
            for level in 0..texture.levels.len() {
                let slice = texture.image(level, image).ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidInput,
                        "the texture is not valid for a .dds file",
                    )
                })?;
                writer.write_all(slice)?;
            }
        }
    }
    Ok(())
}

struct ParsedDdsHeader {
    texture: Texture,
    data_offset: usize,
    level0_row_pitch: Option<usize>,
    fill_opaque_alpha: bool,
}

/// Parses a `.dds` header (after the 4-byte `"DDS "` signature) and returns an empty-levels
/// [`Texture`] validated against `max_bytes`, plus payload layout metadata.
#[allow(clippy::too_many_lines)]
fn parse_header(
    header_after_magic: &[u8],
    max_bytes: usize,
) -> Result<ParsedDdsHeader, TextureError> {
    let mut reader = Reader {
        bytes: header_after_magic,
        at: 0,
    };
    let mut desc = [0u32; 31];
    for value in &mut desc {
        *value = reader.u32()?;
    }
    if desc[0] != 124 || desc[18] != 32 {
        return Err(TextureError::Invalid("the header's sizes are wrong"));
    }
    let (height, width) = (desc[2], desc[3]);
    let mut cube = desc[27] & DDSCAPS2_CUBEMAP != 0;
    let mut depth = if desc[27] & DDSCAPS2_VOLUME != 0 {
        desc[5].max(1)
    } else {
        0
    };
    let mut layers = 0;
    let mut fill_opaque_alpha = false;
    let mut is_dx10_header = false;

    let (format, srgb) = if desc[19] & DDPF_FOURCC != 0 {
        let code = desc[20];
        if code == fourcc(*b"DX10") {
            is_dx10_header = true;
            let (dxgi, dimension, misc, array_size) =
                (reader.u32()?, reader.u32()?, reader.u32()?, reader.u32()?);
            reader.u32()?;
            if array_size == 0 {
                return Err(TextureError::Invalid("an array size of nothing"));
            }
            match dimension {
                D3D10_RESOURCE_DIMENSION_TEXTURE2D => {
                    cube = misc & DDS_RESOURCE_MISC_TEXTURECUBE != 0;
                    depth = 0;
                    layers = if array_size > 1 { array_size } else { 0 };
                }
                D3D10_RESOURCE_DIMENSION_TEXTURE3D => {
                    if array_size > 1 {
                        return Err(TextureError::Unsupported(
                            "an array or a cube map of volume textures",
                        ));
                    }
                    cube = false;
                    depth = desc[5].max(1);
                }
                _ => {
                    return Err(TextureError::Unsupported(
                        "a texture that is neither 2D nor 3D",
                    ));
                }
            }
            match dxgi {
                9 | 10 => (TextureFormat::Rgba16F, false),
                27 | 28 => (TextureFormat::Rgba8, false),
                29 => (TextureFormat::Srgba8, true),
                48 | 49 => (TextureFormat::Rg8, false),
                60 | 61 => (TextureFormat::R8, false),
                70 | 71 => (TextureFormat::Bc1, false),
                72 => (TextureFormat::Bc1, true),
                73 | 74 => (TextureFormat::Bc2, false),
                75 => (TextureFormat::Bc2, true),
                76 | 77 => (TextureFormat::Bc3, false),
                78 => (TextureFormat::Bc3, true),
                79 | 80 => (TextureFormat::Bc4, false),
                81 => (TextureFormat::Bc4Signed, false),
                82 | 83 => (TextureFormat::Bc5, false),
                84 => (TextureFormat::Bc5Signed, false),
                87 | 90 => (TextureFormat::Bgra8, false),
                94 | 95 => (TextureFormat::Bc6hUnsigned, false),
                96 => (TextureFormat::Bc6hSigned, false),
                97 | 98 => (TextureFormat::Bc7, false),
                99 => (TextureFormat::Bc7, true),
                _ => {
                    return Err(TextureError::Unsupported(
                        "an unsupported DXGI pixel format",
                    ));
                }
            }
        } else if code == fourcc(*b"DXT1") {
            (TextureFormat::Bc1, false)
        } else if code == fourcc(*b"DXT2") || code == fourcc(*b"DXT3") {
            (TextureFormat::Bc2, false)
        } else if code == fourcc(*b"DXT4") || code == fourcc(*b"DXT5") {
            (TextureFormat::Bc3, false)
        } else if code == fourcc(*b"ATI1") || code == fourcc(*b"BC4U") {
            (TextureFormat::Bc4, false)
        } else if code == fourcc(*b"BC4S") {
            (TextureFormat::Bc4Signed, false)
        } else if code == fourcc(*b"ATI2") || code == fourcc(*b"BC5U") {
            (TextureFormat::Bc5, false)
        } else if code == fourcc(*b"BC5S") {
            (TextureFormat::Bc5Signed, false)
        } else if code == D3DFMT_A16B16G16R16F {
            (TextureFormat::Rgba16F, false)
        } else {
            return Err(TextureError::Unsupported(
                "an unsupported FourCC pixel format",
            ));
        }
    } else if desc[19] & DDPF_RGB != 0 && desc[21] == 32 {
        let (r_mask, g_mask, b_mask, a_mask) = (desc[22], desc[23], desc[24], desc[25]);
        let has_alpha = (desc[19] & DDPF_ALPHAPIXELS != 0) && a_mask != 0;
        if (r_mask, g_mask, b_mask) == (0x0000_00FF, 0x0000_FF00, 0x00FF_0000)
            && (!has_alpha || a_mask == 0xFF00_0000)
        {
            fill_opaque_alpha = !has_alpha;
            (TextureFormat::Rgba8, false)
        } else if (r_mask, g_mask, b_mask) == (0x00FF_0000, 0x0000_FF00, 0x0000_00FF)
            && (!has_alpha || a_mask == 0xFF00_0000)
        {
            fill_opaque_alpha = !has_alpha;
            (TextureFormat::Bgra8, false)
        } else {
            return Err(TextureError::Unsupported(
                "an unsupported 32-bit RGB bitmask",
            ));
        }
    } else {
        return Err(TextureError::Unsupported(
            "an unsupported uncompressed DDS pixel format",
        ));
    };

    // (Only the old header can leave faces of a cube map out.)
    if !is_dx10_header && cube && desc[27] & DDSCAPS2_CUBEMAP_ALLFACES != DDSCAPS2_CUBEMAP_ALLFACES
    {
        return Err(TextureError::Unsupported(
            "a cube map without all six faces",
        ));
    }

    let mip_count = if desc[1] & DDSD_MIPMAPCOUNT != 0 {
        desc[6]
    } else {
        1
    };

    let texture = texture_from_header(
        format, srgb, width, height, depth, layers, cube, mip_count, max_bytes,
    )?;

    let mut level0_row_pitch = None;
    if let Some(bpp) = format.bytes_per_pixel()
        && desc[1] & DDSD_PITCH != 0
        && desc[4] != 0
    {
        let tight_row = usize::try_from(width)
            .ok()
            .and_then(|w| w.checked_mul(bpp))
            .ok_or(TextureError::Unsupported(
                "the texture is too large for memory",
            ))?;
        let pitch = usize::try_from(desc[4])
            .map_err(|_| TextureError::Unsupported("the texture is too large for memory"))?;
        if pitch < tight_row {
            return Err(TextureError::Invalid(
                "row pitch is smaller than width * bytes_per_pixel",
            ));
        }
        if pitch > tight_row {
            if texture.levels.len() > 1 {
                return Err(TextureError::Unsupported(
                    "padded row pitch on mipmapped DDS textures",
                ));
            }
            level0_row_pitch = Some(pitch);
        }
    }

    Ok(ParsedDdsHeader {
        texture,
        data_offset: 4 + reader.at,
        level0_row_pitch,
        fill_opaque_alpha,
    })
}

fn apply_opaque_alpha(levels: &mut [Vec<u8>]) {
    for level in levels {
        for px in level.as_chunks_mut::<4>().0 {
            px[3] = 255;
        }
    }
}

/// Reads a `.dds` file: a texture in BC1–BC7 or uncompressed `Rgba8`, `Srgba8`, `Bgra8`,
/// `Rgba16F`, `R8` or `Rg8`, with its mip levels; a cube map, a texture array, an array of cube
/// maps or a volume texture as well as a plain one, capped at [`MAX_TEXTURE_BYTES`]
/// ([`read_with_limit`] for a custom budget).
///
/// # Errors
///
/// [`TextureError::Unsupported`] for other pixel formats, 1D textures, cube maps with faces
/// missing, and textures exceeding [`MAX_TEXTURE_BYTES`]; [`TextureError::Invalid`] for a file
/// that is not a `.dds` one or is damaged.
pub fn read(file: &[u8]) -> Result<Texture, TextureError> {
    read_with_limit(file, MAX_TEXTURE_BYTES)
}

/// Reads a `.dds` file, rejecting textures whose total unpacked pixel/block data exceeds
/// `max_bytes`.
///
/// # Errors
///
/// As [`read`], with `max_bytes` in place of [`MAX_TEXTURE_BYTES`].
pub fn read_with_limit(file: &[u8], max_bytes: usize) -> Result<Texture, TextureError> {
    if file.len() < 4 || &file[..4] != b"DDS " {
        return Err(TextureError::Invalid("no DDS signature"));
    }
    let ParsedDdsHeader {
        mut texture,
        data_offset: mut at,
        level0_row_pitch,
        fill_opaque_alpha,
    } = parse_header(&file[4..], max_bytes)?;

    let mut take = |size: usize| -> Result<&[u8], TextureError> {
        let blocks = at
            .checked_add(size)
            .and_then(|end| file.get(at..end))
            .ok_or(TextureError::Invalid("the file is cut short"))?;
        at += size;
        Ok(blocks)
    };

    if let Some(pitch) = level0_row_pitch {
        let bpp = texture.format.bytes_per_pixel().unwrap_or(4);
        let tight_row = (texture.width as usize) * bpp;
        let rows_per_image = texture.height as usize;
        let images = texture
            .checked_images_per_level(0)
            .ok_or(TextureError::Unsupported(
                "the texture is too large for memory",
            ))?;
        let cap = texture
            .checked_level_bytes(0)
            .ok_or(TextureError::Unsupported(
                "the texture is too large for memory",
            ))?;
        let mut out = Vec::with_capacity(cap);
        for _ in 0..images {
            for _ in 0..rows_per_image {
                let row = take(pitch)?;
                out.extend_from_slice(&row[..tight_row]);
            }
        }
        texture.levels[0] = out;
    } else if texture.depth != 0 {
        for level in 0..texture.levels.len() {
            let size = texture
                .checked_level_bytes(level)
                .ok_or(TextureError::Unsupported(
                    "the texture is too large for memory",
                ))?;
            texture.levels[level] = take(size)?.to_vec();
        }
    } else {
        let images = texture
            .checked_images_per_level(0)
            .ok_or(TextureError::Unsupported(
                "the texture is too large for memory",
            ))?;
        for level in 0..texture.levels.len() {
            let cap = texture
                .checked_level_bytes(level)
                .ok_or(TextureError::Unsupported(
                    "the texture is too large for memory",
                ))?;
            texture.levels[level] = Vec::with_capacity(cap);
        }
        for _ in 0..images {
            for level in 0..texture.levels.len() {
                let size = texture
                    .checked_image_bytes(level)
                    .ok_or(TextureError::Unsupported(
                        "the texture is too large for memory",
                    ))?;
                let blocks = take(size)?;
                texture.levels[level].extend_from_slice(blocks);
            }
        }
    }

    if fill_opaque_alpha {
        apply_opaque_alpha(&mut texture.levels);
    }
    Ok(texture)
}

/// Streams a `.dds` file from `reader`, validating the header and [`MAX_TEXTURE_BYTES`] budget
/// before allocating or reading mip payloads.
///
/// # Errors
///
/// Propagates I/O errors from `reader` (converting `UnexpectedEof` into `InvalidData`), and
/// wraps any [`TextureError`] in `std::io::ErrorKind::InvalidData`.
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
pub fn read_from(reader: impl std::io::Read) -> std::io::Result<Texture> {
    read_from_with_limit(reader, MAX_TEXTURE_BYTES)
}

/// Streams a `.dds` file from `reader` with a custom `max_bytes` budget.
///
/// # Errors
///
/// As [`read_from`], with `max_bytes` in place of [`MAX_TEXTURE_BYTES`].
#[cfg(feature = "std")]
#[cfg_attr(docsrs, doc(cfg(feature = "std")))]
#[allow(clippy::too_many_lines)]
pub fn read_from_with_limit(
    mut reader: impl std::io::Read,
    max_bytes: usize,
) -> std::io::Result<Texture> {
    let invalid_data =
        |err: TextureError| std::io::Error::new(std::io::ErrorKind::InvalidData, err);
    let read_exact_or_short = |r: &mut dyn std::io::Read, buf: &mut [u8]| -> std::io::Result<()> {
        r.read_exact(buf).map_err(|err| {
            if err.kind() == std::io::ErrorKind::UnexpectedEof {
                invalid_data(TextureError::Invalid("the file is cut short"))
            } else {
                err
            }
        })
    };

    let mut magic = [0u8; 4];
    if let Err(err) = reader.read_exact(&mut magic) {
        return Err(if err.kind() == std::io::ErrorKind::UnexpectedEof {
            invalid_data(TextureError::Invalid("no DDS signature"))
        } else {
            err
        });
    }
    if &magic != b"DDS " {
        return Err(invalid_data(TextureError::Invalid("no DDS signature")));
    }

    let mut header_buf = [0u8; 144];
    read_exact_or_short(&mut reader, &mut header_buf[..124])?;
    let pf_flags = u32::from_le_bytes([
        header_buf[76],
        header_buf[77],
        header_buf[78],
        header_buf[79],
    ]);
    let is_dx10 = (pf_flags & DDPF_FOURCC != 0) && &header_buf[80..84] == b"DX10";
    let header_len = if is_dx10 {
        read_exact_or_short(&mut reader, &mut header_buf[124..144])?;
        144
    } else {
        124
    };

    let ParsedDdsHeader {
        mut texture,
        data_offset: _,
        level0_row_pitch,
        fill_opaque_alpha,
    } = parse_header(&header_buf[..header_len], max_bytes).map_err(invalid_data)?;

    if let Some(pitch) = level0_row_pitch {
        let bpp = texture.format.bytes_per_pixel().unwrap_or(4);
        let tight_row = (texture.width as usize) * bpp;
        let pad_len = pitch - tight_row;
        let rows_per_image = texture.height as usize;
        let images = texture.checked_images_per_level(0).ok_or_else(|| {
            invalid_data(TextureError::Unsupported(
                "the texture is too large for memory",
            ))
        })?;
        let size = texture.checked_level_bytes(0).ok_or_else(|| {
            invalid_data(TextureError::Unsupported(
                "the texture is too large for memory",
            ))
        })?;
        let mut buf = vec![0u8; size];
        let mut pad_buf = vec![0u8; pad_len];
        let mut cursor = 0usize;
        for _ in 0..images {
            for _ in 0..rows_per_image {
                read_exact_or_short(&mut reader, &mut buf[cursor..cursor + tight_row])?;
                read_exact_or_short(&mut reader, &mut pad_buf)?;
                cursor += tight_row;
            }
        }
        texture.levels[0] = buf;
    } else if texture.depth != 0 {
        for level in 0..texture.levels.len() {
            let size = texture.checked_level_bytes(level).ok_or_else(|| {
                invalid_data(TextureError::Unsupported(
                    "the texture is too large for memory",
                ))
            })?;
            let mut buf = vec![0u8; size];
            read_exact_or_short(&mut reader, &mut buf)?;
            texture.levels[level] = buf;
        }
    } else {
        let images = texture.checked_images_per_level(0).ok_or_else(|| {
            invalid_data(TextureError::Unsupported(
                "the texture is too large for memory",
            ))
        })?;
        for level in 0..texture.levels.len() {
            let size = texture.checked_level_bytes(level).ok_or_else(|| {
                invalid_data(TextureError::Unsupported(
                    "the texture is too large for memory",
                ))
            })?;
            texture.levels[level] = vec![0u8; size];
        }
        for image in 0..images {
            for level in 0..texture.levels.len() {
                let img_size = texture.checked_image_bytes(level).ok_or_else(|| {
                    invalid_data(TextureError::Unsupported(
                        "the texture is too large for memory",
                    ))
                })?;
                let start = image * img_size;
                read_exact_or_short(
                    &mut reader,
                    &mut texture.levels[level][start..start + img_size],
                )?;
            }
        }
    }

    if fill_opaque_alpha {
        apply_opaque_alpha(&mut texture.levels);
    }
    Ok(texture)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texture(format: TextureFormat, levels: usize) -> Texture {
        shaped(format, levels, 9, 6, 0, 0, false)
    }

    /// A texture of a shape, every byte of it saying where it is.
    fn shaped(
        format: TextureFormat,
        levels: usize,
        width: u32,
        height: u32,
        depth: u32,
        layers: u32,
        cube: bool,
    ) -> Texture {
        let mut texture = Texture {
            format,
            srgb: matches!(format, TextureFormat::Srgba8),
            width,
            height,
            depth,
            layers,
            cube,
            levels: Vec::new(),
        };
        texture.levels = (0..levels)
            .map(|level| {
                (0..texture.level_bytes(level))
                    .map(|i| (i * 7 + i / texture.image_bytes(level) * 31 + level * 3) as u8)
                    .collect()
            })
            .collect();
        assert!(texture.is_valid());
        texture
    }

    /// Plain, an array of three and of one, a cube map, an array of two cube maps, a volume.
    const SHAPES: [(u32, u32, u32, u32, bool); 6] = [
        (9, 6, 0, 0, false),
        (9, 6, 0, 3, false),
        (9, 6, 0, 1, false),
        (8, 8, 0, 0, true),
        (8, 8, 0, 2, true),
        (9, 6, 5, 0, false),
    ];

    #[test]
    fn every_format_goes_out_and_comes_back() {
        for format in [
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
        ] {
            for levels in [1, 2, 4] {
                for srgb in [false, true] {
                    for dx10 in [false, true] {
                        let mut out = texture(format, levels);
                        out.srgb = srgb;
                        let file = write(&out, dx10).unwrap();
                        let back = read(&file).unwrap();
                        out.srgb = (srgb && format.can_be_srgb())
                            || matches!(format, TextureFormat::Srgba8);
                        assert_eq!(back, out, "{format:?} {levels} {srgb} {dx10}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_shape_goes_out_and_comes_back() {
        for format in [
            TextureFormat::Bc1,
            TextureFormat::Bc3,
            TextureFormat::Bc6hUnsigned,
            TextureFormat::Rgba8,
            TextureFormat::Bgra8,
            TextureFormat::Rgba16F,
            TextureFormat::R8,
            TextureFormat::Rg8,
        ] {
            for (width, height, depth, layers, cube) in SHAPES {
                for levels in [1, 3] {
                    for dx10 in [false, true] {
                        let mut out = shaped(format, levels, width, height, depth, layers, cube);
                        let back = read(&write(&out, dx10).unwrap()).unwrap();
                        if layers == 1 {
                            out.layers = 0;
                        }
                        assert_eq!(
                            back, out,
                            "{format:?} {width} {height} {depth} {layers} {cube} {levels} {dx10}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn legacy_rgba_and_bgra_bitmask_with_custom_pitch_roundtrip() {
        // Construct a legacy DDPF_RGB BGRA8 3x2 DDS with custom 16-byte row pitch (width*4 = 12, +4 pad)
        // and no alpha mask (X8R8G8B8), checking both slice `read` and streaming `read_from`.
        let tex = shaped(TextureFormat::Bgra8, 1, 3, 2, 0, 0, false);
        let mut raw = write(&tex, false).unwrap();
        // Verify legacy header has DDPF_RGB | DDPF_ALPHAPIXELS and DDSD_PITCH = 12, no DX10 magic.
        assert_eq!(raw.len(), 128 + 3 * 2 * 4);
        assert_ne!(&raw[84..88], b"DX10");
        assert_eq!(u32::from_le_bytes(raw[20..24].try_into().unwrap()), 12);

        // Rewrite with 20-byte pitch and zero alpha mask (X8R8G8B8).
        raw[20..24].copy_from_slice(&20u32.to_le_bytes());
        raw[80..84].copy_from_slice(&DDPF_RGB.to_le_bytes());
        raw[104..108].copy_from_slice(&0u32.to_le_bytes());
        let row0 = [10u8, 20, 30, 7, 40, 50, 60, 8, 70, 80, 90, 9];
        let row1 = [11u8, 21, 31, 1, 41, 51, 61, 2, 71, 81, 91, 3];
        raw.truncate(128);
        raw.extend_from_slice(&row0);
        raw.extend_from_slice(&[0xAA; 8]);
        raw.extend_from_slice(&row1);
        raw.extend_from_slice(&[0xBB; 8]);

        let parsed = read(&raw).unwrap();
        assert_eq!(parsed.format, TextureFormat::Bgra8);
        assert_eq!(
            parsed.levels[0],
            [
                10, 20, 30, 255, 40, 50, 60, 255, 70, 80, 90, 255, 11, 21, 31, 255, 41, 51, 61,
                255, 71, 81, 91, 255
            ]
        );
        #[cfg(feature = "std")]
        {
            let streamed = read_from(std::io::Cursor::new(&raw)).unwrap();
            assert_eq!(streamed, parsed);
        }
    }

    #[test]
    fn the_shapes_are_laid_out_as_the_format_says() {
        let word =
            |file: &[u8], at: usize| u32::from_le_bytes(file[at..at + 4].try_into().unwrap());

        // A cube map with the old header: all six faces flagged, and face by face, each with
        // its levels.
        let cube = shaped(TextureFormat::Bc1, 2, 8, 8, 0, 0, true);
        let file = write(&cube, false).unwrap();
        assert_eq!(&file[84..88], b"DXT1");
        assert_eq!(word(&file, 108) & DDSCAPS_COMPLEX, DDSCAPS_COMPLEX);
        assert_eq!(word(&file, 112), 0xFE00);
        assert_eq!(word(&file, 20), 32);
        assert_eq!(file.len(), 128 + 6 * (32 + 8));
        assert_eq!(&file[128..160], cube.image(0, 0).unwrap());
        assert_eq!(&file[160..168], cube.image(1, 0).unwrap());
        assert_eq!(&file[168..200], cube.image(0, 1).unwrap());
        assert_eq!(&file[file.len() - 8..], cube.image(1, 5).unwrap());

        // An array of two cube maps: the DX10 header, a cube map, two of them, twelve faces.
        let cubes = shaped(TextureFormat::Bc1, 1, 8, 8, 0, 2, true);
        let file = write(&cubes, false).unwrap();
        assert_eq!(&file[84..88], b"DX10");
        assert_eq!(
            [word(&file, 132), word(&file, 136), word(&file, 140)],
            [3, 4, 2]
        );
        assert_eq!(file.len(), 148 + 12 * 32);

        // A volume: its depth in the header, and level by level, each with its slices.
        let volume = shaped(TextureFormat::Bc1, 2, 9, 6, 5, 0, false);
        let file = write(&volume, false).unwrap();
        assert_eq!(word(&file, 8) & DDSD_DEPTH, DDSD_DEPTH);
        assert_eq!(word(&file, 24), 5);
        assert_eq!(word(&file, 112), DDSCAPS2_VOLUME);
        assert_eq!(file.len(), 128 + 5 * 48 + 2 * 8);
        assert_eq!(&file[128..128 + 240], &volume.levels[0][..]);
        assert_eq!(&file[128 + 240..], &volume.levels[1][..]);
        let file = write(&volume, true).unwrap();
        assert_eq!(
            [word(&file, 132), word(&file, 136), word(&file, 140)],
            [4, 0, 1]
        );

        // A cube map with a face left out is refused, as is a texture of one dimension.
        let mut partial = write(&cube, false).unwrap();
        partial[113] &= !0x04;
        assert_eq!(
            read(&partial),
            Err(TextureError::Unsupported(
                "a cube map without all six faces"
            ))
        );
        let mut line = write(&cube, true).unwrap();
        line[132] = 2;
        assert!(matches!(read(&line), Err(TextureError::Unsupported(_))));
        // A cube map has to be square, and a volume cannot be an array.
        let mut oblong = write(&cube, false).unwrap();
        oblong[12] = 4;
        assert_eq!(
            read(&oblong),
            Err(TextureError::Invalid("a cube map that is not square"))
        );
        let mut stacked = write(&volume, true).unwrap();
        stacked[140] = 2;
        assert!(matches!(read(&stacked), Err(TextureError::Unsupported(_))));
        // Cut short anywhere among the faces, it is not read.
        let file = write(&cube, false).unwrap();
        assert_eq!(
            read(&file[..file.len() - 41]),
            Err(TextureError::Invalid("the file is cut short"))
        );
    }

    #[test]
    fn the_old_header_is_used_where_it_can_be() {
        let file = write(&texture(TextureFormat::Bc1, 1), false).unwrap();
        assert_eq!(file.len(), 128 + 3 * 2 * 8);
        assert_eq!(&file[84..88], b"DXT1");
        // Width, height and the size of the first level.
        assert_eq!(u32::from_le_bytes(file[16..20].try_into().unwrap()), 9);
        assert_eq!(u32::from_le_bytes(file[12..16].try_into().unwrap()), 6);
        assert_eq!(u32::from_le_bytes(file[20..24].try_into().unwrap()), 48);
        let file = write(&texture(TextureFormat::Bc7, 3), false).unwrap();
        assert_eq!(&file[84..88], b"DX10");
        assert_eq!(u32::from_le_bytes(file[128..132].try_into().unwrap()), 98);
        assert_eq!(u32::from_le_bytes(file[28..32].try_into().unwrap()), 3);
        // Nine by six pixels is six blocks; the two levels after it are one block each.
        assert_eq!(file.len(), 148 + (6 + 1 + 1) * 16);
    }

    #[test]
    fn damaged_files_are_refused() {
        let file = write(&texture(TextureFormat::Bc3, 2), false).unwrap();
        assert_eq!(
            read(&file[..file.len() - 1]),
            Err(TextureError::Invalid("the file is cut short"))
        );
        assert_eq!(
            read(&file[..100]),
            Err(TextureError::Invalid("the file is cut short"))
        );
        assert_eq!(
            read(b"DDX "),
            Err(TextureError::Invalid("no DDS signature"))
        );
        let mut other = file.clone();
        other[84..88].copy_from_slice(b"UYVY");
        assert!(matches!(read(&other), Err(TextureError::Unsupported(_))));
        let mut levels = file;
        levels[28] = 9;
        assert!(matches!(read(&levels), Err(TextureError::Invalid(_))));
        // A texture that is not whole is not written.
        let mut broken = texture(TextureFormat::Bc1, 1);
        broken.levels[0].pop();
        assert!(write(&broken, false).is_none());
    }
}
