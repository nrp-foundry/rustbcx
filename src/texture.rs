//! A packed texture: a format, a size, and the blocks of each mip level. What the file modules
//! ([`crate::dds`], [`crate::ktx`]) read and write, and the short way from an image to one.
//!
//! A texture is one image with its mip levels, or several that go together: the layers of a
//! texture array, the six faces of a cube map, the slices of a volume texture.
//!
//! (The crate's own: `bc7enc_rdo` stops at the blocks of one image.)

use alloc::{vec, vec::Vec};
#[cfg(feature = "std")]
use std::path::Path;

use crate::bc2;
use crate::bc6h::{self, Bc6hEncSettings, RgbHalf};
use crate::bc6h_enc;
use crate::bc7decomp;
#[cfg(feature = "dds")]
use crate::dds;
use crate::ert::{self, ReduceEntropyParams};
use crate::image::{HdrImage, Image, checked_pixel_count};
pub use crate::image::{MipFilter, MipOptions};
#[cfg(feature = "ktx")]
use crate::ktx;
use crate::parallel;
use crate::rdo_bc_encoder::{
    BlockFormat, BlockMask, EncodeError, RdoBcEncoder, RdoBcParams, finalize_block_mse_scales,
};
use crate::rgbcx::{self, Bc1ApproxMode};

/// Default upper bound (512 MiB) on total unpacked block bytes when reading `.dds`, `.ktx` and
/// `.ktx2` files, preventing tiny supercompressed headers from triggering multi-gigabyte
/// allocations. Pass a custom limit to [`read_with_limit`] or [`Texture::from_file_bytes_with_limit`].
pub const MAX_TEXTURE_BYTES: usize = 512 * 1024 * 1024;

/// The block-compressed and uncompressed pixel formats a [`Texture`] can hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureFormat {
    /// RGB, 8 bytes a 4×4 block.
    Bc1,
    /// RGB with alpha of four bits a pixel, 16 bytes a 4×4 block.
    Bc2,
    /// RGB with alpha, 16 bytes a 4×4 block.
    Bc3,
    /// One unsigned channel (`BC4_UNORM`), 8 bytes a 4×4 block.
    Bc4,
    /// One signed channel (`BC4_SNORM`), 8 bytes a 4×4 block.
    Bc4Signed,
    /// Two unsigned channels (`BC5_UNORM`), 16 bytes a 4×4 block.
    Bc5,
    /// Two signed channels (`BC5_SNORM`), 16 bytes a 4×4 block.
    Bc5Signed,
    /// HDR RGB, values of zero and above, 16 bytes a 4×4 block.
    Bc6hUnsigned,
    /// HDR RGB, values of either sign, 16 bytes a 4×4 block.
    Bc6hSigned,
    /// RGB or RGBA, 16 bytes a 4×4 block.
    Bc7,
    /// Uncompressed 8-bit linear RGBA (`R8G8B8A8_UNORM`), 4 bytes a pixel.
    Rgba8,
    /// Uncompressed 8-bit sRGB RGBA (`R8G8B8A8_SRGB`), 4 bytes a pixel.
    Srgba8,
    /// Uncompressed 8-bit linear BGRA (`B8G8R8A8_UNORM`), 4 bytes a pixel.
    Bgra8,
    /// Uncompressed 16-bit half-float RGBA (`R16G16B16A16_SFLOAT`), 8 bytes a pixel.
    Rgba16F,
    /// Uncompressed 8-bit single-channel red (`R8_UNORM`), 1 byte a pixel.
    R8,
    /// Uncompressed 8-bit two-channel red-green (`R8G8_UNORM`), 2 bytes a pixel.
    Rg8,
}

impl TextureFormat {
    /// Whether this format uses 4×4 block compression (`Bc1`–`Bc7`).
    #[must_use]
    pub const fn is_compressed(&self) -> bool {
        matches!(
            self,
            TextureFormat::Bc1
                | TextureFormat::Bc2
                | TextureFormat::Bc3
                | TextureFormat::Bc4
                | TextureFormat::Bc4Signed
                | TextureFormat::Bc5
                | TextureFormat::Bc5Signed
                | TextureFormat::Bc6hUnsigned
                | TextureFormat::Bc6hSigned
                | TextureFormat::Bc7
        )
    }

    /// Bytes per pixel for uncompressed formats (`Some(1 | 2 | 4 | 8)`), or `None` for 4×4
    /// block-compressed formats.
    #[must_use]
    pub const fn bytes_per_pixel(&self) -> Option<usize> {
        match self {
            TextureFormat::R8 => Some(1),
            TextureFormat::Rg8 => Some(2),
            TextureFormat::Rgba8 | TextureFormat::Srgba8 | TextureFormat::Bgra8 => Some(4),
            TextureFormat::Rgba16F => Some(8),
            _ => None,
        }
    }

    /// Bytes per fundamental texel block (`8` or `16` for 4×4 BC blocks; `bytes_per_pixel` for
    /// 1×1 uncompressed formats).
    #[must_use]
    pub const fn bytes_per_block(self) -> usize {
        if let Some(bpp) = self.bytes_per_pixel() {
            bpp
        } else {
            match self {
                TextureFormat::Bc1 | TextureFormat::Bc4 | TextureFormat::Bc4Signed => 8,
                _ => 16,
            }
        }
    }

    /// Whether a file can mark the format as sRGB: BC1, BC2, BC3, BC7 and `Srgba8`.
    #[must_use]
    pub const fn can_be_srgb(self) -> bool {
        matches!(
            self,
            TextureFormat::Bc1
                | TextureFormat::Bc2
                | TextureFormat::Bc3
                | TextureFormat::Bc7
                | TextureFormat::Srgba8
        )
    }
}

impl From<BlockFormat> for TextureFormat {
    fn from(format: BlockFormat) -> TextureFormat {
        match format {
            BlockFormat::Bc1 => TextureFormat::Bc1,
            BlockFormat::Bc2 => TextureFormat::Bc2,
            BlockFormat::Bc3 => TextureFormat::Bc3,
            BlockFormat::Bc4 => TextureFormat::Bc4,
            BlockFormat::Bc4Signed => TextureFormat::Bc4Signed,
            BlockFormat::Bc5 => TextureFormat::Bc5,
            BlockFormat::Bc5Signed => TextureFormat::Bc5Signed,
            BlockFormat::Bc7 => TextureFormat::Bc7,
        }
    }
}

/// Error returned when converting an HDR or uncompressed [`TextureFormat`] to [`BlockFormat`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct UnsupportedBlockFormat(pub TextureFormat);

impl core::fmt::Display for UnsupportedBlockFormat {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{:?} is not an LDR BC BlockFormat", self.0)
    }
}

impl core::error::Error for UnsupportedBlockFormat {}

impl TryFrom<TextureFormat> for BlockFormat {
    type Error = UnsupportedBlockFormat;

    fn try_from(format: TextureFormat) -> Result<BlockFormat, Self::Error> {
        match format {
            TextureFormat::Bc1 => Ok(BlockFormat::Bc1),
            TextureFormat::Bc2 => Ok(BlockFormat::Bc2),
            TextureFormat::Bc3 => Ok(BlockFormat::Bc3),
            TextureFormat::Bc4 => Ok(BlockFormat::Bc4),
            TextureFormat::Bc4Signed => Ok(BlockFormat::Bc4Signed),
            TextureFormat::Bc5 => Ok(BlockFormat::Bc5),
            TextureFormat::Bc5Signed => Ok(BlockFormat::Bc5Signed),
            TextureFormat::Bc7 => Ok(BlockFormat::Bc7),
            TextureFormat::Bc6hUnsigned
            | TextureFormat::Bc6hSigned
            | TextureFormat::Rgba8
            | TextureFormat::Srgba8
            | TextureFormat::Bgra8
            | TextureFormat::Rgba16F
            | TextureFormat::R8
            | TextureFormat::Rg8 => Err(UnsupportedBlockFormat(format)),
        }
    }
}

/// The dimensionality and array/cubemap topology of a [`Texture`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dimension {
    /// A single 2D texture (`depth == 0`, `layers == 0`, `!cube`).
    D2,
    /// A 2D texture array (`depth == 0`, `layers >= 1`, `!cube`).
    Array,
    /// A single 6-face cube map (`depth == 0`, `layers == 0`, `cube`).
    Cube,
    /// An array of 6-face cube maps (`depth == 0`, `layers >= 1`, `cube`).
    CubeArray,
    /// A 3D volume texture (`depth >= 1`, `layers == 0`, `!cube`).
    Volume,
}

/// What is wrong with a texture file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextureError {
    /// The bytes are not a file of this kind, or are damaged or cut short.
    Invalid(&'static str),
    /// The file is sound but holds something this crate does not read (or not within the byte
    /// budget): another pixel format, a cube map with faces missing, BasisLZ supercompression,
    /// or a texture exceeding the size limit.
    Unsupported(&'static str),
}

impl core::fmt::Display for TextureError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            TextureError::Invalid(what) => write!(f, "not a valid texture file: {what}"),
            TextureError::Unsupported(what) => {
                write!(f, "a texture file of a kind not read: {what}")
            }
        }
    }
}

impl core::error::Error for TextureError {}

/// A packed texture.
///
/// Most textures are one image with its mip levels: [`Texture::new`] makes one of those from
/// its levels. `depth`, `layers` and `cube` are for the rest, and hold what the headers of
/// `.ktx` files hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Texture {
    /// The format of the blocks.
    pub format: TextureFormat,
    /// Whether the colours are sRGB. Only a note for whoever reads the file: the blocks are the
    /// same either way.
    pub srgb: bool,
    /// The width of the first level in pixels.
    pub width: u32,
    /// The height of the first level in pixels.
    pub height: u32,
    /// The depth of the first level of a volume texture, in pixels; 0 for a texture that is not
    /// a volume. Each level has half the slices of the one before (never fewer than one), and
    /// each slice is packed as an image by itself. A volume texture has no layers and is not a
    /// cube map.
    pub depth: u32,
    /// The number of layers of a texture array; 0 for a texture that is not an array. (An array
    /// of one layer is an array still, and `.ktx` and `.ktx2` files keep it so; a `.dds` file
    /// cannot tell it from a texture that is not an array.)
    pub layers: u32,
    /// Whether the texture is a cube map: six square faces, in the order +X, -X, +Y, -Y, +Z,
    /// -Z. With `layers`, an array of cube maps, six faces to each layer.
    pub cube: bool,
    /// The blocks of each mip level, largest first. Level `i` is `max(1, width >> i)` by
    /// `max(1, height >> i)` pixels, in whole blocks, in rows from the top.
    ///
    /// A level of a texture with several images holds them one after another: layer by layer,
    /// in each layer face by face, or, for a volume texture, slice by slice from the front
    /// ([`Texture::image`] gives one of them).
    pub levels: Vec<Vec<u8>>,
}

/// The most levels a size can have: down to one pixel.
#[must_use]
pub fn max_levels(width: u32, height: u32) -> u32 {
    32 - width.max(height).max(1).leading_zeros()
}

impl Texture {
    /// A texture of one image with its mip levels, largest first: not a volume, not an array,
    /// not a cube map (`srgb` is `true` only when `format` is [`TextureFormat::Srgba8`]).
    #[must_use]
    pub fn new(format: TextureFormat, width: u32, height: u32, levels: Vec<Vec<u8>>) -> Texture {
        Texture {
            format,
            srgb: matches!(format, TextureFormat::Srgba8),
            width,
            height,
            depth: 0,
            layers: 0,
            cube: false,
            levels,
        }
    }

    /// Constructs a single-level 2D uncompressed [`Texture`] from tightly packed pixel bytes.
    /// Returns `None` if `format.is_compressed()`, dimensions are zero, or `data.len()` does
    /// not equal `width * height * bpp`.
    #[must_use]
    pub fn from_uncompressed(
        format: TextureFormat,
        width: u32,
        height: u32,
        data: Vec<u8>,
    ) -> Option<Texture> {
        let bpp = format.bytes_per_pixel()?;
        if width == 0 || height == 0 {
            return None;
        }
        let expected = checked_pixel_count(width, height)?.checked_mul(bpp)?;
        if data.len() != expected {
            return None;
        }
        Some(Texture::new(format, width, height, vec![data]))
    }

    /// Builds an uncompressed [`TextureFormat::Rgba8`] (or [`TextureFormat::Srgba8`] when `srgb`
    /// is `true`) [`Texture`] from an [`Image`], optionally generating mip levels down to `1×1`
    /// with `filter`.
    #[must_use]
    pub fn from_image_uncompressed(
        image: &Image,
        srgb: bool,
        generate_mips: bool,
        filter: MipFilter,
    ) -> Self {
        let format = if srgb {
            TextureFormat::Srgba8
        } else {
            TextureFormat::Rgba8
        };
        let valid = image.width != 0
            && image.height != 0
            && checked_pixel_count(image.width, image.height) == Some(image.pixels.len());
        if !valid {
            return Texture {
                format,
                srgb,
                width: image.width,
                height: image.height,
                depth: 0,
                layers: 0,
                cube: false,
                levels: Vec::new(),
            };
        }
        let mut levels = Vec::new();
        levels.push(image.as_rgba8().to_vec());
        if generate_mips {
            let mut cur = image.clone();
            while cur.width > 1 || cur.height > 1 {
                cur = cur.half_filtered(filter);
                levels.push(cur.as_rgba8().to_vec());
            }
        }
        Texture {
            format,
            srgb,
            width: image.width,
            height: image.height,
            depth: 0,
            layers: 0,
            cube: false,
            levels,
        }
    }

    /// Builds an uncompressed [`TextureFormat::Rgba16F`] (`R16G16B16A16_SFLOAT`, alpha `1.0`)
    /// [`Texture`] from an [`HdrImage`], optionally generating box-filtered mip levels down to
    /// `1×1`.
    #[must_use]
    pub fn from_hdr_uncompressed(hdr: &HdrImage, generate_mips: bool) -> Self {
        let valid = hdr.width != 0
            && hdr.height != 0
            && checked_pixel_count(hdr.width, hdr.height) == Some(hdr.pixels.len());
        if !valid {
            return Texture::new(TextureFormat::Rgba16F, hdr.width, hdr.height, Vec::new());
        }
        let pack_rgba16f = |img: &HdrImage| -> Vec<u8> {
            let mut bytes = Vec::with_capacity(img.pixels.len() * 8);
            for &[r, g, b] in &img.pixels {
                bytes.extend_from_slice(&r.to_le_bytes());
                bytes.extend_from_slice(&g.to_le_bytes());
                bytes.extend_from_slice(&b.to_le_bytes());
                bytes.extend_from_slice(&0x3C00u16.to_le_bytes());
            }
            bytes
        };
        let mut levels = Vec::new();
        levels.push(pack_rgba16f(hdr));
        if generate_mips {
            let mut cur = hdr.clone();
            while cur.width > 1 || cur.height > 1 {
                cur = cur.half();
                levels.push(pack_rgba16f(&cur));
            }
        }
        Texture::new(TextureFormat::Rgba16F, hdr.width, hdr.height, levels)
    }

    /// The dimensionality and topology (`D2`, `Array`, `Cube`, `CubeArray`, or `Volume`).
    #[must_use]
    pub fn dimension(&self) -> Dimension {
        if self.depth != 0 {
            Dimension::Volume
        } else if self.cube {
            if self.layers != 0 {
                Dimension::CubeArray
            } else {
                Dimension::Cube
            }
        } else if self.layers != 0 {
            Dimension::Array
        } else {
            Dimension::D2
        }
    }

    /// The size in pixels of a level.
    #[must_use]
    pub fn level_size(&self, level: usize) -> (u32, u32) {
        (shifted(self.width, level), shifted(self.height, level))
    }

    /// The slices a level has: the depth of a volume texture halved for each level, and 1 for
    /// any other texture.
    #[must_use]
    pub fn level_depth(&self, level: usize) -> u32 {
        shifted(self.depth, level)
    }

    /// Checked counterpart to [`Texture::images_per_level`]; returns `None` if the product
    /// overflows `usize`.
    #[must_use]
    pub fn checked_images_per_level(&self, level: usize) -> Option<usize> {
        usize::try_from(self.layers.max(1))
            .ok()?
            .checked_mul(if self.cube { 6 } else { 1 })?
            .checked_mul(usize::try_from(self.level_depth(level)).ok()?)
    }

    /// The images a level holds: a layer's faces for each layer, or a volume's slices
    /// (`usize::MAX` on arithmetic overflow; see [`Texture::checked_images_per_level`]).
    #[must_use]
    pub fn images_per_level(&self, level: usize) -> usize {
        self.checked_images_per_level(level).unwrap_or(usize::MAX)
    }

    /// Checked counterpart to [`Texture::image_bytes`]; returns `None` if the byte count
    /// overflows `usize`.
    #[must_use]
    pub fn checked_image_bytes(&self, level: usize) -> Option<usize> {
        checked_level_bytes(self.format, self.width, self.height, level)
    }

    /// The bytes one image of a level takes (`usize::MAX` on arithmetic overflow; see
    /// [`Texture::checked_image_bytes`]).
    #[must_use]
    pub fn image_bytes(&self, level: usize) -> usize {
        self.checked_image_bytes(level).unwrap_or(usize::MAX)
    }

    /// Checked counterpart to [`Texture::level_bytes`]; returns `None` if the byte count
    /// overflows `usize`.
    #[must_use]
    pub fn checked_level_bytes(&self, level: usize) -> Option<usize> {
        self.checked_image_bytes(level)?
            .checked_mul(self.checked_images_per_level(level)?)
    }

    /// The bytes a level of this texture has to hold: all its images (`usize::MAX` on
    /// arithmetic overflow; see [`Texture::checked_level_bytes`]).
    #[must_use]
    pub fn level_bytes(&self, level: usize) -> usize {
        self.checked_level_bytes(level).unwrap_or(usize::MAX)
    }

    /// The most levels the texture can have: down to one pixel each way.
    #[must_use]
    pub fn max_levels(&self) -> u32 {
        max_levels(self.width.max(self.depth), self.height)
    }

    /// The blocks of one image of a level. `index` counts the level's images in the order they
    /// are held: for an array, `layer` (and for an array of cube maps `layer * 6 + face`); for
    /// a cube map, the face; for a volume texture, the slice. None when it is not there.
    #[must_use]
    pub fn image(&self, level: usize, index: usize) -> Option<&[u8]> {
        if index >= self.checked_images_per_level(level)? {
            return None;
        }
        let size = self.checked_image_bytes(level)?;
        let start = index.checked_mul(size)?;
        let end = start.checked_add(size)?;
        self.levels.get(level)?.get(start..end)
    }

    /// Whether the texture is whole: a size, at least one level and no more than the size
    /// allows, each holding the bytes it should (without overflowing `usize`); a cube map
    /// square; a volume texture neither an array nor a cube map.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.width != 0
            && self.height != 0
            && !self.levels.is_empty()
            && self.levels.len() <= self.max_levels() as usize
            && !(self.cube && self.width != self.height)
            && !(self.depth != 0 && (self.cube || self.layers != 0))
            && self
                .levels
                .iter()
                .enumerate()
                .all(|(i, level)| self.checked_level_bytes(i) == Some(level.len()))
    }

    /// Reads a texture from the bytes of a `.dds`, `.ktx` or `.ktx2` file, told apart by how
    /// they begin, enforcing [`MAX_TEXTURE_BYTES`] ([`Texture::from_file_bytes_with_limit`] or
    /// [`read_with_limit`] for a custom budget).
    ///
    /// # Errors
    ///
    /// [`TextureError::Invalid`] for a file that is none of them, and what `dds::read`,
    /// `ktx::read_ktx1` and `ktx::read_ktx2` refuse.
    pub fn from_file_bytes(file: &[u8]) -> Result<Texture, TextureError> {
        Self::from_file_bytes_with_limit(file, MAX_TEXTURE_BYTES)
    }

    /// Reads a texture from the bytes of a `.dds`, `.ktx` or `.ktx2` file, rejecting textures
    /// whose total unpacked block bytes exceed `max_bytes`.
    ///
    /// # Errors
    ///
    /// As [`Texture::from_file_bytes`], with `max_bytes` in place of [`MAX_TEXTURE_BYTES`].
    pub fn from_file_bytes_with_limit(
        file: &[u8],
        max_bytes: usize,
    ) -> Result<Texture, TextureError> {
        let _ = max_bytes;
        if file.starts_with(b"DDS ") {
            #[cfg(feature = "dds")]
            {
                dds::read_with_limit(file, max_bytes)
            }
            #[cfg(not(feature = "dds"))]
            {
                Err(TextureError::Unsupported(
                    ".dds files require the dds Cargo feature",
                ))
            }
        } else if file.starts_with(b"\xABKTX 11") {
            #[cfg(feature = "ktx")]
            {
                ktx::read_ktx1_with_limit(file, max_bytes)
            }
            #[cfg(not(feature = "ktx"))]
            {
                Err(TextureError::Unsupported(
                    ".ktx files require the ktx Cargo feature",
                ))
            }
        } else if file.starts_with(b"\xABKTX 20") {
            #[cfg(feature = "ktx")]
            {
                ktx::read_ktx2_with_limit(file, max_bytes)
            }
            #[cfg(not(feature = "ktx"))]
            {
                Err(TextureError::Unsupported(
                    ".ktx2 files require the ktx Cargo feature",
                ))
            }
        } else {
            Err(TextureError::Invalid(
                "neither a .dds, a .ktx nor a .ktx2 file",
            ))
        }
    }

    /// Reads a `.dds`, `.ktx` or `.ktx2` file from disk, enforcing [`MAX_TEXTURE_BYTES`].
    ///
    /// # Errors
    ///
    /// The error reading the file; or, for a file that is not a texture this crate reads, an
    /// error of the kind `InvalidData` with the [`TextureError`] inside.
    #[cfg(feature = "std")]
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Texture> {
        Self::load_with_limit(path, MAX_TEXTURE_BYTES)
    }

    /// Reads a `.dds`, `.ktx` or `.ktx2` file from disk with a custom `max_bytes` budget.
    ///
    /// # Errors
    ///
    /// As [`Texture::load`], with `max_bytes` in place of [`MAX_TEXTURE_BYTES`].
    #[cfg(feature = "std")]
    pub fn load_with_limit(path: impl AsRef<Path>, max_bytes: usize) -> std::io::Result<Texture> {
        Texture::from_file_bytes_with_limit(&std::fs::read(path)?, max_bytes)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))
    }

    /// Writes the texture to disk as the file its name ends in says: `.dds` (with the old
    /// header where the format allows), `.ktx` or `.ktx2`.
    ///
    /// # Errors
    ///
    /// Any other ending, a disabled container feature, and a texture that is not whole, as an
    /// error of the kind `InvalidInput`; and the error writing the file.
    #[cfg(feature = "std")]
    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        #[cfg(any(feature = "dds", feature = "ktx"))]
        let not_whole = || {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the texture's levels are not the sizes its format and size need",
            )
        };
        #[cfg(not(any(feature = "dds", feature = "ktx")))]
        let _ = self;
        let path = path.as_ref();
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase);
        match extension.as_deref() {
            #[cfg(feature = "dds")]
            Some("dds") => std::fs::write(path, dds::write(self, false).ok_or_else(not_whole)?),
            #[cfg(not(feature = "dds"))]
            Some("dds") => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "saving .dds files requires the dds Cargo feature",
            )),
            #[cfg(feature = "ktx")]
            Some("ktx") => std::fs::write(path, ktx::write_ktx1(self).ok_or_else(not_whole)?),
            #[cfg(feature = "ktx")]
            Some("ktx2") => std::fs::write(path, ktx::write_ktx2(self).ok_or_else(not_whole)?),
            #[cfg(not(feature = "ktx"))]
            Some("ktx" | "ktx2") => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "saving .ktx and .ktx2 files requires the ktx Cargo feature",
            )),
            _ => Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the file name has to end in .dds, .ktx or .ktx2",
            )),
        }
    }

    /// Writes the texture to disk as a `.ktx2` file with its levels supercompressed as asked,
    /// whatever the name ends in.
    ///
    /// # Errors
    ///
    /// A texture that is not whole, or a level that could not be supercompressed, as an error
    /// of the kind `InvalidInput`; and the error writing the file.
    #[cfg(all(feature = "std", feature = "ktx"))]
    pub fn save_ktx2(
        &self,
        path: impl AsRef<Path>,
        supercompression: ktx::Supercompression,
    ) -> std::io::Result<()> {
        let file = ktx::write_ktx2_with(self, supercompression).ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                if self.is_valid() {
                    "supercompressing the texture's levels failed"
                } else {
                    "the texture's levels are not the sizes its format and size need"
                },
            )
        })?;
        std::fs::write(path, file)
    }

    /// Decodes the first image of `level` into an 8-bit RGBA [`Image`] using
    /// [`Bc1ApproxMode::Ideal`] for BC1–BC3, supporting both LDR BC formats and uncompressed
    /// `Rgba8`, `Srgba8`, `Bgra8`, `R8` and `Rg8`. Returns `None` for HDR formats (`Bc6h*`,
    /// `Rgba16F`) or out-of-range levels.
    #[must_use]
    pub fn decode_mip(&self, level: usize) -> Option<Image> {
        self.unpack_level(level, Bc1ApproxMode::Ideal)
    }

    /// Decodes the first image of `level` into an [`HdrImage`], supporting `Bc6hUnsigned`,
    /// `Bc6hSigned` and uncompressed `Rgba16F`. Returns `None` for LDR formats or out-of-range
    /// levels.
    #[must_use]
    pub fn decode_hdr_mip(&self, level: usize) -> Option<HdrImage> {
        self.unpack_level_hdr(level)
    }

    /// Unpacks a level of a BC6H or `Rgba16F` texture to an HDR image of its size: the
    /// first image of the level, for a texture with several ([`Texture::unpack_image_hdr`]
    /// for the others). None for the other formats and for a level that is not there or not
    /// whole.
    #[must_use]
    pub fn unpack_level_hdr(&self, level: usize) -> Option<HdrImage> {
        self.unpack_image_hdr(level, 0)
    }

    /// Unpacks one image of a level of a BC6H or `Rgba16F` texture ([`Texture::image`] says how
    /// they are counted) to an HDR image of its size. None for the other formats and for an
    /// image that is not there.
    #[must_use]
    pub fn unpack_image_hdr(&self, level: usize, index: usize) -> Option<HdrImage> {
        if self.format == TextureFormat::Rgba16F {
            let bytes = self.image(level, index)?;
            let (width, height) = self.level_size(level);
            let mut image = HdrImage::try_new(width, height)?;
            for (dst, px) in image.pixels.iter_mut().zip(bytes.as_chunks::<8>().0) {
                *dst = [
                    u16::from_le_bytes([px[0], px[1]]),
                    u16::from_le_bytes([px[2], px[3]]),
                    u16::from_le_bytes([px[4], px[5]]),
                ];
            }
            return Some(image);
        }
        let is_signed = match self.format {
            TextureFormat::Bc6hUnsigned => false,
            TextureFormat::Bc6hSigned => true,
            _ => return None,
        };
        let blocks = self.image(level, index)?;
        let (width, height) = self.level_size(level);
        let blocks_x = width.div_ceil(4);
        let mut image = HdrImage::try_new(width, height)?;
        for (i, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
            let pixels = bc6h::unpack_bc6h_half(block, is_signed);
            let (bx, by) = (i as u32 % blocks_x, i as u32 / blocks_x);
            for y in 0..4 {
                for x in 0..4 {
                    let (px, py) = (bx * 4 + x, by * 4 + y);
                    if px < width && py < height {
                        image.pixels[px as usize + py as usize * width as usize] =
                            pixels[(y * 4 + x) as usize];
                    }
                }
            }
        }
        Some(image)
    }

    /// Unpacks a level to an image of its size: the first image of the level, for a texture
    /// with several ([`Texture::unpack_image`] for the others). None for the HDR formats (see
    /// [`Texture::unpack_level_hdr`]), for a level that is not there or not whole, and for a BC7
    /// block of no mode. BC4 / `R8` unpack to red and BC5 / `Rg8` to red and green, on black
    /// (for signed `Bc4Signed` / `Bc5Signed`, biased by `+128` into `[0, 255]`; see
    /// [`Texture::unpack_level_bc4_signed`] and [`Texture::unpack_level_bc5_signed`] for raw
    /// `i8` values).
    #[must_use]
    pub fn unpack_level(&self, level: usize, bc1_mode: Bc1ApproxMode) -> Option<Image> {
        self.unpack_image(level, 0, bc1_mode)
    }

    /// Unpacks one image of a level ([`Texture::image`] says how they are counted) to an image
    /// of its size. None for the HDR formats, for an image that is not there, and for a BC7
    /// block of no mode.
    #[must_use]
    pub fn unpack_image(
        &self,
        level: usize,
        index: usize,
        bc1_mode: Bc1ApproxMode,
    ) -> Option<Image> {
        let blocks = self.image(level, index)?;
        let (width, height) = self.level_size(level);
        match self.format {
            TextureFormat::Rgba8 | TextureFormat::Srgba8 => {
                return Image::from_rgba8(width, height, blocks);
            }
            TextureFormat::Bgra8 => {
                let mut img = Image::try_new(width, height)?;
                for (dst, px) in img.pixels.iter_mut().zip(blocks.as_chunks::<4>().0) {
                    *dst = [px[2], px[1], px[0], px[3]];
                }
                return Some(img);
            }
            TextureFormat::R8 => {
                let mut img = Image::try_new(width, height)?;
                for (dst, &r) in img.pixels.iter_mut().zip(blocks) {
                    *dst = [r, 0, 0, 255];
                }
                return Some(img);
            }
            TextureFormat::Rg8 => {
                let mut img = Image::try_new(width, height)?;
                for (dst, px) in img.pixels.iter_mut().zip(blocks.as_chunks::<2>().0) {
                    *dst = [px[0], px[1], 0, 255];
                }
                return Some(img);
            }
            TextureFormat::Rgba16F | TextureFormat::Bc6hUnsigned | TextureFormat::Bc6hSigned => {
                return None;
            }
            _ => {}
        }
        let (blocks_x, blocks_y) = (width.div_ceil(4), height.div_ceil(4));
        let (padded_w, padded_h) = (blocks_x.checked_mul(4)?, blocks_y.checked_mul(4)?);
        let mut whole = Image::try_new(padded_w, padded_h)?;
        for (i, block) in blocks
            .chunks_exact(self.format.bytes_per_block())
            .enumerate()
        {
            let mut pixels = [[0u8, 0, 0, 255]; 16];
            match self.format {
                TextureFormat::Bc1 => {
                    rgbcx::unpack_bc1(block.try_into().ok()?, &mut pixels, true, bc1_mode);
                }
                TextureFormat::Bc2 => {
                    bc2::unpack_bc2(block.try_into().ok()?, &mut pixels, bc1_mode);
                }
                TextureFormat::Bc3 => {
                    rgbcx::unpack_bc3(block.try_into().ok()?, &mut pixels, bc1_mode);
                }
                TextureFormat::Bc4 => {
                    rgbcx::unpack_bc4(block.try_into().ok()?, pixels.as_flattened_mut(), 4);
                }
                TextureFormat::Bc4Signed => {
                    let mut signed = [0i8; 16];
                    rgbcx::unpack_bc4s(block.try_into().ok()?, &mut signed, 1);
                    for (dst, &s) in pixels.iter_mut().zip(&signed) {
                        dst[0] = (s as u8).wrapping_add(128);
                    }
                }
                TextureFormat::Bc5 => {
                    rgbcx::unpack_bc5(block.try_into().ok()?, pixels.as_flattened_mut(), 0, 1, 4);
                }
                TextureFormat::Bc5Signed => {
                    let mut signed = [[0i8; 2]; 16];
                    rgbcx::unpack_bc5s(block.try_into().ok()?, signed.as_flattened_mut(), 0, 1, 2);
                    for (dst, &[s0, s1]) in pixels.iter_mut().zip(&signed) {
                        dst[0] = (s0 as u8).wrapping_add(128);
                        dst[1] = (s1 as u8).wrapping_add(128);
                    }
                }
                TextureFormat::Bc7 => {
                    if !bc7decomp::unpack_bc7(block.try_into().ok()?, &mut pixels) {
                        return None;
                    }
                }
                _ => unreachable!("uncompressed and HDR formats handled above"),
            }
            whole.set_block(i as u32 % blocks_x, i as u32 / blocks_x, &pixels);
        }
        whole.crop_dup_borders(width, height);
        Some(whole)
    }

    /// Unpacks the first image of `level` of a [`TextureFormat::Bc4Signed`] texture to `width *
    /// height` signed `i8` texels (`[-128, 127]`).
    #[must_use]
    pub fn unpack_level_bc4_signed(&self, level: usize) -> Option<Vec<i8>> {
        self.unpack_image_bc4_signed(level, 0)
    }

    /// Unpacks image `index` of `level` of a [`TextureFormat::Bc4Signed`] texture to `width *
    /// height` signed `i8` texels (`[-128, 127]`).
    #[must_use]
    pub fn unpack_image_bc4_signed(&self, level: usize, index: usize) -> Option<Vec<i8>> {
        if self.format != TextureFormat::Bc4Signed {
            return None;
        }
        let blocks = self.image(level, index)?;
        let (width, height) = self.level_size(level);
        let count = checked_pixel_count(width, height)?;
        let mut out = vec![0i8; count];
        let blocks_x = width.div_ceil(4);
        for (i, block) in blocks.as_chunks::<8>().0.iter().enumerate() {
            let mut decoded = [0i8; 16];
            rgbcx::unpack_bc4s(block, &mut decoded, 1);
            let (bx, by) = (i as u32 % blocks_x, i as u32 / blocks_x);
            for y in 0..4 {
                for x in 0..4 {
                    let (px, py) = (bx * 4 + x, by * 4 + y);
                    if px < width && py < height {
                        out[px as usize + py as usize * width as usize] =
                            decoded[(y * 4 + x) as usize];
                    }
                }
            }
        }
        Some(out)
    }

    /// Unpacks the first image of `level` of a [`TextureFormat::Bc5Signed`] texture to `width *
    /// height` signed `[i8; 2]` texels (`[-128, 127]`).
    #[must_use]
    pub fn unpack_level_bc5_signed(&self, level: usize) -> Option<Vec<[i8; 2]>> {
        self.unpack_image_bc5_signed(level, 0)
    }

    /// Unpacks image `index` of `level` of a [`TextureFormat::Bc5Signed`] texture to `width *
    /// height` signed `[i8; 2]` texels (`[-128, 127]`).
    #[must_use]
    pub fn unpack_image_bc5_signed(&self, level: usize, index: usize) -> Option<Vec<[i8; 2]>> {
        if self.format != TextureFormat::Bc5Signed {
            return None;
        }
        let blocks = self.image(level, index)?;
        let (width, height) = self.level_size(level);
        let count = checked_pixel_count(width, height)?;
        let mut out = vec![[0i8; 2]; count];
        let blocks_x = width.div_ceil(4);
        for (i, block) in blocks.as_chunks::<16>().0.iter().enumerate() {
            let mut decoded = [[0i8; 2]; 16];
            rgbcx::unpack_bc5s(block, decoded.as_flattened_mut(), 0, 1, 2);
            let (bx, by) = (i as u32 % blocks_x, i as u32 / blocks_x);
            for y in 0..4 {
                for x in 0..4 {
                    let (px, py) = (bx * 4 + x, by * 4 + y);
                    if px < width && py < height {
                        out[px as usize + py as usize * width as usize] =
                            decoded[(y * 4 + x) as usize];
                    }
                }
            }
        }
        Some(out)
    }
}

/// Reads a `.dds`, `.ktx` or `.ktx2` texture from `file`, rejecting textures whose total
/// unpacked block data exceeds `max_bytes`.
///
/// # Errors
///
/// As [`Texture::from_file_bytes_with_limit`].
pub fn read_with_limit(file: &[u8], max_bytes: usize) -> Result<Texture, TextureError> {
    Texture::from_file_bytes_with_limit(file, max_bytes)
}

/// A side of a level: halved for each level, never to nothing. (No side has more than 32
/// levels.)
fn shifted(side: u32, level: usize) -> u32 {
    u32::try_from(level)
        .ok()
        .and_then(|shift| side.checked_shr(shift))
        .unwrap_or(0)
        .max(1)
}

/// Checked bytes of one image of a level of a texture of this format and size.
pub(crate) fn checked_level_bytes(
    format: TextureFormat,
    width: u32,
    height: u32,
    level: usize,
) -> Option<usize> {
    let w = usize::try_from(shifted(width, level)).ok()?;
    let h = usize::try_from(shifted(height, level)).ok()?;
    if let Some(bpp) = format.bytes_per_pixel() {
        w.checked_mul(h)?.checked_mul(bpp)
    } else {
        w.div_ceil(4)
            .checked_mul(h.div_ceil(4))?
            .checked_mul(format.bytes_per_block())
    }
}

#[cfg(test)]
pub(crate) fn level_bytes(format: TextureFormat, width: u32, height: u32, level: usize) -> usize {
    checked_level_bytes(format, width, height, level).unwrap_or(usize::MAX)
}

/// How several images make one texture ([`compress_many`], [`compress_hdr_many`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Layout {
    /// A texture array: each image is a layer.
    Array,
    /// A cube map: six square images, its faces in the order +X, -X, +Y, -Y, +Z, -Z. Twelve
    /// images or more (six for each) make an array of cube maps.
    Cube,
    /// A volume texture: each image is a slice, from the front. Its mip levels halve the number
    /// of slices as well as their size.
    Volume,
}

/// What a set of images of one size says about the texture they make: its depth, its layers and
/// whether it is a cube map. None when they cannot make one.
fn shape_of(layout: Layout, count: usize, width: u32, height: u32) -> Option<(u32, u32, bool)> {
    let count = u32::try_from(count).ok().filter(|&count| count != 0)?;
    match layout {
        Layout::Array => Some((0, count, false)),
        Layout::Cube if count % 6 == 0 && width == height => {
            Some((0, if count == 6 { 0 } else { count / 6 }, true))
        }
        Layout::Cube => None,
        Layout::Volume => Some((count, 0, false)),
    }
}

fn compress_single_impl(
    image: &Image,
    params: &RdoBcParams,
    mipmaps: bool,
    filter: Option<MipFilter>,
) -> Option<Texture> {
    let count = checked_pixel_count(image.width, image.height)?;
    if count == 0 || image.pixels.len() != count {
        return None;
    }
    let mut encoder = RdoBcEncoder::new();
    let mut levels = Vec::new();
    let mut level_image;
    let mut current = image;
    loop {
        encoder.init(current, params);
        encoder.encode().ok()?;
        levels.push(encoder.take_blocks());
        if !mipmaps || (current.width == 1 && current.height == 1) {
            break;
        }
        level_image = match filter {
            Some(f) => current.half_filtered(f),
            None => current.half(),
        };
        current = &level_image;
    }
    Some(Texture::new(
        params.format.into(),
        image.width,
        image.height,
        levels,
    ))
}

/// Packs an image into a texture with the image encoder ([`RdoBcEncoder`]): the format, the
/// quality, the rate-distortion pass and the threads are all in the settings. With `mipmaps`,
/// every level down to one pixel is made from the one before by averaging and packed the same
/// way. None for an image with no pixels or invalid settings.
#[must_use]
pub fn compress(image: &Image, params: &RdoBcParams, mipmaps: bool) -> Option<Texture> {
    compress_single_impl(image, params, mipmaps, None)
}

/// Packs an image into a full mipmapped texture down to `1×1`, generating each mip level with
/// `filter` ([`MipFilter::Box`], [`MipFilter::SrgbLinear`], [`MipFilter::AlphaWeighted`], or
/// [`MipFilter::NormalMap`]). None for an image with no pixels or invalid settings.
#[must_use]
pub fn compress_with_mip_filter(
    image: &Image,
    params: &RdoBcParams,
    filter: MipFilter,
) -> Option<Texture> {
    compress_single_impl(image, params, true, Some(filter))
}

/// Packs an image into a full mipmapped [`Texture`] of `format`, generating the mip chain with
/// [`Image::generate_mips_with_options`] (including optional alpha-test coverage preservation)
/// and encoding each level via [`RdoBcEncoder`].
///
/// # Errors
///
/// Returns [`EncodeError`] if `image` has no pixels, its dimensions do not match `image.pixels`,
/// or `params` contains an invalid channel or mode mask.
pub fn compress_with_mip_options(
    image: &Image,
    format: BlockFormat,
    params: &RdoBcParams,
    mip_options: MipOptions,
) -> Result<Texture, EncodeError> {
    let count = checked_pixel_count(image.width, image.height).ok_or(EncodeError::NoImage)?;
    if count == 0 || image.pixels.len() != count {
        return Err(EncodeError::NoImage);
    }
    let mips = image.generate_mips_with_options(mip_options);
    if mips.is_empty() {
        return Err(EncodeError::NoImage);
    }
    let mut local_params = *params;
    local_params.format = format;
    let mut encoder = RdoBcEncoder::new();
    let mut levels = Vec::with_capacity(mips.len());
    for mip in &mips {
        encoder.init(mip, &local_params);
        encoder.encode()?;
        levels.push(encoder.take_blocks());
    }
    Ok(Texture::new(
        format.into(),
        image.width,
        image.height,
        levels,
    ))
}

/// Encodes a tangent-space normal map [`Image`] into an unsigned [`TextureFormat::Bc5`] or
/// signed [`TextureFormat::Bc5Signed`] [`Texture`], using [`MipFilter::NormalMap`] when
/// `generate_mips` is `true` and [`rgbcx::encode_bc5_normal`] / [`rgbcx::encode_bc5s_normal`]
/// across all available worker threads.
#[must_use]
pub fn compress_normal_map(image: &Image, generate_mips: bool, signed: bool) -> Texture {
    let format = if signed {
        TextureFormat::Bc5Signed
    } else {
        TextureFormat::Bc5
    };
    let valid = image.width != 0
        && image.height != 0
        && checked_pixel_count(image.width, image.height) == Some(image.pixels.len());
    if !valid {
        return Texture::new(format, image.width, image.height, Vec::new());
    }

    let encode_level = |lvl: &Image| -> Vec<u8> {
        let blocks_x = lvl.width.div_ceil(4) as usize;
        let blocks_y = lvl.height.div_ceil(4) as usize;
        let mut packed = vec![0u8; blocks_x * blocks_y * 16];
        let rows: Vec<(u32, &mut [u8])> = packed
            .chunks_exact_mut(blocks_x * 16)
            .enumerate()
            .map(|(by, row)| (by as u32, row))
            .collect();
        let (w, h) = (lvl.width, lvl.height);
        parallel::for_each(rows, parallel::worker_count(0), |(by, row)| {
            for (bx, block) in row.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                if signed {
                    let mut tile = [[0i8; 2]; 16];
                    for y in 0..4u32 {
                        let py = (by * 4 + y).min(h - 1);
                        for x in 0..4u32 {
                            let px = (bx as u32 * 4 + x).min(w - 1);
                            let rgba = lvl.pixel(px, py);
                            let to_snorm = |c: u8| -> i8 {
                                let f = (f32::from(c) * (2.0 / 255.0) - 1.0) * 127.0;
                                let r = if f >= 0.0 { f + 0.5 } else { f - 0.5 };
                                r.clamp(-127.0, 127.0) as i8
                            };
                            tile[(y * 4 + x) as usize] = [to_snorm(rgba[0]), to_snorm(rgba[1])];
                        }
                    }
                    rgbcx::encode_bc5s_normal(block, tile.as_flattened(), 0, 1);
                } else {
                    let mut tile = [[0u8; 2]; 16];
                    for y in 0..4u32 {
                        let py = (by * 4 + y).min(h - 1);
                        for x in 0..4u32 {
                            let px = (bx as u32 * 4 + x).min(w - 1);
                            let rgba = lvl.pixel(px, py);
                            tile[(y * 4 + x) as usize] = [rgba[0], rgba[1]];
                        }
                    }
                    rgbcx::encode_bc5_normal(block, tile.as_flattened(), 0, 1);
                }
            }
        });
        packed
    };

    let mut levels = Vec::new();
    levels.push(encode_level(image));
    if generate_mips {
        let mut cur = image.clone();
        while cur.width > 1 || cur.height > 1 {
            cur = cur.half_filtered(MipFilter::NormalMap);
            levels.push(encode_level(&cur));
        }
    }
    Texture::new(format, image.width, image.height, levels)
}

fn encode_image_slice(images: &[Image], params: &RdoBcParams) -> Option<Vec<u8>> {
    let total_workers = parallel::worker_count(params.threads);
    if images.len() <= 1 || total_workers <= 1 {
        let mut encoder = RdoBcEncoder::new();
        let mut level = Vec::new();
        for image in images {
            encoder.init(image, params);
            encoder.encode().ok()?;
            level.extend_from_slice(encoder.blocks());
        }
        return Some(level);
    }

    // Warm up static encoder lookup tables once before spawning parallel workers.
    let _ = RdoBcEncoder::new();
    let outer_workers = total_workers.min(images.len());
    let inner_threads = (total_workers / outer_workers).max(1) as u32;
    let mut slots: Vec<Option<Vec<u8>>> = vec![None; images.len()];
    let jobs: Vec<(&Image, &mut Option<Vec<u8>>)> = images.iter().zip(slots.iter_mut()).collect();
    parallel::for_each(jobs, outer_workers, |(image, slot)| {
        let mut local_params = *params;
        local_params.threads = inner_threads;
        let mut encoder = RdoBcEncoder::new();
        encoder.init(image, &local_params);
        if encoder.encode().is_ok() {
            *slot = Some(encoder.into_blocks());
        }
    });

    let mut total_bytes = 0usize;
    for part in &slots {
        total_bytes = total_bytes.checked_add(part.as_ref()?.len())?;
    }
    let mut level = Vec::with_capacity(total_bytes);
    for part in slots {
        level.extend_from_slice(&part?);
    }
    Some(level)
}

fn compress_many_impl(
    images: &[Image],
    layout: Layout,
    params: &RdoBcParams,
    mipmaps: bool,
    filter: Option<MipFilter>,
) -> Option<Texture> {
    let first = images.first()?;
    let (width, height) = (first.width, first.height);
    let pixel_count = checked_pixel_count(width, height)?;
    if pixel_count == 0
        || images.iter().any(|image| {
            image.width != width || image.height != height || image.pixels.len() != pixel_count
        })
    {
        return None;
    }
    let (depth, layers, cube) = shape_of(layout, images.len(), width, height)?;
    let mut levels = Vec::new();
    let mut current = images.to_vec();
    loop {
        levels.push(encode_image_slice(&current, params)?);
        if !mipmaps
            || (current[0].width == 1
                && current[0].height == 1
                && (layout != Layout::Volume || current.len() == 1))
        {
            break;
        }
        current = match (layout == Layout::Volume, filter) {
            (true, Some(f)) => Image::half_volume_filtered(&current, f).ok()?,
            (true, None) => Image::half_volume(&current).ok()?,
            (false, Some(f)) => current.iter().map(|img| img.half_filtered(f)).collect(),
            (false, None) => current.iter().map(Image::half).collect(),
        };
    }
    Some(Texture {
        format: params.format.into(),
        srgb: false,
        width,
        height,
        depth,
        layers,
        cube,
        levels,
    })
}

/// Packs several images of one size into one texture: the layers of an array, the faces of a
/// cube map or the slices of a volume texture, as `layout` says. Each image is packed as
/// [`compress`] packs one (parallelizing across layers and faces when threads allow), and with
/// `mipmaps` every level down to one pixel is made the same way (for a volume texture, from two
/// slices of the level before at a time).
///
/// None for no images, images that are not all one size, and for a cube map faces that are not
/// square or not six to a cube.
#[must_use]
pub fn compress_many(
    images: &[Image],
    layout: Layout,
    params: &RdoBcParams,
    mipmaps: bool,
) -> Option<Texture> {
    compress_many_impl(images, layout, params, mipmaps, None)
}

/// Packs several images of one size into a full mipmapped array, cube map or volume texture,
/// downsampling each mip level with `filter` ([`MipFilter`]).
#[must_use]
pub fn compress_many_with_mip_filter(
    images: &[Image],
    layout: Layout,
    params: &RdoBcParams,
    filter: MipFilter,
) -> Option<Texture> {
    compress_many_impl(images, layout, params, true, Some(filter))
}

/// Packs a single-channel signed `i8` image (`width * height` texels in `[-128, 127]`) into a
/// [`TextureFormat::Bc4Signed`] (`BC4_SNORM`) texture using [`rgbcx::encode_bc4s_hq`].
#[must_use]
pub fn compress_bc4_signed(
    width: u32,
    height: u32,
    values: &[i8],
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    let count = checked_pixel_count(width, height)?;
    if count == 0 || values.len() != count {
        return None;
    }
    let mut levels = Vec::new();
    let (mut cur_w, mut cur_h) = (width, height);
    let mut cur_vals = values.to_vec();
    loop {
        let blocks_x = cur_w.div_ceil(4) as usize;
        let blocks_y = cur_h.div_ceil(4) as usize;
        let byte_len = blocks_x.checked_mul(blocks_y)?.checked_mul(8)?;
        let mut packed = vec![0u8; byte_len];
        let rows: Vec<(u32, &mut [u8])> = packed
            .chunks_exact_mut(blocks_x * 8)
            .enumerate()
            .map(|(by, row)| (by as u32, row))
            .collect();
        let (w, h, slice) = (cur_w, cur_h, &cur_vals[..]);
        parallel::for_each(rows, parallel::worker_count(threads), |(by, row)| {
            for (bx, block) in row.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let mut tile = [0i8; 16];
                for y in 0..4u32 {
                    let py = (by * 4 + y).min(h - 1) as usize;
                    for x in 0..4u32 {
                        let px = (bx as u32 * 4 + x).min(w - 1) as usize;
                        tile[(y * 4 + x) as usize] = slice[px + py * w as usize];
                    }
                }
                rgbcx::encode_bc4s_hq(
                    block,
                    &tile,
                    1,
                    rgbcx::BC4_DEFAULT_SEARCH_RAD,
                    rgbcx::BC4_USE_ALL_MODES,
                    None,
                );
            }
        });
        levels.push(packed);
        if !mipmaps || (cur_w == 1 && cur_h == 1) {
            break;
        }
        let (next_w, next_h) = ((cur_w / 2).max(1), (cur_h / 2).max(1));
        let mut next = vec![0i8; (next_w as usize) * (next_h as usize)];
        for y in 0..next_h {
            let y0 = (y * 2).min(cur_h - 1) as usize;
            let y1 = (y * 2 + 1).min(cur_h - 1) as usize;
            for x in 0..next_w {
                let x0 = (x * 2).min(cur_w - 1) as usize;
                let x1 = (x * 2 + 1).min(cur_w - 1) as usize;
                let sum = i32::from(cur_vals[x0 + y0 * cur_w as usize])
                    + i32::from(cur_vals[x1 + y0 * cur_w as usize])
                    + i32::from(cur_vals[x0 + y1 * cur_w as usize])
                    + i32::from(cur_vals[x1 + y1 * cur_w as usize]);
                let rounded = if sum >= 0 {
                    (sum + 2) / 4
                } else {
                    (sum - 2) / 4
                };
                next[x as usize + y as usize * next_w as usize] = rounded as i8;
            }
        }
        cur_w = next_w;
        cur_h = next_h;
        cur_vals = next;
    }
    Some(Texture::new(
        TextureFormat::Bc4Signed,
        width,
        height,
        levels,
    ))
}

/// Packs a two-channel signed `[i8; 2]` image (`width * height` texels in `[-128, 127]`) into a
/// [`TextureFormat::Bc5Signed`] (`BC5_SNORM`) texture using [`rgbcx::encode_bc5s_hq`].
#[must_use]
pub fn compress_bc5_signed(
    width: u32,
    height: u32,
    values: &[[i8; 2]],
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    let count = checked_pixel_count(width, height)?;
    if count == 0 || values.len() != count {
        return None;
    }
    let mut levels = Vec::new();
    let (mut cur_w, mut cur_h) = (width, height);
    let mut cur_vals = values.to_vec();
    loop {
        let blocks_x = cur_w.div_ceil(4) as usize;
        let blocks_y = cur_h.div_ceil(4) as usize;
        let byte_len = blocks_x.checked_mul(blocks_y)?.checked_mul(16)?;
        let mut packed = vec![0u8; byte_len];
        let rows: Vec<(u32, &mut [u8])> = packed
            .chunks_exact_mut(blocks_x * 16)
            .enumerate()
            .map(|(by, row)| (by as u32, row))
            .collect();
        let (w, h, slice) = (cur_w, cur_h, &cur_vals[..]);
        parallel::for_each(rows, parallel::worker_count(threads), |(by, row)| {
            for (bx, block) in row.as_chunks_mut::<16>().0.iter_mut().enumerate() {
                let mut tile = [[0i8; 2]; 16];
                for y in 0..4u32 {
                    let py = (by * 4 + y).min(h - 1) as usize;
                    for x in 0..4u32 {
                        let px = (bx as u32 * 4 + x).min(w - 1) as usize;
                        tile[(y * 4 + x) as usize] = slice[px + py * w as usize];
                    }
                }
                rgbcx::encode_bc5s_hq(
                    block,
                    tile.as_flattened(),
                    0,
                    1,
                    2,
                    rgbcx::BC4_DEFAULT_SEARCH_RAD,
                    rgbcx::BC4_USE_ALL_MODES,
                );
            }
        });
        levels.push(packed);
        if !mipmaps || (cur_w == 1 && cur_h == 1) {
            break;
        }
        let (next_w, next_h) = ((cur_w / 2).max(1), (cur_h / 2).max(1));
        let mut next = vec![[0i8; 2]; (next_w as usize) * (next_h as usize)];
        for y in 0..next_h {
            let y0 = (y * 2).min(cur_h - 1) as usize;
            let y1 = (y * 2 + 1).min(cur_h - 1) as usize;
            for x in 0..next_w {
                let x0 = (x * 2).min(cur_w - 1) as usize;
                let x1 = (x * 2 + 1).min(cur_w - 1) as usize;
                let mut px = [0i8; 2];
                for c in 0..2 {
                    let sum = i32::from(cur_vals[x0 + y0 * cur_w as usize][c])
                        + i32::from(cur_vals[x1 + y0 * cur_w as usize][c])
                        + i32::from(cur_vals[x0 + y1 * cur_w as usize][c])
                        + i32::from(cur_vals[x1 + y1 * cur_w as usize][c]);
                    let rounded = if sum >= 0 {
                        (sum + 2) / 4
                    } else {
                        (sum - 2) / 4
                    };
                    px[c] = rounded as i8;
                }
                next[x as usize + y as usize * next_w as usize] = px;
            }
        }
        cur_w = next_w;
        cur_h = next_h;
        cur_vals = next;
    }
    Some(Texture::new(
        TextureFormat::Bc5Signed,
        width,
        height,
        levels,
    ))
}

/// Rate-distortion optimisation settings for BC6H HDR textures ([`compress_hdr_rdo`],
/// [`compress_hdr_many_rdo`], [`compress_hdr_signed_rdo`], [`compress_hdr_thorough_rdo`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrRdoParams {
    /// Weight of bits against perceptual HDR distortion (`0.0` leaves the blocks unchanged;
    /// values from `0.5` to `4.0` trade slight error for substantially smaller supercompressed
    /// `.ktx2` files).
    pub lambda: f32,
    /// Number of bytes the pass looks back for LZ matches (at least 16; default `256`).
    pub lookback_window_size: u32,
    /// Maximum factor by which a smooth block's error is scaled up (`>= 1.0`).
    pub smooth_block_max_mse_scale: f32,
    /// Perceptual standard deviation under which a block counts as smooth (default `18.0`).
    pub max_smooth_block_std_dev: f32,
    /// Maximum allowed RMS error increase ratio (default `10.0`).
    pub max_allowed_rms_increase_ratio: f32,
    /// Try injecting a second non-overlapping match into a block (default `true`).
    pub try_two_matches: bool,
    /// Allow matches to land at a different offset in the block (default `false`; much slower).
    pub allow_relative_movement: bool,
    /// Detect large ultrasmooth HDR regions and protect them from RDO artifacts (default `true`).
    pub ultrasmooth_block_handling: bool,
    /// Number of independent RDO strips for images of 4,096 blocks or more (default `128`,
    /// clamped to `256`).
    pub max_threads: u32,
}

impl Default for HdrRdoParams {
    fn default() -> Self {
        Self::new(1.0)
    }
}

impl HdrRdoParams {
    /// HDR RDO settings with the given `lambda` and conservative defaults.
    #[must_use]
    pub fn new(lambda: f32) -> Self {
        let t = if lambda > 0.0 {
            (lambda / 4.0).clamp(0.0, 1.0)
        } else {
            0.0
        };
        HdrRdoParams {
            lambda,
            lookback_window_size: 256,
            smooth_block_max_mse_scale: 15.0 + 35.0 * t,
            max_smooth_block_std_dev: 18.0,
            max_allowed_rms_increase_ratio: 10.0,
            try_two_matches: true,
            allow_relative_movement: false,
            ultrasmooth_block_handling: true,
            max_threads: 128,
        }
    }
}

/// Which packer of BC6H, and so which kind of block.
#[derive(Clone, Copy)]
enum HdrPacker<'a> {
    /// Unsigned, by the port of Intel's encoder.
    Unsigned(&'a Bc6hEncSettings),
    /// Unsigned, by the thorough DirectXTex encoder (`bc6h_enc::encode_bc6hu`).
    UnsignedThorough,
    /// Signed, by the port of `bc6h_enc` (`bc6h_enc::encode_bc6hs`).
    Signed,
}

impl HdrPacker<'_> {
    fn is_signed(self) -> bool {
        matches!(self, HdrPacker::Signed)
    }
}

#[inline]
fn bc6h_has_valid_mode(block: &[u8; 16]) -> bool {
    let low5 = block[0] & 0x1f;
    low5 & 2 == 0 || !matches!(low5, 0x13 | 0x17 | 0x1b | 0x1f)
}

fn compute_hdr_ultrasmooth_scales(image: &HdrImage, blocks_x: u32, blocks_y: u32) -> Vec<f32> {
    const ULTRASMOOTH_STD_DEV_THRESHOLD: f32 = 2.9;
    const DARK_THRESHOLD: f32 = 12.0;
    const BRIGHT_THRESHOLD: f32 = 920.0;

    let total_blocks = blocks_x * blocks_y;
    let mut vis = BlockMask {
        width: blocks_x as i32,
        height: blocks_y as i32,
        values: vec![0u8; total_blocks as usize],
    };
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let block_pixels = image.get_block(bx, by);
            let mut y_sum = 0.0f32;
            for &px in &block_pixels {
                y_sum += ert::hdr_perceptual_luma(px);
            }
            let max_std_dev = ert::compute_hdr_block_max_std_dev(&block_pixels, 4, 4);
            let mut yl = (max_std_dev / ULTRASMOOTH_STD_DEV_THRESHOLD).clamp(0.0, 1.0);
            yl *= yl;
            let y_avg = y_sum * (1.0 / 16.0);
            if !(DARK_THRESHOLD..BRIGHT_THRESHOLD).contains(&y_avg) {
                yl = 1.0;
            }
            let k = ((yl * 255.0 + 0.5) as i32).clamp(0, 255) as u8;
            vis.values[(bx + by * blocks_x) as usize] = k;
        }
    }
    finalize_block_mse_scales(vis, total_blocks, false)
}

#[allow(clippy::neg_cmp_op_on_partial_ord)]
fn postprocess_hdr_rdo(
    blocks: &mut [u8],
    image: &HdrImage,
    is_signed: bool,
    rdo: &HdrRdoParams,
    threads: u32,
) {
    const MIN_RDO_MULTITHREADING_BLOCKS: u32 = 4096;
    if !(rdo.lambda > 0.0) {
        return;
    }
    let blocks_x = image.width.div_ceil(4);
    let blocks_y = image.height.div_ceil(4);
    let Some(total_blocks) = blocks_x.checked_mul(blocks_y) else {
        return;
    };
    if total_blocks <= 1 {
        return;
    }

    let mut block_pixels: Vec<RgbHalf> = Vec::with_capacity(total_blocks as usize * 16);
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            block_pixels.extend_from_slice(&image.get_block(bx, by));
        }
    }

    let mut ert_p = ReduceEntropyParams::new();
    ert_p.lambda = rdo.lambda;
    ert_p.lookback_window_size = rdo.lookback_window_size.max(16);
    ert_p.smooth_block_max_mse_scale = rdo.smooth_block_max_mse_scale;
    ert_p.max_smooth_block_std_dev = rdo.max_smooth_block_std_dev;
    ert_p.max_allowed_rms_increase_ratio = rdo.max_allowed_rms_increase_ratio;
    ert_p.try_two_matches = rdo.try_two_matches;
    ert_p.allow_relative_movement = rdo.allow_relative_movement;
    ert_p.skip_zero_mse_blocks = false;
    ert_p.color_weights = [1, 1, 1, 0];

    let scales_buf = if rdo.ultrasmooth_block_handling {
        let mut scales = compute_hdr_ultrasmooth_scales(image, blocks_x, blocks_y);
        let factor = rdo.lambda.min(3.0);
        for s in &mut scales {
            if *s > 0.0 {
                *s = (*s * factor).max(ert_p.smooth_block_max_mse_scale);
            }
        }
        Some(scales)
    } else {
        None
    };

    let strip_count = if rdo.max_threads > 1 && total_blocks >= MIN_RDO_MULTITHREADING_BLOCKS {
        rdo.max_threads.min(total_blocks).min(256)
    } else {
        1
    };

    let mut strips: Vec<(usize, usize)> = Vec::with_capacity(strip_count as usize);
    let (mut remaining, mut cur_idx) = (total_blocks, 0u32);
    for p in 0..strip_count {
        let count = if p == strip_count - 1 {
            remaining
        } else {
            total_blocks / strip_count
        };
        strips.push((cur_idx as usize, count as usize));
        cur_idx += count;
        remaining -= count;
    }

    let mut jobs: Vec<(usize, usize, &mut [u8])> = Vec::with_capacity(strips.len());
    let mut rest = blocks;
    for &(first_block, num_blocks) in &strips {
        let (strip, after) = rest.split_at_mut(num_blocks * 16);
        rest = after;
        if num_blocks != 0 {
            jobs.push((first_block, num_blocks, strip));
        }
    }

    let scales_ref = scales_buf.as_deref();
    let block_pixels_ref = &block_pixels[..];
    parallel::for_each(
        jobs,
        parallel::worker_count(threads),
        |(first_block, num_blocks, strip)| {
            let mut modified = 0u32;
            let pixels = &block_pixels_ref[16 * first_block..16 * (first_block + num_blocks)];
            let scales = scales_ref.map(|s| &s[first_block..first_block + num_blocks]);
            let _ = ert::reduce_entropy_hdr(
                strip,
                num_blocks as u32,
                16,
                16,
                4,
                4,
                pixels,
                &ert_p,
                &mut modified,
                |block, out_pixels, _| {
                    let Ok(arr) = <&[u8; 16]>::try_from(block) else {
                        return false;
                    };
                    if !bc6h_has_valid_mode(arr) {
                        return false;
                    }
                    let decoded = bc6h::unpack_bc6h_half(arr, is_signed);
                    out_pixels.copy_from_slice(&decoded);
                    true
                },
                scales,
            );
        },
    );
}

/// Packs an HDR image to BC6H blocks, in rows, optionally running HDR RDO afterwards.
fn pack_hdr_image(
    image: &HdrImage,
    packer: HdrPacker,
    rdo: Option<&HdrRdoParams>,
    threads: u32,
) -> Option<Vec<u8>> {
    let blocks_x = image.width.div_ceil(4) as usize;
    let blocks_y = image.height.div_ceil(4) as usize;
    let byte_len = blocks_x.checked_mul(blocks_y)?.checked_mul(16)?;
    let mut blocks = Vec::new();
    blocks.try_reserve_exact(byte_len).ok()?;
    blocks.resize(byte_len, 0);
    let rows: Vec<(u32, &mut [u8])> = blocks
        .chunks_exact_mut(blocks_x * 16)
        .enumerate()
        .map(|(by, row)| (by as u32, row))
        .collect();
    parallel::for_each(rows, parallel::worker_count(threads), |(by, row)| {
        for (bx, block) in row.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let pixels = image.get_block(bx as u32, by);
            match packer {
                HdrPacker::Unsigned(settings) => {
                    bc6h::compress_block_bc6h(block, &pixels, settings);
                }
                HdrPacker::UnsignedThorough => {
                    let floats = pixels.map(|pixel| {
                        [
                            bc6h::half_to_float(pixel[0]),
                            bc6h::half_to_float(pixel[1]),
                            bc6h::half_to_float(pixel[2]),
                            1.0,
                        ]
                    });
                    bc6h_enc::encode_bc6hu(block, &floats);
                }
                HdrPacker::Signed => {
                    let floats = pixels.map(|pixel| {
                        [
                            bc6h::half_to_float(pixel[0]),
                            bc6h::half_to_float(pixel[1]),
                            bc6h::half_to_float(pixel[2]),
                            1.0,
                        ]
                    });
                    bc6h_enc::encode_bc6hs(block, &floats);
                }
            }
        }
    });
    if let Some(rdo_params) = rdo {
        postprocess_hdr_rdo(&mut blocks, image, packer.is_signed(), rdo_params, threads);
    }
    Some(blocks)
}

/// An HDR image with what the kind of BC6H cannot hold brought into range: infinity and
/// not-a-number become the largest half (of their sign), and for the unsigned kind a negative
/// half becomes 0.
fn in_range(image: &HdrImage, packer: HdrPacker) -> HdrImage {
    let mut image = image.clone();
    let is_unsigned = !packer.is_signed();
    for value in image.pixels.as_flattened_mut() {
        *value = if is_unsigned && *value & 0x8000 != 0 {
            0
        } else {
            (*value & 0x8000) | (*value & 0x7fff).min(0x7bff)
        };
    }
    image
}

/// Packs HDR images of one size into a BC6H texture: one image by itself (no `layout`), or
/// several as an array, a cube map or a volume.
fn compress_hdr_with(
    images: &[HdrImage],
    layout: Option<Layout>,
    packer: HdrPacker,
    rdo: Option<&HdrRdoParams>,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    let first = images.first()?;
    let (width, height) = (first.width, first.height);
    let pixel_count = checked_pixel_count(width, height)?;
    if pixel_count == 0
        || images.iter().any(|image| {
            image.width != width || image.height != height || image.pixels.len() != pixel_count
        })
    {
        return None;
    }
    let (depth, layers, cube) = match layout {
        Some(layout) => shape_of(layout, images.len(), width, height)?,
        None => (0, 0, false),
    };
    let volume = layout == Some(Layout::Volume);
    let total_workers = parallel::worker_count(threads);
    let mut levels = Vec::new();
    let mut current: Vec<HdrImage> = images.iter().map(|image| in_range(image, packer)).collect();
    loop {
        let level_bytes = if current.len() <= 1 || total_workers <= 1 {
            let mut acc = Vec::new();
            for image in &current {
                acc.extend_from_slice(&pack_hdr_image(image, packer, rdo, threads)?);
            }
            acc
        } else {
            let outer = total_workers.min(current.len());
            let inner = (total_workers / outer).max(1) as u32;
            let mut slots: Vec<Option<Vec<u8>>> = vec![None; current.len()];
            let jobs: Vec<(&HdrImage, &mut Option<Vec<u8>>)> =
                current.iter().zip(slots.iter_mut()).collect();
            parallel::for_each(jobs, outer, |(image, slot)| {
                *slot = pack_hdr_image(image, packer, rdo, inner);
            });
            let mut total = 0usize;
            for part in &slots {
                total = total.checked_add(part.as_ref()?.len())?;
            }
            let mut acc = Vec::with_capacity(total);
            for part in slots {
                acc.extend_from_slice(&part?);
            }
            acc
        };
        levels.push(level_bytes);
        if !mipmaps
            || (current[0].width == 1 && current[0].height == 1 && (!volume || current.len() == 1))
        {
            break;
        }
        current = if volume {
            HdrImage::half_volume(&current).ok()?
        } else {
            current.iter().map(HdrImage::half).collect()
        };
    }
    let format = if packer.is_signed() {
        TextureFormat::Bc6hSigned
    } else {
        TextureFormat::Bc6hUnsigned
    };
    Some(Texture {
        format,
        srgb: false,
        width,
        height,
        depth,
        layers,
        cube,
        levels,
    })
}

/// Packs an HDR image into an unsigned BC6H texture ([`bc6h::compress_block_bc6h`]), on
/// `threads` threads (0 for all the machine has; the blocks do not depend on it). The image is
/// padded to whole blocks by repeating its last column and row. With `mipmaps`, every level
/// down to one pixel is made from the one before by averaging and packed the same way.
///
/// A pixel value the format cannot hold is brought into range first: a negative half becomes
/// 0, and infinity and not-a-number the largest half. None for an image with no pixels.
#[must_use]
pub fn compress_hdr(
    image: &HdrImage,
    settings: &Bc6hEncSettings,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        core::slice::from_ref(image),
        None,
        HdrPacker::Unsigned(settings),
        None,
        mipmaps,
        threads,
    )
}

/// Like [`compress_hdr`], followed by the HDR rate-distortion pass ([`HdrRdoParams`],
/// [`ert::reduce_entropy_hdr`]) on each mip level so supercompressed `.ktx2` files shrink
/// substantially.
#[must_use]
pub fn compress_hdr_rdo(
    image: &HdrImage,
    settings: &Bc6hEncSettings,
    rdo: &HdrRdoParams,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        core::slice::from_ref(image),
        None,
        HdrPacker::Unsigned(settings),
        Some(rdo),
        mipmaps,
        threads,
    )
}

/// Packs several HDR images of one size into one unsigned BC6H texture: the layers of an array,
/// the faces of a cube map or the slices of a volume texture, as `layout` says. Each image is
/// packed as [`compress_hdr`] packs one. None as for [`compress_many`].
#[must_use]
pub fn compress_hdr_many(
    images: &[HdrImage],
    layout: Layout,
    settings: &Bc6hEncSettings,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        images,
        Some(layout),
        HdrPacker::Unsigned(settings),
        None,
        mipmaps,
        threads,
    )
}

/// Like [`compress_hdr_many`], followed by the HDR rate-distortion pass ([`HdrRdoParams`]).
#[must_use]
pub fn compress_hdr_many_rdo(
    images: &[HdrImage],
    layout: Layout,
    settings: &Bc6hEncSettings,
    rdo: &HdrRdoParams,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        images,
        Some(layout),
        HdrPacker::Unsigned(settings),
        Some(rdo),
        mipmaps,
        threads,
    )
}

/// Packs an HDR image into an unsigned BC6H texture using DirectXTex's thorough encoder
/// ([`bc6h_enc::encode_bc6hu`]) instead of Intel's fast profile encoder.
#[must_use]
pub fn compress_hdr_thorough(image: &HdrImage, mipmaps: bool, threads: u32) -> Option<Texture> {
    compress_hdr_with(
        core::slice::from_ref(image),
        None,
        HdrPacker::UnsignedThorough,
        None,
        mipmaps,
        threads,
    )
}

/// Like [`compress_hdr_thorough`], followed by the HDR rate-distortion pass ([`HdrRdoParams`]).
#[must_use]
pub fn compress_hdr_thorough_rdo(
    image: &HdrImage,
    rdo: &HdrRdoParams,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        core::slice::from_ref(image),
        None,
        HdrPacker::UnsignedThorough,
        Some(rdo),
        mipmaps,
        threads,
    )
}

/// Packs several HDR images of one size into one unsigned BC6H texture using
/// [`bc6h_enc::encode_bc6hu`].
#[must_use]
pub fn compress_hdr_many_thorough(
    images: &[HdrImage],
    layout: Layout,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        images,
        Some(layout),
        HdrPacker::UnsignedThorough,
        None,
        mipmaps,
        threads,
    )
}

/// Like [`compress_hdr_many_thorough`], followed by the HDR rate-distortion pass
/// ([`HdrRdoParams`]).
#[must_use]
pub fn compress_hdr_many_thorough_rdo(
    images: &[HdrImage],
    layout: Layout,
    rdo: &HdrRdoParams,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        images,
        Some(layout),
        HdrPacker::UnsignedThorough,
        Some(rdo),
        mipmaps,
        threads,
    )
}

/// Packs an HDR image into a signed BC6H texture, which holds values below zero as well
/// ([`bc6h_enc::encode_bc6hs`]): for the rest as [`compress_hdr`], but with the thorough
/// encoder, which has no settings and takes far longer.
///
/// Infinity and not-a-number are packed as the largest half of their sign. None for an image
/// with no pixels.
#[must_use]
pub fn compress_hdr_signed(image: &HdrImage, mipmaps: bool, threads: u32) -> Option<Texture> {
    compress_hdr_with(
        core::slice::from_ref(image),
        None,
        HdrPacker::Signed,
        None,
        mipmaps,
        threads,
    )
}

/// Like [`compress_hdr_signed`], followed by the HDR rate-distortion pass ([`HdrRdoParams`]).
#[must_use]
pub fn compress_hdr_signed_rdo(
    image: &HdrImage,
    rdo: &HdrRdoParams,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        core::slice::from_ref(image),
        None,
        HdrPacker::Signed,
        Some(rdo),
        mipmaps,
        threads,
    )
}

/// Packs several HDR images of one size into one signed BC6H texture, as `layout` says. Each
/// image is packed as [`compress_hdr_signed`] packs one. None as for [`compress_many`].
#[must_use]
pub fn compress_hdr_many_signed(
    images: &[HdrImage],
    layout: Layout,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        images,
        Some(layout),
        HdrPacker::Signed,
        None,
        mipmaps,
        threads,
    )
}

/// Like [`compress_hdr_many_signed`], followed by the HDR rate-distortion pass
/// ([`HdrRdoParams`]).
#[must_use]
pub fn compress_hdr_many_signed_rdo(
    images: &[HdrImage],
    layout: Layout,
    rdo: &HdrRdoParams,
    mipmaps: bool,
    threads: u32,
) -> Option<Texture> {
    compress_hdr_with(
        images,
        Some(layout),
        HdrPacker::Signed,
        Some(rdo),
        mipmaps,
        threads,
    )
}

// What the file modules share.

/// Reads little-endian numbers out of a file's bytes.
#[cfg(any(feature = "dds", feature = "ktx", test))]
pub(crate) struct Reader<'a> {
    pub bytes: &'a [u8],
    pub at: usize,
}

#[cfg(any(feature = "dds", feature = "ktx", test))]
impl Reader<'_> {
    pub fn u32(&mut self) -> Result<u32, TextureError> {
        let end = self
            .at
            .checked_add(4)
            .ok_or(TextureError::Invalid("the file is cut short"))?;
        let bytes = self
            .bytes
            .get(self.at..end)
            .ok_or(TextureError::Invalid("the file is cut short"))?;
        self.at = end;
        Ok(u32::from_le_bytes(bytes.try_into().expect("four bytes")))
    }

    #[cfg(any(feature = "ktx", test))]
    pub fn u64(&mut self) -> Result<u64, TextureError> {
        Ok(u64::from(self.u32()?) | (u64::from(self.u32()?) << 32))
    }
}

/// Checks what a file's header says of its texture (including total unpacked byte budget
/// `max_bytes`), and makes the texture with room for its levels and nothing in them yet.
#[cfg(any(feature = "dds", feature = "ktx", test))]
#[allow(clippy::too_many_arguments)]
pub(crate) fn texture_from_header(
    format: TextureFormat,
    srgb: bool,
    width: u32,
    height: u32,
    depth: u32,
    layers: u32,
    cube: bool,
    levels: u32,
    max_bytes: usize,
) -> Result<Texture, TextureError> {
    if width == 0 || height == 0 {
        return Err(TextureError::Invalid("a size of nothing"));
    }
    if width > 65536 || height > 65536 || depth > 65536 {
        return Err(TextureError::Unsupported(
            "a side of more than 65,536 pixels",
        ));
    }
    if layers > 65536 {
        return Err(TextureError::Unsupported("more than 65,536 layers"));
    }
    if cube && width != height {
        return Err(TextureError::Invalid("a cube map that is not square"));
    }
    if depth != 0 && (cube || layers != 0) {
        return Err(TextureError::Unsupported(
            "an array or a cube map of volume textures",
        ));
    }
    let mut texture = Texture {
        format,
        srgb,
        width,
        height,
        depth,
        layers,
        cube,
        levels: Vec::new(),
    };
    let levels = levels.max(1);
    if levels > texture.max_levels() {
        return Err(TextureError::Invalid("more mip levels than the size has"));
    }
    let mut total_bytes = 0usize;
    for level in 0..levels as usize {
        let bytes = texture
            .checked_level_bytes(level)
            .ok_or(TextureError::Unsupported(
                "the texture is too large for memory",
            ))?;
        total_bytes = total_bytes
            .checked_add(bytes)
            .ok_or(TextureError::Unsupported(
                "the texture is too large for memory",
            ))?;
    }
    if total_bytes > max_bytes {
        return Err(TextureError::Unsupported(
            "the texture exceeds the byte budget",
        ));
    }
    texture.levels = vec![Vec::new(); levels as usize];
    Ok(texture)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_hdr_image_packs_to_every_level_and_back() {
        // A smooth field, 22 by 9.
        let values: Vec<f32> = (0..22 * 9)
            .flat_map(|i| {
                [
                    1.0 + (i % 22) as f32 * 0.02,
                    2.0 + (i / 22) as f32 * 0.03,
                    0.25,
                ]
            })
            .collect();
        let image = HdrImage::from_rgb_f32(22, 9, &values).unwrap();
        let texture = compress_hdr(&image, &Bc6hEncSettings::basic(), true, 0).unwrap();
        assert!(texture.is_valid());
        assert_eq!(
            (texture.format, texture.levels.len()),
            (TextureFormat::Bc6hUnsigned, 5)
        );
        let unpacked = texture.unpack_level_hdr(0).unwrap();
        assert_eq!((unpacked.width, unpacked.height), (22, 9));
        for (a, b) in image.to_rgb_f32().iter().zip(unpacked.to_rgb_f32()) {
            assert!((a - b).abs() <= 0.01 + a * 0.03, "{a} {b}");
        }
        // The number of threads changes nothing.
        assert_eq!(
            compress_hdr(&image, &Bc6hEncSettings::basic(), true, 1).unwrap(),
            texture
        );
        assert_eq!(
            compress_hdr(&image, &Bc6hEncSettings::basic(), true, 3).unwrap(),
            texture
        );
        // What the format cannot hold is brought into range and does not upset the rest.
        let mut odd = image.clone();
        odd.pixels[0] = [0x8001, 0xfc00, 0x7e00];
        assert!(
            compress_hdr(&odd, &Bc6hEncSettings::veryfast(), false, 0)
                .unwrap()
                .is_valid()
        );
        // The LDR unpacker says no to it, and the HDR one to an LDR texture.
        assert!(texture.unpack_level(0, Bc1ApproxMode::Ideal).is_none());
        assert!(compress_hdr(&HdrImage::new(0, 0), &Bc6hEncSettings::fast(), true, 0).is_none());
    }

    /// An image of one colour, lighter to the right.
    fn tinted(width: u32, height: u32, colour: [u8; 3]) -> Image {
        let mut image = Image::new(width, height);
        for (i, pixel) in image.pixels.iter_mut().enumerate() {
            let x = (i as u32 % width) as u8;
            *pixel = [colour[0] + x, colour[1] + x, colour[2] + x, 255];
        }
        image
    }

    fn near(a: [u8; 4], b: [u8; 4]) -> bool {
        (0..3).all(|c| (i32::from(a[c]) - i32::from(b[c])).abs() <= 8)
    }

    // (One test of every way of packing several images, each checked in turn.)
    #[allow(clippy::too_many_lines)]
    #[test]
    fn several_images_pack_to_an_array_a_cube_map_or_a_volume() {
        let colours: Vec<[u8; 3]> = (0..12u8)
            .map(|i| [i * 20, 200 - i * 15, 40 + i * 9])
            .collect();
        let images: Vec<Image> = colours.iter().map(|&colour| tinted(8, 8, colour)).collect();
        let mut params = RdoBcParams::new();
        params.format = BlockFormat::Bc1;

        // An array of three, each layer with its four levels.
        let array = compress_many(&images[..3], Layout::Array, &params, true).unwrap();
        assert!(array.is_valid());
        assert_eq!(
            (array.depth, array.layers, array.cube, array.levels.len()),
            (0, 3, false, 4)
        );
        assert_eq!(
            (array.images_per_level(0), array.images_per_level(3)),
            (3, 3)
        );
        for (i, image) in images[..3].iter().enumerate() {
            let back = array.unpack_image(0, i, Bc1ApproxMode::Ideal).unwrap();
            assert!(
                image
                    .pixels
                    .iter()
                    .zip(&back.pixels)
                    .all(|(&a, &b)| near(a, b)),
                "layer {i}"
            );
            // Each layer is what the image packs to by itself.
            let alone = compress(image, &params, true).unwrap();
            assert!((0..4).all(|level| array.image(level, i) == Some(&alone.levels[level][..])));
        }
        assert!(array.unpack_image(0, 3, Bc1ApproxMode::Ideal).is_none());
        assert_eq!(
            array.unpack_level(1, Bc1ApproxMode::Ideal),
            array.unpack_image(1, 0, Bc1ApproxMode::Ideal)
        );

        // A cube map of six faces, and an array of two.
        let cube = compress_many(&images[..6], Layout::Cube, &params, false).unwrap();
        assert!(cube.is_valid());
        assert_eq!(
            (cube.depth, cube.layers, cube.cube, cube.images_per_level(0)),
            (0, 0, true, 6)
        );
        assert!(near(
            cube.unpack_image(0, 4, Bc1ApproxMode::Ideal)
                .unwrap()
                .pixel(0, 0),
            images[4].pixel(0, 0)
        ));
        let cubes = compress_many(&images, Layout::Cube, &params, true).unwrap();
        assert!(cubes.is_valid());
        assert_eq!(
            (cubes.layers, cubes.cube, cubes.images_per_level(2)),
            (2, true, 12)
        );
        assert!(near(
            cubes
                .unpack_image(0, 11, Bc1ApproxMode::Ideal)
                .unwrap()
                .pixel(0, 0),
            images[11].pixel(0, 0)
        ));
        // Five faces, or faces that are not square, make no cube map.
        assert!(compress_many(&images[..5], Layout::Cube, &params, true).is_none());
        assert!(
            compress_many(
                &vec![tinted(8, 4, [1, 2, 3]); 6],
                Layout::Cube,
                &params,
                true
            )
            .is_none()
        );

        // A volume of five slices: 8x8x5, 4x4x2, 2x2x1, 1x1x1.
        let volume = compress_many(&images[..5], Layout::Volume, &params, true).unwrap();
        assert!(volume.is_valid());
        assert_eq!(
            (
                volume.depth,
                volume.layers,
                volume.cube,
                volume.levels.len()
            ),
            (5, 0, false, 4)
        );
        assert_eq!(
            [0, 1, 2, 3].map(|level| volume.level_depth(level)),
            [5, 2, 1, 1]
        );
        assert!(near(
            volume
                .unpack_image(0, 4, Bc1ApproxMode::Ideal)
                .unwrap()
                .pixel(3, 3),
            images[4].pixel(3, 3)
        ));
        // The second slice of the second level is the third and fourth slices together.
        let between = Image::half_volume(&images[..5]).unwrap()[1].pixel(1, 1);
        assert!(near(
            volume
                .unpack_image(1, 1, Bc1ApproxMode::Ideal)
                .unwrap()
                .pixel(1, 1),
            between
        ));
        // A deep volume of small slices goes on halving its slices: 2x2x9 has four levels.
        let deep = compress_many(
            &vec![tinted(2, 2, [9, 9, 9]); 9],
            Layout::Volume,
            &params,
            true,
        )
        .unwrap();
        assert!(deep.is_valid());
        assert_eq!(
            (deep.levels.len(), deep.level_depth(3), deep.max_levels()),
            (4, 1, 4)
        );

        // No images, and images of different sizes, make nothing.
        assert!(compress_many(&[], Layout::Array, &params, true).is_none());
        assert!(
            compress_many(
                &[tinted(8, 8, [0; 3]), tinted(4, 8, [0; 3])],
                Layout::Array,
                &params,
                true
            )
            .is_none()
        );

        #[cfg(all(feature = "std", feature = "dds", feature = "ktx"))]
        {
            // To disk and back, each as each kind of file.
            let folder =
                std::env::temp_dir().join(format!("rustbcx-test-shapes-{}", std::process::id()));
            std::fs::create_dir_all(&folder).unwrap();
            for (texture, what) in [
                (&array, "array"),
                (&cube, "cube"),
                (&cubes, "cubes"),
                (&volume, "volume"),
            ] {
                for name in ["a.dds", "a.ktx", "a.ktx2"] {
                    let path = folder.join(name);
                    texture.save(&path).unwrap();
                    assert_eq!(&Texture::load(&path).unwrap(), texture, "{what} {name}");
                }
            }
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    #[test]
    fn hdr_images_pack_to_a_cube_map_and_a_volume() {
        let faces: Vec<HdrImage> = (0..6)
            .map(|i| HdrImage::from_rgb_f32(4, 4, &[0.5 + i as f32; 48]).unwrap())
            .collect();
        let cube =
            compress_hdr_many(&faces, Layout::Cube, &Bc6hEncSettings::veryfast(), true, 0).unwrap();
        assert!(cube.is_valid());
        assert_eq!(
            (
                cube.format,
                cube.cube,
                cube.levels.len(),
                cube.images_per_level(1)
            ),
            (TextureFormat::Bc6hUnsigned, true, 3, 6)
        );
        for (i, face) in faces.iter().enumerate() {
            let back = cube.unpack_image_hdr(2, i).unwrap().to_rgb_f32()[0];
            assert!(
                (back - face.to_rgb_f32()[0]).abs() < 0.05,
                "face {i}: {back}"
            );
        }
        assert!(cube.unpack_image_hdr(0, 6).is_none());
        let volume = compress_hdr_many(
            &faces[..4],
            Layout::Volume,
            &Bc6hEncSettings::veryfast(),
            true,
            1,
        )
        .unwrap();
        assert!(volume.is_valid());
        assert_eq!(
            (volume.depth, volume.levels.len(), volume.level_depth(1)),
            (4, 3, 2)
        );
        // Slices 2 and 3 (2.5 and 3.5) make the second slice of the next level.
        assert!((volume.unpack_image_hdr(1, 1).unwrap().to_rgb_f32()[0] - 3.0).abs() < 0.05);
        assert!(
            compress_hdr_many(
                &faces[..5],
                Layout::Cube,
                &Bc6hEncSettings::veryfast(),
                true,
                0
            )
            .is_none()
        );
    }

    #[test]
    fn an_hdr_image_of_both_signs_packs_to_signed_blocks() {
        // A smooth field that is below zero in red, 13 by 6.
        let values: Vec<f32> = (0..13 * 6)
            .flat_map(|i| {
                [
                    -1.0 - (i % 13) as f32 * 0.02,
                    2.0 + (i / 13) as f32 * 0.03,
                    0.25,
                ]
            })
            .collect();
        let mut image = HdrImage::from_rgb_f32_signed(13, 6, &values).unwrap();
        let texture = compress_hdr_signed(&image, true, 0).unwrap();
        assert!(texture.is_valid());
        assert_eq!(
            (texture.format, texture.levels.len()),
            (TextureFormat::Bc6hSigned, 4)
        );
        let unpacked = texture.unpack_level_hdr(0).unwrap();
        for (a, b) in image.to_rgb_f32().iter().zip(unpacked.to_rgb_f32()) {
            assert!((a - b).abs() <= 0.01 + a.abs() * 0.03, "{a} {b}");
        }
        // The number of threads changes nothing; the unsigned packer has the red as nothing.
        assert_eq!(compress_hdr_signed(&image, true, 1).unwrap(), texture);
        let unsigned = compress_hdr(&image, &Bc6hEncSettings::veryfast(), false, 0).unwrap();
        assert_eq!(unsigned.unpack_level_hdr(0).unwrap().to_rgb_f32()[0], 0.0);
        // Infinity of either sign is the largest half of that sign.
        image.pixels.fill([0xfc00, 0x7c00, 0x7e00]);
        let texture = compress_hdr_signed(&image, false, 0).unwrap();
        let back = texture.unpack_level_hdr(0).unwrap().to_rgb_f32();
        assert!(
            back[0] < -60000.0 && back[1] > 60000.0 && back[2] > 60000.0,
            "{:?}",
            &back[..3]
        );
        // Several images, as a cube map.
        let faces: Vec<HdrImage> = (0..6)
            .map(|i| HdrImage::from_rgb_f32_signed(4, 4, &[i as f32 - 2.5; 48]).unwrap())
            .collect();
        let cube = compress_hdr_many_signed(&faces, Layout::Cube, true, 0).unwrap();
        assert!(cube.is_valid() && cube.cube && cube.format == TextureFormat::Bc6hSigned);
        for i in 0..6 {
            assert!(
                (cube.unpack_image_hdr(0, i).unwrap().to_rgb_f32()[0] - (i as f32 - 2.5)).abs()
                    < 0.05
            );
        }
    }

    #[test]
    fn a_texture_that_is_not_whole_says_so() {
        let whole = Texture::new(TextureFormat::Bc1, 8, 8, vec![vec![0; 32], vec![0; 8]]);
        assert!(whole.is_valid());
        assert_eq!(
            (
                whole.images_per_level(0),
                whole.level_depth(5),
                whole.max_levels()
            ),
            (1, 1, 4)
        );
        // A cube map has to be square and to hold six faces; a volume is neither an array nor
        // a cube map.
        let mut cube = Texture {
            cube: true,
            ..whole.clone()
        };
        assert!(!cube.is_valid());
        cube.levels = vec![vec![0; 192], vec![0; 48]];
        assert!(cube.is_valid());
        assert!(
            !Texture {
                height: 4,
                ..cube.clone()
            }
            .is_valid()
        );
        assert!(
            !Texture {
                depth: 1,
                ..cube.clone()
            }
            .is_valid()
        );
        let volume = Texture {
            depth: 3,
            levels: vec![vec![0; 96], vec![0; 8]],
            ..whole.clone()
        };
        assert!(volume.is_valid());
        assert!(
            !Texture {
                layers: 1,
                ..volume.clone()
            }
            .is_valid()
        );
        // A level far past the last is still one pixel, and holds one block.
        assert_eq!((whole.level_size(40), whole.image_bytes(40)), ((1, 1), 8));
    }

    #[test]
    fn levels_halve_down_to_one_pixel() {
        assert_eq!(max_levels(1, 1), 1);
        assert_eq!(max_levels(70, 50), 7);
        assert_eq!(max_levels(256, 4), 9);
        assert_eq!(level_bytes(TextureFormat::Bc1, 70, 50, 0), 18 * 13 * 8);
        assert_eq!(level_bytes(TextureFormat::Bc7, 70, 50, 3), 2 * 2 * 16);
        assert_eq!(level_bytes(TextureFormat::Bc7, 70, 50, 6), 16);
    }

    #[test]
    fn an_image_packs_to_every_level_and_back() {
        let mut image = Image::new(37, 21);
        for (i, pixel) in image.pixels.iter_mut().enumerate() {
            *pixel = [(i % 37 * 3) as u8, (i / 37 * 5) as u8, 90, 255];
        }
        let mut params = RdoBcParams::new();
        params.bc7_uber_level = 0;
        let texture = compress(&image, &params, true).unwrap();
        assert!(texture.is_valid());
        assert_eq!(texture.levels.len(), 6);
        assert_eq!(texture.level_size(5), (1, 1));
        let unpacked = texture.unpack_level(0, Bc1ApproxMode::Ideal).unwrap();
        assert_eq!((unpacked.width, unpacked.height), (37, 21));
        for (a, b) in image.pixels.iter().zip(&unpacked.pixels) {
            for c in 0..3 {
                assert!(
                    (i32::from(a[c]) - i32::from(b[c])).abs() <= 8,
                    "{a:?} {b:?}"
                );
            }
        }
        // The last level is the average of the image.
        let last = texture.unpack_level(5, Bc1ApproxMode::Ideal).unwrap();
        assert!((i32::from(last.pixels[0][2]) - 90).abs() <= 2);
        // BC2 the same way, with its alpha on sixteen levels.
        let mut with_alpha = image.clone();
        for (i, pixel) in with_alpha.pixels.iter_mut().enumerate() {
            pixel[3] = (i % 16 * 17) as u8;
        }
        let mut bc2_params = RdoBcParams::new();
        bc2_params.format = BlockFormat::Bc2;
        let bc2_texture = compress(&with_alpha, &bc2_params, true).unwrap();
        assert!(bc2_texture.is_valid() && bc2_texture.format == TextureFormat::Bc2);
        let unpacked = bc2_texture.unpack_level(0, Bc1ApproxMode::Ideal).unwrap();
        assert!(
            with_alpha
                .pixels
                .iter()
                .zip(&unpacked.pixels)
                .all(|(a, b)| a[3] == b[3])
        );
        // One level without mipmaps; nothing from no image.
        assert_eq!(compress(&image, &params, false).unwrap().levels.len(), 1);
        assert!(compress(&Image::new(0, 5), &params, true).is_none());
        assert!(texture.unpack_level(6, Bc1ApproxMode::Ideal).is_none());

        #[cfg(all(feature = "std", feature = "dds", feature = "ktx"))]
        {
            // To disk and back, as each kind of file.
            let folder = std::env::temp_dir().join(format!("rustbcx-test-{}", std::process::id()));
            std::fs::create_dir_all(&folder).unwrap();
            for name in ["a.dds", "a.ktx", "a.KTX2"] {
                let path = folder.join(name);
                texture.save(&path).unwrap();
                assert_eq!(Texture::load(&path).unwrap(), texture, "{name}");
            }
            assert_eq!(
                texture.save(folder.join("a.png")).unwrap_err().kind(),
                std::io::ErrorKind::InvalidInput
            );
            std::fs::write(folder.join("b.dds"), b"not a texture").unwrap();
            assert_eq!(
                Texture::load(folder.join("b.dds")).unwrap_err().kind(),
                std::io::ErrorKind::InvalidData
            );
            assert_eq!(
                Texture::load(folder.join("none.dds")).unwrap_err().kind(),
                std::io::ErrorKind::NotFound
            );
            std::fs::remove_dir_all(&folder).unwrap();
        }
    }

    #[test]
    fn reader_u32_checked_add_prevents_offset_overflow() {
        let mut reader = Reader {
            bytes: &[1, 2, 3, 4],
            at: usize::MAX - 1,
        };
        assert_eq!(
            reader.u32(),
            Err(TextureError::Invalid("the file is cut short"))
        );
        assert_eq!(
            reader.u64(),
            Err(TextureError::Invalid("the file is cut short"))
        );
        assert_eq!(
            texture_from_header(
                TextureFormat::Bc7,
                false,
                65536,
                65536,
                0,
                4,
                false,
                1,
                1024
            ),
            Err(TextureError::Unsupported(
                "the texture exceeds the byte budget"
            ))
        );
    }
}
