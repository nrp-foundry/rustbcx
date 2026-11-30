//! An image of 8-bit RGBA pixels, one of HDR pixels, what cutting them into blocks needs, and
//! the first to and from `.png`, `.bmp` and `.jpg` files and the second to and from `.exr`
//! files.

#[cfg(feature = "exr")]
use alloc::string::ToString;
use alloc::{vec, vec::Vec};
#[cfg(all(feature = "std", any(feature = "image-io", feature = "exr")))]
use std::path::Path;

use crate::bc6h::{RgbHalf, float_to_half, half_to_float};
use crate::bc7decomp::ColorRgba;
#[cfg(feature = "image-io")]
use crate::stb_image::{self, LoadError, LoadOptions};
#[cfg(feature = "image-io")]
use crate::stb_image_write::{self, WriteOptions};
#[cfg(feature = "exr")]
use crate::tinyexr::{self, ChannelData, ChannelInfo, ExrError, ExrHeader, ExrImage};

/// Checked pixel count `width * height` in `usize`.
#[inline]
pub(crate) fn checked_pixel_count(width: u32, height: u32) -> Option<usize> {
    usize::try_from(width)
        .ok()?
        .checked_mul(usize::try_from(height).ok()?)
}

/// How [`Image::half_filtered`] (and [`crate::texture::compress_with_mip_filter`]) combines
/// texels into the next mip level.
///
/// On even dimensions each output pixel covers a 2×2 footprint; on odd dimensions greater
/// than 1 (for instance 5 → 2 or 7 → 3) a 3-tap polyphase box kernel weights every source
/// column and row in proportion to its overlap with the destination texel so the last column
/// and row are never discarded.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum MipFilter {
    /// Linear box filter on the stored 8-bit values, with polyphase weighting on odd dimensions.
    #[default]
    Box,
    /// Converts RGB from sRGB to linear light, averages with polyphase weights, and converts
    /// back to sRGB; alpha is averaged linearly.
    SrgbLinear,
    /// Weights RGB by alpha (premultiplied-alpha downsampling) so transparent texels do not
    /// bleed their colour into opaque edges; falls back to unweighted RGB when all covered
    /// texels have zero alpha.
    AlphaWeighted,
    /// Unpacks RGB from `[0, 255]` tangent-space normal components to `[-1, 1]`, averages the
    /// 3D vector, renormalizes to unit length (falling back to `(0, 0, 1)` if degenerate), and
    /// packs back to `[0, 255]`; alpha is averaged linearly.
    NormalMap,
}

const fn build_srgb_tables() -> ([f32; 256], [f32; 255]) {
    let mut decode = [0.0f32; 256];
    let mut midpoints = [0.0f32; 255];
    let mut i = 0usize;
    while i < 256 {
        let s = (i as f64) / 255.0;
        decode[i] = if s <= 0.04045 {
            (s / 12.92) as f32
        } else {
            crate::fmath::powf64_pos((s + 0.055) / 1.055, 2.4) as f32
        };
        i += 1;
    }
    let mut j = 0usize;
    while j < 255 {
        let s = (j as f64 + 0.5) / 255.0;
        midpoints[j] = if s <= 0.04045 {
            (s / 12.92) as f32
        } else {
            crate::fmath::powf64_pos((s + 0.055) / 1.055, 2.4) as f32
        };
        j += 1;
    }
    (decode, midpoints)
}

static SRGB_TABLES: ([f32; 256], [f32; 255]) = build_srgb_tables();

#[inline]
fn srgb_tables() -> &'static ([f32; 256], [f32; 255]) {
    &SRGB_TABLES
}

/// 1D polyphase box filter taps `(src_index, weight)` for downsampling `src_len` (`>= 1`) into
/// `dst_len = (src_len / 2).max(1)` at `dst_idx`.
#[inline]
fn polyphase_taps(src_len: u32, dst_idx: u32) -> ([(u32, u32); 3], usize, u32) {
    let dst_len = (src_len / 2).max(1);
    if src_len == 1 {
        ([(0, 1), (0, 0), (0, 0)], 1, 1)
    } else if src_len.is_multiple_of(2) {
        ([(dst_idx * 2, 1), (dst_idx * 2 + 1, 1), (0, 0)], 2, 2)
    } else {
        (
            [
                (dst_idx * 2, dst_len - dst_idx),
                (dst_idx * 2 + 1, dst_len),
                (dst_idx * 2 + 2, dst_idx + 1),
            ],
            3,
            src_len,
        )
    }
}

/// Accumulates weighted `ColorRgba` samples according to `filter` and finishes one output pixel.
fn filter_samples(
    filter: MipFilter,
    total_weight: u128,
    mut visit: impl FnMut(&mut dyn FnMut(ColorRgba, u128)),
) -> ColorRgba {
    match filter {
        MipFilter::Box => {
            let mut acc = [0u128; 4];
            visit(&mut |px, w| {
                for c in 0..4 {
                    acc[c] += u128::from(px[c]) * w;
                }
            });
            let half = total_weight / 2;
            core::array::from_fn(|c| ((acc[c] + half) / total_weight) as u8)
        }
        MipFilter::SrgbLinear => {
            let (decode, midpoints) = srgb_tables();
            let mut rgb = [0.0f64; 3];
            let mut alpha = 0u128;
            visit(&mut |px, w| {
                let wf = w as f64;
                for c in 0..3 {
                    rgb[c] += f64::from(decode[px[c] as usize]) * wf;
                }
                alpha += u128::from(px[3]) * w;
            });
            let inv = 1.0 / (total_weight as f64);
            let encode = |lin: f64| midpoints.partition_point(|&m| f64::from(m) < lin) as u8;
            [
                encode(rgb[0] * inv),
                encode(rgb[1] * inv),
                encode(rgb[2] * inv),
                ((alpha + total_weight / 2) / total_weight) as u8,
            ]
        }
        MipFilter::AlphaWeighted => {
            let mut premul = [0u128; 3];
            let mut unweighted = [0u128; 3];
            let mut alpha_sum = 0u128;
            visit(&mut |px, w| {
                let aw = u128::from(px[3]) * w;
                for c in 0..3 {
                    premul[c] += u128::from(px[c]) * aw;
                    unweighted[c] += u128::from(px[c]) * w;
                }
                alpha_sum += aw;
            });
            let out_a = ((alpha_sum + total_weight / 2) / total_weight) as u8;
            if alpha_sum > 0 {
                let half = alpha_sum / 2;
                [
                    ((premul[0] + half) / alpha_sum) as u8,
                    ((premul[1] + half) / alpha_sum) as u8,
                    ((premul[2] + half) / alpha_sum) as u8,
                    out_a,
                ]
            } else {
                let half = total_weight / 2;
                [
                    ((unweighted[0] + half) / total_weight) as u8,
                    ((unweighted[1] + half) / total_weight) as u8,
                    ((unweighted[2] + half) / total_weight) as u8,
                    out_a,
                ]
            }
        }
        MipFilter::NormalMap => {
            let mut vec3 = [0.0f64; 3];
            let mut alpha = 0u128;
            visit(&mut |px, w| {
                let wf = w as f64;
                for c in 0..3 {
                    let n = (f64::from(px[c]) / 255.0) * 2.0 - 1.0;
                    vec3[c] += n * wf;
                }
                alpha += u128::from(px[3]) * w;
            });
            let len_sq = vec3[0] * vec3[0] + vec3[1] * vec3[1] + vec3[2] * vec3[2];
            let unit = if len_sq > 1e-20 {
                let inv = 1.0 / crate::fmath::sqrt(len_sq);
                [vec3[0] * inv, vec3[1] * inv, vec3[2] * inv]
            } else {
                [0.0, 0.0, 1.0]
            };
            let pack = |v: f64| ((v * 0.5 + 0.5) * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            [
                pack(unit[0]),
                pack(unit[1]),
                pack(unit[2]),
                ((alpha + total_weight / 2) / total_weight) as u8,
            ]
        }
    }
}

/// Mipmap generation options for [`Image::generate_mips_with_options`] and
/// [`crate::texture::compress_with_mip_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MipOptions {
    /// Downsampling filter applied at each mip step.
    pub filter: MipFilter,
    /// Optional alpha-test cutoff in `[0.0, 1.0]`. When `Some(cutoff)`, each generated mip level
    /// scales its alpha channel with [`Image::scale_alpha_to_coverage`] to preserve mip 0's
    /// alpha-test coverage.
    pub alpha_cutoff: Option<f32>,
}

/// Two images, or the slices of a volume, that have to be of one size and are not.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SizeMismatch {
    /// The width and height of the first.
    pub first: (u32, u32),
    /// The width and height of the one that differs from it.
    pub other: (u32, u32),
}

impl SizeMismatch {
    fn check(first: (u32, u32), other: (u32, u32)) -> Result<(), SizeMismatch> {
        if first == other {
            Ok(())
        } else {
            Err(SizeMismatch { first, other })
        }
    }
}

impl core::fmt::Display for SizeMismatch {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "an image of {} by {} with one of {} by {}",
            self.first.0, self.first.1, self.other.0, self.other.1
        )
    }
}

impl core::error::Error for SizeMismatch {}

/// An image: `width * height` pixels in rows from the top, each red, green, blue, alpha.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Image {
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// The pixels, `width * height` of them, row after row from the top.
    pub pixels: Vec<ColorRgba>,
}

impl Image {
    /// An image of this size, black and opaque (as `bc7enc_rdo`'s `image_u8` starts).
    ///
    /// # Panics
    ///
    /// Panics if `width * height` overflows `usize`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> Image {
        let len = checked_pixel_count(width, height).expect("image dimensions overflow usize");
        Image {
            width,
            height,
            pixels: vec![[0, 0, 0, 255]; len],
        }
    }

    /// Fallible counterpart to [`Image::new`]: returns `None` if `width * height` overflows
    /// `usize` or cannot be allocated.
    #[must_use]
    pub fn try_new(width: u32, height: u32) -> Option<Image> {
        let len = checked_pixel_count(width, height)?;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(len).ok()?;
        pixels.resize(len, [0, 0, 0, 255]);
        Some(Image {
            width,
            height,
            pixels,
        })
    }

    /// An image from its pixels. None when there are not `width * height` of them.
    #[must_use]
    pub fn from_pixels(width: u32, height: u32, pixels: Vec<ColorRgba>) -> Option<Image> {
        let len = checked_pixel_count(width, height)?;
        (pixels.len() == len).then_some(Image {
            width,
            height,
            pixels,
        })
    }

    /// An image from bytes, four to a pixel (red, green, blue, alpha). None when there are not
    /// `width * height * 4` of them.
    #[must_use]
    pub fn from_rgba8(width: u32, height: u32, bytes: &[u8]) -> Option<Image> {
        let byte_len = checked_pixel_count(width, height)?.checked_mul(4)?;
        if bytes.len() != byte_len {
            return None;
        }
        Some(Image {
            width,
            height,
            pixels: bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]])
                .collect(),
        })
    }

    /// The pixels as bytes, four to a pixel.
    #[must_use]
    pub fn as_rgba8(&self) -> &[u8] {
        self.pixels.as_flattened()
    }

    /// The pixel at `(x, y)`.
    ///
    /// # Panics
    ///
    /// Panics if `x >= self.width` or `y >= self.height`, or if `self.pixels` is shorter than
    /// `width * height`.
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> ColorRgba {
        assert!(
            x < self.width && y < self.height,
            "pixel ({x}, {y}) out of bounds for {}x{} image",
            self.width,
            self.height
        );
        self.pixels[x as usize + y as usize * self.width as usize]
    }

    /// The pixel at a place, the place brought inside the image first (`[0; 4]` if empty).
    pub(crate) fn get_clamped(&self, x: i32, y: i32) -> ColorRgba {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return [0; 4];
        }
        let x = if x <= 0 {
            0
        } else {
            (x as u32).min(self.width - 1)
        };
        let y = if y <= 0 {
            0
        } else {
            (y as u32).min(self.height - 1)
        };
        self.pixel(x, y)
    }

    /// The 4x4 block at a place counted in blocks: `image_u8::get_block`.
    ///
    /// # Panics
    ///
    /// Panics if the 4x4 block at `(bx, by)` extends beyond `(self.width, self.height)`.
    #[must_use]
    pub fn get_block(&self, bx: u32, by: u32) -> [ColorRgba; 16] {
        let px_end = bx
            .checked_mul(4)
            .and_then(|x| x.checked_add(4))
            .expect("block x coordinate overflows u32");
        let py_end = by
            .checked_mul(4)
            .and_then(|y| y.checked_add(4))
            .expect("block y coordinate overflows u32");
        assert!(
            px_end <= self.width && py_end <= self.height,
            "block ({bx}, {by}) out of bounds for {}x{} image",
            self.width,
            self.height
        );
        let mut block = [[0u8; 4]; 16];
        for y in 0..4usize {
            let at = bx as usize * 4 + (by as usize * 4 + y) * self.width as usize;
            block[y * 4..y * 4 + 4].copy_from_slice(&self.pixels[at..at + 4]);
        }
        block
    }

    /// Puts a 4x4 block at a place counted in blocks: `image_u8::set_block`.
    ///
    /// # Panics
    ///
    /// Panics if the 4x4 block at `(bx, by)` extends beyond `(self.width, self.height)`.
    pub fn set_block(&mut self, bx: u32, by: u32, block: &[ColorRgba; 16]) {
        let px_end = bx
            .checked_mul(4)
            .and_then(|x| x.checked_add(4))
            .expect("block x coordinate overflows u32");
        let py_end = by
            .checked_mul(4)
            .and_then(|y| y.checked_add(4))
            .expect("block y coordinate overflows u32");
        assert!(
            px_end <= self.width && py_end <= self.height,
            "block ({bx}, {by}) out of bounds for {}x{} image",
            self.width,
            self.height
        );
        for y in 0..4usize {
            let at = bx as usize * 4 + (by as usize * 4 + y) * self.width as usize;
            self.pixels[at..at + 4].copy_from_slice(&block[y * 4..y * 4 + 4]);
        }
    }

    /// Makes the image this size, keeping what fits, and fills what is new to the right and
    /// below by repeating the last column and row: `image_u8::crop_dup_borders`.
    pub fn crop_dup_borders(&mut self, width: u32, height: u32) {
        let (orig_w, orig_h) = (self.width, self.height);
        if orig_w == width
            && orig_h == height
            && checked_pixel_count(orig_w, orig_h) == Some(self.pixels.len())
        {
            return;
        }
        let mut new_image = Image::new(width, height);
        if checked_pixel_count(orig_w, orig_h)
            .is_some_and(|need| orig_w != 0 && orig_h != 0 && self.pixels.len() >= need)
        {
            for y in 0..orig_h.min(height) {
                for x in 0..orig_w.min(width) {
                    new_image.pixels[x as usize + y as usize * width as usize] = self.pixel(x, y);
                }
            }
            // (From the new image, as the C++ reads it: the corner past both edges comes from
            // pixels the first pass has filled.)
            if width > orig_w {
                for x in orig_w..width {
                    for y in 0..height {
                        new_image.pixels[x as usize + y as usize * width as usize] = new_image
                            .get_clamped(x.min(orig_w - 1) as i32, y.min(orig_h - 1) as i32);
                    }
                }
            }
            if height > orig_h {
                for y in orig_h..height {
                    for x in 0..width {
                        new_image.pixels[x as usize + y as usize * width as usize] = new_image
                            .get_clamped(x.min(orig_w - 1) as i32, y.min(orig_h - 1) as i32);
                    }
                }
            }
        }
        *self = new_image;
    }

    /// The image at half the size each way (rounded down, but never to nothing unless the image
    /// itself is empty), each pixel the average of the two by two it covers, rounded to nearest:
    /// the next mip level. The values are averaged as they are stored, alpha like the rest. (The
    /// crate's own: `bc7enc_rdo` makes no mip levels.)
    #[must_use]
    pub fn half(&self) -> Image {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return Image::default();
        }
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut half = Image::new(width, height);
        for y in 0..height {
            for x in 0..width {
                // (A side of one pixel has nothing beside it: the pixel counts twice.)
                let (x0, y0) = ((x * 2).min(self.width - 1), (y * 2).min(self.height - 1));
                let (x1, y1) = (
                    (x * 2 + 1).min(self.width - 1),
                    (y * 2 + 1).min(self.height - 1),
                );
                let (a, b, c, d) = (
                    self.pixel(x0, y0),
                    self.pixel(x1, y0),
                    self.pixel(x0, y1),
                    self.pixel(x1, y1),
                );
                let mut pixel = [0u8; 4];
                for (channel, value) in pixel.iter_mut().enumerate() {
                    *value = ((u32::from(a[channel])
                        + u32::from(b[channel])
                        + u32::from(c[channel])
                        + u32::from(d[channel])
                        + 2)
                        / 4) as u8;
                }
                half.pixels[(x + y * width) as usize] = pixel;
            }
        }
        half
    }

    /// Downsamples the image to its next mip level using `filter` ([`MipFilter::Box`],
    /// [`MipFilter::SrgbLinear`], [`MipFilter::AlphaWeighted`], or [`MipFilter::NormalMap`]),
    /// with 3-tap polyphase box weighting on odd dimensions so trailing columns and rows are
    /// never dropped. Returns [`Image::default`] if the image is empty.
    #[must_use]
    pub fn half_filtered(&self, filter: MipFilter) -> Image {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return Image::default();
        }
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut half = Image::new(width, height);
        for y in 0..height {
            let (ytaps, yn, ysum) = polyphase_taps(self.height, y);
            for x in 0..width {
                let (xtaps, xn, xsum) = polyphase_taps(self.width, x);
                let total_weight = u128::from(xsum) * u128::from(ysum);
                half.pixels[x as usize + y as usize * width as usize] =
                    filter_samples(filter, total_weight, |emit| {
                        for &(sy, wy) in &ytaps[..yn] {
                            for &(sx, wx) in &xtaps[..xn] {
                                emit(self.pixel(sx, sy), u128::from(wx) * u128::from(wy));
                            }
                        }
                    });
            }
        }
        half
    }

    /// The image at half the size each way, each pixel the average of the two by two it covers
    /// in this image and in `behind`, an image of the same size: two slices of a volume to one
    /// of its next mip level. With itself behind it, [`Image::half`].
    ///
    /// # Errors
    ///
    /// When the two are not of one size.
    pub fn half_with(&self, behind: &Image) -> Result<Image, SizeMismatch> {
        SizeMismatch::check((self.width, self.height), (behind.width, behind.height))?;
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() || behind.pixels.is_empty()
        {
            return Ok(Image::default());
        }
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut half = Image::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let (x0, y0) = ((x * 2).min(self.width - 1), (y * 2).min(self.height - 1));
                let (x1, y1) = (
                    (x * 2 + 1).min(self.width - 1),
                    (y * 2 + 1).min(self.height - 1),
                );
                let mut pixel = [0u8; 4];
                for (channel, value) in pixel.iter_mut().enumerate() {
                    let sum: u32 = [self, behind]
                        .iter()
                        .flat_map(|slice| {
                            [
                                slice.pixel(x0, y0),
                                slice.pixel(x1, y0),
                                slice.pixel(x0, y1),
                                slice.pixel(x1, y1),
                            ]
                        })
                        .map(|pixel| u32::from(pixel[channel]))
                        .sum();
                    *value = ((sum + 4) / 8) as u8;
                }
                half.pixels[(x + y * width) as usize] = pixel;
            }
        }
        Ok(half)
    }

    /// The next mip level of a volume, given as its slices from the front: half as many slices
    /// (rounded down, but never none), each the average of two ([`Image::half_with`]; a last
    /// slice with none behind it counts twice).
    ///
    /// # Errors
    ///
    /// When the slices are not all of one size.
    pub fn half_volume(slices: &[Image]) -> Result<Vec<Image>, SizeMismatch> {
        if slices.is_empty() {
            return Ok(Vec::new());
        }
        // (Checked first, so that every slice is, and not only those that are halved.)
        for slice in slices {
            SizeMismatch::check(
                (slices[0].width, slices[0].height),
                (slice.width, slice.height),
            )?;
        }
        (0..(slices.len() / 2).max(1))
            .map(|z| {
                slices[(z * 2).min(slices.len() - 1)]
                    .half_with(&slices[(z * 2 + 1).min(slices.len() - 1)])
            })
            .collect()
    }

    /// Downsamples a 3D volume's slices to the next mip level using `filter` and 3D polyphase
    /// box weighting across X, Y and Z.
    ///
    /// # Errors
    ///
    /// Returns [`SizeMismatch`] if the slices do not all share the same width and height.
    pub fn half_volume_filtered(
        slices: &[Image],
        filter: MipFilter,
    ) -> Result<Vec<Image>, SizeMismatch> {
        let Some(first) = slices.first() else {
            return Ok(Vec::new());
        };
        for slice in slices {
            SizeMismatch::check((first.width, first.height), (slice.width, slice.height))?;
        }
        let Ok(src_depth) = u32::try_from(slices.len()) else {
            return Ok(Vec::new());
        };
        let dst_depth = (src_depth / 2).max(1);
        if first.width == 0 || first.height == 0 || slices.iter().any(|s| s.pixels.is_empty()) {
            return Ok(vec![Image::default(); dst_depth as usize]);
        }
        let (width, height) = ((first.width / 2).max(1), (first.height / 2).max(1));
        let mut out = Vec::with_capacity(dst_depth as usize);
        for z in 0..dst_depth {
            let (ztaps, zn, zsum) = polyphase_taps(src_depth, z);
            let mut dst_slice = Image::new(width, height);
            for y in 0..height {
                let (ytaps, yn, ysum) = polyphase_taps(first.height, y);
                for x in 0..width {
                    let (xtaps, xn, xsum) = polyphase_taps(first.width, x);
                    let total_weight = u128::from(xsum) * u128::from(ysum) * u128::from(zsum);
                    dst_slice.pixels[x as usize + y as usize * width as usize] =
                        filter_samples(filter, total_weight, |emit| {
                            for &(sz, wz) in &ztaps[..zn] {
                                let slice = &slices[sz as usize];
                                for &(sy, wy) in &ytaps[..yn] {
                                    let wyz = u128::from(wy) * u128::from(wz);
                                    for &(sx, wx) in &xtaps[..xn] {
                                        emit(slice.pixel(sx, sy), u128::from(wx) * wyz);
                                    }
                                }
                            }
                        });
                }
            }
            out.push(dst_slice);
        }
        Ok(out)
    }

    /// Fraction of texels (`[0.0, 1.0]`) whose normalized alpha `alpha / 255.0` passes the
    /// alpha-test threshold `>= cutoff`. Returns `0.0` for an empty image.
    #[must_use]
    pub fn alpha_coverage(&self, cutoff: f32) -> f32 {
        if self.pixels.is_empty() {
            return 0.0;
        }
        let passing = self
            .pixels
            .iter()
            .filter(|px| f32::from(px[3]) * (1.0 / 255.0) >= cutoff)
            .count();
        passing as f32 / self.pixels.len() as f32
    }

    /// Scales every texel's alpha channel using a 24-iteration binary search so that
    /// `self.alpha_coverage(cutoff)` matches `target_coverage` as closely as 8-bit quantization
    /// allows, clamping resulting alphas to `0..=255`.
    pub fn scale_alpha_to_coverage(&mut self, target_coverage: f32, cutoff: f32) {
        if self.pixels.is_empty() {
            return;
        }
        let target = target_coverage.clamp(0.0, 1.0);
        let current = self.alpha_coverage(cutoff);
        if (current - target).abs() <= f32::EPSILON {
            return;
        }
        let total_inv = 1.0 / self.pixels.len() as f32;
        let quantize =
            |a: u8, scale: f32| -> u8 { ((f32::from(a) * scale + 0.5).clamp(0.0, 255.0)) as u8 };
        let coverage_for = |scale: f32| -> f32 {
            let count = self
                .pixels
                .iter()
                .filter(|px| f32::from(quantize(px[3], scale)) * (1.0 / 255.0) >= cutoff)
                .count();
            count as f32 * total_inv
        };

        let mut lo = 0.0f32;
        let mut hi = 256.0f32;
        let mut best_scale = 1.0f32;
        let mut best_diff = (current - target).abs();

        for _ in 0..24 {
            let mid = 0.5 * (lo + hi);
            let cov = coverage_for(mid);
            let diff = (cov - target).abs();
            if diff < best_diff {
                best_diff = diff;
                best_scale = mid;
            }
            if cov < target {
                lo = mid;
            } else {
                hi = mid;
            }
        }

        for px in &mut self.pixels {
            px[3] = quantize(px[3], best_scale);
        }
    }

    /// Generates the full mipmap chain starting with `self.clone()` down to `1×1` using
    /// `options.filter`, optionally scaling each mip's alpha channel to preserve mip 0's
    /// alpha-test coverage at `options.alpha_cutoff`. Returns an empty vector if `self` is empty.
    #[must_use]
    pub fn generate_mips_with_options(&self, options: MipOptions) -> Vec<Image> {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return Vec::new();
        }
        let target_coverage = options.alpha_cutoff.map(|c| self.alpha_coverage(c));
        let mut mips = Vec::new();
        mips.push(self.clone());
        while let Some(prev) = mips.last() {
            if prev.width == 1 && prev.height == 1 {
                break;
            }
            let mut next = prev.half_filtered(options.filter);
            if let (Some(cutoff), Some(target)) = (options.alpha_cutoff, target_coverage) {
                next.scale_alpha_to_coverage(target, cutoff);
            }
            mips.push(next);
        }
        mips
    }

    /// The image upside down.
    #[must_use]
    pub fn flipped_y(&self) -> Image {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return Image {
                width: self.width,
                height: self.height,
                pixels: Vec::new(),
            };
        }
        let mut flipped = Image::new(self.width, self.height);
        let row_len = self.width as usize;
        for y in 0..self.height as usize {
            let src_start = y * row_len;
            let dst_start = (self.height as usize - 1 - y) * row_len;
            flipped.pixels[dst_start..dst_start + row_len]
                .copy_from_slice(&self.pixels[src_start..src_start + row_len]);
        }
        flipped
    }

    /// The image in the bytes of a `.png`, `.bmp`, `.jpg`, `.tga`, `.psd`, `.gif`, `.pgm`,
    /// `.ppm` or `.hdr` file, read by [`crate::stb_image`]. A file of fewer channels gets the
    /// rest made up (grey in all three colours, opaque), one of 16 bits a channel is brought
    /// down to 8, and an HDR file's floats with a gamma of 2.2. Of a GIF, the first frame.
    ///
    /// # Errors
    ///
    /// A file of none of those kinds, or a damaged one, with `stb_image`'s reason.
    #[cfg(feature = "image-io")]
    #[cfg_attr(docsrs, doc(cfg(feature = "image-io")))]
    pub fn from_file_bytes(file: &[u8]) -> Result<Image, LoadError> {
        let loaded = stb_image::load(
            file,
            Some(stb_image::Channels::Rgba),
            &LoadOptions::default(),
        )?;
        Ok(Image {
            width: loaded.width,
            height: loaded.height,
            pixels: loaded
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]])
                .collect(),
        })
    }

    /// Decodes an image from encoded file bytes alongside its container-declared
    /// [`stb_image::ColorSpace`] (for instance PNG `sRGB`/`gAMA` chunks vs linear `.hdr`/`.pnm`).
    ///
    /// # Errors
    ///
    /// Returns [`LoadError`] if `bytes` is not a supported image format or is corrupt.
    #[cfg(feature = "image-io")]
    #[cfg_attr(docsrs, doc(cfg(feature = "image-io")))]
    pub fn from_bytes_with_color_space(
        bytes: &[u8],
    ) -> Result<(Image, stb_image::ColorSpace), LoadError> {
        let loaded = stb_image::load(
            bytes,
            Some(stb_image::Channels::Rgba),
            &LoadOptions::default(),
        )?;
        let cs = loaded.color_space;
        let image = Image {
            width: loaded.width,
            height: loaded.height,
            pixels: loaded
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .map(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]])
                .collect(),
        };
        Ok((image, cs))
    }

    /// Reads an image file from disk, of any kind [`Image::from_file_bytes`] reads.
    ///
    /// # Errors
    ///
    /// The error reading the file; or, for a file of none of those kinds or a damaged one, an error
    /// of the kind `InvalidData` with the [`LoadError`] inside.
    #[cfg(all(feature = "std", feature = "image-io"))]
    #[cfg_attr(docsrs, doc(cfg(all(feature = "std", feature = "image-io"))))]
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<Image> {
        Image::from_file_bytes(&std::fs::read(path)?)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))
    }

    /// Reads an image file from disk alongside its [`stb_image::ColorSpace`].
    ///
    /// # Errors
    ///
    /// Propagates filesystem errors, or wraps [`LoadError`] in `std::io::ErrorKind::InvalidData`.
    #[cfg(all(feature = "std", feature = "image-io"))]
    #[cfg_attr(docsrs, doc(cfg(all(feature = "std", feature = "image-io"))))]
    pub fn load_with_color_space(
        path: impl AsRef<Path>,
    ) -> std::io::Result<(Image, stb_image::ColorSpace)> {
        Image::from_bytes_with_color_space(&std::fs::read(path)?)
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))
    }

    /// Whether every pixel is opaque.
    #[must_use]
    pub fn is_opaque(&self) -> bool {
        self.pixels.iter().all(|pixel| pixel[3] == 255)
    }

    /// The pixels as the writers take them: three bytes each when all are opaque, else four.
    #[cfg(feature = "image-io")]
    fn for_file(&self) -> Option<(stb_image_write::Channels, Vec<u8>)> {
        let count = checked_pixel_count(self.width, self.height)?;
        if count == 0 || self.pixels.len() != count {
            return None;
        }
        Some(if self.is_opaque() {
            let rgb = self
                .pixels
                .iter()
                .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]]);
            (stb_image_write::Channels::Rgb, rgb.collect())
        } else {
            (stb_image_write::Channels::Rgba, self.as_rgba8().to_vec())
        })
    }

    /// The image as the writers take it, or None for an image of no pixels or one too large
    /// for the formats.
    #[cfg(feature = "image-io")]
    fn written(&self, write: impl Fn(&stb_image_write::Image) -> Vec<u8>) -> Option<Vec<u8>> {
        let (channels, bytes) = self.for_file()?;
        let image = stb_image_write::Image::new(&bytes, self.width, self.height, channels).ok()?;
        Some(write(&image))
    }

    /// The image as the bytes of a `.png` file, written by [`crate::stb_image_write`]: with
    /// alpha unless every pixel is opaque. None for an image of no pixels.
    #[cfg(feature = "image-io")]
    #[must_use]
    pub fn to_png(&self) -> Option<Vec<u8>> {
        self.written(|image| stb_image_write::write_png(image, &WriteOptions::default()))
    }

    /// The image as the bytes of a `.bmp` file: 32 bits a pixel with alpha, or 24 when every
    /// pixel is opaque. None for an image of no pixels.
    #[cfg(feature = "image-io")]
    #[must_use]
    pub fn to_bmp(&self) -> Option<Vec<u8>> {
        self.written(|image| stb_image_write::write_bmp(image, &WriteOptions::default()))
    }

    /// The image as the bytes of a `.jpg` file, at a quality from 1 to 100. The format holds
    /// no alpha, and loses a little of the colour. None for an image of no pixels.
    #[cfg(feature = "image-io")]
    #[must_use]
    pub fn to_jpg(&self, quality: u8) -> Option<Vec<u8>> {
        let count = checked_pixel_count(self.width, self.height)?;
        if count == 0 || self.pixels.len() != count {
            return None;
        }
        let image = stb_image_write::Image::new(
            self.as_rgba8(),
            self.width,
            self.height,
            stb_image_write::Channels::Rgba,
        )
        .ok()?;
        let quality = quality.clamp(1, 100);
        Some(stb_image_write::write_jpg(
            &image,
            quality,
            &WriteOptions::default(),
        ))
    }

    /// Writes the image to disk as the file its name ends in says: `.png`, `.bmp`, or `.jpg`
    /// or `.jpeg` (at quality 90; [`Image::to_jpg`] for another).
    ///
    /// # Errors
    ///
    /// Any other ending, and an image of no pixels, as an error of the kind `InvalidInput`; and the
    /// error writing the file.
    #[cfg(all(feature = "std", feature = "image-io"))]
    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let path = path.as_ref();
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .map(str::to_ascii_lowercase);
        let file = match extension.as_deref() {
            Some("png") => self.to_png(),
            Some("bmp") => self.to_bmp(),
            Some("jpg" | "jpeg") => self.to_jpg(90),
            _ => {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "the file name has to end in .png, .bmp, .jpg or .jpeg",
                ));
            }
        };
        let file = file.ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "the image has no pixels")
        })?;
        std::fs::write(path, file)
    }
}

/// An image of HDR colour: `width * height` pixels in rows from the top, each red, green and
/// blue as half floats. (The crate's own.)
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HdrImage {
    /// The width in pixels.
    pub width: u32,
    /// The height in pixels.
    pub height: u32,
    /// The pixels, `width * height` of them, row after row from the top.
    pub pixels: Vec<RgbHalf>,
}

impl HdrImage {
    /// An image of this size, black.
    ///
    /// # Panics
    ///
    /// Panics if `width * height` overflows `usize`.
    #[must_use]
    pub fn new(width: u32, height: u32) -> HdrImage {
        let len = checked_pixel_count(width, height).expect("image dimensions overflow usize");
        HdrImage {
            width,
            height,
            pixels: vec![[0; 3]; len],
        }
    }

    /// Fallible counterpart to [`HdrImage::new`]: returns `None` if `width * height` overflows
    /// `usize` or cannot be allocated.
    #[must_use]
    pub fn try_new(width: u32, height: u32) -> Option<HdrImage> {
        let len = checked_pixel_count(width, height)?;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(len).ok()?;
        pixels.resize(len, [0; 3]);
        Some(HdrImage {
            width,
            height,
            pixels,
        })
    }

    /// An image from floats, three to a pixel (red, green, blue). Each is brought into what an
    /// unsigned BC6H block can hold: below zero and not-a-number become 0, above the largest
    /// half (65504) becomes it. None when there are not `width * height * 3` of them.
    #[must_use]
    pub fn from_rgb_f32(width: u32, height: u32, values: &[f32]) -> Option<HdrImage> {
        let value_len = checked_pixel_count(width, height)?.checked_mul(3)?;
        if values.len() != value_len {
            return None;
        }
        let half = |value: f32| {
            if value > 0.0 {
                float_to_half(value).min(0x7bff)
            } else {
                0
            }
        };
        Some(HdrImage {
            width,
            height,
            pixels: values
                .as_chunks::<3>()
                .0
                .iter()
                .map(|pixel| [half(pixel[0]), half(pixel[1]), half(pixel[2])])
                .collect(),
        })
    }

    /// An image from floats, three to a pixel, with what is below zero kept: for signed BC6H.
    /// Each is brought into what a half holds: beyond the largest half (65504) either way
    /// becomes it, and not-a-number 0. None when there are not `width * height * 3` of them.
    #[must_use]
    pub fn from_rgb_f32_signed(width: u32, height: u32, values: &[f32]) -> Option<HdrImage> {
        let value_len = checked_pixel_count(width, height)?.checked_mul(3)?;
        if values.len() != value_len {
            return None;
        }
        let half = |value: f32| {
            if value.is_nan() {
                0
            } else {
                float_to_half(value.clamp(-65504.0, 65504.0))
            }
        };
        Some(HdrImage {
            width,
            height,
            pixels: values
                .as_chunks::<3>()
                .0
                .iter()
                .map(|pixel| [half(pixel[0]), half(pixel[1]), half(pixel[2])])
                .collect(),
        })
    }

    /// The pixels as floats, three to a pixel.
    #[must_use]
    pub fn to_rgb_f32(&self) -> Vec<f32> {
        self.pixels
            .as_flattened()
            .iter()
            .map(|&half| half_to_float(half))
            .collect()
    }

    /// The red, green and blue of a `.exr` file as floats, read by [`crate::tinyexr`].
    #[cfg(feature = "exr")]
    fn exr_floats(file: &[u8]) -> Result<(u32, u32, Vec<f32>), ExrError> {
        let image = tinyexr::load_rgba(file)?;
        Ok((
            image.width as u32,
            image.height as u32,
            image
                .data
                .as_chunks::<4>()
                .0
                .iter()
                .flat_map(|pixel| [pixel[0], pixel[1], pixel[2]])
                .collect(),
        ))
    }

    /// The image in the bytes of a `.exr` file, read by [`crate::tinyexr`]: its channels
    /// `R`, `G` and `B` (a file of one channel gives it as all three), whether the file holds
    /// halves or floats; any other channels are left. Each value is brought into what an
    /// unsigned BC6H block can hold, as [`HdrImage::from_rgb_f32`] brings it.
    ///
    /// # Errors
    ///
    /// A file that is not a `.exr` one, or is damaged, with tinyexr's code and message.
    #[cfg(feature = "exr")]
    pub fn from_file_bytes(file: &[u8]) -> Result<HdrImage, ExrError> {
        let (width, height, floats) = HdrImage::exr_floats(file)?;
        Ok(HdrImage::from_rgb_f32(width, height, &floats).unwrap_or_default())
    }

    /// The image in the bytes of a `.exr` file, with what is below zero kept: for signed
    /// BC6H, as [`HdrImage::from_rgb_f32_signed`] brings it.
    ///
    /// # Errors
    ///
    /// As [`HdrImage::from_file_bytes`].
    #[cfg(feature = "exr")]
    pub fn from_file_bytes_signed(file: &[u8]) -> Result<HdrImage, ExrError> {
        let (width, height, floats) = HdrImage::exr_floats(file)?;
        Ok(HdrImage::from_rgb_f32_signed(width, height, &floats).unwrap_or_default())
    }

    /// The image in the bytes of a Radiance `.hdr` file, read by [`crate::stb_image`]. (Its
    /// values are never below zero.)
    ///
    /// # Errors
    ///
    /// A file that is not a Radiance `.hdr` one, or is damaged, with `stb_image`'s reason.
    #[cfg(feature = "image-io")]
    pub fn from_hdr_bytes(file: &[u8]) -> Result<HdrImage, LoadError> {
        let rgb = Some(stb_image::Channels::Rgb);
        let loaded = stb_image::load_f32(file, rgb, &LoadOptions::default())?;
        Ok(HdrImage::from_rgb_f32(loaded.width, loaded.height, &loaded.data).unwrap_or_default())
    }

    /// Reads a `.exr` or Radiance `.hdr` file from disk, whichever its bytes say it is.
    ///
    /// # Errors
    ///
    /// The error reading the file; or, for a file that is neither or a damaged one, an error of the
    /// kind `InvalidData` with the [`ExrError`] or [`LoadError`] inside.
    #[cfg(all(feature = "std", any(feature = "exr", feature = "image-io")))]
    pub fn load(path: impl AsRef<Path>) -> std::io::Result<HdrImage> {
        let file = std::fs::read(path)?;
        #[cfg(feature = "image-io")]
        if stb_image::is_hdr(&file) {
            return HdrImage::from_hdr_bytes(&file)
                .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error));
        }
        #[cfg(feature = "exr")]
        {
            HdrImage::from_file_bytes(&file)
                .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        }
        #[cfg(not(feature = "exr"))]
        {
            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not a Radiance .hdr file, and the exr feature is disabled",
            ))
        }
    }

    /// Reads a `.exr` file from disk, with what is below zero kept
    /// ([`HdrImage::from_file_bytes_signed`]); or a Radiance `.hdr` file, which has nothing
    /// below zero.
    ///
    /// # Errors
    ///
    /// As [`HdrImage::load`].
    #[cfg(all(feature = "std", any(feature = "exr", feature = "image-io")))]
    pub fn load_signed(path: impl AsRef<Path>) -> std::io::Result<HdrImage> {
        let file = std::fs::read(path)?;
        #[cfg(feature = "image-io")]
        if stb_image::is_hdr(&file) {
            return HdrImage::from_hdr_bytes(&file)
                .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error));
        }
        #[cfg(feature = "exr")]
        {
            HdrImage::from_file_bytes_signed(&file)
                .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))
        }
        #[cfg(not(feature = "exr"))]
        {
            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "not a Radiance .hdr file, and the exr feature is disabled",
            ))
        }
    }

    /// The image as the bytes of a `.exr` file, written by [`crate::tinyexr`]: channels `B`,
    /// `G` and `R` of halves, as the pixels are, in scanlines, compressed with ZIP (which
    /// loses nothing), or not at all when the image is less than sixteen pixels each way, as
    /// tinyexr's `SaveEXR` chooses. None for an image of no pixels.
    #[cfg(feature = "exr")]
    #[must_use]
    pub fn to_exr(&self) -> Option<Vec<u8>> {
        let (width, height) = (
            i32::try_from(self.width).ok()?,
            i32::try_from(self.height).ok()?,
        );
        let count = checked_pixel_count(self.width, self.height)?;
        if count == 0 || self.pixels.len() != count {
            return None;
        }
        let channel =
            |k: usize| ChannelData::Half(self.pixels.iter().map(|pixel| pixel[k]).collect());
        let image = ExrImage {
            images: vec![channel(2), channel(1), channel(0)],
            width,
            height,
            num_channels: 3,
            ..ExrImage::default()
        };
        let header = ExrHeader {
            channels: ["B", "G", "R"]
                .iter()
                .map(|name| ChannelInfo {
                    name: name.to_string(),
                    pixel_type: tinyexr::PixelType::HALF,
                    x_sampling: 1,
                    y_sampling: 1,
                    p_linear: 0,
                })
                .collect(),
            pixel_types: vec![tinyexr::PixelType::HALF; 3],
            requested_pixel_types: vec![tinyexr::PixelType::HALF; 3],
            compression_type: if width < 16 && height < 16 {
                tinyexr::Compression::NONE
            } else {
                tinyexr::Compression::ZIP
            },
            ..ExrHeader::default()
        };
        tinyexr::save_image(&image, &header).ok()
    }

    /// Writes the image to disk as a `.exr` file.
    ///
    /// # Errors
    ///
    /// A name with any other ending, and an image of no pixels, as an error of the kind
    /// `InvalidInput`; and the error writing the file.
    #[cfg(all(feature = "std", feature = "exr"))]
    pub fn save(&self, path: impl AsRef<Path>) -> std::io::Result<()> {
        let path = path.as_ref();
        if !path
            .extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| extension.eq_ignore_ascii_case("exr"))
        {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "the file name has to end in .exr",
            ));
        }
        let file = self.to_exr().ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "the image has no pixels")
        })?;
        std::fs::write(path, file)
    }

    /// The pixel at `(x, y)`.
    ///
    /// # Panics
    ///
    /// Panics if `x >= self.width` or `y >= self.height`, or if `self.pixels` is shorter than
    /// `width * height`.
    #[must_use]
    pub fn pixel(&self, x: u32, y: u32) -> RgbHalf {
        assert!(
            x < self.width && y < self.height,
            "pixel ({x}, {y}) out of bounds for {}x{} HDR image",
            self.width,
            self.height
        );
        self.pixels[x as usize + y as usize * self.width as usize]
    }

    /// The 4x4 block at a place counted in blocks; past the right and bottom edges the last
    /// column and row are repeated (`[[0; 3]; 16]` for an empty image).
    #[must_use]
    pub fn get_block(&self, bx: u32, by: u32) -> [RgbHalf; 16] {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return [[0u16; 3]; 16];
        }
        let mut block = [[0u16; 3]; 16];
        let base_x = bx.saturating_mul(4);
        let base_y = by.saturating_mul(4);
        for y in 0..4 {
            for x in 0..4 {
                block[(y * 4 + x) as usize] = self.pixel(
                    base_x.saturating_add(x).min(self.width - 1),
                    base_y.saturating_add(y).min(self.height - 1),
                );
            }
        }
        block
    }

    /// The image at half the size each way (rounded down, but never to nothing unless the image
    /// itself is empty), each pixel the average of the two by two it covers, worked out in
    /// floats: the next mip level.
    #[must_use]
    pub fn half(&self) -> HdrImage {
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() {
            return HdrImage::default();
        }
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut half = HdrImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let (x0, y0) = ((x * 2).min(self.width - 1), (y * 2).min(self.height - 1));
                let (x1, y1) = (
                    (x * 2 + 1).min(self.width - 1),
                    (y * 2 + 1).min(self.height - 1),
                );
                let (a, b, c, d) = (
                    self.pixel(x0, y0),
                    self.pixel(x1, y0),
                    self.pixel(x0, y1),
                    self.pixel(x1, y1),
                );
                let mut pixel = [0u16; 3];
                for (channel, value) in pixel.iter_mut().enumerate() {
                    let sum = half_to_float(a[channel])
                        + half_to_float(b[channel])
                        + half_to_float(c[channel])
                        + half_to_float(d[channel]);
                    *value = float_to_half(sum * 0.25);
                }
                half.pixels[(x + y * width) as usize] = pixel;
            }
        }
        half
    }

    /// The image at half the size each way, each pixel the average of the two by two it covers
    /// in this image and in `behind`, an image of the same size: two slices of a volume to one
    /// of its next mip level. With itself behind it, [`HdrImage::half`].
    ///
    /// # Errors
    ///
    /// When the two are not of one size.
    pub fn half_with(&self, behind: &HdrImage) -> Result<HdrImage, SizeMismatch> {
        SizeMismatch::check((self.width, self.height), (behind.width, behind.height))?;
        if self.width == 0 || self.height == 0 || self.pixels.is_empty() || behind.pixels.is_empty()
        {
            return Ok(HdrImage::default());
        }
        let (width, height) = ((self.width / 2).max(1), (self.height / 2).max(1));
        let mut half = HdrImage::new(width, height);
        for y in 0..height {
            for x in 0..width {
                let (x0, y0) = ((x * 2).min(self.width - 1), (y * 2).min(self.height - 1));
                let (x1, y1) = (
                    (x * 2 + 1).min(self.width - 1),
                    (y * 2 + 1).min(self.height - 1),
                );
                let mut pixel = [0u16; 3];
                for (channel, value) in pixel.iter_mut().enumerate() {
                    let sum_of = |slice: &HdrImage| {
                        half_to_float(slice.pixel(x0, y0)[channel])
                            + half_to_float(slice.pixel(x1, y0)[channel])
                            + half_to_float(slice.pixel(x0, y1)[channel])
                            + half_to_float(slice.pixel(x1, y1)[channel])
                    };
                    *value = float_to_half((sum_of(self) + sum_of(behind)) * 0.125);
                }
                half.pixels[(x + y * width) as usize] = pixel;
            }
        }
        Ok(half)
    }

    /// The next mip level of a volume, given as its slices from the front: half as many slices
    /// (rounded down, but never none), each the average of two ([`HdrImage::half_with`]; a
    /// last slice with none behind it counts twice).
    ///
    /// # Errors
    ///
    /// When the slices are not all of one size.
    pub fn half_volume(slices: &[HdrImage]) -> Result<Vec<HdrImage>, SizeMismatch> {
        if slices.is_empty() {
            return Ok(Vec::new());
        }
        // (Checked first, so that every slice is, and not only those that are halved.)
        for slice in slices {
            SizeMismatch::check(
                (slices[0].width, slices[0].height),
                (slice.width, slice.height),
            )?;
        }
        (0..(slices.len() / 2).max(1))
            .map(|z| {
                slices[(z * 2).min(slices.len() - 1)]
                    .half_with(&slices[(z * 2 + 1).min(slices.len() - 1)])
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(feature = "std", feature = "image-io"))]
    #[test]
    fn images_go_to_files_and_come_back() {
        let mut image = Image::new(13, 9);
        for (i, pixel) in image.pixels.iter_mut().enumerate() {
            *pixel = [
                (i * 2) as u8,
                100 + (i % 13) as u8,
                200 - (i / 13) as u8,
                255,
            ];
        }
        // Opaque: three channels in the file, the same pixels back.
        let png = image.to_png().unwrap();
        assert_eq!(png[25], 2);
        assert_eq!(Image::from_file_bytes(&png).unwrap(), image);
        let bmp = image.to_bmp().unwrap();
        assert_eq!(u16::from_le_bytes([bmp[28], bmp[29]]), 24);
        assert_eq!(Image::from_file_bytes(&bmp).unwrap(), image);
        let jpg = Image::from_file_bytes(&image.to_jpg(95).unwrap()).unwrap();
        assert_eq!((jpg.width, jpg.height), (13, 9));
        assert!(
            jpg.pixels
                .iter()
                .zip(&image.pixels)
                .all(|(a, b)| (0..3).all(|c| a[c].abs_diff(b[c]) < 40) && a[3] == 255)
        );
        // With alpha: four.
        image.pixels[5][3] = 17;
        let png = image.to_png().unwrap();
        assert_eq!(png[25], 6);
        assert_eq!(Image::from_file_bytes(&png).unwrap(), image);
        let bmp = image.to_bmp().unwrap();
        assert_eq!(u16::from_le_bytes([bmp[28], bmp[29]]), 32);
        assert_eq!(Image::from_file_bytes(&bmp).unwrap(), image);
        // To disk, by the name's ending.
        let folder =
            std::env::temp_dir().join(format!("rustbcx-image-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        for name in ["a.png", "a.BMP"] {
            image.save(folder.join(name)).unwrap();
            assert_eq!(Image::load(folder.join(name)).unwrap(), image);
        }
        image.save(folder.join("a.jpeg")).unwrap();
        assert_eq!(Image::load(folder.join("a.jpeg")).unwrap().width, 13);
        assert_eq!(
            image.save(folder.join("a.gif")).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        std::fs::write(folder.join("b.png"), b"not a picture").unwrap();
        assert_eq!(
            Image::load(folder.join("b.png")).unwrap_err().kind(),
            std::io::ErrorKind::InvalidData
        );
        std::fs::remove_dir_all(&folder).unwrap();
        // No pixels, no file.
        assert!(
            Image::new(0, 4).to_png().is_none()
                && Image::new(0, 4).to_bmp().is_none()
                && Image::new(4, 0).to_jpg(90).is_none()
        );
        assert_eq!(
            Image::from_file_bytes(&[]).unwrap_err().reason(),
            "unknown image type"
        );
    }

    #[test]
    fn the_last_column_and_row_are_repeated() {
        let mut image = Image::new(3, 2);
        for (i, pixel) in image.pixels.iter_mut().enumerate() {
            *pixel = [i as u8, 0, 0, 255];
        }
        image.crop_dup_borders(4, 4);
        let red: Vec<u8> = image.pixels.iter().map(|pixel| pixel[0]).collect();
        assert_eq!(red, [0, 1, 2, 2, 3, 4, 5, 5, 3, 4, 5, 5, 3, 4, 5, 5]);
        assert_eq!(image.get_block(0, 0)[5], [4, 0, 0, 255]);
        // Smaller cuts off.
        image.crop_dup_borders(2, 1);
        assert_eq!(image.pixels, [[0, 0, 0, 255], [1, 0, 0, 255]]);
    }

    #[test]
    fn half_averages_two_by_two() {
        let image = Image::from_rgba8(
            4,
            2,
            &[
                0, 0, 0, 255, 2, 0, 0, 255, 10, 0, 0, 255, 10, 0, 0, 255, 4, 0, 0, 255, 7, 0, 0,
                255, 10, 0, 0, 255, 11, 0, 0, 255,
            ],
        )
        .unwrap();
        let half = image.half();
        assert_eq!((half.width, half.height), (2, 1));
        // (0 + 2 + 4 + 7 + 2) / 4 and (10 + 10 + 10 + 11 + 2) / 4.
        assert_eq!(half.pixels, [[3, 0, 0, 255], [10, 0, 0, 255]]);
        let last = half.half();
        assert_eq!((last.width, last.height), (1, 1));
        assert_eq!(last.pixels, [[7, 0, 0, 255]]);
        assert_eq!(last.half(), last);
        // An odd side leaves its last column out.
        assert_eq!(Image::new(5, 3).half().width, 2);
    }

    #[cfg(all(feature = "std", feature = "exr"))]
    #[test]
    fn hdr_images_are_written_and_read_as_exr() {
        // Small enough to be written as it is, and large enough to be compressed.
        for (width, height) in [(3u32, 2u32), (40, 17)] {
            let mut image = HdrImage::new(width, height);
            for (i, pixel) in image.pixels.iter_mut().enumerate() {
                // Halves from 0 up to 4 or so, a different one for each colour.
                *pixel = [
                    0x3000 + (i as u16 * 7) % 0x1000,
                    (i as u16 * 13) % 0x4400,
                    0x3c00,
                ];
            }
            let file = image.to_exr().unwrap();
            assert_eq!(&file[..4], &[0x76, 0x2f, 0x31, 0x01]);
            assert_eq!(HdrImage::from_file_bytes(&file).unwrap(), image);
            assert_eq!(HdrImage::from_file_bytes_signed(&file).unwrap(), image);
            // The file is what tinyexr's reader says: three channels of halves.
            let version = tinyexr::parse_version(&file).unwrap();
            let header = tinyexr::parse_header(version, &file).unwrap();
            assert_eq!(
                header
                    .channels
                    .iter()
                    .map(|channel| channel.name.as_str())
                    .collect::<Vec<_>>(),
                ["B", "G", "R"]
            );
            assert_eq!(header.pixel_types, [tinyexr::PixelType::HALF; 3]);
            assert_eq!(
                header.compression_type,
                if width < 16 {
                    tinyexr::Compression::NONE
                } else {
                    tinyexr::Compression::ZIP
                }
            );
        }

        // What is below zero is kept only when asked for; floats in a file come in as halves.
        let file =
            tinyexr::save_floats(&[-1.0, 0.5, 2.0, 1e9, 0.25, -0.5], 2, 1, 3, false).unwrap();
        let image = HdrImage::from_file_bytes(&file).unwrap();
        assert_eq!(image.to_rgb_f32(), [0.0, 0.5, 2.0, 65504.0, 0.25, 0.0]);
        let signed = HdrImage::from_file_bytes_signed(&file).unwrap();
        assert_eq!(signed.to_rgb_f32(), [-1.0, 0.5, 2.0, 65504.0, 0.25, -0.5]);

        // To disk, by the name's ending.
        let folder =
            std::env::temp_dir().join(format!("rustbcx-hdr-image-test-{}", std::process::id()));
        std::fs::create_dir_all(&folder).unwrap();
        signed.save(folder.join("a.EXR")).unwrap();
        assert_eq!(HdrImage::load(folder.join("a.EXR")).unwrap(), image);
        assert_eq!(HdrImage::load_signed(folder.join("a.EXR")).unwrap(), signed);
        assert_eq!(
            signed.save(folder.join("a.hdr")).unwrap_err().kind(),
            std::io::ErrorKind::InvalidInput
        );
        std::fs::write(folder.join("b.exr"), b"not a picture").unwrap();
        let error = HdrImage::load(folder.join("b.exr")).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::InvalidData);
        assert_eq!(error.to_string(), "Failed to parse EXR version. code(-1)");
        std::fs::remove_dir_all(&folder).unwrap();
        // No pixels, no file.
        assert!(HdrImage::new(0, 4).to_exr().is_none());
    }

    #[test]
    fn hdr_images_take_floats_and_halve() {
        let image = HdrImage::from_rgb_f32(
            2,
            2,
            &[
                1.0,
                0.5,
                0.0,
                3.0,
                -2.0,
                f32::NAN,
                0.0,
                1e9,
                2.0,
                4.0,
                0.25,
                f32::INFINITY,
            ],
        )
        .unwrap();
        // Below zero and not-a-number are 0; too large is the largest half.
        assert_eq!(
            image.pixels,
            [
                [0x3c00, 0x3800, 0],
                [0x4200, 0, 0],
                [0, 0x7bff, 0x4000],
                [0x4400, 0x3400, 0x7bff]
            ]
        );
        assert_eq!(image.to_rgb_f32()[..4], [1.0, 0.5, 0.0, 3.0]);
        let half = image.half();
        assert_eq!((half.width, half.height), (1, 1));
        assert_eq!(half_to_float(half.pixels[0][0]), 2.0);
        // Past the edge a block repeats the last column and row.
        let block = image.get_block(0, 0);
        assert_eq!(block[0], image.pixels[0]);
        assert_eq!(block[3], image.pixels[1]);
        assert_eq!(block[15], image.pixels[3]);
        assert!(HdrImage::from_rgb_f32(2, 2, &[0.0; 11]).is_none());
        // With the sign kept: below zero stays, and the ends are the largest halves.
        let signed =
            HdrImage::from_rgb_f32_signed(1, 2, &[-1.0, 0.5, f32::NAN, -1e9, f32::INFINITY, -0.0])
                .unwrap();
        assert_eq!(
            signed.pixels,
            [[0xbc00, 0x3800, 0], [0xfbff, 0x7bff, 0x8000]]
        );
        assert_eq!(signed.to_rgb_f32()[..2], [-1.0, 0.5]);
        assert!(HdrImage::from_rgb_f32_signed(1, 2, &[0.0; 5]).is_none());
    }

    #[test]
    fn a_volume_halves_its_slices_too() {
        let slice = |value: u8| Image::from_pixels(2, 2, vec![[value, 0, 0, 255]; 4]).unwrap();
        // Five slices to two: the first two and the next two; the fifth is left out, as an odd
        // column is.
        let level =
            Image::half_volume(&[slice(10), slice(20), slice(30), slice(41), slice(200)]).unwrap();
        assert_eq!(level.len(), 2);
        assert_eq!((level[0].width, level[0].height), (1, 1));
        assert_eq!((level[0].pixels[0][0], level[1].pixels[0][0]), (15, 36));
        // One slice halves as an image by itself does.
        let mut lone = Image::new(5, 3);
        for (i, pixel) in lone.pixels.iter_mut().enumerate() {
            *pixel = [(i * 17) as u8, (i * 5) as u8, 3, 255];
        }
        assert_eq!(
            Image::half_volume(core::slice::from_ref(&lone)).unwrap(),
            [lone.half()]
        );
        assert_eq!(Image::half_volume(&[]), Ok(Vec::new()));

        let hdr = |value: f32| HdrImage::from_rgb_f32(2, 2, &[value; 12]).unwrap();
        let level = HdrImage::half_volume(&[hdr(1.0), hdr(2.0), hdr(8.0)]).unwrap();
        assert_eq!(level.len(), 1);
        assert_eq!(half_to_float(level[0].pixels[0][1]), 1.5);
        let lone = HdrImage::from_rgb_f32(
            2,
            2,
            &[0.1, 0.2, 0.3, 1.5, 2.5, 3.5, 7.0, 9.0, 11.0, 0.7, 0.9, 1.1],
        )
        .unwrap();
        assert_eq!(
            HdrImage::half_volume(core::slice::from_ref(&lone)).unwrap(),
            [lone.half()]
        );
        assert_eq!(HdrImage::half_volume(&[]), Ok(Vec::new()));
    }

    #[test]
    fn bytes_and_pixels_agree() {
        let image = Image::from_rgba8(2, 1, &[1, 2, 3, 4, 5, 6, 7, 8]).unwrap();
        assert_eq!(image.pixel(1, 0), [5, 6, 7, 8]);
        assert_eq!(image.as_rgba8(), [1, 2, 3, 4, 5, 6, 7, 8]);
        assert!(Image::from_rgba8(2, 2, &[0; 8]).is_none());
        assert_eq!(image.flipped_y(), image);
        let empty = Image::default();
        assert_eq!(empty.get_clamped(0, 0), [0; 4]);
        assert_eq!(empty.get_clamped(-3, 5), [0; 4]);
    }
}
