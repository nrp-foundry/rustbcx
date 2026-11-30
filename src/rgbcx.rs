//! BC1 to BC5 block encoding and decoding: the port of `rgbcx.cpp` and `rgbcx.h` (Richard
//! Geldreich, Jr.).
//!
//! The C++ keeps the tables it makes at start-up in globals, filled by `rgbcx::init`. Here they
//! are an [`Rgbcx`], made by [`Rgbcx::new`], and the encoders that need them are its methods.
//! The BC4 and BC5 encoders and all the unpackers need no tables and are plain functions.

// (As in the original, loops index several arrays in step and functions take the original's parameters.)
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

use crate::fmath;
use crate::lanes::{F4, I4};
use crate::rgbcx_tables::{
    BEST_TOTAL_ORDERINGS3, BEST_TOTAL_ORDERINGS4, MIDPOINT5, MIDPOINT6,
    NUM_UNIQUE_TOTAL_ORDERINGS3, NUM_UNIQUE_TOTAL_ORDERINGS4, UNIQUE_TOTAL_ORDERS3,
    UNIQUE_TOTAL_ORDERS4,
};
use crate::{LengthMismatch, halves, halves_mut, parallel};

/// A pixel: red, green, blue, alpha.
pub type Color32 = [u8; 4];

/// How a GPU works out the two colours between a BC1 block's endpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Bc1ApproxMode {
    /// The default mode. No rounding for 4-color colors 2,3. My older tools/compressors use
    /// this mode. This matches the D3D10 docs on BC1.
    #[default]
    Ideal = 0,
    /// NVidia GPU mode.
    NVidia = 1,
    /// AMD GPU mode.
    Amd = 2,
    /// This mode matches AMD Compressonator's output. It rounds 4-color colors 2,3 (not
    /// 3-color color 2). This matches the D3D9 docs on DXT1.
    IdealRound4 = 3,
}

// The flags of `encode_bc1`.

/// Try to improve quality using the most likely total orderings. The `total_orderings_to_try`
/// parameter will then control the number of total orderings to try for 4 color blocks, and
/// the `total_orderings_to_try3` parameter will control the number of total orderings to try for
/// 3 color blocks (if they are enabled).
pub const ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS: u32 = 2;
/// Use 2 least squares pass, instead of one (same as `stb_dxt`'s HIGHQUAL option). Recommended
/// if you're enabling the likely total orderings.
pub const ENCODE_BC1_TWO_LEAST_SQUARES_PASSES: u32 = 4;
/// Enables 3 color mode for blocks containing black or very dark pixels. (Important: the
/// encoder assumes the pixel shader ignores the alpha of a sampled BC1 texture.)
pub const ENCODE_BC1_USE_3COLOR_BLOCKS_FOR_BLACK_PIXELS: u32 = 8;
/// If set, try 3-color as well as 4-color blocks on every block.
pub const ENCODE_BC1_USE_3COLOR_BLOCKS: u32 = 16;
/// Enables a second, iterative pass over the likely total orderings.
pub const ENCODE_BC1_ITERATIVE: u32 = 32;
/// A fast first guess at the endpoints from the bounding box (higher quality than the
/// integer one, slower).
pub const ENCODE_BC1_BOUNDING_BOX: u32 = 64;
/// Use a slightly lower quality, but ~30% faster MSE evaluation function for 4-color blocks.
pub const ENCODE_BC1_USE_FASTER_MSE_EVAL: u32 = 128;
/// Examine all colors to compute selectors/MSE (slower than default).
pub const ENCODE_BC1_USE_FULL_MSE_EVAL: u32 = 256;
/// Use 2D least squares+inset+optimal rounding (the method used in Humus's GPU texture
/// encoding demo), instead of PCA.
pub const ENCODE_BC1_USE_2D_LS: u32 = 512;
/// Use 6 power iterations vs. 4 for PCA.
pub const ENCODE_BC1_USE_6_POWER_ITERS: u32 = 2048;
/// Check all total orderings: *very* slow.
pub const ENCODE_BC1_EXHAUSTIVE: u32 = 8192;
/// Try 2 different ways of choosing the initial endpoints.
pub const ENCODE_BC1_TRY_ALL_INITIAL_ENDPOINTS: u32 = 16384;
/// Same as the bounding box, but implemented using integer math (faster, slightly less
/// quality).
pub const ENCODE_BC1_BOUNDING_BOX_INT: u32 = 32768;
/// Try refining the final endpoints by examining nearby colors: the number of rounds, shifted
/// up by this.
pub const ENCODE_BC1_ENDPOINT_SEARCH_ROUNDS_SHIFT: u32 = 22;
/// The bits of the flags that hold the number of rounds of endpoint search.
pub const ENCODE_BC1_ENDPOINT_SEARCH_ROUNDS_MASK: u32 =
    1023 << ENCODE_BC1_ENDPOINT_SEARCH_ROUNDS_SHIFT;

/// The fewest total orderings of a block's colours `encode_bc1` tries.
pub const MIN_TOTAL_ORDERINGS: u32 = 1;
/// The most total orderings it tries for a block of three colours.
pub const MAX_TOTAL_ORDERINGS3: u32 = 32;
/// The most total orderings it tries for a block of four colours.
pub const MAX_TOTAL_ORDERINGS4: u32 = 128;
/// The total orderings tried for four colours by default.
pub const DEFAULT_TOTAL_ORDERINGS_TO_TRY: u32 = 10;
/// The total orderings tried for three colours by default.
pub const DEFAULT_TOTAL_ORDERINGS_TO_TRY3: u32 = 1;

/// The lowest and highest level `encode_bc1` knows. Level 0 is fastest, 18 is highest quality.
pub const MIN_LEVEL: u32 = 0;
/// See [`MIN_LEVEL`].
pub const MAX_LEVEL: u32 = 18;

/// How far around its endpoints `encode_bc4_hq` searches by default.
pub const BC4_DEFAULT_SEARCH_RAD: u32 = 3;
/// For `encode_bc4_hq`: try blocks of eight interpolated values.
pub const BC4_USE_MODE8_FLAG: u32 = 1;
/// For `encode_bc4_hq`: try blocks of six interpolated values with 0 and 255.
pub const BC4_USE_MODE6_FLAG: u32 = 2;
/// For `encode_bc4_hq`: try both kinds of block.
pub const BC4_USE_ALL_MODES: u32 = 3;

const TOTAL_ORDER_4_0_16: u32 = 15;
const TOTAL_ORDER_4_1_16: u32 = 700;
const TOTAL_ORDER_4_2_16: u32 = 753;
const TOTAL_ORDER_4_3_16: u32 = 515;

const TOTAL_ORDER_3_0_16: u32 = 12;
const TOTAL_ORDER_3_1_16: u32 = 15;
const TOTAL_ORDER_3_2_16: u32 = 89;

/// A float to an int as C does it on x86 (the instruction the C++ compiles to): toward zero,
/// and the lowest int for what doesn't fit or is not a number.
#[inline]
fn f2i(value: f32) -> i32 {
    if (-2_147_483_648.0..2_147_483_648.0).contains(&value) {
        value as i32
    } else {
        i32::MIN
    }
}

#[inline]
const fn iabs(i: i32) -> u32 {
    if i < 0 {
        i.wrapping_neg() as u32
    } else {
        i as u32
    }
}

#[inline]
fn to_5(v: u32) -> u8 {
    let v = v * 31 + 128;
    ((v + (v >> 8)) >> 8) as u8
}

#[inline]
fn to_6(v: u32) -> u8 {
    let v = v * 63 + 128;
    ((v + (v >> 8)) >> 8) as u8
}

#[inline]
fn clampf(value: f32, low: f32, high: f32) -> f32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

#[inline]
fn clampi(value: i32, low: i32, high: i32) -> i32 {
    if value < low {
        low
    } else if value > high {
        high
    } else {
        value
    }
}

#[inline]
fn squarei(a: i32) -> i32 {
    a.wrapping_mul(a)
}

/// `maximum(a, b, c)` of floats, with the C++'s comparisons.
#[inline]
fn maximum3(a: f32, b: f32, c: f32) -> f32 {
    let ab = if a > b { a } else { b };
    if ab > c { ab } else { c }
}

// v0, v1 = unexpanded DXT1 endpoint values (5/6-bits)
// c0, c1 = expanded DXT1 endpoint values (8-bits)
#[inline]
const fn interp_5_6_ideal(c0: i32, c1: i32) -> i32 {
    (c0 * 2 + c1) / 3
}
#[inline]
const fn interp_5_6_ideal_round(c0: i32, c1: i32) -> i32 {
    (c0 * 2 + c1 + 1) / 3
}
#[inline]
const fn interp_half_5_6_ideal(c0: i32, c1: i32) -> i32 {
    (c0 + c1) / 2
}
#[inline]
const fn interp_5_nv(v0: i32, v1: i32) -> i32 {
    ((2 * v0 + v1) * 22) / 8
}
#[inline]
const fn interp_6_nv(c0: i32, c1: i32) -> i32 {
    let gdiff = c1 - c0;
    (256 * c0 + (gdiff / 4) + 128 + gdiff * 80) / 256
}
#[inline]
const fn interp_half_5_nv(v0: i32, v1: i32) -> i32 {
    ((v0 + v1) * 33) / 8
}
#[inline]
const fn interp_half_6_nv(c0: i32, c1: i32) -> i32 {
    let gdiff = c1 - c0;
    (256 * c0 + gdiff / 4 + 128 + gdiff * 128) / 256
}
#[inline]
const fn interp_5_6_amd(c0: i32, c1: i32) -> i32 {
    (c0 * 43 + c1 * 21 + 32) >> 6
}
#[inline]
const fn interp_half_5_6_amd(c0: i32, c1: i32) -> i32 {
    (c0 + c1 + 1) >> 1
}

const fn interp_5(v0: i32, v1: i32, c0: i32, c1: i32, mode: Bc1ApproxMode) -> i32 {
    match mode {
        Bc1ApproxMode::NVidia => interp_5_nv(v0, v1),
        Bc1ApproxMode::Amd => interp_5_6_amd(c0, c1),
        Bc1ApproxMode::Ideal => interp_5_6_ideal(c0, c1),
        Bc1ApproxMode::IdealRound4 => interp_5_6_ideal_round(c0, c1),
    }
}

const fn interp_6(c0: i32, c1: i32, mode: Bc1ApproxMode) -> i32 {
    match mode {
        Bc1ApproxMode::NVidia => interp_6_nv(c0, c1),
        Bc1ApproxMode::Amd => interp_5_6_amd(c0, c1),
        Bc1ApproxMode::Ideal => interp_5_6_ideal(c0, c1),
        Bc1ApproxMode::IdealRound4 => interp_5_6_ideal_round(c0, c1),
    }
}

const fn interp_half_5(v0: i32, v1: i32, c0: i32, c1: i32, mode: Bc1ApproxMode) -> i32 {
    match mode {
        Bc1ApproxMode::NVidia => interp_half_5_nv(v0, v1),
        Bc1ApproxMode::Amd => interp_half_5_6_amd(c0, c1),
        Bc1ApproxMode::Ideal | Bc1ApproxMode::IdealRound4 => interp_half_5_6_ideal(c0, c1),
    }
}

const fn interp_half_6(c0: i32, c1: i32, mode: Bc1ApproxMode) -> i32 {
    match mode {
        Bc1ApproxMode::NVidia => interp_half_6_nv(c0, c1),
        Bc1ApproxMode::Amd => interp_half_5_6_amd(c0, c1),
        Bc1ApproxMode::Ideal | Bc1ApproxMode::IdealRound4 => interp_half_5_6_ideal(c0, c1),
    }
}

/// The best pair of endpoint values for one 8-bit value of a solid block, and its error.
#[derive(Clone, Copy, Default)]
struct Bc1MatchEntry {
    hi: u8,
    lo: u8,
    e: u8,
}

const fn prepare_bc1_single_color_table(
    expand: &[u8],
    mode: Bc1ApproxMode,
    half: bool,
) -> [Bc1MatchEntry; 256] {
    let size = expand.len() as i32;
    let is_ideal = matches!(mode, Bc1ApproxMode::Ideal | Bc1ApproxMode::IdealRound4);
    let empty = Bc1MatchEntry { hi: 0, lo: 0, e: 0 };
    let mut table = [empty; 256];
    let mut lowest_e = [256i32; 256];

    // 1. Evaluate all `lo == hi` pairs first (`<= 64` pairs): on ties, later `lo == hi` wins, and
    //    `lo == hi` always beats `lo != hi` on equal error.
    let mut eq_lo = 0i32;
    while eq_lo < size {
        let lo_e = expand[eq_lo as usize] as i32;
        let v = match (size == 32, half) {
            (true, false) => interp_5(eq_lo, eq_lo, lo_e, lo_e, mode),
            (false, false) => interp_6(lo_e, lo_e, mode),
            (true, true) => interp_half_5(eq_lo, eq_lo, lo_e, lo_e, mode),
            (false, true) => interp_half_6(lo_e, lo_e, mode),
        };
        let mut i = 0usize;
        while i < 256 {
            let e = iabs(v - i as i32) as i32;
            if e <= lowest_e[i] {
                table[i] = Bc1MatchEntry {
                    hi: eq_lo as u8,
                    lo: eq_lo as u8,
                    e: e as u8,
                };
                lowest_e[i] = e;
            }
            i += 1;
        }
        eq_lo += 1;
    }

    // 2. Group `lo != hi` pairs (`<= 4,032` pairs) by their interpolated 8-bit value `v`: within
    //    each `v`, only the earliest `(lo, hi)` achieving minimum `penalty` can ever win on `<`.
    let mut neq_pen = [1000i32; 256];
    let mut neq_rank = [u32::MAX; 256];
    let mut neq_hi = [0u8; 256];
    let mut neq_lo = [0u8; 256];
    let mut rank = 0u32;
    let mut lo = 0i32;
    while lo < size {
        let lo_e = expand[lo as usize] as i32;
        let mut hi = 0i32;
        while hi < size {
            if lo != hi {
                let hi_e = expand[hi as usize] as i32;
                let v = match (size == 32, half) {
                    (true, false) => interp_5(hi, lo, hi_e, lo_e, mode),
                    (false, false) => interp_6(hi_e, lo_e, mode),
                    (true, true) => interp_half_5(hi, lo, hi_e, lo_e, mode),
                    (false, true) => interp_half_6(hi_e, lo_e, mode),
                };
                let pen = if is_ideal {
                    ((iabs(hi_e - lo_e) * 3) / 100) as i32
                } else {
                    0
                };
                let vu = v as usize;
                if pen < neq_pen[vu] {
                    neq_pen[vu] = pen;
                    neq_rank[vu] = rank;
                    neq_hi[vu] = hi as u8;
                    neq_lo[vu] = lo as u8;
                }
            }
            rank += 1;
            hi += 1;
        }
        lo += 1;
    }

    // 3. For each target `i`, check only `v` within `|v - i| < lowest_e[i]` (at most ~9 buckets).
    //    `best_rank` starts at `0` (the rank of `lo == hi == 0`), and every `lo != hi` pair has
    //    `neq_rank >= 1`, so `lo != hi` can never overwrite `lo == hi` on a tie (`e == best_e`).
    let mut i = 0usize;
    while i < 256 {
        let mut best_e = lowest_e[i];
        let mut best_rank = 0u32;
        if best_e > 0 {
            let lo_bound = i as i32 - (best_e - 1);
            let hi_bound = i as i32 + (best_e - 1);
            let v_min = if lo_bound < 0 { 0 } else { lo_bound as usize };
            let v_max = if hi_bound > 255 {
                255
            } else {
                hi_bound as usize
            };
            let mut vu = v_min;
            while vu <= v_max {
                let pen = neq_pen[vu];
                if pen < 1000 {
                    let e = iabs(vu as i32 - i as i32) as i32 + pen;
                    if e < best_e || (e == best_e && neq_rank[vu] < best_rank) {
                        best_e = e;
                        best_rank = neq_rank[vu];
                        table[i] = Bc1MatchEntry {
                            hi: neq_hi[vu],
                            lo: neq_lo[vu],
                            e: e as u8,
                        };
                    }
                }
                vu += 1;
            }
        }
        i += 1;
    }
    table
}

// This table is: 9 * (w * w), 9 * ((1.0f - w) * w), 9 * ((1.0f - w) * (1.0f - w))
// where w is [0,1/3,2/3,1]. 9 is the perfect multiplier.
const WEIGHT_VALS4: [u32; 4] = [0x0000_0009, 0x0001_0204, 0x0004_0201, 0x0009_0000];

// multiplier is 4 for 3-color
const WEIGHT_VALS3: [u32; 3] = [0x0000_0004, 0x0004_0000, 0x0001_0101];

/// `compute_selector_factors4` and `compute_selector_factors3`: (iz00, iz10, iz11) for the
/// weights of a histogram of selectors.
const fn compute_selector_factors(weight_accum: u32, numerator: f32) -> [f32; 3] {
    let z00 = ((weight_accum >> 16) & 0xFF) as f32;
    let z10 = ((weight_accum >> 8) & 0xFF) as f32;
    let z11 = (weight_accum & 0xFF) as f32;
    let z01 = z10;

    let mut det = z00 * z11 - z01 * z10;
    if det.abs() < 1e-8f32 {
        det = 0.0;
    } else {
        det = (numerator / 255.0f32) / det;
    }

    [z11 * det, -z10 * det, z00 * det]
}

#[inline]
fn lookup_total_ordering_index4(hash: &[u16; 4096], hist: [u8; 4]) -> u32 {
    if hist[0] == 16 {
        TOTAL_ORDER_4_0_16
    } else if hist[1] == 16 {
        TOTAL_ORDER_4_1_16
    } else if hist[2] == 16 {
        TOTAL_ORDER_4_2_16
    } else if hist[3] == 16 {
        TOTAL_ORDER_4_3_16
    } else {
        // Must sum to 16, so m_hist[3] isn't needed.
        u32::from(
            hash[usize::from(hist[0]) | (usize::from(hist[1]) << 4) | (usize::from(hist[2]) << 8)],
        )
    }
}

#[inline]
fn lookup_total_ordering_index3(hash: &[u16; 256], hist: [u8; 3]) -> u32 {
    if hist[0] == 16 {
        TOTAL_ORDER_3_0_16
    } else if hist[1] == 16 {
        TOTAL_ORDER_3_1_16
    } else if hist[2] == 16 {
        TOTAL_ORDER_3_2_16
    } else {
        // Must sum to 16, so m_hist[2] isn't needed.
        u32::from(hash[usize::from(hist[0]) | (usize::from(hist[1]) << 4)])
    }
}

struct RgbcxTables {
    match5_equals_1: [Bc1MatchEntry; 256],
    match6_equals_1: [Bc1MatchEntry; 256],
    match5_half: [Bc1MatchEntry; 256],
    match6_half: [Bc1MatchEntry; 256],
    total_ordering4_hash: [u16; 4096],
    selector_factors4: [[f32; 3]; NUM_UNIQUE_TOTAL_ORDERINGS4],
    total_ordering3_hash: [u16; 256],
    selector_factors3: [[f32; 3]; NUM_UNIQUE_TOTAL_ORDERINGS3],
}

/// The encoder for BC1 and BC3 blocks: the tables `rgbcx::init` makes, for one way of
/// interpolating.
#[derive(Clone, Copy)]
pub struct Rgbcx {
    approx_mode: Bc1ApproxMode,
    tables: &'static RgbcxTables,
}

impl core::fmt::Debug for Rgbcx {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Rgbcx")
            .field("approx_mode", &self.approx_mode)
            .finish_non_exhaustive()
    }
}

impl Default for Rgbcx {
    fn default() -> Rgbcx {
        Rgbcx::new(Bc1ApproxMode::Ideal)
    }
}

/// The results of the search for a BC1 block's endpoints and selectors.
#[derive(Clone, Copy, Default)]
struct Bc1EncodeResults {
    lr: i32,
    lg: i32,
    lb: i32,
    hr: i32,
    hg: i32,
    hb: i32,
    sels: [u8; 16],
    is_3color: bool,
}

type Vec3F = [f32; 3];

impl Rgbcx {
    /// `rgbcx::init`: the encoder with its tables. `mode` is how the blocks will be decoded.
    /// The tables of a mode are made the first time and shared without heap allocation from
    /// then on.
    #[must_use]
    pub fn new(mode: Bc1ApproxMode) -> Rgbcx {
        #[cfg(feature = "std")]
        {
            static TABLES: [std::sync::OnceLock<RgbcxTables>; 4] =
                [const { std::sync::OnceLock::new() }; 4];
            let tables = TABLES[mode as usize].get_or_init(|| Rgbcx::make_tables(mode));
            Rgbcx {
                approx_mode: mode,
                tables,
            }
        }
        #[cfg(not(feature = "std"))]
        {
            static IDEAL: RgbcxTables = Rgbcx::make_tables(Bc1ApproxMode::Ideal);
            static NVIDIA: RgbcxTables = Rgbcx::make_tables(Bc1ApproxMode::NVidia);
            static AMD: RgbcxTables = Rgbcx::make_tables(Bc1ApproxMode::Amd);
            static IDEAL_ROUND4: RgbcxTables = Rgbcx::make_tables(Bc1ApproxMode::IdealRound4);
            let tables = match mode {
                Bc1ApproxMode::Ideal => &IDEAL,
                Bc1ApproxMode::NVidia => &NVIDIA,
                Bc1ApproxMode::Amd => &AMD,
                Bc1ApproxMode::IdealRound4 => &IDEAL_ROUND4,
            };
            Rgbcx {
                approx_mode: mode,
                tables,
            }
        }
    }

    /// Makes the tables.
    const fn make_tables(mode: Bc1ApproxMode) -> RgbcxTables {
        let mut bc1_expand5 = [0u8; 32];
        let mut i = 0usize;
        while i < 32 {
            bc1_expand5[i] = ((i << 3) | (i >> 2)) as u8;
            i += 1;
        }
        let mut bc1_expand6 = [0u8; 64];
        let mut i = 0usize;
        while i < 64 {
            bc1_expand6[i] = ((i << 2) | (i >> 4)) as u8;
            i += 1;
        }

        let mut total_ordering4_hash = [0u16; 4096];
        let mut selector_factors4 = [[0.0f32; 3]; NUM_UNIQUE_TOTAL_ORDERINGS4];
        let mut i = 0usize;
        while i < NUM_UNIQUE_TOTAL_ORDERINGS4 {
            let hist = UNIQUE_TOTAL_ORDERS4[i];
            if hist[0] != 16 && hist[1] != 16 && hist[2] != 16 && hist[3] != 16 {
                let index =
                    (hist[0] as usize) | ((hist[1] as usize) << 4) | ((hist[2] as usize) << 8);
                total_ordering4_hash[index] = i as u16;
            }
            let mut weight_accum = 0u32;
            let mut sel = 0usize;
            while sel < 4 {
                weight_accum += WEIGHT_VALS4[sel] * (hist[sel] as u32);
                sel += 1;
            }
            selector_factors4[i] = compute_selector_factors(weight_accum, 3.0);
            i += 1;
        }

        let mut total_ordering3_hash = [0u16; 256];
        let mut selector_factors3 = [[0.0f32; 3]; NUM_UNIQUE_TOTAL_ORDERINGS3];
        let mut i = 0usize;
        while i < NUM_UNIQUE_TOTAL_ORDERINGS3 {
            let hist = UNIQUE_TOTAL_ORDERS3[i];
            if hist[0] != 16 && hist[1] != 16 && hist[2] != 16 {
                let index = (hist[0] as usize) | ((hist[1] as usize) << 4);
                total_ordering3_hash[index] = i as u16;
            }
            let mut weight_accum = 0u32;
            let mut sel = 0usize;
            while sel < 3 {
                weight_accum += WEIGHT_VALS3[sel] * (hist[sel] as u32);
                sel += 1;
            }
            selector_factors3[i] = compute_selector_factors(weight_accum, 2.0);
            i += 1;
        }

        RgbcxTables {
            match5_equals_1: prepare_bc1_single_color_table(&bc1_expand5, mode, false),
            match6_equals_1: prepare_bc1_single_color_table(&bc1_expand6, mode, false),
            match5_half: prepare_bc1_single_color_table(&bc1_expand5, mode, true),
            match6_half: prepare_bc1_single_color_table(&bc1_expand6, mode, true),
            total_ordering4_hash,
            selector_factors4,
            total_ordering3_hash,
            selector_factors3,
        }
    }

    /// The way of interpolating this encoder was made for.
    #[must_use]
    pub fn approx_mode(&self) -> Bc1ApproxMode {
        self.approx_mode
    }

    /// Optimally encodes a solid colour block to BC1 format.
    pub fn encode_bc1_solid_block(
        &self,
        dst: &mut [u8; 8],
        fr: u32,
        fg: u32,
        fb: u32,
        allow_3color: bool,
    ) {
        let (fr, fg, fb) = (fr as usize & 255, fg as usize & 255, fb as usize & 255);
        let mut mask = 0xAAu32;
        let (mut max16, mut min16) = (-1i32, 0i32);

        if allow_3color {
            let err4 = u32::from(self.tables.match5_equals_1[fr].e)
                + u32::from(self.tables.match6_equals_1[fg].e)
                + u32::from(self.tables.match5_equals_1[fb].e);
            let err3 = u32::from(self.tables.match5_half[fr].e)
                + u32::from(self.tables.match6_half[fg].e)
                + u32::from(self.tables.match5_half[fb].e);

            if err3 < err4 {
                max16 = (i32::from(self.tables.match5_half[fr].hi) << 11)
                    | (i32::from(self.tables.match6_half[fg].hi) << 5)
                    | i32::from(self.tables.match5_half[fb].hi);
                min16 = (i32::from(self.tables.match5_half[fr].lo) << 11)
                    | (i32::from(self.tables.match6_half[fg].lo) << 5)
                    | i32::from(self.tables.match5_half[fb].lo);

                if max16 > min16 {
                    core::mem::swap(&mut max16, &mut min16);
                }
            }
        }

        if max16 == -1 {
            max16 = (i32::from(self.tables.match5_equals_1[fr].hi) << 11)
                | (i32::from(self.tables.match6_equals_1[fg].hi) << 5)
                | i32::from(self.tables.match5_equals_1[fb].hi);
            min16 = (i32::from(self.tables.match5_equals_1[fr].lo) << 11)
                | (i32::from(self.tables.match6_equals_1[fg].lo) << 5)
                | i32::from(self.tables.match5_equals_1[fb].lo);

            if min16 == max16 {
                // Always forbid 3 color blocks
                // This is to guarantee that BC3 blocks never use punchthrough alpha
                // (3 color) mode, which isn't supported on some (all?) GPU's.
                mask = 0;

                // Make l > h
                if min16 > 0 {
                    min16 -= 1;
                } else {
                    // l = h = 0
                    max16 = 1;
                    min16 = 0;
                    mask = 0x55;
                }
            }

            if max16 < min16 {
                core::mem::swap(&mut max16, &mut min16);
                mask ^= 0x55;
            }
        }

        dst[..2].copy_from_slice(&(max16 as u16).to_le_bytes());
        dst[2..4].copy_from_slice(&(min16 as u16).to_le_bytes());
        dst[4..].fill(mask as u8);
    }
}

fn compute_least_squares_endpoints4_rgb_sums(
    xl: &mut Vec3F,
    xh: &mut Vec3F,
    total: [i32; 3],
    iz: [f32; 3],
    s: usize,
    sums: &[[u32; 17]; 3],
) {
    let (iz00, iz10, iz11) = (iz[0], iz[1], iz[2]);
    let iz01 = iz10;

    let order = &UNIQUE_TOTAL_ORDERS4[s];
    let f1 = usize::from(order[0]);
    let f2 = f1 + usize::from(order[1]);
    let f3 = f2 + usize::from(order[2]);
    for c in 0..3 {
        let sum = &sums[c];
        let uq00 = (sum[f2].wrapping_sub(sum[f1]))
            .wrapping_add((sum[f3].wrapping_sub(sum[f2])).wrapping_mul(2))
            .wrapping_add((sum[16].wrapping_sub(sum[f3])).wrapping_mul(3));
        let q10 = ((total[c].wrapping_mul(3) as u32).wrapping_sub(uq00)) as f32;
        xl[c] = iz00 * uq00 as f32 + iz01 * q10;
        xh[c] = iz10 * uq00 as f32 + iz11 * q10;
    }
}

fn compute_least_squares_endpoints4_rgb(
    colors: &[Color32; 16],
    selectors: &[u8; 16],
    xl: &mut Vec3F,
    xh: &mut Vec3F,
    total: [i32; 3],
) -> bool {
    let mut uq00 = [0u32; 3];
    let mut weight_accum = 0u32;
    for i in 0..16 {
        let sel = u32::from(selectors[i] & 3);
        weight_accum += WEIGHT_VALS4[sel as usize];
        for c in 0..3 {
            uq00[c] += sel * u32::from(colors[i][c]);
        }
    }

    let z00 = ((weight_accum >> 16) & 0xFF) as f32;
    let z10 = ((weight_accum >> 8) & 0xFF) as f32;
    let z11 = (weight_accum & 0xFF) as f32;
    let z01 = z10;

    let mut det = z00 * z11 - z01 * z10;
    if det.abs() < 1e-8f32 {
        return false;
    }

    det = (3.0f32 / 255.0f32) / det;

    let iz00 = z11 * det;
    let iz01 = -z01 * det;
    let iz10 = -z10 * det;
    let iz11 = z00 * det;

    for c in 0..3 {
        let q10 = (total[c].wrapping_mul(3) as u32).wrapping_sub(uq00[c]) as i32;
        xl[c] = iz00 * uq00[c] as f32 + iz01 * q10 as f32;
        xh[c] = iz10 * uq00[c] as f32 + iz11 * q10 as f32;
    }
    true
}

fn compute_least_squares_endpoints3_rgb_sums(
    xl: &mut Vec3F,
    xh: &mut Vec3F,
    total: [i32; 3],
    iz: [f32; 3],
    s: usize,
    sums: &[[u32; 17]; 3],
) {
    let (iz00, iz10, iz11) = (iz[0], iz[1], iz[2]);
    let iz01 = iz10;

    // Compensates for BC1 3-color ordering, which is selector 0, 2, 1
    let order = &UNIQUE_TOTAL_ORDERS3[s];
    let f1 = usize::from(order[0]);
    let f2 = f1 + usize::from(order[2]);
    for c in 0..3 {
        let sum = &sums[c];
        let uq00 = (sum[16].wrapping_sub(sum[f2]))
            .wrapping_mul(2)
            .wrapping_add(sum[f2].wrapping_sub(sum[f1]));
        let q10 = ((total[c].wrapping_mul(2) as u32).wrapping_sub(uq00)) as f32;
        xl[c] = iz00 * uq00 as f32 + iz01 * q10;
        xh[c] = iz10 * uq00 as f32 + iz11 * q10;
    }
}

fn compute_least_squares_endpoints3_rgb(
    use_black: bool,
    colors: &[Color32; 16],
    selectors: &[u8; 16],
    xl: &mut Vec3F,
    xh: &mut Vec3F,
) -> bool {
    const TRAN: [i32; 3] = [0, 2, 1];
    let mut uq00 = [0i32; 3];
    let mut weight_accum = 0u32;
    let mut total = [0i32; 3];
    for i in 0..16 {
        let color = colors[i];
        if use_black && (color[0] | color[1] | color[2]) < 4 {
            continue;
        }

        let sel = selectors[i] & 3;
        if sel == 3 {
            continue;
        }

        weight_accum += WEIGHT_VALS3[usize::from(sel)];

        let tsel = TRAN[usize::from(sel)];
        for c in 0..3 {
            uq00[c] += tsel * i32::from(color[c]);
            total[c] += i32::from(color[c]);
        }
    }

    let z00 = ((weight_accum >> 16) & 0xFF) as f32;
    let z10 = ((weight_accum >> 8) & 0xFF) as f32;
    let z11 = (weight_accum & 0xFF) as f32;
    let z01 = z10;

    let mut det = z00 * z11 - z01 * z10;
    if det.abs() < 1e-8f32 {
        return false;
    }

    det = (2.0f32 / 255.0f32) / det;

    let iz00 = z11 * det;
    let iz01 = -z01 * det;
    let iz10 = -z10 * det;
    let iz11 = z00 * det;

    for c in 0..3 {
        let q10 = total[c] * 2 - uq00[c];
        xl[c] = iz00 * uq00[c] as f32 + iz01 * q10 as f32;
        xh[c] = iz10 * uq00[c] as f32 + iz11 * q10 as f32;
    }
    true
}

fn precise_round_565(xl: &Vec3F, xh: &Vec3F) -> [i32; 6] {
    let mut trial_lr = f2i(xl[0] * 31.0f32);
    let mut trial_lg = f2i(xl[1] * 63.0f32);
    let mut trial_lb = f2i(xl[2] * 31.0f32);
    let mut trial_hr = f2i(xh[0] * 31.0f32);
    let mut trial_hg = f2i(xh[1] * 63.0f32);
    let mut trial_hb = f2i(xh[2] * 31.0f32);

    if (trial_lr | trial_lb | trial_hr | trial_hb) as u32 > 31 {
        let fix = |v: i32| if v as u32 > 31 { (!v >> 31) & 31 } else { v };
        trial_lr = fix(trial_lr);
        trial_hr = fix(trial_hr);
        trial_lb = fix(trial_lb);
        trial_hb = fix(trial_hb);
    }

    if (trial_lg | trial_hg) as u32 > 63 {
        let fix = |v: i32| if v as u32 > 63 { (!v >> 31) & 63 } else { v };
        trial_lg = fix(trial_lg);
        trial_hg = fix(trial_hg);
    }

    trial_lr = (trial_lr + i32::from(xl[0] > MIDPOINT5[trial_lr as usize])) & 31;
    trial_lg = (trial_lg + i32::from(xl[1] > MIDPOINT6[trial_lg as usize])) & 63;
    trial_lb = (trial_lb + i32::from(xl[2] > MIDPOINT5[trial_lb as usize])) & 31;

    trial_hr = (trial_hr + i32::from(xh[0] > MIDPOINT5[trial_hr as usize])) & 31;
    trial_hg = (trial_hg + i32::from(xh[1] > MIDPOINT6[trial_hg as usize])) & 63;
    trial_hb = (trial_hb + i32::from(xh[2] > MIDPOINT5[trial_hb as usize])) & 31;

    [trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb]
}

fn precise_round_565_noscale(mut xl: Vec3F, mut xh: Vec3F) -> [i32; 6] {
    for c in 0..3 {
        xl[c] *= 1.0f32 / 255.0f32;
    }
    for c in 0..3 {
        xh[c] *= 1.0f32 / 255.0f32;
    }
    precise_round_565(&xl, &xh)
}

#[inline]
fn pack_unscaled_color(r: i32, g: i32, b: i32) -> u32 {
    u32::from((b as u32 | ((g as u32) << 5) | ((r as u32) << 11)) as u16)
}

fn bc1_encode4(
    dst: &mut [u8; 8],
    lr: i32,
    lg: i32,
    lb: i32,
    hr: i32,
    hg: i32,
    hb: i32,
    sels: &[u8; 16],
    keep_selectors: bool,
) {
    const SEL_TRANS: [u32; 4] = [0, 2, 3, 1];
    let mut lc16 = pack_unscaled_color(lr, lg, lb);
    let mut hc16 = pack_unscaled_color(hr, hg, hb);

    // Always forbid 3 color blocks
    if lc16 == hc16 && !keep_selectors {
        let mut mask = 0u8;

        // Make l > h
        if hc16 > 0 {
            hc16 -= 1;
        } else {
            // lc16 = hc16 = 0
            hc16 = 0;
            lc16 = 1;
            mask = 0x55; // select hc16
        }

        dst[..2].copy_from_slice(&(lc16 as u16).to_le_bytes());
        dst[2..4].copy_from_slice(&(hc16 as u16).to_le_bytes());
        dst[4..].fill(mask);
    } else {
        let mut invert_mask = 0u8;
        if lc16 == hc16 {
            if hc16 > 0 {
                hc16 -= 1;
            } else {
                lc16 = 1;
                hc16 = 0;
                invert_mask = 0x55;
            }
        } else if lc16 < hc16 {
            core::mem::swap(&mut lc16, &mut hc16);
            invert_mask = 0x55;
        }

        dst[..2].copy_from_slice(&(lc16 as u16).to_le_bytes());
        dst[2..4].copy_from_slice(&(hc16 as u16).to_le_bytes());

        let mut packed_sels = 0u32;
        for i in 0..16 {
            packed_sels |= SEL_TRANS[usize::from(sels[i]) & 3] << (i * 2);
        }

        dst[4] = packed_sels as u8 ^ invert_mask;
        dst[5] = (packed_sels >> 8) as u8 ^ invert_mask;
        dst[6] = (packed_sels >> 16) as u8 ^ invert_mask;
        dst[7] = (packed_sels >> 24) as u8 ^ invert_mask;
    }
}

fn bc1_encode3(
    dst: &mut [u8; 8],
    lr: i32,
    lg: i32,
    lb: i32,
    hr: i32,
    hg: i32,
    hb: i32,
    sels: &[u8; 16],
) {
    let mut lc16 = pack_unscaled_color(lr, lg, lb);
    let mut hc16 = pack_unscaled_color(hr, hg, hb);

    let mut invert_flag = false;
    if lc16 > hc16 {
        core::mem::swap(&mut lc16, &mut hc16);
        invert_flag = true;
    }

    dst[..2].copy_from_slice(&(lc16 as u16).to_le_bytes());
    dst[2..4].copy_from_slice(&(hc16 as u16).to_le_bytes());

    let mut packed_sels = 0u32;
    if invert_flag {
        const SEL_TRANS_INV: [u32; 4] = [1, 0, 2, 3];
        for i in 0..16 {
            packed_sels |= SEL_TRANS_INV[usize::from(sels[i]) & 3] << (i * 2);
        }
    } else {
        for i in 0..16 {
            packed_sels |= u32::from(sels[i] & 3) << (i * 2);
        }
    }

    dst[4..].copy_from_slice(&packed_sels.to_le_bytes());
}

/// The pixels sorted along the line between two endpoints, as sums of each colour over the
/// pixels before each place: `r_sum`, `g_sum` and `b_sum`, with the totals at [16].
fn sums_along_axis(
    pixels: &[Color32; 16],
    lr: i32,
    lg: i32,
    lb: i32,
    hr: i32,
    hg: i32,
    hb: i32,
    total: [i32; 3],
) -> [[u32; 17]; 3] {
    let r0 = (lr << 3) | (lr >> 2);
    let g0 = (lg << 2) | (lg >> 4);
    let b0 = (lb << 3) | (lb >> 2);
    let r3 = (hr << 3) | (hr >> 2);
    let g3 = (hg << 2) | (hg >> 4);
    let b3 = (hb << 3) | (hb >> 2);

    let (ar, ag, ab) = (r3 - r0, g3 - g0, b3 - b0);
    let v_ar = I4::splat(ar);
    let v_ag = I4::splat(ag);
    let v_ab = I4::splat(ab);
    let v_base = I4::splat(0x0100_0000);

    let mut dots = [0i32; 16];
    for row in 0..4 {
        let base = row * 4;
        let r = I4::from_array([
            i32::from(pixels[base][0]),
            i32::from(pixels[base + 1][0]),
            i32::from(pixels[base + 2][0]),
            i32::from(pixels[base + 3][0]),
        ]);
        let g = I4::from_array([
            i32::from(pixels[base][1]),
            i32::from(pixels[base + 1][1]),
            i32::from(pixels[base + 2][1]),
            i32::from(pixels[base + 3][1]),
        ]);
        let b = I4::from_array([
            i32::from(pixels[base][2]),
            i32::from(pixels[base + 1][2]),
            i32::from(pixels[base + 2][2]),
            i32::from(pixels[base + 3][2]),
        ]);
        let idx = I4::from_array([
            base as i32,
            (base + 1) as i32,
            (base + 2) as i32,
            (base + 3) as i32,
        ]);
        let d = v_base.add(r.mul(v_ar).add(g.mul(v_ag)).add(b.mul(v_ab)));
        dots[base..base + 4].copy_from_slice(&d.shl(4).add(idx).to_array());
    }

    dots.sort_unstable();

    let mut sums = [[0u32; 17]; 3];
    let mut running = [0u32; 3];
    for i in 0..16 {
        let p = (dots[i] & 15) as usize;
        for c in 0..3 {
            sums[c][i] = running[c];
            running[c] += u32::from(pixels[p][c]);
        }
    }
    for c in 0..3 {
        sums[c][16] = total[c] as u32;
    }
    sums
}

impl Rgbcx {
    fn bc1_get_block_colors4(
        &self,
        lr: u32,
        lg: u32,
        lb: u32,
        hr: u32,
        hg: u32,
        hb: u32,
    ) -> [[u32; 4]; 3] {
        let mut block_r = [0u32; 4];
        let mut block_g = [0u32; 4];
        let mut block_b = [0u32; 4];
        block_r[0] = (lr << 3) | (lr >> 2);
        block_g[0] = (lg << 2) | (lg >> 4);
        block_b[0] = (lb << 3) | (lb >> 2);
        block_r[3] = (hr << 3) | (hr >> 2);
        block_g[3] = (hg << 2) | (hg >> 4);
        block_b[3] = (hb << 3) | (hb >> 2);

        match self.approx_mode {
            Bc1ApproxMode::Ideal => {
                for block in [&mut block_r, &mut block_g, &mut block_b] {
                    block[1] = (block[0] * 2 + block[3]) / 3;
                    block[2] = (block[3] * 2 + block[0]) / 3;
                }
            }
            Bc1ApproxMode::IdealRound4 => {
                for block in [&mut block_r, &mut block_g, &mut block_b] {
                    block[1] = (block[0] * 2 + block[3] + 1) / 3;
                    block[2] = (block[3] * 2 + block[0] + 1) / 3;
                }
            }
            Bc1ApproxMode::Amd => {
                for block in [&mut block_r, &mut block_g, &mut block_b] {
                    block[1] = interp_5_6_amd(block[0] as i32, block[3] as i32) as u32;
                    block[2] = interp_5_6_amd(block[3] as i32, block[0] as i32) as u32;
                }
            }
            Bc1ApproxMode::NVidia => {
                block_r[1] = interp_5_nv(lr as i32, hr as i32) as u32;
                block_g[1] = interp_6_nv(block_g[0] as i32, block_g[3] as i32) as u32;
                block_b[1] = interp_5_nv(lb as i32, hb as i32) as u32;
                block_r[2] = interp_5_nv(hr as i32, lr as i32) as u32;
                block_g[2] = interp_6_nv(block_g[3] as i32, block_g[0] as i32) as u32;
                block_b[2] = interp_5_nv(hb as i32, lb as i32) as u32;
            }
        }
        [block_r, block_g, block_b]
    }

    /// The three colours of a 3-colour block; the fourth of each row is zero (black).
    fn bc1_get_block_colors3(
        &self,
        lr: u32,
        lg: u32,
        lb: u32,
        hr: u32,
        hg: u32,
        hb: u32,
    ) -> [[u32; 4]; 3] {
        let mut block_r = [0u32; 4];
        let mut block_g = [0u32; 4];
        let mut block_b = [0u32; 4];
        block_r[0] = (lr << 3) | (lr >> 2);
        block_g[0] = (lg << 2) | (lg >> 4);
        block_b[0] = (lb << 3) | (lb >> 2);
        block_r[1] = (hr << 3) | (hr >> 2);
        block_g[1] = (hg << 2) | (hg >> 4);
        block_b[1] = (hb << 3) | (hb >> 2);

        match self.approx_mode {
            Bc1ApproxMode::Ideal | Bc1ApproxMode::IdealRound4 => {
                block_r[2] = (block_r[0] + block_r[1]) / 2;
                block_g[2] = (block_g[0] + block_g[1]) / 2;
                block_b[2] = (block_b[0] + block_b[1]) / 2;
            }
            Bc1ApproxMode::Amd => {
                block_r[2] = interp_half_5_6_amd(block_r[0] as i32, block_r[1] as i32) as u32;
                block_g[2] = interp_half_5_6_amd(block_g[0] as i32, block_g[1] as i32) as u32;
                block_b[2] = interp_half_5_6_amd(block_b[0] as i32, block_b[1] as i32) as u32;
            }
            Bc1ApproxMode::NVidia => {
                block_r[2] = interp_half_5_nv(lr as i32, hr as i32) as u32;
                block_g[2] = interp_half_6_nv(block_g[0] as i32, block_g[1] as i32) as u32;
                block_b[2] = interp_half_5_nv(lb as i32, hb as i32) as u32;
            }
        }
        [block_r, block_g, block_b]
    }

    fn bc1_find_sels4_noerr(
        &self,
        pixels: &[Color32; 16],
        lr: i32,
        lg: i32,
        lb: i32,
        hr: i32,
        hg: i32,
        hb: i32,
        sels: &mut [u8; 16],
        force_selectors: Option<&[u8; 16]>,
    ) {
        if let Some(forced) = force_selectors {
            *sels = *forced;
            return;
        }

        let [block_r, block_g, block_b] = self.bc1_get_block_colors4(
            lr as u32, lg as u32, lb as u32, hr as u32, hg as u32, hb as u32,
        );

        let mut ar = block_r[3] as i32 - block_r[0] as i32;
        let mut ag = block_g[3] as i32 - block_g[0] as i32;
        let mut ab = block_b[3] as i32 - block_b[0] as i32;

        let mut dots = [0i32; 4];
        for i in 0..4 {
            dots[i] = block_r[i] as i32 * ar + block_g[i] as i32 * ag + block_b[i] as i32 * ab;
        }

        let (t0, t1, t2) = (dots[0] + dots[1], dots[1] + dots[2], dots[2] + dots[3]);

        ar *= 2;
        ag *= 2;
        ab *= 2;

        let v_ar = I4::splat(ar);
        let v_ag = I4::splat(ag);
        let v_ab = I4::splat(ab);
        let v_t0 = I4::splat(t0);
        let v_t1 = I4::splat(t1);
        let v_t2 = I4::splat(t2);
        let v_zero = I4::splat(0);
        let v_one = I4::splat(1);
        let v_three = I4::splat(3);

        for row in 0..4 {
            let base = row * 4;
            let r = I4::from_array([
                i32::from(pixels[base][0]),
                i32::from(pixels[base + 1][0]),
                i32::from(pixels[base + 2][0]),
                i32::from(pixels[base + 3][0]),
            ]);
            let g = I4::from_array([
                i32::from(pixels[base][1]),
                i32::from(pixels[base + 1][1]),
                i32::from(pixels[base + 2][1]),
                i32::from(pixels[base + 3][1]),
            ]);
            let b = I4::from_array([
                i32::from(pixels[base][2]),
                i32::from(pixels[base + 1][2]),
                i32::from(pixels[base + 2][2]),
                i32::from(pixels[base + 3][2]),
            ]);
            let d = r.mul(v_ar).add(g.mul(v_ag)).add(b.mul(v_ab));
            let rank = d
                .where_less_eq(v_t0, v_one, v_zero)
                .add(d.where_less(v_t1, v_one, v_zero))
                .add(d.where_less(v_t2, v_one, v_zero));
            let sel = v_three.sub(rank).to_array();
            for lane in 0..4 {
                sels[base + lane] = sel[lane] as u8;
            }
        }
    }

    fn bc1_find_sels4_fasterr(
        &self,
        pixels: &[Color32; 16],
        lr: i32,
        lg: i32,
        lb: i32,
        hr: i32,
        hg: i32,
        hb: i32,
        sels: &mut [u8; 16],
        cur_err: u32,
    ) -> u32 {
        let [block_r, block_g, block_b] = self.bc1_get_block_colors4(
            lr as u32, lg as u32, lb as u32, hr as u32, hg as u32, hb as u32,
        );

        let mut ar = block_r[3] as i32 - block_r[0] as i32;
        let mut ag = block_g[3] as i32 - block_g[0] as i32;
        let mut ab = block_b[3] as i32 - block_b[0] as i32;

        let mut dots = [0i32; 4];
        for i in 0..4 {
            dots[i] = block_r[i] as i32 * ar + block_g[i] as i32 * ag + block_b[i] as i32 * ab;
        }

        let (t0, t1, t2) = (dots[0] + dots[1], dots[1] + dots[2], dots[2] + dots[3]);

        ar *= 2;
        ag *= 2;
        ab *= 2;

        let v_ar = I4::splat(ar);
        let v_ag = I4::splat(ag);
        let v_ab = I4::splat(ab);
        let v_t0 = I4::splat(t0);
        let v_t1 = I4::splat(t1);
        let v_t2 = I4::splat(t2);
        let v_zero = I4::splat(0);
        let v_one = I4::splat(1);
        let v_three = I4::splat(3);

        let mut total_err = 0u32;

        for row in 0..4 {
            let base = row * 4;
            let r = I4::from_array([
                i32::from(pixels[base][0]),
                i32::from(pixels[base + 1][0]),
                i32::from(pixels[base + 2][0]),
                i32::from(pixels[base + 3][0]),
            ]);
            let g = I4::from_array([
                i32::from(pixels[base][1]),
                i32::from(pixels[base + 1][1]),
                i32::from(pixels[base + 2][1]),
                i32::from(pixels[base + 3][1]),
            ]);
            let b = I4::from_array([
                i32::from(pixels[base][2]),
                i32::from(pixels[base + 1][2]),
                i32::from(pixels[base + 2][2]),
                i32::from(pixels[base + 3][2]),
            ]);
            let d = r.mul(v_ar).add(g.mul(v_ag)).add(b.mul(v_ab));
            let rank = d
                .where_less_eq(v_t0, v_one, v_zero)
                .add(d.where_less(v_t1, v_one, v_zero))
                .add(d.where_less(v_t2, v_one, v_zero));
            let sel = v_three.sub(rank).to_array();
            for lane in 0..4 {
                sels[base + lane] = sel[lane] as u8;
            }
            let br = I4::from_array([
                block_r[sel[0] as usize] as i32,
                block_r[sel[1] as usize] as i32,
                block_r[sel[2] as usize] as i32,
                block_r[sel[3] as usize] as i32,
            ]);
            let bg = I4::from_array([
                block_g[sel[0] as usize] as i32,
                block_g[sel[1] as usize] as i32,
                block_g[sel[2] as usize] as i32,
                block_g[sel[3] as usize] as i32,
            ]);
            let bb = I4::from_array([
                block_b[sel[0] as usize] as i32,
                block_b[sel[1] as usize] as i32,
                block_b[sel[2] as usize] as i32,
                block_b[sel[3] as usize] as i32,
            ]);
            let dr = r.sub(br);
            let dg = g.sub(bg);
            let db = b.sub(bb);
            let row_err = dr.mul(dr).add(dg.mul(dg)).add(db.mul(db)).sum() as u32;
            total_err = total_err.wrapping_add(row_err);

            if total_err >= cur_err {
                break;
            }
        }

        total_err
    }

    #[allow(clippy::too_many_lines)]
    fn bc1_find_sels4_check2_err(
        &self,
        pixels: &[Color32; 16],
        lr: i32,
        lg: i32,
        lb: i32,
        hr: i32,
        hg: i32,
        hb: i32,
        sels: &mut [u8; 16],
        cur_err: u32,
    ) -> u32 {
        let [block_r, block_g, block_b] = self.bc1_get_block_colors4(
            lr as u32, lg as u32, lb as u32, hr as u32, hg as u32, hb as u32,
        );

        let dr = block_r[3] as i32 - block_r[0] as i32;
        let dg = block_g[3] as i32 - block_g[0] as i32;
        let db = block_b[3] as i32 - block_b[0] as i32;

        let f = 4.0f32 / ((squarei(dr) + squarei(dg) + squarei(db)) as f32 + 0.000_001_25_f32);
        let v_br0 = I4::splat(block_r[0] as i32);
        let v_bg0 = I4::splat(block_g[0] as i32);
        let v_bb0 = I4::splat(block_b[0] as i32);
        let v_dr = I4::splat(dr);
        let v_dg = I4::splat(dg);
        let v_db = I4::splat(db);
        let v_f = F4::splat(f);
        let v_half = F4::splat(0.5);
        let v_zero = I4::splat(0);
        let v_one = I4::splat(1);
        let v_three = I4::splat(3);

        let mut total_err = 0u32;

        for row in 0..4 {
            let base = row * 4;
            let r = I4::from_array([
                i32::from(pixels[base][0]),
                i32::from(pixels[base + 1][0]),
                i32::from(pixels[base + 2][0]),
                i32::from(pixels[base + 3][0]),
            ]);
            let g = I4::from_array([
                i32::from(pixels[base][1]),
                i32::from(pixels[base + 1][1]),
                i32::from(pixels[base + 2][1]),
                i32::from(pixels[base + 3][1]),
            ]);
            let b = I4::from_array([
                i32::from(pixels[base][2]),
                i32::from(pixels[base + 1][2]),
                i32::from(pixels[base + 2][2]),
                i32::from(pixels[base + 3][2]),
            ]);

            let dot = r
                .sub(v_br0)
                .mul(v_dr)
                .add(g.sub(v_bg0).mul(v_dg))
                .add(b.sub(v_bb0).mul(v_db));
            let sel_v = dot
                .to_f4()
                .mul_add_unfused(v_f, v_half)
                .to_i4()
                .clamp(v_one, v_three);
            let sel_m1 = sel_v.sub(v_one);
            let sel = sel_v.to_array();
            let sm1 = sel_m1.to_array();

            let dr0 = I4::from_array([
                block_r[sm1[0] as usize] as i32,
                block_r[sm1[1] as usize] as i32,
                block_r[sm1[2] as usize] as i32,
                block_r[sm1[3] as usize] as i32,
            ])
            .sub(r);
            let dg0 = I4::from_array([
                block_g[sm1[0] as usize] as i32,
                block_g[sm1[1] as usize] as i32,
                block_g[sm1[2] as usize] as i32,
                block_g[sm1[3] as usize] as i32,
            ])
            .sub(g);
            let db0 = I4::from_array([
                block_b[sm1[0] as usize] as i32,
                block_b[sm1[1] as usize] as i32,
                block_b[sm1[2] as usize] as i32,
                block_b[sm1[3] as usize] as i32,
            ])
            .sub(b);
            let err0 = dr0.mul(dr0).add(dg0.mul(dg0)).add(db0.mul(db0));

            let dr1 = I4::from_array([
                block_r[sel[0] as usize] as i32,
                block_r[sel[1] as usize] as i32,
                block_r[sel[2] as usize] as i32,
                block_r[sel[3] as usize] as i32,
            ])
            .sub(r);
            let dg1 = I4::from_array([
                block_g[sel[0] as usize] as i32,
                block_g[sel[1] as usize] as i32,
                block_g[sel[2] as usize] as i32,
                block_g[sel[3] as usize] as i32,
            ])
            .sub(g);
            let db1 = I4::from_array([
                block_b[sel[0] as usize] as i32,
                block_b[sel[1] as usize] as i32,
                block_b[sel[2] as usize] as i32,
                block_b[sel[3] as usize] as i32,
            ])
            .sub(b);
            let err1 = dr1.mul(dr1).add(dg1.mul(dg1)).add(db1.mul(db1));

            let use_m1 = err0.where_less(err1, v_one, v_zero).bitor(
                err0.where_equal(err1, v_one, v_zero)
                    .bitand(sel_m1.where_equal(v_zero, v_one, v_zero)),
            );
            let best_sels = use_m1.select_i4(sel_m1, sel_v).to_array();
            let best_errs = err0.min(err1).to_array();

            for lane in 0..4 {
                total_err = total_err.wrapping_add(best_errs[lane] as u32);
                if total_err >= cur_err {
                    return total_err;
                }
                sels[base + lane] = best_sels[lane] as u8;
            }
        }
        total_err
    }

    fn bc1_find_sels4_fullerr(
        &self,
        pixels: &[Color32; 16],
        lr: i32,
        lg: i32,
        lb: i32,
        hr: i32,
        hg: i32,
        hb: i32,
        sels: &mut [u8; 16],
        cur_err: u32,
    ) -> u32 {
        let [block_r, block_g, block_b] = self.bc1_get_block_colors4(
            lr as u32, lg as u32, lb as u32, hr as u32, hg as u32, hb as u32,
        );
        let v_br = block_r.map(|v| I4::splat(v as i32));
        let v_bg = block_g.map(|v| I4::splat(v as i32));
        let v_bb = block_b.map(|v| I4::splat(v as i32));
        let v_zero = I4::splat(0);
        let v_one = I4::splat(1);

        let mut total_err = 0u32;

        for row in 0..4 {
            let base = row * 4;
            let r = I4::from_array([
                i32::from(pixels[base][0]),
                i32::from(pixels[base + 1][0]),
                i32::from(pixels[base + 2][0]),
                i32::from(pixels[base + 3][0]),
            ]);
            let g = I4::from_array([
                i32::from(pixels[base][1]),
                i32::from(pixels[base + 1][1]),
                i32::from(pixels[base + 2][1]),
                i32::from(pixels[base + 3][1]),
            ]);
            let b = I4::from_array([
                i32::from(pixels[base][2]),
                i32::from(pixels[base + 1][2]),
                i32::from(pixels[base + 2][2]),
                i32::from(pixels[base + 3][2]),
            ]);

            let dr0 = v_br[0].sub(r);
            let dg0 = v_bg[0].sub(g);
            let db0 = v_bb[0].sub(b);
            let mut best_err = dr0.mul(dr0).add(dg0.mul(dg0)).add(db0.mul(db0));
            let mut best_sel = v_zero;

            for j in 1..4 {
                let dr = v_br[j].sub(r);
                let dg = v_bg[j].sub(g);
                let db = v_bb[j].sub(b);
                let err = dr.mul(dr).add(dg.mul(dg)).add(db.mul(db));
                let better = if j == 3 {
                    err.where_less_eq(best_err, v_one, v_zero)
                        .bitand(v_zero.where_less(best_err, v_one, v_zero))
                } else {
                    err.where_less(best_err, v_one, v_zero)
                };
                best_err = better.select_i4(err, best_err);
                best_sel = better.select_i4(I4::splat(j as i32), best_sel);
            }

            let err_arr = best_err.to_array();
            let sel_arr = best_sel.to_array();
            for lane in 0..4 {
                total_err = total_err.wrapping_add(err_arr[lane] as u32);
                if total_err >= cur_err {
                    return total_err;
                }
                sels[base + lane] = sel_arr[lane] as u8;
            }
        }
        total_err
    }

    fn bc1_find_sels4(
        &self,
        flags: u32,
        pixels: &[Color32; 16],
        lr: i32,
        lg: i32,
        lb: i32,
        hr: i32,
        hg: i32,
        hb: i32,
        sels: &mut [u8; 16],
        cur_err: u32,
        force_selectors: Option<&[u8; 16]>,
    ) -> u32 {
        if let Some(forced) = force_selectors {
            *sels = *forced;

            let [block_r, block_g, block_b] = self.bc1_get_block_colors4(
                lr as u32, lg as u32, lb as u32, hr as u32, hg as u32, hb as u32,
            );

            let mut err = 0u32;
            for row in 0..4 {
                let base = row * 4;
                let s0 = usize::from(forced[base]) & 3;
                let s1 = usize::from(forced[base + 1]) & 3;
                let s2 = usize::from(forced[base + 2]) & 3;
                let s3 = usize::from(forced[base + 3]) & 3;
                let dr = I4::from_array([
                    block_r[s0] as i32 - i32::from(pixels[base][0]),
                    block_r[s1] as i32 - i32::from(pixels[base + 1][0]),
                    block_r[s2] as i32 - i32::from(pixels[base + 2][0]),
                    block_r[s3] as i32 - i32::from(pixels[base + 3][0]),
                ]);
                let dg = I4::from_array([
                    block_g[s0] as i32 - i32::from(pixels[base][1]),
                    block_g[s1] as i32 - i32::from(pixels[base + 1][1]),
                    block_g[s2] as i32 - i32::from(pixels[base + 2][1]),
                    block_g[s3] as i32 - i32::from(pixels[base + 3][1]),
                ]);
                let db = I4::from_array([
                    block_b[s0] as i32 - i32::from(pixels[base][2]),
                    block_b[s1] as i32 - i32::from(pixels[base + 1][2]),
                    block_b[s2] as i32 - i32::from(pixels[base + 2][2]),
                    block_b[s3] as i32 - i32::from(pixels[base + 3][2]),
                ]);
                let row_err = dr.mul(dr).add(dg.mul(dg)).add(db.mul(db)).sum() as u32;
                err = err.wrapping_add(row_err);
            }
            err
        } else if flags & ENCODE_BC1_USE_FASTER_MSE_EVAL != 0 {
            self.bc1_find_sels4_fasterr(pixels, lr, lg, lb, hr, hg, hb, sels, cur_err)
        } else if flags & ENCODE_BC1_USE_FULL_MSE_EVAL != 0 {
            self.bc1_find_sels4_fullerr(pixels, lr, lg, lb, hr, hg, hb, sels, cur_err)
        } else {
            self.bc1_find_sels4_check2_err(pixels, lr, lg, lb, hr, hg, hb, sels, cur_err)
        }
    }

    fn bc1_find_sels3_fullerr(
        &self,
        use_black: bool,
        pixels: &[Color32; 16],
        lr: i32,
        lg: i32,
        lb: i32,
        hr: i32,
        hg: i32,
        hb: i32,
        sels: &mut [u8; 16],
        cur_err: u32,
        force_selectors: Option<&[u8; 16]>,
    ) -> u32 {
        // (The fourth colour is black.)
        let [block_r, block_g, block_b] = self.bc1_get_block_colors3(
            lr as u32, lg as u32, lb as u32, hr as u32, hg as u32, hb as u32,
        );

        let mut total_err = 0u32;

        if let Some(forced) = force_selectors {
            *sels = *forced;

            for row in 0..4 {
                let base = row * 4;
                let s0 = usize::from(forced[base]) & 3;
                let s1 = usize::from(forced[base + 1]) & 3;
                let s2 = usize::from(forced[base + 2]) & 3;
                let s3 = usize::from(forced[base + 3]) & 3;
                let dr = I4::from_array([
                    block_r[s0] as i32 - i32::from(pixels[base][0]),
                    block_r[s1] as i32 - i32::from(pixels[base + 1][0]),
                    block_r[s2] as i32 - i32::from(pixels[base + 2][0]),
                    block_r[s3] as i32 - i32::from(pixels[base + 3][0]),
                ]);
                let dg = I4::from_array([
                    block_g[s0] as i32 - i32::from(pixels[base][1]),
                    block_g[s1] as i32 - i32::from(pixels[base + 1][1]),
                    block_g[s2] as i32 - i32::from(pixels[base + 2][1]),
                    block_g[s3] as i32 - i32::from(pixels[base + 3][1]),
                ]);
                let db = I4::from_array([
                    block_b[s0] as i32 - i32::from(pixels[base][2]),
                    block_b[s1] as i32 - i32::from(pixels[base + 1][2]),
                    block_b[s2] as i32 - i32::from(pixels[base + 2][2]),
                    block_b[s3] as i32 - i32::from(pixels[base + 3][2]),
                ]);
                let row_err = dr.mul(dr).add(dg.mul(dg)).add(db.mul(db)).sum() as u32;
                total_err = total_err.wrapping_add(row_err);
            }
        } else {
            let v_br = block_r.map(|v| I4::splat(v as i32));
            let v_bg = block_g.map(|v| I4::splat(v as i32));
            let v_bb = block_b.map(|v| I4::splat(v as i32));
            let v_zero = I4::splat(0);
            let v_one = I4::splat(1);
            let color_limit = if use_black { 4 } else { 3 };

            for row in 0..4 {
                let base = row * 4;
                let r = I4::from_array([
                    i32::from(pixels[base][0]),
                    i32::from(pixels[base + 1][0]),
                    i32::from(pixels[base + 2][0]),
                    i32::from(pixels[base + 3][0]),
                ]);
                let g = I4::from_array([
                    i32::from(pixels[base][1]),
                    i32::from(pixels[base + 1][1]),
                    i32::from(pixels[base + 2][1]),
                    i32::from(pixels[base + 3][1]),
                ]);
                let b = I4::from_array([
                    i32::from(pixels[base][2]),
                    i32::from(pixels[base + 1][2]),
                    i32::from(pixels[base + 2][2]),
                    i32::from(pixels[base + 3][2]),
                ]);

                let dr0 = v_br[0].sub(r);
                let dg0 = v_bg[0].sub(g);
                let db0 = v_bb[0].sub(b);
                let mut best_err = dr0.mul(dr0).add(dg0.mul(dg0)).add(db0.mul(db0));
                let mut best_sel = v_zero;

                for j in 1..color_limit {
                    let dr = v_br[j].sub(r);
                    let dg = v_bg[j].sub(g);
                    let db = v_bb[j].sub(b);
                    let err = dr.mul(dr).add(dg.mul(dg)).add(db.mul(db));
                    let better = err.where_less(best_err, v_one, v_zero);
                    best_err = better.select_i4(err, best_err);
                    best_sel = better.select_i4(I4::splat(j as i32), best_sel);
                }

                let err_arr = best_err.to_array();
                let sel_arr = best_sel.to_array();
                for lane in 0..4 {
                    total_err = total_err.wrapping_add(err_arr[lane] as u32);
                    if total_err >= cur_err {
                        return total_err;
                    }
                    sels[base + lane] = sel_arr[lane] as u8;
                }
            }
        }

        total_err
    }

    /// The endpoints a solid block of the average colour would have, in 3-colour mode (`half`)
    /// or 4-colour mode: lr, lg, lb, hr, hg, hb.
    fn match_endpoints(&self, half: bool, avg: [i32; 3]) -> [i32; 6] {
        let (table5, table6) = if half {
            (&self.tables.match5_half, &self.tables.match6_half)
        } else {
            (&self.tables.match5_equals_1, &self.tables.match6_equals_1)
        };
        let (r, g, b) = (
            table5[avg[0] as usize & 255],
            table6[avg[1] as usize & 255],
            table5[avg[2] as usize & 255],
        );
        [
            i32::from(r.hi),
            i32::from(g.hi),
            i32::from(b.hi),
            i32::from(r.lo),
            i32::from(g.lo),
            i32::from(b.lo),
        ]
    }
}

const ADJACENT_VOXELS: [[i8; 4]; 16] = [
    [1, 0, 0, 3],   // 0
    [0, 1, 0, 4],   // 1
    [0, 0, 1, 5],   // 2
    [-1, 0, 0, 0],  // 3
    [0, -1, 0, 1],  // 4
    [0, 0, -1, 2],  // 5
    [1, 1, 0, 9],   // 6
    [1, 0, 1, 10],  // 7
    [0, 1, 1, 11],  // 8
    [-1, -1, 0, 6], // 9
    [-1, 0, -1, 7], // 10
    [0, -1, -1, 8], // 11
    [-1, 1, 0, 13], // 12
    [1, -1, 0, 12], // 13
    [0, -1, 1, 15], // 14
    [0, 1, -1, 14], // 15
];

impl Rgbcx {
    // (One pass, step for step as the original's, its state shared throughout.)
    #[allow(clippy::too_many_lines)]
    fn try_3color_block_useblack(
        &self,
        pixels: &[Color32; 16],
        flags: u32,
        cur_err: &mut u32,
        results: &mut Bc1EncodeResults,
        force_selectors: Option<&[u8; 16]>,
    ) -> bool {
        let (mut total_r, mut total_g, mut total_b) = (0i32, 0i32, 0i32);
        let (mut max_r, mut max_g, mut max_b) = (0i32, 0i32, 0i32);
        let (mut min_r, mut min_g, mut min_b) = (255i32, 255i32, 255i32);
        let mut total_pixels = 0i32;
        for pixel in pixels {
            let (r, g, b) = (
                i32::from(pixel[0]),
                i32::from(pixel[1]),
                i32::from(pixel[2]),
            );
            if (r | g | b) < 4 {
                continue;
            }

            max_r = max_r.max(r);
            max_g = max_g.max(g);
            max_b = max_b.max(b);
            min_r = min_r.min(r);
            min_g = min_g.min(g);
            min_b = min_b.min(b);
            total_r += r;
            total_g += g;
            total_b += b;

            total_pixels += 1;
        }

        if total_pixels == 0 {
            return false;
        }

        let half_total_pixels = total_pixels >> 1;
        let avg_r = (total_r + half_total_pixels) / total_pixels;
        let avg_g = (total_g + half_total_pixels) / total_pixels;
        let avg_b = (total_b + half_total_pixels) / total_pixels;

        let (mut low_c, mut high_c) = (0usize, 0usize);

        let mut icov = [0i32; 6];
        for pixel in pixels {
            let (mut r, mut g, mut b) = (
                i32::from(pixel[0]),
                i32::from(pixel[1]),
                i32::from(pixel[2]),
            );

            if (r | g | b) < 4 {
                continue;
            }

            r -= avg_r;
            g -= avg_g;
            b -= avg_b;

            icov[0] += r * r;
            icov[1] += r * g;
            icov[2] += r * b;
            icov[3] += g * g;
            icov[4] += g * b;
            icov[5] += b * b;
        }

        let mut cov = [0f32; 6];
        for i in 0..6 {
            cov[i] = icov[i] as f32 * (1.0f32 / 255.0f32);
        }

        let mut xr = (max_r - min_r) as f32;
        let mut xg = (max_g - min_g) as f32;
        let mut xb = (max_b - min_b) as f32;

        if icov[2] < 0 {
            xr = -xr;
        }

        if icov[4] < 0 {
            xg = -xg;
        }

        for _ in 0..4 {
            let r = xr * cov[0] + xg * cov[1] + xb * cov[2];
            let g = xr * cov[1] + xg * cov[3] + xb * cov[4];
            let b = xr * cov[2] + xg * cov[4] + xb * cov[5];
            xr = r;
            xg = g;
            xb = b;
        }

        let k = maximum3(xr.abs(), xg.abs(), xb.abs());
        let (mut saxis_r, mut saxis_g, mut saxis_b) = (306i32, 601i32, 117i32);
        if k >= 2.0 {
            let m = 1024.0f32 / k;
            saxis_r = f2i(xr * m);
            saxis_g = f2i(xg * m);
            saxis_b = f2i(xb * m);
        }

        let (mut low_dot, mut high_dot) = (i32::MAX, i32::MIN);
        for (i, pixel) in pixels.iter().enumerate() {
            let (r, g, b) = (
                i32::from(pixel[0]),
                i32::from(pixel[1]),
                i32::from(pixel[2]),
            );

            if (r | g | b) < 4 {
                continue;
            }

            let dot = r
                .wrapping_mul(saxis_r)
                .wrapping_add(g.wrapping_mul(saxis_g))
                .wrapping_add(b.wrapping_mul(saxis_b));
            if dot < low_dot {
                low_dot = dot;
                low_c = i;
            }
            if dot > high_dot {
                high_dot = dot;
                high_c = i;
            }
        }

        let mut lr = i32::from(to_5(u32::from(pixels[low_c][0])));
        let mut lg = i32::from(to_6(u32::from(pixels[low_c][1])));
        let mut lb = i32::from(to_5(u32::from(pixels[low_c][2])));

        let mut hr = i32::from(to_5(u32::from(pixels[high_c][0])));
        let mut hg = i32::from(to_6(u32::from(pixels[high_c][1])));
        let mut hb = i32::from(to_5(u32::from(pixels[high_c][2])));

        let mut trial_sels = [0u8; 16];
        let mut trial_err = self.bc1_find_sels3_fullerr(
            true,
            pixels,
            lr,
            lg,
            lb,
            hr,
            hg,
            hb,
            &mut trial_sels,
            u32::MAX,
            force_selectors,
        );

        if trial_err != 0 {
            let total_ls_passes = if flags & ENCODE_BC1_TWO_LEAST_SQUARES_PASSES != 0 {
                2
            } else {
                1
            };
            for _ in 0..total_ls_passes {
                let (mut xl, mut xh) = ([0f32; 3], [0f32; 3]);
                let [lr2, lg2, lb2, hr2, hg2, hb2] = if compute_least_squares_endpoints3_rgb(
                    true,
                    pixels,
                    &trial_sels,
                    &mut xl,
                    &mut xh,
                ) {
                    // (As the C++ calls it: what comes of xl goes to the high endpoint.)
                    let [hr2, hg2, hb2, lr2, lg2, lb2] = precise_round_565(&xl, &xh);
                    [lr2, lg2, lb2, hr2, hg2, hb2]
                } else {
                    self.match_endpoints(true, [avg_r, avg_g, avg_b])
                };

                if lr == lr2 && lg == lg2 && lb == lb2 && hr == hr2 && hg == hg2 && hb == hb2 {
                    break;
                }

                let mut trial_sels2 = [0u8; 16];
                let trial_err2 = self.bc1_find_sels3_fullerr(
                    true,
                    pixels,
                    lr2,
                    lg2,
                    lb2,
                    hr2,
                    hg2,
                    hb2,
                    &mut trial_sels2,
                    trial_err,
                    force_selectors,
                );

                if trial_err2 < trial_err {
                    trial_err = trial_err2;
                    lr = lr2;
                    lg = lg2;
                    lb = lb2;
                    hr = hr2;
                    hg = hg2;
                    hb = hb2;
                    trial_sels = trial_sels2;
                } else {
                    break;
                }
            }
        }

        if trial_err < *cur_err {
            results.is_3color = true;
            results.lr = lr;
            results.lg = lg;
            results.lb = lb;
            results.hr = hr;
            results.hg = hg;
            results.hb = hb;
            results.sels = trial_sels;

            *cur_err = trial_err;

            return true;
        }

        false
    }

    // (One pass, step for step as the original's, its state shared throughout.)
    #[allow(clippy::too_many_lines)]
    fn try_3color_block(
        &self,
        pixels: &[Color32; 16],
        flags: u32,
        cur_err: &mut u32,
        avg: [i32; 3],
        mut lr: i32,
        mut lg: i32,
        mut lb: i32,
        mut hr: i32,
        mut hg: i32,
        mut hb: i32,
        total: [i32; 3],
        total_orderings_to_try: u32,
        results: &mut Bc1EncodeResults,
        force_selectors: Option<&[u8; 16]>,
    ) -> bool {
        if let Some(forced) = force_selectors
            && forced.iter().any(|&s| (s & 3) == 3)
        {
            return false;
        }

        let mut trial_sels = [0u8; 16];
        let mut trial_err = self.bc1_find_sels3_fullerr(
            false,
            pixels,
            lr,
            lg,
            lb,
            hr,
            hg,
            hb,
            &mut trial_sels,
            u32::MAX,
            force_selectors,
        );

        if trial_err != 0 {
            let total_ls_passes = if flags & ENCODE_BC1_TWO_LEAST_SQUARES_PASSES != 0 {
                2
            } else {
                1
            };
            for _ in 0..total_ls_passes {
                let (mut xl, mut xh) = ([0f32; 3], [0f32; 3]);
                let [lr2, lg2, lb2, hr2, hg2, hb2] = if compute_least_squares_endpoints3_rgb(
                    false,
                    pixels,
                    &trial_sels,
                    &mut xl,
                    &mut xh,
                ) {
                    let [hr2, hg2, hb2, lr2, lg2, lb2] = precise_round_565(&xl, &xh);
                    [lr2, lg2, lb2, hr2, hg2, hb2]
                } else {
                    self.match_endpoints(true, avg)
                };

                if lr == lr2 && lg == lg2 && lb == lb2 && hr == hr2 && hg == hg2 && hb == hb2 {
                    break;
                }

                let mut trial_sels2 = [0u8; 16];
                let trial_err2 = self.bc1_find_sels3_fullerr(
                    false,
                    pixels,
                    lr2,
                    lg2,
                    lb2,
                    hr2,
                    hg2,
                    hb2,
                    &mut trial_sels2,
                    trial_err,
                    force_selectors,
                );

                if trial_err2 < trial_err {
                    trial_err = trial_err2;
                    lr = lr2;
                    lg = lg2;
                    lb = lb2;
                    hr = hr2;
                    hg = hg2;
                    hb = hb2;
                    trial_sels = trial_sels2;
                } else {
                    break;
                }
            }
        }

        if trial_err != 0
            && flags & ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS != 0
            && total_orderings_to_try != 0
        {
            let mut hist = [0u8; 3];
            for i in 0..16 {
                hist[usize::from(trial_sels[i]) % 3] += 1;
            }

            let orig_total_order_index =
                lookup_total_ordering_index3(&self.tables.total_ordering3_hash, hist) as usize;

            let sums = sums_along_axis(pixels, lr, lg, lb, hr, hg, hb, total);

            let q_total = if flags & ENCODE_BC1_EXHAUSTIVE != 0 {
                NUM_UNIQUE_TOTAL_ORDERINGS3 as u32
            } else {
                total_orderings_to_try.min(MAX_TOTAL_ORDERINGS3)
            };
            for q in 0..q_total {
                let s = if flags & ENCODE_BC1_EXHAUSTIVE != 0 {
                    q
                } else {
                    u32::from(BEST_TOTAL_ORDERINGS3[orig_total_order_index][q as usize])
                };

                let [trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb] = if s
                    == TOTAL_ORDER_3_0_16
                    || s == TOTAL_ORDER_3_1_16
                    || s == TOTAL_ORDER_3_2_16
                {
                    self.match_endpoints(true, avg)
                } else {
                    let (mut xl, mut xh) = ([0f32; 3], [0f32; 3]);
                    compute_least_squares_endpoints3_rgb_sums(
                        &mut xl,
                        &mut xh,
                        total,
                        self.tables.selector_factors3[s as usize],
                        s as usize,
                        &sums,
                    );

                    let [trial_hr, trial_hg, trial_hb, trial_lr, trial_lg, trial_lb] =
                        precise_round_565(&xl, &xh);
                    [trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb]
                };

                let mut trial_sels2 = [0u8; 16];
                let trial_err2 = self.bc1_find_sels3_fullerr(
                    false,
                    pixels,
                    trial_lr,
                    trial_lg,
                    trial_lb,
                    trial_hr,
                    trial_hg,
                    trial_hb,
                    &mut trial_sels2,
                    u32::MAX,
                    force_selectors,
                );

                if trial_err2 < trial_err {
                    trial_err = trial_err2;

                    lr = trial_lr;
                    lg = trial_lg;
                    lb = trial_lb;

                    hr = trial_hr;
                    hg = trial_hg;
                    hb = trial_hb;

                    trial_sels = trial_sels2;
                }
            }
        }

        if trial_err < *cur_err {
            results.is_3color = true;
            results.lr = lr;
            results.lg = lg;
            results.lb = lb;
            results.hr = hr;
            results.hg = hg;
            results.hb = hb;
            results.sels = trial_sels;

            *cur_err = trial_err;

            return true;
        }

        false
    }

    /// Encodes a 4x4 block of RGBX (X=ignored) pixels to BC1 format.
    ///
    /// This is the simplified interface for BC1 encoding, which accepts a level parameter and
    /// converts that to the best overall flags. The pixels are in RGBA format, where R is
    /// first in memory. The BC1 encoder completely ignores the alpha channel (i.e. there is no
    /// punchthrough alpha support). This is the recommended function to use for BC1 encoding;
    /// it configures the encoder for you in the best possible way (on average). Note that the
    /// 3 color modes won't be used at all until level 5 or higher. No transparency supported,
    /// however if you set `use_transparent_texels_for_black` to true the encoder will use
    /// transparent selectors on very dark/black texels to reduce MSE.
    // (One pass, step for step as the original's, its state shared throughout.)
    #[allow(clippy::too_many_lines)]
    pub fn encode_bc1(
        &self,
        level: u32,
        dst: &mut [u8; 8],
        pixels: &[Color32; 16],
        allow_3color: bool,
        allow_transparent_texels_for_black: bool,
        force_selectors: Option<&[u8; 16]>,
    ) {
        const THOROUGH: u32 = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
            | ENCODE_BC1_USE_FULL_MSE_EVAL
            | ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS
            | ENCODE_BC1_USE_6_POWER_ITERS
            | ENCODE_BC1_TRY_ALL_INITIAL_ENDPOINTS;
        let flags;
        let (mut total_orderings4, mut total_orderings3) = (1u32, 1u32);

        let three_color = if allow_3color {
            ENCODE_BC1_USE_3COLOR_BLOCKS
        } else {
            0
        } | if allow_transparent_texels_for_black {
            ENCODE_BC1_USE_3COLOR_BLOCKS_FOR_BLACK_PIXELS
        } else {
            0
        };
        let rounds = |count: u32| count << ENCODE_BC1_ENDPOINT_SEARCH_ROUNDS_SHIFT;

        match level {
            0 => {
                // Faster/higher quality than stb_dxt default.
                flags = ENCODE_BC1_BOUNDING_BOX_INT;
            }
            1 => {
                // Faster/higher quality than stb_dxt default.
                // A bit higher average quality vs. mode 0.
                flags = ENCODE_BC1_USE_2D_LS;
            }
            2 => {
                // On average mode 2 is a little weaker than modes 0/1,
                // but it's stronger on outliers (very tough textures).
                // Slightly stronger than stb_dxt.
                flags = 0;
            }
            3 => {
                // Slightly stronger than stb_dxt HIGHQUAL.
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES;
            }
            4 => {
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
                    | ENCODE_BC1_USE_FULL_MSE_EVAL
                    | ENCODE_BC1_USE_6_POWER_ITERS;
            }
            6 => {
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
                    | ENCODE_BC1_USE_FASTER_MSE_EVAL
                    | ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS
                    | three_color;
            }
            7 => {
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
                    | ENCODE_BC1_USE_FASTER_MSE_EVAL
                    | ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS
                    | three_color;
                total_orderings4 = 4;
            }
            8 => {
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
                    | ENCODE_BC1_USE_FASTER_MSE_EVAL
                    | ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS
                    | three_color;
                total_orderings4 = 8;
            }
            9 => {
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
                    | ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS
                    | three_color;
                total_orderings4 = 11;
                total_orderings3 = 3;
            }
            10 => {
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
                    | ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS
                    | three_color;
                total_orderings4 = 20;
                total_orderings3 = 8;
            }
            11 => {
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
                    | ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS
                    | three_color;
                total_orderings4 = 28;
                total_orderings3 = 16;
            }
            12 => {
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
                    | ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS
                    | three_color;
                total_orderings4 = 32;
                total_orderings3 = 32;
            }
            13 => {
                flags = THOROUGH | rounds(20) | three_color;
                total_orderings4 = 32;
                total_orderings3 = 32;
            }
            14 => {
                flags = THOROUGH | rounds(32) | three_color;
                total_orderings4 = 32;
                total_orderings3 = 32;
            }
            15 => {
                flags = THOROUGH | rounds(32) | three_color;
                total_orderings4 = (((32 + MAX_TOTAL_ORDERINGS4) / 2) + 32) / 2;
                total_orderings3 = 32;
            }
            16 => {
                flags = THOROUGH | rounds(256) | three_color;
                total_orderings4 = (32 + MAX_TOTAL_ORDERINGS4) / 2;
                total_orderings3 = 32;
            }
            17 => {
                flags = THOROUGH | rounds(256) | three_color;
                total_orderings4 = MAX_TOTAL_ORDERINGS4;
                total_orderings3 = 32;
            }
            18 => {
                flags = THOROUGH | ENCODE_BC1_ITERATIVE | rounds(256) | three_color;
                total_orderings4 = MAX_TOTAL_ORDERINGS4;
                total_orderings3 = 32;
            }
            19 => {
                // This hidden mode is *extremely* slow and abuses
                // the encoder. It's just for testing/training.
                flags = THOROUGH
                    | ENCODE_BC1_EXHAUSTIVE
                    | ENCODE_BC1_ITERATIVE
                    | rounds(256)
                    | three_color;
                total_orderings4 = 32;
                total_orderings3 = 32;
            }
            _ => {
                // 5 (and any level it doesn't know): stb_dxt
                // HIGHQUAL + permit 3 color (if it's enabled).
                flags = ENCODE_BC1_TWO_LEAST_SQUARES_PASSES
                    | ENCODE_BC1_USE_FASTER_MSE_EVAL
                    | three_color;
            }
        }

        self.encode_bc1_with_flags(
            dst,
            pixels,
            flags,
            total_orderings4,
            total_orderings3,
            force_selectors,
        );
    }

    /// The first guess at a block's endpoints: lr, lg, lb, hr, hg, hb.
    // (One pass, step for step as the original's, its state shared throughout; the names are the
    // original's, so that the code reads against the original.)
    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    fn encode_bc1_pick_initial(
        pixels: &[Color32; 16],
        flags: u32,
        grayscale_flag: bool,
        mut min: [i32; 3],
        mut max: [i32; 3],
        avg: [i32; 3],
        total: [i32; 3],
    ) -> [i32; 6] {
        if grayscale_flag {
            let fr = u32::from(pixels[0][0]);

            // Grayscale blocks are a common enough case to specialize.
            if max[0] - min[0] < 2 {
                let (five, six) = (i32::from(to_5(fr)), i32::from(to_6(fr)));
                [five, six, five, five, six, five]
            } else {
                let (low5, low6) = (
                    i32::from(to_5(min[0] as u32)),
                    i32::from(to_6(min[0] as u32)),
                );
                let (high5, high6) = (
                    i32::from(to_5(max[0] as u32)),
                    i32::from(to_6(max[0] as u32)),
                );
                [low5, low6, low5, high5, high6, high5]
            }
        } else if flags & ENCODE_BC1_USE_2D_LS != 0 {
            // 2D Least Squares approach from Humus's example,
            // with added inset and optimal rounding.
            let (mut big_chan, mut min_chan_val, mut max_chan_val) = (0usize, min[0], max[0]);
            if max[1] - min[1] > max_chan_val - min_chan_val {
                big_chan = 1;
                min_chan_val = min[1];
                max_chan_val = max[1];
            }

            if max[2] - min[2] > max_chan_val - min_chan_val {
                big_chan = 2;
                min_chan_val = min[2];
                max_chan_val = max[2];
            }

            // The sums of each channel times the big one. The C++ has this three times over,
            // once for each channel that can be the big one; `others` are the other two, in
            // the order it takes them.
            let mut sum_xy = [0i32; 3];
            for pixel in pixels {
                let x = i32::from(pixel[big_chan]);
                for c in 0..3 {
                    sum_xy[c] += x * i32::from(pixel[c]);
                }
            }

            let others = match big_chan {
                0 => [1, 2],
                1 => [0, 2],
                _ => [0, 1],
            };

            let sum_x = total[big_chan];
            let sum_x2 = sum_xy[big_chan];

            let mut div = (16 * sum_x2 - sum_x * sum_x) as f32;
            let mut slope = [0.0f32; 2];
            if div.abs() > 1e-8f32 {
                div = 1.0f32 / div;
                for (k, &c) in others.iter().enumerate() {
                    slope[k] = (16 * sum_xy[c] - sum_x * total[c]) as f32 * div;
                }
            }

            let (mut l, mut h) = ([0f32; 3], [0f32; 3]);
            let mut intercept = [0f32; 2];
            for (k, &c) in others.iter().enumerate() {
                intercept[k] = (total[c] as f32 - slope[k] * sum_x as f32) / 16.0f32;
            }
            for (k, &c) in others.iter().enumerate() {
                l[c] = intercept[k] + slope[k] * min_chan_val as f32;
            }
            for (k, &c) in others.iter().enumerate() {
                h[c] = intercept[k] + slope[k] * max_chan_val as f32;
            }

            let delta = [h[others[0]] - l[others[0]], h[others[1]] - l[others[1]]];
            for (k, &c) in others.iter().enumerate() {
                h[c] = l[c] + delta[k] * (15.0f32 / 16.0f32);
            }
            for (k, &c) in others.iter().enumerate() {
                l[c] += delta[k] * (1.0f32 / 16.0f32);
            }

            let d = (max_chan_val - min_chan_val) as f32;
            let fmin_chan_val = min_chan_val as f32 + d * (1.0f32 / 16.0f32);
            let fmax_chan_val = min_chan_val as f32 + d * (15.0f32 / 16.0f32);

            l[big_chan] = fmin_chan_val;
            h[big_chan] = fmax_chan_val;

            precise_round_565_noscale(l, h)
        } else if flags & ENCODE_BC1_BOUNDING_BOX != 0 {
            // Algorithm from icbc.h compress_dxt1_fast()
            let (mut l, mut h) = ([0f32; 3], [0f32; 3]);
            for c in 0..3 {
                l[c] = min[c] as f32 * (1.0f32 / 255.0f32);
            }
            for c in 0..3 {
                h[c] = max[c] as f32 * (1.0f32 / 255.0f32);
            }

            let bias = 8.0f32 / 255.0f32;
            let mut inset = [0f32; 3];
            for c in 0..3 {
                inset[c] = (h[c] - l[c] - bias) * (1.0f32 / 16.0f32);
            }

            for c in 0..3 {
                l[c] = clampf(l[c] + inset[c], 0.0, 1.0);
            }
            for c in 0..3 {
                h[c] = clampf(h[c] - inset[c], 0.0, 1.0);
            }

            let (mut icov_xz, mut icov_yz) = (0i32, 0i32);
            for pixel in pixels {
                let r = i32::from(pixel[0]) - avg[0];
                let g = i32::from(pixel[1]) - avg[1];
                let b = i32::from(pixel[2]) - avg[2];
                icov_xz += r * b;
                icov_yz += g * b;
            }

            if icov_xz < 0 {
                core::mem::swap(&mut l[0], &mut h[0]);
            }

            if icov_yz < 0 {
                core::mem::swap(&mut l[1], &mut h[1]);
            }

            precise_round_565(&l, &h)
        } else if flags & ENCODE_BC1_BOUNDING_BOX_INT != 0 {
            // Algorithm from icbc.h compress_dxt1_fast(), but converted to integer.
            let inset = [
                (max[0] - min[0] - 8) >> 4,
                (max[1] - min[1] - 8) >> 4,
                (max[2] - min[2] - 8) >> 4,
            ];

            for c in 0..3 {
                min[c] += inset[c];
            }
            if (min[0] | min[1] | min[2]) as u32 > 255 {
                for c in 0..3 {
                    min[c] = clampi(min[c], 0, 255);
                }
            }

            for c in 0..3 {
                max[c] -= inset[c];
            }
            if (max[0] | max[1] | max[2]) as u32 > 255 {
                for c in 0..3 {
                    max[c] = clampi(max[c], 0, 255);
                }
            }

            let (mut icov_xz, mut icov_yz) = (0i32, 0i32);
            for pixel in pixels {
                let r = i32::from(pixel[0]) - avg[0];
                let g = i32::from(pixel[1]) - avg[1];
                let b = i32::from(pixel[2]) - avg[2];
                icov_xz += r * b;
                icov_yz += g * b;
            }

            let (mut x0, mut y0, mut x1, mut y1) = (min[0], min[1], max[0], max[1]);

            if icov_xz < 0 {
                core::mem::swap(&mut x0, &mut x1);
            }

            if icov_yz < 0 {
                core::mem::swap(&mut y0, &mut y1);
            }

            [
                i32::from(to_5(x0 as u32)),
                i32::from(to_6(y0 as u32)),
                i32::from(to_5(min[2] as u32)),
                i32::from(to_5(x1 as u32)),
                i32::from(to_6(y1 as u32)),
                i32::from(to_5(max[2] as u32)),
            ]
        } else {
            // Select 2 colors along the principle axis. (There must be a faster/simpler way.)
            let mut icov = [0i32; 6];
            for pixel in pixels {
                let r = i32::from(pixel[0]) - avg[0];
                let g = i32::from(pixel[1]) - avg[1];
                let b = i32::from(pixel[2]) - avg[2];
                icov[0] += r * r;
                icov[1] += r * g;
                icov[2] += r * b;
                icov[3] += g * g;
                icov[4] += g * b;
                icov[5] += b * b;
            }

            let (mut saxis_r, mut saxis_g, mut saxis_b) = (306i32, 601i32, 117i32);

            let mut xr = (max[0] - min[0]) as f32;
            let mut xg = (max[1] - min[1]) as f32;
            let mut xb = (max[2] - min[2]) as f32;

            if icov[2] < 0 {
                xr = -xr;
            }

            if icov[4] < 0 {
                xg = -xg;
            }

            let mut cov = [0f32; 6];
            for i in 0..6 {
                cov[i] = icov[i] as f32 * (1.0f32 / 255.0f32);
            }

            let total_power_iters = if flags & ENCODE_BC1_USE_6_POWER_ITERS != 0 {
                6
            } else {
                4
            };
            for _ in 0..total_power_iters {
                let r = xr * cov[0] + xg * cov[1] + xb * cov[2];
                let g = xr * cov[1] + xg * cov[3] + xb * cov[4];
                let b = xr * cov[2] + xg * cov[4] + xb * cov[5];
                xr = r;
                xg = g;
                xb = b;
            }

            let k = maximum3(xr.abs(), xg.abs(), xb.abs());
            if k >= 2.0 {
                let m = 2048.0f32 / k;
                saxis_r = f2i(xr * m);
                saxis_g = f2i(xg * m);
                saxis_b = f2i(xb * m);
            }

            let (mut low_dot, mut high_dot) = (i32::MAX, i32::MIN);

            saxis_r = ((saxis_r as u32) << 4) as i32;
            saxis_g = ((saxis_g as u32) << 4) as i32;
            saxis_b = ((saxis_b as u32) << 4) as i32;

            for (i, pixel) in pixels.iter().enumerate() {
                let dot = (i32::from(pixel[0])
                    .wrapping_mul(saxis_r)
                    .wrapping_add(i32::from(pixel[1]).wrapping_mul(saxis_g))
                    .wrapping_add(i32::from(pixel[2]).wrapping_mul(saxis_b))
                    & !0xF)
                    .wrapping_add(i as i32);
                low_dot = low_dot.min(dot);
                high_dot = high_dot.max(dot);
            }
            let low_c = (low_dot & 15) as usize;
            let high_c = (high_dot & 15) as usize;

            [
                i32::from(to_5(u32::from(pixels[low_c][0]))),
                i32::from(to_6(u32::from(pixels[low_c][1]))),
                i32::from(to_5(u32::from(pixels[low_c][2]))),
                i32::from(to_5(u32::from(pixels[high_c][0]))),
                i32::from(to_6(u32::from(pixels[high_c][1]))),
                i32::from(to_5(u32::from(pixels[high_c][2]))),
            ]
        }
    }

    // From icbc's high quality mode.
    fn encode_bc1_endpoint_search(
        &self,
        pixels: &[Color32; 16],
        any_black_pixels: bool,
        flags: u32,
        results: &mut Bc1EncodeResults,
        mut cur_err: u32,
        force_selectors: Option<&[u8; 16]>,
    ) {
        let (mut prev_improvement_index, mut forbidden_direction) = (0i32, -1i32);

        let endpoint_search_rounds = ((flags & ENCODE_BC1_ENDPOINT_SEARCH_ROUNDS_MASK)
            >> ENCODE_BC1_ENDPOINT_SEARCH_ROUNDS_SHIFT) as i32;
        for i in 0..endpoint_search_rounds {
            if forbidden_direction == (i & 31) {
                continue;
            }

            let voxel = ADJACENT_VOXELS[(i & 15) as usize];
            let delta = [
                i32::from(voxel[0]),
                i32::from(voxel[1]),
                i32::from(voxel[2]),
            ];

            let (
                mut trial_lr,
                mut trial_lg,
                mut trial_lb,
                mut trial_hr,
                mut trial_hg,
                mut trial_hb,
            ) = (
                results.lr, results.lg, results.lb, results.hr, results.hg, results.hb,
            );

            if (i >> 4) & 1 != 0 {
                trial_lr = clampi(trial_lr + delta[0], 0, 31);
                trial_lg = clampi(trial_lg + delta[1], 0, 63);
                trial_lb = clampi(trial_lb + delta[2], 0, 31);
            } else {
                trial_hr = clampi(trial_hr + delta[0], 0, 31);
                trial_hg = clampi(trial_hg + delta[1], 0, 63);
                trial_hb = clampi(trial_hb + delta[2], 0, 31);
            }

            let mut trial_sels = [0u8; 16];

            let trial_err = if results.is_3color {
                self.bc1_find_sels3_fullerr(
                    any_black_pixels && flags & ENCODE_BC1_USE_3COLOR_BLOCKS_FOR_BLACK_PIXELS != 0,
                    pixels,
                    trial_lr,
                    trial_lg,
                    trial_lb,
                    trial_hr,
                    trial_hg,
                    trial_hb,
                    &mut trial_sels,
                    cur_err,
                    force_selectors,
                )
            } else {
                self.bc1_find_sels4(
                    flags,
                    pixels,
                    trial_lr,
                    trial_lg,
                    trial_lb,
                    trial_hr,
                    trial_hg,
                    trial_hb,
                    &mut trial_sels,
                    cur_err,
                    force_selectors,
                )
            };

            if trial_err < cur_err {
                cur_err = trial_err;

                forbidden_direction = i32::from(voxel[3]) | (i & 16);

                results.lr = trial_lr;
                results.lg = trial_lg;
                results.lb = trial_lb;
                results.hr = trial_hr;
                results.hg = trial_hg;
                results.hb = trial_hb;

                results.sels = trial_sels;

                prev_improvement_index = i;
            }

            if i - prev_improvement_index > 32 {
                break;
            }
        }
    }
}

impl Rgbcx {
    /// Encodes a 4x4 block of RGBX (X=ignored) pixels to BC1 format: the low-level interface,
    /// with the encoder's flags and how many total orderings to try given directly.
    ///
    /// `total_orderings_to_try` (for 4-colour blocks, 1 to [`MAX_TOTAL_ORDERINGS4`]) and
    /// `total_orderings_to_try3` (for 3-colour blocks, 0 to [`MAX_TOTAL_ORDERINGS3`]) are only
    /// used with [`ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS`]. With `force_selectors`, the block
    /// keeps those selectors (in linear order: 0 the low colour, 3 the high) and only its
    /// endpoints are chosen.
    // (One pass, step for step as the original's, its state shared throughout.)
    #[allow(clippy::too_many_lines)]
    pub fn encode_bc1_with_flags(
        &self,
        dst: &mut [u8; 8],
        pixels: &[Color32; 16],
        flags: u32,
        total_orderings_to_try: u32,
        total_orderings_to_try3: u32,
        force_selectors: Option<&[u8; 16]>,
    ) {
        let masked_selectors: [u8; 16];
        let force_selectors = if let Some(forced) = force_selectors {
            masked_selectors = forced.map(|s| s & 3);
            Some(&masked_selectors)
        } else {
            None
        };

        let (fr, fg, fb) = (
            u32::from(pixels[0][0]),
            u32::from(pixels[0][1]),
            u32::from(pixels[0][2]),
        );

        let mut j = 15;
        while j >= 1 {
            if u32::from(pixels[j][0]) != fr
                || u32::from(pixels[j][1]) != fg
                || u32::from(pixels[j][2]) != fb
            {
                break;
            }
            j -= 1;
        }

        if j == 0 && force_selectors.is_none() {
            self.encode_bc1_solid_block(
                dst,
                fr,
                fg,
                fb,
                flags
                    & (ENCODE_BC1_USE_3COLOR_BLOCKS
                        | ENCODE_BC1_USE_3COLOR_BLOCKS_FOR_BLACK_PIXELS)
                    != 0,
            );
            return;
        }

        let mut total = [fr as i32, fg as i32, fb as i32];
        let mut max = total;
        let mut min = total;

        let mut grayscale_flag = fr == fg && fr == fb;
        let mut any_black_pixels = (fr | fg | fb) < 4;

        for pixel in &pixels[1..] {
            let (r, g, b) = (
                i32::from(pixel[0]),
                i32::from(pixel[1]),
                i32::from(pixel[2]),
            );

            grayscale_flag &= r == g && r == b;
            any_black_pixels |= (r | g | b) < 4;

            for (c, value) in [r, g, b].into_iter().enumerate() {
                max[c] = max[c].max(value);
                min[c] = min[c].min(value);
                total[c] += value;
            }
        }

        let avg = [
            (total[0] + 8) >> 4,
            (total[1] + 8) >> 4,
            (total[2] + 8) >> 4,
        ];

        let mut results = Bc1EncodeResults::default();
        let mut orig = [0i32; 6];

        let needs_block_error = flags
            & (ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS
                | ENCODE_BC1_USE_3COLOR_BLOCKS
                | ENCODE_BC1_USE_FULL_MSE_EVAL
                | ENCODE_BC1_ENDPOINT_SEARCH_ROUNDS_MASK)
            != 0
            || (any_black_pixels && flags & ENCODE_BC1_USE_3COLOR_BLOCKS_FOR_BLACK_PIXELS != 0);

        let mut cur_err = u32::MAX;

        if needs_block_error {
            let total_rounds = if flags & ENCODE_BC1_TRY_ALL_INITIAL_ENDPOINTS != 0 {
                2
            } else {
                1
            };
            for round in 0..total_rounds {
                let mut modified_flags = flags;
                if round == 1 {
                    modified_flags &= !(ENCODE_BC1_USE_2D_LS | ENCODE_BC1_BOUNDING_BOX);
                    modified_flags |= ENCODE_BC1_BOUNDING_BOX;
                }

                let mut round_sels = [0u8; 16];

                let orig_round = Self::encode_bc1_pick_initial(
                    pixels,
                    modified_flags,
                    grayscale_flag,
                    min,
                    max,
                    avg,
                    total,
                );
                let [
                    mut round_lr,
                    mut round_lg,
                    mut round_lb,
                    mut round_hr,
                    mut round_hg,
                    mut round_hb,
                ] = orig_round;

                let mut round_err = self.bc1_find_sels4(
                    flags,
                    pixels,
                    round_lr,
                    round_lg,
                    round_lb,
                    round_hr,
                    round_hg,
                    round_hb,
                    &mut round_sels,
                    u32::MAX,
                    force_selectors,
                );

                let total_ls_passes = if flags & ENCODE_BC1_TWO_LEAST_SQUARES_PASSES != 0 {
                    2
                } else {
                    1
                };
                for _ in 0..total_ls_passes {
                    let (mut xl, mut xh) = ([0f32; 3], [0f32; 3]);
                    let [trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb] =
                        if compute_least_squares_endpoints4_rgb(
                            pixels,
                            &round_sels,
                            &mut xl,
                            &mut xh,
                            total,
                        ) {
                            let [trial_hr, trial_hg, trial_hb, trial_lr, trial_lg, trial_lb] =
                                precise_round_565(&xl, &xh);
                            [trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb]
                        } else {
                            // All selectors equal - treat it as a solid
                            // block which should always be equal or better.
                            self.match_endpoints(false, avg)
                        };

                    if round_lr == trial_lr
                        && round_lg == trial_lg
                        && round_lb == trial_lb
                        && round_hr == trial_hr
                        && round_hg == trial_hg
                        && round_hb == trial_hb
                    {
                        break;
                    }

                    let mut trial_sels = [0u8; 16];
                    let trial_err = self.bc1_find_sels4(
                        flags,
                        pixels,
                        trial_lr,
                        trial_lg,
                        trial_lb,
                        trial_hr,
                        trial_hg,
                        trial_hb,
                        &mut trial_sels,
                        round_err,
                        force_selectors,
                    );

                    if trial_err < round_err {
                        round_lr = trial_lr;
                        round_lg = trial_lg;
                        round_lb = trial_lb;

                        round_hr = trial_hr;
                        round_hg = trial_hg;
                        round_hb = trial_hb;

                        round_err = trial_err;
                        round_sels = trial_sels;
                    } else {
                        break;
                    }
                }

                if round_err <= cur_err {
                    cur_err = round_err;

                    (
                        results.lr, results.lg, results.lb, results.hr, results.hg, results.hb,
                    ) = (round_lr, round_lg, round_lb, round_hr, round_hg, round_hb);

                    orig = orig_round;

                    results.sels = round_sels;
                }
            }
        } else {
            let [lr, lg, lb, hr, hg, hb] =
                Self::encode_bc1_pick_initial(pixels, flags, grayscale_flag, min, max, avg, total);
            (
                results.lr, results.lg, results.lb, results.hr, results.hg, results.hb,
            ) = (lr, lg, lb, hr, hg, hb);

            self.bc1_find_sels4_noerr(
                pixels,
                lr,
                lg,
                lb,
                hr,
                hg,
                hb,
                &mut results.sels,
                force_selectors,
            );

            let total_ls_passes = if flags & ENCODE_BC1_TWO_LEAST_SQUARES_PASSES != 0 {
                2
            } else {
                1
            };
            for _ in 0..total_ls_passes {
                let (mut xl, mut xh) = ([0f32; 3], [0f32; 3]);
                let [trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb] =
                    if compute_least_squares_endpoints4_rgb(
                        pixels,
                        &results.sels,
                        &mut xl,
                        &mut xh,
                        total,
                    ) {
                        // (As the C++ calls it: what comes of xl goes to the high endpoint.)
                        let [trial_hr, trial_hg, trial_hb, trial_lr, trial_lg, trial_lb] =
                            precise_round_565(&xl, &xh);
                        [trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb]
                    } else {
                        // All selectors equal - treat it as a solid
                        // block which should always be equal or better.
                        // In high/higher quality mode, let it try again in case
                        // the optimal tables have caused the sels to diverge.
                        self.match_endpoints(false, avg)
                    };

                if results.lr == trial_lr
                    && results.lg == trial_lg
                    && results.lb == trial_lb
                    && results.hr == trial_hr
                    && results.hg == trial_hg
                    && results.hb == trial_hb
                {
                    break;
                }

                self.bc1_find_sels4_noerr(
                    pixels,
                    trial_lr,
                    trial_lg,
                    trial_lb,
                    trial_hr,
                    trial_hg,
                    trial_hb,
                    &mut results.sels,
                    force_selectors,
                );

                (
                    results.lr, results.lg, results.lb, results.hr, results.hg, results.hb,
                ) = (trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb);
            }
        }

        if cur_err != 0 && flags & ENCODE_BC1_USE_LIKELY_TOTAL_ORDERINGS != 0 {
            let total_iters = if flags & ENCODE_BC1_ITERATIVE != 0 {
                2
            } else {
                1
            };
            for _ in 0..total_iters {
                let orig_err = cur_err;

                let mut hist = [0u8; 4];
                for i in 0..16 {
                    hist[usize::from(results.sels[i]) & 3] += 1;
                }

                let orig_total_order_index =
                    lookup_total_ordering_index4(&self.tables.total_ordering4_hash, hist) as usize;

                let sums = sums_along_axis(
                    pixels, results.lr, results.lg, results.lb, results.hr, results.hg, results.hb,
                    total,
                );

                let q_total = if flags & ENCODE_BC1_EXHAUSTIVE != 0 {
                    NUM_UNIQUE_TOTAL_ORDERINGS4 as u32
                } else {
                    clampi(
                        total_orderings_to_try as i32,
                        MIN_TOTAL_ORDERINGS as i32,
                        MAX_TOTAL_ORDERINGS4 as i32,
                    ) as u32
                };
                for q in 0..q_total {
                    let s = if flags & ENCODE_BC1_EXHAUSTIVE != 0 {
                        q
                    } else {
                        u32::from(BEST_TOTAL_ORDERINGS4[orig_total_order_index][q as usize])
                    };

                    let [trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb] = if s
                        == TOTAL_ORDER_4_0_16
                        || s == TOTAL_ORDER_4_1_16
                        || s == TOTAL_ORDER_4_2_16
                        || s == TOTAL_ORDER_4_3_16
                    {
                        self.match_endpoints(false, avg)
                    } else {
                        let (mut xl, mut xh) = ([0f32; 3], [0f32; 3]);
                        compute_least_squares_endpoints4_rgb_sums(
                            &mut xl,
                            &mut xh,
                            total,
                            self.tables.selector_factors4[s as usize],
                            s as usize,
                            &sums,
                        );

                        let [trial_hr, trial_hg, trial_hb, trial_lr, trial_lg, trial_lb] =
                            precise_round_565(&xl, &xh);
                        [trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb]
                    };

                    let mut trial_sels = [0u8; 16];

                    let trial_err = self.bc1_find_sels4(
                        flags,
                        pixels,
                        trial_lr,
                        trial_lg,
                        trial_lb,
                        trial_hr,
                        trial_hg,
                        trial_hb,
                        &mut trial_sels,
                        cur_err,
                        force_selectors,
                    );

                    if trial_err < cur_err {
                        cur_err = trial_err;

                        (
                            results.lr, results.lg, results.lb, results.hr, results.hg, results.hb,
                        ) = (trial_lr, trial_lg, trial_lb, trial_hr, trial_hg, trial_hb);

                        results.sels = trial_sels;
                    }
                }

                if cur_err == 0 || cur_err == orig_err {
                    break;
                }
            }
        }

        if flags & (ENCODE_BC1_USE_3COLOR_BLOCKS | ENCODE_BC1_USE_3COLOR_BLOCKS_FOR_BLACK_PIXELS)
            != 0
            && cur_err != 0
        {
            if flags & ENCODE_BC1_USE_3COLOR_BLOCKS != 0 {
                self.try_3color_block(
                    pixels,
                    flags,
                    &mut cur_err,
                    avg,
                    orig[0],
                    orig[1],
                    orig[2],
                    orig[3],
                    orig[4],
                    orig[5],
                    total,
                    total_orderings_to_try3,
                    &mut results,
                    force_selectors,
                );
            }

            if any_black_pixels && flags & ENCODE_BC1_USE_3COLOR_BLOCKS_FOR_BLACK_PIXELS != 0 {
                self.try_3color_block_useblack(
                    pixels,
                    flags,
                    &mut cur_err,
                    &mut results,
                    force_selectors,
                );
            }
        }

        if flags & ENCODE_BC1_ENDPOINT_SEARCH_ROUNDS_MASK != 0 && cur_err != 0 {
            self.encode_bc1_endpoint_search(
                pixels,
                any_black_pixels,
                flags,
                &mut results,
                cur_err,
                force_selectors,
            );
        }

        if results.is_3color {
            bc1_encode3(
                dst,
                results.lr,
                results.lg,
                results.lb,
                results.hr,
                results.hg,
                results.hb,
                &results.sels,
            );
        } else {
            bc1_encode4(
                dst,
                results.lr,
                results.lg,
                results.lb,
                results.hr,
                results.hg,
                results.hb,
                &results.sels,
                force_selectors.is_some(),
            );
        }
    }

    /// Finds the best opaque 3-colour selectors (`0..=2`) for opaque texels and `3` for
    /// transparent texels, returning the squared RGB error over the opaque texels.
    fn bc1_find_sels3_opaque(
        &self,
        pixels: &[Color32; 16],
        opaque: &[bool; 16],
        lr: i32,
        lg: i32,
        lb: i32,
        hr: i32,
        hg: i32,
        hb: i32,
        sels: &mut [u8; 16],
        cur_err: u32,
    ) -> u32 {
        let [block_r, block_g, block_b] = self.bc1_get_block_colors3(
            lr as u32, lg as u32, lb as u32, hr as u32, hg as u32, hb as u32,
        );
        let mut total_err = 0u32;
        for i in 0..16 {
            if !opaque[i] {
                sels[i] = 3;
                continue;
            }
            let (r, g, b) = (
                i32::from(pixels[i][0]),
                i32::from(pixels[i][1]),
                i32::from(pixels[i][2]),
            );
            let mut best_err = (squarei(block_r[0] as i32 - r)
                + squarei(block_g[0] as i32 - g)
                + squarei(block_b[0] as i32 - b)) as u32;
            let mut best_sel = 0u8;

            let err1 = (squarei(block_r[1] as i32 - r)
                + squarei(block_g[1] as i32 - g)
                + squarei(block_b[1] as i32 - b)) as u32;
            if err1 < best_err {
                best_err = err1;
                best_sel = 1;
            }

            let err2 = (squarei(block_r[2] as i32 - r)
                + squarei(block_g[2] as i32 - g)
                + squarei(block_b[2] as i32 - b)) as u32;
            if err2 < best_err {
                best_err = err2;
                best_sel = 2;
            }

            total_err = total_err.wrapping_add(best_err);
            if total_err >= cur_err {
                return total_err;
            }
            sels[i] = best_sel;
        }
        total_err
    }

    /// Encodes a 4x4 block of RGBA pixels to BC1 format with 1-bit punchthrough alpha.
    ///
    /// Texels with `pixel[3] < alpha_threshold` are treated as transparent and receive 3-colour
    /// mode selector `3` (which unpacks to `[0, 0, 0, 0]`). Opaque texels (`pixel[3] >=
    /// alpha_threshold`) receive opaque selectors (`0..=2` when mixed with transparent texels,
    /// or full BC1 encoding without black-transparency substitution when all 16 texels are
    /// opaque).
    #[allow(clippy::too_many_lines)]
    pub fn encode_bc1_alpha(
        &self,
        level: u32,
        dst: &mut [u8; 8],
        pixels: &[Color32; 16],
        alpha_threshold: u8,
    ) {
        let mut opaque = [false; 16];
        let mut opaque_count = 0i32;
        let mut total = [0i32; 3];
        let mut min = [255i32; 3];
        let mut max = [0i32; 3];
        let mut first_rgb = [0u8; 3];
        let mut single_color = true;

        for (i, pixel) in pixels.iter().enumerate() {
            if pixel[3] >= alpha_threshold {
                opaque[i] = true;
                let rgb = [pixel[0], pixel[1], pixel[2]];
                if opaque_count == 0 {
                    first_rgb = rgb;
                } else if rgb != first_rgb {
                    single_color = false;
                }
                opaque_count += 1;
                for c in 0..3 {
                    let v = i32::from(rgb[c]);
                    total[c] += v;
                    min[c] = min[c].min(v);
                    max[c] = max[c].max(v);
                }
            }
        }

        if opaque_count == 16 {
            self.encode_bc1(level, dst, pixels, true, false, None);
            return;
        }
        if opaque_count == 0 {
            *dst = [0, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF];
            return;
        }

        let avg = [
            (total[0] + (opaque_count >> 1)) / opaque_count,
            (total[1] + (opaque_count >> 1)) / opaque_count,
            (total[2] + (opaque_count >> 1)) / opaque_count,
        ];

        let mut best_err = u32::MAX;
        let mut best_endpts = [0i32; 6];
        let mut best_sels = [3u8; 16];

        let evaluate_candidate = |cand: [i32; 6],
                                  best_err: &mut u32,
                                  best_endpts: &mut [i32; 6],
                                  best_sels: &mut [u8; 16]| {
            let [mut lr, mut lg, mut lb, mut hr, mut hg, mut hb] = cand;
            let mut sels = [3u8; 16];
            let mut err = self.bc1_find_sels3_opaque(
                pixels,
                &opaque,
                lr,
                lg,
                lb,
                hr,
                hg,
                hb,
                &mut sels,
                u32::MAX,
            );

            let ls_passes = if level >= 3 { 2 } else { 1 };
            for _ in 0..ls_passes {
                if err == 0 {
                    break;
                }
                let (mut xl, mut xh) = ([0f32; 3], [0f32; 3]);
                let [lr2, lg2, lb2, hr2, hg2, hb2] =
                    if compute_least_squares_endpoints3_rgb(false, pixels, &sels, &mut xl, &mut xh)
                    {
                        let [hr2, hg2, hb2, lr2, lg2, lb2] = precise_round_565(&xl, &xh);
                        [lr2, lg2, lb2, hr2, hg2, hb2]
                    } else {
                        self.match_endpoints(true, avg)
                    };
                if [lr, lg, lb, hr, hg, hb] == [lr2, lg2, lb2, hr2, hg2, hb2] {
                    break;
                }
                let mut sels2 = [3u8; 16];
                let err2 = self.bc1_find_sels3_opaque(
                    pixels, &opaque, lr2, lg2, lb2, hr2, hg2, hb2, &mut sels2, err,
                );
                if err2 < err {
                    err = err2;
                    [lr, lg, lb, hr, hg, hb] = [lr2, lg2, lb2, hr2, hg2, hb2];
                    sels = sels2;
                } else {
                    break;
                }
            }

            if err < *best_err {
                *best_err = err;
                *best_endpts = [lr, lg, lb, hr, hg, hb];
                *best_sels = sels;
            }
        };

        if single_color {
            let direct = [
                i32::from(to_5(u32::from(first_rgb[0]))),
                i32::from(to_6(u32::from(first_rgb[1]))),
                i32::from(to_5(u32::from(first_rgb[2]))),
                i32::from(to_5(u32::from(first_rgb[0]))),
                i32::from(to_6(u32::from(first_rgb[1]))),
                i32::from(to_5(u32::from(first_rgb[2]))),
            ];
            evaluate_candidate(direct, &mut best_err, &mut best_endpts, &mut best_sels);
            let matched = self.match_endpoints(
                true,
                [
                    i32::from(first_rgb[0]),
                    i32::from(first_rgb[1]),
                    i32::from(first_rgb[2]),
                ],
            );
            evaluate_candidate(matched, &mut best_err, &mut best_endpts, &mut best_sels);
        } else {
            // Candidate 1: PCA over opaque texels.
            let mut icov = [0i32; 6];
            for (i, pixel) in pixels.iter().enumerate() {
                if !opaque[i] {
                    continue;
                }
                let r = i32::from(pixel[0]) - avg[0];
                let g = i32::from(pixel[1]) - avg[1];
                let b = i32::from(pixel[2]) - avg[2];
                icov[0] += r * r;
                icov[1] += r * g;
                icov[2] += r * b;
                icov[3] += g * g;
                icov[4] += g * b;
                icov[5] += b * b;
            }
            let cov = icov.map(|v| v as f32 * (1.0f32 / 255.0f32));
            let mut xr = (max[0] - min[0]) as f32;
            let mut xg = (max[1] - min[1]) as f32;
            let mut xb = (max[2] - min[2]) as f32;
            if icov[2] < 0 {
                xr = -xr;
            }
            if icov[4] < 0 {
                xg = -xg;
            }
            let power_iters = if level >= 4 { 6 } else { 4 };
            for _ in 0..power_iters {
                let r = xr * cov[0] + xg * cov[1] + xb * cov[2];
                let g = xr * cov[1] + xg * cov[3] + xb * cov[4];
                let b = xr * cov[2] + xg * cov[4] + xb * cov[5];
                xr = r;
                xg = g;
                xb = b;
            }
            let k = maximum3(xr.abs(), xg.abs(), xb.abs());
            let (mut saxis_r, mut saxis_g, mut saxis_b) = (306i32, 601i32, 117i32);
            if k >= 2.0 {
                let m = 1024.0f32 / k;
                saxis_r = f2i(xr * m);
                saxis_g = f2i(xg * m);
                saxis_b = f2i(xb * m);
            }
            let (mut low_dot, mut high_dot) = (i32::MAX, i32::MIN);
            let (mut low_c, mut high_c) = (0usize, 0usize);
            for (i, pixel) in pixels.iter().enumerate() {
                if !opaque[i] {
                    continue;
                }
                let dot = i32::from(pixel[0])
                    .wrapping_mul(saxis_r)
                    .wrapping_add(i32::from(pixel[1]).wrapping_mul(saxis_g))
                    .wrapping_add(i32::from(pixel[2]).wrapping_mul(saxis_b));
                if dot < low_dot {
                    low_dot = dot;
                    low_c = i;
                }
                if dot > high_dot {
                    high_dot = dot;
                    high_c = i;
                }
            }
            let pca_cand = [
                i32::from(to_5(u32::from(pixels[low_c][0]))),
                i32::from(to_6(u32::from(pixels[low_c][1]))),
                i32::from(to_5(u32::from(pixels[low_c][2]))),
                i32::from(to_5(u32::from(pixels[high_c][0]))),
                i32::from(to_6(u32::from(pixels[high_c][1]))),
                i32::from(to_5(u32::from(pixels[high_c][2]))),
            ];
            evaluate_candidate(pca_cand, &mut best_err, &mut best_endpts, &mut best_sels);

            if best_err != 0 {
                // Candidate 2: inset bounding box over opaque texels.
                let mut l = min.map(|v| v as f32 * (1.0f32 / 255.0f32));
                let mut h = max.map(|v| v as f32 * (1.0f32 / 255.0f32));
                let bias = 8.0f32 / 255.0f32;
                for c in 0..3 {
                    let inset = (h[c] - l[c] - bias) * (1.0f32 / 16.0f32);
                    l[c] = clampf(l[c] + inset, 0.0, 1.0);
                    h[c] = clampf(h[c] - inset, 0.0, 1.0);
                }
                if icov[2] < 0 {
                    core::mem::swap(&mut l[0], &mut h[0]);
                }
                if icov[4] < 0 {
                    core::mem::swap(&mut l[1], &mut h[1]);
                }
                let bbox_cand = precise_round_565(&l, &h);
                evaluate_candidate(bbox_cand, &mut best_err, &mut best_endpts, &mut best_sels);
            }

            if best_err != 0 && level >= 6 {
                let matched = self.match_endpoints(true, avg);
                evaluate_candidate(matched, &mut best_err, &mut best_endpts, &mut best_sels);
            }
        }

        if best_err != 0 && level >= 13 {
            let search_rounds = match level {
                13 => 20,
                14 | 15 => 32,
                _ => 256,
            };
            let (mut prev_improvement, mut forbidden_direction) = (0i32, -1i32);
            for i in 0..search_rounds {
                if forbidden_direction == (i & 31) {
                    continue;
                }
                let voxel = ADJACENT_VOXELS[(i & 15) as usize];
                let mut cand = best_endpts;
                if (i >> 4) & 1 != 0 {
                    cand[0] = clampi(cand[0] + i32::from(voxel[0]), 0, 31);
                    cand[1] = clampi(cand[1] + i32::from(voxel[1]), 0, 63);
                    cand[2] = clampi(cand[2] + i32::from(voxel[2]), 0, 31);
                } else {
                    cand[3] = clampi(cand[3] + i32::from(voxel[0]), 0, 31);
                    cand[4] = clampi(cand[4] + i32::from(voxel[1]), 0, 63);
                    cand[5] = clampi(cand[5] + i32::from(voxel[2]), 0, 31);
                }
                let mut sels = [3u8; 16];
                let err = self.bc1_find_sels3_opaque(
                    pixels, &opaque, cand[0], cand[1], cand[2], cand[3], cand[4], cand[5],
                    &mut sels, best_err,
                );
                if err < best_err {
                    best_err = err;
                    best_endpts = cand;
                    best_sels = sels;
                    forbidden_direction = i32::from(voxel[3]) | (i & 16);
                    prev_improvement = i;
                }
                if i - prev_improvement > 32 {
                    break;
                }
            }
        }

        bc1_encode3(
            dst,
            best_endpts[0],
            best_endpts[1],
            best_endpts[2],
            best_endpts[3],
            best_endpts[4],
            best_endpts[5],
            &best_sels,
        );
    }

    /// Encodes a 4x4 block of RGBA pixels to BC3 format. There are two `encode_bc3()` functions.
    /// The first is the recommended function, which accepts a level parameter. The second is
    /// a low-level version that allows fine control over BC1 encoding.
    pub fn encode_bc3(&self, level: u32, dst: &mut [u8; 16], pixels: &[Color32; 16]) {
        let (alpha, color) = halves_mut(dst);
        encode_bc4(alpha, &pixels.as_flattened()[3..], 4);
        self.encode_bc1(level, color, pixels, false, false, None);
    }

    /// The low-level BC3 encoder: the BC1 flags and total orderings to try given directly.
    pub fn encode_bc3_with_flags(
        &self,
        dst: &mut [u8; 16],
        pixels: &[Color32; 16],
        flags: u32,
        total_orderings_to_try: u32,
    ) {
        // 3-color blocks are not allowed with BC3 (on most GPU's).
        let flags =
            flags & !(ENCODE_BC1_USE_3COLOR_BLOCKS_FOR_BLACK_PIXELS | ENCODE_BC1_USE_3COLOR_BLOCKS);

        let (alpha, color) = halves_mut(dst);
        encode_bc4(alpha, &pixels.as_flattened()[3..], 4);
        self.encode_bc1_with_flags(
            color,
            pixels,
            flags,
            total_orderings_to_try,
            DEFAULT_TOTAL_ORDERINGS_TO_TRY3,
            None,
        );
    }

    /// Encodes a 4x4 block of RGBA pixels to BC3 format, with the higher-quality (slower)
    /// alpha search of [`encode_bc4_hq`].
    pub fn encode_bc3_hq(
        &self,
        level: u32,
        dst: &mut [u8; 16],
        pixels: &[Color32; 16],
        alpha_search_rad: u32,
        alpha_modes: u32,
    ) {
        let (alpha, color) = halves_mut(dst);
        encode_bc4_hq(
            alpha,
            &pixels.as_flattened()[3..],
            4,
            alpha_search_rad,
            alpha_modes,
            None,
        );
        self.encode_bc1(level, color, pixels, false, false, None);
    }
}

// BC3-5

/// Checks once upfront that `pixels` can hold 16 values `stride` apart without `i * stride`
/// wrapping around, returning the bounded window `&pixels[..=stride * 15]`.
#[inline]
fn strided_window_16<T>(pixels: &[T], stride: usize) -> &[T] {
    let last = stride.checked_mul(15).expect("stride * 15 overflows usize");
    assert!(
        pixels.len() > last,
        "slice of length {} is too short for 16 values at stride {stride} (last index {last})",
        pixels.len(),
    );
    &pixels[..=last]
}

/// Mutable counterpart to [`strided_window_16`].
#[inline]
fn strided_window_16_mut<T>(pixels: &mut [T], stride: usize) -> &mut [T] {
    let last = stride.checked_mul(15).expect("stride * 15 overflows usize");
    assert!(
        pixels.len() > last,
        "slice of length {} is too short for 16 values at stride {stride} (last index {last})",
        pixels.len(),
    );
    &mut pixels[..=last]
}

/// Checks once upfront that `pixels` of length `len` can hold both `chan0` and `chan1` for 16
/// pixels `stride` apart without overflow or partial writes.
#[inline]
fn check_strided_2chan_16(len: usize, chan0: usize, chan1: usize, stride: usize) {
    let span = stride.checked_mul(15).expect("stride * 15 overflows usize");
    let last = chan0
        .max(chan1)
        .checked_add(span)
        .expect("channel offset + stride * 15 overflows usize");
    assert!(
        len > last,
        "slice of length {len} is too short for channels ({chan0}, {chan1}) at stride {stride} (last index {last})",
    );
}

/// Encodes a single channel to BC4. `pixels` holds the 16 values `stride` bytes apart (4 for
/// one channel of RGBA pixels, 1 for values by themselves).
///
/// # Panics
///
/// Panics if `stride * 15` overflows `usize` or `pixels.len() <= stride * 15`.
pub fn encode_bc4(dst: &mut [u8; 8], pixels: &[u8], stride: usize) {
    const TRAN: [u64; 8] = [1, 7, 6, 5, 4, 3, 2, 0];
    let pixels = strided_window_16(pixels, stride);
    let value = |i: usize| u32::from(pixels[i * stride]);

    let mut min_v = value(0);
    let mut max_v = min_v;
    for i in 1..16 {
        min_v = min_v.min(value(i));
        max_v = max_v.max(value(i));
    }

    dst[0] = max_v as u8;
    dst[1] = min_v as u8;

    if max_v == min_v {
        dst[2..].fill(0);
        return;
    }

    let delta = max_v - min_v;

    // min_v is now 0. Compute thresholds between values by scaling
    // max_v. It's x14 because we're adding two x7 scale factors.
    let thresholds = [
        delta * 13,
        delta * 11,
        delta * 9,
        delta * 7,
        delta * 5,
        delta * 3,
        delta,
    ]
    .map(|t| t as i32);

    // BC4 floors in its divisions, which we compensate for with the 4 bias.
    // This function is optimal for all possible inputs (i.e. it outputs the
    // same results as checking all 8 values and choosing the closest one).
    let bias = 4i32.wrapping_sub((min_v * 14) as i32);

    let mut f = 0u64;
    for i in 0..16 {
        let v = value(i) as i32 * 14 + bias;
        let rank = thresholds.iter().filter(|&&t| v >= t).count();
        f |= TRAN[rank] << (i * 3);
    }

    dst[2..].copy_from_slice(&f.to_le_bytes()[..6]);
}

#[inline]
fn bc4_get_block_values6(l: u32, h: u32) -> [u8; 8] {
    [
        l as u8,
        h as u8,
        ((l * 4 + h) / 5) as u8,
        ((l * 3 + h * 2) / 5) as u8,
        ((l * 2 + h * 3) / 5) as u8,
        ((l + h * 4) / 5) as u8,
        0,
        255,
    ]
}

#[inline]
fn bc4_get_block_values8(l: u32, h: u32) -> [u8; 8] {
    [
        l as u8,
        h as u8,
        ((l * 6 + h) / 7) as u8,
        ((l * 5 + h * 2) / 7) as u8,
        ((l * 4 + h * 3) / 7) as u8,
        ((l * 3 + h * 4) / 7) as u8,
        ((l * 2 + h * 5) / 7) as u8,
        ((l + h * 6) / 7) as u8,
    ]
}

/// The eight values a BC4 block's two endpoints stand for.
#[inline]
fn bc4_get_block_values(l: u32, h: u32) -> [u8; 8] {
    if l > h {
        bc4_get_block_values8(l, h)
    } else {
        bc4_get_block_values6(l, h)
    }
}

/// Encodes a single channel to BC4, searching the endpoints near the lowest and highest
/// values (`search_rad` either way) in the modes `mode_flag` allows ([`BC4_USE_MODE8_FLAG`],
/// [`BC4_USE_MODE6_FLAG`]). Returns the squared error of the block it chose.
///
/// # Panics
///
/// Panics if `stride * 15` overflows `usize` or `pixels.len() <= stride * 15`.
#[allow(clippy::too_many_lines)]
pub fn encode_bc4_hq(
    dst: &mut [u8; 8],
    pixels: &[u8],
    stride: usize,
    search_rad: u32,
    mode_flag: u32,
    force_selectors: Option<&[u8; 16]>,
) -> u32 {
    let pixels = strided_window_16(pixels, stride);
    if mode_flag & BC4_USE_ALL_MODES == 0 {
        *dst = [0; 8];
        return u32::MAX;
    }
    let value = |i: usize| u32::from(pixels[i * stride]);

    let (mut min_val, mut max_val) = (255u32, 0u32);
    for i in 0..16 {
        min_val = min_val.min(value(i));
        max_val = max_val.max(value(i));
    }

    if min_val == max_val && force_selectors.is_none() {
        if mode_flag & BC4_USE_MODE6_FLAG != 0 {
            dst[0] = min_val as u8;
            dst[1] = min_val as u8;
            dst[2..].fill(0);
        } else if min_val > 0 {
            // Use an 8 value encoding
            dst[0] = min_val as u8;
            dst[1] = (min_val - 1) as u8;
            dst[2..].fill(0);
        } else {
            *dst = [1, 0, 0x49, 0x92, 0x24, 0x49, 0x92, 0x24];
        }
        return 0;
    }

    *dst = [0; 8];
    let mut best_err = u32::MAX;
    let search_rad = search_rad.min(255) as i32;
    let pix_v: [I4; 4] = core::array::from_fn(|row| {
        let base = row * 4;
        I4::from_array([
            value(base) as i32,
            value(base + 1) as i32,
            value(base + 2) as i32,
            value(base + 3) as i32,
        ])
    });
    let v_zero = I4::splat(0);
    let v_one = I4::splat(1);

    for mode in 0..2 {
        if mode_flag & (1 << mode) == 0 {
            continue;
        }

        let mode_rad = if min_val == max_val && mode == 0 {
            search_rad.max(1)
        } else {
            search_rad
        };

        for lo_delta in -mode_rad..=mode_rad {
            for hi_delta in -mode_rad..=mode_rad {
                let mut endpoints = [
                    clampi((max_val as i32).wrapping_add(hi_delta), 0, 255) as u8,
                    clampi((min_val as i32).wrapping_add(lo_delta), 0, 255) as u8,
                ];

                if endpoints[0] == endpoints[1] && !(min_val == max_val && mode == 1) {
                    continue;
                }

                // (An "alpha6" block has its first endpoint no higher than its second.)
                let is_alpha6 = endpoints[0] <= endpoints[1];
                if (mode == 0 && is_alpha6) || (mode != 0 && !is_alpha6) {
                    endpoints.swap(0, 1);
                }

                let block_vals =
                    bc4_get_block_values(u32::from(endpoints[0]), u32::from(endpoints[1]));

                let mut trial_err = 0u32;
                let mut trial_sels = [0u8; 16];
                if let Some(forced) = force_selectors {
                    trial_sels = *forced;

                    for (row, &pv) in pix_v.iter().enumerate() {
                        let base = row * 4;
                        let bv = I4::from_array([
                            i32::from(block_vals[usize::from(forced[base]) & 7]),
                            i32::from(block_vals[usize::from(forced[base + 1]) & 7]),
                            i32::from(block_vals[usize::from(forced[base + 2]) & 7]),
                            i32::from(block_vals[usize::from(forced[base + 3]) & 7]),
                        ]);
                        let d = bv.sub(pv);
                        trial_err = trial_err.wrapping_add(d.mul(d).sum() as u32);
                    }
                } else {
                    let v_bvals = block_vals.map(|v| I4::splat(i32::from(v)));
                    'rows: for (row, &pv) in pix_v.iter().enumerate() {
                        let base = row * 4;
                        let d0 = v_bvals[0].sub(pv);
                        let mut best_index_err = d0.mul(d0);
                        let mut best_index = v_zero;
                        for j in 1..8 {
                            let d = v_bvals[j].sub(pv);
                            let err = d.mul(d);
                            let better = err.where_less(best_index_err, v_one, v_zero);
                            best_index_err = better.select_i4(err, best_index_err);
                            best_index = better.select_i4(I4::splat(j as i32), best_index);
                        }
                        let err_arr = best_index_err.to_array();
                        let idx_arr = best_index.to_array();
                        for lane in 0..4 {
                            trial_err = trial_err.wrapping_add(err_arr[lane] as u32);
                            if trial_err >= best_err {
                                break 'rows;
                            }
                            trial_sels[base + lane] = idx_arr[lane] as u8;
                        }
                    }
                }

                if trial_err < best_err {
                    best_err = trial_err;

                    let mut sel_vals = 0u64;
                    for i in 0..16 {
                        sel_vals |= u64::from(trial_sels[i] & 7) << (i * 3);
                    }

                    dst[0] = endpoints[0];
                    dst[1] = endpoints[1];
                    dst[2..].copy_from_slice(&sel_vals.to_le_bytes()[..6]);
                }
            }
        }
    }

    best_err
}

/// Encodes two channels to BC5. `chan0` and `chan1` are the places of the two channels in a
/// pixel, and `stride` the size of a pixel (4 for RGBA).
///
/// # Panics
///
/// Panics if `stride * 15` or `max(chan0, chan1) + stride * 15` overflows `usize`, or if
/// `pixels.len() <= max(chan0, chan1) + stride * 15`.
pub fn encode_bc5(dst: &mut [u8; 16], pixels: &[u8], chan0: usize, chan1: usize, stride: usize) {
    check_strided_2chan_16(pixels.len(), chan0, chan1, stride);
    let (first, second) = halves_mut(dst);
    encode_bc4(first, &pixels[chan0..], stride);
    encode_bc4(second, &pixels[chan1..], stride);
}

/// Encodes two channels to BC5 with [`encode_bc4_hq`].
///
/// # Panics
///
/// Panics if `stride * 15` or `max(chan0, chan1) + stride * 15` overflows `usize`, or if
/// `pixels.len() <= max(chan0, chan1) + stride * 15`.
pub fn encode_bc5_hq(
    dst: &mut [u8; 16],
    pixels: &[u8],
    chan0: usize,
    chan1: usize,
    stride: usize,
    alpha_search_rad: u32,
    alpha_modes: u32,
) {
    check_strided_2chan_16(pixels.len(), chan0, chan1, stride);
    let (first, second) = halves_mut(dst);
    encode_bc4_hq(
        first,
        &pixels[chan0..],
        stride,
        alpha_search_rad,
        alpha_modes,
        None,
    );
    encode_bc4_hq(
        second,
        &pixels[chan1..],
        stride,
        alpha_search_rad,
        alpha_modes,
        None,
    );
}

/// The four colours of a BC1 block. Returns true if the block uses 3 color punchthrough alpha
/// mode (its fourth colour is then transparent black).
pub fn unpack_bc1_block_colors(block: &[u8; 8], c: &mut [Color32; 4], mode: Bc1ApproxMode) -> bool {
    let l = u32::from(u16::from_le_bytes([block[0], block[1]]));
    let h = u32::from(u16::from_le_bytes([block[2], block[3]]));

    let cr0 = ((l >> 11) & 31) as i32;
    let cg0 = ((l >> 5) & 63) as i32;
    let cb0 = (l & 31) as i32;
    let r0 = (cr0 << 3) | (cr0 >> 2);
    let g0 = (cg0 << 2) | (cg0 >> 4);
    let b0 = (cb0 << 3) | (cb0 >> 2);

    let cr1 = ((h >> 11) & 31) as i32;
    let cg1 = ((h >> 5) & 63) as i32;
    let cb1 = (h & 31) as i32;
    let r1 = (cr1 << 3) | (cr1 >> 2);
    let g1 = (cg1 << 2) | (cg1 >> 4);
    let b1 = (cb1 << 3) | (cb1 >> 2);

    let rgba = |r: i32, g: i32, b: i32, a: u8| [r as u8, g as u8, b as u8, a];

    c[0] = rgba(r0, g0, b0, 255);
    c[1] = rgba(r1, g1, b1, 255);
    if l > h {
        match mode {
            Bc1ApproxMode::Ideal => {
                c[2] = rgba((r0 * 2 + r1) / 3, (g0 * 2 + g1) / 3, (b0 * 2 + b1) / 3, 255);
                c[3] = rgba((r1 * 2 + r0) / 3, (g1 * 2 + g0) / 3, (b1 * 2 + b0) / 3, 255);
            }
            Bc1ApproxMode::IdealRound4 => {
                c[2] = rgba(
                    (r0 * 2 + r1 + 1) / 3,
                    (g0 * 2 + g1 + 1) / 3,
                    (b0 * 2 + b1 + 1) / 3,
                    255,
                );
                c[3] = rgba(
                    (r1 * 2 + r0 + 1) / 3,
                    (g1 * 2 + g0 + 1) / 3,
                    (b1 * 2 + b0 + 1) / 3,
                    255,
                );
            }
            Bc1ApproxMode::NVidia => {
                c[2] = rgba(
                    interp_5_nv(cr0, cr1),
                    interp_6_nv(g0, g1),
                    interp_5_nv(cb0, cb1),
                    255,
                );
                c[3] = rgba(
                    interp_5_nv(cr1, cr0),
                    interp_6_nv(g1, g0),
                    interp_5_nv(cb1, cb0),
                    255,
                );
            }
            Bc1ApproxMode::Amd => {
                c[2] = rgba(
                    interp_5_6_amd(r0, r1),
                    interp_5_6_amd(g0, g1),
                    interp_5_6_amd(b0, b1),
                    255,
                );
                c[3] = rgba(
                    interp_5_6_amd(r1, r0),
                    interp_5_6_amd(g1, g0),
                    interp_5_6_amd(b1, b0),
                    255,
                );
            }
        }
        false
    } else {
        c[2] = match mode {
            Bc1ApproxMode::Ideal | Bc1ApproxMode::IdealRound4 => {
                rgba((r0 + r1) / 2, (g0 + g1) / 2, (b0 + b1) / 2, 255)
            }
            Bc1ApproxMode::NVidia => rgba(
                interp_half_5_nv(cr0, cr1),
                interp_half_6_nv(g0, g1),
                interp_half_5_nv(cb0, cb1),
                255,
            ),
            Bc1ApproxMode::Amd => rgba(
                interp_half_5_6_amd(r0, r1),
                interp_half_5_6_amd(g0, g1),
                interp_half_5_6_amd(b0, b1),
                255,
            ),
        };
        c[3] = [0, 0, 0, 0];
        true
    }
}

/// Unpacks a BC1 block to 16 pixels, in rows from the top. With `set_alpha` false the pixels'
/// alpha is left as it was. Returns true if the block uses 3 color punchthrough alpha mode.
pub fn unpack_bc1(
    block: &[u8; 8],
    pixels: &mut [Color32; 16],
    set_alpha: bool,
    mode: Bc1ApproxMode,
) -> bool {
    let mut c = [[0u8; 4]; 4];
    let used_punchthrough = unpack_bc1_block_colors(block, &mut c, mode);

    for (i, pixel) in pixels.iter_mut().enumerate() {
        let color = c[usize::from((block[4 + i / 4] >> ((i % 4) * 2)) & 3)];
        if set_alpha {
            *pixel = color;
        } else {
            pixel[..3].copy_from_slice(&color[..3]);
        }
    }

    used_punchthrough
}

/// Unpacks a BC4 block to 16 values, `stride` bytes apart in `pixels`.
///
/// # Panics
///
/// Panics if `stride * 15` overflows `usize` or `pixels.len() <= stride * 15`.
pub fn unpack_bc4(block: &[u8; 8], pixels: &mut [u8], stride: usize) {
    let pixels = strided_window_16_mut(pixels, stride);
    let sel_values = bc4_get_block_values(u32::from(block[0]), u32::from(block[1]));

    let mut selector_bits = 0u64;
    for (i, &byte) in block[2..].iter().enumerate() {
        selector_bits |= u64::from(byte) << (i * 8);
    }

    for i in 0..16 {
        pixels[i * stride] = sel_values[((selector_bits >> (i * 3)) & 7) as usize];
    }
}

/// Unpacks a BC3 block. Returns false if the block uses 3-color punchthrough alpha mode,
/// which isn't supported on some GPU's for BC3.
pub fn unpack_bc3(block: &[u8; 16], pixels: &mut [Color32; 16], mode: Bc1ApproxMode) -> bool {
    let (alpha, color) = halves(block);
    let success = !unpack_bc1(color, pixels, true, mode);

    unpack_bc4(alpha, &mut pixels.as_flattened_mut()[3..], 4);

    success
}

/// Unpacks a BC5 block into two channels of the pixels (it writes RG by default: `chan0` 0,
/// `chan1` 1, `stride` 4).
///
/// # Panics
///
/// Panics if `stride * 15` or `max(chan0, chan1) + stride * 15` overflows `usize`, or if
/// `pixels.len() <= max(chan0, chan1) + stride * 15`.
pub fn unpack_bc5(block: &[u8; 16], pixels: &mut [u8], chan0: usize, chan1: usize, stride: usize) {
    check_strided_2chan_16(pixels.len(), chan0, chan1, stride);
    let (first, second) = halves(block);
    unpack_bc4(first, &mut pixels[chan0..], stride);
    unpack_bc4(second, &mut pixels[chan1..], stride);
}

// Signed BC4_SNORM / BC5_SNORM and multi-threaded batch helpers

#[inline]
fn div_round_signed(num: i32, den: i32) -> i8 {
    let half = den / 2;
    if num >= 0 {
        ((num + half) / den) as i8
    } else {
        ((num - half) / den) as i8
    }
}

#[inline]
fn bc4s_get_block_values6(c0: i32, c1: i32) -> [i8; 8] {
    [
        c0 as i8,
        c1 as i8,
        div_round_signed(c0 * 4 + c1, 5),
        div_round_signed(c0 * 3 + c1 * 2, 5),
        div_round_signed(c0 * 2 + c1 * 3, 5),
        div_round_signed(c0 + c1 * 4, 5),
        -128,
        127,
    ]
}

#[inline]
fn bc4s_get_block_values8(c0: i32, c1: i32) -> [i8; 8] {
    [
        c0 as i8,
        c1 as i8,
        div_round_signed(c0 * 6 + c1, 7),
        div_round_signed(c0 * 5 + c1 * 2, 7),
        div_round_signed(c0 * 4 + c1 * 3, 7),
        div_round_signed(c0 * 3 + c1 * 4, 7),
        div_round_signed(c0 * 2 + c1 * 5, 7),
        div_round_signed(c0 + c1 * 6, 7),
    ]
}

/// The eight signed `i8` values a `BC4_SNORM` block's two signed endpoints stand for per the
/// Direct3D 11 / Vulkan RGTC SNORM specification.
#[inline]
fn bc4s_get_block_values(r0: i8, r1: i8) -> [i8; 8] {
    let c0 = i32::from(r0.max(-127));
    let c1 = i32::from(r1.max(-127));
    if r0 > r1 {
        bc4s_get_block_values8(c0, c1)
    } else {
        bc4s_get_block_values6(c0, c1)
    }
}

#[inline]
fn bc4s_pack_best_selectors(
    dst: &mut [u8; 8],
    r0: i8,
    r1: i8,
    pixels: &[i8],
    stride: usize,
) -> u32 {
    let vals = bc4s_get_block_values(r0, r1);
    let v_vals = vals.map(|v| I4::splat(i32::from(v)));
    let v_zero = I4::splat(0);
    let v_one = I4::splat(1);
    let mut sel_bits = 0u64;
    let mut total_err = 0u32;
    for row in 0..4 {
        let base = row * 4;
        let pv = I4::from_array([
            i32::from(pixels[base * stride]),
            i32::from(pixels[(base + 1) * stride]),
            i32::from(pixels[(base + 2) * stride]),
            i32::from(pixels[(base + 3) * stride]),
        ]);
        let d0 = v_vals[0].sub(pv);
        let mut best_err = d0.mul(d0);
        let mut best_idx = v_zero;
        for j in 1..8 {
            let d = v_vals[j].sub(pv);
            let err = d.mul(d);
            let better = err.where_less(best_err, v_one, v_zero);
            best_err = better.select_i4(err, best_err);
            best_idx = better.select_i4(I4::splat(j as i32), best_idx);
        }
        total_err = total_err.wrapping_add(best_err.sum() as u32);
        let idx_arr = best_idx.to_array();
        for lane in 0..4 {
            sel_bits |= (idx_arr[lane] as u64) << ((base + lane) * 3);
        }
    }
    dst[0] = r0 as u8;
    dst[1] = r1 as u8;
    dst[2..].copy_from_slice(&sel_bits.to_le_bytes()[..6]);
    total_err
}

/// Encodes a single signed `i8` channel (`[-128, 127]`) to `BC4_SNORM` (`RGTC1_SNORM`).
/// `pixels` holds the 16 values `stride` elements apart.
///
/// # Panics
///
/// Panics if `stride * 15` overflows `usize` or `pixels.len() <= stride * 15`.
pub fn encode_bc4s(dst: &mut [u8; 8], pixels: &[i8], stride: usize) {
    let pixels = strided_window_16(pixels, stride);
    let value = |i: usize| pixels[i * stride];

    let mut min_v = value(0);
    let mut max_v = min_v;
    for i in 1..16 {
        min_v = min_v.min(value(i));
        max_v = max_v.max(value(i));
    }

    if min_v == max_v {
        if min_v == -128 {
            // Mode 6 (`r0 <= r1`) with selector 6 (`-128` sentinel) everywhere.
            let mut sel_bits = 0u64;
            for i in 0..16 {
                sel_bits |= 6u64 << (i * 3);
            }
            dst[0] = (-127i8) as u8;
            dst[1] = (-127i8) as u8;
            dst[2..].copy_from_slice(&sel_bits.to_le_bytes()[..6]);
        } else {
            dst[0] = min_v as u8;
            dst[1] = min_v as u8;
            dst[2..].fill(0);
        }
        return;
    }

    let hi = max_v.max(-127);
    let lo = min_v.max(-127);
    if hi == lo {
        // Every texel is `-128` or `-127`: Mode 6 with `[-127, -127]` encodes both exactly.
        bc4s_pack_best_selectors(dst, -127, -127, pixels, stride);
        return;
    }

    let mut dst8 = [0u8; 8];
    let err8 = bc4s_pack_best_selectors(&mut dst8, hi, lo, pixels, stride);
    if err8 == 0 || (min_v > -128 && max_v < 127) {
        *dst = dst8;
        return;
    }

    // Check Mode 6 (`r0 <= r1`) using interior non-sentinel bounds so `-128` and `127` can use
    // selectors 6 and 7.
    let mut int_min = 127i8;
    let mut int_max = -127i8;
    let mut any_interior = false;
    for i in 0..16 {
        let v = value(i);
        if v > -128 && v < 127 {
            int_min = int_min.min(v);
            int_max = int_max.max(v);
            any_interior = true;
        }
    }
    let (m6_lo, m6_hi) = if any_interior {
        (int_min, int_max)
    } else {
        (-127, 127)
    };
    let mut dst6 = [0u8; 8];
    let err6 = bc4s_pack_best_selectors(&mut dst6, m6_lo, m6_hi, pixels, stride);
    *dst = if err6 < err8 { dst6 } else { dst8 };
}

/// Encodes a single signed `i8` channel (`[-128, 127]`) to `BC4_SNORM`, searching endpoints
/// within `search_rad` of the block's bounds in the modes `mode_flag` allows
/// ([`BC4_USE_MODE8_FLAG`], [`BC4_USE_MODE6_FLAG`]). Returns the squared error of the chosen
/// block.
///
/// # Panics
///
/// Panics if `stride * 15` overflows `usize` or `pixels.len() <= stride * 15`.
#[allow(clippy::too_many_lines)]
pub fn encode_bc4s_hq(
    dst: &mut [u8; 8],
    pixels: &[i8],
    stride: usize,
    search_rad: u32,
    mode_flag: u32,
    force_selectors: Option<&[u8; 16]>,
) -> u32 {
    let pixels = strided_window_16(pixels, stride);
    if mode_flag & BC4_USE_ALL_MODES == 0 {
        *dst = [0; 8];
        return u32::MAX;
    }
    let value = |i: usize| pixels[i * stride];

    let (mut min_val, mut max_val) = (127i8, -128i8);
    for i in 0..16 {
        let v = value(i);
        min_val = min_val.min(v);
        max_val = max_val.max(v);
    }

    if min_val == max_val && force_selectors.is_none() {
        if min_val == -128 {
            if mode_flag & BC4_USE_MODE6_FLAG != 0 {
                let mut sel_bits = 0u64;
                for i in 0..16 {
                    sel_bits |= 6u64 << (i * 3);
                }
                dst[0] = (-127i8) as u8;
                dst[1] = (-127i8) as u8;
                dst[2..].copy_from_slice(&sel_bits.to_le_bytes()[..6]);
                return 0;
            }
            *dst = [
                (-126i8) as u8,
                (-127i8) as u8,
                0x49,
                0x92,
                0x24,
                0x49,
                0x92,
                0x24,
            ];
            return 16;
        }
        if mode_flag & BC4_USE_MODE6_FLAG != 0 {
            dst[0] = min_val as u8;
            dst[1] = min_val as u8;
            dst[2..].fill(0);
        } else if min_val > -127 {
            dst[0] = min_val as u8;
            dst[1] = (min_val - 1) as u8;
            dst[2..].fill(0);
        } else {
            *dst = [
                (-126i8) as u8,
                (-127i8) as u8,
                0x49,
                0x92,
                0x24,
                0x49,
                0x92,
                0x24,
            ];
        }
        return 0;
    }

    *dst = [0; 8];
    let mut best_err = u32::MAX;
    let search_rad = search_rad.min(255) as i32;
    let pix_v: [I4; 4] = core::array::from_fn(|row| {
        let base = row * 4;
        I4::from_array([
            i32::from(value(base)),
            i32::from(value(base + 1)),
            i32::from(value(base + 2)),
            i32::from(value(base + 3)),
        ])
    });
    let v_zero = I4::splat(0);
    let v_one = I4::splat(1);

    let min_clamped = i32::from(min_val.max(-127));
    let max_clamped = i32::from(max_val.max(-127));

    let mut int_min = 127i8;
    let mut int_max = -127i8;
    let mut any_interior = false;
    for i in 0..16 {
        let v = value(i);
        if v > -128 && v < 127 {
            int_min = int_min.min(v);
            int_max = int_max.max(v);
            any_interior = true;
        }
    }

    for mode in 0..2 {
        if mode_flag & (1 << mode) == 0 {
            continue;
        }

        let solid_clamped = min_clamped == max_clamped;
        let mode_rad = if solid_clamped && mode == 0 {
            search_rad.max(1)
        } else {
            search_rad
        };

        let base_pairs: [(i32, i32); 2] =
            if mode == 1 && any_interior && (min_val == -128 || max_val == 127) {
                [
                    (min_clamped, max_clamped),
                    (i32::from(int_min), i32::from(int_max)),
                ]
            } else {
                [(min_clamped, max_clamped), (min_clamped, max_clamped)]
            };
        let pair_count = if base_pairs[0] == base_pairs[1] { 1 } else { 2 };

        for &(base_lo, base_hi) in &base_pairs[..pair_count] {
            for lo_delta in -mode_rad..=mode_rad {
                for hi_delta in -mode_rad..=mode_rad {
                    let mut endpoints = [
                        clampi(base_hi.wrapping_add(hi_delta), -127, 127) as i8,
                        clampi(base_lo.wrapping_add(lo_delta), -127, 127) as i8,
                    ];

                    if endpoints[0] == endpoints[1] && mode == 0 {
                        continue;
                    }
                    if endpoints[0] == endpoints[1]
                        && mode == 1
                        && base_lo != base_hi
                        && force_selectors.is_none()
                    {
                        continue;
                    }

                    let is_mode6 = endpoints[0] <= endpoints[1];
                    if (mode == 0 && is_mode6) || (mode != 0 && !is_mode6) {
                        endpoints.swap(0, 1);
                    }

                    let block_vals = bc4s_get_block_values(endpoints[0], endpoints[1]);

                    let mut trial_err = 0u32;
                    let mut trial_sels = [0u8; 16];
                    if let Some(forced) = force_selectors {
                        trial_sels = *forced;
                        for (row, &pv) in pix_v.iter().enumerate() {
                            let base = row * 4;
                            let bv = I4::from_array([
                                i32::from(block_vals[usize::from(forced[base]) & 7]),
                                i32::from(block_vals[usize::from(forced[base + 1]) & 7]),
                                i32::from(block_vals[usize::from(forced[base + 2]) & 7]),
                                i32::from(block_vals[usize::from(forced[base + 3]) & 7]),
                            ]);
                            let d = bv.sub(pv);
                            trial_err = trial_err.wrapping_add(d.mul(d).sum() as u32);
                        }
                    } else {
                        let v_bvals = block_vals.map(|v| I4::splat(i32::from(v)));
                        'rows: for (row, &pv) in pix_v.iter().enumerate() {
                            let base = row * 4;
                            let d0 = v_bvals[0].sub(pv);
                            let mut best_index_err = d0.mul(d0);
                            let mut best_index = v_zero;
                            for j in 1..8 {
                                let d = v_bvals[j].sub(pv);
                                let err = d.mul(d);
                                let better = err.where_less(best_index_err, v_one, v_zero);
                                best_index_err = better.select_i4(err, best_index_err);
                                best_index = better.select_i4(I4::splat(j as i32), best_index);
                            }
                            let err_arr = best_index_err.to_array();
                            let idx_arr = best_index.to_array();
                            for lane in 0..4 {
                                trial_err = trial_err.wrapping_add(err_arr[lane] as u32);
                                if trial_err >= best_err {
                                    break 'rows;
                                }
                                trial_sels[base + lane] = idx_arr[lane] as u8;
                            }
                        }
                    }

                    if trial_err < best_err {
                        best_err = trial_err;
                        let mut sel_vals = 0u64;
                        for i in 0..16 {
                            sel_vals |= u64::from(trial_sels[i] & 7) << (i * 3);
                        }
                        dst[0] = endpoints[0] as u8;
                        dst[1] = endpoints[1] as u8;
                        dst[2..].copy_from_slice(&sel_vals.to_le_bytes()[..6]);
                    }
                }
            }
        }
    }

    best_err
}

/// Unpacks a `BC4_SNORM` (`RGTC1_SNORM`) block to 16 signed `i8` values, `stride` elements
/// apart in `pixels`.
///
/// # Panics
///
/// Panics if `stride * 15` overflows `usize` or `pixels.len() <= stride * 15`.
pub fn unpack_bc4s(block: &[u8; 8], pixels: &mut [i8], stride: usize) {
    let pixels = strided_window_16_mut(pixels, stride);
    let sel_values = bc4s_get_block_values(block[0] as i8, block[1] as i8);

    let mut selector_bits = 0u64;
    for (i, &byte) in block[2..].iter().enumerate() {
        selector_bits |= u64::from(byte) << (i * 8);
    }

    for i in 0..16 {
        pixels[i * stride] = sel_values[((selector_bits >> (i * 3)) & 7) as usize];
    }
}

/// Encodes two signed `i8` channels (`[-128, 127]`) to `BC5_SNORM` (`RGTC2_SNORM`).
///
/// # Panics
///
/// Panics if `stride * 15` or `max(chan0, chan1) + stride * 15` overflows `usize`, or if
/// `pixels.len() <= max(chan0, chan1) + stride * 15`.
pub fn encode_bc5s(dst: &mut [u8; 16], pixels: &[i8], chan0: usize, chan1: usize, stride: usize) {
    check_strided_2chan_16(pixels.len(), chan0, chan1, stride);
    let (first, second) = halves_mut(dst);
    encode_bc4s(first, &pixels[chan0..], stride);
    encode_bc4s(second, &pixels[chan1..], stride);
}

/// Encodes two signed `i8` channels (`[-128, 127]`) to `BC5_SNORM` with [`encode_bc4s_hq`].
///
/// # Panics
///
/// Panics if `stride * 15` or `max(chan0, chan1) + stride * 15` overflows `usize`, or if
/// `pixels.len() <= max(chan0, chan1) + stride * 15`.
pub fn encode_bc5s_hq(
    dst: &mut [u8; 16],
    pixels: &[i8],
    chan0: usize,
    chan1: usize,
    stride: usize,
    alpha_search_rad: u32,
    alpha_modes: u32,
) {
    check_strided_2chan_16(pixels.len(), chan0, chan1, stride);
    let (first, second) = halves_mut(dst);
    encode_bc4s_hq(
        first,
        &pixels[chan0..],
        stride,
        alpha_search_rad,
        alpha_modes,
        None,
    );
    encode_bc4s_hq(
        second,
        &pixels[chan1..],
        stride,
        alpha_search_rad,
        alpha_modes,
        None,
    );
}

#[inline]
fn normal_stride_2chan(len: usize, chan0: usize, chan1: usize) -> usize {
    let max_chan = chan0.max(chan1);
    if max_chan.checked_add(60).is_some_and(|last| len > last) {
        4
    } else if max_chan < 2 && len == 32 {
        2
    } else {
        4
    }
}

#[inline]
fn pack_bc5_half(dst: &mut [u8; 8], e0: u8, e1: u8, sels: &[u8; 16]) {
    let mut sel_bits = 0u64;
    for (i, &s) in sels.iter().enumerate() {
        sel_bits |= u64::from(s & 7) << (i * 3);
    }
    dst[0] = e0;
    dst[1] = e1;
    dst[2..].copy_from_slice(&sel_bits.to_le_bytes()[..6]);
}

#[inline]
fn eval_bc5_normal_pair(
    nx_pal: &[f32; 8],
    ny_pal: &[f32; 8],
    tx_v: &[F4; 4],
    ty_v: &[F4; 4],
    tz_v: &[F4; 4],
    best_total_err: f32,
) -> Option<(f32, [u8; 16], [u8; 16])> {
    let mut pal_nx = [0.0f32; 64];
    let mut pal_ny = [0.0f32; 64];
    let mut pal_nz = [0.0f32; 64];
    for sy in 0..8 {
        let ny = ny_pal[sy];
        let ny2 = ny * ny;
        for sx in 0..8 {
            let nx = nx_pal[sx];
            let idx = (sy << 3) | sx;
            pal_nx[idx] = nx;
            pal_ny[idx] = ny;
            pal_nz[idx] = fmath::sqrtf((1.0 - nx * nx - ny2).max(0.0));
        }
    }

    let v_zero = I4::splat(0);
    let v_one = I4::splat(1);
    let mut total_err = 0.0f32;
    let mut sels_x = [0u8; 16];
    let mut sels_y = [0u8; 16];

    for g in 0..4 {
        let tx = tx_v[g];
        let ty = ty_v[g];
        let tz = tz_v[g];

        let dx0 = F4::splat(pal_nx[0]).sub(tx);
        let dy0 = F4::splat(pal_ny[0]).sub(ty);
        let dz0 = F4::splat(pal_nz[0]).sub(tz);
        let mut best_err = dx0.mul(dx0).add(dy0.mul(dy0)).add(dz0.mul(dz0));
        let mut best_idx = v_zero;

        for idx in 1..64 {
            let dx = F4::splat(pal_nx[idx]).sub(tx);
            let dy = F4::splat(pal_ny[idx]).sub(ty);
            let dz = F4::splat(pal_nz[idx]).sub(tz);
            let err = dx.mul(dx).add(dy.mul(dy)).add(dz.mul(dz));
            let better = err.where_less(best_err, v_one, v_zero);
            best_err = better.select_f4(err, best_err);
            best_idx = better.select_i4(I4::splat(idx as i32), best_idx);
        }

        total_err += best_err.sum_ordered();
        if total_err >= best_total_err {
            return None;
        }
        let idx_arr = best_idx.to_array();
        let base = g * 4;
        for lane in 0..4 {
            let pair = idx_arr[lane] as u8;
            sels_x[base + lane] = pair & 7;
            sels_y[base + lane] = (pair >> 3) & 7;
        }
    }

    Some((total_err, sels_x, sels_y))
}

/// Encodes a 4x4 tangent-space normal-map block into unsigned `BC5_UNORM` (`RGTC2_UNORM`),
/// refining candidate X/Y endpoint pairs and selecting 3-bit X/Y indices jointly per pixel to
/// minimize the reconstructed 3D unit-normal squared chordal error
/// `(nx - tx)^2 + (ny - ty)^2 + (nz - tz)^2`, where `nz = sqrt(max(0.0, 1.0 - nx^2 - ny^2))`.
///
/// `pixels` may be either 16 RGBA texels (`len >= 64`, stride 4) or, when `chan0 < 2` and
/// `chan1 < 2`, 16 tightly packed RG texels (`len == 32`, stride 2).
///
/// # Panics
///
/// Panics if `pixels` is too short to hold 16 texels containing both `chan0` and `chan1`.
#[allow(clippy::too_many_lines)]
pub fn encode_bc5_normal(block: &mut [u8; 16], pixels: &[u8], chan0: usize, chan1: usize) {
    let stride = normal_stride_2chan(pixels.len(), chan0, chan1);
    check_strided_2chan_16(pixels.len(), chan0, chan1, stride);

    let mut tx_arr = [0.0f32; 16];
    let mut ty_arr = [0.0f32; 16];
    let mut tz_arr = [0.0f32; 16];
    let mut solid = true;
    let first_x = pixels[chan0];
    let first_y = pixels[chan1];
    for i in 0..16 {
        let px = pixels[chan0 + i * stride];
        let py = pixels[chan1 + i * stride];
        solid &= px == first_x && py == first_y;
        let tx = f32::from(px) * (2.0 / 255.0) - 1.0;
        let ty = f32::from(py) * (2.0 / 255.0) - 1.0;
        tx_arr[i] = tx;
        ty_arr[i] = ty;
        tz_arr[i] = fmath::sqrtf((1.0 - tx * tx - ty * ty).max(0.0));
    }

    let tx_v: [F4; 4] = core::array::from_fn(|g| {
        let b = g * 4;
        F4::from_array([tx_arr[b], tx_arr[b + 1], tx_arr[b + 2], tx_arr[b + 3]])
    });
    let ty_v: [F4; 4] = core::array::from_fn(|g| {
        let b = g * 4;
        F4::from_array([ty_arr[b], ty_arr[b + 1], ty_arr[b + 2], ty_arr[b + 3]])
    });
    let tz_v: [F4; 4] = core::array::from_fn(|g| {
        let b = g * 4;
        F4::from_array([tz_arr[b], tz_arr[b + 1], tz_arr[b + 2], tz_arr[b + 3]])
    });

    let unorm_pal = |e0: u8, e1: u8| -> [f32; 8] {
        bc4_get_block_values(u32::from(e0), u32::from(e1))
            .map(|v| f32::from(v) * (2.0 / 255.0) - 1.0)
    };

    // Seed from both fast min/max BC4 and HQ MSE BC4.
    let mut fast_blk = [0u8; 16];
    encode_bc5(&mut fast_blk, pixels, chan0, chan1, stride);
    let mut hq_blk = [0u8; 16];
    encode_bc5_hq(
        &mut hq_blk,
        pixels,
        chan0,
        chan1,
        stride,
        BC4_DEFAULT_SEARCH_RAD,
        BC4_USE_ALL_MODES,
    );

    let mut best_ep_x = [hq_blk[0], hq_blk[1]];
    let mut best_ep_y = [hq_blk[8], hq_blk[9]];
    let (mut best_err, mut best_sx, mut best_sy) = eval_bc5_normal_pair(
        &unorm_pal(best_ep_x[0], best_ep_x[1]),
        &unorm_pal(best_ep_y[0], best_ep_y[1]),
        &tx_v,
        &ty_v,
        &tz_v,
        f32::INFINITY,
    )
    .expect("initial evaluation is finite");

    let fast_ep_x = [fast_blk[0], fast_blk[1]];
    let fast_ep_y = [fast_blk[8], fast_blk[9]];
    if (fast_ep_x != best_ep_x || fast_ep_y != best_ep_y)
        && let Some((err, sx, sy)) = eval_bc5_normal_pair(
            &unorm_pal(fast_ep_x[0], fast_ep_x[1]),
            &unorm_pal(fast_ep_y[0], fast_ep_y[1]),
            &tx_v,
            &ty_v,
            &tz_v,
            best_err,
        )
    {
        best_err = err;
        best_ep_x = fast_ep_x;
        best_ep_y = fast_ep_y;
        best_sx = sx;
        best_sy = sy;
    }

    if !solid && best_err > 0.0 {
        for _pass in 0..2 {
            let mut improved = false;
            let base_x = best_ep_x;
            let cur_ny = unorm_pal(best_ep_y[0], best_ep_y[1]);
            for d0 in -2i32..=2 {
                for d1 in -2i32..=2 {
                    if d0 == 0 && d1 == 0 {
                        continue;
                    }
                    let cx0 = clampi(i32::from(base_x[0]) + d0, 0, 255) as u8;
                    let cx1 = clampi(i32::from(base_x[1]) + d1, 0, 255) as u8;
                    if [cx0, cx1] == best_ep_x {
                        continue;
                    }
                    if let Some((err, sx, sy)) = eval_bc5_normal_pair(
                        &unorm_pal(cx0, cx1),
                        &cur_ny,
                        &tx_v,
                        &ty_v,
                        &tz_v,
                        best_err,
                    ) {
                        best_err = err;
                        best_ep_x = [cx0, cx1];
                        best_sx = sx;
                        best_sy = sy;
                        improved = true;
                    }
                }
            }

            let base_y = best_ep_y;
            let cur_nx = unorm_pal(best_ep_x[0], best_ep_x[1]);
            for d0 in -2i32..=2 {
                for d1 in -2i32..=2 {
                    if d0 == 0 && d1 == 0 {
                        continue;
                    }
                    let cy0 = clampi(i32::from(base_y[0]) + d0, 0, 255) as u8;
                    let cy1 = clampi(i32::from(base_y[1]) + d1, 0, 255) as u8;
                    if [cy0, cy1] == best_ep_y {
                        continue;
                    }
                    if let Some((err, sx, sy)) = eval_bc5_normal_pair(
                        &cur_nx,
                        &unorm_pal(cy0, cy1),
                        &tx_v,
                        &ty_v,
                        &tz_v,
                        best_err,
                    ) {
                        best_err = err;
                        best_ep_y = [cy0, cy1];
                        best_sx = sx;
                        best_sy = sy;
                        improved = true;
                    }
                }
            }

            if !improved || best_err == 0.0 {
                break;
            }
        }
    }

    let (first, second) = halves_mut(block);
    pack_bc5_half(first, best_ep_x[0], best_ep_x[1], &best_sx);
    pack_bc5_half(second, best_ep_y[0], best_ep_y[1], &best_sy);
}

/// Encodes a 4x4 signed tangent-space normal-map block (`i8` in `[-128, 127]`) into `BC5_SNORM`
/// (`RGTC2_SNORM`), refining X/Y endpoint pairs and selecting 3-bit X/Y selectors jointly per
/// pixel to minimize 3D unit-normal squared chordal error
/// `(nx - tx)^2 + (ny - ty)^2 + (nz - tz)^2`, where `nz = sqrt(max(0.0, 1.0 - nx^2 - ny^2))`.
///
/// `pixels` may be either 16 4-channel signed texels (`len >= 64`, stride 4) or, when
/// `chan0 < 2` and `chan1 < 2`, 16 tightly packed 2-channel signed texels (`len == 32`,
/// stride 2).
///
/// # Panics
///
/// Panics if `pixels` is too short to hold 16 texels containing both `chan0` and `chan1`.
#[allow(clippy::too_many_lines)]
pub fn encode_bc5s_normal(block: &mut [u8; 16], pixels: &[i8], chan0: usize, chan1: usize) {
    let stride = normal_stride_2chan(pixels.len(), chan0, chan1);
    check_strided_2chan_16(pixels.len(), chan0, chan1, stride);

    let snorm_to_f32 = |v: i8| f32::from(v.max(-127)) * (1.0 / 127.0);

    let mut tx_arr = [0.0f32; 16];
    let mut ty_arr = [0.0f32; 16];
    let mut tz_arr = [0.0f32; 16];
    let mut solid = true;
    let first_x = pixels[chan0];
    let first_y = pixels[chan1];
    for i in 0..16 {
        let px = pixels[chan0 + i * stride];
        let py = pixels[chan1 + i * stride];
        solid &= px == first_x && py == first_y;
        let tx = snorm_to_f32(px);
        let ty = snorm_to_f32(py);
        tx_arr[i] = tx;
        ty_arr[i] = ty;
        tz_arr[i] = fmath::sqrtf((1.0 - tx * tx - ty * ty).max(0.0));
    }

    let tx_v: [F4; 4] = core::array::from_fn(|g| {
        let b = g * 4;
        F4::from_array([tx_arr[b], tx_arr[b + 1], tx_arr[b + 2], tx_arr[b + 3]])
    });
    let ty_v: [F4; 4] = core::array::from_fn(|g| {
        let b = g * 4;
        F4::from_array([ty_arr[b], ty_arr[b + 1], ty_arr[b + 2], ty_arr[b + 3]])
    });
    let tz_v: [F4; 4] = core::array::from_fn(|g| {
        let b = g * 4;
        F4::from_array([tz_arr[b], tz_arr[b + 1], tz_arr[b + 2], tz_arr[b + 3]])
    });

    let snorm_pal =
        |e0: i8, e1: i8| -> [f32; 8] { bc4s_get_block_values(e0, e1).map(snorm_to_f32) };

    let mut fast_blk = [0u8; 16];
    encode_bc5s(&mut fast_blk, pixels, chan0, chan1, stride);
    let mut hq_blk = [0u8; 16];
    encode_bc5s_hq(
        &mut hq_blk,
        pixels,
        chan0,
        chan1,
        stride,
        BC4_DEFAULT_SEARCH_RAD,
        BC4_USE_ALL_MODES,
    );

    let mut best_ep_x = [hq_blk[0] as i8, hq_blk[1] as i8];
    let mut best_ep_y = [hq_blk[8] as i8, hq_blk[9] as i8];
    let (mut best_err, mut best_sx, mut best_sy) = eval_bc5_normal_pair(
        &snorm_pal(best_ep_x[0], best_ep_x[1]),
        &snorm_pal(best_ep_y[0], best_ep_y[1]),
        &tx_v,
        &ty_v,
        &tz_v,
        f32::INFINITY,
    )
    .expect("initial evaluation is finite");

    let fast_ep_x = [fast_blk[0] as i8, fast_blk[1] as i8];
    let fast_ep_y = [fast_blk[8] as i8, fast_blk[9] as i8];
    if (fast_ep_x != best_ep_x || fast_ep_y != best_ep_y)
        && let Some((err, sx, sy)) = eval_bc5_normal_pair(
            &snorm_pal(fast_ep_x[0], fast_ep_x[1]),
            &snorm_pal(fast_ep_y[0], fast_ep_y[1]),
            &tx_v,
            &ty_v,
            &tz_v,
            best_err,
        )
    {
        best_err = err;
        best_ep_x = fast_ep_x;
        best_ep_y = fast_ep_y;
        best_sx = sx;
        best_sy = sy;
    }

    if !solid && best_err > 0.0 {
        for _pass in 0..2 {
            let mut improved = false;
            let base_x = best_ep_x;
            let cur_ny = snorm_pal(best_ep_y[0], best_ep_y[1]);
            for d0 in -2i32..=2 {
                for d1 in -2i32..=2 {
                    if d0 == 0 && d1 == 0 {
                        continue;
                    }
                    let cx0 = clampi(i32::from(base_x[0].max(-127)) + d0, -127, 127) as i8;
                    let cx1 = clampi(i32::from(base_x[1].max(-127)) + d1, -127, 127) as i8;
                    if [cx0, cx1] == best_ep_x {
                        continue;
                    }
                    if let Some((err, sx, sy)) = eval_bc5_normal_pair(
                        &snorm_pal(cx0, cx1),
                        &cur_ny,
                        &tx_v,
                        &ty_v,
                        &tz_v,
                        best_err,
                    ) {
                        best_err = err;
                        best_ep_x = [cx0, cx1];
                        best_sx = sx;
                        best_sy = sy;
                        improved = true;
                    }
                }
            }

            let base_y = best_ep_y;
            let cur_nx = snorm_pal(best_ep_x[0], best_ep_x[1]);
            for d0 in -2i32..=2 {
                for d1 in -2i32..=2 {
                    if d0 == 0 && d1 == 0 {
                        continue;
                    }
                    let cy0 = clampi(i32::from(base_y[0].max(-127)) + d0, -127, 127) as i8;
                    let cy1 = clampi(i32::from(base_y[1].max(-127)) + d1, -127, 127) as i8;
                    if [cy0, cy1] == best_ep_y {
                        continue;
                    }
                    if let Some((err, sx, sy)) = eval_bc5_normal_pair(
                        &cur_nx,
                        &snorm_pal(cy0, cy1),
                        &tx_v,
                        &ty_v,
                        &tz_v,
                        best_err,
                    ) {
                        best_err = err;
                        best_ep_y = [cy0, cy1];
                        best_sx = sx;
                        best_sy = sy;
                        improved = true;
                    }
                }
            }

            if !improved || best_err == 0.0 {
                break;
            }
        }
    }

    let (first, second) = halves_mut(block);
    pack_bc5_half(first, best_ep_x[0] as u8, best_ep_x[1] as u8, &best_sx);
    pack_bc5_half(second, best_ep_y[0] as u8, best_ep_y[1] as u8, &best_sy);
}

/// Unpacks a `BC5_SNORM` (`RGTC2_SNORM`) block into two signed `i8` channels of `pixels`.
///
/// # Panics
///
/// Panics if `stride * 15` or `max(chan0, chan1) + stride * 15` overflows `usize`, or if
/// `pixels.len() <= max(chan0, chan1) + stride * 15`.
pub fn unpack_bc5s(block: &[u8; 16], pixels: &mut [i8], chan0: usize, chan1: usize, stride: usize) {
    check_strided_2chan_16(pixels.len(), chan0, chan1, stride);
    let (first, second) = halves(block);
    unpack_bc4s(first, &mut pixels[chan0..], stride);
    unpack_bc4s(second, &mut pixels[chan1..], stride);
}

impl Rgbcx {
    /// Encodes many 4x4 RGBA blocks to BC1 across all the machine's threads.
    /// [`Rgbcx::encode_bc1_blocks_on`] takes the number of threads.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
    pub fn encode_bc1_blocks(
        &self,
        level: u32,
        blocks: &mut [[u8; 8]],
        pixels: &[[Color32; 16]],
        allow_3color: bool,
        allow_transparent_texels_for_black: bool,
    ) -> Result<(), LengthMismatch> {
        self.encode_bc1_blocks_on(
            0,
            level,
            blocks,
            pixels,
            allow_3color,
            allow_transparent_texels_for_black,
        )
    }

    /// [`Rgbcx::encode_bc1_blocks`] on a number of threads: 0 for all the machine has, 1 to stay
    /// on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
    pub fn encode_bc1_blocks_on(
        &self,
        threads: u32,
        level: u32,
        blocks: &mut [[u8; 8]],
        pixels: &[[Color32; 16]],
        allow_3color: bool,
        allow_transparent_texels_for_black: bool,
    ) -> Result<(), LengthMismatch> {
        LengthMismatch::check(blocks.len(), pixels.len())?;
        parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
            for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
                self.encode_bc1(
                    level,
                    block,
                    pixel_block,
                    allow_3color,
                    allow_transparent_texels_for_black,
                    None,
                );
            }
        });
        Ok(())
    }

    /// Encodes many 4x4 RGBA blocks to BC1 with 1-bit punchthrough alpha across all the
    /// machine's threads. [`Rgbcx::encode_bc1_alpha_blocks_on`] takes the number of threads.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
    pub fn encode_bc1_alpha_blocks(
        &self,
        level: u32,
        blocks: &mut [[u8; 8]],
        pixels: &[[Color32; 16]],
        alpha_threshold: u8,
    ) -> Result<(), LengthMismatch> {
        self.encode_bc1_alpha_blocks_on(0, level, blocks, pixels, alpha_threshold)
    }

    /// [`Rgbcx::encode_bc1_alpha_blocks`] on a number of threads: 0 for all the machine has, 1
    /// to stay on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
    pub fn encode_bc1_alpha_blocks_on(
        &self,
        threads: u32,
        level: u32,
        blocks: &mut [[u8; 8]],
        pixels: &[[Color32; 16]],
        alpha_threshold: u8,
    ) -> Result<(), LengthMismatch> {
        LengthMismatch::check(blocks.len(), pixels.len())?;
        parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
            for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
                self.encode_bc1_alpha(level, block, pixel_block, alpha_threshold);
            }
        });
        Ok(())
    }

    /// Encodes many 4x4 RGBA blocks to BC3 across all the machine's threads.
    /// [`Rgbcx::encode_bc3_blocks_on`] takes the number of threads.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
    pub fn encode_bc3_blocks(
        &self,
        level: u32,
        blocks: &mut [[u8; 16]],
        pixels: &[[Color32; 16]],
    ) -> Result<(), LengthMismatch> {
        self.encode_bc3_blocks_on(0, level, blocks, pixels)
    }

    /// [`Rgbcx::encode_bc3_blocks`] on a number of threads: 0 for all the machine has, 1 to stay
    /// on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
    pub fn encode_bc3_blocks_on(
        &self,
        threads: u32,
        level: u32,
        blocks: &mut [[u8; 16]],
        pixels: &[[Color32; 16]],
    ) -> Result<(), LengthMismatch> {
        LengthMismatch::check(blocks.len(), pixels.len())?;
        parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
            for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
                self.encode_bc3(level, block, pixel_block);
            }
        });
        Ok(())
    }

    /// Encodes many 4x4 RGBA blocks to BC3 with [`Rgbcx::encode_bc3_hq`] across all the
    /// machine's threads. [`Rgbcx::encode_bc3_hq_blocks_on`] takes the number of threads.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
    pub fn encode_bc3_hq_blocks(
        &self,
        level: u32,
        blocks: &mut [[u8; 16]],
        pixels: &[[Color32; 16]],
        alpha_search_rad: u32,
        alpha_modes: u32,
    ) -> Result<(), LengthMismatch> {
        self.encode_bc3_hq_blocks_on(0, level, blocks, pixels, alpha_search_rad, alpha_modes)
    }

    /// [`Rgbcx::encode_bc3_hq_blocks`] on a number of threads: 0 for all the machine has, 1 to
    /// stay on the calling thread.
    ///
    /// # Errors
    ///
    /// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
    pub fn encode_bc3_hq_blocks_on(
        &self,
        threads: u32,
        level: u32,
        blocks: &mut [[u8; 16]],
        pixels: &[[Color32; 16]],
        alpha_search_rad: u32,
        alpha_modes: u32,
    ) -> Result<(), LengthMismatch> {
        LengthMismatch::check(blocks.len(), pixels.len())?;
        parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
            for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
                self.encode_bc3_hq(level, block, pixel_block, alpha_search_rad, alpha_modes);
            }
        });
        Ok(())
    }
}

/// Encodes many 16-texel single-channel blocks to BC4 across all the machine's threads.
/// [`encode_bc4_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc4_blocks(
    blocks: &mut [[u8; 8]],
    pixels: &[[u8; 16]],
) -> Result<(), LengthMismatch> {
    encode_bc4_blocks_on(0, blocks, pixels)
}

/// [`encode_bc4_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc4_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 8]],
    pixels: &[[u8; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc4(block, pixel_block, 1);
        }
    });
    Ok(())
}

/// Encodes many 16-texel single-channel blocks to BC4 with [`encode_bc4_hq`] across all the
/// machine's threads. [`encode_bc4_hq_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc4_hq_blocks(
    blocks: &mut [[u8; 8]],
    pixels: &[[u8; 16]],
    search_rad: u32,
    mode_flag: u32,
) -> Result<(), LengthMismatch> {
    encode_bc4_hq_blocks_on(0, blocks, pixels, search_rad, mode_flag)
}

/// [`encode_bc4_hq_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on
/// the calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc4_hq_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 8]],
    pixels: &[[u8; 16]],
    search_rad: u32,
    mode_flag: u32,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc4_hq(block, pixel_block, 1, search_rad, mode_flag, None);
        }
    });
    Ok(())
}

/// Encodes many 16-texel two-channel blocks to BC5 across all the machine's threads.
/// [`encode_bc5_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5_blocks(
    blocks: &mut [[u8; 16]],
    pixels: &[[[u8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    encode_bc5_blocks_on(0, blocks, pixels)
}

/// [`encode_bc5_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 16]],
    pixels: &[[[u8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc5(block, pixel_block.as_flattened(), 0, 1, 2);
        }
    });
    Ok(())
}

/// Encodes many 16-texel two-channel blocks to BC5 with [`encode_bc5_hq`] across all the
/// machine's threads. [`encode_bc5_hq_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5_hq_blocks(
    blocks: &mut [[u8; 16]],
    pixels: &[[[u8; 2]; 16]],
    alpha_search_rad: u32,
    alpha_modes: u32,
) -> Result<(), LengthMismatch> {
    encode_bc5_hq_blocks_on(0, blocks, pixels, alpha_search_rad, alpha_modes)
}

/// [`encode_bc5_hq_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on
/// the calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5_hq_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 16]],
    pixels: &[[[u8; 2]; 16]],
    alpha_search_rad: u32,
    alpha_modes: u32,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc5_hq(
                block,
                pixel_block.as_flattened(),
                0,
                1,
                2,
                alpha_search_rad,
                alpha_modes,
            );
        }
    });
    Ok(())
}

/// Encodes many 16-texel signed single-channel blocks to `BC4_SNORM` across all the machine's
/// threads. [`encode_bc4s_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc4s_blocks(
    blocks: &mut [[u8; 8]],
    pixels: &[[i8; 16]],
) -> Result<(), LengthMismatch> {
    encode_bc4s_blocks_on(0, blocks, pixels)
}

/// [`encode_bc4s_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc4s_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 8]],
    pixels: &[[i8; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc4s(block, pixel_block, 1);
        }
    });
    Ok(())
}

/// Encodes many 16-texel signed single-channel blocks to `BC4_SNORM` with [`encode_bc4s_hq`]
/// across all the machine's threads. [`encode_bc4s_hq_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc4s_hq_blocks(
    blocks: &mut [[u8; 8]],
    pixels: &[[i8; 16]],
    search_rad: u32,
    mode_flag: u32,
) -> Result<(), LengthMismatch> {
    encode_bc4s_hq_blocks_on(0, blocks, pixels, search_rad, mode_flag)
}

/// [`encode_bc4s_hq_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on
/// the calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc4s_hq_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 8]],
    pixels: &[[i8; 16]],
    search_rad: u32,
    mode_flag: u32,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc4s_hq(block, pixel_block, 1, search_rad, mode_flag, None);
        }
    });
    Ok(())
}

/// Encodes many 16-texel signed two-channel blocks to `BC5_SNORM` across all the machine's
/// threads. [`encode_bc5s_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5s_blocks(
    blocks: &mut [[u8; 16]],
    pixels: &[[[i8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    encode_bc5s_blocks_on(0, blocks, pixels)
}

/// [`encode_bc5s_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5s_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 16]],
    pixels: &[[[i8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc5s(block, pixel_block.as_flattened(), 0, 1, 2);
        }
    });
    Ok(())
}

/// Encodes many 16-texel signed two-channel blocks to `BC5_SNORM` with [`encode_bc5s_hq`]
/// across all the machine's threads. [`encode_bc5s_hq_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5s_hq_blocks(
    blocks: &mut [[u8; 16]],
    pixels: &[[[i8; 2]; 16]],
    alpha_search_rad: u32,
    alpha_modes: u32,
) -> Result<(), LengthMismatch> {
    encode_bc5s_hq_blocks_on(0, blocks, pixels, alpha_search_rad, alpha_modes)
}

/// [`encode_bc5s_hq_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on
/// the calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5s_hq_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 16]],
    pixels: &[[[i8; 2]; 16]],
    alpha_search_rad: u32,
    alpha_modes: u32,
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc5s_hq(
                block,
                pixel_block.as_flattened(),
                0,
                1,
                2,
                alpha_search_rad,
                alpha_modes,
            );
        }
    });
    Ok(())
}

/// Encodes many 16-texel two-channel tangent-space normal blocks to `BC5_UNORM` with
/// [`encode_bc5_normal`] across all the machine's threads. [`encode_bc5_normal_blocks_on`]
/// takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5_normal_blocks(
    blocks: &mut [[u8; 16]],
    pixels: &[[[u8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    encode_bc5_normal_blocks_on(0, blocks, pixels)
}

/// [`encode_bc5_normal_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on
/// the calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5_normal_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 16]],
    pixels: &[[[u8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc5_normal(block, pixel_block.as_flattened(), 0, 1);
        }
    });
    Ok(())
}

/// Encodes many 16-texel signed two-channel tangent-space normal blocks to `BC5_SNORM` with
/// [`encode_bc5s_normal`] across all the machine's threads. [`encode_bc5s_normal_blocks_on`]
/// takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5s_normal_blocks(
    blocks: &mut [[u8; 16]],
    pixels: &[[[i8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    encode_bc5s_normal_blocks_on(0, blocks, pixels)
}

/// [`encode_bc5s_normal_blocks`] on a number of threads: 0 for all the machine has, 1 to stay
/// on the calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is packed then.
pub fn encode_bc5s_normal_blocks_on(
    threads: u32,
    blocks: &mut [[u8; 16]],
    pixels: &[[[i8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(blocks, pixels, threads, |blocks, pixels| {
        for (block, pixel_block) in blocks.iter_mut().zip(pixels) {
            encode_bc5s_normal(block, pixel_block.as_flattened(), 0, 1);
        }
    });
    Ok(())
}

/// Unpacks many BC1 blocks to sets of 16 RGBA pixels across all the machine's threads,
/// returning `Ok(true)` if any block used 3-colour punchthrough alpha mode.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc1_blocks(
    blocks: &[[u8; 8]],
    pixels: &mut [[Color32; 16]],
    set_alpha: bool,
    mode: Bc1ApproxMode,
) -> Result<bool, LengthMismatch> {
    unpack_bc1_blocks_on(0, blocks, pixels, set_alpha, mode)
}

/// [`unpack_bc1_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc1_blocks_on(
    threads: u32,
    blocks: &[[u8; 8]],
    pixels: &mut [[Color32; 16]],
    set_alpha: bool,
    mode: Bc1ApproxMode,
) -> Result<bool, LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    let any_punchthrough = core::sync::atomic::AtomicBool::new(false);
    parallel::for_each_run(pixels, blocks, threads, |pixels, blocks| {
        let mut run_punchthrough = false;
        for (pixel_block, block) in pixels.iter_mut().zip(blocks) {
            run_punchthrough |= unpack_bc1(block, pixel_block, set_alpha, mode);
        }
        if run_punchthrough {
            any_punchthrough.store(true, core::sync::atomic::Ordering::Relaxed);
        }
    });
    Ok(any_punchthrough.load(core::sync::atomic::Ordering::Relaxed))
}

/// Unpacks many BC3 blocks to sets of 16 RGBA pixels across all the machine's threads,
/// returning `Ok(false)` if any block used 3-colour punchthrough alpha mode.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc3_blocks(
    blocks: &[[u8; 16]],
    pixels: &mut [[Color32; 16]],
    mode: Bc1ApproxMode,
) -> Result<bool, LengthMismatch> {
    unpack_bc3_blocks_on(0, blocks, pixels, mode)
}

/// [`unpack_bc3_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc3_blocks_on(
    threads: u32,
    blocks: &[[u8; 16]],
    pixels: &mut [[Color32; 16]],
    mode: Bc1ApproxMode,
) -> Result<bool, LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    let all_ok = core::sync::atomic::AtomicBool::new(true);
    parallel::for_each_run(pixels, blocks, threads, |pixels, blocks| {
        let mut run_ok = true;
        for (pixel_block, block) in pixels.iter_mut().zip(blocks) {
            run_ok &= unpack_bc3(block, pixel_block, mode);
        }
        if !run_ok {
            all_ok.store(false, core::sync::atomic::Ordering::Relaxed);
        }
    });
    Ok(all_ok.load(core::sync::atomic::Ordering::Relaxed))
}

/// Unpacks many BC4 blocks to 16-texel single-channel arrays across all the machine's threads.
/// [`unpack_bc4_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc4_blocks(
    blocks: &[[u8; 8]],
    pixels: &mut [[u8; 16]],
) -> Result<(), LengthMismatch> {
    unpack_bc4_blocks_on(0, blocks, pixels)
}

/// [`unpack_bc4_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc4_blocks_on(
    threads: u32,
    blocks: &[[u8; 8]],
    pixels: &mut [[u8; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(pixels, blocks, threads, |pixels, blocks| {
        for (pixel_block, block) in pixels.iter_mut().zip(blocks) {
            unpack_bc4(block, pixel_block, 1);
        }
    });
    Ok(())
}

/// Unpacks many BC5 blocks to 16-texel two-channel arrays across all the machine's threads.
/// [`unpack_bc5_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc5_blocks(
    blocks: &[[u8; 16]],
    pixels: &mut [[[u8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    unpack_bc5_blocks_on(0, blocks, pixels)
}

/// [`unpack_bc5_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc5_blocks_on(
    threads: u32,
    blocks: &[[u8; 16]],
    pixels: &mut [[[u8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(pixels, blocks, threads, |pixels, blocks| {
        for (pixel_block, block) in pixels.iter_mut().zip(blocks) {
            unpack_bc5(block, pixel_block.as_flattened_mut(), 0, 1, 2);
        }
    });
    Ok(())
}

/// Unpacks many `BC4_SNORM` blocks to 16-texel signed `i8` arrays across all the machine's
/// threads. [`unpack_bc4s_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc4s_blocks(
    blocks: &[[u8; 8]],
    pixels: &mut [[i8; 16]],
) -> Result<(), LengthMismatch> {
    unpack_bc4s_blocks_on(0, blocks, pixels)
}

/// [`unpack_bc4s_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc4s_blocks_on(
    threads: u32,
    blocks: &[[u8; 8]],
    pixels: &mut [[i8; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(pixels, blocks, threads, |pixels, blocks| {
        for (pixel_block, block) in pixels.iter_mut().zip(blocks) {
            unpack_bc4s(block, pixel_block, 1);
        }
    });
    Ok(())
}

/// Unpacks many `BC5_SNORM` blocks to 16-texel signed two-channel arrays across all the
/// machine's threads. [`unpack_bc5s_blocks_on`] takes the number of threads.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc5s_blocks(
    blocks: &[[u8; 16]],
    pixels: &mut [[[i8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    unpack_bc5s_blocks_on(0, blocks, pixels)
}

/// [`unpack_bc5s_blocks`] on a number of threads: 0 for all the machine has, 1 to stay on the
/// calling thread.
///
/// # Errors
///
/// Returns [`LengthMismatch`] if `blocks.len() != pixels.len()`; nothing is unpacked then.
pub fn unpack_bc5s_blocks_on(
    threads: u32,
    blocks: &[[u8; 16]],
    pixels: &mut [[[i8; 2]; 16]],
) -> Result<(), LengthMismatch> {
    LengthMismatch::check(blocks.len(), pixels.len())?;
    parallel::for_each_run(pixels, blocks, threads, |pixels, blocks| {
        for (pixel_block, block) in pixels.iter_mut().zip(blocks) {
            unpack_bc5s(block, pixel_block.as_flattened_mut(), 0, 1, 2);
        }
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_solid_block_comes_back_as_its_colour() {
        let encoder = Rgbcx::default();
        // Colours that 5:6:5 holds exactly come back exactly, at every level.
        for color in [
            [0u8, 0, 0, 255],
            [255, 255, 255, 255],
            [132, 130, 132, 255],
            [8, 4, 8, 255],
        ] {
            for level in [0, 5, 10, 18] {
                let mut block = [0u8; 8];
                encoder.encode_bc1(level, &mut block, &[color; 16], false, false, None);
                let mut pixels = [[0u8; 4]; 16];
                assert!(
                    !unpack_bc1(&block, &mut pixels, true, Bc1ApproxMode::Ideal),
                    "a 4-colour block"
                );
                assert_eq!(pixels, [color; 16]);
            }
        }
    }

    #[test]
    fn two_colours_are_kept() {
        let encoder = Rgbcx::default();
        let (a, b) = ([255u8, 0, 0, 255], [0u8, 0, 255, 255]);
        let mut source = [a; 16];
        for pixel in source.iter_mut().skip(8) {
            *pixel = b;
        }
        let mut block = [0u8; 8];
        encoder.encode_bc1(10, &mut block, &source, false, false, None);
        let mut pixels = [[0u8; 4]; 16];
        unpack_bc1(&block, &mut pixels, true, Bc1ApproxMode::Ideal);
        assert_eq!(pixels, source);
    }

    #[test]
    fn bc4_keeps_eight_even_steps() {
        // 0, 36, ... 252 are the eight values of a block from 252 down to 0, exactly.
        let mut values = [0u8; 16];
        for (i, value) in values.iter_mut().enumerate() {
            *value = (i as u8 % 8) * 36;
        }
        let mut block = [0u8; 8];
        encode_bc4(&mut block, &values, 1);
        assert_eq!(&block[..2], &[252, 0]);
        let mut unpacked = [0u8; 16];
        unpack_bc4(&block, &mut unpacked, 1);
        assert_eq!(unpacked, values);

        let mut searched = [0u8; 8];
        assert_eq!(
            encode_bc4_hq(
                &mut searched,
                &values,
                1,
                BC4_DEFAULT_SEARCH_RAD,
                BC4_USE_ALL_MODES,
                None
            ),
            0
        );
        unpack_bc4(&searched, &mut unpacked, 1);
        assert_eq!(unpacked, values);
    }

    #[test]
    fn bc3_and_bc5_put_their_channels_where_they_belong() {
        let encoder = Rgbcx::default();
        let mut source = [[0u8; 4]; 16];
        for (i, pixel) in source.iter_mut().enumerate() {
            *pixel = [200, 100, 50, if i < 8 { 0 } else { 255 }];
        }
        let mut block = [0u8; 16];
        encoder.encode_bc3(5, &mut block, &source);
        let mut pixels = [[0u8; 4]; 16];
        assert!(unpack_bc3(&block, &mut pixels, Bc1ApproxMode::Ideal));
        assert!(
            pixels
                .iter()
                .enumerate()
                .all(|(i, pixel)| pixel[3] == source[i][3])
        );

        encode_bc5(&mut block, source.as_flattened(), 0, 3, 4);
        let mut two = [0u8; 64];
        unpack_bc5(&block, &mut two, 0, 1, 4);
        assert!((0..16).all(|i| two[i * 4] == 200 && two[i * 4 + 1] == source[i][3]));
    }

    #[test]
    fn rgbcx_is_copy_debug_and_approx_mode_is_hash() {
        use std::collections::HashSet;

        let encoder = Rgbcx::new(Bc1ApproxMode::NVidia);
        let copy = encoder;
        assert_eq!(encoder.approx_mode(), copy.approx_mode());
        assert!(format!("{encoder:?}").contains("NVidia"));
        assert_eq!(
            std::mem::size_of::<Rgbcx>(),
            std::mem::size_of::<usize>() * 2
        );

        let mut set = HashSet::new();
        set.insert(Bc1ApproxMode::Ideal);
        set.insert(Bc1ApproxMode::NVidia);
        set.insert(Bc1ApproxMode::Amd);
        set.insert(Bc1ApproxMode::IdealRound4);
        assert_eq!(set.len(), 4);
    }

    #[test]
    #[should_panic(expected = "stride * 15 overflows usize")]
    fn encode_bc4_rejects_wrapping_stride() {
        let mut dst = [0u8; 8];
        let pixels = [0u8; 64];
        encode_bc4(&mut dst, &pixels, (usize::MAX / 15) + 1);
    }

    #[test]
    #[should_panic(expected = "too short for 16 values")]
    fn unpack_bc4_rejects_short_slice() {
        let block = [0u8; 8];
        let mut pixels = [0u8; 60];
        unpack_bc4(&block, &mut pixels, 4);
    }

    #[test]
    #[should_panic(expected = "too short for channels")]
    fn unpack_bc5_checks_both_channels_before_writing() {
        let block = [255u8; 16];
        let mut pixels = [0u8; 62];
        // chan0 (0 + 60 = 60 < 62) would fit, but chan1 (2 + 60 = 62 >= 62) does not.
        unpack_bc5(&block, &mut pixels, 0, 2, 4);
    }

    #[test]
    #[should_panic(expected = "stride * 15 overflows usize")]
    fn encode_bc4s_rejects_wrapping_stride() {
        let mut dst = [0u8; 8];
        let pixels = [0i8; 64];
        encode_bc4s(&mut dst, &pixels, (usize::MAX / 15) + 1);
    }

    #[test]
    fn encode_bc4_hq_handles_extreme_search_rad_zero_modes_and_unmasked_selectors() {
        let mut ramp = [0u8; 16];
        for (i, v) in ramp.iter_mut().enumerate() {
            *v = (i as u8) * 17;
        }

        // `mode_flag & 3 == 0` initializes `dst` and returns `u32::MAX` on both solid and ramp.
        let mut dst = [0xAAu8; 8];
        assert_eq!(encode_bc4_hq(&mut dst, &ramp, 1, 3, 0, None), u32::MAX);
        assert_eq!(dst, [0u8; 8]);

        let mut dst_solid = [0xAAu8; 8];
        assert_eq!(
            encode_bc4_hq(&mut dst_solid, &[42u8; 16], 1, 3, 0, None),
            u32::MAX
        );
        assert_eq!(dst_solid, [0u8; 8]);

        // `search_rad = 0x8000_0000` (which used to wrap to `i32::MIN` and panic `-search_rad`)
        // and `u32::MAX` clamp cleanly to `255`.
        let mut out_min = [0u8; 8];
        let err = encode_bc4_hq(&mut out_min, &ramp, 1, 0x8000_0000, BC4_USE_ALL_MODES, None);
        assert!(err < 2500);
        let mut out_max = [0u8; 8];
        assert_eq!(
            encode_bc4_hq(&mut out_max, &ramp, 1, u32::MAX, BC4_USE_ALL_MODES, None),
            err
        );
        assert_eq!(out_min, out_max);

        // Unmasked forced selectors (`> 7`) are masked `& 7` without corrupting adjacent bits.
        let unmasked = [0xFFu8, 8, 9, 10, 11, 12, 13, 14, 15, 0xFE, 0, 1, 2, 3, 4, 5];
        let masked = unmasked.map(|s| s & 7);
        let (mut a, mut b) = ([0u8; 8], [0u8; 8]);
        let err_a = encode_bc4_hq(&mut a, &ramp, 1, 2, BC4_USE_ALL_MODES, Some(&unmasked));
        let err_b = encode_bc4_hq(&mut b, &ramp, 1, 2, BC4_USE_ALL_MODES, Some(&masked));
        assert_eq!(err_a, err_b);
        assert_eq!(a, b);
    }

    #[test]
    fn force_selectors_are_honored_on_solid_bc1_and_bc4_blocks() {
        const SEL_TRANS: [u8; 4] = [0, 2, 3, 1];
        let encoder = Rgbcx::default();
        let forced_bc1: [u8; 16] = [0, 1, 2, 3, 3, 2, 1, 0, 0, 2, 1, 3, 2, 0, 3, 1];
        let unmasked_bc1 = forced_bc1.map(|s| s | 0xFC);

        for level in [0, 4, 10, 18] {
            for solid in [[0u8, 0, 0, 255], [120, 180, 60, 255], [255, 255, 255, 255]] {
                let (mut block_a, mut block_b) = ([0u8; 8], [0u8; 8]);
                encoder.encode_bc1(
                    level,
                    &mut block_a,
                    &[solid; 16],
                    false,
                    false,
                    Some(&forced_bc1),
                );
                encoder.encode_bc1(
                    level,
                    &mut block_b,
                    &[solid; 16],
                    false,
                    false,
                    Some(&unmasked_bc1),
                );
                assert_eq!(block_a, block_b);

                // Extract stored 2-bit selectors: either direct `SEL_TRANS` or `^ 0x55` if swapped.
                let mut expected_direct = [0u8; 4];
                let mut expected_inv = [0u8; 4];
                for row in 0..4 {
                    let mut byte = 0u8;
                    for col in 0..4 {
                        byte |= SEL_TRANS[usize::from(forced_bc1[row * 4 + col])] << (col * 2);
                    }
                    expected_direct[row] = byte;
                    expected_inv[row] = byte ^ 0x55;
                }
                assert!(
                    block_a[4..8] == expected_direct || block_a[4..8] == expected_inv,
                    "level {level}, solid {solid:?}, got {:?}",
                    &block_a[4..8]
                );
            }
        }

        // Solid BC4 HQ block with forced selectors in Mode 6 and Mode 8 (even with search_rad = 0).
        let forced_bc4: [u8; 16] = [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 1, 2, 3, 4];
        let mut expected_sel_bits = 0u64;
        for (i, &s) in forced_bc4.iter().enumerate() {
            expected_sel_bits |= u64::from(s) << (i * 3);
        }
        let expected_bytes = &expected_sel_bits.to_le_bytes()[..6];

        for mode_flag in [BC4_USE_MODE6_FLAG, BC4_USE_MODE8_FLAG, BC4_USE_ALL_MODES] {
            let mut block = [0u8; 8];
            let err = encode_bc4_hq(&mut block, &[100u8; 16], 1, 0, mode_flag, Some(&forced_bc4));
            assert!(err < u32::MAX);
            assert_eq!(&block[2..], expected_bytes);
        }
    }

    #[test]
    fn bc4s_and_bc5s_round_trip_signed_texels_and_sentinels() {
        // Exact 8-step ramp from 126 down to -126 (`step = 36`): `126, 90, 54, 18, -18, -54, -90, -126`.
        let mut ramp8 = [0i8; 16];
        for (i, v) in ramp8.iter_mut().enumerate() {
            *v = (126 - (i as i32 % 8) * 36) as i8;
        }
        let mut block = [0u8; 8];
        encode_bc4s(&mut block, &ramp8, 1);
        let mut unpacked = [0i8; 16];
        unpack_bc4s(&block, &mut unpacked, 1);
        assert_eq!(unpacked, ramp8);

        let mut block_hq = [0u8; 8];
        assert_eq!(
            encode_bc4s_hq(
                &mut block_hq,
                &ramp8,
                1,
                BC4_DEFAULT_SEARCH_RAD,
                BC4_USE_ALL_MODES,
                None,
            ),
            0
        );
        unpack_bc4s(&block_hq, &mut unpacked, 1);
        assert_eq!(unpacked, ramp8);

        // Solids at extremes `-128`, `-127`, `0`, `127`.
        for solid in [-128i8, -127, 0, 127] {
            encode_bc4s(&mut block, &[solid; 16], 1);
            unpack_bc4s(&block, &mut unpacked, 1);
            assert_eq!(unpacked, [solid; 16], "solid {solid}");

            assert_eq!(
                encode_bc4s_hq(&mut block_hq, &[solid; 16], 1, 3, BC4_USE_ALL_MODES, None),
                0
            );
            unpack_bc4s(&block_hq, &mut unpacked, 1);
            assert_eq!(unpacked, [solid; 16], "hq solid {solid}");
        }

        // Mode 6 block mixing `-128`, `127`, and 6 exact interior steps `-50, -30, -10, 10, 30, 50`.
        let mixed_mode6: [i8; 16] = [
            -128, 127, -50, -30, -10, 10, 30, 50, -128, 127, -50, 50, -30, 30, -10, 10,
        ];
        encode_bc4s(&mut block, &mixed_mode6, 1);
        unpack_bc4s(&block, &mut unpacked, 1);
        assert_eq!(unpacked, mixed_mode6);

        assert_eq!(
            encode_bc4s_hq(
                &mut block_hq,
                &mixed_mode6,
                1,
                BC4_DEFAULT_SEARCH_RAD,
                BC4_USE_ALL_MODES,
                None,
            ),
            0
        );
        unpack_bc4s(&block_hq, &mut unpacked, 1);
        assert_eq!(unpacked, mixed_mode6);

        // Endpoint `-128` clamping per RGTC SNORM spec: `[-127, -128]` has `r0 > r1` (Mode 8)
        // with both endpoints clamped to `-127`.
        let raw_endpoint_minus_128 = [
            (-127i8) as u8,
            (-128i8) as u8,
            0xFF,
            0xFF,
            0xFF,
            0xFF,
            0xFF,
            0xFF,
        ];
        unpack_bc4s(&raw_endpoint_minus_128, &mut unpacked, 1);
        assert_eq!(unpacked, [-127i8; 16]);

        // BC5S two-channel interleaving.
        let mut rg = [0i8; 64];
        for i in 0..16 {
            rg[i * 4] = ramp8[i];
            rg[i * 4 + 1] = mixed_mode6[i];
        }
        let mut bc5s = [0u8; 16];
        encode_bc5s(&mut bc5s, &rg, 0, 1, 4);
        let mut rg_back = [0i8; 64];
        unpack_bc5s(&bc5s, &mut rg_back, 0, 1, 4);
        for i in 0..16 {
            assert_eq!(rg_back[i * 4], ramp8[i]);
            assert_eq!(rg_back[i * 4 + 1], mixed_mode6[i]);
        }

        let mut bc5s_hq = [0u8; 16];
        encode_bc5s_hq(
            &mut bc5s_hq,
            &rg,
            0,
            1,
            4,
            BC4_DEFAULT_SEARCH_RAD,
            BC4_USE_ALL_MODES,
        );
        rg_back.fill(0);
        unpack_bc5s(&bc5s_hq, &mut rg_back, 0, 1, 4);
        for i in 0..16 {
            assert_eq!(rg_back[i * 4], ramp8[i]);
            assert_eq!(rg_back[i * 4 + 1], mixed_mode6[i]);
        }
    }

    #[test]
    fn encode_bc1_alpha_preserves_punchthrough_mask_and_opaque_colors() {
        for mode in [
            Bc1ApproxMode::Ideal,
            Bc1ApproxMode::NVidia,
            Bc1ApproxMode::Amd,
            Bc1ApproxMode::IdealRound4,
        ] {
            let encoder = Rgbcx::new(mode);

            // 1. Fully transparent block -> 3-colour mode, all `[0, 0, 0, 0]`.
            let transparent = [[200u8, 100, 50, 40]; 16];
            let mut block = [0u8; 8];
            encoder.encode_bc1_alpha(18, &mut block, &transparent, 128);
            let mut out = [[0u8; 4]; 16];
            assert!(unpack_bc1(&block, &mut out, true, mode));
            assert_eq!(out, [[0u8, 0, 0, 0]; 16]);

            // 2. Fully opaque block with pitch-black pixels -> MUST keep alpha = 255 on black!
            let mut opaque_with_black = [[255u8, 255, 255, 255]; 16];
            opaque_with_black[0] = [0, 0, 0, 255];
            opaque_with_black[5] = [1, 1, 1, 200];
            encoder.encode_bc1_alpha(18, &mut block, &opaque_with_black, 128);
            unpack_bc1(&block, &mut out, true, mode);
            for (i, p) in out.iter().enumerate() {
                assert_eq!(p[3], 255, "opaque pixel {i} lost alpha: {p:?}");
            }

            // 3. Mixed transparent + 3 collinear opaque colours (endpoint, midpoint, endpoint).
            let mut three_col = [[0u8; 4]; 16];
            for (i, p) in three_col.iter_mut().enumerate() {
                *p = match i % 4 {
                    0 => [200, 100, 50, 40],
                    1 => [0, 0, 255, 255],
                    2 => [127, 0, 127, 200],
                    _ => [255, 0, 0, 255],
                };
            }
            encoder.encode_bc1_alpha(10, &mut block, &three_col, 128);
            assert!(unpack_bc1(&block, &mut out, true, mode));
            for i in 0..16 {
                if three_col[i][3] < 128 {
                    assert_eq!(out[i], [0, 0, 0, 0]);
                } else {
                    assert_eq!(out[i][3], 255);
                    for c in 0..3 {
                        assert!(
                            (i32::from(out[i][c]) - i32::from(three_col[i][c])).abs() <= 4,
                            "mode {mode:?} texel {i}: {:?} vs {:?}",
                            out[i],
                            three_col[i]
                        );
                    }
                }
            }

            // 4. Mixed transparent + wide opaque gradient across levels.
            let mut mixed = [[0u8; 4]; 16];
            for (i, p) in mixed.iter_mut().enumerate() {
                let alpha = if i % 3 == 0 { 60 } else { 220 };
                *p = [(i as u8) * 16, 240 - (i as u8) * 12, 80, alpha];
            }
            for level in [0, 3, 10, 18] {
                encoder.encode_bc1_alpha(level, &mut block, &mixed, 128);
                assert!(unpack_bc1(&block, &mut out, true, mode));
                for i in 0..16 {
                    if mixed[i][3] < 128 {
                        assert_eq!(out[i], [0, 0, 0, 0], "transparent texel {i}");
                    } else {
                        assert_eq!(out[i][3], 255, "opaque texel {i}");
                        for c in 0..3 {
                            assert!(
                                (i32::from(out[i][c]) - i32::from(mixed[i][c])).abs() <= 40,
                                "mode {mode:?} level {level} texel {i}: {:?} vs {:?}",
                                out[i],
                                mixed[i]
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn batch_helpers_match_single_block_and_report_length_mismatch() {
        let encoder = Rgbcx::default();
        let count = 80usize;

        let mut rgba_inputs = vec![[[0u8; 4]; 16]; count];
        let mut u8_inputs = vec![[0u8; 16]; count];
        let mut u8x2_inputs = vec![[[0u8; 2]; 16]; count];
        let mut i8_inputs = vec![[0i8; 16]; count];
        let mut i8x2_inputs = vec![[[0i8; 2]; 16]; count];

        for b in 0..count {
            for i in 0..16 {
                let v = ((b * 7 + i * 13) & 0xFF) as u8;
                let a = if (b + i) % 5 == 0 { 32 } else { 220 };
                rgba_inputs[b][i] = [v, v.wrapping_mul(3), 255 - v, a];
                u8_inputs[b][i] = v;
                u8x2_inputs[b][i] = [v, 255 - v];
                i8_inputs[b][i] = (i16::from(v) - 128) as i8;
                i8x2_inputs[b][i] = [
                    (i16::from(v) - 128) as i8,
                    (127 - (i16::from(v) % 255)) as i8,
                ];
            }
        }

        // BC1 & BC1 alpha
        let mut bc1_par = vec![[0u8; 8]; count];
        encoder
            .encode_bc1_blocks_on(4, 6, &mut bc1_par, &rgba_inputs, true, false)
            .unwrap();
        for b in 0..count {
            let mut single = [0u8; 8];
            encoder.encode_bc1(6, &mut single, &rgba_inputs[b], true, false, None);
            assert_eq!(bc1_par[b], single);
        }
        let mut rgba_out = vec![[[0u8; 4]; 16]; count];
        unpack_bc1_blocks_on(4, &bc1_par, &mut rgba_out, true, Bc1ApproxMode::Ideal).unwrap();

        let mut bc1a_par = vec![[0u8; 8]; count];
        encoder
            .encode_bc1_alpha_blocks_on(4, 10, &mut bc1a_par, &rgba_inputs, 128)
            .unwrap();
        assert!(
            unpack_bc1_blocks_on(4, &bc1a_par, &mut rgba_out, true, Bc1ApproxMode::Ideal).unwrap()
        );

        // BC3 & BC3 HQ
        let mut bc3_par = vec![[0u8; 16]; count];
        encoder
            .encode_bc3_blocks_on(4, 5, &mut bc3_par, &rgba_inputs)
            .unwrap();
        assert!(unpack_bc3_blocks_on(4, &bc3_par, &mut rgba_out, Bc1ApproxMode::Ideal).unwrap());

        let mut bc3_hq_par = vec![[0u8; 16]; count];
        encoder
            .encode_bc3_hq_blocks_on(
                4,
                5,
                &mut bc3_hq_par,
                &rgba_inputs,
                BC4_DEFAULT_SEARCH_RAD,
                BC4_USE_ALL_MODES,
            )
            .unwrap();

        // BC4, BC5, BC4S, BC5S
        let mut bc4_par = vec![[0u8; 8]; count];
        encode_bc4_blocks_on(4, &mut bc4_par, &u8_inputs).unwrap();
        encode_bc4_hq_blocks_on(4, &mut bc4_par, &u8_inputs, 2, BC4_USE_ALL_MODES).unwrap();
        let mut u8_out = vec![[0u8; 16]; count];
        unpack_bc4_blocks_on(4, &bc4_par, &mut u8_out).unwrap();

        let mut bc5_par = vec![[0u8; 16]; count];
        encode_bc5_blocks_on(4, &mut bc5_par, &u8x2_inputs).unwrap();
        encode_bc5_hq_blocks_on(4, &mut bc5_par, &u8x2_inputs, 2, BC4_USE_ALL_MODES).unwrap();
        let mut u8x2_out = vec![[[0u8; 2]; 16]; count];
        unpack_bc5_blocks_on(4, &bc5_par, &mut u8x2_out).unwrap();

        let mut bc4s_par = vec![[0u8; 8]; count];
        encode_bc4s_blocks_on(4, &mut bc4s_par, &i8_inputs).unwrap();
        encode_bc4s_hq_blocks_on(4, &mut bc4s_par, &i8_inputs, 2, BC4_USE_ALL_MODES).unwrap();
        let mut i8_out = vec![[0i8; 16]; count];
        unpack_bc4s_blocks_on(4, &bc4s_par, &mut i8_out).unwrap();

        let mut bc5s_par = vec![[0u8; 16]; count];
        encode_bc5s_blocks_on(4, &mut bc5s_par, &i8x2_inputs).unwrap();
        encode_bc5s_hq_blocks_on(4, &mut bc5s_par, &i8x2_inputs, 2, BC4_USE_ALL_MODES).unwrap();
        let mut i8x2_out = vec![[[0i8; 2]; 16]; count];
        unpack_bc5s_blocks_on(4, &bc5s_par, &mut i8x2_out).unwrap();

        // Mismatched lengths return `Err(LengthMismatch)` without panicking.
        assert_eq!(
            encode_bc4s_blocks(&mut bc4s_par[..10], &i8_inputs[..9]),
            Err(LengthMismatch {
                blocks: 10,
                pixels: 9
            })
        );
        assert_eq!(
            unpack_bc5s_blocks(&bc5s_par[..4], &mut i8x2_out[..5]),
            Err(LengthMismatch {
                blocks: 4,
                pixels: 5
            })
        );
    }
}
