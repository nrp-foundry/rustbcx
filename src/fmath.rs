//! Float helpers the ports share, including `#![no_std]` IEEE-754 `sqrt` and `powf`. (The
//! crate's own.)

/// `f32::floor`, by way of an int. On x86-64 without SSE4.1, which is what Rust builds for
/// unless told otherwise, the standard library's `floor` is a call into a software routine;
/// this is a conversion and a compare, and gives the same float for every float, the sign of a
/// zero included.
#[inline]
pub(crate) fn floor(x: f32) -> f32 {
    // (Not-a-number and the infinities fail the test and come back as they are, as do floats
    // of 2^23 and beyond, which are whole already.)
    if x.abs() < 8_388_608.0 && x != 0.0 {
        let truncated = x as i32 as f32;
        if truncated > x {
            truncated - 1.0
        } else {
            truncated
        }
    } else {
        x
    }
}

/// IEEE-754 single-precision square root (`x.sqrt()` with `std`, exact integer-mantissa
/// fallback under `#![no_std]`).
#[inline]
pub(crate) fn sqrtf(x: f32) -> f32 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        sqrtf_nostd(x)
    }
}

/// IEEE-754 double-precision square root (`x.sqrt()` with `std`, exact integer-mantissa
/// fallback under `#![no_std]`).
#[inline]
pub(crate) fn sqrt(x: f64) -> f64 {
    #[cfg(feature = "std")]
    {
        x.sqrt()
    }
    #[cfg(not(feature = "std"))]
    {
        sqrt64_nostd(x)
    }
}

/// Exact IEEE-754 round-to-nearest-even `f64` square root using `u128::isqrt`.
#[cfg_attr(feature = "std", allow(dead_code))]
const fn sqrt64_nostd(mut x: f64) -> f64 {
    if x == 0.0 || x.is_infinite() && x > 0.0 {
        return x;
    }
    if x < 0.0 || x.is_nan() {
        return f64::NAN;
    }

    let mut exp = 0i32;
    if (x.to_bits() & 0x7ff0_0000_0000_0000) == 0 {
        // Subnormal: scale into normal range by 2^52.
        x *= 4_503_599_627_370_496.0;
        exp -= 52;
    }
    let bits = x.to_bits();
    exp += ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut mant = (bits & 0x000f_ffff_ffff_ffff) | (1u64 << 52);
    if (exp & 1) != 0 {
        mant <<= 1;
        exp -= 1;
    }
    // `mant` is in `[2^52, 2^54)` and `exp` is even. `scaled = mant * 2^54` is even, so an odd
    // `s = floor(sqrt(scaled))` always satisfies `s^2 < scaled` strictly and rounds up.
    let scaled = (mant as u128) << 54;
    let s = scaled.isqrt() as u64;
    let mut sig = (s >> 1) + (s & 1);
    let mut out_exp = (exp >> 1) + 1023;
    if sig >= (1u64 << 53) {
        sig >>= 1;
        out_exp += 1;
    }
    f64::from_bits(((out_exp as u64) << 52) | (sig & 0x000f_ffff_ffff_ffff))
}

/// Exact IEEE-754 round-to-nearest-even `f32` square root (no double-rounding exists for
/// `sqrt` from 53-bit `f64` to 24-bit `f32`).
#[cfg_attr(feature = "std", allow(dead_code))]
const fn sqrtf_nostd(x: f32) -> f32 {
    if x == 0.0 || x.is_infinite() && x > 0.0 {
        return x;
    }
    if x < 0.0 || x.is_nan() {
        return f32::NAN;
    }
    sqrt64_nostd(x as f64) as f32
}

const fn ldexp64(mut val: f64, mut exp: i32) -> f64 {
    if val == 0.0 || !val.is_finite() {
        return val;
    }
    while exp > 1023 {
        val *= f64::from_bits(2046u64 << 52);
        exp -= 1023;
        if !val.is_finite() {
            return val;
        }
    }
    while exp < -1022 {
        val *= f64::from_bits(1u64 << 52);
        exp += 1022;
        if val == 0.0 {
            return val;
        }
    }
    val * f64::from_bits(((exp + 1023) as u64) << 52)
}

const fn factorial(n: u32) -> f64 {
    let mut acc = 1u64;
    let mut i = 2u32;
    while i <= n {
        acc *= i as u64;
        i += 1;
    }
    acc as f64
}

/// Pure-Rust `const fn` `base.powf(exp)` for positive `base` (used to build the sRGB lookup
/// tables at compile time without `std`).
pub(crate) const fn powf64_pos(mut base: f64, exp: f64) -> f64 {
    if exp == 0.0 || base == 1.0 {
        return 1.0;
    }
    if base <= 0.0 {
        return 0.0;
    }
    let mut exp2_base = 0i32;
    if (base.to_bits() & 0x7ff0_0000_0000_0000) == 0 {
        base *= 4_503_599_627_370_496.0;
        exp2_base -= 52;
    }
    let bits = base.to_bits();
    exp2_base += ((bits >> 52) & 0x7ff) as i32 - 1023;
    let mut mant = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | (1023u64 << 52));
    if mant > core::f64::consts::SQRT_2 {
        mant *= 0.5;
        exp2_base += 1;
    }

    let ratio = (mant - 1.0) / (mant + 1.0);
    let ratio2 = ratio * ratio;
    let denoms = [19.0, 17.0, 15.0, 13.0, 11.0, 9.0, 7.0, 5.0, 3.0, 1.0];
    let mut poly = 1.0 / 21.0;
    let mut d = 0usize;
    while d < denoms.len() {
        poly = poly * ratio2 + 1.0 / denoms[d];
        d += 1;
    }
    let ln_m = 2.0 * ratio * poly;

    let exp2_total = exp * (exp2_base as f64 + ln_m * core::f64::consts::LOG2_E);
    if exp2_total > 1024.0 {
        return f64::INFINITY;
    }
    if exp2_total < -1075.0 {
        return 0.0;
    }

    let exp2_out = (if exp2_total >= 0.0 {
        exp2_total + 0.5
    } else {
        exp2_total - 0.5
    }) as i32;
    let rem = (exp2_total - exp2_out as f64) * core::f64::consts::LN_2;

    let mut exp_r = 1.0 / 6_227_020_800.0;
    let mut idx = 12u32;
    while idx >= 1 {
        exp_r = exp_r * rem + 1.0 / factorial(idx);
        idx -= 1;
    }
    exp_r = exp_r * rem + 1.0;

    ldexp64(exp_r, exp2_out)
}

#[cfg(test)]
mod tests {
    use super::{floor, powf64_pos, sqrt64_nostd, sqrtf_nostd};

    #[test]
    fn floor_is_the_standard_librarys_floor() {
        let same = |x: f32| {
            let (ours, theirs) = (floor(x), x.floor());
            assert!(
                ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan()),
                "{x}: {ours} {theirs}"
            );
        };
        for x in [
            0.0,
            -0.0,
            0.5,
            -0.5,
            1.0,
            -1.0,
            0.999_999_94,
            -0.999_999_94,
            8_388_607.5,
            -8_388_607.5,
            8_388_608.0,
            -8_388_608.0,
            1e30,
            -1e30,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::MIN_POSITIVE,
            -f32::MIN_POSITIVE,
            1e-45,
            -1e-45,
        ] {
            same(x);
        }
        // A spread of every kind of float: one bit pattern in each 9,973.
        let mut bits = 0u32;
        loop {
            same(f32::from_bits(bits));
            match bits.checked_add(9973) {
                Some(next) => bits = next,
                None => break,
            }
        }
        // And every float near the whole numbers a colour goes through.
        for whole in -300..300 {
            let x = whole as f32;
            for step in -3i32..=3 {
                same(f32::from_bits((x.to_bits() as i32 + step) as u32));
            }
        }
    }

    #[test]
    fn nostd_sqrt_and_pow_match_std() {
        for &x in &[
            0.0f32,
            -0.0,
            1.0,
            2.0,
            3.0,
            0.25,
            f32::MIN_POSITIVE,
            1e-45,
            f32::MAX,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            -1.0,
        ] {
            let (ours, theirs) = (sqrtf_nostd(x), x.sqrt());
            assert!(
                ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan()),
                "f32 {x}: {ours} vs {theirs}"
            );
        }
        let mut bits = 0u32;
        loop {
            let x = f32::from_bits(bits);
            let (ours, theirs) = (sqrtf_nostd(x), x.sqrt());
            assert!(
                ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan()),
                "f32 bits {bits:#x}: {ours} vs {theirs}"
            );
            match bits.checked_add(31_337) {
                Some(next) => bits = next,
                None => break,
            }
        }
        for &x in &[
            0.0f64,
            -0.0,
            1.0,
            2.0,
            3.0,
            f64::from_bits(1),
            f64::MIN_POSITIVE,
            f64::from_bits(0x7fef_ffff_ffff_ffff),
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            -4.0,
        ] {
            let (ours, theirs) = (sqrt64_nostd(x), x.sqrt());
            assert!(
                ours.to_bits() == theirs.to_bits() || (ours.is_nan() && theirs.is_nan()),
                "f64 {x}: {ours} vs {theirs}"
            );
        }
        for i in 0..=512 {
            let s = f64::from(i) / 512.0;
            let base = (s + 0.055) / 1.055;
            assert_eq!(
                (powf64_pos(base, 2.4) as f32).to_bits(),
                (base.powf(2.4) as f32).to_bits()
            );
        }
    }
}
