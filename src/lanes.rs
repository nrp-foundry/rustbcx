//! Four floats, or four ints, worked on together: what the hottest loops of the encoders are
//! written with, so that the same arithmetic is done on four pixels at a time. (The crate's
//! own.)
//!
//! Each lane is given exactly the operations the plain loop gave one pixel, in the same
//! order, so the results are the same bits. As plain arrays here, the compiler turns the
//! loops over them into SIMD instructions by itself. With the `nightly-simd` feature they are
//! `core::simd` vectors, which says so outright and needs a nightly compiler.

// (Each operation stands for one of ISPC's / SSE2's vector instructions, and is inlined into the
// kernels that use it, as ISPC's would be; without `always` some are not.)
#![allow(clippy::inline_always, dead_code)]

#[cfg(not(feature = "nightly-simd"))]
mod plain {
    /// Four floats.
    #[derive(Clone, Copy)]
    pub(crate) struct F4([f32; 4]);

    /// Four ints.
    #[derive(Clone, Copy)]
    pub(crate) struct I4([i32; 4]);

    impl F4 {
        #[inline(always)]
        pub(crate) fn from_array(values: [f32; 4]) -> F4 {
            F4(values)
        }

        #[inline(always)]
        pub(crate) fn splat(value: f32) -> F4 {
            F4([value; 4])
        }

        #[inline(always)]
        pub(crate) fn to_array(self) -> [f32; 4] {
            self.0
        }

        #[inline(always)]
        pub(crate) fn sub(self, other: F4) -> F4 {
            F4(core::array::from_fn(|i| self.0[i] - other.0[i]))
        }

        #[inline(always)]
        pub(crate) fn add(self, other: F4) -> F4 {
            F4(core::array::from_fn(|i| self.0[i] + other.0[i]))
        }

        #[inline(always)]
        pub(crate) fn mul(self, other: F4) -> F4 {
            F4(core::array::from_fn(|i| self.0[i] * other.0[i]))
        }

        /// Non-fused `(self * mul_by) + add_to`, rounding the product to `f32` before adding so
        /// every lane matches scalar IEEE-754 arithmetic without FMA contraction.
        #[inline(always)]
        pub(crate) fn mul_add_unfused(self, mul_by: F4, add_to: F4) -> F4 {
            self.mul(mul_by).add(add_to)
        }

        #[inline(always)]
        pub(crate) fn abs(self) -> F4 {
            F4(self.0.map(f32::abs))
        }

        #[inline(always)]
        pub(crate) fn floor(self) -> F4 {
            F4(self.0.map(crate::fmath::floor))
        }

        /// Float to int in each lane as x86's instruction does it: toward zero, and `i32::MIN`
        /// when out of range or not a number.
        #[inline(always)]
        pub(crate) fn to_i4(self) -> I4 {
            I4(self.0.map(|v| {
                if (-2_147_483_648.0..2_147_483_648.0).contains(&v) {
                    v as i32
                } else {
                    i32::MIN
                }
            }))
        }

        /// In each lane `self` where it is less than `other`, else `other`.
        #[inline(always)]
        pub(crate) fn lesser(self, other: F4) -> F4 {
            F4(core::array::from_fn(|i| {
                if self.0[i] < other.0[i] {
                    self.0[i]
                } else {
                    other.0[i]
                }
            }))
        }

        /// In each lane `self` where it is greater than `other`, else `other`.
        #[inline(always)]
        pub(crate) fn greater(self, other: F4) -> F4 {
            F4(core::array::from_fn(|i| {
                if self.0[i] > other.0[i] {
                    self.0[i]
                } else {
                    other.0[i]
                }
            }))
        }

        /// IEEE-754 `minNum` (`f32::min` / `SimdFloat::simd_min`) in each lane.
        #[inline(always)]
        pub(crate) fn min(self, other: F4) -> F4 {
            F4(core::array::from_fn(|i| self.0[i].min(other.0[i])))
        }

        /// IEEE-754 `maxNum` (`f32::max` / `SimdFloat::simd_max`) in each lane.
        #[inline(always)]
        pub(crate) fn max(self, other: F4) -> F4 {
            F4(core::array::from_fn(|i| self.0[i].max(other.0[i])))
        }

        /// Clamps each lane to `[low, high]` using `greater(low).lesser(high)`.
        #[inline(always)]
        pub(crate) fn clamp(self, low: F4, high: F4) -> F4 {
            self.greater(low).lesser(high)
        }

        /// In each lane `then` where `self` equals `other`, else `otherwise`.
        #[inline(always)]
        pub(crate) fn where_equal(self, other: F4, then: I4, otherwise: I4) -> I4 {
            I4(core::array::from_fn(|i| {
                if self.0[i] == other.0[i] {
                    then.0[i]
                } else {
                    otherwise.0[i]
                }
            }))
        }

        /// In each lane `then` where `self` is less than `other`, else `otherwise`.
        #[inline(always)]
        pub(crate) fn where_less(self, other: F4, then: I4, otherwise: I4) -> I4 {
            I4(core::array::from_fn(|i| {
                if self.0[i] < other.0[i] {
                    then.0[i]
                } else {
                    otherwise.0[i]
                }
            }))
        }

        /// Left-to-right ordered horizontal float sum `((v[0] + v[1]) + v[2]) + v[3]`.
        #[inline(always)]
        pub(crate) fn sum_ordered(self) -> f32 {
            ((self.0[0] + self.0[1]) + self.0[2]) + self.0[3]
        }
    }

    impl I4 {
        #[inline(always)]
        pub(crate) fn from_array(values: [i32; 4]) -> I4 {
            I4(values)
        }

        #[inline(always)]
        pub(crate) fn splat(value: i32) -> I4 {
            I4([value; 4])
        }

        #[inline(always)]
        pub(crate) fn to_array(self) -> [i32; 4] {
            self.0
        }

        #[inline(always)]
        pub(crate) fn to_f4(self) -> F4 {
            F4(self.0.map(|v| v as f32))
        }

        #[inline(always)]
        pub(crate) fn add(self, other: I4) -> I4 {
            I4(core::array::from_fn(|i| self.0[i].wrapping_add(other.0[i])))
        }

        #[inline(always)]
        pub(crate) fn sub(self, other: I4) -> I4 {
            I4(core::array::from_fn(|i| self.0[i].wrapping_sub(other.0[i])))
        }

        #[inline(always)]
        pub(crate) fn mul(self, other: I4) -> I4 {
            I4(core::array::from_fn(|i| self.0[i].wrapping_mul(other.0[i])))
        }

        #[inline(always)]
        pub(crate) fn abs(self) -> I4 {
            I4(self.0.map(i32::wrapping_abs))
        }

        #[inline(always)]
        pub(crate) fn min(self, other: I4) -> I4 {
            I4(core::array::from_fn(|i| self.0[i].min(other.0[i])))
        }

        #[inline(always)]
        pub(crate) fn max(self, other: I4) -> I4 {
            I4(core::array::from_fn(|i| self.0[i].max(other.0[i])))
        }

        #[inline(always)]
        pub(crate) fn clamp(self, low: I4, high: I4) -> I4 {
            self.max(low).min(high)
        }

        #[inline(always)]
        pub(crate) fn bitand(self, other: I4) -> I4 {
            I4(core::array::from_fn(|i| self.0[i] & other.0[i]))
        }

        #[inline(always)]
        pub(crate) fn bitor(self, other: I4) -> I4 {
            I4(core::array::from_fn(|i| self.0[i] | other.0[i]))
        }

        #[inline(always)]
        pub(crate) fn shl(self, bits: u32) -> I4 {
            I4(core::array::from_fn(|i| self.0[i].wrapping_shl(bits)))
        }

        #[inline(always)]
        pub(crate) fn shr(self, bits: u32) -> I4 {
            I4(core::array::from_fn(|i| self.0[i].wrapping_shr(bits)))
        }

        #[inline(always)]
        pub(crate) fn where_equal(self, other: I4, then: I4, otherwise: I4) -> I4 {
            I4(core::array::from_fn(|i| {
                if self.0[i] == other.0[i] {
                    then.0[i]
                } else {
                    otherwise.0[i]
                }
            }))
        }

        #[inline(always)]
        pub(crate) fn where_less(self, other: I4, then: I4, otherwise: I4) -> I4 {
            I4(core::array::from_fn(|i| {
                if self.0[i] < other.0[i] {
                    then.0[i]
                } else {
                    otherwise.0[i]
                }
            }))
        }

        #[inline(always)]
        pub(crate) fn where_less_eq(self, other: I4, then: I4, otherwise: I4) -> I4 {
            I4(core::array::from_fn(|i| {
                if self.0[i] <= other.0[i] {
                    then.0[i]
                } else {
                    otherwise.0[i]
                }
            }))
        }

        /// Select `then` in lanes where `self != 0`, else `otherwise` (`F4`).
        #[inline(always)]
        pub(crate) fn select_f4(self, then: F4, otherwise: F4) -> F4 {
            F4(core::array::from_fn(|i| {
                if self.0[i] != 0 {
                    then.0[i]
                } else {
                    otherwise.0[i]
                }
            }))
        }

        /// Select `then` in lanes where `self != 0`, else `otherwise` (`I4`).
        #[inline(always)]
        pub(crate) fn select_i4(self, then: I4, otherwise: I4) -> I4 {
            I4(core::array::from_fn(|i| {
                if self.0[i] != 0 {
                    then.0[i]
                } else {
                    otherwise.0[i]
                }
            }))
        }

        /// Wrapping horizontal sum across all four integer lanes.
        #[inline(always)]
        pub(crate) fn sum(self) -> i32 {
            self.0[0]
                .wrapping_add(self.0[1])
                .wrapping_add(self.0[2])
                .wrapping_add(self.0[3])
        }
    }
}

#[cfg(feature = "nightly-simd")]
mod simd {
    use core::simd::cmp::{SimdOrd, SimdPartialEq, SimdPartialOrd};
    use core::simd::num::{SimdFloat, SimdInt};
    use core::simd::{Select, f32x4, i32x4};

    /// Four floats.
    #[derive(Clone, Copy)]
    pub(crate) struct F4(f32x4);

    /// Four ints.
    #[derive(Clone, Copy)]
    pub(crate) struct I4(i32x4);

    impl F4 {
        #[inline(always)]
        pub(crate) fn from_array(values: [f32; 4]) -> F4 {
            F4(f32x4::from_array(values))
        }

        #[inline(always)]
        pub(crate) fn splat(value: f32) -> F4 {
            F4(f32x4::splat(value))
        }

        #[inline(always)]
        pub(crate) fn to_array(self) -> [f32; 4] {
            self.0.to_array()
        }

        #[inline(always)]
        pub(crate) fn sub(self, other: F4) -> F4 {
            F4(self.0 - other.0)
        }

        #[inline(always)]
        pub(crate) fn add(self, other: F4) -> F4 {
            F4(self.0 + other.0)
        }

        #[inline(always)]
        pub(crate) fn mul(self, other: F4) -> F4 {
            F4(self.0 * other.0)
        }

        /// Non-fused `(self * mul_by) + add_to`, rounding the product to `f32` before adding so
        /// every lane matches scalar IEEE-754 arithmetic without FMA contraction.
        #[inline(always)]
        pub(crate) fn mul_add_unfused(self, mul_by: F4, add_to: F4) -> F4 {
            F4((self.0 * mul_by.0) + add_to.0)
        }

        #[inline(always)]
        pub(crate) fn abs(self) -> F4 {
            F4(self.0.abs())
        }

        #[inline(always)]
        pub(crate) fn floor(self) -> F4 {
            let in_range =
                self.0.abs().simd_lt(f32x4::splat(8_388_608.0)) & self.0.simd_ne(f32x4::splat(0.0));
            let truncated = self.0.cast::<i32>().cast::<f32>();
            let floored = truncated
                .simd_gt(self.0)
                .select(truncated - f32x4::splat(1.0), truncated);
            F4(in_range.select(floored, self.0))
        }

        /// Float to int in each lane as x86's instruction does it: toward zero, and `i32::MIN`
        /// when out of range or not a number.
        #[inline(always)]
        pub(crate) fn to_i4(self) -> I4 {
            let fits = self.0.simd_ge(f32x4::splat(-2_147_483_648.0))
                & self.0.simd_lt(f32x4::splat(2_147_483_648.0));
            I4(fits.select(self.0.cast::<i32>(), i32x4::splat(i32::MIN)))
        }

        /// In each lane `self` where it is less than `other`, else `other`.
        #[inline(always)]
        pub(crate) fn lesser(self, other: F4) -> F4 {
            F4(self.0.simd_lt(other.0).select(self.0, other.0))
        }

        /// In each lane `self` where it is greater than `other`, else `other`.
        #[inline(always)]
        pub(crate) fn greater(self, other: F4) -> F4 {
            F4(self.0.simd_gt(other.0).select(self.0, other.0))
        }

        /// IEEE-754 `minNum` (`f32::min` / `SimdFloat::simd_min`) in each lane.
        #[inline(always)]
        pub(crate) fn min(self, other: F4) -> F4 {
            F4(self.0.simd_min(other.0))
        }

        /// IEEE-754 `maxNum` (`f32::max` / `SimdFloat::simd_max`) in each lane.
        #[inline(always)]
        pub(crate) fn max(self, other: F4) -> F4 {
            F4(self.0.simd_max(other.0))
        }

        /// Clamps each lane to `[low, high]` using `greater(low).lesser(high)`.
        #[inline(always)]
        pub(crate) fn clamp(self, low: F4, high: F4) -> F4 {
            self.greater(low).lesser(high)
        }

        /// In each lane `then` where `self` equals `other`, else `otherwise`.
        #[inline(always)]
        pub(crate) fn where_equal(self, other: F4, then: I4, otherwise: I4) -> I4 {
            I4(self.0.simd_eq(other.0).select(then.0, otherwise.0))
        }

        /// In each lane `then` where `self` is less than `other`, else `otherwise`.
        #[inline(always)]
        pub(crate) fn where_less(self, other: F4, then: I4, otherwise: I4) -> I4 {
            I4(self.0.simd_lt(other.0).select(then.0, otherwise.0))
        }

        /// Left-to-right ordered horizontal float sum `((v[0] + v[1]) + v[2]) + v[3]`.
        #[inline(always)]
        pub(crate) fn sum_ordered(self) -> f32 {
            let a = self.0.to_array();
            ((a[0] + a[1]) + a[2]) + a[3]
        }
    }

    impl I4 {
        #[inline(always)]
        pub(crate) fn from_array(values: [i32; 4]) -> I4 {
            I4(i32x4::from_array(values))
        }

        #[inline(always)]
        pub(crate) fn splat(value: i32) -> I4 {
            I4(i32x4::splat(value))
        }

        #[inline(always)]
        pub(crate) fn to_array(self) -> [i32; 4] {
            self.0.to_array()
        }

        #[inline(always)]
        pub(crate) fn to_f4(self) -> F4 {
            F4(self.0.cast::<f32>())
        }

        #[inline(always)]
        pub(crate) fn add(self, other: I4) -> I4 {
            I4(self.0 + other.0)
        }

        #[inline(always)]
        pub(crate) fn sub(self, other: I4) -> I4 {
            I4(self.0 - other.0)
        }

        #[inline(always)]
        pub(crate) fn mul(self, other: I4) -> I4 {
            I4(self.0 * other.0)
        }

        #[inline(always)]
        pub(crate) fn abs(self) -> I4 {
            I4(self.0.abs())
        }

        #[inline(always)]
        pub(crate) fn min(self, other: I4) -> I4 {
            I4(self.0.simd_min(other.0))
        }

        #[inline(always)]
        pub(crate) fn max(self, other: I4) -> I4 {
            I4(self.0.simd_max(other.0))
        }

        #[inline(always)]
        pub(crate) fn clamp(self, low: I4, high: I4) -> I4 {
            self.max(low).min(high)
        }

        #[inline(always)]
        pub(crate) fn bitand(self, other: I4) -> I4 {
            I4(self.0 & other.0)
        }

        #[inline(always)]
        pub(crate) fn bitor(self, other: I4) -> I4 {
            I4(self.0 | other.0)
        }

        #[inline(always)]
        pub(crate) fn shl(self, bits: u32) -> I4 {
            I4(self.0 << i32x4::splat((bits & 31) as i32))
        }

        #[inline(always)]
        pub(crate) fn shr(self, bits: u32) -> I4 {
            I4(self.0 >> i32x4::splat((bits & 31) as i32))
        }

        #[inline(always)]
        pub(crate) fn where_equal(self, other: I4, then: I4, otherwise: I4) -> I4 {
            I4(self.0.simd_eq(other.0).select(then.0, otherwise.0))
        }

        #[inline(always)]
        pub(crate) fn where_less(self, other: I4, then: I4, otherwise: I4) -> I4 {
            I4(self.0.simd_lt(other.0).select(then.0, otherwise.0))
        }

        #[inline(always)]
        pub(crate) fn where_less_eq(self, other: I4, then: I4, otherwise: I4) -> I4 {
            I4(self.0.simd_le(other.0).select(then.0, otherwise.0))
        }

        /// Select `then` in lanes where `self != 0`, else `otherwise` (`F4`).
        #[inline(always)]
        pub(crate) fn select_f4(self, then: F4, otherwise: F4) -> F4 {
            F4(self.0.simd_ne(i32x4::splat(0)).select(then.0, otherwise.0))
        }

        /// Select `then` in lanes where `self != 0`, else `otherwise` (`I4`).
        #[inline(always)]
        pub(crate) fn select_i4(self, then: I4, otherwise: I4) -> I4 {
            I4(self.0.simd_ne(i32x4::splat(0)).select(then.0, otherwise.0))
        }

        /// Wrapping horizontal sum across all four integer lanes.
        #[inline(always)]
        pub(crate) fn sum(self) -> i32 {
            self.0.reduce_sum()
        }
    }
}

#[cfg(not(feature = "nightly-simd"))]
pub(crate) use plain::{F4, I4};
#[cfg(feature = "nightly-simd")]
pub(crate) use simd::{F4, I4};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes_do_what_one_value_does() {
        let a = F4::from_array([1.0, -2.5, f32::NAN, 4.0]);
        let b = F4::from_array([0.5, -2.5, 3.0, f32::NAN]);
        assert_eq!(a.sub(b).to_array()[..2], [0.5, 0.0]);
        assert_eq!(a.add(b).to_array()[..2], [1.5, -5.0]);
        assert_eq!(a.mul(b).to_array()[..2], [0.5, 6.25]);
        assert_eq!(
            a.mul_add_unfused(b, F4::splat(1.0)).to_array()[..2],
            [1.5, 7.25]
        );
        assert_eq!(a.abs().to_array()[..2], [1.0, 2.5]);
        // The lesser and greater, as `if a < b` and `if a > b` have them: the second where
        // either is not a number.
        let lesser = a.lesser(b).to_array();
        assert_eq!(lesser[..3], [0.5, -2.5, 3.0]);
        assert!(lesser[3].is_nan());
        let greater = a.greater(b).to_array();
        assert_eq!(greater[..3], [1.0, -2.5, 3.0]);
        assert!(greater[3].is_nan());
        assert_eq!(a.min(b).to_array(), [0.5, -2.5, 3.0, 4.0]);
        assert_eq!(a.max(b).to_array(), [1.0, -2.5, 3.0, 4.0]);
        assert_eq!(
            F4::from_array([-1.0, 0.5, 2.5, 1.0])
                .clamp(F4::splat(0.0), F4::splat(1.0))
                .to_array(),
            [0.0, 0.5, 1.0, 1.0]
        );
        assert_eq!(
            a.where_equal(b, I4::splat(7), I4::splat(1)).to_array(),
            [1, 7, 1, 1]
        );
        assert_eq!(
            b.where_less(a, I4::splat(7), I4::splat(1)).to_array(),
            [7, 1, 1, 1]
        );
        assert_eq!(F4::splat(2.0).to_array(), [2.0; 4]);

        let sum_vec = F4::from_array([1e7, 1.0, -1e7, 2.0]);
        assert_eq!(sum_vec.sum_ordered(), (((1e7f32 + 1.0) + -1e7) + 2.0));

        let floored = F4::from_array([1.75, -1.25, -0.0, f32::NAN])
            .floor()
            .to_array();
        assert_eq!(floored[0], 1.0);
        assert_eq!(floored[1], -2.0);
        assert_eq!(floored[2].to_bits(), (-0.0f32).to_bits());
        assert!(floored[3].is_nan());

        let ints = F4::from_array([15.9, -3.7, f32::INFINITY, f32::NAN])
            .to_i4()
            .to_array();
        assert_eq!(ints, [15, -3, i32::MIN, i32::MIN]);

        let x = I4::from_array([-10, 0, 7, 20]);
        let y = I4::from_array([3, 0, -2, 15]);
        assert_eq!(x.to_f4().to_array(), [-10.0, 0.0, 7.0, 20.0]);
        assert_eq!(x.add(y).to_array(), [-7, 0, 5, 35]);
        assert_eq!(x.sub(y).to_array(), [-13, 0, 9, 5]);
        assert_eq!(x.mul(y).to_array(), [-30, 0, -14, 300]);
        assert_eq!(x.abs().to_array(), [10, 0, 7, 20]);
        assert_eq!(x.min(y).to_array(), [-10, 0, -2, 15]);
        assert_eq!(x.max(y).to_array(), [3, 0, 7, 20]);
        assert_eq!(
            x.clamp(I4::splat(-5), I4::splat(10)).to_array(),
            [-5, 0, 7, 10]
        );
        assert_eq!(
            I4::from_array([0b1010, 0b1100, 0, -1])
                .bitand(I4::splat(0b0110))
                .to_array(),
            [0b0010, 0b0100, 0, 0b0110]
        );
        assert_eq!(
            I4::from_array([0b1010, 0b1100, 0, 1])
                .bitor(I4::splat(0b0101))
                .to_array(),
            [0b1111, 0b1101, 0b0101, 0b0101]
        );
        assert_eq!(x.shl(2).to_array(), [-40, 0, 28, 80]);
        assert_eq!(x.shr(1).to_array(), [-5, 0, 3, 10]);
        assert_eq!(
            x.where_equal(y, I4::splat(9), I4::splat(2)).to_array(),
            [2, 9, 2, 2]
        );
        assert_eq!(
            x.where_less(y, I4::splat(9), I4::splat(2)).to_array(),
            [9, 2, 2, 2]
        );
        assert_eq!(
            x.where_less_eq(y, I4::splat(9), I4::splat(2)).to_array(),
            [9, 9, 2, 2]
        );
        assert_eq!(
            I4::from_array([1, 0, -1, 0])
                .select_f4(F4::splat(5.0), F4::splat(2.0))
                .to_array(),
            [5.0, 2.0, 5.0, 2.0]
        );
        assert_eq!(
            I4::from_array([1, 0, -1, 0])
                .select_i4(I4::splat(5), I4::splat(2))
                .to_array(),
            [5, 2, 5, 2]
        );
        assert_eq!(x.sum(), 17);
    }
}
