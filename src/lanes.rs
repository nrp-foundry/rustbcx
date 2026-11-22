//! Four floats, or four ints, worked on together: what the hottest loops of the encoders are
//! written with, so that the same arithmetic is done on four pixels at a time. (The crate's
//! own.)
//!
//! Each lane is given exactly the operations the plain loop gave one pixel, in the same
//! order, so the results are the same bits. As plain arrays here, the compiler turns the
//! loops over them into SIMD instructions by itself. With the `nightly-simd` feature they are
//! `std::simd` vectors, which says so outright and needs a nightly compiler.

// (Each operation stands for one of ISPC's vector instructions, and is inlined into the kernels
// that use it, as ISPC's would be; without `always` some are not.)
#![allow(clippy::inline_always)]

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
            F4(std::array::from_fn(|i| self.0[i] - other.0[i]))
        }

        #[inline(always)]
        pub(crate) fn add(self, other: F4) -> F4 {
            F4(std::array::from_fn(|i| self.0[i] + other.0[i]))
        }

        #[inline(always)]
        pub(crate) fn mul(self, other: F4) -> F4 {
            F4(std::array::from_fn(|i| self.0[i] * other.0[i]))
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
            F4(std::array::from_fn(|i| {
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
            F4(std::array::from_fn(|i| {
                if self.0[i] > other.0[i] {
                    self.0[i]
                } else {
                    other.0[i]
                }
            }))
        }

        /// In each lane `then` where `self` equals `other`, else `otherwise`.
        #[inline(always)]
        pub(crate) fn where_equal(self, other: F4, then: I4, otherwise: I4) -> I4 {
            I4(std::array::from_fn(|i| {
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
            I4(std::array::from_fn(|i| {
                if self.0[i] < other.0[i] {
                    then.0[i]
                } else {
                    otherwise.0[i]
                }
            }))
        }
    }

    impl I4 {
        #[inline(always)]
        pub(crate) fn splat(value: i32) -> I4 {
            I4([value; 4])
        }

        #[inline(always)]
        pub(crate) fn to_array(self) -> [i32; 4] {
            self.0
        }
    }
}

#[cfg(feature = "nightly-simd")]
mod simd {
    use std::simd::cmp::{SimdPartialEq, SimdPartialOrd};
    use std::simd::num::{SimdFloat, SimdInt};
    use std::simd::{Select, f32x4, i32x4};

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
    }

    impl I4 {
        #[inline(always)]
        pub(crate) fn splat(value: i32) -> I4 {
            I4(i32x4::splat(value))
        }

        #[inline(always)]
        pub(crate) fn to_array(self) -> [i32; 4] {
            self.0.to_array()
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
        // The lesser and greater, as `if a < b` and `if a > b` have them: the second where
        // either is not a number.
        let lesser = a.lesser(b).to_array();
        assert_eq!(lesser[..3], [0.5, -2.5, 3.0]);
        assert!(lesser[3].is_nan());
        let greater = a.greater(b).to_array();
        assert_eq!(greater[..3], [1.0, -2.5, 3.0]);
        assert!(greater[3].is_nan());
        assert_eq!(
            a.where_equal(b, I4::splat(7), I4::splat(1)).to_array(),
            [1, 7, 1, 1]
        );
        assert_eq!(
            b.where_less(a, I4::splat(7), I4::splat(1)).to_array(),
            [7, 1, 1, 1]
        );
        assert_eq!(F4::splat(2.0).to_array(), [2.0; 4]);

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
    }
}
