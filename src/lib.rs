//! Very fast, constant memory-footprint cardinality approximation, including intersection and union operation.
//! A straight port of [Hyperminhash](https://github.com/axiomhq/hyperminhash).
//!
//! As with other cardinality estimators, `Hyperminhash` has two advantages when counting very large
//! sets or streams of elements:
//! * It uses a single data structure that never grows while counting elements. The structure
//! currently consumes 32kb of memory, allocated on the stack.
//! * Because there are no indirections due to allocations, the amount of work done for counting
//! a marginal element stays constant.
//!
//! Given that, a `Vec` or `HashSet` is usually faster when counting small sets. When counting
//! streams of millions of elements, `Hyperminhash` is much faster and uses much less memory.
//!
//! ```rust
//! use hyperminhash::Sketch;
//!
//! // A `Sketch` can approximate the unique count of elements it has seen over it's lifetime.
//! let mut sk = Sketch::default();
//!
//! // After initialization, a `Sketch` will never allocate.
//!
//! // Elements added to Sketch need to implement `std::hash::Hash`
//! sk.add("foobar");
//! sk.add(1);
//! sk.add(2);
//! sk.add(vec![3, 4, 5]);
//! for i in 0..5000 {
//!     sk.add(i);
//! }
//! // There will be some error in the count
//! assert!(sk.cardinality() > 4_900.0 && sk.cardinality() < 5_100.0);
//!
//!
//! // Using `std::iter::FromIterator`
//! let sketch1 = (0..10_000).collect::<Sketch>();
//! let sketch2 = (5_000..15_000).collect::<Sketch>();
//! assert!(sketch1.cardinality() > 9_800.0 && sketch1.cardinality() < 10_200.0);
//! assert!(sketch2.cardinality() > 9_800.0 && sketch2.cardinality() < 10_200.0);
//!
//! // The intersection of two sketches yields the approximate number of unique
//! // elements that are in both sets.
//! let i = sketch1.intersection(&sketch2);
//! assert!(i > 4_800.0 && i < 5_200.0);
//!
//! // Merge sketch1 with sketch2
//! let mut sketch1 = sketch1;
//! sketch1.union(&sketch2);
//! assert!(sketch1.cardinality() > 14_800.0 && sketch1.cardinality() < 15_200.0);
//!
//!
//! // If the `serialize`-feature is used, Sketches can be serialized/deserialized
//! // from any Reader/Writer.
//! #[cfg(feature = "serialize")]
//! {
//!     let mut buffer = Vec::new();
//!     sketch1.save(&mut buffer).expect("Failed to write");
//!
//!     let sketch2 = Sketch::load(&buffer[..]).expect("Failed to read");
//!     assert_eq!(sketch1.cardinality(), sketch2.cardinality());
//! }
//! ```

use std::{
    borrow::Cow,
    hash::{self, Hash}, vec,
};

// This impl uses fixed 16-bit sized registers, where
// 6-bits are for the exponent and a 10-bit mantissa
const Q: u8 = 6;
const R: u8 = 10;

/// Records the approximate number of unique elements it has seen over it's lifetime.
#[derive(Clone, PartialEq, Eq, Hash)]
pub enum Sketch<const P: usize = 15> {
    /// Sparse representation - stores (index, value) pairs
    Sparse(Vec<(u16, u16)>),
    /// Dense representation - stores all registers
    Dense(Vec<u16>),
}

/// Type alias for the default precision (P=15, 32K registers, 64 KBytes in size)
pub type DefaultSketch = Sketch<15>;

impl<const P: usize> std::fmt::Debug for Sketch<P> {
    fn fmt(&self, fmt: &mut std::fmt::Formatter) -> std::fmt::Result {
        let variant = match self {
            Sketch::Sparse(_) => "Sparse",
            Sketch::Dense(_) => "Dense",
        };
        write!(fmt, "Sketch::{} {{ {} }}", variant, self.cardinality())
    }
}

impl<const P: usize> Default for Sketch<P> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T: hash::Hash> std::iter::FromIterator<T> for Sketch {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut sk = Self::default();
        iter.into_iter().for_each(|v| sk.insert(v));
        sk
    }
}

impl<const P: usize> Sketch<P> {
    const M: usize = 1 << P;

    // Compile-time checks for P bounds
    const _P_CHECK: () = {
        assert!(P >= 4, "P must be at least 4");
        assert!(P <= 16, "P must be at most 16 to fit index in u16");
    };

    pub fn new() -> Self {
        // Sketch::Dense(vec![0u16; Self::M])
        Sketch::Sparse(vec![])
    }

    /// Convert sparse representation to dense
    fn convert_to_dense(&mut self) {
        if let Sketch::Sparse(_) = self {
            *self = Sketch::Dense(self.as_dense_slice().into_owned());
        }
    }

    /// Get the registers as a slice (converting to dense if needed)
    fn as_dense_slice(&self) -> Cow<[u16]> {
        match self {
            Sketch::Dense(regs) => Cow::Borrowed(regs),
            Sketch::Sparse(sparse) => {
                let mut dense = vec![0u16; Self::M];
                for &(idx, val) in sparse.iter() {
                    dense[idx as usize] = val;
                }
                Cow::Owned(dense)
            }
        }
    }

    #[inline]
    fn lz(reg: u16) -> u8 {
        (reg >> (16 - Q)) as u8
    }

    /// Add an element to this set, using the element's Hash-implementation and a algorithm
    /// that is guaranteed to be stable across in each major version.
    pub fn insert(&mut self, v: impl hash::Hash) {
        let mut hasher = xxhash_rust::xxh3::Xxh3Default::new();
        v.hash(&mut hasher);
        self.insert_hash128(hasher.digest128());
    }

    /// Inserts an existing 64-bit hash into the sketch.
    ///
    /// This is a low-level method and should be used with extra caution.
    /// It's similar to `insert_hash128`, but this method will extend the 64-bit
    /// hash into a 128-bit hash via bit-mixing before calling `insert_hash128`.
    #[inline]
    pub fn insert_hash64(&mut self, h: u64) {
        // to produce the other 64 bits we bit-mix the original hash
        // using the murmur3 finalization function
        let mut k = h;
        k ^= k >> 33;
        k = k.wrapping_mul(0xff51afd7ed558ccd);
        k ^= k >> 33;
        k = k.wrapping_mul(0xc4ceb9fe1a85ec53);
        k ^= k >> 33;
        let h = (h as u128) << 64 | (k as u128);
        self.insert_hash128(h);
    }

    /// Inserts an existing 128-bit hash into the sketch.
    ///
    /// This is a low-level method and should be used with caution. Prefer `insert` whenever possible.
    pub fn insert_hash128(&mut self, h: u128) {
        // let h0 = h as u64;
        // let h1 = (h >> 64) as u64;
        // let reg_idx = (h0 >> (64 - P)) as usize;
        // let lz = h1.leading_zeros() as u16 + 1;
        // let sig = (h0 << (64 - R) >> (64 - R)) as u16;
        // let reg = (lz << R) | sig;
        // self.insert_internal(reg_idx, reg);

        let MAX: u32 = 64 - P as u32;
        let MAXX: u64 = u64::max_value() >> MAX;

        let x: u64 = h as u64;
        let y: u64 = (h >> 64) as u64;
        //let (x, y) = h;
        let k = x >> MAX;
        let lz = ((x << P) ^ MAXX).leading_zeros() as u8 + 1;
        let sig = (y << (64 - R) >> (64 - R)) as u16;
        self.insert_internal(k as usize, ((lz as u16) << R) | sig);
    }

    fn insert_internal(&mut self, idx: usize, reg: u16) {
        match self {
            Sketch::Sparse(sparse) => {
                // Check if we should switch to dense (e.g., when sparse gets too large)
                // Using 1/4 of dense size as threshold
                if sparse.len() >= Self::M / 4 {
                    self.convert_to_dense();
                    if let Sketch::Dense(regs) = self {
                        if regs[idx] < reg {
                            regs[idx] = reg;
                        }
                    }
                } else if reg != 0 {
                    let idx = idx as u16;
                    // Update or insert in sparse representation
                    if let Some(entry) = sparse.iter_mut().find(|(i, _)| *i == idx) {
                        if entry.1 < reg {
                            entry.1 = reg;
                        }
                    } else {
                        sparse.push((idx, reg));
                    }
                }
            }
            Sketch::Dense(regs) => {
                if regs[idx] < reg {
                    regs[idx] = reg;
                }
            }
        }
    }

    fn sum_and_zeros(&self) -> (f64, f64) {
        let mut sum = 0.0;
        let mut zeroes = 0;

        match self {
            Sketch::Sparse(sparse) => {
                // For sparse representation, all non-present registers are zero
                // Zero registers contribute 1.0 to the sum (since 2^0 = 1)
                zeroes = Self::M - sparse.len();
                sum = zeroes as f64;
                
                for &(_, reg) in sparse.iter() {
                    let lz = Self::lz(reg);
                    zeroes += (lz == 0) as usize;
                    sum += 1.0 / 2f64.powi(lz as i32);
                }
            }
            Sketch::Dense(regs) => {
                for reg in regs.iter() {
                    let lz = Self::lz(*reg);
                    zeroes += (lz == 0) as usize;
                    sum += 1.0 / 2f64.powi(lz as i32);
                }
            }
        }
        (sum, zeroes as f64)
    }

    /// The approximate number of unique elements in the set.
    pub fn cardinality(&self) -> f64 {
        let (sum, ez) = self.sum_and_zeros();
        let m = Self::M as f64;
        alpha(Self::M) * m * (m - ez) / (sum + beta_horner(ez, P))
    }

    /// Merge two sets, resulting in this set becoming the union-set.
    pub fn union<'a>(&'a mut self, other: &Self) -> &'a Self {
        // Convert sparse to dense if needed
        if matches!((&*self, other), (Sketch::Sparse(_), Sketch::Dense(_))) {
            self.convert_to_dense();
        }

        match (&mut *self, other) {
            (Sketch::Dense(regs), Sketch::Dense(other_regs)) => {
                for (r, rr) in regs.iter_mut().zip(other_regs.iter()) {
                    if *r < *rr {
                        *r = *rr;
                    }
                }
            }
            (Sketch::Dense(regs), Sketch::Sparse(other_sparse)) => {
                for &(idx, val) in other_sparse.iter() {
                    if regs[idx as usize] < val {
                        regs[idx as usize] = val;
                    }
                }
            }
            (Sketch::Sparse(_), Sketch::Sparse(other)) => {
                for &(idx, reg) in other {
                    self.insert_internal(idx as usize, reg);
                }
            }
            (Sketch::Sparse(_), Sketch::Dense(_)) => {
                unreachable!("Should have been converted to dense")
            }
        }
        self
    }

    // https://github.com/yunwilliamyu/hyperminhash/blob/3a91004f76a9d5f69624e2926f41a82d8b0c2015/hyperminhash.py#L365
    fn approximate_expected_collisions(n: f64, m: f64) -> f64 {
        let (n, m) = (n.max(m), n.min(m));
        if n > 2f64.powf(2f64.powi(Q as i32) + R as f64) {
            std::f64::INFINITY
        } else if n > 2f64.powi(P as i32 + 5) {
            const C: f64 = 0.169919487159739093975315012348630288992889;
            let ratio = n / m;
            let d = (4.0 * ratio) / (1.0 + ratio).powi(2);
            C * 2f64.powi(P as i32 - R as i32) * d
        } else {
            Self::expected_collisions_hll_divided(n, m)
        }
    }

    // https://github.com/yunwilliamyu/hyperminhash/blob/3a91004f76a9d5f69624e2926f41a82d8b0c2015/hyperminhash.py#L340
    fn expected_collisions_hll_divided(n: f64, m: f64) -> f64 {
        const TQ: i32 = 1 << Q;
        let mut x = 0.0;
        let mut b1;
        let mut b2;
        for i in 1..=TQ {
            if i != TQ {
                b1 = 2f64.powi(-i - P as i32);
                b2 = 2f64.powi(-i + 1 - P as i32);
            } else {
                b1 = 0.0;
                b2 = 2f64.powi(-i + 1 - P as i32);
            }
            let prx = (1.0 - b1).powf(n) - (1.0 - b2).powf(n);
            let pry = (1.0 - b1).powf(m) - (1.0 - b2).powf(m);
            x += prx * pry;
        }
        x * Self::M as f64 / 2f64.powi(R as i32)
    }

    #[allow(dead_code)]
    fn expected_collisions(n: f64, m: f64) -> f64 {
        const TQ: u32 = 1 << Q;
        const TR: u32 = 1 << R;
        let mut x = 0.0;
        let mut b1: f64;
        let mut b2: f64;
        for i in 1..=TQ {
            for j in 1..=TR {
                let j = j as f64;
                if i != TQ {
                    let den = 2f64.powi(P as i32 + R as i32 + i as i32);
                    b1 = (TR as f64 + j) / den;
                    b2 = (TR as f64 + j + 1.0) / den;
                } else {
                    let den = 2f64.powi(P as i32 + R as i32 + i as i32 - 1);
                    b1 = j / den;
                    b2 = (j + 1.0) / den;
                }
                let prx = (1.0 - b1).powf(n) - (1.0 - b2).powf(n);
                let pry = (1.0 - b1).powf(m) - (1.0 - b2).powf(m);
                x += prx * pry;
            }
        }
        x * Self::M as f64
    }

    /// The Jaccard Index similarity estimation
    pub fn similarity(&self, other: &Self) -> f64 {
        let self_regs = self.as_dense_slice();
        let other_regs = other.as_dense_slice();

        let cc = self_regs
            .iter()
            .zip(other_regs.iter())
            .filter(|(r, rr)| **r != 0 && r == rr)
            .count();
        let cn = self_regs
            .iter()
            .zip(other_regs.iter())
            .filter(|(r, rr)| **r != 0 || **rr != 0)
            .count();
        if cc == 0 {
            return 0.0;
        }

        let n = self.cardinality();
        let m = other.cardinality();
        let ec = Self::approximate_expected_collisions(n, m);
        if (cc as f64) < ec {
            return 0.0;
        }
        (cc as f64 - ec) / cn as f64
    }

    pub fn similarity2(&self, other: &Self) -> f64 {
        // setsketch_estimator::jaccard(self, other).unwrap_or_else(|| {
        // If the estimator fails, we fall back to the original similarity calculation
        let a = self.cardinality();
        let b = other.cardinality();
        // dbg!(a, b);
        if a.max(b) / a.min(b) >= 100.0 {
            // If the size discrepancy is too high, we fallback to inclusion exclusion principle
            let mut self_clone = self.clone();
            let union_cardinality = self_clone.union(other).cardinality();
            return (a + b - union_cardinality) / union_cardinality;
        }
        self.similarity(other)
        // })
    }

    /// The approximate number of elements in both sets
    pub fn intersection(&self, other: &Self) -> f64 {
        // let sim = self.similarity(other);
        // dbg!(sim);
        let sim = self.similarity2(other);
        // dbg!(sim);
        let mut self_clone = self.clone();
        sim * (self_clone.union(other).cardinality() + 0.5)
    }
}

mod setsketch_estimator {
    use super::*;

    /// Computes the estimated Jaccard similarity of two sets using the HyperLogLog algorithm.
    pub fn jaccard<const P: usize>(set1: &Sketch<P>, set2: &Sketch<P>) -> Option<f64> {
        let card_1 = set1.cardinality();
        let card_2 = set2.cardinality();
        /*
        uint64_t numRegisters1Less2 = 0;
        uint64_t numRegisters1Greater2 = 0;
        uint64_t numRegistersBothMin = 0;
        uint64_t numRegistersBothMax = 0;
        auto it1 = state1.begin();
        auto it2 = state2.begin();
        for(uint32_t idx = 0; idx < numRegisters; ++idx) {
            auto val1 = *it1;
            auto val2 = *it2;
            ++it1;
            ++it2;
            assert(val1 <= q + 1);
            assert(val2 <= q + 1);

            if (val1 < val2) {
                numRegisters1Less2 += 1;
            } else if (val1 > val2) {
                numRegisters1Greater2 += 1;
            } else if (val1 == 0) {
                numRegistersBothMin += 1;
            } else if (val1 == q + 1) {
                numRegistersBothMax += 1;
            }
        }
         */
        let set1_dense = set1.as_dense_slice();
        let set2_dense = set2.as_dense_slice();
        let set1_regs = normalize_registers(&set1_dense);
        let set2_regs = normalize_registers(&set2_dense);
        let mut num_registers_1_less_2 = 0;
        let mut num_registers_1_greater_2 = 0;
        let mut num_registers_both_min = 0;
        let mut num_registers_both_max = 0;
        let bucketsize = 6; // 6 bits for the bucket index
        let subbucketsize = 10; // 10 bits for the subbucket index
        let effective_q = ((1u64 << bucketsize) - 1) * (1u64 << subbucketsize);

        for (r1, r2) in set1_regs.iter().zip(set2_regs.iter()) {
            if *r1 < *r2 {
                num_registers_1_less_2 += 1;
            } else if *r1 > *r2 {
                num_registers_1_greater_2 += 1;
            } else if *r1 == 0 {
                num_registers_both_min += 1;
            } else if *r1 == effective_q + 1 {
                num_registers_both_max += 1;
            }
        }

        if num_registers_both_min != 0 || num_registers_both_max != 0 {
            return None;
        }

        //         const uint64_t numEqualNotBothZero = numRegisters - numRegisters1Less2NotBothZero - numRegisters1Greater2NotBothZero - numBothZero;
        let num_registers_both_zero = num_registers_both_min + num_registers_both_max;

        /*

        const uint64_t numEqual = numRegisters - numRegisters1Less2 - numRegisters1Greater2;

        if (card1 == 0. && card2 == 0.) return JointEstimationResult::createEmpty();

        const double z = (1. - baseInverse) / (card1 + card2);

        const double domainMin = 0;
        const double domainMax = (card1 >= card2) ? card2/card1 : card1/card2;
         */

        let num_equal = Sketch::<P>::M as u64
            - num_registers_1_less_2 as u64
            - num_registers_1_greater_2 as u64;

        if card_1 == 0.0 && card_2 == 0.0 {
            return None; // JointEstimationResult::createEmpty();
        }

        // std::pow(2., 1./(UINT64_C(1) << subbucketsize))
        let subbucketsize = 10;
        let base = 2.0f64.powf(1.0 / (1 << subbucketsize) as f64);
        let base_inverse = 1.0 / base;
        let logbase = base.ln();
        let logbase_inverse = 1.0 / logbase;

        let z = (1.0 - base_inverse) / (card_1 + card_2);
        let domain_min = 0.0;
        let domain_max = if card_1 >= card_2 {
            card_2 / card_1
        } else {
            card_1 / card_2
        };

        /*

        std::pair<double, double> r = boost::math::tools::brent_find_minima(
            [&](double j) {

                double log1px1 = (numEqual > 0 || numRegisters1Greater2 > 0) ? logBaseInverse * std::log1p((card2 * j - card1) * z) : 0.;
                double log1px2 = (numEqual > 0 || numRegisters1Less2 > 0) ? logBaseInverse * std::log1p((card1 * j - card2) * z) : 0.;

                double ret = 0;
                if (numEqual > 0) ret += numEqual * std::log1p(log1px1 + log1px2);
                if (numRegisters1Greater2 > 0) ret += numRegisters1Greater2 * std::log(-log1px1);
                if (numRegisters1Less2 > 0) ret += numRegisters1Less2 * std::log(-log1px2);

                if(std::isnan(ret)) { // can happen due to numerical inaccuracies at the domain boundary,
                                      // set to infinity to ensure that minimization can proceed in this case
                    return std::numeric_limits<double>::infinity();
                }
                return -ret;
            },
            domainMin,
            domainMax,
            std::numeric_limits<double>::digits); // use large enough value to get best possible result,
                                                  // see boost documentation of brent_find_minima
        double estimatedJaccard = r.first;
         */
        let f = |j: f64| {
            let log1px1 = if num_equal > 0 || num_registers_1_greater_2 > 0 {
                logbase_inverse * ((card_2 * j - card_1) * z).ln_1p()
            } else {
                0.0
            };
            let log1px2 = if num_equal > 0 || num_registers_1_less_2 > 0 {
                logbase_inverse * ((card_1 * j - card_2) * z).ln_1p()
            } else {
                0.0
            };

            let mut ret = 0.0;
            if num_equal > 0 {
                ret += num_equal as f64 * (log1px1 + log1px2).ln_1p();
            }
            if num_registers_1_greater_2 > 0 {
                ret += num_registers_1_greater_2 as f64 * (-log1px1).ln();
            }
            if num_registers_1_less_2 > 0 {
                ret += num_registers_1_less_2 as f64 * (-log1px2).ln();
            }

            if ret.is_nan() {
                // can happen due to numerical inaccuracies at the domain boundary,
                // set to infinity to ensure that minimization can proceed in this case
                return std::f64::INFINITY;
            }
            -ret
        };

        // Use argmin's BrentOpt for minimization (similar to boost::brent_find_minima)
        use argmin::core::{CostFunction, Error, Executor};
        use argmin::solver::brent::BrentOpt;

        struct JaccardCostFunction<F> {
            f: F,
        }

        impl<F> CostFunction for JaccardCostFunction<F>
        where
            F: Fn(f64) -> f64,
        {
            type Param = f64;
            type Output = f64;

            fn cost(&self, j: &Self::Param) -> Result<Self::Output, Error> {
                Ok((self.f)(*j))
            }
        }

        let problem = JaccardCostFunction { f };
        // BrentOpt with high precision tolerance, similar to C++ std::numeric_limits<double>::digits
        let solver =
            BrentOpt::new(domain_min, domain_max).set_tolerance(f64::EPSILON.sqrt(), 1e-15);

        let result = Executor::new(problem, solver)
            .configure(|state: argmin::core::IterState<f64, (), (), (), (), f64>| {
                state.max_iters(100000)
            })
            .run()
            .unwrap();

        Some(result.state.best_param.unwrap())
    }

    fn normalize_registers(registers: &[u16]) -> Vec<u64> {
        let bucketsize = 6;
        let subbucketsize = 10;
        let subbucketmask = (1 << subbucketsize) - 1;
        let mut normalized = Vec::with_capacity(registers.len());
        for &reg in registers {
            // C++
            /*             uint64_t rHLL = s >> subbucketsize;
            if (rHLL == 0) {
                result.push_back(0);
            } else {
                assert(s >= subbucketmask +1 );
                result.push_back(std::min(s - subbucketmask, effectiveQ + 1));
            }
             */
            let reg = u64::from(reg);
            let r_hll = reg >> subbucketsize;
            if r_hll == 0 {
                normalized.push(0);
            } else {
                // effectiveQ(((UINT64_C(1) << bucketsize) - 1) * (UINT64_C(1) << subbucketsize)),
                let effective_q = ((1u64 << bucketsize) - 1) * (1u64 << subbucketsize);
                let value = std::cmp::min(reg - subbucketmask, effective_q + 1);
                normalized.push(value);
            }
        }
        normalized
    }
}

// These sections are originally from
// https://github.com/cloudflare/cardinality-estimator and
// https://github.com/axiomhq/hyperloglog/blob/main/beta.go

/// Parameter for bias correction
#[inline]
fn alpha(m: usize) -> f64 {
    match m {
        16 => 0.673,
        32 => 0.697,
        64 => 0.709,
        _ => 0.7213 / (1.0 + 1.079 / (m as f64)),
    }
}

/// Computes LogLog-Beta estimate bias correction using Horner's method.
///
/// Paper: https://arxiv.org/pdf/1612.02284.pdf
/// Wikipedia: https://en.wikipedia.org/wiki/Horner%27s_method
#[inline]
fn beta_horner(z: f64, precision: usize) -> f64 {
    let beta = BETA[precision - 4];
    let zl = (z + 1.0).ln();
    let mut res = 0.0;
    for i in (1..8).rev() {
        res = res * zl + beta[i];
    }
    res * zl + beta[0] * z
}

/// LogLog-Beta polynomial coefficients for precision in [4..=16] range.
const BETA: [[f64; 8]; 13] = [
    // p = 4
    [
        -0.582581413904517,
        -1.93530035756005,
        11.079323758035073,
        -22.131357446444323,
        22.505391846630037,
        -12.000723834917984,
        3.220579408194167,
        -0.342225302271235,
    ],
    // p = 5
    [
        -0.7518999460733967,
        -0.959003007774876,
        5.59973713221416,
        -8.209763699976552,
        6.509125489447204,
        -2.683029373432373,
        0.5612891113138221,
        -0.0463331622196545,
    ],
    // p = 6
    [
        29.825790096961963,
        -31.328708333772592,
        -10.594252303658228,
        -11.572012568909962,
        3.818875437390749,
        -2.416013032853081,
        0.4542208940970826,
        -0.0575155452020420,
    ],
    // p = 7
    [
        2.810292129082006,
        -3.9780498518175995,
        1.3162680041351582,
        -3.92524863358059,
        2.008083575394647,
        -0.7527151937556955,
        0.1265569894242751,
        -0.0109946438726240,
    ],
    // p = 8
    [
        1.0063354488755052,
        -2.005806664051124,
        1.6436974936651412,
        -2.7056080994056617,
        1.392099802442226,
        -0.4647037427218319,
        0.07384282377269775,
        -0.00578554885254223,
    ],
    // p = 9
    [
        -0.09415657458167959,
        -0.7813097592455053,
        1.7151494675071246,
        -1.7371125040651634,
        0.8644150848904892,
        -0.23819027465047218,
        0.03343448400269076,
        -0.00207858528178157,
    ],
    // p = 10
    [
        -0.25935400670790054,
        -0.5259830199980581,
        1.4893303492587684,
        -1.2964271408499357,
        0.6228475621722162,
        -0.1567232677025104,
        0.02054415903878563,
        -0.00112488483925502,
    ],
    // p = 11
    [
        -4.32325553856025e-01,
        -1.08450736399632e-01,
        6.09156550741120e-01,
        -1.65687801845180e-02,
        -7.95829341087617e-02,
        4.71830602102918e-02,
        -7.81372902346934e03,
        5.84268708489995e-04,
    ],
    // p = 12
    [
        -3.84979202588598e-01,
        1.83162233114364e-01,
        1.30396688841854e-01,
        7.04838927629266e-02,
        -8.95893971464453e-03,
        1.13010036741605e-02,
        -1.94285569591290e-03,
        2.25435774024964e-04,
    ],
    // p = 13
    [
        -0.41655270946462997,
        -0.22146677040685156,
        0.38862131236999947,
        0.4534097974606237,
        -0.36264738324476375,
        0.12304650053558529,
        -0.0170154038455551,
        0.00102750367080838,
    ],
    // p = 14
    [
        -3.71009760230692e-01,
        9.78811941207509e-03,
        1.85796293324165e-01,
        2.03015527328432e-01,
        -1.16710521803686e-01,
        4.31106699492820e-02,
        -5.99583540511831e-03,
        4.49704299509437e-04,
    ],
    // p = 15
    [
        -0.38215145543875273,
        -0.8906940053609084,
        0.3760233577467887,
        0.9933597744068238,
        -0.6557744163831896,
        0.1833234212970361,
        -0.02241529633062872,
        0.00121399789330194,
    ],
    // p = 16
    [
        -0.3733187664375306,
        -1.41704077448123,
        0.40729184796612533,
        1.5615203390658416,
        -0.9924223353428613,
        0.2606468139948309,
        -0.03053811369682807,
        0.00155770210179105,
    ],
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_p_values() {
        // These should compile fine
        let _s4: Sketch<4> = Sketch::default();
        let _s8: Sketch<8> = Sketch::default();
        let _s12: Sketch<12> = Sketch::default();
        let _s15: Sketch<15> = Sketch::default();
        let _s16: Sketch<16> = Sketch::default();
    }

    // Uncomment these to test that invalid P values fail at compile time:
    // #[test]
    // fn test_invalid_p_too_small() {
    //     let _s: Sketch<3> = Sketch::default(); // Should fail: P must be at least 4
    // }
    //
    // #[test]
    // fn test_invalid_p_too_large() {
    //     let _s: Sketch<17> = Sketch::default(); // Should fail: P must be at most 16
    // }

    #[test]
    fn cardinality() {
        let mut sk: Sketch = (0..1_000).collect();
        dbg!(sk.cardinality());
    }

    #[test]
    fn approx_count() {
        let sk1: Sketch = (0..50_000).collect();
        let exp1: f64 = 50_000.0;
        let sk2: Sketch = (5_000..75_000).collect();
        let exp2: f64 = 70_000.0;
        // expected jaccard index is 45000 / 75000 = 0.6
        dbg!(sk1.similarity(&sk2));
        dbg!(sk1.cardinality());
        dbg!(sk2.cardinality());
        assert!((sk1.cardinality() - exp1).abs() / exp1 < 0.01);
        assert!((sk2.cardinality() - exp2).abs() / exp2 < 0.01);
        let exp_is = 45_000.0;
        assert!((dbg!(sk1.intersection(&sk2)) - exp_is).abs() / exp_is < 0.01);
    }

    #[test]
    fn test_similarity_partially_overlapping() {
        let vamax = 300_000;
        let va = (0..vamax).collect();
        let overlap = 0.01;
        let size_ratio = 0.6;
        let vbmin = vamax - ((vamax as f64 * overlap) as u32);
        let vbmax = vbmin + ((vamax as f64 * size_ratio) as u32);
        let vb = (vbmin..vbmax).collect();
        let inter = vamax - vbmin;
        let jexact = inter as f64 / vbmax as f64;
        let sketch1: Sketch = va;
        let sketch2: Sketch = vb;
        let actual_similarity = sketch1.similarity(&sketch2);
        let sigma = (actual_similarity - jexact).abs() / jexact;
        println!(
            " jaccard estimate1 : {:.5e}  exact value : {:.5e} , error : {:.5e}",
            actual_similarity, jexact, sigma
        );

        let actual_similarity = sketch1.similarity2(&sketch2);
        let sigma = (actual_similarity - jexact).abs() / jexact;
        println!(
            " jaccard estimate2 : {:.5e}  exact value : {:.5e} , error : {:.5e}",
            actual_similarity, jexact, sigma
        );
        assert!((actual_similarity - jexact).abs() / jexact < 0.1);
    }
}
