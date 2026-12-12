//! F32 ↔ IEEE binary16 bit conversions.
//!
//! Widening is exact. Narrowing rounds to nearest, ties to even, with
//! gradual underflow to subnormals and overflow to infinity; NaN stays NaN
//! (quiet, sign kept). This is the rounding MPSGraph's `castTensor` to
//! `Float16` applies, which `tests::matches_the_graph_cast` checks bit for
//! bit, so weights narrowed here once feed a graph exactly the values an
//! in-graph cast would have produced on every run.

/// Widen binary16 bits to F32 losslessly.
pub fn to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = u32::from(bits >> 10) & 0x1f;
    let mant = u32::from(bits & 0x3ff);
    let out = match (exp, mant) {
        (0, 0) => sign,
        (0, m) => {
            // Subnormal: normalise.
            let shift = m.leading_zeros() - 21;
            let m = (m << shift) & 0x3ff;
            sign | ((113 - shift) << 23) | (m << 13)
        }
        (0x1f, 0) => sign | 0x7f80_0000,
        (0x1f, m) => sign | 0x7fc0_0000 | (m << 13),
        (e, m) => sign | ((e + 112) << 23) | (m << 13),
    };
    f32::from_bits(out)
}

/// Narrow F32 to binary16 bits, round to nearest even.
pub fn from_f32(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7f_ffff;
    if exp == 0xff {
        return sign
            | if mant == 0 {
                0x7c00
            } else {
                0x7e00 | (mant >> 13) as u16
            };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        // Subnormal: shift the significand (with its hidden bit) into place.
        let m = mant | 0x80_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        let rest = m & ((1 << shift) - 1);
        let mid = 1 << (shift - 1);
        let up = rest > mid || (rest == mid && half & 1 == 1);
        return sign | (half + u32::from(up)) as u16;
    }
    let half = ((e as u32) << 10) | (mant >> 13);
    let rest = mant & 0x1fff;
    let up = rest > 0x1000 || (rest == 0x1000 && half & 1 == 1);
    // A carry out of the significand bumps the exponent, up to infinity.
    sign | (half + u32::from(up)) as u16
}

/// Narrow a slice of F32 into binary16 bits (lengths must match).
pub fn narrow_into(values: &[f32], output: &mut [u16]) {
    assert_eq!(values.len(), output.len(), "F16 narrow length mismatch");
    for (out, &v) in output.iter_mut().zip(values) {
        *out = from_f32(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_ties_and_edges() {
        for bits in 0..=u16::MAX {
            let exp = (bits >> 10) & 0x1f;
            if exp == 0x1f && bits & 0x3ff != 0 {
                assert!(to_f32(bits).is_nan());
                continue;
            }
            assert_eq!(from_f32(to_f32(bits)), bits, "{bits:#06x}");
        }
        // 1 + 2^-11 is halfway between 1.0 and the next half: ties to even.
        assert_eq!(from_f32(f32::from_bits(0x3f80_1000)), 0x3c00);
        assert_eq!(from_f32(f32::from_bits(0x3f80_3000)), 0x3c02);
        assert_eq!(from_f32(f32::from_bits(0x3f80_1001)), 0x3c01);
        assert_eq!(
            from_f32(65520.0),
            0x7c00,
            "rounds past the largest half to infinity"
        );
        assert_eq!(from_f32(65519.0), 0x7bff);
        assert_eq!(from_f32(f32::MAX), 0x7c00);
        assert_eq!(from_f32(-0.0), 0x8000);
        assert_eq!(
            from_f32(2f32.powi(-25)),
            0,
            "exactly half the smallest subnormal ties to zero"
        );
        assert_eq!(from_f32(2f32.powi(-25) * 1.5), 1);
        assert!(to_f32(from_f32(f32::NAN)).is_nan());
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn matches_the_graph_cast() {
        use crate::resident;
        // Every rounding case: all float16 values, the midpoints between
        // neighbours and points just either side of them, and a wide sweep.
        let mut values: Vec<f32> = Vec::new();
        for bits in 0..0x7c00u16 {
            for sign in [0, 0x8000] {
                let a = to_f32(bits | sign);
                let b = to_f32((bits + 1) | sign);
                let mid = (a as f64 + b as f64) / 2.0;
                let m = mid as f32;
                values.extend([
                    a,
                    m,
                    f32::from_bits(m.to_bits() + 1),
                    f32::from_bits(m.to_bits().saturating_sub(1)),
                ]);
            }
        }
        for i in 0..200_000u32 {
            values.push(f32::from_bits(i.wrapping_mul(2_654_435_761)));
        }
        values.retain(|v| !v.is_nan());
        let shape = [values.len()];
        let mut out = vec![0u16; values.len()];
        let mut run = || -> crate::Result<()> {
            // The cast's own result, read back as raw half bits: casting back
            // to float32 in the graph lets MPSGraph fold the pair away.
            let graph = crate::CachedGraph::build(|g| {
                let x = resident::build::placeholder(g, &shape);
                // SAFETY: a cast of a tensor of this graph.
                let y = unsafe {
                    g.castTensor_toType_name(
                        &x,
                        objc2_metal_performance_shaders::MPSDataType::Float16,
                        None,
                    )
                };
                Ok((vec![x], vec![y]))
            })?;
            let x = resident::feed(&values, &shape)?;
            let r = resident::run_targets(&graph, &[&x], &[0])?;
            // SAFETY: `out` holds exactly the half tensor's contiguous bytes.
            unsafe {
                assert_eq!(
                    r[0].dataType(),
                    objc2_metal_performance_shaders::MPSDataType::Float16
                );
                r[0].mpsndarray().readBytes_strideBytes(
                    std::ptr::NonNull::new_unchecked(out.as_mut_ptr().cast()),
                    std::ptr::null_mut(),
                );
            }
            Ok(())
        };
        if let Err(e) = run() {
            eprintln!("no Metal device ({e}); skipped");
            return;
        }
        let mut wrong = 0;
        for (&v, &o) in values.iter().zip(&out) {
            if from_f32(v) != o {
                if wrong < 8 {
                    eprintln!(
                        "{v:e} ({:#010x}): ours {:#06x}, graph {o:#06x}",
                        v.to_bits(),
                        from_f32(v)
                    );
                }
                wrong += 1;
            }
        }
        assert_eq!(wrong, 0, "{wrong} of {} values differ", values.len());
    }
}
