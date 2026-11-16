//! F32 ↔ BF16 bit conversions.
//!
//! Widening is exact. Narrowing rounds to nearest, ties to even, by adding
//! `0x7fff + lsb` to the F32 bits and truncating. This is the rounding the
//! existing Objective-C bridges and PyTorch's CPU `bfloat16` cast use for
//! finite values. NaN inputs are not canonicalised: a NaN whose payload sits
//! only in the low 16 bits can round to infinity, exactly as those bridges do.

/// Widen BF16 bits to F32 losslessly.
#[inline]
pub fn to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

/// Narrow F32 to BF16 bits, round to nearest even.
#[inline]
pub fn from_f32(value: f32) -> u16 {
    let bits = value.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

/// Widen a slice of BF16 bits into `output` (lengths must match).
pub fn widen_into(bits: &[u16], output: &mut [f32]) {
    assert_eq!(bits.len(), output.len(), "BF16 widen length mismatch");
    for (out, &b) in output.iter_mut().zip(bits) {
        *out = to_f32(b);
    }
}

/// Narrow a slice of F32 into BF16 bits (lengths must match).
pub fn narrow_into(values: &[f32], output: &mut [u16]) {
    assert_eq!(values.len(), output.len(), "BF16 narrow length mismatch");
    for (out, &v) in output.iter_mut().zip(values) {
        *out = from_f32(v);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_and_ties() {
        for bits in [0u16, 0x3f80, 0xbf80, 0x7f7f, 0x0001, 0x8000] {
            assert_eq!(from_f32(to_f32(bits)), bits);
        }
        // 1 + 2^-8 is exactly halfway between 1.0 and 1 + 2^-7: ties to even.
        assert_eq!(from_f32(f32::from_bits(0x3f80_8000)), 0x3f80);
        assert_eq!(from_f32(f32::from_bits(0x3f81_8000)), 0x3f82);
        assert_eq!(from_f32(f32::from_bits(0x3f80_8001)), 0x3f81);
    }
}
