//! Peak envelope for the desktop timeline, using interleaved float32 PCM.

/// Caller supplies frames * channels readable samples and bins writable floats,
/// in separate contiguous buffers. Match NumPy reduceat at sub-frame zoom.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sona_peaks(
    data: *const f32,
    frames: usize,
    channels: usize,
    out: *mut f32,
    bins: usize,
) {
    if frames == 0 || channels == 0 || bins == 0 {
        return;
    }
    let input = unsafe { core::slice::from_raw_parts(data, frames * channels) };
    let output = unsafe { core::slice::from_raw_parts_mut(out, bins) };
    for (i, dest) in output.iter_mut().enumerate() {
        let first = i * frames / bins;
        let last = ((i + 1) * frames / bins).max(first + 1);
        let mut peak = 0_u32;
        // For non-negative finite floats, bit order equals magnitude order.
        let Some(chunk) = input.get(first * channels..last * channels) else {
            return;
        };
        for value in chunk {
            peak = peak.max(value.to_bits() & 0x7fff_ffff);
        }
        *dest = f32::from_bits(peak);
    }
}
