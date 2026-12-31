// An unequal rounded pair fixes an ordering. Ties leave the corresponding
// bit unconstrained. Two rolling bit strings compare neighbours at lags 1 and 2.
//
// Additional conservative filter for short, low-information windows.
// In tick units the two rounding errors differ by at most one. For any
// z_high > z_low this bounds b*(z_high - z_low) from both sides, except
// for the open upper intervals at a known post-rounding cap.
inline int possible(__global const double *z, uint pitch,
                    __global const int *ticks, uint length, int cap) {
    double lo = 0.0, hi = INFINITY;
    for (uint j = 1; j < length; ++j) {
        double zj = z[j * pitch];
        for (uint i = 0; i < j; ++i) {
            double zi = z[i * pitch];
            int low = zj > zi ? ticks[i] : ticks[j];
            int high = zj > zi ? ticks[j] : ticks[i];
            if (high < low || (zj == zi && low != high)) return 0;
            if (zj == zi) continue;
            double dz = fabs(zj - zi), gap = (double)high - low;
            // Leave a small safety margin. The host still replays every value.
            if (low != cap) lo = fmax(lo, (gap - 1.00001) / dz);
            if (high != cap) hi = fmin(hi, (gap + 1.00001) / dz);
            if (lo > hi) return 0;
        }
    }
    return 1;
}

__kernel void slide(uint first_seed, uint length, uint width, uint mask,
                    __global const double *draws, __global const uint *bounds,
                    __global const uint *ids, __global const ulong4 *patterns,
                    __global const int *ticks, uint check, int cap,
                    __global uint *out, uint capacity) {
    uint id = get_global_id(0), pitch = get_global_size(0);
    ulong adj = 0, skip = 0;
    uint previous = 0, older = 0;
    double last = 0.0, before = 0.0;
    for (uint t = 0; t < length; ++t) {
        double x = draws[t * pitch + id];
        adj = (adj << 1) | (ulong)(x > last);
        skip = (skip << 1) | (ulong)(x > before);
        // Last k disjoint comparisons. Alternate parity on each step.
        uint key = ((older << 1) | (uint)(x > last)) & mask;
        older = previous;
        previous = key;
        before = last;
        last = x;
        if (t + 1 < width) continue;
        uint offset = t + 1 - width;
        for (uint p = bounds[key]; p < bounds[key+1]; ++p) {
            uint row = ids[p];
            ulong4 pat = patterns[row];
            if (((adj ^ pat.x) & pat.y) | ((skip ^ pat.z) & pat.w)) continue;
            if (!possible(draws + offset * pitch + id, pitch,
                          ticks + (size_t)row * check, check, cap)) continue;
            uint pos = atomic_inc(out);
            if (pos >= capacity) {
                atomic_or(out + 1, 1u);
                return;
            }
            out[2 + 3*pos] = first_seed + id;
            out[3 + 3*pos] = offset;
            out[4 + 3*pos] = row;
        }
    }
}
