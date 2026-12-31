// Offset-zero benchmark for scalar-seeded NumPy RandomState normal draws.
// Each work item computes just enough of the first MT19937 block for eight draws.
#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF

inline uint init_next(uint x, uint i) {
    return (x ^ (x >> 30)) * 1812433253u + i;
}

// Before the first wrap at i = 624 - 397, only initial words i, i+1 and
// i+397 enter the twist. Advance two cursors instead of storing 624 words.
inline uint next_word(uint *low, uint *high, uint *i) {
    uint prev = *low;
    ++*i;
    *low = init_next(prev, *i);
    uint bits = (prev & 0x80000000u) | (*low & 0x7fffffffu);
    uint y = *high ^ (bits >> 1) ^ ((0u - (bits & 1u)) & 0x9908b0dfu);
    *high = init_next(*high, *i + 397u);
    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    return y ^ (y >> 18);
}

inline double uniform_draw(uint *low, uint *high, uint *i) {
    uint a = next_word(low, high, i) >> 5;
    uint b = next_word(low, high, i) >> 6;
    return (a * 67108864.0 + b) * 0x1.0p-53;
}

// Polar Box-Muller, in RandomState's return order. A rejection costs four words.
inline double2 normal_pair(uint *low, uint *high, uint *i) {
    while (*i < 224) {
        double x = 2.0 * uniform_draw(low, high, i) - 1.0;
        double y = 2.0 * uniform_draw(low, high, i) - 1.0;
        double r = x*x + y*y;
        if (r > 0.0 && r < 1.0)
            return (double2)(y, x) * sqrt(-2.0 * log(r) / r);
    }
    *i = 225;  // caller will report the exhausted prefix
    return (double2)(0.0);
}

inline ulong fingerprint(double8 x) {
    double4 lo = fmin(x.lo, x.hi), hi = fmax(x.lo, x.hi);
    double2 a = fmin(lo.lo, lo.hi), b = fmax(hi.lo, hi.hi);
    double mn = fmin(a.x, a.y), mx = fmax(b.x, b.y);
    return as_ulong(convert_uchar8_sat_rte((x - mn) * (255.0 / (mx - mn))));
}

inline uint bucket(ulong key, uint mask) {
    uint v = (uint)(key >> 32) * 19260817u + (uint)key;
    v ^= v >> 13;
    v *= 668265263u;
    return (v ^ (v >> 16)) & mask;
}

// One-based links reserve zero for the end of a chain. Retain duplicate keys.
__kernel void build_index(uint offset, uint mask, __global uint *heads,
                          __global uint *links, __global ulong *keys,
                          __global const double8 *rows) {
    uint j = get_global_id(0);
    double8 x = rows[j];
    if (!all(isfinite(x)) || all(x == x.s0)) return;
    uint row = offset + j;
    ulong key = fingerprint(x);
    keys[row] = key;
    links[row] = atomic_xchg(&heads[bucket(key, mask)], row + 1u);
}

__kernel void probe(uint start, uint mask, __global const uint *heads,
                    __global const uint *links, __global const ulong *keys,
                    __global uint *out, uint capacity) {
    uint seed = start + (uint)get_global_id(0);
    uint low = seed, high = seed, i = 0;
    #pragma unroll 32
    for (uint k = 1; k <= 397; ++k) high = init_next(high, k);

    double2 a = normal_pair(&low, &high, &i);
    double2 b = normal_pair(&low, &high, &i);
    double2 c = normal_pair(&low, &high, &i);
    double2 d = normal_pair(&low, &high, &i);
    if (i > 224) {
        atomic_or(&out[1], 1u);
        return;
    }
    ulong key = fingerprint((double8)(a, b, c, d));
    for (uint n = heads[bucket(key, mask)]; n; n = links[n - 1]) {
        if (keys[n - 1] != key) continue;
        uint pos = atomic_inc(&out[0]);
        if (pos >= capacity) {
            atomic_or(&out[1], 2u);
            return;
        }
        out[2 + 2*pos] = seed;
        out[3 + 2*pos] = n - 1;
    }
}
