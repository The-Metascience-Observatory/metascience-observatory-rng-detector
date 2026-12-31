// Append to reverse_prefix.cl for init_next() and normal_pair().
#pragma OPENCL FP_CONTRACT OFF

// Twist in place, one word at a time. After position 226 the distant
// tap reads an already updated word. At 623 the adjacent tap does too.
inline uint stream_word(__global uint *state, size_t stride, uint *pos, uint *prev) {
    uint j = *pos;
    uint next = (j == 623u) ? 0u : j + 1u;
    uint tap = (j < 227u) ? j + 397u : j - 227u;
    uint adjacent = state[next * stride];
    uint bits = (*prev & 0x80000000u) | (adjacent & 0x7fffffffu);
    uint y = state[tap * stride] ^ (bits >> 1) ^ ((0u - (bits & 1u)) & 0x9908b0dfu);
    state[j * stride] = y;
    *prev = adjacent;
    *pos = next;

    y ^= y >> 11;
    y ^= (y << 7) & 0x9d2c5680u;
    y ^= (y << 15) & 0xefc60000u;
    return y ^ (y >> 18);
}

inline double stream_uniform(__global uint *state, size_t stride, uint *pos, uint *prev) {
    uint a = stream_word(state, stride, pos, prev) >> 5;
    uint b = stream_word(state, stride, pos, prev) >> 6;
    return (a * 67108864.0 + b) * 0x1.0p-53;
}

__kernel void draw_normals(uint first_seed, uint count, __global uint *state,
                           __global double *draws) {
    if (count == 0) return;
    size_t lane = get_global_id(0), stride = get_global_size(0);
    uint seed = first_seed + (uint)lane;
    // Each work item owns one column of both transposed buffers.
    state += lane;
    draws += lane;

    if (count <= 40u) {
        uint low = seed, high = seed, i = 0;
        #pragma unroll 32
        for (uint k = 1; k <= 397; ++k) high = init_next(high, k);
        uint n = 0;
        while (n < count) {
            double2 pair = normal_pair(&low, &high, &i);
            if (i > 224u) break;
            draws[n++ * stride] = pair.x;
            if (n < count) draws[n++ * stride] = pair.y;
        }
        if (n == count) return;
        // Too many rejected pairs for the prefix. Replay this seed from zero.
    }

    uint word = seed;
    state[0] = seed;
    for (uint k = 1; k < 624; ++k) {
        word = init_next(word, k);
        state[k * stride] = word;
    }
    uint pos = 0, prev = seed, n = 0;
    while (n < count) {
        double x, y, r;
        do {
            x = 2.0 * stream_uniform(state, stride, &pos, &prev) - 1.0;
            y = 2.0 * stream_uniform(state, stride, &pos, &prev) - 1.0;
            r = x*x + y*y;
        } while (r == 0.0 || r >= 1.0);
        double scale = sqrt(-2.0 * log(r) / r);
        draws[n++ * stride] = y * scale;
        if (n < count) draws[n++ * stride] = x * scale;
    }
}
