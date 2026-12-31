// Each work item scans one residue class of one stride for a single seed.
// At an equal observed value we cannot assume an ordering of the raw draws.
inline int ordered(__global const double *z, size_t step,
                   __global const uchar *order, uint width) {
    double lower = -INFINITY, highest = -INFINITY;
    for (uint i=0; i<width; ++i) {
        uint p = order[i];
        if (p & 128u) lower = highest;
        double v = z[(p & 127u) * step];
        if (v < lower) return 0;
        highest = fmax(highest, v);
    }
    return 1;
}

__kernel void strided(uint base, uint width, uint starts, uint mask,
                      __global const uint2 *tasks,
                      __global const double *draws,
                      __global const uint *bounds,
                      __global const uint *extra,
                      __global const uint *ids,
                      __global const ulong4 *patterns,
                      __global const uchar *orders,
                      __global uint *out, uint capacity) {
    uint lane = get_global_id(0), pitch = get_global_size(0);
    uint2 task = tasks[get_global_id(1)];
    uint step = task.x, residue = task.y;
    size_t delta = (size_t)step * pitch;
    __global const double *begin = draws + (size_t)residue * pitch + lane;
    ulong adj = 0, skip = 0;
    uint previous = 0, older = 0;
    double last = 0.0, before = 0.0;
    uint stop = width + (starts - 1 - residue) / step;
    for (uint i=0; i<stop; ++i) {
        double x = begin[i * delta];
        adj = (adj << 1) | (ulong)(x > last);
        skip = (skip << 1) | (ulong)(x > before);
        uint key = ((older << 1) | (uint)(x > last)) & mask;
        older = previous;
        previous = key;
        before = last;
        last = x;
        if (i+1 < width) continue;
        uint base2 = extra[key];
        if (base2) {
            uint secondary = ((uint)adj >> 1) & 0x5555u;
            secondary = (secondary | (secondary >> 1)) & 0x3333u;
            secondary = (secondary | (secondary >> 2)) & 0x0f0fu;
            key = base2 + ((secondary | (secondary >> 4)) & 0xffu);
        }
        for (uint p=bounds[key]; p<bounds[key+1]; ++p) {
            uint row = ids[p];
            ulong4 pat = patterns[row];
            if (((adj ^ pat.x) & pat.y) | ((skip ^ pat.z) & pat.w)) continue;
            uint start = i + 1 - width;
            if (!ordered(begin + start * delta, delta, orders + (size_t)row * width, width))
                continue;
            uint pos = atomic_inc(out);
            if (pos >= capacity) {
                atomic_or(out + 1, 1u);
                return;
            }
            out[2 + 4*pos] = base + lane;
            out[3 + 4*pos] = residue + start * step;
            out[4 + 4*pos] = step;
            out[5 + 4*pos] = row;
        }
    }
}
