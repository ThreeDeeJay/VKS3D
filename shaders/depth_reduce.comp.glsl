#version 450
/* depth_reduce.comp - auto-convergence reduction and depth view.
 * Rebuild: glslangValidator -V --vn depth_reduce_spv depth_reduce.comp.glsl -o ../include/depth_reduce_spv.h */
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Depth  { uint d[]; };
layout(std430, binding = 1) buffer          Result { uint best; uint valid; float sig[256]; };
layout(std430, binding = 2) writeonly buffer View  { uint px[]; };
layout(push_constant) uniform PC {
    uint mode;      /* 0 full frame, 1 edges, 2 cut signature, 3 depth view */
    uint w, h;
    uint fmt;       /* 0 D32F, 1 D24, 2 D16 */
    uint reversed;
    uint eyes;      /* bit mask of depth layers to read */
    uint stride;    /* words per depth layer */
    uint marker;    /* word index set to 1 by the copy */
    uint pack;      /* view: 0 8-bit, 1 10-bit, 2 half float */
    uint outLayer;  /* view: layer being written */
    float scale;    /* view: closeness shown as white */
};
shared uint groupBest;

float closeness(uint layer, uint x, uint y)
{
    uint i = y * w + x, base = layer * stride;
    float v;
    if (fmt == 0u)      v = uintBitsToFloat(d[base + i]);
    else if (fmt == 1u) v = float(d[base + i] & 0xFFFFFFu) / 16777215.0;
    else                v = float((d[base + i / 2u] >> ((i & 1u) * 16u)) & 0xFFFFu) / 65535.0;
    float c = reversed != 0u ? v : 1.0 - v;
    return (c > 1.0e-7 && c < 0.999999) ? c : 0.0;   /* 0 = sky / UI / NaN */
}

float nearest(uint x, uint y)
{
    float c = 0.0;
    if ((eyes & 1u) != 0u) c = closeness(0u, x, y);
    if ((eyes & 2u) != 0u) c = max(c, closeness(1u, x, y));
    return c;
}

void main()
{
    uint li = gl_LocalInvocationIndex;
    uvec2 p = gl_WorkGroupID.xy * 8u + uvec2(li & 7u, li >> 3);

    if (mode == 0u) {
        if (li == 0u) groupBest = 0u;
        barrier();
        if (p.x < w && p.y < h) atomicMax(groupBest, floatBitsToUint(nearest(p.x, p.y)));
        barrier();
        if (li == 0u) atomicMax(best, groupBest);
    } else if (mode == 1u) {
        uint i = gl_GlobalInvocationID.x;
        if (i >= 2u * (w + h)) return;
        uvec2 q = i < w          ? uvec2(i, 0u)
                : i < 2u * w     ? uvec2(i - w, h - 1u)
                : i < 2u * w + h ? uvec2(0u, i - 2u * w)
                :                  uvec2(w - 1u, i - 2u * w - h);
        atomicMax(best, floatBitsToUint(nearest(q.x, q.y)));
    } else if (mode == 2u) {
        uint i = gl_GlobalInvocationID.x;
        if (i == 0u) valid = d[marker];
        if (i >= 256u) return;
        sig[i] = nearest((2u * (i % 32u) + 1u) * w / 64u, (i / 32u + 1u) * h / 9u);
    } else {
        if (p.x >= w || p.y >= h) return;
        float c = nearest(p.x, p.y);
        float g = c > 0.0 ? clamp(1.0 + log2(c / scale) / 10.0, 0.04, 1.0) : 0.0;
        uint i = p.y * w + p.x;
        if (pack == 2u) {
            px[2u * i]      = packHalf2x16(vec2(g, g));
            px[2u * i + 1u] = packHalf2x16(vec2(g, 1.0));
        } else if (pack == 1u) {
            uint v = uint(g * 1023.0);
            px[i] = v | (v << 10) | (v << 20) | (3u << 30);
        } else {
            uint v = uint(g * 255.0);
            px[i] = v * 0x010101u | 0xFF000000u;
        }
    }
}
