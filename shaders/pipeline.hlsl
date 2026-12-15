// Switch2Play Core GPU Image Pipeline (DirectX 11 HLSL)
// - Low-latency NV12 / YUY2 (4:2:2 interpolated chroma) / P010 HDR / BGRA32 / BGR24 -> RGBA16F
// - SMAA 1x (Luma Edge Detection -> Orthogonal Span Blending -> Neighborhood Blend)
// - AMD FidelityFX FSR 1.0 EASU (Edge-Adaptive Spatial Upsampling) + Catmull-Rom Bicubic
// - AMD FidelityFX RCAS (Robust Contrast Adaptive Sharpening)
// - Fullscreen Present with optional F4 Split-Screen Before/After Comparison

cbuffer PipelineCB : register(b0) {
    uint2  gInSize;
    uint2  gOutSize;
    uint   gFormat;       // 1=NV12, 2=YUY2, 3=P010, 4=BGRA32, 5=BGR24
    uint   gColorRange;   // 0=Auto, 1=Limited, 2=Full
    uint   gHdrTonemap;   // 0/1
    float  gRcasSharpness;// 0..1
    uint   gUpscaler;     // 0=FSR1_EASU, 1=Bicubic, 2=Bilinear, 3=ArtCNN_2x
    uint   gSplitCompare; // 0/1
    float  gSplitPos;     // 0..1
    uint   gGuidedChroma; // 0=Bilinear, 1=Luma-Guided Joint Bilateral Chroma
    float4 gDstRect;      // normalized [x0, y0, x1, y1] inside backbuffer
    float  gDebandStrength; // 0..1
    uint   gFrameIdx;
    float2 gPad1;
};

SamplerState gLinearClamp : register(s0);
SamplerState gPointClamp  : register(s1);

// ============================================================================
// 1. Color Space Conversion -> RGBA16F (Native Resolution)
// ============================================================================
Texture2D<uint>   gRawR8    : register(t0); // NV12 (w x h*3/2) or BGR24 (w*3 x h)
Texture2D<uint>   gRawR16   : register(t1); // P010 (w x h*3/2)
Texture2D<uint4>  gRawYUY2  : register(t2); // YUY2 as R8G8B8A8_UINT (w/2 x h): [Y0, U, Y1, V]
Texture2D<float4> gRawBGRA  : register(t3); // BGRA32 as B8G8R8A8_UNORM (w x h)
RWTexture2D<float4> gOutRGBA : register(u0);

float3 PQToLinear(float3 pq) {
    // ST.2084 EOTF -> linear nit scale normalized to 10000 nits
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float3 p = pow(max(pq, 0.0), 1.0 / m2);
    float3 num = max(p - c1, 0.0);
    float3 den = max(c2 - c3 * p, 1e-6);
    return pow(num / den, 1.0 / m1) * 100.0; // 1.0 = 100 nits SDR paper white
}

float3 ACESTonemap(float3 x) {
    x *= 0.65;
    float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    float3 mapped = saturate((x * (a * x + b)) / (x * (c * x + d) + e));
    return pow(mapped, 1.0 / 2.2);
}

float3 YuvToRgb709(float y, float u, float v, bool fullRange) {
    if (!fullRange) {
        y = (y - 16.0 / 255.0) * (255.0 / 219.0);
        u = (u - 128.0 / 255.0) * (255.0 / 224.0);
        v = (v - 128.0 / 255.0) * (255.0 / 224.0);
    } else {
        u = u - 0.5;
        v = v - 0.5;
    }
    // BT.709 matrix
    float r = y + 1.5748 * v;
    float g = y - 0.1873 * u - 0.4681 * v;
    float b = y + 1.8556 * u;
    return saturate(float3(r, g, b));
}

float3 YuvToRgb2020(float y, float u, float v, bool fullRange) {
    if (!fullRange) {
        y = (y - 64.0 / 1023.0) * (1023.0 / 876.0);
        u = (u - 512.0 / 1023.0) * (1023.0 / 896.0);
        v = (v - 512.0 / 1023.0) * (1023.0 / 896.0);
    } else {
        u = u - 0.5;
        v = v - 0.5;
    }
    float r = y + 1.4746 * v;
    float g = y - 0.16455 * u - 0.57135 * v;
    float b = y + 1.8814 * u;
    return saturate(float3(r, g, b));
}

[numthreads(16, 16, 1)]
void cs_convert_input(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gInSize.x || dtid.y >= gInSize.y) return;
    uint2 p = dtid.xy;
    bool fullRange = (gColorRange == 2); // Auto defaults to Limited for HDMI YUV, Full for RGB
    float3 rgb = float3(0.0, 0.0, 0.0);

    if (gFormat == 1) {
        // NV12: Y plane [0..h-1], interleaved UV plane [h..h+h/2-1]
        float y = float(gRawR8.Load(int3(p, 0))) / 255.0;
        uint uvX = (p.x & ~1u);
        uint uvY = gInSize.y + (p.y >> 1);
        uint uvX1 = min(uvX + 2u, gInSize.x - 2u);
        uint uvY1 = min(uvY + 1u, gInSize.y + (gInSize.y >> 1) - 1u);
        float fx = (p.x & 1u) ? 0.5 : 0.0;
        float fy = (p.y & 1u) ? 0.5 : 0.0;
        float u00 = float(gRawR8.Load(int3(uvX,   uvY,  0))) / 255.0;
        float v00 = float(gRawR8.Load(int3(uvX+1, uvY,  0))) / 255.0;
        float u10 = float(gRawR8.Load(int3(uvX1,  uvY,  0))) / 255.0;
        float v10 = float(gRawR8.Load(int3(uvX1+1,uvY,  0))) / 255.0;
        float u01 = float(gRawR8.Load(int3(uvX,   uvY1, 0))) / 255.0;
        float v01 = float(gRawR8.Load(int3(uvX+1, uvY1, 0))) / 255.0;
        float u11 = float(gRawR8.Load(int3(uvX1,  uvY1, 0))) / 255.0;
        float v11 = float(gRawR8.Load(int3(uvX1+1,uvY1, 0))) / 255.0;

        float u, v;
        if (gGuidedChroma != 0) {
            // Joint bilateral luma-guided chroma upsampling (crisp colored edges & HUD text)
            uint yx0 = uvX;
            uint yy0 = (p.y & ~1u);
            uint yx1 = min(yx0 + 2u, gInSize.x - 1u);
            uint yy1 = min(yy0 + 2u, gInSize.y - 1u);
            float y00 = float(gRawR8.Load(int3(yx0, yy0, 0))) / 255.0;
            float y10 = float(gRawR8.Load(int3(yx1, yy0, 0))) / 255.0;
            float y01 = float(gRawR8.Load(int3(yx0, yy1, 0))) / 255.0;
            float y11 = float(gRawR8.Load(int3(yx1, yy1, 0))) / 255.0;

            const float inv2Sig2 = 1.0 / (2.0 * 0.065 * 0.065);
            float d00 = y - y00; float d10 = y - y10; float d01 = y - y01; float d11 = y - y11;
            float w00 = (1.0 - fx) * (1.0 - fy) * exp(-d00 * d00 * inv2Sig2) + 1e-4;
            float w10 = fx         * (1.0 - fy) * exp(-d10 * d10 * inv2Sig2) + 1e-4;
            float w01 = (1.0 - fx) * fy         * exp(-d01 * d01 * inv2Sig2) + 1e-4;
            float w11 = fx         * fy         * exp(-d11 * d11 * inv2Sig2) + 1e-4;
            float wSum = w00 + w10 + w01 + w11;
            u = (u00 * w00 + u10 * w10 + u01 * w01 + u11 * w11) / wSum;
            v = (v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11) / wSum;
        } else {
            u = lerp(lerp(u00, u10, fx), lerp(u01, u11, fx), fy);
            v = lerp(lerp(v00, v10, fx), lerp(v01, v11, fx), fy);
        }
        rgb = YuvToRgb709(y, u, v, fullRange);
    } else if (gFormat == 2) {
        // YUY2: R8G8B8A8_UINT texture of width/2 x height => [Y0, U, Y1, V]
        uint pairX = p.x >> 1;
        uint4 pack0 = gRawYUY2.Load(int3(pairX, p.y, 0));
        float y = float((p.x & 1u) ? pack0.z : pack0.x) / 255.0;
        float u = float(pack0.y) / 255.0;
        float v = float(pack0.w) / 255.0;
        // Interpolate chroma horizontally for odd pixels (4:2:2 -> crisp 4:4:4)
        if ((p.x & 1u) != 0 && (pairX + 1u) < (gInSize.x >> 1)) {
            uint4 pack1 = gRawYUY2.Load(int3(pairX + 1u, p.y, 0));
            float u1 = float(pack1.y) / 255.0;
            float v1 = float(pack1.w) / 255.0;
            if (gGuidedChroma != 0) {
                float yL = float(pack0.x) / 255.0;
                float yR = float(pack1.x) / 255.0;
                const float inv2Sig2 = 1.0 / (2.0 * 0.065 * 0.065);
                float dL = y - yL;
                float dR = y - yR;
                float wL = exp(-dL * dL * inv2Sig2) + 1e-4;
                float wR = exp(-dR * dR * inv2Sig2) + 1e-4;
                float invS = 1.0 / (wL + wR);
                u = (u * wL + u1 * wR) * invS;
                v = (v * wL + v1 * wR) * invS;
            } else {
                u = 0.5 * (u + u1);
                v = 0.5 * (v + v1);
            }
        }
        rgb = YuvToRgb709(y, u, v, fullRange);
    } else if (gFormat == 3) {
        // P010 (10-bit MSB-aligned in 16-bit uint)
        float y = float(gRawR16.Load(int3(p, 0)) >> 6) / 1023.0;
        uint uvX = (p.x & ~1u);
        uint uvY = gInSize.y + (p.y >> 1);
        uint uvX1 = min(uvX + 2u, gInSize.x - 2u);
        uint uvY1 = min(uvY + 1u, gInSize.y + (gInSize.y >> 1) - 1u);
        float fx = (p.x & 1u) ? 0.5 : 0.0;
        float fy = (p.y & 1u) ? 0.5 : 0.0;
        float u00 = float(gRawR16.Load(int3(uvX,   uvY,  0)) >> 6) / 1023.0;
        float v00 = float(gRawR16.Load(int3(uvX+1, uvY,  0)) >> 6) / 1023.0;
        float u10 = float(gRawR16.Load(int3(uvX1,  uvY,  0)) >> 6) / 1023.0;
        float v10 = float(gRawR16.Load(int3(uvX1+1,uvY,  0)) >> 6) / 1023.0;
        float u01 = float(gRawR16.Load(int3(uvX,   uvY1, 0)) >> 6) / 1023.0;
        float v01 = float(gRawR16.Load(int3(uvX+1, uvY1, 0)) >> 6) / 1023.0;
        float u11 = float(gRawR16.Load(int3(uvX1,  uvY1, 0)) >> 6) / 1023.0;
        float v11 = float(gRawR16.Load(int3(uvX1+1,uvY1, 0)) >> 6) / 1023.0;
        float u, v;
        if (gGuidedChroma != 0) {
            uint yx0 = uvX;
            uint yy0 = (p.y & ~1u);
            uint yx1 = min(yx0 + 2u, gInSize.x - 1u);
            uint yy1 = min(yy0 + 2u, gInSize.y - 1u);
            float y00 = float(gRawR16.Load(int3(yx0, yy0, 0)) >> 6) / 1023.0;
            float y10 = float(gRawR16.Load(int3(yx1, yy0, 0)) >> 6) / 1023.0;
            float y01 = float(gRawR16.Load(int3(yx0, yy1, 0)) >> 6) / 1023.0;
            float y11 = float(gRawR16.Load(int3(yx1, yy1, 0)) >> 6) / 1023.0;
            const float inv2Sig2 = 1.0 / (2.0 * 0.065 * 0.065);
            float d00 = y - y00; float d10 = y - y10; float d01 = y - y01; float d11 = y - y11;
            float w00 = (1.0 - fx) * (1.0 - fy) * exp(-d00 * d00 * inv2Sig2) + 1e-4;
            float w10 = fx         * (1.0 - fy) * exp(-d10 * d10 * inv2Sig2) + 1e-4;
            float w01 = (1.0 - fx) * fy         * exp(-d01 * d01 * inv2Sig2) + 1e-4;
            float w11 = fx         * fy         * exp(-d11 * d11 * inv2Sig2) + 1e-4;
            float wSum = w00 + w10 + w01 + w11;
            u = (u00 * w00 + u10 * w10 + u01 * w01 + u11 * w11) / wSum;
            v = (v00 * w00 + v10 * w10 + v01 * w01 + v11 * w11) / wSum;
        } else {
            u = lerp(lerp(u00, u10, fx), lerp(u01, u11, fx), fy);
            v = lerp(lerp(v00, v10, fx), lerp(v01, v11, fx), fy);
        }
        if (gHdrTonemap != 0) {
            float3 pqRgb = YuvToRgb2020(y, u, v, fullRange);
            float3 lin2020 = PQToLinear(pqRgb);
            // Approximate BT.2020 -> BT.709 gamut map
            float3 lin709;
            lin709.r =  1.6605 * lin2020.r - 0.5876 * lin2020.g - 0.0728 * lin2020.b;
            lin709.g = -0.1246 * lin2020.r + 1.1329 * lin2020.g - 0.0083 * lin2020.b;
            lin709.b = -0.0182 * lin2020.r - 0.1006 * lin2020.g + 1.1187 * lin2020.b;
            rgb = ACESTonemap(max(lin709, 0.0));
        } else {
            rgb = YuvToRgb709(y, u, v, fullRange);
        }
    } else if (gFormat == 4) {
        // BGRA32
        rgb = gRawBGRA.Load(int3(p, 0)).rgb;
        if (gColorRange == 1) {
            rgb = saturate((rgb - 16.0 / 255.0) * (255.0 / 219.0));
        }
    } else if (gFormat == 5) {
        // BGR24 stored in R8 texture of width*3 x height
        uint bx = p.x * 3u;
        float b = float(gRawR8.Load(int3(bx + 0u, p.y, 0))) / 255.0;
        float g = float(gRawR8.Load(int3(bx + 1u, p.y, 0))) / 255.0;
        float r = float(gRawR8.Load(int3(bx + 2u, p.y, 0))) / 255.0;
        rgb = float3(r, g, b);
        if (gColorRange == 1) {
            rgb = saturate((rgb - 16.0 / 255.0) * (255.0 / 219.0));
        }
    }

    gOutRGBA[p] = float4(rgb, 1.0);
}

// ============================================================================
// 2. SMAA 1x (Subpixel Morphological Anti-Aliasing) - Native Resolution
// ============================================================================
Texture2D<float4> gSmaaColor : register(t0);
Texture2D<float2> gSmaaEdges : register(t1);
Texture2D<float4> gSmaaWeights : register(t2);
RWTexture2D<float2> gOutEdges : register(u0);
RWTexture2D<float4> gOutWeights : register(u0);
RWTexture2D<float4> gOutSmaa : register(u0);

float Luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }

[numthreads(16, 16, 1)]
void cs_smaa_edges(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gInSize.x || dtid.y >= gInSize.y) return;
    int2 p = int2(dtid.xy);
    int2 mx = int2(gInSize) - 1;

    float L  = Luma(gSmaaColor.Load(int3(p, 0)).rgb);
    float LL = Luma(gSmaaColor.Load(int3(clamp(p + int2(-1, 0), 0, mx), 0)).rgb);
    float LT = Luma(gSmaaColor.Load(int3(clamp(p + int2( 0,-1), 0, mx), 0)).rgb);
    float LR = Luma(gSmaaColor.Load(int3(clamp(p + int2( 1, 0), 0, mx), 0)).rgb);
    float LB = Luma(gSmaaColor.Load(int3(clamp(p + int2( 0, 1), 0, mx), 0)).rgb);
    float LLL = Luma(gSmaaColor.Load(int3(clamp(p + int2(-2, 0), 0, mx), 0)).rgb);
    float LTT = Luma(gSmaaColor.Load(int3(clamp(p + int2( 0,-2), 0, mx), 0)).rgb);

    float dL = abs(L - LL);
    float dT = abs(L - LT);
    const float threshold = 0.065;
    float2 edges = step(threshold, float2(dL, dT));

    if (dot(edges, float2(1.0, 1.0)) > 0.0) {
        float dR = abs(L - LR);
        float dB = abs(L - LB);
        float maxD = max(max(dL, dT), max(dR, dB));
        float dLL = abs(LL - LLL);
        float dTT = abs(LT - LTT);
        maxD = max(maxD, max(dLL, dTT));
        // Local contrast adaptation (preserves crisp text & fine edges)
        edges *= step(maxD * 0.5, float2(dL, dT));
    }
    gOutEdges[p] = edges;
}

float ComputeAreaWeight(float d1, float d2, float e1, float e2) {
    float span = d1 + d2 + 1.0;
    if (span <= 1.0) return 0.0;
    float w = 0.0;
    if (e1 > 0.5 && e2 < 0.5) {
        // L-shape on d1 side
        float t = saturate(0.5 - (d1 + 0.5) / span);
        w = t;
    } else if (e2 > 0.5 && e1 < 0.5) {
        // L-shape on d2 side
        float t = saturate(0.5 - (d2 + 0.5) / span);
        w = t;
    } else if (e1 > 0.5 && e2 > 0.5) {
        // Z/U-shape
        float t = saturate(0.5 - min(d1, d2) / span);
        w = t * 0.5;
    }
    return saturate(w);
}

[numthreads(16, 16, 1)]
void cs_smaa_weights(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gInSize.x || dtid.y >= gInSize.y) return;
    int2 p = int2(dtid.xy);
    int2 mx = int2(gInSize) - 1;
    float2 e = gSmaaEdges.Load(int3(p, 0));
    float4 weights = float4(0.0, 0.0, 0.0, 0.0);
    const int MAX_STEPS = 12;

    // Horizontal edge (top edge of pixel: e.y) -> search left & right
    if (e.y > 0.5) {
        int dLeft = 0, dRight = 0;
        [unroll]
        for (int i = 1; i <= MAX_STEPS; ++i) {
            if (p.x - i < 0 || gSmaaEdges.Load(int3(p.x - i, p.y, 0)).y < 0.5) break;
            dLeft = i;
        }
        [unroll]
        for (int i = 1; i <= MAX_STEPS; ++i) {
            if (p.x + i > mx.x || gSmaaEdges.Load(int3(p.x + i, p.y, 0)).y < 0.5) break;
            dRight = i;
        }
        int xL = max(p.x - dLeft, 0);
        int xR = min(p.x + dRight + 1, mx.x);
        float cLeftUp   = gSmaaEdges.Load(int3(xL, max(p.y - 1, 0), 0)).x;
        float cLeftDn   = gSmaaEdges.Load(int3(xL, p.y, 0)).x;
        float cRightUp  = gSmaaEdges.Load(int3(xR, max(p.y - 1, 0), 0)).x;
        float cRightDn  = gSmaaEdges.Load(int3(xR, p.y, 0)).x;
        weights.x = ComputeAreaWeight((float)dLeft, (float)dRight, cLeftUp, cRightUp); // blend top
        weights.y = ComputeAreaWeight((float)dLeft, (float)dRight, cLeftDn, cRightDn); // blend bottom
    }

    // Vertical edge (left edge of pixel: e.x) -> search up & down
    if (e.x > 0.5) {
        int dUp = 0, dDown = 0;
        [unroll]
        for (int i = 1; i <= MAX_STEPS; ++i) {
            if (p.y - i < 0 || gSmaaEdges.Load(int3(p.x, p.y - i, 0)).x < 0.5) break;
            dUp = i;
        }
        [unroll]
        for (int i = 1; i <= MAX_STEPS; ++i) {
            if (p.y + i > mx.y || gSmaaEdges.Load(int3(p.x, p.y + i, 0)).x < 0.5) break;
            dDown = i;
        }
        int yU = max(p.y - dUp, 0);
        int yD = min(p.y + dDown + 1, mx.y);
        float cUpLeft   = gSmaaEdges.Load(int3(max(p.x - 1, 0), yU, 0)).y;
        float cUpRight  = gSmaaEdges.Load(int3(p.x, yU, 0)).y;
        float cDnLeft   = gSmaaEdges.Load(int3(max(p.x - 1, 0), yD, 0)).y;
        float cDnRight  = gSmaaEdges.Load(int3(p.x, yD, 0)).y;
        weights.z = ComputeAreaWeight((float)dUp, (float)dDown, cUpLeft, cDnLeft);   // blend left
        weights.w = ComputeAreaWeight((float)dUp, (float)dDown, cUpRight, cDnRight); // blend right
    }

    gOutWeights[p] = weights;
}

[numthreads(16, 16, 1)]
void cs_smaa_blend(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gInSize.x || dtid.y >= gInSize.y) return;
    int2 p = int2(dtid.xy);
    int2 mx = int2(gInSize) - 1;

    float4 wCenter = gSmaaWeights.Load(int3(p, 0));
    float  wRight  = gSmaaWeights.Load(int3(min(p + int2(1, 0), mx), 0)).w;
    float  wBottom = gSmaaWeights.Load(int3(min(p + int2(0, 1), mx), 0)).y;

    float4 a = float4(wRight, wBottom, wCenter.z, wCenter.x);
    if (dot(a, float4(1.0, 1.0, 1.0, 1.0)) < 1e-4) {
        gOutSmaa[p] = gSmaaColor.Load(int3(p, 0));
        return;
    }

    bool horiz = max(a.x, a.z) > max(a.y, a.w);
    float2 invSize = 1.0 / float2(gInSize);
    float2 uv = (float2(p) + 0.5) * invSize;
    float2 uv1 = uv, uv2 = uv;
    float2 blend;
    if (horiz) {
        uv1.x += a.x * invSize.x;
        uv2.x -= a.z * invSize.x;
        blend = float2(a.x, a.z);
    } else {
        uv1.y += a.y * invSize.y;
        uv2.y -= a.w * invSize.y;
        blend = float2(a.y, a.w);
    }
    blend /= max(blend.x + blend.y, 1e-5);
    float3 c1 = gSmaaColor.SampleLevel(gLinearClamp, uv1, 0).rgb;
    float3 c2 = gSmaaColor.SampleLevel(gLinearClamp, uv2, 0).rgb;
    gOutSmaa[p] = float4(c1 * blend.x + c2 * blend.y, 1.0);
}

// ============================================================================
// 3. AMD FidelityFX FSR 1.0 EASU (Edge-Adaptive Spatial Upsampling) + Bicubic
// ============================================================================
Texture2D<float4> gScaleIn  : register(t0);
RWTexture2D<float4> gScaleOut : register(u0);

void FsrEasuTap(inout float3 aC, inout float aW, float2 off, float2 dir, float2 len, float lob, float clp, float3 c) {
    float2 v;
    v.x = (off.x * dir.x) + (off.y * dir.y);
    v.y = (off.x * (-dir.y)) + (off.y * dir.x);
    v *= len;
    float d2 = min(dot(v, v), clp);
    float wB = (2.0 / 5.0) * d2 - 1.0;
    float wA = lob * d2 - 1.0;
    wB *= wB;
    wA *= wA;
    wB = (25.0 / 16.0) * wB - (25.0 / 16.0 - 1.0);
    float w = wB * wA;
    aC += c * w;
    aW += w;
}

void FsrEasuSet(inout float2 dir, inout float len, float2 pp, bool biS, bool biT, bool biU, bool biV,
                float lA, float lB, float lC, float lD, float lE) {
    float w = 0.0;
    if (biS) w = (1.0 - pp.x) * (1.0 - pp.y);
    if (biT) w = pp.x * (1.0 - pp.y);
    if (biU) w = (1.0 - pp.x) * pp.y;
    if (biV) w = pp.x * pp.y;
    float dc = lD - lC;
    float cb = lC - lB;
    float lenX = max(abs(dc), abs(cb));
    lenX = (lenX > 1e-5) ? rcp(lenX) : 0.0;
    float dirX = lD - lB;
    dir.x += dirX * w;
    lenX = saturate(abs(dirX) * lenX);
    lenX *= lenX;
    len += lenX * w;
    float ec = lE - lC;
    float ca = lC - lA;
    float lenY = max(abs(ec), abs(ca));
    lenY = (lenY > 1e-5) ? rcp(lenY) : 0.0;
    float dirY = lE - lA;
    dir.y += dirY * w;
    lenY = saturate(abs(dirY) * lenY);
    lenY *= lenY;
    len += lenY * w;
}

float3 SampleFSR1_EASU(float2 uv) {
    float2 inSize = float2(gInSize);
    float2 pp = uv * inSize - 0.5;
    int2 fp = int2(floor(pp));
    pp -= float2(fp);
    int2 mx = int2(gInSize) - 1;

    #define LOAD_C(ox, oy) gScaleIn.Load(int3(clamp(fp + int2(ox, oy), int2(0, 0), mx), 0)).rgb
    float3 b = LOAD_C( 0, -1); float3 c = LOAD_C( 1, -1);
    float3 e = LOAD_C(-1,  0); float3 f = LOAD_C( 0,  0); float3 g = LOAD_C( 1,  0); float3 h = LOAD_C( 2,  0);
    float3 i = LOAD_C(-1,  1); float3 j = LOAD_C( 0,  1); float3 k = LOAD_C( 1,  1); float3 l = LOAD_C( 2,  1);
    float3 n = LOAD_C( 0,  2); float3 o = LOAD_C( 1,  2);
    #undef LOAD_C

    float bL = b.b * 0.5 + (b.r * 0.5 + b.g);
    float cL = c.b * 0.5 + (c.r * 0.5 + c.g);
    float eL = e.b * 0.5 + (e.r * 0.5 + e.g);
    float fL = f.b * 0.5 + (f.r * 0.5 + f.g);
    float gL = g.b * 0.5 + (g.r * 0.5 + g.g);
    float hL = h.b * 0.5 + (h.r * 0.5 + h.g);
    float iL = i.b * 0.5 + (i.r * 0.5 + i.g);
    float jL = j.b * 0.5 + (j.r * 0.5 + j.g);
    float kL = k.b * 0.5 + (k.r * 0.5 + k.g);
    float lL = l.b * 0.5 + (l.r * 0.5 + l.g);
    float nL = n.b * 0.5 + (n.r * 0.5 + n.g);
    float oL = o.b * 0.5 + (o.r * 0.5 + o.g);

    float2 dir = float2(0.0, 0.0);
    float len = 0.0;
    FsrEasuSet(dir, len, pp, true,  false, false, false, bL, eL, fL, gL, jL);
    FsrEasuSet(dir, len, pp, false, true,  false, false, cL, fL, gL, hL, kL);
    FsrEasuSet(dir, len, pp, false, false, true,  false, fL, iL, jL, kL, nL);
    FsrEasuSet(dir, len, pp, false, false, false, true,  gL, jL, kL, lL, oL);

    float2 dir2 = dir * dir;
    float dirR = dir2.x + dir2.y;
    bool zro = dirR < (1.0 / 32768.0);
    dirR = zro ? 1.0 : rsqrt(dirR);
    dir = zro ? float2(1.0, 0.0) : dir * dirR;

    len = len * 0.5;
    len *= len;
    float stretch = (dir.x * dir.x + dir.y * dir.y) / max(abs(dir.x), abs(dir.y));
    float2 len2 = float2(1.0 + (stretch - 1.0) * len, 1.0 - 0.5 * len);
    float lob = 0.5 + ((1.0 / 4.0 - 0.04) - 0.5) * len;
    float clp = rcp(lob);

    float3 min4 = min(min(f, g), min(j, k));
    float3 max4 = max(max(f, g), max(j, k));

    float3 aC = float3(0.0, 0.0, 0.0);
    float aW = 0.0;
    FsrEasuTap(aC, aW, float2( 0.0,-1.0) - pp, dir, len2, lob, clp, b);
    FsrEasuTap(aC, aW, float2( 1.0,-1.0) - pp, dir, len2, lob, clp, c);
    FsrEasuTap(aC, aW, float2(-1.0, 1.0) - pp, dir, len2, lob, clp, i);
    FsrEasuTap(aC, aW, float2( 0.0, 1.0) - pp, dir, len2, lob, clp, j);
    FsrEasuTap(aC, aW, float2( 0.0, 0.0) - pp, dir, len2, lob, clp, f);
    FsrEasuTap(aC, aW, float2(-1.0, 0.0) - pp, dir, len2, lob, clp, e);
    FsrEasuTap(aC, aW, float2( 1.0, 1.0) - pp, dir, len2, lob, clp, k);
    FsrEasuTap(aC, aW, float2( 2.0, 1.0) - pp, dir, len2, lob, clp, l);
    FsrEasuTap(aC, aW, float2( 2.0, 0.0) - pp, dir, len2, lob, clp, h);
    FsrEasuTap(aC, aW, float2( 1.0, 0.0) - pp, dir, len2, lob, clp, g);
    FsrEasuTap(aC, aW, float2( 1.0, 2.0) - pp, dir, len2, lob, clp, o);
    FsrEasuTap(aC, aW, float2( 0.0, 2.0) - pp, dir, len2, lob, clp, n);

    return clamp(aC / max(aW, 1e-5), min4, max4);
}

float3 SampleCatmullRom(float2 uv) {
    float2 inSize = float2(gInSize);
    float2 invSize = 1.0 / inSize;
    float2 pos = uv * inSize;
    float2 center = floor(pos - 0.5) + 0.5;
    float2 f = pos - center;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 s0 = w1 + w2;
    float2 f0 = w2 / max(s0, 1e-5);
    float2 t0 = (center - 1.0) * invSize;
    float2 t1 = (center + f0) * invSize;
    float2 t2 = (center + 2.0) * invSize;

    float3 result =
        (gScaleIn.SampleLevel(gLinearClamp, float2(t0.x, t0.y), 0).rgb * w0.x +
         gScaleIn.SampleLevel(gLinearClamp, float2(t1.x, t0.y), 0).rgb * s0.x +
         gScaleIn.SampleLevel(gLinearClamp, float2(t2.x, t0.y), 0).rgb * w3.x) * w0.y +
        (gScaleIn.SampleLevel(gLinearClamp, float2(t0.x, t1.y), 0).rgb * w0.x +
         gScaleIn.SampleLevel(gLinearClamp, float2(t1.x, t1.y), 0).rgb * s0.x +
         gScaleIn.SampleLevel(gLinearClamp, float2(t2.x, t1.y), 0).rgb * w3.x) * s0.y +
        (gScaleIn.SampleLevel(gLinearClamp, float2(t0.x, t2.y), 0).rgb * w0.x +
         gScaleIn.SampleLevel(gLinearClamp, float2(t1.x, t2.y), 0).rgb * s0.x +
         gScaleIn.SampleLevel(gLinearClamp, float2(t2.x, t2.y), 0).rgb * w3.x) * w3.y;
    return saturate(result);
}

[numthreads(16, 16, 1)]
void cs_upscale(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gOutSize.x || dtid.y >= gOutSize.y) return;
    if (gInSize.x == gOutSize.x && gInSize.y == gOutSize.y) {
        gScaleOut[dtid.xy] = gScaleIn.Load(int3(dtid.xy, 0));
        return;
    }
    float2 uv = (float2(dtid.xy) + 0.5) / float2(gOutSize);
    float3 col;
    if (gUpscaler == 0) {
        col = SampleFSR1_EASU(uv);
    } else if (gUpscaler == 1) {
        col = SampleCatmullRom(uv);
    } else {
        col = gScaleIn.SampleLevel(gLinearClamp, uv, 0).rgb;
    }
    gScaleOut[dtid.xy] = float4(col, 1.0);
}

// ============================================================================
// 4. AMD FidelityFX RCAS (Robust Contrast Adaptive Sharpening)
// ============================================================================
Texture2D<float4> gRcasIn  : register(t0);
RWTexture2D<float4> gRcasOut : register(u0);

[numthreads(16, 16, 1)]
void cs_rcas(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gOutSize.x || dtid.y >= gOutSize.y) return;
    int2 p = int2(dtid.xy);
    int2 mx = int2(gOutSize) - 1;

    float3 e = gRcasIn.Load(int3(p, 0)).rgb;
    if (gRcasSharpness <= 0.001) {
        gRcasOut[p] = float4(e, 1.0);
        return;
    }

    float3 b = gRcasIn.Load(int3(clamp(p + int2( 0,-1), 0, mx), 0)).rgb;
    float3 d = gRcasIn.Load(int3(clamp(p + int2(-1, 0), 0, mx), 0)).rgb;
    float3 f = gRcasIn.Load(int3(clamp(p + int2( 1, 0), 0, mx), 0)).rgb;
    float3 h = gRcasIn.Load(int3(clamp(p + int2( 0, 1), 0, mx), 0)).rgb;

    float bL = b.b * 0.5 + (b.r * 0.5 + b.g);
    float dL = d.b * 0.5 + (d.r * 0.5 + d.g);
    float eL = e.b * 0.5 + (e.r * 0.5 + e.g);
    float fL = f.b * 0.5 + (f.r * 0.5 + f.g);
    float hL = h.b * 0.5 + (h.r * 0.5 + h.g);

    // Subtle noise detection
    float nz = 0.25 * (bL + dL + fL + hL) - eL;
    float rangeL = max(max(max(bL, dL), max(fL, hL)), eL) - min(min(min(bL, dL), min(fL, hL)), eL);
    nz = saturate(abs(nz) / max(rangeL, 1e-5));
    nz = -0.5 * nz + 1.0;

    float3 mn4 = min(min(b, d), min(f, h));
    float3 mx4 = max(max(b, d), max(f, h));

    float3 hitMin = min(mn4, e) / max(4.0 * mx4, 1e-5);
    float3 hitMax = (1.0 - max(mx4, e)) / min(4.0 * mn4 - 4.0, -1e-5);
    float3 lobeRGB = max(-hitMin, hitMax);
    float lobe = max(-0.1875, min(max(lobeRGB.r, max(lobeRGB.g, lobeRGB.b)), 0.0)) * gRcasSharpness * nz;

    float3 outRgb = (lobe * (b + d + f + h) + e) / (4.0 * lobe + 1.0);
    gRcasOut[p] = float4(saturate(outRgb), 1.0);
}

// ============================================================================
// 4b. Edge-Preserving Multi-Ring Debanding + Triangular IGN Dithering
// ============================================================================
Texture2D<float4> gDebandIn  : register(t0);
RWTexture2D<float4> gDebandOut : register(u0);

float InterleavedGradientNoise(float2 p, uint frameIdx) {
    float2 q = p + float2(float(frameIdx & 63u) * 5.588238, float(frameIdx & 63u) * 3.141592);
    return frac(52.9829189 * frac(dot(q, float2(0.06711056, 0.00583715))));
}

[numthreads(16, 16, 1)]
void cs_deband(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gInSize.x || dtid.y >= gInSize.y) return;
    int2 p = int2(dtid.xy);
    float3 col = gDebandIn.Load(int3(p, 0)).rgb;
    if (gDebandStrength <= 0.005) {
        gDebandOut[p] = float4(col, 1.0);
        return;
    }

    float2 invSize = 1.0 / float2(gInSize);
    float2 uv = (float2(p) + 0.5) * invSize;
    float h = InterleavedGradientNoise(float2(p), gFrameIdx);
    float h2 = InterleavedGradientNoise(float2(p) + float2(17.0, 31.0), gFrameIdx);

    // 2 concentric rotated 4-tap symmetric rings (mpv/GradFun style)
    float thrBase = lerp(0.014, 0.048, gDebandStrength);
    float3 res = col;

    [unroll]
    for (int iter = 0; iter < 2; ++iter) {
        float rad = (iter == 0 ? 10.0 : 20.0) * (0.5 + 0.7 * gDebandStrength) * (0.5 + h);
        float ang = (h2 + float(iter) * 0.37) * 6.2831853;
        float2 d1 = float2(cos(ang), sin(ang)) * rad * invSize;
        float2 d2 = float2(-d1.y, d1.x);

        float3 s0 = gDebandIn.SampleLevel(gLinearClamp, uv + d1, 0).rgb;
        float3 s1 = gDebandIn.SampleLevel(gLinearClamp, uv - d1, 0).rgb;
        float3 s2 = gDebandIn.SampleLevel(gLinearClamp, uv + d2, 0).rgb;
        float3 s3 = gDebandIn.SampleLevel(gLinearClamp, uv - d2, 0).rgb;

        float3 avg = 0.25 * (s0 + s1 + s2 + s3);
        float3 diffAvg = abs(res - avg);
        float3 mid1 = abs(res - 0.5 * (s0 + s1));
        float3 mid2 = abs(res - 0.5 * (s2 + s3));
        float3 maxD = max(diffAvg, max(mid1, mid2));

        float thr = thrBase * (iter == 0 ? 1.0 : 0.72);
        float3 blendMask = saturate(1.0 - maxD / max(thr, 1e-4));
        blendMask = blendMask * blendMask * (3.0 - 2.0 * blendMask);
        res = lerp(res, avg, blendMask);
    }

    // Subtle triangular 8-bit dither prevents re-quantization banding on 8-bit displays
    float dither = (h + h2 - 1.0) * (0.65 / 255.0) * gDebandStrength;
    gDebandOut[p] = float4(saturate(res + dither), 1.0);
}

// ============================================================================
// 5. Fullscreen Present (with optional F4 Split-Screen Compare)
// ============================================================================
Texture2D<float4> gFinalTex : register(t0);
Texture2D<float4> gRawTex   : register(t1);

struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut vs_present(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? -3.0 : 1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv  = float2((vid == 1) ? 2.0 : 0.0, (vid == 2) ? 2.0 : 0.0);
    return o;
}

float4 ps_present(VSOut inp) : SV_Target {
    // Letterbox / pillarbox rect in normalized [0..1]
    if (inp.uv.x < gDstRect.x || inp.uv.x > gDstRect.z ||
        inp.uv.y < gDstRect.y || inp.uv.y > gDstRect.w) {
        return float4(0.0, 0.0, 0.0, 1.0);
    }
    float2 localUv = (inp.uv - gDstRect.xy) / max(gDstRect.zw - gDstRect.xy, 1e-5);

    if (gSplitCompare != 0) {
        if (abs(localUv.x - gSplitPos) < 0.0012) {
            return float4(0.25, 0.85, 1.0, 1.0); // Cyan divider line
        }
        if (localUv.x < gSplitPos) {
            // Left: Raw unprocessed Switch 2 capture
            return float4(gRawTex.SampleLevel(gLinearClamp, localUv, 0).rgb, 1.0);
        }
    }

    float3 col = gFinalTex.SampleLevel(gLinearClamp, localUv, 0).rgb;
    return float4(col, 1.0);
}
