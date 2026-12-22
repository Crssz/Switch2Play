// Switch2Play Real-Time GPU 2x Optical-Flow Frame Generation (DirectX 11 HLSL cs_5_0)
// - 4-level coarse-to-fine Gaussian luma pyramid (1/2, 1/4, 1/8, 1/16 res)
// - Hierarchical candidate propagation + 3x3 patch SAD + 3-iter subpixel Lucas-Kanade refinement
// - Bidirectional flow (F0->F1 and F1->F0) + Edge-Preserving Joint Bilateral Flow Smoothing
// - GPU global scene-cut detector (single-group reduction on 1/16 mip)
// - Occlusion-aware & static-HUD-protected bidirectional frame synthesis

cbuffer FrameGenCB : register(b0) {
    uint2 gSrcSize;     // Input texture size for this pass
    uint2 gDstSize;     // Output texture size for this pass
    uint  gHasCoarse;   // 1 if coarse flow input is valid
    uint  gHudProtect;  // 1 to protect static UI/HUD from warping
    float gAlpha;       // Interpolation factor t (0.5 for 2x FG)
    float gSmoothness;  // Joint bilateral smoothing strength (0..1)
    float gSceneCutThr; // Scene cut MAD threshold (e.g. 0.22)
    float gMaxFlowPx;   // Max flow clamp in current level pixels
    float2 gPad;
};

SamplerState gLinearClamp : register(s0);

// ============================================================================
// 1. RGBA -> Half-Res Luma (Mip 0 = W/2 x H/2)
// ============================================================================
Texture2D<float4> gColorIn  : register(t0);
RWTexture2D<float> gLumaOut : register(u0);

float CalcLuma(float3 c) {
    return dot(c, float3(0.2126, 0.7152, 0.0722));
}

[numthreads(16, 16, 1)]
void cs_fg_luma_mip0(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gDstSize.x || dtid.y >= gDstSize.y) return;
    float2 uv = (float2(dtid.xy) + 0.5) / float2(gDstSize);
    float2 texel = 0.5 / float2(gSrcSize);
    float3 c0 = gColorIn.SampleLevel(gLinearClamp, uv + float2(-texel.x, -texel.y), 0).rgb;
    float3 c1 = gColorIn.SampleLevel(gLinearClamp, uv + float2( texel.x, -texel.y), 0).rgb;
    float3 c2 = gColorIn.SampleLevel(gLinearClamp, uv + float2(-texel.x,  texel.y), 0).rgb;
    float3 c3 = gColorIn.SampleLevel(gLinearClamp, uv + float2( texel.x,  texel.y), 0).rgb;
    gLumaOut[dtid.xy] = CalcLuma(0.25 * (c0 + c1 + c2 + c3));
}

// ============================================================================
// 2. Pyramid Downsample (2x)
// ============================================================================
Texture2D<float> gLumaIn : register(t0);

[numthreads(16, 16, 1)]
void cs_fg_downsample(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gDstSize.x || dtid.y >= gDstSize.y) return;
    float2 uv = (float2(dtid.xy) + 0.5) / float2(gDstSize);
    float2 t = 1.0 / float2(gSrcSize);
    // 5-tap tent downsample (anti-aliased pyramid)
    float c  = gLumaIn.SampleLevel(gLinearClamp, uv, 0);
    float tl = gLumaIn.SampleLevel(gLinearClamp, uv + float2(-t.x, -t.y), 0);
    float tr = gLumaIn.SampleLevel(gLinearClamp, uv + float2( t.x, -t.y), 0);
    float bl = gLumaIn.SampleLevel(gLinearClamp, uv + float2(-t.x,  t.y), 0);
    float br = gLumaIn.SampleLevel(gLinearClamp, uv + float2( t.x,  t.y), 0);
    gLumaOut[dtid.xy] = 0.5 * c + 0.125 * (tl + tr + bl + br);
}

// ============================================================================
// 3. Coarse-to-Fine Optical Flow Estimation (SAD Candidate + Subpixel LK)
// ============================================================================
Texture2D<float>  gLumaA     : register(t0); // Source frame luma at level L
Texture2D<float>  gLumaB     : register(t1); // Target frame luma at level L
Texture2D<float2> gCoarseFlow: register(t2); // Flow from level L+1 (if gHasCoarse==1)
RWTexture2D<float2> gFlowOut : register(u0);

float PatchCost(float2 uv, float2 flowPx, float2 invSize) {
    float cost = 0.0;
    float2 uvB = uv + flowPx * invSize;
    // 3x3 patch SAD (strided by 1.5 px for wide support without losing sharpness)
    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float2 off = float2(dx, dy) * (1.25 * invSize);
            float a = gLumaA.SampleLevel(gLinearClamp, uv + off, 0);
            float b = gLumaB.SampleLevel(gLinearClamp, uvB + off, 0);
            cost += abs(a - b);
        }
    }
    // Slight preference for zero/small motion when texture is flat (prevents sky noise)
    return cost + 0.0015 * length(flowPx);
}

[numthreads(16, 16, 1)]
void cs_fg_flow_level(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gDstSize.x || dtid.y >= gDstSize.y) return;

    float2 invSize = 1.0 / float2(gDstSize);
    float2 uv = (float2(dtid.xy) + 0.5) * invSize;

    // 1. Gather candidate initial flows from coarser level (5 spatial candidates + zero)
    float2 bestFlow = float2(0.0, 0.0);
    float bestCost = PatchCost(uv, bestFlow, invSize);

    if (gHasCoarse != 0) {
        float2 coarseInv = 1.0 / float2(gSrcSize);
        float2 cands[5];
        cands[0] = gCoarseFlow.SampleLevel(gLinearClamp, uv, 0) * 2.0;
        cands[1] = gCoarseFlow.SampleLevel(gLinearClamp, uv + float2( coarseInv.x, 0.0), 0) * 2.0;
        cands[2] = gCoarseFlow.SampleLevel(gLinearClamp, uv + float2(-coarseInv.x, 0.0), 0) * 2.0;
        cands[3] = gCoarseFlow.SampleLevel(gLinearClamp, uv + float2(0.0,  coarseInv.y), 0) * 2.0;
        cands[4] = gCoarseFlow.SampleLevel(gLinearClamp, uv + float2(0.0, -coarseInv.y), 0) * 2.0;

        [unroll]
        for (int i = 0; i < 5; ++i) {
            float c = PatchCost(uv, cands[i], invSize);
            if (c < bestCost) {
                bestCost = c;
                bestFlow = cands[i];
            }
        }
    }

    // 2. Local discrete search around best candidate
    // Coarsest level searches wider (-3..3 step 1.5 -> +-4.5 px = +-72 px at full res!)
    // Finer levels search (-2..2 step 1.0)
    float stepPx = (gHasCoarse == 0) ? 1.5 : 1.0;
    float2 baseFlow = bestFlow;
    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            if (dx == 0 && dy == 0) continue;
            float2 cand = baseFlow + float2(dx, dy) * stepPx;
            float c = PatchCost(uv, cand, invSize);
            if (c < bestCost) {
                bestCost = c;
                bestFlow = cand;
            }
        }
    }

    // 3. Sub-pixel Lucas-Kanade (3 Gauss-Newton iterations over 3x3 window)
    float2 v = bestFlow;
    [unroll]
    for (int iter = 0; iter < 3; ++iter) {
        float Axx = 0.0, Axy = 0.0, Ayy = 0.0;
        float bx = 0.0, by = 0.0;
        float2 uvB = uv + v * invSize;

        [unroll]
        for (int dy = -1; dy <= 1; ++dy) {
            [unroll]
            for (int dx = -1; dx <= 1; ++dx) {
                float2 off = float2(dx, dy) * invSize;
                float Ia = gLumaA.SampleLevel(gLinearClamp, uv + off, 0);
                float Ib = gLumaB.SampleLevel(gLinearClamp, uvB + off, 0);
                float It = Ib - Ia;

                float Ix = 0.5 * (gLumaB.SampleLevel(gLinearClamp, uvB + off + float2(invSize.x, 0), 0) -
                                  gLumaB.SampleLevel(gLinearClamp, uvB + off - float2(invSize.x, 0), 0));
                float Iy = 0.5 * (gLumaB.SampleLevel(gLinearClamp, uvB + off + float2(0, invSize.y), 0) -
                                  gLumaB.SampleLevel(gLinearClamp, uvB + off - float2(0, invSize.y), 0));

                Axx += Ix * Ix;
                Axy += Ix * Iy;
                Ayy += Iy * Iy;
                bx  += Ix * It;
                by  += Iy * It;
            }
        }

        // Tikhonov regularization prevents blow-up in flat areas
        const float reg = 0.0025;
        Axx += reg;
        Ayy += reg;
        float det = Axx * Ayy - Axy * Axy;
        if (det > 1e-6) {
            float2 delta = float2(-(Ayy * bx - Axy * by), -(Axx * by - Axy * bx)) / det;
            delta = clamp(delta, float2(-1.0, -1.0), float2(1.0, 1.0));
            v += delta;
        }
    }

    float maxF = max(gMaxFlowPx, 4.0);
    float vLen = length(v);
    if (vLen > maxF) v *= (maxF / vLen);

    gFlowOut[dtid.xy] = v;
}

// ============================================================================
// 4. Edge-Preserving Joint Bilateral Flow Smoothing
// ============================================================================
Texture2D<float2> gFlowIn   : register(t0);
Texture2D<float>  gGuideLuma: register(t1);
RWTexture2D<float2> gFlowSmoothOut : register(u0);

[numthreads(16, 16, 1)]
void cs_fg_flow_smooth(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gDstSize.x || dtid.y >= gDstSize.y) return;
    int2 p = int2(dtid.xy);
    int2 mx = int2(gDstSize) - 1;

    float2 centerFlow = gFlowIn.Load(int3(p, 0));
    float centerLuma  = gGuideLuma.Load(int3(p, 0));

    if (gSmoothness <= 0.01) {
        gFlowSmoothOut[p] = centerFlow;
        return;
    }

    float2 acc = float2(0.0, 0.0);
    float wSum = 0.0;
    float sigmaL = lerp(0.03, 0.14, gSmoothness);
    float sigmaF = lerp(1.5, 6.0, gSmoothness);

    // 5x5 edge-aware bilateral filter (strided by 1)
    [unroll]
    for (int dy = -2; dy <= 2; ++dy) {
        [unroll]
        for (int dx = -2; dx <= 2; ++dx) {
            int2 q = clamp(p + int2(dx, dy), int2(0, 0), mx);
            float2 qFlow = gFlowIn.Load(int3(q, 0));
            float qLuma  = gGuideLuma.Load(int3(q, 0));

            float dSpat = float(dx * dx + dy * dy);
            float dLuma = (qLuma - centerLuma) / sigmaL;
            float dFlow = length(qFlow - centerFlow) / sigmaF;

            float w = exp(-0.18 * dSpat - 0.5 * dLuma * dLuma - 0.5 * dFlow * dFlow);
            acc += qFlow * w;
            wSum += w;
        }
    }

    float2 smoothed = acc / max(wSum, 1e-5);
    gFlowSmoothOut[p] = lerp(centerFlow, smoothed, gSmoothness);
}

// ============================================================================
// 5. Global Scene-Cut Detector (Coarsest Mip MAD Reduction -> 1x1 R32F)
// ============================================================================
Texture2D<float> gCoarseLuma0 : register(t0);
Texture2D<float> gCoarseLuma1 : register(t1);
RWTexture2D<float> gSceneCutOut : register(u0);

groupshared float gsDiff[256];

[numthreads(16, 16, 1)]
void cs_fg_scene_cut(uint3 gtid : SV_GroupThreadID, uint gidx : SV_GroupIndex) {
    float localSum = 0.0;
    float localCnt = 0.0;

    for (uint y = gtid.y; y < gSrcSize.y; y += 16) {
        for (uint x = gtid.x; x < gSrcSize.x; x += 16) {
            float a = gCoarseLuma0.Load(int3(x, y, 0));
            float b = gCoarseLuma1.Load(int3(x, y, 0));
            localSum += abs(a - b);
            localCnt += 1.0;
        }
    }

    gsDiff[gidx] = (localCnt > 0.0) ? (localSum / localCnt) : 0.0;
    GroupMemoryBarrierWithGroupSync();

    [unroll]
    for (uint stride = 128; stride > 0; stride >>= 1) {
        if (gidx < stride) {
            gsDiff[gidx] += gsDiff[gidx + stride];
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (gidx == 0) {
        gSceneCutOut[uint2(0, 0)] = gsDiff[0] / 256.0;
    }
}

// ============================================================================
// 6. Full-Res Occlusion-Aware, HUD-Protected Bidirectional Frame Synthesis
// ============================================================================
Texture2D<float4> gFrame0      : register(t0);
Texture2D<float4> gFrame1      : register(t1);
Texture2D<float2> gFlow01      : register(t2); // Half-res smoothed F0 -> F1
Texture2D<float2> gFlow10      : register(t3); // Half-res smoothed F1 -> F0
Texture2D<float>  gSceneCutVal : register(t4); // 1x1 MAD
RWTexture2D<float4> gInterpOut : register(u0);

[numthreads(16, 16, 1)]
void cs_fg_interpolate(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gDstSize.x || dtid.y >= gDstSize.y) return;

    int2 p = int2(dtid.xy);
    float mad = gSceneCutVal.Load(int3(0, 0, 0));
    float t = gAlpha;

    // Scene cut -> snap cleanly without ghosting
    if (mad > gSceneCutThr) {
        gInterpOut[p] = (t < 0.5) ? gFrame0.Load(int3(p, 0)) : gFrame1.Load(int3(p, 0));
        return;
    }

    float2 invSize = 1.0 / float2(gDstSize);
    float2 uv = (float2(p) + 0.5) * invSize;

    // Sample bidirectional half-res flows and scale x2 to full-res pixel units
    float2 v01 = gFlow01.SampleLevel(gLinearClamp, uv, 0) * 2.0;
    float2 v10 = gFlow10.SampleLevel(gLinearClamp, uv, 0) * 2.0;

    // Static HUD / UI / Subtitle Protection:
    // If the pixel & its 3x3 neighborhood didn't change between F0 and F1, lock flow to 0
    if (gHudProtect != 0) {
        float3 raw0 = gFrame0.Load(int3(p, 0)).rgb;
        float3 raw1 = gFrame1.Load(int3(p, 0)).rgb;
        float staticDiff = max(abs(raw0.r - raw1.r), max(abs(raw0.g - raw1.g), abs(raw0.b - raw1.b)));
        if (staticDiff < 0.018) {
            float3 n0 = gFrame0.SampleLevel(gLinearClamp, uv + float2(invSize.x, invSize.y), 0).rgb;
            float3 n1 = gFrame1.SampleLevel(gLinearClamp, uv + float2(invSize.x, invSize.y), 0).rgb;
            float3 m0 = gFrame0.SampleLevel(gLinearClamp, uv - float2(invSize.x, invSize.y), 0).rgb;
            float3 m1 = gFrame1.SampleLevel(gLinearClamp, uv - float2(invSize.x, invSize.y), 0).rgb;
            float nbDiff = max(length(n0 - n1), length(m0 - m1));
            float hudLock = smoothstep(0.012, 0.045, max(staticDiff, nbDiff));
            v01 *= hudLock;
            v10 *= hudLock;
        }
    }

    // Forward-backward consistency check for occlusion detection
    float2 uvFwdTarget = saturate(uv + v01 * invSize);
    float2 uvBwdTarget = saturate(uv + v10 * invSize);
    float2 v10AtFwd = gFlow10.SampleLevel(gLinearClamp, uvFwdTarget, 0) * 2.0;
    float2 v01AtBwd = gFlow01.SampleLevel(gLinearClamp, uvBwdTarget, 0) * 2.0;

    float errFwd = length(v01 + v10AtFwd); // High if pixel in F0 becomes occluded in F1
    float errBwd = length(v10 + v01AtBwd); // High if pixel in F1 was newly disoccluded from F0

    // Symmetric motion vector from F0 -> F1 through midpoint
    float2 vSym = 0.5 * (v01 - v10);

    // Candidate warped samples
    float2 uv0 = saturate(uv - t * vSym * invSize);
    float2 uv1 = saturate(uv + (1.0 - t) * vSym * invSize);
    float3 c0 = gFrame0.SampleLevel(gLinearClamp, uv0, 0).rgb;
    float3 c1 = gFrame1.SampleLevel(gLinearClamp, uv1, 0).rgb;

    // Also evaluate unilateral warps in case of disocclusion
    float3 c0Uni = gFrame0.SampleLevel(gLinearClamp, saturate(uv + t * v10 * invSize), 0).rgb;
    float3 c1Uni = gFrame1.SampleLevel(gLinearClamp, saturate(uv + (1.0 - t) * v01 * invSize), 0).rgb;

    // Occlusion weights: lower error = higher trust
    float trust0 = exp(-0.35 * errFwd);
    float trust1 = exp(-0.35 * errBwd);

    // Photometric confidence check
    float photoDiff = length(c0 - c1);
    float symWeight = exp(-3.0 * photoDiff);

    float w0 = (1.0 - t) * (0.25 + 0.75 * trust0);
    float w1 = t * (0.25 + 0.75 * trust1);
    float wNorm = max(w0 + w1, 1e-5);

    float3 occAware = (w0 * lerp(c0Uni, c0, trust0) + w1 * lerp(c1Uni, c1, trust1)) / wNorm;
    float3 symBlend = lerp(c0, c1, t);

    // Combine symmetric warp (crispest when consistent) with occlusion-aware fallback
    float3 outRgb = lerp(occAware, symBlend, symWeight * min(trust0, trust1));

    // Extreme mismatch safety (prevents tearing on sudden explosions/flashes)
    if (photoDiff > 0.65 && min(errFwd, errBwd) > 8.0) {
        float3 raw0 = gFrame0.Load(int3(p, 0)).rgb;
        float3 raw1 = gFrame1.Load(int3(p, 0)).rgb;
        outRgb = lerp(outRgb, lerp(raw0, raw1, t), 0.5);
    }

    gInterpOut[p] = float4(saturate(outRgb), 1.0);
}
