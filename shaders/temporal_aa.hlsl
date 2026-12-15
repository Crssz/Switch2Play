// Switch2Play Temporal Optical-Flow Anti-Aliasing (FSR/TAA-Style Video AA, HLSL cs_5_0)
// - Reuses bidirectional optical flow pyramid (zero duplicate flow cost with 2x Frame Gen)
// - 5-tap Sharp Catmull-Rom history reprojection (prevents panning blur)
// - 3x3 YCoCg Variance Clipping + Ray-AABB Clip (anti-ghosting)
// - Forward-backward flow disocclusion rejection + Scene-cut reset + HUD protection

cbuffer TemporalAACB : register(b0) {
    uint2 gSize;         // Native resolution (W, H)
    uint2 gFlowSize;     // Half-res flow texture size (W/2, H/2)
    float gStrength;     // 0.0 .. 1.0 temporal stability strength
    float gSceneCutThr;  // Scene cut MAD threshold
    uint  gHudProtect;   // 1 = protect sharp HUD / instant UI changes
    uint  gResetHistory; // 1 on first frame or mode change
};

SamplerState gLinearClamp : register(s0);

Texture2D<float4> gCurrSpatial : register(t0);
Texture2D<float4> gPrevTaa     : register(t1);
Texture2D<float2> gFlow01      : register(t2); // prev -> curr (in gFlowSize px)
Texture2D<float2> gFlow10      : register(t3); // curr -> prev (in gFlowSize px)
Texture2D<float>  gSceneCut    : register(t4);
Texture2D<float4> gPrevSpatial : register(t5);
RWTexture2D<float4> gOutTaa    : register(u0);

float3 RgbToYCoCg(float3 rgb) {
    float co = rgb.r - rgb.b;
    float t  = rgb.b + 0.5 * co;
    float cg = rgb.g - t;
    float y  = t + 0.5 * cg;
    return float3(y, co, cg);
}

float3 YCoCgToRgb(float3 ycc) {
    float t = ycc.x - 0.5 * ycc.z;
    float g = ycc.z + t;
    float b = t - 0.5 * ycc.y;
    float r = b + ycc.y;
    return saturate(float3(r, g, b));
}

// 5-tap optimized Catmull-Rom (eliminates bilinear blur during camera pans)
float3 SampleHistoryCatmullRom(Texture2D<float4> tex, float2 uv) {
    float2 texSize = float2(gSize);
    float2 invSize = 1.0 / texSize;
    float2 pos = uv * texSize;
    float2 center = floor(pos - 0.5) + 0.5;
    float2 f = pos - center;
    float2 f2 = f * f;
    float2 f3 = f2 * f;

    float2 w0 = f2 - 0.5 * (f3 + f);
    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;
    float2 w3 = 0.5 * (f3 - f2);
    float2 w2 = 1.0 - w0 - w1 - w3;

    float2 w12 = w1 + w2;
    float2 off12 = w2 / max(w12, 1e-5);

    float2 tc0  = (center - 1.0) * invSize;
    float2 tc3  = (center + 2.0) * invSize;
    float2 tc12 = (center + off12) * invSize;

    // 5-tap cross Catmull-Rom (4x faster than 9-tap, nearly identical sharpness)
    float wSum = 0.0;
    float3 acc = float3(0.0, 0.0, 0.0);

    float wA = w12.x * w0.y;
    float wB = w0.x  * w12.y;
    float wC = w12.x * w12.y;
    float wD = w3.x  * w12.y;
    float wE = w12.x * w3.y;

    acc += tex.SampleLevel(gLinearClamp, float2(tc12.x, tc0.y),  0).rgb * wA; wSum += wA;
    acc += tex.SampleLevel(gLinearClamp, float2(tc0.x,  tc12.y), 0).rgb * wB; wSum += wB;
    acc += tex.SampleLevel(gLinearClamp, float2(tc12.x, tc12.y), 0).rgb * wC; wSum += wC;
    acc += tex.SampleLevel(gLinearClamp, float2(tc3.x,  tc12.y), 0).rgb * wD; wSum += wD;
    acc += tex.SampleLevel(gLinearClamp, float2(tc12.x, tc3.y),  0).rgb * wE; wSum += wE;

    return saturate(acc / max(wSum, 1e-5));
}

// Ray-AABB clip from history toward neighborhood center (preserves chroma hue vs naive clamp)
float3 ClipAABB(float3 aabbMin, float3 aabbMax, float3 center, float3 history) {
    float3 pClip = 0.5 * (aabbMax + aabbMin);
    float3 eClip = 0.5 * (aabbMax - aabbMin) + 1e-5;
    float3 vClip = history - pClip;
    float3 vUnit = vClip / eClip;
    float3 aUnit = abs(vUnit);
    float maUnit = max(aUnit.x, max(aUnit.y, aUnit.z));
    if (maUnit > 1.0) {
        return pClip + vClip / maUnit;
    }
    return history;
}

[numthreads(16, 16, 1)]
void cs_temporal_aa(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gSize.x || dtid.y >= gSize.y) return;
    int2 p = int2(dtid.xy);
    int2 mx = int2(gSize) - 1;

    float3 currRgb = gCurrSpatial.Load(int3(p, 0)).rgb;

    if (gResetHistory != 0u || gStrength <= 0.005) {
        gOutTaa[p] = float4(currRgb, 1.0);
        return;
    }

    float sceneMad = gSceneCut.Load(int3(0, 0, 0));
    if (sceneMad > gSceneCutThr) {
        gOutTaa[p] = float4(currRgb, 1.0);
        return;
    }

    float2 invSize = 1.0 / float2(gSize);
    float2 uv = (float2(p) + 0.5) * invSize;

    // 1. Sample backward flow (curr -> prev) and reproject UV
    float2 v10 = gFlow10.SampleLevel(gLinearClamp, uv, 0); // in half-res pixels
    float2 flowUv = v10 / float2(gFlowSize);
    float2 prevUv = uv + flowUv;

    if (prevUv.x < 0.0 || prevUv.x > 1.0 || prevUv.y < 0.0 || prevUv.y > 1.0) {
        gOutTaa[p] = float4(currRgb, 1.0);
        return;
    }

    // 2. Forward-backward flow consistency check (disocclusion rejection)
    float2 v01 = gFlow01.SampleLevel(gLinearClamp, prevUv, 0);
    float fbErr = length(v10 + v01);
    float motionMag = length(v10);
    float disoccConf = saturate(1.0 - max(fbErr - 0.6, 0.0) / (1.8 + 0.25 * motionMag));

    // 3. Gather 3x3 neighborhood in YCoCg for Variance Clipping + Cross/Box AABB
    float3 m1 = float3(0.0, 0.0, 0.0);
    float3 m2 = float3(0.0, 0.0, 0.0);
    float3 boxMin = float3( 10.0,  10.0,  10.0);
    float3 boxMax = float3(-10.0, -10.0, -10.0);
    float3 crossMin = float3( 10.0,  10.0,  10.0);
    float3 crossMax = float3(-10.0, -10.0, -10.0);

    [unroll]
    for (int dy = -1; dy <= 1; ++dy) {
        [unroll]
        for (int dx = -1; dx <= 1; ++dx) {
            float3 sRgb = gCurrSpatial.Load(int3(clamp(p + int2(dx, dy), int2(0, 0), mx), 0)).rgb;
            float3 sYcc = RgbToYCoCg(sRgb);
            m1 += sYcc;
            m2 += sYcc * sYcc;
            boxMin = min(boxMin, sYcc);
            boxMax = max(boxMax, sYcc);
            if (dx == 0 || dy == 0) {
                crossMin = min(crossMin, sYcc);
                crossMax = max(crossMax, sYcc);
            }
        }
    }

    m1 /= 9.0;
    float3 sigma = sqrt(max(m2 / 9.0 - m1 * m1, float3(0.0, 0.0, 0.0)));

    // Rounded AABB (midpoint of 3x3 box and 5-tap cross) intersected with variance box
    float3 roundMin = 0.5 * (boxMin + crossMin);
    float3 roundMax = 0.5 * (boxMax + crossMax);
    float motionFactor = saturate(motionMag / 10.0);
    float gamma = lerp(1.15, 0.72, motionFactor);
    float3 varMin = max(roundMin, m1 - gamma * sigma);
    float3 varMax = min(roundMax, m1 + gamma * sigma);

    // 4. Sample reprojected history with sharp 5-tap Catmull-Rom
    float3 histRgb = SampleHistoryCatmullRom(gPrevTaa, prevUv);
    float3 histYcc = RgbToYCoCg(histRgb);
    float3 currYcc = RgbToYCoCg(currRgb);

    // Clip history to current neighborhood variance AABB
    float3 clippedHistYcc = ClipAABB(varMin, varMax, currYcc, histYcc);

    // Measure how much history had to be clipped (strong indicator of ghosting / fast changes)
    float clipDist = length(histYcc - clippedHistYcc);
    float clipTrust = saturate(1.0 - clipDist * 5.0);

    // 5. Static HUD / UI sudden-change protection
    float hudReject = 1.0;
    if (gHudProtect != 0u) {
        float3 prevRaw = gPrevSpatial.Load(int3(p, 0)).rgb;
        float staticDiff = length(currRgb - prevRaw);
        // If flow is near zero but pixel jumped sharply (animated UI / blinking cursor / subtitles), reject history
        if (motionMag < 0.35 && staticDiff > 0.09) {
            hudReject = saturate(1.0 - (staticDiff - 0.09) * 8.0);
        }
    }

    // 6. Adaptive temporal blend weight (higher on subpixel shimmer, lower on fast pans/disocclusions)
    float maxFeedback = lerp(0.15, 0.72, gStrength);
    float speedAtten = lerp(1.0, 0.55, motionFactor);
    float alpha = maxFeedback * disoccConf * (0.45 + 0.55 * clipTrust) * speedAtten * hudReject;

    float3 finalYcc = lerp(currYcc, clippedHistYcc, saturate(alpha));
    float3 finalRgb = YCoCgToRgb(finalYcc);

    gOutTaa[p] = float4(finalRgb, 1.0);
}
