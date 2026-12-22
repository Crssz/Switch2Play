// Switch2Play DirectX 12 <-> DirectML ONNX Tensor Interop Shaders (cs_5_0)
// Zero-copy conversion between DX12 shared RGBA16F texture and DirectML NCHW tensor buffer
// Supports:
//  - 1-channel Luma (Y) or 3-channel RGB ONNX models (FP16 or FP32 via typed Buffer/RWBuffer)
//  - 1x Native Resolution restoration/AA and 2x Super-Resolution (with optional 2x->1x SSAA resolve)

cbuffer InteropCB : register(b0) {
    uint2 gInSize;      // Input texture (W, H)
    uint2 gModelOutSize;// Tensor output (W*scale, H*scale)
    uint2 gDstTexSize;  // Output texture size (either W,H for 1x/SSAA or 2W,2H for 2x)
    uint  gChannels;    // 1 = Luma (Y), 3 = RGB
    uint  gScale;       // 1 or 2
    float gStrength;    // 0..1 blend with original (for 1:1 AA modes)
    uint  gResolve1x;   // 1 = downsample 2x model output -> 1x SSAA into gDstTexSize
    float2 gPad;
};

SamplerState gLinearClamp : register(s0);

Texture2D<float4>  gSrcTex     : register(t0);
Buffer<float>      gTensorIn   : register(t1);
RWBuffer<float>    gTensorOut  : register(u0);
RWTexture2D<float4> gDstTex    : register(u0);

float3 RgbToYCbCr(float3 rgb) {
    float y  = dot(rgb, float3(0.2126, 0.7152, 0.0722));
    float cb = (rgb.b - y) / 1.8556;
    float cr = (rgb.r - y) / 1.5748;
    return float3(y, cb, cr);
}

float3 YCbCrToRgb(float3 ycc) {
    float r = ycc.x + 1.5748 * ycc.z;
    float g = ycc.x - 0.1873 * ycc.y - 0.4681 * ycc.z;
    float b = ycc.x + 1.8556 * ycc.y;
    return saturate(float3(r, g, b));
}

[numthreads(16, 16, 1)]
void cs_tex_to_nchw(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gInSize.x || dtid.y >= gInSize.y) return;
    float3 rgb = gSrcTex.Load(int3(dtid.xy, 0)).rgb;
    uint idx = dtid.y * gInSize.x + dtid.x;

    if (gChannels == 1u) {
        float y = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        gTensorOut[idx] = saturate(y);
    } else {
        uint plane = gInSize.x * gInSize.y;
        gTensorOut[idx]             = saturate(rgb.r);
        gTensorOut[plane + idx]     = saturate(rgb.g);
        gTensorOut[2u * plane + idx]= saturate(rgb.b);
    }
}

float3 ReadModelPixel(uint x, uint y, uint plane) {
    uint idx = y * gModelOutSize.x + x;
    if (gChannels == 1u) {
        float yVal = saturate(gTensorIn[idx]);
        return float3(yVal, 0.0, 0.0);
    } else {
        float r = gTensorIn[idx];
        float g = gTensorIn[plane + idx];
        float b = gTensorIn[2u * plane + idx];
        return saturate(float3(r, g, b));
    }
}

[numthreads(16, 16, 1)]
void cs_nchw_to_tex(uint3 dtid : SV_DispatchThreadID) {
    if (dtid.x >= gDstTexSize.x || dtid.y >= gDstTexSize.y) return;
    uint plane = gModelOutSize.x * gModelOutSize.y;
    float2 uv = (float2(dtid.xy) + 0.5) / float2(gDstTexSize);
    float3 origRgb = gSrcTex.SampleLevel(gLinearClamp, uv, 0).rgb;

    float3 outRgb = origRgb;

    if (gResolve1x != 0u && gScale >= 2u) {
        // NxN -> 1x SSAA resolve (average the gScale x gScale neural sub-pixels per output pixel)
        uint bx = dtid.x * gScale;
        uint by = dtid.y * gScale;
        uint mx = gModelOutSize.x - 1u;
        uint my = gModelOutSize.y - 1u;
        float3 sum = float3(0.0, 0.0, 0.0);
        for (uint dy = 0u; dy < gScale; ++dy) {
            uint sy = min(by + dy, my);
            for (uint dx = 0u; dx < gScale; ++dx) {
                uint sx = min(bx + dx, mx);
                sum += ReadModelPixel(sx, sy, plane);
            }
        }
        float3 avg = sum / float(gScale * gScale);

        if (gChannels == 1u) {
            float3 ycc = RgbToYCbCr(origRgb);
            ycc.x = lerp(ycc.x, avg.x, gStrength);
            outRgb = YCbCrToRgb(ycc);
        } else {
            outRgb = lerp(origRgb, avg, gStrength);
        }
    } else {
        // Direct 1:1 (either 1x model -> 1x tex, or 2x model -> 2x tex)
        uint mx = gModelOutSize.x - 1u;
        uint my = gModelOutSize.y - 1u;
        float3 mVal = ReadModelPixel(min(dtid.x, mx), min(dtid.y, my), plane);

        if (gChannels == 1u) {
            float3 ycc = RgbToYCbCr(origRgb);
            ycc.x = (gScale == 1u) ? lerp(ycc.x, mVal.x, gStrength) : mVal.x;
            outRgb = YCbCrToRgb(ycc);
        } else {
            outRgb = (gScale == 1u) ? lerp(origRgb, mVal, gStrength) : mVal;
        }
    }

    gDstTex[dtid.xy] = float4(saturate(outRgb), 1.0);
}
