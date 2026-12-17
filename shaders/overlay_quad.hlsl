// Fullscreen alpha-blended UI overlay quad for Linux Vulkan renderer
SamplerState gLinearClamp : register(s0);
Texture2D<float4> gOverlayTex : register(t0);

struct VSOut {
    float4 pos : SV_Position;
    float2 uv  : TEXCOORD0;
};

VSOut vs_overlay(uint vid : SV_VertexID) {
    VSOut o;
    float2 p = float2((vid == 1) ? 3.0 : -1.0, (vid == 2) ? -3.0 : 1.0);
    o.pos = float4(p, 0.0, 1.0);
    o.uv  = float2((vid == 1) ? 2.0 : 0.0, (vid == 2) ? 2.0 : 0.0);
    return o;
}

float4 ps_overlay(VSOut inp) : SV_Target {
    return gOverlayTex.SampleLevel(gLinearClamp, inp.uv, 0);
}
