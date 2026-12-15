import re
import pathlib

def convert_artcnn_glsl_to_hlsl(glsl_path: pathlib.Path, out_path: pathlib.Path, prefix: str):
    text = glsl_path.read_text(encoding="utf-8")
    blocks = re.split(r'(?=//!DESC\s+)', text)
    passes = [b for b in blocks if b.strip().startswith("//!DESC")]
    assert len(passes) == 8, f"Expected 8 passes, got {len(passes)}"

    out = []
    out.append(f"// Auto-generated HLSL Compute Shaders from MIT-licensed ArtCNN ({glsl_path.name})")
    out.append("// Original Copyright (c) 2024 Joao Chrisostomo, Kacper Michajlow (MIT License)")
    out.append("// Adapted to DirectX 11 HLSL (cs_5_0) for Switch2Play 1:1 Neural SSAA & 2x Neural Upscaling")
    out.append("")
    out.append("cbuffer ArtCnnCB : register(b0) {")
    out.append("    uint2 gSize;      // Input 1x resolution (W, H)")
    out.append("    float gStrength;  // 0..1 blend strength for 1:1 AA")
    out.append("    float gPad;")
    out.append("};")
    out.append("")
    out.append("SamplerState gLinearClamp : register(s0);")
    out.append("Texture2D<float4> gIn0 : register(t0);")
    out.append("Texture2D<float4> gIn1 : register(t1);")
    out.append("RWTexture2D<float4> gOut : register(u0);")
    out.append("")
    out.append("float ArtLuma(float3 rgb) {")
    out.append("    return dot(rgb, float3(0.2126, 0.7152, 0.0722));")
    out.append("}")
    out.append("")
    out.append("float3 ArtRgbToYCbCr(float3 rgb) {")
    out.append("    float y  = dot(rgb, float3(0.2126, 0.7152, 0.0722));")
    out.append("    float cb = (rgb.b - y) / 1.8556;")
    out.append("    float cr = (rgb.r - y) / 1.5748;")
    out.append("    return float3(y, cb, cr);")
    out.append("}")
    out.append("")
    out.append("float3 ArtYCbCrToRgb(float3 ycc) {")
    out.append("    float r = ycc.x + 1.5748 * ycc.z;")
    out.append("    float g = ycc.x - 0.1873 * ycc.y - 0.4681 * ycc.z;")
    out.append("    float b = ycc.x + 1.8556 * ycc.y;")
    out.append("    return saturate(float3(r, g, b));")
    out.append("}")
    out.append("")

    # Shared memory arrays (reused per shader entry point since HLSL compiles each entry independently)
    # Using 8x8 threadgroup -> 10x10 halo tile = 6.4 KB shared memory (fast, well within 32KB limit)
    out.append("groupshared float  gTileLuma[10][10];")
    out.append("groupshared float4 gTileFeat[4][10][10];")
    out.append("")

    v4_init_re = re.compile(r'V4\s+(result\d)\s*=\s*V4\(([^)]+)\);')
    v4_mul_re  = re.compile(r'(result\d)\s*\+=\s*V4\(([^)]+)\)\s*\*\s*(inp_\d+_\d+_\d+);')
    m4_mul_re  = re.compile(r'(result\d)\s*\+=\s*M4\(([^)]+)\)\s*\*\s*(inp_\d+_\d+_\d+);')

    for idx in range(7):
        block = passes[idx]
        lines = block.splitlines()
        desc = lines[0].replace("//!DESC", "").strip()
        has_relu = ("-ReLU" in desc)
        is_first = (idx == 0)
        is_last_conv = (idx == 6)

        out.append(f"// Pass {idx}: {desc}")
        out.append("[numthreads(8, 8, 1)]")
        out.append(f"void {prefix}_pass{idx}(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID, uint3 dtid : SV_DispatchThreadID) {{")
        out.append("    int2 base = int2(gid.xy) * 8;")
        out.append("    int2 mx1 = int2(gSize) - 1;")
        out.append("    int2 mx2 = int2(gSize) * 2 - 1;")

        if is_first:
            out.append("    for (uint ty = gtid.y; ty < 10u; ty += 8u) {")
            out.append("        for (uint tx = gtid.x; tx < 10u; tx += 8u) {")
            out.append("            int2 sp = clamp(base + int2(int(tx), int(ty)) - 1, int2(0, 0), mx1);")
            out.append("            gTileLuma[ty][tx] = ArtLuma(gIn0.Load(int3(sp, 0)).rgb);")
            out.append("        }")
            out.append("    }")
            out.append("    GroupMemoryBarrierWithGroupSync();")
            out.append("    if (dtid.x >= gSize.x || dtid.y >= gSize.y) return;")
            for oy in range(3):
                for ox in range(3):
                    out.append(f"    float inp_0_{ox}_{oy} = gTileLuma[gtid.y + {oy}][gtid.x + {ox}];")
        else:
            out.append("    for (uint ty = gtid.y; ty < 10u; ty += 8u) {")
            out.append("        for (uint tx = gtid.x; tx < 10u; tx += 8u) {")
            out.append("            int2 sp = clamp(base + int2(int(tx), int(ty)) - 1, int2(0, 0), mx1) * 2;")
            if is_last_conv:
                # Residual skip: gIn0 = conv5, gIn1 = conv0
                out.append("            gTileFeat[0][ty][tx] = gIn0.Load(int3(sp + int2(0, 0), 0)) + gIn1.Load(int3(sp + int2(0, 0), 0));")
                out.append("            gTileFeat[1][ty][tx] = gIn0.Load(int3(sp + int2(1, 0), 0)) + gIn1.Load(int3(sp + int2(1, 0), 0));")
                out.append("            gTileFeat[2][ty][tx] = gIn0.Load(int3(sp + int2(0, 1), 0)) + gIn1.Load(int3(sp + int2(0, 1), 0));")
                out.append("            gTileFeat[3][ty][tx] = gIn0.Load(int3(sp + int2(1, 1), 0)) + gIn1.Load(int3(sp + int2(1, 1), 0));")
            else:
                out.append("            gTileFeat[0][ty][tx] = gIn0.Load(int3(sp + int2(0, 0), 0));")
                out.append("            gTileFeat[1][ty][tx] = gIn0.Load(int3(sp + int2(1, 0), 0));")
                out.append("            gTileFeat[2][ty][tx] = gIn0.Load(int3(sp + int2(0, 1), 0));")
                out.append("            gTileFeat[3][ty][tx] = gIn0.Load(int3(sp + int2(1, 1), 0));")
            out.append("        }")
            out.append("    }")
            out.append("    GroupMemoryBarrierWithGroupSync();")
            out.append("    if (dtid.x >= gSize.x || dtid.y >= gSize.y) return;")
            for c in range(4):
                for oy in range(3):
                    for ox in range(3):
                        out.append(f"    float4 inp_{c}_{ox}_{oy} = gTileFeat[{c}][gtid.y + {oy}][gtid.x + {ox}];")

        for line in lines:
            s = line.strip()
            mi = v4_init_re.match(s)
            if mi:
                out.append(f"    float4 {mi.group(1)} = float4({mi.group(2)});")
                continue
            mv = v4_mul_re.match(s)
            if mv:
                out.append(f"    {mv.group(1)} += float4({mv.group(2)}) * {mv.group(3)};")
                continue
            mm = m4_mul_re.match(s)
            if mm:
                out.append(f"    {mm.group(1)} += mul({mm.group(3)}, float4x4({mm.group(2)}));")
                continue

        if is_last_conv:
            out.append("    gOut[dtid.xy] = saturate(result0);")
        else:
            out.append("    int2 ob = int2(dtid.xy) * 2;")
            for r in range(4):
                ox, oy = (r & 1), (r >> 1)
                expr = f"max(result{r}, 0.0)" if has_relu else f"result{r}"
                out.append(f"    gOut[ob + int2({ox}, {oy})] = {expr};")
        out.append("}")
        out.append("")

    # Pass 7A: 1:1 Native Neural SSAA Resolve (2x ArtCNN sub-pixel luma -> crisp anti-aliased 1x RGB)
    out.append("// Pass 7A: 1:1 Native Neural SSAA Resolve (gIn0 = Original RGB, gIn1 = ArtCNN 2x2 sub-pixel Luma)")
    out.append("[numthreads(16, 16, 1)]")
    out.append(f"void {prefix}_resolve_1x(uint3 dtid : SV_DispatchThreadID) {{")
    out.append("    if (dtid.x >= gSize.x || dtid.y >= gSize.y) return;")
    out.append("    int2 p = int2(dtid.xy);")
    out.append("    int2 mx = int2(gSize) - 1;")
    out.append("    float3 origRgb = gIn0.Load(int3(p, 0)).rgb;")
    out.append("    float3 ycc = ArtRgbToYCbCr(origRgb);")
    out.append("    // 4 subpixels (tl, tr, bl, br) at center pixel + gentle Mitchell-style neighbor support")
    out.append("    float4 c  = gIn1.Load(int3(p, 0));")
    out.append("    float4 l  = gIn1.Load(int3(clamp(p + int2(-1, 0), 0, mx), 0));")
    out.append("    float4 r  = gIn1.Load(int3(clamp(p + int2( 1, 0), 0, mx), 0));")
    out.append("    float4 t  = gIn1.Load(int3(clamp(p + int2( 0,-1), 0, mx), 0));")
    out.append("    float4 b  = gIn1.Load(int3(clamp(p + int2( 0, 1), 0, mx), 0));")
    out.append("    float yCenter = 0.25 * (c.x + c.y + c.z + c.w);")
    out.append("    float yRing   = 0.125 * ((l.y + l.w) + (r.x + r.z) + (t.z + t.w) + (b.x + b.y));")
    out.append("    // Subtle anti-aliased SSAA resolve preserving fine detail")
    out.append("    float yNew = saturate(0.84 * yCenter + 0.16 * yRing);")
    out.append("    ycc.x = lerp(ycc.x, yNew, gStrength);")
    out.append("    gOut[p] = float4(ArtYCbCrToRgb(ycc), 1.0);")
    out.append("}")
    out.append("")

    # Pass 7B: 2x Neural Upscale Depth-To-Space (gIn0 = Original 1x RGB, gIn1 = ArtCNN 2x2 sub-pixel Luma -> 2x RGB)
    out.append("// Pass 7B: 2x Neural Upscale (Depth-To-Space Luma + Catmull-Rom Chroma -> 2W x 2H RGB)")
    out.append("float3 SampleChromaCatmullRom(float2 uv) {")
    out.append("    float2 sz = float2(gSize);")
    out.append("    float2 invSz = 1.0 / sz;")
    out.append("    float2 pos = uv * sz;")
    out.append("    float2 center = floor(pos - 0.5) + 0.5;")
    out.append("    float2 f = pos - center;")
    out.append("    float2 f2 = f * f;")
    out.append("    float2 f3 = f2 * f;")
    out.append("    float2 w0 = f2 - 0.5 * (f3 + f);")
    out.append("    float2 w1 = 1.5 * f3 - 2.5 * f2 + 1.0;")
    out.append("    float2 w3 = 0.5 * (f3 - f2);")
    out.append("    float2 w2 = 1.0 - w0 - w1 - w3;")
    out.append("    float2 s0 = w1 + w2;")
    out.append("    float2 f0 = w2 / max(s0, 1e-5);")
    out.append("    float2 t0 = (center - 1.0) * invSz;")
    out.append("    float2 t1 = (center + f0) * invSz;")
    out.append("    float2 t2 = (center + 2.0) * invSz;")
    out.append("    return saturate(")
    out.append("        (gIn0.SampleLevel(gLinearClamp, float2(t0.x, t0.y), 0).rgb * w0.x +")
    out.append("         gIn0.SampleLevel(gLinearClamp, float2(t1.x, t0.y), 0).rgb * s0.x +")
    out.append("         gIn0.SampleLevel(gLinearClamp, float2(t2.x, t0.y), 0).rgb * w3.x) * w0.y +")
    out.append("        (gIn0.SampleLevel(gLinearClamp, float2(t0.x, t1.y), 0).rgb * w0.x +")
    out.append("         gIn0.SampleLevel(gLinearClamp, float2(t1.x, t1.y), 0).rgb * s0.x +")
    out.append("         gIn0.SampleLevel(gLinearClamp, float2(t2.x, t1.y), 0).rgb * w3.x) * s0.y +")
    out.append("        (gIn0.SampleLevel(gLinearClamp, float2(t0.x, t2.y), 0).rgb * w0.x +")
    out.append("         gIn0.SampleLevel(gLinearClamp, float2(t1.x, t2.y), 0).rgb * s0.x +")
    out.append("         gIn0.SampleLevel(gLinearClamp, float2(t2.x, t2.y), 0).rgb * w3.x) * w3.y);")
    out.append("}")
    out.append("")
    out.append("[numthreads(16, 16, 1)]")
    out.append(f"void {prefix}_upscale_2x(uint3 dtid : SV_DispatchThreadID) {{")
    out.append("    uint2 outSz = gSize * 2u;")
    out.append("    if (dtid.x >= outSz.x || dtid.y >= outSz.y) return;")
    out.append("    int2 srcP = int2(dtid.xy >> 1);")
    out.append("    uint subIdx = ((dtid.y & 1u) << 1) | (dtid.x & 1u);")
    out.append("    float4 subLuma = gIn1.Load(int3(srcP, 0));")
    out.append("    float ySr = (subIdx == 0u) ? subLuma.x : (subIdx == 1u ? subLuma.y : (subIdx == 2u ? subLuma.z : subLuma.w));")
    out.append("    float2 uv = (float2(dtid.xy) + 0.5) / float2(outSz);")
    out.append("    float3 baseRgb = SampleChromaCatmullRom(uv);")
    out.append("    float3 ycc = ArtRgbToYCbCr(baseRgb);")
    out.append("    ycc.x = saturate(ySr);")
    out.append("    gOut[dtid.xy] = float4(ArtYCbCrToRgb(ycc), 1.0);")
    out.append("}")

    out_path.write_text("\n".join(out) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(out)} lines)")

if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    convert_artcnn_glsl_to_hlsl(
        root / "third_party" / "artcnn" / "ArtCNN_C4F16_DN.glsl",
        root / "shaders" / "artcnn_dn.hlsl",
        "artcnn"
    )
