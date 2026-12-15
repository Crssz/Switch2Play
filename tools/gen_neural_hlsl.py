import re
import pathlib

def convert_glsl_to_hlsl(glsl_path: pathlib.Path, out_path: pathlib.Path, prefix: str):
    text = glsl_path.read_text(encoding="utf-8")
    # Split passes by //!DESC
    blocks = re.split(r'(?=//!DESC\s+)', text)
    passes = [b for b in blocks if b.strip().startswith("//!DESC")]
    assert len(passes) == 8, f"Expected 8 passes, got {len(passes)}"

    out = []
    out.append("// Auto-generated HLSL Compute Shaders from MIT-licensed Anime4K v4.0 Restore CNN")
    out.append("// Original Copyright (c) 2019-2021 bloc97 (MIT License)")
    out.append("// Adapted to DirectX 11 HLSL Compute Shaders (cs_5_0) for Switch2Play 1:1 AI Native AA")
    out.append("")
    out.append("cbuffer NeuralCB : register(b0) {")
    out.append("    uint2 gSize;")
    out.append("    float gStrength;")
    out.append("    float gPad;")
    out.append("};")
    out.append("")
    out.append("Texture2D<float4> gIn0 : register(t0);")
    out.append("Texture2D<float4> gIn1 : register(t1);")
    out.append("Texture2D<float4> gIn2 : register(t2);")
    out.append("Texture2D<float4> gIn3 : register(t3);")
    out.append("Texture2D<float4> gIn4 : register(t4);")
    out.append("Texture2D<float4> gIn5 : register(t5);")
    out.append("Texture2D<float4> gIn6 : register(t6);")
    out.append("Texture2D<float4> gIn7 : register(t7);")
    out.append("RWTexture2D<float4> gOut : register(u0);")
    out.append("")
    out.append("float4 LoadClamped(Texture2D<float4> tex, int2 p) {")
    out.append("    int2 c = clamp(p, int2(0, 0), int2(gSize) - int2(1, 1));")
    out.append("    return tex.Load(int3(c, 0));")
    out.append("}")
    out.append("")

    mat_re = re.compile(r'mat4\(([^)]+)\)\s*\*\s*([a-zA-Z0-9_]+(?:\([^)]*\))?)')
    vec_re = re.compile(r'vec4\(([^)]+)\)')

    for idx, block in enumerate(passes):
        lines = block.splitlines()
        desc = lines[0].replace("//!DESC", "").strip()
        is_first = (idx == 0)
        is_last = (idx == len(passes) - 1)

        out.append(f"// Pass {idx}: {desc}")
        out.append("[numthreads(8, 8, 1)]")
        out.append(f"void {prefix}_pass{idx}(uint3 dtid : SV_DispatchThreadID) {{")
        out.append("    if (dtid.x >= gSize.x || dtid.y >= gSize.y) return;")
        out.append("    int2 p = int2(dtid.xy);")

        if is_first:
            # 3x3 on gIn0 (MAIN), rgb only (a=0 in conv mat)
            out.append("    float4 s[9];")
            offsets = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)]
            for k, (ox, oy) in enumerate(offsets):
                out.append(f"    s[{k}] = LoadClamped(gIn0, p + int2({ox}, {oy}));")
            off_map = {f"go_0({ox}.0, {oy}.0)": f"s[{k}]" for k, (ox, oy) in enumerate(offsets)}
        elif not is_last:
            # 3x3 on gIn0 with CReLU (go_0 = max(v,0), go_1 = max(-v,0))
            out.append("    float4 p0[9];")
            out.append("    float4 p1[9];")
            offsets = [(-1,-1),(-1,0),(-1,1),(0,-1),(0,0),(0,1),(1,-1),(1,0),(1,1)]
            for k, (ox, oy) in enumerate(offsets):
                out.append(f"    {{ float4 v = LoadClamped(gIn0, p + int2({ox}, {oy})); p0[{k}] = max(v, 0.0); p1[{k}] = max(-v, 0.0); }}")
            off_map = {}
            for k, (ox, oy) in enumerate(offsets):
                off_map[f"go_0({ox}.0, {oy}.0)"] = f"p0[{k}]"
                off_map[f"go_1({ox}.0, {oy}.0)"] = f"p1[{k}]"
        else:
            # Last pass: 1x1 dense concat from gIn1..gIn7 + residual add to gIn0 (MAIN)
            out.append("    float4 baseCol = gIn0.Load(int3(p, 0));")
            off_map = {}
            for t in range(7):
                out.append(f"    float4 f{t} = gIn{t+1}.Load(int3(p, 0));")
                off_map[f"g_{2*t}"] = f"max(f{t}, 0.0)"
                off_map[f"g_{2*t+1}"] = f"max(-f{t}, 0.0)"

        out.append("    float4 result = float4(0.0, 0.0, 0.0, 0.0);")
        for line in lines:
            s = line.strip()
            if s.startswith("vec4 result =") or s.startswith("result +="):
                m = mat_re.search(s)
                if m:
                    nums = m.group(1)
                    arg = m.group(2)
                    hlsl_arg = off_map[arg]
                    # GLSL col-major mat4 * vec4 == HLSL mul(vec4, float4x4) with same 16 numbers!
                    out.append(f"    result += mul({hlsl_arg}, float4x4({nums}));")
                else:
                    mv = vec_re.search(s)
                    if mv:
                        out.append(f"    result += float4({mv.group(1)});")

        if is_last:
            out.append("    float3 outRgb = saturate(baseCol.rgb + result.rgb * gStrength);")
            out.append("    gOut[p] = float4(outRgb, 1.0);")
        else:
            out.append("    gOut[p] = result;")
        out.append("}")
        out.append("")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(out), encoding="utf-8")
    print(f"Generated {out_path} ({len(out)} lines)")

if __name__ == "__main__":
    root = pathlib.Path(__file__).resolve().parent.parent
    convert_glsl_to_hlsl(
        root / "third_party/anime4k/Anime4K_Restore_CNN_Soft_M.glsl",
        root / "shaders/neural_aa_natural.hlsl",
        "cnn_nat"
    )
    convert_glsl_to_hlsl(
        root / "third_party/anime4k/Anime4K_Restore_CNN_M.glsl",
        root / "shaders/neural_aa_crisp.hlsl",
        "cnn_crisp"
    )
