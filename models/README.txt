Switch2Play DirectML ONNX AI Models Folder
==========================================

Drop any 1x (Native AA / Restoration) or 2x (Super-Resolution) NCHW .onnx model here!
Switch2Play auto-detects:
  - 1-channel (Luma Y) or 3-channel (RGB) models
  - FP16 or FP32 tensor precision
  - 1x Native Resolution or 2x Super-Resolution scale factor

Bundled MIT-licensed starter models (ArtCNN v1.6.2 by Joao Chrisostomo):
  - ArtCNN_C4F32_DN.onnx       (Fast 32-ch Denoise/Deblur 2x / 1x SSAA)
  - ArtCNN_R8F64.onnx          (Deep 8-block 64-ch Residual CNN 2x / 1x SSAA)
  - ArtCNN_R8F64_JPEG444.onnx  (Deep 8-block 64-ch 1:1 Native Restoration)

Recommended community game-AA / super-resolution ONNX models you can also drop in:
  - SPAN (2x / 1x) FP16 ONNX (OpenModelDB)
  - SRVGGNetCompact / Real-ESRGAN Compact FP16 ONNX
  - PLKSR / OmniSR FP16 ONNX
