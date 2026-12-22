//! `#[repr(C, align(16))]` constant buffer definitions matching HLSL shaders.
//!
//! Layout and size match the C++ renderer (`src/vk_renderer.cpp`) and HLSL cbuffers in:
//! - `shaders/pipeline.hlsl` (`PipelineCB`)
//! - `shaders/cmaa2.hlsl` (`Cmaa2CB`)
//! - `shaders/temporal_aa.hlsl` (`TemporalAACB`)
//! - `shaders/framegen.hlsl` (`FrameGenCB`)

/// Constant buffer matching `PipelineCB` in `shaders/pipeline.hlsl` (80 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PipelineCBData {
    pub in_size: [u32; 2],
    pub out_size: [u32; 2],
    pub format: u32,
    pub color_range: u32,
    pub hdr_tonemap: u32,
    pub rcas_sharpness: f32,
    pub upscaler: u32,
    pub split_compare: u32,
    pub split_pos: f32,
    pub guided_chroma: u32,
    pub dst_rect: [f32; 4],
    pub deband_strength: f32,
    pub frame_idx: u32,
    pub pad1: [f32; 2],
}

/// Constant buffer for ArtCNN / Anime4K neural passes (16 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct NeuralCBData {
    pub size: [u32; 2],
    pub strength: f32,
    pub pad: f32,
}

/// Constant buffer matching `Cmaa2CB` in `shaders/cmaa2.hlsl` (16 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cmaa2CBData {
    pub size: [u32; 2],
    pub edge_threshold: f32,
    pub local_contrast: f32,
}

/// Constant buffer matching `TemporalAACB` in `shaders/temporal_aa.hlsl` (32 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct TemporalAACBData {
    pub size: [u32; 2],
    pub flow_size: [u32; 2],
    pub strength: f32,
    pub scene_cut_thr: f32,
    pub hud_protect: u32,
    pub reset_history: u32,
}

/// Constant buffer matching `FrameGenCB` in `shaders/framegen.hlsl` (48 bytes).
#[repr(C, align(16))]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FrameGenCBData {
    pub src_size: [u32; 2],
    pub dst_size: [u32; 2],
    pub has_coarse: u32,
    pub hud_protect: u32,
    pub alpha: f32,
    pub smoothness: f32,
    pub scene_cut_thr: f32,
    pub max_flow_px: f32,
    pub pad: [f32; 2],
}

const _: () = assert!(core::mem::size_of::<PipelineCBData>() == 80);
const _: () = assert!(core::mem::align_of::<PipelineCBData>() == 16);
const _: () = assert!(core::mem::size_of::<NeuralCBData>() == 16);
const _: () = assert!(core::mem::align_of::<NeuralCBData>() == 16);
const _: () = assert!(core::mem::size_of::<Cmaa2CBData>() == 16);
const _: () = assert!(core::mem::align_of::<Cmaa2CBData>() == 16);
const _: () = assert!(core::mem::size_of::<TemporalAACBData>() == 32);
const _: () = assert!(core::mem::align_of::<TemporalAACBData>() == 16);
const _: () = assert!(core::mem::size_of::<FrameGenCBData>() == 48);
const _: () = assert!(core::mem::align_of::<FrameGenCBData>() == 16);
