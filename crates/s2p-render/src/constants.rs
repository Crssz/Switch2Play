//! Core Vulkan renderer constants, timeouts, descriptor binding shifts, and UBO layout.

/// Timeout for `vkWaitForFences` calls (2 seconds in nanoseconds).
pub const FENCE_TIMEOUT_NS: u64 = 2_000_000_000;

/// Timeout for `vkAcquireNextImageKHR` calls (1 second in nanoseconds).
pub const ACQUIRE_TIMEOUT_NS: u64 = 1_000_000_000;

/// Number of CPU/GPU frames allowed in flight simultaneously.
pub const MAX_FRAMES_IN_FLIGHT: usize = 2;

/// Number of pyramid levels used by the optical flow estimator.
pub const FLOW_LEVELS: usize = 4;

/// Minimum swapchain / render-target extent in pixels.
pub const MIN_EXTENT: u32 = 16;

/// Fallback uniform buffer alignment in bytes when device limits are smaller.
pub const DEFAULT_UBO_ALIGN: usize = 256;

/// HLSL-to-SPIR-V descriptor binding shift for constant buffers (`register(bN)`).
/// Matches `--shift-cbuffer-binding 0` in `CMakeLists.txt`.
pub const BINDING_SHIFT_CBUFFER: u32 = 0;

/// HLSL-to-SPIR-V descriptor binding shift for samplers (`register(sN)`).
/// Matches `--shift-sampler-binding 8` in `CMakeLists.txt`.
pub const BINDING_SHIFT_SAMPLER: u32 = 8;

/// HLSL-to-SPIR-V descriptor binding shift for sampled textures (`register(tN)`).
/// Matches `--shift-texture-binding 16` in `CMakeLists.txt`.
pub const BINDING_SHIFT_TEXTURE: u32 = 16;

/// HLSL-to-SPIR-V descriptor binding shift for storage images/UAVs (`register(uN)`).
/// Matches `--shift-uav-binding 32` in `CMakeLists.txt`.
pub const BINDING_SHIFT_UAV: u32 = 32;

/// Total size of the partitioned uniform buffer ring (1 MiB).
pub const UBO_TOTAL_SIZE: usize = 1024 * 1024;

/// Size reserved for each in-flight present frame's UBO slice (256 KiB).
pub const UBO_FRAME_SLOT_SIZE: usize = 256 * 1024;

/// Byte offset where the ingest command buffer's UBO slice begins.
pub const UBO_INGEST_SLOT_OFFSET: usize = MAX_FRAMES_IN_FLIGHT * UBO_FRAME_SLOT_SIZE;

/// Size reserved for the ingest command buffer's UBO slice (512 KiB).
pub const UBO_INGEST_SLOT_SIZE: usize = UBO_TOTAL_SIZE - UBO_INGEST_SLOT_OFFSET;
