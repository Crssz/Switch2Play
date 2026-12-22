//! `s2p-render`: Vulkan rendering constants, HLSL-matching uniform buffers,
//! SPIR-V validation, and pipeline state machines for Switch2Play 2.0.

pub mod constants;
pub mod shaders;
pub mod state;
pub mod uniforms;

pub use constants::{
    ACQUIRE_TIMEOUT_NS, BINDING_SHIFT_CBUFFER, BINDING_SHIFT_SAMPLER, BINDING_SHIFT_TEXTURE,
    BINDING_SHIFT_UAV, DEFAULT_UBO_ALIGN, FENCE_TIMEOUT_NS, FLOW_LEVELS, MAX_FRAMES_IN_FLIGHT,
    MIN_EXTENT, UBO_FRAME_SLOT_SIZE, UBO_INGEST_SLOT_OFFSET, UBO_INGEST_SLOT_SIZE, UBO_TOTAL_SIZE,
};
pub use shaders::{
    load_spirv_file, required_shader_names, validate_spirv, SpirvError, SpirvHeader,
    REQUIRED_COMPUTE_SHADERS, REQUIRED_GRAPHICS_SHADERS, SPIRV_HEADER_WORDS, SPIRV_MAGIC,
};
pub use state::{
    AccessFlags, BarrierSpec, DeviceHealth, FlowHistory, ImageLayout, OverlayTexState, StageFlags,
    SwapchainState, UboError, UboRing, UboSlot,
};
pub use uniforms::{
    Cmaa2CBData, FrameGenCBData, NeuralCBData, PipelineCBData, TemporalAACBData,
};

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::{align_of, size_of};

    #[test]
    fn uniform_sizes_and_alignments() {
        assert_eq!(size_of::<PipelineCBData>(), 80);
        assert_eq!(align_of::<PipelineCBData>(), 16);
        assert_eq!(size_of::<NeuralCBData>(), 16);
        assert_eq!(align_of::<NeuralCBData>(), 16);
        assert_eq!(size_of::<Cmaa2CBData>(), 16);
        assert_eq!(align_of::<Cmaa2CBData>(), 16);
        assert_eq!(size_of::<TemporalAACBData>(), 32);
        assert_eq!(align_of::<TemporalAACBData>(), 16);
        assert_eq!(size_of::<FrameGenCBData>(), 48);
        assert_eq!(align_of::<FrameGenCBData>(), 16);
    }

    #[test]
    fn binding_shifts_match_cmake() {
        assert_eq!(BINDING_SHIFT_CBUFFER, 0);
        assert_eq!(BINDING_SHIFT_SAMPLER, 8);
        assert_eq!(BINDING_SHIFT_TEXTURE, 16);
        assert_eq!(BINDING_SHIFT_UAV, 32);
    }

    #[test]
    fn spirv_validation_accepts_valid_header() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&SPIRV_MAGIC.to_le_bytes());
        bytes.extend_from_slice(&0x0001_0500u32.to_le_bytes()); // v1.5
        bytes.extend_from_slice(&0x000d_0001u32.to_le_bytes()); // generator
        bytes.extend_from_slice(&42u32.to_le_bytes()); // bound
        bytes.extend_from_slice(&0u32.to_le_bytes()); // schema
        bytes.extend_from_slice(&0x0000_0000u32.to_le_bytes()); // dummy word

        let (hdr, words) = validate_spirv(&bytes).expect("valid SPIR-V header");
        assert_eq!(hdr.magic, SPIRV_MAGIC);
        assert_eq!(hdr.version_major, 1);
        assert_eq!(hdr.version_minor, 5);
        assert_eq!(hdr.bound, 42);
        assert_eq!(words.len(), 6);
    }

    #[test]
    fn spirv_validation_rejects_invalid_inputs() {
        assert!(matches!(validate_spirv(&[]), Err(SpirvError::Empty)));
        assert!(matches!(
            validate_spirv(&[1, 2, 3]),
            Err(SpirvError::UnalignedLength(3))
        ));
        assert!(matches!(
            validate_spirv(&[0u8; 16]),
            Err(SpirvError::TooShort(16))
        ));
        let mut bad = [0u8; 20];
        bad[0..4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
        assert!(matches!(
            validate_spirv(&bad),
            Err(SpirvError::BadMagic(0xdead_beef))
        ));
    }

    #[test]
    fn required_shader_list_is_complete() {
        let names: Vec<&str> = required_shader_names().collect();
        assert_eq!(names.len(), REQUIRED_COMPUTE_SHADERS.len() + REQUIRED_GRAPHICS_SHADERS.len());
        assert!(names.contains(&"cs_convert_input"));
        assert!(names.contains(&"cs_fg_interpolate"));
        assert!(names.contains(&"artcnn_upscale_2x"));
        assert!(names.contains(&"cnn_nat_pass7"));
        assert!(names.contains(&"cnn_crisp_pass7"));
        assert!(names.contains(&"ps_present"));
        assert!(names.contains(&"ps_overlay"));
    }

    #[test]
    fn overlay_war_barrier_transitions() {
        let mut ov = OverlayTexState::new();
        assert_eq!(ov.layout(), ImageLayout::Undefined);

        let b0 = ov.begin_upload();
        assert_eq!(b0.old_layout, ImageLayout::Undefined);
        assert_eq!(b0.new_layout, ImageLayout::TransferDst);
        assert!(b0.src_stage.contains(StageFlags::TOP_OF_PIPE));
        assert!(b0.dst_stage.contains(StageFlags::TRANSFER));
        assert!(b0.dst_access.contains(AccessFlags::TRANSFER_WRITE));

        let b1 = ov.finish_upload();
        assert_eq!(b1.old_layout, ImageLayout::TransferDst);
        assert_eq!(b1.new_layout, ImageLayout::ShaderReadOnly);
        assert!(b1.src_stage.contains(StageFlags::TRANSFER));
        assert!(b1.dst_stage.contains(StageFlags::FRAGMENT_SHADER));
        assert!(b1.dst_access.contains(AccessFlags::SHADER_READ));

        // Second upload MUST synchronize against the previous fragment shader read (WAR hazard).
        let b2 = ov.begin_upload();
        assert_eq!(b2.old_layout, ImageLayout::ShaderReadOnly);
        assert_eq!(b2.new_layout, ImageLayout::TransferDst);
        assert!(b2.src_stage.contains(StageFlags::FRAGMENT_SHADER));
        assert!(b2.src_access.contains(AccessFlags::SHADER_READ));
        assert!(b2.dst_stage.contains(StageFlags::TRANSFER));
        assert!(b2.dst_access.contains(AccessFlags::TRANSFER_WRITE));
    }

    #[test]
    fn flow_history_gating_and_reset() {
        let mut fh = FlowHistory::new();
        assert!(!fh.is_ready());
        assert!(!fh.record_luma_written()); // frame 1: only curr written
        assert_eq!(fh.frames(), 1);
        assert!(fh.record_luma_written()); // frame 2: prev + curr valid
        assert!(fh.is_ready());

        // Toggling flow off must invalidate history so re-enable never reads stale/undef prev.
        fh.on_flow_disabled();
        assert_eq!(fh.frames(), 0);
        assert!(!fh.is_ready());
        assert!(!fh.record_luma_written());
        assert!(fh.record_luma_written());

        fh.reset();
        assert_eq!(fh.frames(), 0);
    }

    #[test]
    fn ubo_ring_slot_partitioning() {
        let (f0_base, f0_size) = UboSlot::Frame0.range();
        let (f1_base, f1_size) = UboSlot::Frame1.range();
        let (in_base, in_size) = UboSlot::Ingest.range();
        assert_eq!(f0_base + f0_size, f1_base);
        assert_eq!(f1_base + f1_size, in_base);
        assert_eq!(in_base + in_size, UBO_TOTAL_SIZE);

        let mut ring = UboRing::new(256);
        ring.begin_slot(UboSlot::Frame0);
        let a = ring.alloc(80).expect("alloc frame0");
        assert_eq!(a, 0);
        let b = ring.alloc(48).expect("alloc frame0 #2");
        assert_eq!(b, 256);

        ring.begin_slot(UboSlot::Frame1);
        let c = ring.alloc(80).expect("alloc frame1");
        assert_eq!(c as usize, f1_base);

        ring.begin_slot(UboSlot::Ingest);
        let d = ring.alloc(80).expect("alloc ingest");
        assert_eq!(d as usize, in_base);

        // Exhausting a frame slot returns an error instead of silently wrapping over live data.
        ring.begin_slot(UboSlot::Frame0);
        let err = ring.alloc(UBO_FRAME_SLOT_SIZE + 1);
        assert!(matches!(err, Err(UboError::SlotExhausted { .. })));
    }

    #[test]
    fn device_health_latches_device_lost() {
        let mut h = DeviceHealth::new();
        assert!(h.ensure_healthy().is_ok());
        h.latch_device_lost("vkQueueSubmit returned VK_ERROR_DEVICE_LOST");
        assert!(h.is_lost());
        assert_eq!(
            h.last_error(),
            Some("vkQueueSubmit returned VK_ERROR_DEVICE_LOST")
        );
        // First failure reason is preserved.
        h.latch_device_lost("secondary error");
        assert_eq!(
            h.last_error(),
            Some("vkQueueSubmit returned VK_ERROR_DEVICE_LOST")
        );
        assert!(h.ensure_healthy().is_err());
    }

    #[test]
    fn swapchain_retries_after_failure_and_detects_format_change() {
        let mut sc = SwapchainState::new(1280, 720);
        assert!(sc.needs_recreate());
        assert!(sc.on_recreate_succeeded(1280, 720, 44)); // B8G8R8A8_UNORM
        assert!(!sc.needs_recreate());

        // Same format resize does not require render pass recreation.
        sc.request_resize(1920, 1080);
        assert!(sc.needs_recreate());
        assert!(!sc.on_recreate_succeeded(1920, 1080, 44));

        // Transient failure leaves swapchain eligible for retry.
        sc.on_out_of_date();
        sc.on_recreate_failed();
        assert!(!sc.active);
        assert!(sc.needs_recreate());

        // Format change signals render pass & graphics pipeline recreation.
        assert!(sc.on_recreate_succeeded(1920, 1080, 37)); // R8G8B8A8_UNORM
    }
}
