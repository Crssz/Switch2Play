//! Render pipeline state machines enforcing v1.1.0 correctness invariants by construction.

use std::fmt;

use crate::constants::{
    DEFAULT_UBO_ALIGN, UBO_FRAME_SLOT_SIZE, UBO_INGEST_SLOT_OFFSET, UBO_INGEST_SLOT_SIZE,
    UBO_TOTAL_SIZE,
};

/// Tracked Vulkan-equivalent image layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ImageLayout {
    Undefined,
    TransferSrc,
    TransferDst,
    ShaderReadOnly,
    General,
}

/// Pipeline stage bitmask (subset mirroring `VkPipelineStageFlagBits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StageFlags(pub u32);

impl StageFlags {
    pub const TOP_OF_PIPE: Self = Self(1 << 0);
    pub const TRANSFER: Self = Self(1 << 1);
    pub const FRAGMENT_SHADER: Self = Self(1 << 2);
    pub const COMPUTE_SHADER: Self = Self(1 << 3);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Memory access bitmask (subset mirroring `VkAccessFlagBits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessFlags(pub u32);

impl AccessFlags {
    pub const NONE: Self = Self(0);
    pub const TRANSFER_WRITE: Self = Self(1 << 0);
    pub const SHADER_READ: Self = Self(1 << 1);
    pub const SHADER_WRITE: Self = Self(1 << 2);

    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }
}

/// Description of an image memory barrier emitted by a state transition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BarrierSpec {
    pub old_layout: ImageLayout,
    pub new_layout: ImageLayout,
    pub src_stage: StageFlags,
    pub dst_stage: StageFlags,
    pub src_access: AccessFlags,
    pub dst_access: AccessFlags,
}

/// Tracks the shared overlay texture layout and enforces proper WAR synchronization
/// before each staging upload (fix for v1.1.0 bug #8).
#[derive(Clone, Copy, Debug)]
pub struct OverlayTexState {
    layout: ImageLayout,
}

impl Default for OverlayTexState {
    fn default() -> Self {
        Self::new()
    }
}

impl OverlayTexState {
    pub const fn new() -> Self {
        Self {
            layout: ImageLayout::Undefined,
        }
    }

    pub const fn layout(&self) -> ImageLayout {
        self.layout
    }

    /// Resets layout tracking when the underlying texture is recreated.
    pub fn reset(&mut self) {
        self.layout = ImageLayout::Undefined;
    }

    /// Emits the barrier required before copying overlay staging bytes into the texture.
    ///
    /// When the texture was previously sampled (`ShaderReadOnly`), the source stage waits on
    /// `FRAGMENT_SHADER` (`SHADER_READ`) so frame N+1 never overwrites frame N's overlay in flight.
    pub fn begin_upload(&mut self) -> BarrierSpec {
        let old = self.layout;
        let (src_stage, src_access) = match old {
            ImageLayout::ShaderReadOnly => (StageFlags::FRAGMENT_SHADER, AccessFlags::SHADER_READ),
            ImageLayout::TransferDst => (StageFlags::TRANSFER, AccessFlags::TRANSFER_WRITE),
            ImageLayout::General => (StageFlags::COMPUTE_SHADER, AccessFlags::SHADER_WRITE),
            ImageLayout::Undefined | ImageLayout::TransferSrc => {
                (StageFlags::TOP_OF_PIPE, AccessFlags::NONE)
            }
        };
        self.layout = ImageLayout::TransferDst;
        BarrierSpec {
            old_layout: old,
            new_layout: ImageLayout::TransferDst,
            src_stage,
            dst_stage: StageFlags::TRANSFER,
            src_access,
            dst_access: AccessFlags::TRANSFER_WRITE,
        }
    }

    /// Emits the barrier transitioning the uploaded overlay texture for fragment sampling.
    pub fn finish_upload(&mut self) -> BarrierSpec {
        let old = self.layout;
        let (src_stage, src_access) = match old {
            ImageLayout::TransferDst => (StageFlags::TRANSFER, AccessFlags::TRANSFER_WRITE),
            ImageLayout::General => (StageFlags::COMPUTE_SHADER, AccessFlags::SHADER_WRITE),
            _ => (StageFlags::TOP_OF_PIPE, AccessFlags::NONE),
        };
        self.layout = ImageLayout::ShaderReadOnly;
        BarrierSpec {
            old_layout: old,
            new_layout: ImageLayout::ShaderReadOnly,
            src_stage,
            dst_stage: StageFlags::FRAGMENT_SHADER,
            src_access,
            dst_access: AccessFlags::SHADER_READ,
        }
    }
}

/// Tracks optical-flow luma pyramid validity so `fgLuma_[prev]` is never read uninitialized
/// or stale after TAA/FrameGen is toggled or input resolution changes (fix for v1.1.0 bug #9).
#[derive(Clone, Copy, Debug, Default)]
pub struct FlowHistory {
    flow_frames: u32,
}

impl FlowHistory {
    pub const fn new() -> Self {
        Self { flow_frames: 0 }
    }

    /// Number of consecutive frames with valid luma pyramids recorded.
    pub const fn frames(&self) -> u32 {
        self.flow_frames
    }

    /// Returns `true` when both previous and current luma pyramids are populated.
    pub const fn is_ready(&self) -> bool {
        self.flow_frames >= 2
    }

    /// Clears flow history on signal loss, resolution change, or pipeline reset.
    pub fn reset(&mut self) {
        self.flow_frames = 0;
    }

    /// Clears flow history when both Temporal AA and Frame Generation are disabled.
    pub fn on_flow_disabled(&mut self) {
        self.flow_frames = 0;
    }

    /// Records that the current frame's luma pyramid has been written and returns whether
    /// bidirectional optical flow and scene-cut detection may run on this frame.
    pub fn record_luma_written(&mut self) -> bool {
        self.flow_frames = self.flow_frames.saturating_add(1);
        self.is_ready()
    }
}

/// Partitioned uniform buffer slot matching `frames_[0]`, `frames_[1]`, and `ingestCmdBuf_`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UboSlot {
    Frame0,
    Frame1,
    Ingest,
}

impl UboSlot {
    /// Returns `(base_offset, size)` within the shared 1 MiB UBO buffer.
    pub const fn range(self) -> (usize, usize) {
        match self {
            UboSlot::Frame0 => (0, UBO_FRAME_SLOT_SIZE),
            UboSlot::Frame1 => (UBO_FRAME_SLOT_SIZE, UBO_FRAME_SLOT_SIZE),
            UboSlot::Ingest => (UBO_INGEST_SLOT_OFFSET, UBO_INGEST_SLOT_SIZE),
        }
    }
}

/// Errors returned by [`UboRing::alloc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UboError {
    ZeroAlignment,
    SlotExhausted {
        used: usize,
        requested: usize,
        capacity: usize,
    },
}

impl fmt::Display for UboError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            UboError::ZeroAlignment => write!(f, "UBO alignment must be greater than zero"),
            UboError::SlotExhausted {
                used,
                requested,
                capacity,
            } => write!(
                f,
                "UBO slot exhausted ({used} used + {requested} requested > {capacity} bytes)"
            ),
        }
    }
}

impl std::error::Error for UboError {}

/// Slot-partitioned uniform buffer allocator preventing cross-frame overwrites (fix for bug #42).
#[derive(Clone, Copy, Debug)]
pub struct UboRing {
    total_size: usize,
    align: usize,
    slot: UboSlot,
    slot_base: usize,
    slot_limit: usize,
    offset: usize,
}

impl Default for UboRing {
    fn default() -> Self {
        Self::new(DEFAULT_UBO_ALIGN)
    }
}

impl UboRing {
    pub fn new(min_align: usize) -> Self {
        let align = min_align.max(16);
        let (base, size) = UboSlot::Ingest.range();
        Self {
            total_size: UBO_TOTAL_SIZE,
            align,
            slot: UboSlot::Ingest,
            slot_base: base,
            slot_limit: base + size,
            offset: base,
        }
    }

    pub const fn total_size(&self) -> usize {
        self.total_size
    }

    pub const fn active_slot(&self) -> UboSlot {
        self.slot
    }

    pub const fn used(&self) -> usize {
        self.offset - self.slot_base
    }

    pub const fn capacity(&self) -> usize {
        self.slot_limit - self.slot_base
    }

    /// Resets the write cursor to the beginning of `slot` (call after waiting on that slot's fence).
    pub fn begin_slot(&mut self, slot: UboSlot) {
        let (base, size) = slot.range();
        self.slot = slot;
        self.slot_base = base;
        self.slot_limit = base + size;
        self.offset = base;
    }

    /// Allocates an aligned slice inside the active slot and returns its buffer byte offset.
    pub fn alloc(&mut self, size: usize) -> Result<u32, UboError> {
        if self.align == 0 {
            return Err(UboError::ZeroAlignment);
        }
        let aligned = size
            .checked_add(self.align - 1)
            .map(|v| (v / self.align) * self.align)
            .ok_or(UboError::SlotExhausted {
                used: self.used(),
                requested: size,
                capacity: self.capacity(),
            })?;
        let next = self.offset.checked_add(aligned).ok_or(UboError::SlotExhausted {
            used: self.used(),
            requested: aligned,
            capacity: self.capacity(),
        })?;
        if next > self.slot_limit {
            return Err(UboError::SlotExhausted {
                used: self.used(),
                requested: aligned,
                capacity: self.capacity(),
            });
        }
        let off = self.offset as u32;
        self.offset = next;
        Ok(off)
    }
}

/// Latches `VK_ERROR_DEVICE_LOST` so subsequent renderer calls short-circuit cleanly.
#[derive(Clone, Debug, Default)]
pub struct DeviceHealth {
    device_lost: bool,
    last_error: Option<String>,
}

impl DeviceHealth {
    pub const fn new() -> Self {
        Self {
            device_lost: false,
            last_error: None,
        }
    }

    pub const fn is_lost(&self) -> bool {
        self.device_lost
    }

    pub fn last_error(&self) -> Option<&str> {
        self.last_error.as_deref()
    }

    pub fn latch_device_lost(&mut self, reason: impl Into<String>) {
        if !self.device_lost {
            self.device_lost = true;
            self.last_error = Some(reason.into());
        }
    }

    pub fn ensure_healthy(&self) -> Result<(), &str> {
        if self.device_lost {
            Err(self.last_error.as_deref().unwrap_or("Vulkan device lost"))
        } else {
            Ok(())
        }
    }
}

/// Tracks swapchain lifecycle, retry-on-failure, and render-pass format matching
/// (fixes for v1.1.0 bugs #21 and #41).
#[derive(Clone, Copy, Debug)]
pub struct SwapchainState {
    pub active: bool,
    pub pending_resize: bool,
    pub width: u32,
    pub height: u32,
    pub swap_format: u32,
    pub render_pass_format: Option<u32>,
}

impl Default for SwapchainState {
    fn default() -> Self {
        Self::new(0, 0)
    }
}

impl SwapchainState {
    pub const fn new(width: u32, height: u32) -> Self {
        Self {
            active: false,
            pending_resize: true,
            width,
            height,
            swap_format: 0,
            render_pass_format: None,
        }
    }

    /// Returns `true` when the swapchain must be created or recreated before presenting.
    pub const fn needs_recreate(&self) -> bool {
        !self.active || self.pending_resize
    }

    pub fn request_resize(&mut self, width: u32, height: u32) {
        if width != self.width || height != self.height {
            self.width = width;
            self.height = height;
            self.pending_resize = true;
        }
    }

    pub fn on_out_of_date(&mut self) {
        self.pending_resize = true;
    }

    /// Marks the swapchain inactive while keeping `pending_resize = true` so subsequent frames retry.
    pub fn on_recreate_failed(&mut self) {
        self.active = false;
        self.pending_resize = true;
    }

    /// Records a successful swapchain creation and returns `true` if the render pass
    /// (and graphics pipelines) must be recreated because the attachment format changed.
    pub fn on_recreate_succeeded(&mut self, width: u32, height: u32, format: u32) -> bool {
        let format_changed = match self.render_pass_format {
            Some(prev) => prev != format,
            None => true,
        };
        self.active = true;
        self.pending_resize = false;
        self.width = width;
        self.height = height;
        self.swap_format = format;
        self.render_pass_format = Some(format);
        format_changed
    }
}
