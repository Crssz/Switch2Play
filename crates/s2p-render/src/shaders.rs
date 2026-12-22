//! Safe SPIR-V loader, header validator, and required shader manifest.

use std::fmt;
use std::fs;
use std::io;
use std::path::Path;

/// Standard little-endian SPIR-V magic number.
pub const SPIRV_MAGIC: u32 = 0x0723_0203;

/// Minimum SPIR-V header length in 32-bit words (20 bytes).
pub const SPIRV_HEADER_WORDS: usize = 5;

/// All compute shader entry names compiled to `shaders_spv/<name>.spv`.
pub const REQUIRED_COMPUTE_SHADERS: &[&str] = &[
    "cs_convert_input",
    "cs_deband",
    "cs_smaa_edges",
    "cs_smaa_weights",
    "cs_smaa_blend",
    "cs_upscale",
    "cs_rcas",
    "cs_cmaa2_edges",
    "cs_cmaa2_blend",
    "cs_temporal_aa",
    "artcnn_pass0",
    "artcnn_pass1",
    "artcnn_pass2",
    "artcnn_pass3",
    "artcnn_pass4",
    "artcnn_pass5",
    "artcnn_pass6",
    "artcnn_resolve_1x",
    "artcnn_upscale_2x",
    "cnn_nat_pass0",
    "cnn_nat_pass1",
    "cnn_nat_pass2",
    "cnn_nat_pass3",
    "cnn_nat_pass4",
    "cnn_nat_pass5",
    "cnn_nat_pass6",
    "cnn_nat_pass7",
    "cnn_crisp_pass0",
    "cnn_crisp_pass1",
    "cnn_crisp_pass2",
    "cnn_crisp_pass3",
    "cnn_crisp_pass4",
    "cnn_crisp_pass5",
    "cnn_crisp_pass6",
    "cnn_crisp_pass7",
    "cs_fg_luma_mip0",
    "cs_fg_downsample",
    "cs_fg_flow_level",
    "cs_fg_flow_smooth",
    "cs_fg_scene_cut",
    "cs_fg_interpolate",
];

/// All graphics shader entry names compiled to `shaders_spv/<name>.spv`.
pub const REQUIRED_GRAPHICS_SHADERS: &[&str] = &[
    "vs_present",
    "ps_present",
    "vs_overlay",
    "ps_overlay",
];

/// Returns an iterator over every required shader entry name (compute + graphics).
pub fn required_shader_names() -> impl Iterator<Item = &'static str> {
    REQUIRED_COMPUTE_SHADERS
        .iter()
        .chain(REQUIRED_GRAPHICS_SHADERS.iter())
        .copied()
}

/// Parsed 5-word SPIR-V module header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpirvHeader {
    pub magic: u32,
    pub version_major: u8,
    pub version_minor: u8,
    pub generator: u32,
    pub bound: u32,
    pub schema: u32,
}

/// Errors produced when validating or loading a SPIR-V binary.
#[derive(Debug)]
pub enum SpirvError {
    Empty,
    UnalignedLength(usize),
    TooShort(usize),
    BadMagic(u32),
    Io(io::Error),
}

impl fmt::Display for SpirvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SpirvError::Empty => write!(f, "SPIR-V binary is empty"),
            SpirvError::UnalignedLength(len) => {
                write!(f, "SPIR-V length ({len} bytes) is not a multiple of 4")
            }
            SpirvError::TooShort(len) => {
                write!(
                    f,
                    "SPIR-V binary is too short ({len} bytes); header requires 20 bytes"
                )
            }
            SpirvError::BadMagic(magic) => {
                write!(
                    f,
                    "invalid SPIR-V magic 0x{magic:08x} (expected 0x{SPIRV_MAGIC:08x})"
                )
            }
            SpirvError::Io(err) => write!(f, "I/O error reading SPIR-V: {err}"),
        }
    }
}

impl std::error::Error for SpirvError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SpirvError::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for SpirvError {
    fn from(value: io::Error) -> Self {
        SpirvError::Io(value)
    }
}

/// Validates a raw SPIR-V byte slice and decodes it into little-endian 32-bit words.
pub fn validate_spirv(bytes: &[u8]) -> Result<(SpirvHeader, Vec<u32>), SpirvError> {
    if bytes.is_empty() {
        return Err(SpirvError::Empty);
    }
    if bytes.len() % 4 != 0 {
        return Err(SpirvError::UnalignedLength(bytes.len()));
    }
    if bytes.len() < SPIRV_HEADER_WORDS * 4 {
        return Err(SpirvError::TooShort(bytes.len()));
    }

    let mut words = Vec::with_capacity(bytes.len() / 4);
    for chunk in bytes.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }

    let magic = words[0];
    if magic != SPIRV_MAGIC {
        return Err(SpirvError::BadMagic(magic));
    }

    let version = words[1];
    let header = SpirvHeader {
        magic,
        version_major: ((version >> 16) & 0xff) as u8,
        version_minor: ((version >> 8) & 0xff) as u8,
        generator: words[2],
        bound: words[3],
        schema: words[4],
    };

    Ok((header, words))
}

/// Reads and validates a `.spv` file from disk.
pub fn load_spirv_file(path: &Path) -> Result<(SpirvHeader, Vec<u32>), SpirvError> {
    let bytes = fs::read(path)?;
    validate_spirv(&bytes)
}
