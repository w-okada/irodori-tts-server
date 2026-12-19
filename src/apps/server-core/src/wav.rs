//! 参照音声の WAV を float32 にする (PCM 8 / 16 / 24 / 32 bit と float 32 / 64 bit。レートとチャンネル数は任意)。
use crate::error::{ServerCoreError, ServerCoreResult};

#[derive(Clone, Debug, PartialEq)]
pub struct Wav {
    /// チャンネルを交互に並べたサンプル ([-1, 1])。
    pub pcm: Vec<f32>,
    pub sample_rate: u32,
    pub channels: u32,
}

impl Wav {
    pub fn frames(&self) -> usize {
        self.pcm.len() / self.channels.max(1) as usize
    }
    pub fn seconds(&self) -> f64 {
        self.frames() as f64 / self.sample_rate.max(1) as f64
    }
}

pub fn parse(data: &[u8]) -> ServerCoreResult<Wav> {
    let bad = |m: &str| ServerCoreError::invalid(format!("WAV: {m}"));
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(bad("not a RIFF / WAVE file"));
    }
    let u16_at = |at: usize| u16::from_le_bytes([data[at], data[at + 1]]);
    let u32_at =
        |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], data[at + 3]]);
    let (mut format, mut channels, mut rate, mut bits) = (0u16, 0u32, 0u32, 0u16);
    let mut at = 12usize;
    while at + 8 <= data.len() {
        let size = u32_at(at + 4) as usize;
        let body = at + 8;
        let end = body.saturating_add(size).min(data.len());
        match &data[at..at + 4] {
            b"fmt " if size >= 16 && end - body >= 16 => {
                format = u16_at(body);
                channels = u16_at(body + 2) as u32;
                rate = u32_at(body + 4);
                bits = u16_at(body + 14);
                if format == 0xFFFE && end - body >= 26 {
                    format = u16_at(body + 24); // WAVE_FORMAT_EXTENSIBLE: 実際の形式
                }
            }
            b"data" => {
                if !(1..=8).contains(&channels) || rate < 1000 {
                    return Err(bad(
                        "the fmt chunk is missing or has an unusable rate / channel count",
                    ));
                }
                let bytes = &data[body..end];
                let pcm: Vec<f32> = match (format, bits) {
                    (1, 8) => bytes.iter().map(|&b| (b as f32 - 128.0) / 128.0).collect(),
                    (1, 16) => bytes
                        .chunks_exact(2)
                        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                        .collect(),
                    (1, 24) => bytes
                        .chunks_exact(3)
                        .map(|b| {
                            (i32::from_le_bytes([0, b[0], b[1], b[2]]) >> 8) as f32 / 8388608.0
                        })
                        .collect(),
                    (1, 32) => bytes
                        .chunks_exact(4)
                        .map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as f32 / 2147483648.0)
                        .collect(),
                    (3, 32) => bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                        .collect(),
                    (3, 64) => bytes
                        .chunks_exact(8)
                        .map(|b| f64::from_le_bytes(b.try_into().unwrap()) as f32)
                        .collect(),
                    _ => {
                        return Err(bad(
                            "only PCM (8 / 16 / 24 / 32 bit) and float (32 / 64 bit) are supported",
                        ));
                    }
                };
                let mut pcm = pcm;
                pcm.truncate(pcm.len() / channels as usize * channels as usize);
                if pcm.is_empty() {
                    return Err(bad("no samples"));
                }
                if pcm.iter().any(|v| !v.is_finite()) {
                    return Err(bad("the samples contain NaN or infinity"));
                }
                return Ok(Wav {
                    pcm,
                    sample_rate: rate,
                    channels,
                });
            }
            _ => {}
        }
        at = body.saturating_add(size).saturating_add(size & 1);
    }
    Err(bad("no data chunk"))
}

/// 48 kHz などのモノラル float32 を 16 bit PCM の WAV にする (試聴や保存用)。
pub fn encode_pcm16(audio: &[f32], sample_rate: u32) -> Vec<u8> {
    let bytes = (audio.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + audio.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&bytes.to_le_bytes());
    for &v in audio {
        out.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}
