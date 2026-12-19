//! 文章を合成して WAV (48 kHz モノラル 16 bit) に書き出す。
//!
//!   cargo run --release --example tts -- --model <model.safetensors> --codec <weights.pth> \
//!       --text "こんにちは。" --out out.wav [--ref <wav>] [--voice-caption <文>] [--style-caption <文>] \
//!       [--seed 7] [--threads 8]
//!
//! `--ref` は 16 bit PCM か 32 bit float の WAV (レートとチャンネル数は任意)。
use irn::{Config, Engine, Request};
use std::{error::Error, fs, path::PathBuf, time::Instant};

/// WAV を (交互に並んだ float32, サンプルレート, チャンネル数) にする。
fn read_wav(path: &str) -> Result<(Vec<f32>, u32, u32), Box<dyn Error>> {
    let data = fs::read(path)?;
    if data.len() < 12 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err(format!("{path}: not a WAV file").into());
    }
    let u16_at = |at: usize| u16::from_le_bytes([data[at], data[at + 1]]);
    let u32_at = |at: usize| u32::from_le_bytes(data[at..at + 4].try_into().unwrap());
    let (mut format, mut channels, mut rate, mut bits) = (0u16, 0u32, 0u32, 0u16);
    let mut at = 12;
    while at + 8 <= data.len() {
        let size = u32_at(at + 4) as usize;
        let body = at + 8;
        let end = (body + size).min(data.len());
        match &data[at..at + 4] {
            b"fmt " if size >= 16 => {
                format = u16_at(body);
                channels = u16_at(body + 2) as u32;
                rate = u32_at(body + 4);
                bits = u16_at(body + 14);
                if format == 0xFFFE && size >= 26 {
                    format = u16_at(body + 24); // WAVE_FORMAT_EXTENSIBLE: 実際の形式
                }
            }
            b"data" => {
                let bytes = &data[body..end];
                let pcm: Vec<f32> = match (format, bits) {
                    (1, 16) => bytes
                        .chunks_exact(2)
                        .map(|b| i16::from_le_bytes([b[0], b[1]]) as f32 / 32768.0)
                        .collect(),
                    (3, 32) => bytes
                        .chunks_exact(4)
                        .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                        .collect(),
                    _ => {
                        return Err(format!(
                            "{path}: only 16-bit PCM and 32-bit float WAV are read"
                        )
                        .into());
                    }
                };
                return Ok((pcm, rate, channels));
            }
            _ => {}
        }
        at = body + size + (size & 1);
    }
    Err(format!("{path}: no data chunk").into())
}

fn write_wav(path: &PathBuf, audio: &[f32], rate: u32) -> std::io::Result<()> {
    let bytes = (audio.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + audio.len() * 2);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + bytes).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&rate.to_le_bytes());
    out.extend_from_slice(&(rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&bytes.to_le_bytes());
    for &v in audio {
        out.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    fs::write(path, out)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut codec, mut text) = (None, None, None);
    let (mut reference, mut voice_caption, mut style_caption) = (None, None, None);
    let (mut out, mut seed, mut threads) = (PathBuf::from("out.wav"), 0u64, None);
    while let Some(name) = args.next() {
        let value = args.next().ok_or(format!("{name}: a value is missing"))?;
        match name.as_str() {
            "--model" => model = Some(PathBuf::from(value)),
            "--codec" => codec = Some(PathBuf::from(value)),
            "--text" => text = Some(value),
            "--ref" => reference = Some(value),
            "--voice-caption" => voice_caption = Some(value),
            "--style-caption" => style_caption = Some(value),
            "--out" => out = PathBuf::from(value),
            "--seed" => seed = value.parse()?,
            "--threads" => threads = Some(value.parse()?),
            _ => return Err(format!("unknown option: {name}").into()),
        }
    }
    let config = Config {
        model: model.ok_or("--model is required")?,
        codec: codec.ok_or("--codec is required")?,
        threads,
        ..Config::default()
    };
    let text = text.ok_or("--text is required")?;

    let mut engine = Engine::new(&config)?;
    let info = *engine.info();
    eprintln!(
        "loaded in {:.1} s: {} {} steps, {} threads",
        info.load_ms / 1e3,
        info.model_kind.name(),
        info.steps,
        info.threads
    );
    let voice = match &reference {
        Some(path) => {
            let (pcm, rate, channels) = read_wav(path)?;
            let voice = engine.voice_from_pcm(&pcm, rate, channels)?;
            let v = voice.info();
            eprintln!(
                "voice: {:.1} s of audio, {:.0} ms",
                v.seconds,
                v.encode_ms + v.speaker_ms
            );
            Some(voice)
        }
        None => None,
    };
    let request = Request {
        text: &text,
        voice: voice.as_ref(),
        voice_caption: voice_caption.as_deref(),
        style_caption: style_caption.as_deref(),
        seed,
        ..Request::default()
    };

    let start = Instant::now();
    let job = engine.begin(&request)?;
    let mut audio = Vec::with_capacity(job.total_samples);
    let mut block = vec![0.0f32; info.max_block_samples];
    let mut first_ms = None;
    loop {
        let (n, done) = engine.read(&mut block)?;
        first_ms.get_or_insert(start.elapsed().as_secs_f64() * 1e3);
        audio.extend_from_slice(&block[..n]);
        if done {
            break;
        }
    }
    eprintln!(
        "{:.2} s of audio: first block after {:.0} ms, all after {:.0} ms",
        job.seconds,
        first_ms.unwrap_or(0.0),
        start.elapsed().as_secs_f64() * 1e3
    );
    write_wav(&out, &audio, job.sample_rate)?;
    eprintln!("wrote {}", out.display());
    Ok(())
}
