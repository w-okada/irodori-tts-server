//! OpenAI の Speech API (`POST /v1/audio/speech`) と同じ形の口。
//!
//! - `input`: 読み上げる文章。`voice`: 声の id (UUID) か名前 (省略: 設定の既定の声)。
//! - `instructions`: 話し方の説明文。`speed`: 話速 (0.5〜2 に丸める)。`model` は受け取るだけ (動いているモデルを使う)。
//! - `response_format`: `wav` (48 kHz) か `pcm` (24 kHz。OpenAI と同じ)。どちらも 16 bit モノラル。省略すると `wav`。
//! - 応答はチャンク転送で、合成できた分から順に返る。
use super::{App, blocking};
use axum::{
    Json,
    body::{Body, Bytes},
    extract::State,
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
};
use serde::Deserialize;
use serde_json::{Value, json};
use server_core::{ServerCore, ServerCoreError, SpeakRequest, SpeechEvent, stretch};
use std::{
    pin::Pin,
    task::{Context, Poll},
};
use tokio::sync::mpsc;

#[derive(Deserialize)]
struct SpeechBody {
    input: String,
    /// 文字列か、`{"id": "..."}`。
    #[serde(default)]
    voice: Option<Value>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    speed: Option<f64>,
    #[serde(default)]
    stream_format: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Format {
    Wav,
    Pcm,
}

/// OpenAI と同じ形のエラー。
fn error(
    status: StatusCode,
    kind: &str,
    code: &str,
    param: Option<&str>,
    message: &str,
) -> Response {
    (
        status,
        Json(
            json!({ "error": { "message": message, "type": kind, "param": param, "code": code } }),
        ),
    )
        .into_response()
}

fn invalid(param: &str, message: &str) -> Response {
    error(
        StatusCode::BAD_REQUEST,
        "invalid_request_error",
        "invalid_value",
        Some(param),
        message,
    )
}

fn core_error(e: &ServerCoreError) -> Response {
    let status = super::status_of(e.code);
    let kind = if status.is_server_error() {
        "server_error"
    } else {
        "invalid_request_error"
    };
    error(status, kind, e.code, None, &e.message)
}

/// `voice` から声の id を決める: 登録済みの id、無ければ名前が一致する声 (作成順で最初)。
fn resolve_voice(core: &ServerCore, voice: &Value) -> Result<String, Response> {
    let wanted = match voice {
        Value::String(s) => s.as_str(),
        Value::Object(o) => o.get("id").and_then(Value::as_str).unwrap_or(""),
        _ => "",
    };
    if wanted.is_empty() {
        return Err(invalid("voice", "voice must be a voice id or a voice name"));
    }
    if core.voices().get(wanted).is_ok() {
        return Ok(wanted.to_string());
    }
    let voices = core.voices().list().map_err(|e| core_error(&e))?;
    match voices.into_iter().find(|v| v.name == wanted) {
        Some(v) => Ok(v.id),
        None => Err(error(
            StatusCode::NOT_FOUND,
            "invalid_request_error",
            "voice_not_found",
            Some("voice"),
            &format!("voice not found: {wanted} (give a voice id or a voice name of this server)"),
        )),
    }
}

/// 長さを書かない WAV のヘッダー (流しながら返すので、全体の長さが先に分からない)。
fn wav_header(sample_rate: u32) -> Vec<u8> {
    let mut out = Vec::with_capacity(44);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&u32::MAX.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * 2).to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&u32::MAX.to_le_bytes());
    out
}

fn pcm16(audio: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(audio.len() * 2);
    for &v in audio {
        out.extend_from_slice(&((v.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}

/// サンプリング周波数を半分にする (48 kHz → 24 kHz)。折り返しを防ぐ低域通過フィルタをかけてから、1 つおきに取る。
/// ブロックごとに入れてよい (前のブロックの終わりを中に持つ)。
pub(crate) struct Halver {
    taps: Vec<f32>,
    /// まだ使う入力。`history[0]` は、入力全体の `base` 番目。
    history: Vec<f32>,
    base: usize,
    /// 次に出すサンプルの、入力全体での位置 (フィルタの中心)。
    next: usize,
}

impl Halver {
    const HALF: usize = 23;

    pub(crate) fn new() -> Halver {
        // 窓 (Blackman) をかけた sinc。遮断は元の周波数の 0.23 倍 (48 kHz なら約 11 kHz)
        let cutoff = 0.23f64;
        let n = 2 * Self::HALF + 1;
        let mut taps: Vec<f64> = (0..n)
            .map(|i| {
                let k = i as f64 - Self::HALF as f64;
                let sinc = if k == 0.0 {
                    2.0 * cutoff
                } else {
                    (2.0 * std::f64::consts::PI * cutoff * k).sin() / (std::f64::consts::PI * k)
                };
                let phase = 2.0 * std::f64::consts::PI * i as f64 / (n - 1) as f64;
                sinc * (0.42 - 0.5 * phase.cos() + 0.08 * (2.0 * phase).cos())
            })
            .collect();
        let sum: f64 = taps.iter().sum();
        taps.iter_mut().for_each(|t| *t /= sum);
        Halver {
            taps: taps.into_iter().map(|t| t as f32).collect(),
            // 始まりの前は無音として扱う
            history: vec![0.0; Self::HALF],
            base: 0,
            next: 0,
        }
    }

    /// 音声を入れて、出せる分を返す。
    pub(crate) fn push(&mut self, samples: &[f32]) -> Vec<f32> {
        self.history.extend_from_slice(samples);
        self.drain()
    }

    /// 入力の終わり。残りを出し切る (終わりの後は無音として扱う)。
    pub(crate) fn finish(&mut self) -> Vec<f32> {
        self.history.extend(std::iter::repeat_n(0.0, Self::HALF));
        self.drain()
    }

    fn drain(&mut self) -> Vec<f32> {
        // history[i] は、入力全体の (base + i - HALF) 番目 (先頭に HALF 個の無音を置いたため)
        let mut out = Vec::new();
        while self.next - self.base + self.taps.len() <= self.history.len() {
            let window = &self.history[self.next - self.base..][..self.taps.len()];
            out.push(window.iter().zip(&self.taps).map(|(x, t)| x * t).sum());
            self.next += 2;
        }
        let used = self.next - self.base;
        if used > 0 {
            let used = used.min(self.history.len());
            self.history.drain(..used);
            self.base += used;
        }
        out
    }
}

/// tokio の受け口を、応答の本体として流す。
struct Chunks(mpsc::Receiver<Result<Bytes, std::io::Error>>);

impl futures_core::Stream for Chunks {
    type Item = Result<Bytes, std::io::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.0.poll_recv(cx)
    }
}

pub(super) async fn speech(State(app): State<App>, body: Bytes) -> Response {
    let body: SpeechBody = match serde_json::from_slice(&body) {
        Ok(body) => body,
        Err(e) => return invalid("body", &format!("JSON: {e}")),
    };
    let format = match body.response_format.as_deref() {
        None | Some("wav") => Format::Wav,
        Some("pcm") => Format::Pcm,
        Some(other) => {
            return invalid(
                "response_format",
                &format!("response_format {other} is not supported (use wav or pcm)"),
            );
        }
    };
    if !matches!(body.stream_format.as_deref(), None | Some("audio")) {
        return invalid("stream_format", "only the audio stream format is supported");
    }
    let voice_id = match &body.voice {
        None | Some(Value::Null) => None,
        Some(voice) => match resolve_voice(&app.core, voice) {
            Ok(id) => Some(id),
            Err(response) => return response,
        },
    };
    let request = SpeakRequest {
        text: body.input,
        voice_id,
        style_caption: body.instructions,
        // 範囲の外は、上限と下限に丸める
        speed: body
            .speed
            .filter(|s| s.is_finite())
            .map(|s| s.clamp(stretch::MIN_SPEED, stretch::MAX_SPEED)),
        ..SpeakRequest::default()
    };
    let speech = match app.core.speak(request) {
        Ok(speech) => speech,
        Err(e) => return core_error(&e),
    };
    let sample_rate = speech.sample_rate;
    // pcm は OpenAI と同じ 24 kHz で返す (48 kHz のときに半分にする)
    let halve = format == Format::Pcm && sample_rate == 48000;
    let out_rate = if halve { sample_rate / 2 } else { sample_rate };

    // 合成スレッドからのイベントを、別スレッドで受けて流す。受け取り手 (応答) がいなくなると、speech を手放して発話を打ち切る
    let (tx, mut rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    let (first_tx, first_rx) = tokio::sync::oneshot::channel::<Result<(), ServerCoreError>>();
    let pump = blocking(move || {
        let mut first = Some(first_tx);
        let mut halver = halve.then(Halver::new);
        let send =
            |audio: &[f32]| !audio.is_empty() && tx.blocking_send(Ok(pcm16(audio).into())).is_err();
        loop {
            match speech.recv() {
                Some(SpeechEvent::Segment { .. }) => {}
                Some(SpeechEvent::Audio(block)) => {
                    if let Some(first) = first.take() {
                        let _ = first.send(Ok(()));
                    }
                    let dropped = match &mut halver {
                        Some(halver) => send(&halver.push(&block)),
                        None => send(&block),
                    };
                    if dropped {
                        break;
                    }
                }
                Some(SpeechEvent::Done(_)) => {
                    if let Some(halver) = &mut halver {
                        send(&halver.finish());
                    }
                    if let Some(first) = first.take() {
                        let _ = first.send(Ok(()));
                    }
                    break;
                }
                Some(SpeechEvent::Failed(e)) => {
                    match first.take() {
                        Some(first) => drop(first.send(Err(e))),
                        // 途中の失敗は、応答を途中で切って伝える
                        None => drop(tx.blocking_send(Err(std::io::Error::other(e.message)))),
                    }
                    break;
                }
                Some(SpeechEvent::Cancelled) | None => {
                    let e = ServerCoreError::new("cancelled", "the speech was cancelled");
                    match first.take() {
                        Some(first) => drop(first.send(Err(e))),
                        None => drop(tx.blocking_send(Err(std::io::Error::other(e.message)))),
                    }
                    break;
                }
            }
        }
        Ok(())
    });
    tokio::spawn(pump);

    // 最初の音声が出るまで待つ (それまでの失敗は、エラーの応答として返せる)
    match first_rx.await {
        Ok(Ok(())) => {}
        Ok(Err(e)) => return core_error(&e),
        Err(_) => {
            return core_error(&ServerCoreError::new(
                "internal",
                "the speech ended unexpectedly",
            ));
        }
    }
    let (content_type, head) = match format {
        Format::Wav => ("audio/wav", Some(wav_header(out_rate))),
        Format::Pcm => ("audio/pcm", None),
    };
    let (out_tx, out_rx) = mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    tokio::spawn(async move {
        if let Some(head) = head
            && out_tx.send(Ok(head.into())).await.is_err()
        {
            return;
        }
        while let Some(chunk) = rx.recv().await {
            if out_tx.send(chunk).await.is_err() {
                return; // 相手が切った。rx を手放すと、合成も打ち切られる
            }
        }
    });
    let mut response = Response::new(Body::from_stream(Chunks(out_rx)));
    let headers = response.headers_mut();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static(content_type));
    if let Ok(value) = HeaderValue::from_str(&out_rate.to_string()) {
        headers.insert("x-sample-rate", value);
    }
    response
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(hz: f64, rate: f64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * std::f64::consts::PI * hz * i as f64 / rate).sin() as f32)
            .collect()
    }

    /// 正弦波の振幅 (実効値から求める。標本の位置に左右されない)。
    fn amplitude(samples: &[f32]) -> f32 {
        let mean = samples.iter().map(|v| v * v).sum::<f32>() / samples.len() as f32;
        (2.0 * mean).sqrt()
    }

    #[test]
    fn halver_keeps_speech_band_and_removes_aliases() {
        for (hz, low, high) in [
            (1000.0, 0.98, 1.02),
            (8000.0, 0.9, 1.05),
            (15000.0, 0.0, 0.01),
        ] {
            let input = tone(hz, 48000.0, 48000);
            let mut halver = Halver::new();
            let mut out = halver.push(&input);
            out.extend(halver.finish());
            assert_eq!(out.len(), input.len() / 2, "{hz} Hz");
            let level = amplitude(&out[1000..out.len() - 1000]);
            assert!((low..=high).contains(&level), "{hz} Hz: {level}");
        }
    }

    #[test]
    fn halver_blocks_give_the_same_result() {
        let input = tone(440.0, 48000.0, 10001);
        let mut whole = Halver::new();
        let mut expected = whole.push(&input);
        expected.extend(whole.finish());
        let mut halver = Halver::new();
        let mut out = Vec::new();
        for block in input.chunks(333) {
            out.extend(halver.push(block));
        }
        out.extend(halver.finish());
        assert_eq!(out, expected);
        assert_eq!(out.len(), 5001);
    }
}
