//! irn_tts.h (src/engines/irodori/include/irn/irn_tts.h、ABI 1) の宣言をそのまま写したもの。
//! 通常は [`crate::Engine`] を使う。
#![allow(non_camel_case_types)]
use std::ffi::{c_char, c_void};

pub const IRN_TTS_ABI_VERSION: i32 = 1;
pub const IRN_TTS_OK: i32 = 0;
pub const IRN_TTS_ERR_ARG: i32 = -1;
pub const IRN_TTS_ERR_LOAD: i32 = -2;
pub const IRN_TTS_ERR_RUN: i32 = -3;
pub const IRN_TTS_ERR_UNSUPPORTED: i32 = -4;
pub const IRN_TTS_ERR_BUFFER: i32 = -5;
pub const IRN_TTS_ERR_CANCELLED: i32 = -6;
pub const IRN_TTS_ERR_STATE: i32 = -7;
pub const IRN_TTS_ERR_VOICE: i32 = -8;

pub const IRN_BACKEND_CPU: i32 = 0;
pub const IRN_BACKEND_CUDA: i32 = 1;
pub const IRN_BACKEND_DX: i32 = 2;
pub const IRN_BACKEND_METAL: i32 = 3;
pub const IRN_BACKEND_COUNT: i32 = 4;

pub const IRN_MODEL_PDD: i32 = 1;
pub const IRN_MODEL_MEANFLOW: i32 = 2;
pub const IRN_MODEL_TEACHER: i32 = 3;

pub const IRN_TEXT_BODY: i32 = 0;
pub const IRN_TEXT_VOICE_CAPTION: i32 = 1;
pub const IRN_TEXT_STYLE_CAPTION: i32 = 2;

#[repr(C)]
pub struct irn_tts {
    _private: [u8; 0],
}
#[repr(C)]
pub struct irn_voice {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct irn_model_info {
    pub kind: i32,
    pub supported: i32,
    pub steps: i32,
    pub latent_dim: i32,
    pub has_speaker: i32,
    pub has_voice_caption: i32,
    pub has_style_caption: i32,
    pub has_duration: i32,
    pub max_text_tokens: i32,
    pub max_caption_tokens: i32,
    pub max_ref_seconds: f32,
    pub reserved: i32,
}

#[repr(C)]
pub struct irn_tts_config {
    pub struct_size: u32,
    pub model_path: *const c_char,
    pub tokenizer_dir: *const c_char,
    pub codec_path: *const c_char,
    pub backend: i32,
    pub gpu_device: i32,
    pub threads: i32,
    pub cpu_affinity: *const i32,
    pub n_cpu_affinity: i32,
    pub spin_us: i32,
    pub max_seconds: f32,
    pub cache_size: i32,
    pub short_frames: i32,
    pub max_context_tokens: i32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct irn_tts_info {
    pub backend: i32,
    pub model_kind: i32,
    pub steps: i32,
    pub sample_rate: i32,
    pub hop: i32,
    pub frames_per_second: i32,
    pub latent_dim: i32,
    pub max_frames: i32,
    pub max_seconds: f32,
    pub threads: i32,
    pub has_speaker: i32,
    pub has_voice_caption: i32,
    pub has_style_caption: i32,
    pub has_duration: i32,
    pub max_text_tokens: i32,
    pub max_caption_tokens: i32,
    pub max_context_tokens: i32,
    pub max_ref_seconds: f32,
    pub max_block_samples: i32,
    pub reserved: i32,
    pub codec_id: u64,
    pub load_ms: f64,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct irn_voice_info {
    pub frames: i32,
    pub tokens: i32,
    pub seconds: f32,
    pub truncated: i32,
    pub encode_ms: f64,
    pub speaker_ms: f64,
}

#[repr(C)]
pub struct irn_request {
    pub struct_size: u32,
    pub text: *const c_char,
    pub voice: *const irn_voice,
    pub voice_caption: *const c_char,
    pub style_caption: *const c_char,
    pub seed: u64,
    pub duration_scale: f32,
    pub seconds: f32,
    pub min_seconds: f32,
    pub max_seconds: f32,
    pub trim_tail: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct irn_job_info {
    pub total_samples: i64,
    pub sample_rate: i32,
    pub frames: i32,
    pub text_tokens: i32,
    pub trimmed: i32,
    pub predicted_frames: f32,
    pub seconds: f32,
}

#[repr(C)]
#[derive(Default, Clone, Copy, Debug)]
pub struct irn_times {
    pub text_ms: f64,
    pub conditions_ms: f64,
    pub duration_ms: f64,
    pub context_ms: f64,
    pub sample_ms: f64,
    pub begin_ms: f64,
    pub first_block_ms: f64,
    pub decode_ms: f64,
    pub blocks: i32,
    pub reserved: i32,
}

unsafe extern "C" {
    pub fn irn_abi_version() -> i32;
    pub fn irn_backend_name(backend: i32) -> *const c_char;
    pub fn irn_backend_status(backend: i32, reason: *mut c_char, reason_size: usize) -> i32;
    pub fn irn_set_backend_dir(dir: *const c_char) -> i32;
    pub fn irn_probe_model(model_path: *const c_char, info: *mut irn_model_info) -> i32;

    pub fn irn_tts_config_init(config: *mut irn_tts_config);
    pub fn irn_tts_create(config: *const irn_tts_config, out: *mut *mut irn_tts) -> i32;
    pub fn irn_tts_destroy(tts: *mut irn_tts);
    pub fn irn_tts_get_info(tts: *const irn_tts, info: *mut irn_tts_info) -> i32;

    pub fn irn_voice_from_pcm(
        tts: *mut irn_tts,
        pcm: *const f32,
        n: i64,
        sample_rate: i32,
        channels: i32,
        out: *mut *mut irn_voice,
    ) -> i32;
    pub fn irn_voice_save(
        voice: *const irn_voice,
        buf: *mut c_void,
        cap: usize,
        size: *mut usize,
    ) -> i32;
    pub fn irn_voice_load(
        tts: *mut irn_tts,
        buf: *const c_void,
        size: usize,
        out: *mut *mut irn_voice,
    ) -> i32;
    pub fn irn_voice_get_info(voice: *const irn_voice, info: *mut irn_voice_info) -> i32;
    pub fn irn_voice_destroy(voice: *mut irn_voice);

    pub fn irn_request_init(request: *mut irn_request);
    pub fn irn_tts_predict(
        tts: *mut irn_tts,
        request: *const irn_request,
        seconds: *mut f32,
    ) -> i32;
    pub fn irn_tts_begin(
        tts: *mut irn_tts,
        request: *const irn_request,
        info: *mut irn_job_info,
    ) -> i32;
    pub fn irn_tts_read(
        tts: *mut irn_tts,
        out: *mut f32,
        cap: i32,
        n_out: *mut i32,
        done: *mut i32,
    ) -> i32;
    pub fn irn_tts_cancel(tts: *mut irn_tts) -> i32;
    pub fn irn_tts_get_times(tts: *const irn_tts, times: *mut irn_times) -> i32;
    pub fn irn_tts_tokenize(
        tts: *mut irn_tts,
        text: *const c_char,
        kind: i32,
        ids: *mut i32,
        cap: i32,
        n: *mut i32,
    ) -> i32;
    pub fn irn_tts_last_error(tts: *const irn_tts) -> *const c_char;
}
