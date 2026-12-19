//! irodori エンジン (src/engines/irodori) の **コア API** の安全なラッパー。
//!
//! コア API = 音声合成エンジンの層 (C の `irn_tts_*` / `irn_voice_*` と、それと同じ形のこの crate)。範囲は合成だけで、
//! 発話の待ち行列・文の分割・再生・出力の周波数変換・音声ファイルの読み書き・モデルや声の一覧の管理は含まない。
//! 仕様は `src/engines/irodori/include/irn/irn_tts.h`。
//!
//! - [`Engine`]: 文章 → 48 kHz モノラル float32。1 度に 1 発話。[`Engine::begin`] でサンプリングまで進めて長さを確定し、
//!   [`Engine::read`] でブロックごとに波形を受け取る (最初のブロックは約 1 秒ぶん)。まとめて欲しいときは
//!   [`Engine::synthesize`]。
//! - [`Voice`]: 参照音声から作る条件。1 度作れば、作ったエンジンの発話に何度でも使える。[`Voice::save`] で潜在表現を
//!   取り出し、[`Engine::load_voice`] で作り直せる (音声からの作成より速い)。
//! - [`Canceller`]\: 実行中の発話を別スレッドから止める。
//! - [`backends`]: この環境で使えるバックエンドの一覧 (使えない場合は理由つき)。
//! - [`probe_model`]: モデル (model.safetensors) の種類と受け付ける条件だけを読む (エンジンは作らない)。
//!
//! スレッド: [`Engine`] は別スレッドへ移せる。発話を進める呼び出し (`begin` / `read` など) は `&mut self` なので、
//! 同時呼び出しはコンパイル時に防がれる。スレッドを CPU に固定する場合、`cpu_affinity[0]` は [`Engine::new`] を
//! 呼んだスレッドに適用される (合成を回すスレッドの上で作成すること)。
pub mod sys;

use std::{
    ffi::{CStr, CString, c_char},
    fmt,
    path::{Path, PathBuf},
    ptr::NonNull,
    sync::{Arc, Weak},
};

/// バックエンド。GPU のもの (Linux = cuda、Windows = dx、macOS = metal) は別のライブラリ
/// (`libirn_cuda.so` / `irn_dx.dll` / `libirn_metal.dylib`) に入っていて、初めて使うときに読み込む。
/// 探す場所は [`set_backend_dir`] を参照。使えない場合は [`Error::Unsupported`]。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Backend {
    #[default]
    Cpu,
    Cuda,
    Dx,
    Metal,
}

impl Backend {
    pub const ALL: [Backend; 4] = [Backend::Cpu, Backend::Cuda, Backend::Dx, Backend::Metal];
    pub fn id(self) -> i32 {
        match self {
            Backend::Cpu => sys::IRN_BACKEND_CPU,
            Backend::Cuda => sys::IRN_BACKEND_CUDA,
            Backend::Dx => sys::IRN_BACKEND_DX,
            Backend::Metal => sys::IRN_BACKEND_METAL,
        }
    }
    /// "cpu" / "cuda" / "dx" / "metal"
    pub fn name(self) -> &'static str {
        match self {
            Backend::Cpu => "cpu",
            Backend::Cuda => "cuda",
            Backend::Dx => "dx",
            Backend::Metal => "metal",
        }
    }
    pub fn from_name(name: &str) -> Option<Backend> {
        Backend::ALL.into_iter().find(|b| b.name() == name)
    }
    fn from_id(id: i32) -> Backend {
        Backend::ALL
            .into_iter()
            .find(|b| b.id() == id)
            .unwrap_or(Backend::Cpu)
    }
}

/// モデルの種類。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelKind {
    /// PDD (2 / 4 ステップの蒸留モデル)。
    Pdd,
    /// MeanFlow (4 ステップ)。説明文は受け付けない。
    MeanFlow,
    /// 蒸留前のモデル。guidance が要るので、エンジンは動かせない。
    Teacher,
}

impl ModelKind {
    /// "pdd" / "meanflow" / "teacher"
    pub fn name(self) -> &'static str {
        match self {
            ModelKind::Pdd => "pdd",
            ModelKind::MeanFlow => "meanflow",
            ModelKind::Teacher => "teacher",
        }
    }
    fn from_id(id: i32) -> ModelKind {
        match id {
            sys::IRN_MODEL_MEANFLOW => ModelKind::MeanFlow,
            sys::IRN_MODEL_TEACHER => ModelKind::Teacher,
            _ => ModelKind::Pdd,
        }
    }
}

/// [`Engine::tokenize`] に渡す文章の種類。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TextKind {
    /// 読み上げる本文 (正規化の後)。
    Body,
    /// 声の説明文 (接頭辞つき)。
    VoiceCaption,
    /// 話し方の説明文 (接頭辞つき)。
    StyleCaption,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    /// 引数の誤り (範囲外、空または長すぎる文章、別のエンジンの声など)。
    Argument(String),
    /// ファイルが無い / 読めない / 想定した中身ではない。
    Load(String),
    /// 計算中の失敗。
    Runtime(String),
    /// バックエンドがこの環境で使えない、モデルの種類が非対応 (teacher)、またはモデルがその条件を受け付けない
    /// (MeanFlow に説明文)。
    Unsupported(String),
    /// [`Canceller::cancel`] で止められた。発話は捨てられている。
    Cancelled,
    /// 発話が始まっていないのに [`Engine::read`] を呼んだ。
    State(String),
    /// 保存した声がこのエンジンに合わない (壊れている、別の codec や前処理で作られた)。音声から作り直す。
    Voice(String),
}

impl Error {
    pub fn message(&self) -> &str {
        match self {
            Error::Argument(m)
            | Error::Load(m)
            | Error::Runtime(m)
            | Error::Unsupported(m)
            | Error::State(m)
            | Error::Voice(m) => m,
            Error::Cancelled => "cancelled",
        }
    }
    /// "argument" / "load" / "runtime" / "unsupported" / "cancelled" / "state" / "voice"
    pub fn kind(&self) -> &'static str {
        match self {
            Error::Argument(_) => "argument",
            Error::Load(_) => "load",
            Error::Runtime(_) => "runtime",
            Error::Unsupported(_) => "unsupported",
            Error::Cancelled => "cancelled",
            Error::State(_) => "state",
            Error::Voice(_) => "voice",
        }
    }
    fn from_code(code: i32) -> Error {
        let message = last_error();
        match code {
            sys::IRN_TTS_ERR_ARG => Error::Argument(message),
            sys::IRN_TTS_ERR_LOAD => Error::Load(message),
            sys::IRN_TTS_ERR_UNSUPPORTED => Error::Unsupported(message),
            sys::IRN_TTS_ERR_CANCELLED => Error::Cancelled,
            sys::IRN_TTS_ERR_STATE => Error::State(message),
            sys::IRN_TTS_ERR_VOICE => Error::Voice(message),
            // IRN_TTS_ERR_BUFFER はこの crate が大きさを聞いてから呼ぶので起きない
            _ => Error::Runtime(message),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "irn {} error: {}", self.kind(), self.message())
    }
}
impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn last_error() -> String {
    // SAFETY: 常に NUL 終端のスレッドローカル文字列を返す。直後に複製する。
    unsafe { CStr::from_ptr(sys::irn_tts_last_error(std::ptr::null())) }
        .to_string_lossy()
        .into_owned()
}

fn check(code: i32) -> Result<()> {
    if code == sys::IRN_TTS_OK {
        Ok(())
    } else {
        Err(Error::from_code(code))
    }
}

fn c_path(path: &Path) -> Result<CString> {
    let text = path
        .to_str()
        .ok_or_else(|| Error::Argument(format!("path is not valid UTF-8: {}", path.display())))?;
    CString::new(text)
        .map_err(|_| Error::Argument(format!("path contains NUL: {}", path.display())))
}

fn c_text(text: &str, what: &str) -> Result<CString> {
    CString::new(text).map_err(|_| Error::Argument(format!("{what} contains NUL")))
}

fn opt_ptr(text: &Option<CString>) -> *const c_char {
    text.as_ref().map_or(std::ptr::null(), |t| t.as_ptr())
}

/// エンジン (libirn) の ABI バージョン。この crate は 1 を前提にしている。
pub fn abi_version() -> i32 {
    // SAFETY: 引数なしの純粋な関数。
    unsafe { sys::irn_abi_version() }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendStatus {
    pub backend: Backend,
    pub available: bool,
    /// 使えない場合の理由 (使える場合は空)。
    pub reason: String,
}

/// GPU バックエンドのライブラリを探すフォルダを決める (`None` で既定の探し方に戻す)。まだ読み込んでいない
/// ライブラリにだけ効く。既定の探し方は、環境変数 `IRN_BACKEND_DIR` → 実行ファイルと同じフォルダ →
/// OS のライブラリ検索パス。どこにも無く、この crate をビルドしたときのエンジンのソースが手元にあれば、
/// そのビルドフォルダ (`build-cuda` / `build-dx` / `build-macos`) を使う (開発時の便宜)。
pub fn set_backend_dir(dir: Option<&Path>) -> Result<()> {
    DEV_DIR.call_once(|| {}); // 明示の指定があれば、開発用の既定は入れない
    let dir = dir.map(c_path).transpose()?;
    // SAFETY: NULL か、NUL 終端の UTF-8 文字列。エンジン側で複製される。
    check(unsafe { sys::irn_set_backend_dir(opt_ptr(&dir)) })
}

/// 共有ライブラリをこのプロセスに先に読み込んでおく (Linux のみ。ほかの OS では [`Error::Unsupported`])。
/// GPU バックエンドのライブラリが頼るもの (CUDA ランタイムと cuBLAS) を、OS の検索パスに無い場所から使うためのもの。
/// 読み込んだものは同じ名前 (soname) の依存として使われるので、バックエンドを最初に使う前に呼ぶ。
pub fn preload_library(path: &Path) -> Result<()> {
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn dlopen(filename: *const c_char, flag: std::ffi::c_int) -> *mut std::ffi::c_void;
            fn dlerror() -> *mut c_char;
        }
        const RTLD_NOW: std::ffi::c_int = 2;
        const RTLD_GLOBAL: std::ffi::c_int = 0x100;
        let c = c_path(path)?;
        // SAFETY: NUL 終端のパス。返ったハンドルは閉じない (プロセスの終わりまで使う)。
        let handle = unsafe { dlopen(c.as_ptr(), RTLD_NOW | RTLD_GLOBAL) };
        if handle.is_null() {
            // SAFETY: dlerror は NULL か NUL 終端の文字列を返す。直後に複製する。
            let why = unsafe {
                let e = dlerror();
                if e.is_null() {
                    String::new()
                } else {
                    CStr::from_ptr(e).to_string_lossy().into_owned()
                }
            };
            return Err(Error::Unsupported(format!(
                "cannot load {}: {why}",
                path.display()
            )));
        }
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        Err(Error::Unsupported(format!(
            "preloading {} is only supported on Linux",
            path.display()
        )))
    }
}

static DEV_DIR: std::sync::Once = std::sync::Once::new();

/// 開発時の便宜: 実行ファイルの隣にも `IRN_BACKEND_DIR` にも GPU ライブラリが無ければ、エンジンのビルドフォルダを使う。
fn use_dev_backend_dir() {
    DEV_DIR.call_once(|| {
        let (folder, file) = if cfg!(windows) {
            ("build-dx", "irn_dx.dll")
        } else if cfg!(target_os = "macos") {
            ("build-macos", "libirn_metal.dylib")
        } else {
            ("build-cuda", "libirn_cuda.so")
        };
        if std::env::var_os("IRN_BACKEND_DIR").is_some_and(|v| !v.is_empty()) {
            return;
        }
        let beside_exe = std::env::current_exe()
            .ok()
            .and_then(|exe| Some(exe.parent()?.join(file)));
        if beside_exe.is_some_and(|p| p.is_file()) {
            return;
        }
        let Some(engine) = option_env!("IRN_ENGINE_DIR_BUILT") else {
            return;
        };
        let dir = Path::new(engine).join(folder);
        if dir.join(file).is_file() {
            if let Ok(dir) = c_path(&dir) {
                // SAFETY: NUL 終端の文字列。エンジン側で複製される。
                unsafe { sys::irn_set_backend_dir(dir.as_ptr()) };
            }
        }
    });
}

/// 全バックエンドについて、このビルド・この環境で使えるかを返す。GPU のものは、ライブラリが読み込めるか
/// (cuda はドライバがあるかも) までを見る。GPU そのものに触るのは [`Engine::new`]。
pub fn backends() -> Vec<BackendStatus> {
    use_dev_backend_dir();
    Backend::ALL
        .into_iter()
        .map(|backend| {
            let mut reason = [0 as c_char; 256];
            // SAFETY: reason は 256 バイトの書き込み可能な領域で、NUL 終端で埋められる。
            let status =
                unsafe { sys::irn_backend_status(backend.id(), reason.as_mut_ptr(), reason.len()) };
            // SAFETY: 上の呼び出しが NUL 終端を保証する (呼び出し前もゼロ埋め)。
            let reason = unsafe { CStr::from_ptr(reason.as_ptr()) }
                .to_string_lossy()
                .into_owned();
            BackendStatus {
                backend,
                available: status == 1,
                reason: if status < 0 { last_error() } else { reason },
            }
        })
        .collect()
}

/// モデルファイルのヘッダーから分かること ([`probe_model`])。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelInfo {
    pub kind: ModelKind,
    /// false: エンジンは動かせない (teacher)。
    pub supported: bool,
    /// サンプリングのステップ数 (PDD: 2 / 4、MeanFlow: 4、非対応: 0)。
    pub steps: u32,
    pub latent_dim: u32,
    /// 参照音声 ([`Voice`]) を受け付ける。
    pub has_speaker: bool,
    /// 声の説明文を受け付ける。
    pub has_voice_caption: bool,
    /// 話し方の説明文を受け付ける。
    pub has_style_caption: bool,
    /// 長さを自分で予測する (false: [`Request::seconds`] が必須)。
    pub has_duration: bool,
    /// 本文 / 説明文の最大トークン数 (BOS を含む)。
    pub max_text_tokens: u32,
    pub max_caption_tokens: u32,
    /// 参照音声のうち使われる長さの上限 (秒)。
    pub max_ref_seconds: f32,
}

/// モデル (model.safetensors) が何であるかを、読み込まずにヘッダーだけから調べる。
pub fn probe_model(model: &Path) -> Result<ModelInfo> {
    let path = c_path(model)?;
    let mut info = sys::irn_model_info::default();
    // SAFETY: path は呼び出しの間だけ読まれる NUL 終端文字列、info は書き込み先。
    check(unsafe { sys::irn_probe_model(path.as_ptr(), &mut info) })?;
    Ok(ModelInfo {
        kind: ModelKind::from_id(info.kind),
        supported: info.supported != 0,
        steps: info.steps.max(0) as u32,
        latent_dim: info.latent_dim.max(0) as u32,
        has_speaker: info.has_speaker != 0,
        has_voice_caption: info.has_voice_caption != 0,
        has_style_caption: info.has_style_caption != 0,
        has_duration: info.has_duration != 0,
        max_text_tokens: info.max_text_tokens.max(0) as u32,
        max_caption_tokens: info.max_caption_tokens.max(0) as u32,
        max_ref_seconds: info.max_ref_seconds,
    })
}

/// エンジンの構成。`None` / 空はエンジンの既定。変えるにはエンジンを作り直す。
#[derive(Clone, Debug, PartialEq, Default)]
pub struct Config {
    /// Irodori-TTS のモデル (model.safetensors。PDD 2 / 4 ステップか MeanFlow)。
    pub model: PathBuf,
    /// tokenizer.json と tokenizer_config.json があるフォルダ (None: モデルファイルの隣の `tokenizer`)。
    pub tokenizer_dir: Option<PathBuf>,
    /// DACVAE の weights.pth (自作ローダで読む。ファイル内のコードは実行しない)。
    pub codec: PathBuf,
    pub backend: Backend,
    /// GPU の番号 (None: 既定のデバイス)。CPU バックエンドでは無視。
    pub gpu_device: Option<u32>,
    /// CPU スレッド数 (呼び出しスレッドを含む。None: min(8, ハードウェアスレッド数))。物理コアごとに 1 つが目安。
    pub threads: Option<u32>,
    /// スレッドごとの論理 CPU (空なら固定しない)。`[0]` は [`Engine::new`] を呼んだスレッドに適用される。macOS では無視。
    pub cpu_affinity: Vec<u32>,
    /// ワーカーが仕事の後に空回りして待つ時間 (None: 2000)。
    pub spin_us: Option<u32>,
    /// 1 発話の最長 (秒。None: モデルの上限 60)。小さくするとメモリが減る。
    pub max_seconds: Option<f32>,
    /// メモリに保持する、エンコード済みの本文と説明文の数 (それぞれ。None: 32)。
    pub cache_size: Option<u32>,
    /// このフレーム数 (25 / 秒) までの発話は、短い音声向けの復号器を使い 1 ブロックで返す (None: 32、Some(0): 無効)。
    pub short_frames: Option<u32>,
    /// 1 発話の条件トークン数の上限 (本文 + 声 + 説明文。None: 1024)。N 秒の参照音声は約 6.25 N + 1。
    pub max_context_tokens: Option<u32>,
}

/// 作成後に分かる情報。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Info {
    pub backend: Backend,
    pub model_kind: ModelKind,
    pub steps: u32,
    /// 出力のサンプルレート (48000)。
    pub sample_rate: u32,
    /// 潜在表現 1 フレームのサンプル数 (1920)。
    pub hop: u32,
    /// 25。
    pub frames_per_second: u32,
    pub latent_dim: u32,
    /// 1 発話の最長 (フレーム / 秒)。
    pub max_frames: u32,
    pub max_seconds: f32,
    pub threads: u32,
    pub has_speaker: bool,
    pub has_voice_caption: bool,
    pub has_style_caption: bool,
    pub has_duration: bool,
    pub max_text_tokens: u32,
    pub max_caption_tokens: u32,
    pub max_context_tokens: u32,
    pub max_ref_seconds: f32,
    /// [`Engine::read`] が 1 回に返す最大のサンプル数。この大きさのバッファならブロックが分割されない。
    pub max_block_samples: usize,
    /// codec のエンコーダの重みを識別する値 (保存した声に入る)。
    pub codec_id: u64,
    /// 作成にかかった時間。
    pub load_ms: f64,
}

/// 1 発話の指定。`Default` は本文なし・条件なし・seed 0・長さは予測のまま。
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    /// 読み上げる文章。正規化はエンジンの中。`[...]` の注記と `<whisper>...</whisper>` のようなタグはそのままモデルに渡る。
    pub text: &'a str,
    /// 参照音声から作った声。
    pub voice: Option<&'a Voice>,
    /// 声の説明文。指定すると `voice` は使われない。
    pub voice_caption: Option<&'a str>,
    /// 話し方の説明文。
    pub style_caption: Option<&'a str>,
    /// 同じ seed・文章・条件からは同じ音声になる。
    pub seed: u64,
    /// 予測した長さに掛ける倍率。
    pub duration_scale: f32,
    /// 予測せず、この長さ (秒) で生成する。
    pub seconds: Option<f32>,
    /// 最短 (秒)。
    pub min_seconds: f32,
    /// 最長 (秒。None: エンジンの上限)。
    pub max_seconds: Option<f32>,
    /// 生成した音声の終わりで切る。
    pub trim_tail: bool,
    /// 呼び出し側が発話の全体を待つ (最初のブロックを短くしない。合計の計算が少し減る)。
    pub whole: bool,
}

impl Default for Request<'_> {
    fn default() -> Self {
        Self {
            text: "",
            voice: None,
            voice_caption: None,
            style_caption: None,
            seed: 0,
            duration_scale: 1.0,
            seconds: None,
            min_seconds: 0.5,
            max_seconds: None,
            trim_tail: true,
            whole: false,
        }
    }
}

/// [`Engine::begin`] が返す、発話の長さなど。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JobInfo {
    /// [`Engine::read`] が合計で返すサンプル数。
    pub total_samples: usize,
    pub sample_rate: u32,
    /// 生成した潜在表現のフレーム数 (末尾を切る前)。
    pub frames: u32,
    pub text_tokens: u32,
    /// 末尾を切った。
    pub trimmed: bool,
    /// 長さ予測器の出力 (`seconds` を指定したときは None)。
    pub predicted_frames: Option<f32>,
    /// = total_samples / sample_rate。
    pub seconds: f32,
}

/// 現在 / 直近の発話の時間 (ms)。
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Times {
    /// 正規化、トークン化、本文のエンコード (キャッシュにあれば 0)。
    pub text_ms: f64,
    /// 説明文 (キャッシュにあれば 0)。
    pub conditions_ms: f64,
    /// 長さ予測。
    pub duration_ms: f64,
    /// 最初のノイズと条件の射影。
    pub context_ms: f64,
    /// サンプリング。
    pub sample_ms: f64,
    /// [`Engine::begin`] の全体。
    pub begin_ms: f64,
    /// 最初のブロックを復号した [`Engine::read`]。
    pub first_block_ms: f64,
    /// この発話のここまでの [`Engine::read`] の合計。
    pub decode_ms: f64,
    /// ここまでに復号したブロック数。
    pub blocks: u32,
}

/// 声の情報。
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct VoiceInfo {
    /// 潜在表現のフレーム数 (25 / 秒)。
    pub frames: u32,
    /// 発話の中で占める条件トークン数。
    pub tokens: u32,
    /// 使われた音声の長さ (秒)。
    pub seconds: f32,
    /// 音声が上限 (`max_ref_seconds`) より長く、切られた。
    pub truncated: bool,
    /// 音声 → 潜在表現 (読み込んだ声では 0)。
    pub encode_ms: f64,
    /// 潜在表現 → 話者の条件。
    pub speaker_ms: f64,
}

/// エンジンのハンドル。最後の持ち主 ([`Engine`] か、cancel の最中の [`Canceller`]) が手放したときに破棄する。
struct Handle(NonNull<sys::irn_tts>);

// SAFETY: エンジンは同じハンドルへの複数スレッドからの呼び出しを内部で直列化する (irn_tts.h の Threading)。
// 破棄は Arc の最後の参照が消えたときだけなので、ほかの呼び出しと重ならない。
unsafe impl Send for Handle {}
unsafe impl Sync for Handle {}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: irn_tts_create が返したポインタで、破棄は 1 回だけ。
        unsafe { sys::irn_tts_destroy(self.0.as_ptr()) }
    }
}

/// 音声合成エンジン。作成に数秒かかり、約 5 GB のメモリを使う。
pub struct Engine {
    handle: Arc<Handle>,
    info: Info,
}

impl Engine {
    pub fn new(config: &Config) -> Result<Engine> {
        use_dev_backend_dir();
        let model = c_path(&config.model)?;
        let codec = c_path(&config.codec)?;
        let tokenizer = config.tokenizer_dir.as_deref().map(c_path).transpose()?;
        let affinity: Vec<i32> = config.cpu_affinity.iter().map(|&c| c as i32).collect();
        // SAFETY: ゼロ埋めはこの構造体 (整数、浮動小数、ポインタ) として有効で、直後に init が既定値を入れる。
        let mut c: sys::irn_tts_config = unsafe { std::mem::zeroed() };
        unsafe { sys::irn_tts_config_init(&mut c) };
        c.model_path = model.as_ptr();
        c.tokenizer_dir = opt_ptr(&tokenizer);
        c.codec_path = codec.as_ptr();
        c.backend = config.backend.id();
        c.gpu_device = config.gpu_device.map_or(-1, |d| d as i32);
        c.threads = config.threads.map_or(0, |t| t as i32);
        if !affinity.is_empty() {
            c.cpu_affinity = affinity.as_ptr();
            c.n_cpu_affinity = affinity.len() as i32;
        }
        c.spin_us = config.spin_us.map_or(-1, |s| s as i32);
        c.max_seconds = config.max_seconds.unwrap_or(0.0);
        c.cache_size = config.cache_size.map_or(0, |n| n as i32);
        c.short_frames = config.short_frames.map_or(-1, |n| n as i32);
        c.max_context_tokens = config.max_context_tokens.map_or(0, |n| n as i32);
        let mut raw = std::ptr::null_mut();
        // SAFETY: c の中のポインタ (パスと affinity) は、この呼び出しの間ずっと有効。
        check(unsafe { sys::irn_tts_create(&c, &mut raw) })?;
        let handle = Arc::new(Handle(
            NonNull::new(raw).expect("irn_tts_create returned OK with a null engine"),
        ));
        let mut i = sys::irn_tts_info::default();
        // SAFETY: 作成したばかりの有効なエンジン。
        check(unsafe { sys::irn_tts_get_info(raw, &mut i) })?;
        let info = Info {
            backend: Backend::from_id(i.backend),
            model_kind: ModelKind::from_id(i.model_kind),
            steps: i.steps.max(0) as u32,
            sample_rate: i.sample_rate.max(0) as u32,
            hop: i.hop.max(0) as u32,
            frames_per_second: i.frames_per_second.max(0) as u32,
            latent_dim: i.latent_dim.max(0) as u32,
            max_frames: i.max_frames.max(0) as u32,
            max_seconds: i.max_seconds,
            threads: i.threads.max(0) as u32,
            has_speaker: i.has_speaker != 0,
            has_voice_caption: i.has_voice_caption != 0,
            has_style_caption: i.has_style_caption != 0,
            has_duration: i.has_duration != 0,
            max_text_tokens: i.max_text_tokens.max(0) as u32,
            max_caption_tokens: i.max_caption_tokens.max(0) as u32,
            max_context_tokens: i.max_context_tokens.max(0) as u32,
            max_ref_seconds: i.max_ref_seconds,
            max_block_samples: i.max_block_samples.max(0) as usize,
            codec_id: i.codec_id,
            load_ms: i.load_ms,
        };
        Ok(Engine { handle, info })
    }

    fn raw(&self) -> *mut sys::irn_tts {
        self.handle.0.as_ptr()
    }

    pub fn info(&self) -> &Info {
        &self.info
    }

    /// 実行中の発話を別スレッドから止めるためのハンドル。エンジンより長く持っていてよい (エンジンが無くなれば何もしない)。
    pub fn canceller(&self) -> Canceller {
        Canceller(Arc::downgrade(&self.handle))
    }

    /// 参照音声から声を作る。`pcm` は `channels` チャンネルを交互に並べた float32 ([-1, 1])、`sample_rate` は
    /// 1000 Hz 以上の任意のレート (中で変換する)。`max_ref_seconds` を超える分は使われない。
    /// 最初の呼び出しでは codec のエンコーダと話者エンコーダも読み込む (1 秒未満、約 0.5 GB)。
    pub fn voice_from_pcm(
        &mut self,
        pcm: &[f32],
        sample_rate: u32,
        channels: u32,
    ) -> Result<Voice> {
        if channels == 0 || !pcm.len().is_multiple_of(channels as usize) {
            return Err(Error::Argument(format!(
                "pcm length {} is not a multiple of channels {channels}",
                pcm.len()
            )));
        }
        let frames = (pcm.len() / channels as usize) as i64;
        let mut raw = std::ptr::null_mut();
        // SAFETY: pcm は frames * channels 個の float で、呼び出しの間だけ読まれる。
        check(unsafe {
            sys::irn_voice_from_pcm(
                self.raw(),
                pcm.as_ptr(),
                frames,
                sample_rate as i32,
                channels as i32,
                &mut raw,
            )
        })?;
        Voice::from_raw(raw, &self.handle)
    }

    /// [`Voice::save`] のデータから、このエンジン用の声を作り直す (話者の条件だけ計算する)。
    /// このエンジンの codec や前処理に合わなければ [`Error::Voice`]。そのときは音声から作り直す。
    pub fn load_voice(&mut self, blob: &[u8]) -> Result<Voice> {
        let mut raw = std::ptr::null_mut();
        // SAFETY: blob は呼び出しの間だけ読まれる。
        check(unsafe {
            sys::irn_voice_load(self.raw(), blob.as_ptr().cast(), blob.len(), &mut raw)
        })?;
        Voice::from_raw(raw, &self.handle)
    }

    fn with_request<T>(
        &mut self,
        request: &Request<'_>,
        call: impl FnOnce(*mut sys::irn_tts, &sys::irn_request) -> Result<T>,
    ) -> Result<T> {
        if let Some(voice) = request.voice
            && !Weak::ptr_eq(&voice.engine, &Arc::downgrade(&self.handle))
        {
            return Err(Error::Argument(
                "the voice belongs to another engine".into(),
            ));
        }
        let text = c_text(request.text, "text")?;
        let voice_caption = request
            .voice_caption
            .map(|t| c_text(t, "voice_caption"))
            .transpose()?;
        let style_caption = request
            .style_caption
            .map(|t| c_text(t, "style_caption"))
            .transpose()?;
        // SAFETY: ゼロ埋めはこの構造体として有効で、直後に init が既定値を入れる。
        let mut r: sys::irn_request = unsafe { std::mem::zeroed() };
        unsafe { sys::irn_request_init(&mut r) };
        r.text = text.as_ptr();
        r.voice = request
            .voice
            .map_or(std::ptr::null(), |v| v.raw.as_ptr().cast_const());
        r.voice_caption = opt_ptr(&voice_caption);
        r.style_caption = opt_ptr(&style_caption);
        r.seed = request.seed;
        r.duration_scale = request.duration_scale;
        r.seconds = request.seconds.unwrap_or(0.0);
        r.min_seconds = request.min_seconds;
        r.max_seconds = request.max_seconds.unwrap_or(0.0);
        r.trim_tail = request.trim_tail as i32;
        r.whole = request.whole as i32;
        // r の中のポインタ (文字列と声) は、call が戻るまで有効 (声は request が借りている)。
        call(self.raw(), &r)
    }

    /// この指定で [`Engine::begin`] が生成する長さ (秒) を、合成せずに求める (末尾を切ると、これより短くなることはある)。
    /// 本文と説明文をエンコードし、続く `begin` のために保持する。
    pub fn predict(&mut self, request: &Request<'_>) -> Result<f32> {
        self.with_request(request, |tts, r| {
            let mut seconds = 0.0f32;
            // SAFETY: tts は有効なエンジン、r は with_request が用意した指定。
            check(unsafe { sys::irn_tts_predict(tts, r, &mut seconds) })?;
            Ok(seconds)
        })
    }

    /// 発話を始め、サンプリングの終わりまで進める。戻った時点で長さが決まっている。
    /// 最後まで読んでいない前の発話は捨てられる。
    pub fn begin(&mut self, request: &Request<'_>) -> Result<JobInfo> {
        self.with_request(request, |tts, r| {
            let mut j = sys::irn_job_info::default();
            // SAFETY: tts は有効なエンジン、r は with_request が用意した指定。
            check(unsafe { sys::irn_tts_begin(tts, r, &mut j) })?;
            Ok(JobInfo {
                total_samples: j.total_samples.max(0) as usize,
                sample_rate: j.sample_rate.max(0) as u32,
                frames: j.frames.max(0) as u32,
                text_tokens: j.text_tokens.max(0) as u32,
                trimmed: j.trimmed != 0,
                predicted_frames: (!j.predicted_frames.is_nan()).then_some(j.predicted_frames),
                seconds: j.seconds,
            })
        })
    }

    /// 次のブロックを復号して `out` に書く (48 kHz モノラル)。戻り値は (書いたサンプル数, 発話の最後まで渡したか)。
    /// 1 回の呼び出しが返すのは多くて 1 ブロックで、`out` に入りきらない分はエンジンが持ち、次の呼び出しで先に返す
    /// (`out` は空でなければどんな長さでもよい)。最後まで渡したと返るまで繰り返す。
    pub fn read(&mut self, out: &mut [f32]) -> Result<(usize, bool)> {
        let cap = out.len().min(i32::MAX as usize) as i32;
        let (mut n, mut done) = (0i32, 0i32);
        // SAFETY: out は cap 個以上の書き込み可能な float。
        check(unsafe { sys::irn_tts_read(self.raw(), out.as_mut_ptr(), cap, &mut n, &mut done) })?;
        Ok((n.max(0) as usize, done != 0))
    }

    /// `begin` と `read` をまとめたもの: 発話の全体を 1 つの `Vec` で返す。
    pub fn synthesize(&mut self, request: &Request<'_>) -> Result<Vec<f32>> {
        let job = self.begin(request)?;
        let mut audio = vec![0.0f32; job.total_samples];
        let mut at = 0;
        loop {
            let (n, done) = self.read(&mut audio[at..])?;
            at += n;
            if done {
                audio.truncate(at);
                return Ok(audio);
            }
            if at == audio.len() {
                // 申告より長い (起きないはず)。残りを受け取れるように広げる
                audio.resize(at + self.info.max_block_samples.max(1), 0.0);
            }
        }
    }

    /// 現在 / 直近の発話の時間。
    pub fn times(&self) -> Times {
        let mut t = sys::irn_times::default();
        // SAFETY: 有効なエンジンと書き込み先。失敗しても t はゼロのまま。
        unsafe { sys::irn_tts_get_times(self.raw(), &mut t) };
        Times {
            text_ms: t.text_ms,
            conditions_ms: t.conditions_ms,
            duration_ms: t.duration_ms,
            context_ms: t.context_ms,
            sample_ms: t.sample_ms,
            begin_ms: t.begin_ms,
            first_block_ms: t.first_block_ms,
            decode_ms: t.decode_ms,
            blocks: t.blocks.max(0) as u32,
        }
    }

    /// エンジンが文章に使うトークン ID (BOS を含む)。長い文章をトークン数で分割する呼び出し側と、照合のためのもの。
    pub fn tokenize(&mut self, text: &str, kind: TextKind) -> Result<Vec<i32>> {
        let text = c_text(text, "text")?;
        let kind = match kind {
            TextKind::Body => sys::IRN_TEXT_BODY,
            TextKind::VoiceCaption => sys::IRN_TEXT_VOICE_CAPTION,
            TextKind::StyleCaption => sys::IRN_TEXT_STYLE_CAPTION,
        };
        let mut n = 0i32;
        // SAFETY: ids が NULL で cap が 0 のときは数だけを返す。
        check(unsafe {
            sys::irn_tts_tokenize(
                self.raw(),
                text.as_ptr(),
                kind,
                std::ptr::null_mut(),
                0,
                &mut n,
            )
        })?;
        let mut ids = vec![0i32; n.max(0) as usize];
        // SAFETY: ids は n 個の書き込み可能な領域。
        check(unsafe {
            sys::irn_tts_tokenize(self.raw(), text.as_ptr(), kind, ids.as_mut_ptr(), n, &mut n)
        })?;
        ids.truncate(n.max(0) as usize);
        Ok(ids)
    }
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine").field("info", &self.info).finish()
    }
}

/// 実行中の発話を止めるハンドル ([`Engine::canceller`])。複製でき、どのスレッドからでも使える。
#[derive(Clone)]
pub struct Canceller(Weak<Handle>);

impl Canceller {
    /// 実行中の [`Engine::begin`] / [`Engine::read`] / [`Engine::synthesize`] を次の確認点 (begin の段とサンプリングの
    /// ステップの間、read のブロックの間) で止める。止められた呼び出しは [`Error::Cancelled`] を返し、発話は捨てられる。
    /// 何も実行中でなければ、読まれるのを待っている発話を捨てる (次の `read` が [`Error::Cancelled`])。
    /// そのあとの `begin` は普通に始まる。戻り値は、エンジンがまだあって伝えられたか。
    pub fn cancel(&self) -> bool {
        match self.0.upgrade() {
            // SAFETY: Arc を持っている間エンジンは破棄されない。cancel はほかの呼び出しの最中に呼んでよい唯一の関数。
            Some(handle) => unsafe { sys::irn_tts_cancel(handle.0.as_ptr()) == sys::IRN_TTS_OK },
            None => false,
        }
    }
}

impl fmt::Debug for Canceller {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Canceller")
    }
}

/// 参照音声から作った条件。作ったエンジンの発話にだけ使える (ほかのエンジンに渡すと [`Error::Argument`])。
/// エンジンを破棄した後も、保存と破棄はできる。
pub struct Voice {
    raw: NonNull<sys::irn_voice>,
    engine: Weak<Handle>,
    info: VoiceInfo,
}

// SAFETY: 声は作成後に変更されない。エンジンが読むのは `Request` が借りている間 (begin / predict の中) だけ。
unsafe impl Send for Voice {}
unsafe impl Sync for Voice {}

impl Voice {
    fn from_raw(raw: *mut sys::irn_voice, engine: &Arc<Handle>) -> Result<Voice> {
        let raw = NonNull::new(raw).expect("the engine returned OK with a null voice");
        let mut i = sys::irn_voice_info::default();
        // SAFETY: 作成したばかりの有効な声。
        let code = unsafe { sys::irn_voice_get_info(raw.as_ptr(), &mut i) };
        let voice = Voice {
            raw,
            engine: Arc::downgrade(engine),
            info: VoiceInfo {
                frames: i.frames.max(0) as u32,
                tokens: i.tokens.max(0) as u32,
                seconds: i.seconds,
                truncated: i.truncated != 0,
                encode_ms: i.encode_ms,
                speaker_ms: i.speaker_ms,
            },
        };
        check(code)?; // 失敗した場合も voice の Drop が破棄する
        Ok(voice)
    }

    pub fn info(&self) -> &VoiceInfo {
        &self.info
    }

    /// 声の潜在表現を取り出す (モデルに依存する部分は含まない)。先頭に形式の版、codec の重みの識別子、前処理の設定が入る。
    /// リトルエンディアンで、そのままファイルに保存できる。[`Engine::load_voice`] で読み込む。
    pub fn save(&self) -> Result<Vec<u8>> {
        let mut size = 0usize;
        // SAFETY: buf が NULL で cap が 0 のときは大きさだけを返す。
        check(unsafe {
            sys::irn_voice_save(self.raw.as_ptr(), std::ptr::null_mut(), 0, &mut size)
        })?;
        let mut blob = vec![0u8; size];
        // SAFETY: blob は size バイトの書き込み可能な領域。
        check(unsafe {
            sys::irn_voice_save(
                self.raw.as_ptr(),
                blob.as_mut_ptr().cast(),
                blob.len(),
                &mut size,
            )
        })?;
        blob.truncate(size);
        Ok(blob)
    }
}

impl Drop for Voice {
    fn drop(&mut self) {
        // SAFETY: エンジンが返したポインタで、破棄は 1 回だけ。借用の規則により、この声を使う呼び出しは実行中でない。
        unsafe { sys::irn_voice_destroy(self.raw.as_ptr()) }
    }
}

impl fmt::Debug for Voice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Voice").field("info", &self.info).finish()
    }
}
