//! server-core: Irodori 音声合成アプリのサーバの中核 (モデルと声の管理・設定・合成スレッド。GUI なし、ネットワークなし)。
//!
//! 用語: 「コア API」は合成エンジンの層 (C の `irn_tts_*` とそのバインディング [`irn`]) を指す。
//! この crate (server-core) はコア API ではなく、その上のアプリ層で、合成はすべてコア API を通して行う。
//!
//! - [`ServerCore`]: 状態機械。エンジンの読み込み、発話の待ち行列、長い文章の分割を持つ。制御は `&self` のメソッドで、
//!   REST などの制御層はこれを呼ぶだけ。
//! - [`ModelStore`]: モデル (model.safetensors + tokenizer) と、全モデル共通の codec。
//! - [`VoiceStore`]: 声 (参照音声、声の説明文、話し方の説明文の既定、名前と設定、潜在表現のキャッシュ)。
//! - 出力は波形のブロックの列 ([`Speech`])。再生や配信は上の層の仕事で、この crate は音声デバイスに触れない。
pub mod data;
pub mod downloads;
pub mod error;
mod fetch;
pub mod log;
pub mod models;
pub mod runtime;
pub mod service;
pub mod settings;
pub mod split;
mod store;
pub mod stretch;
pub mod voices;
pub mod wav;

pub use data::{DataUsage, ResetReport};
pub use downloads::DownloadStatus;
pub use error::{ServerCoreError, ServerCoreResult};
pub use log::{LogLine, Logs};
pub use models::{CodecStatus, ModelMeta, ModelStore};
pub use service::{
    EngineStatus, ServerCore, ServerCoreOptions, SpeakRequest, Speech, SpeechEvent, SpeechStats,
    State, Status,
};
pub use settings::GlobalSettings;
pub use store::valid_id;
pub use voices::{VoiceMeta, VoicePatch, VoiceSettings, VoiceStore};

/// バックエンドの一覧 (使えない場合は理由つき)。
pub fn backends() -> Vec<irn::BackendStatus> {
    irn::backends()
}

/// この OS 向けのバックエンドか (cpu は全部、cuda = Linux、dx = Windows、metal = macOS)。
pub fn backend_for_this_os(backend: irn::Backend) -> bool {
    match backend {
        irn::Backend::Cpu => true,
        irn::Backend::Cuda => cfg!(target_os = "linux"),
        irn::Backend::Dx => cfg!(windows),
        irn::Backend::Metal => cfg!(target_os = "macos"),
    }
}

/// GPU バックエンドのライブラリ (`libirn_cuda.so` / `irn_dx.dll` / `libirn_metal.dylib`) を探すフォルダを決める。
/// 指定しなければ、環境変数 `IRN_BACKEND_DIR` → 実行ファイルと同じフォルダ → OS の検索パスの順に探す。
pub fn set_backend_dir(dir: &std::path::Path) -> Result<(), ServerCoreError> {
    irn::set_backend_dir(Some(dir)).map_err(|e| ServerCoreError::invalid(e.to_string()))
}
pub use store::is_uuid as store_is_uuid;
