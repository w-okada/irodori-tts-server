//! データディレクトリの使用量 (画面の「データ」が読む)。
use serde::Serialize;
use std::{fs, path::Path};

#[derive(Clone, Debug, Default, Serialize)]
pub struct DataUsage {
    /// モデル (model.safetensors と tokenizer)。ハードリンクで取り込んだものも、ファイルの大きさで数える。
    pub models_bytes: u64,
    pub codec_bytes: u64,
    /// 声 (参照音声、アイコン、設定)。キャッシュは含まない。
    pub voices_bytes: u64,
    /// 参照音声の潜在表現のキャッシュ (消しても、次に使うときに作り直される)。
    pub cache_bytes: u64,
    /// 取得の途中のファイル (中断した分)。
    pub downloads_bytes: u64,
    /// 取得した GPU 用のライブラリ (Linux の CUDA ランタイム。[`crate::runtime`])。
    pub runtime_bytes: u64,
    pub models: usize,
    pub voices: usize,
    /// 設定ファイルがあるか。
    pub settings: bool,
}

/// 初期化で選べる区分。
pub const RESET_TARGETS: [&str; 7] = [
    "settings",
    "voices",
    "cache",
    "models",
    "codec",
    "downloads",
    "runtime",
];

#[derive(Clone, Debug, Serialize)]
pub struct ResetReport {
    /// 実行した区分。
    pub done: Vec<String>,
    pub freed_bytes: u64,
    /// 消せなかったもの (区分と理由)。
    pub failed: Vec<String>,
}

fn walk(dir: &Path, f: &mut dyn FnMut(&Path, u64)) {
    for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        match entry.metadata() {
            Ok(m) if m.is_dir() => walk(&path, f),
            Ok(m) => f(&path, m.len()),
            Err(_) => {}
        }
    }
}

pub(crate) fn is_latent(path: &Path) -> bool {
    path.file_name()
        .is_some_and(|n| n.to_string_lossy().starts_with("latent-"))
}

pub fn usage(data_dir: &Path) -> DataUsage {
    let mut u = DataUsage::default();
    walk(&data_dir.join("models"), &mut |_, n| u.models_bytes += n);
    walk(&data_dir.join("codec"), &mut |_, n| u.codec_bytes += n);
    walk(&data_dir.join("voices"), &mut |p, n| {
        if is_latent(p) {
            u.cache_bytes += n
        } else {
            u.voices_bytes += n
        }
    });
    walk(&data_dir.join("downloads"), &mut |_, n| {
        u.downloads_bytes += n
    });
    walk(&data_dir.join("runtime"), &mut |_, n| u.runtime_bytes += n);
    let metas = |name: &str| {
        fs::read_dir(data_dir.join(name))
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().join("meta.json").is_file())
            .count()
    };
    u.models = metas("models");
    u.voices = metas("voices");
    u.settings = data_dir.join("settings.json").is_file();
    u
}
