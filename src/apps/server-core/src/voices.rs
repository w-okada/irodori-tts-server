//! 声の保管庫。声 = 参照音声と説明文、名前と設定をまとめたもの。データディレクトリの下に、声ごとのフォルダを持つ:
//!
//! ```text
//! voices/<id>/meta.json        名前、説明文 (声 / 話し方の既定)、設定
//!             icon             アイコンの画像 (任意。PNG / JPEG / WebP / GIF をそのまま)
//!             ref.wav          参照音声 (任意。取り込んだファイルそのまま)
//!             latent-<rev>.bin 参照音声の潜在表現のキャッシュ (エンジンが作る。消しても作り直される)
//! ```
//!
//! 説明文は文章のまま保管する (エンコード結果はエンジンがメモリ上に持つ)。潜在表現は codec だけに依存するので、
//! モデルを替えても使える。codec が替わった場合はエンジンが読み込みを断り、参照音声から作り直す。
use crate::{
    error::{ServerCoreError, ServerCoreResult},
    store::{check_id, is_uuid, new_uuid, read_json, unix_now, write_atomic, write_json},
    wav,
};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

/// 参照音声のファイルの上限 (バイト)。使われるのは先頭の数十秒だけ。
pub const MAX_REF_BYTES: usize = 100 << 20;
pub const MAX_ICON_BYTES: usize = 5 << 20;
const MAX_CAPTION_CHARS: usize = 1000;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct VoiceSettings {
    /// 予測した長さに掛ける倍率 (0.5〜2。大きいほどゆっくり)。
    pub duration_scale: f64,
    /// 乱数の種 (null: 発話ごとに変える)。
    pub seed: Option<u64>,
    /// 参照音声と声の説明文の両方があるとき、説明文の方を使う (既定は参照音声)。
    pub prefer_caption: bool,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self {
            duration_scale: 1.0,
            seed: None,
            prefer_caption: false,
        }
    }
}

impl VoiceSettings {
    pub fn validate(&self) -> ServerCoreResult<()> {
        if !(0.5..=2.0).contains(&self.duration_scale) {
            return Err(ServerCoreError::invalid(
                "duration_scale must be between 0.5 and 2",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct VoiceMeta {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// 声の説明文 (空: なし)。参照音声の代わりに声を決める。
    #[serde(default)]
    pub voice_caption: String,
    /// 話し方の説明文の既定 (空: なし)。発話ごとに上書きできる。
    #[serde(default)]
    pub style_caption: String,
    #[serde(default)]
    pub has_ref: bool,
    /// 参照音声の長さ (秒)、サンプルレート、チャンネル数、ファイルの大きさ。
    #[serde(default)]
    pub ref_seconds: f64,
    #[serde(default)]
    pub ref_sample_rate: u32,
    #[serde(default)]
    pub ref_channels: u32,
    #[serde(default)]
    pub ref_bytes: u64,
    /// 参照音声を登録 / 差し替え / 削除するたびに増える (潜在表現のキャッシュと、読み込み済みの声の判定用)。
    #[serde(default)]
    pub ref_rev: u64,
    #[serde(default)]
    pub has_icon: bool,
    /// アイコンの MIME 型 (`image/png` など)。
    #[serde(default)]
    pub icon_type: String,
    /// アイコンを替えるたびに増える (画面が古い画像を使い続けないように)。
    #[serde(default)]
    pub icon_rev: u64,
    #[serde(default)]
    pub settings: VoiceSettings,
    pub created_unix: u64,
}

/// 画像の先頭の数バイトから種類を見分ける (拡張子や申告は信用しない)。
fn image_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        Some("image/jpeg")
    } else if bytes.len() > 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else {
        None
    }
}

/// 声の情報の変更 (None: 変えない)。
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct VoicePatch {
    pub name: Option<String>,
    pub description: Option<String>,
    pub voice_caption: Option<String>,
    pub style_caption: Option<String>,
    pub settings: Option<VoiceSettings>,
}

pub struct VoiceStore {
    root: PathBuf,
    /// meta.json の読み替え (読む → 変える → 書く) を直列にする。
    lock: Mutex<()>,
    rev: AtomicU64,
    /// 開いたときに id を UUID に付け替えた声 (前の id, 新しい id)。
    renamed: Vec<(String, String)>,
}

fn check_name(name: &str) -> ServerCoreResult<&str> {
    let name = name.trim();
    if name.is_empty() || name.chars().count() > 100 {
        return Err(ServerCoreError::invalid(
            "the name must have 1 to 100 characters",
        ));
    }
    Ok(name)
}

fn check_caption(text: &str, what: &str) -> ServerCoreResult<String> {
    let text = text.trim();
    if text.chars().count() > MAX_CAPTION_CHARS {
        return Err(ServerCoreError::invalid(format!(
            "{what} is too long (at most {MAX_CAPTION_CHARS} characters)"
        )));
    }
    Ok(text.to_string())
}

impl VoiceStore {
    pub fn open(data_dir: &Path) -> ServerCoreResult<VoiceStore> {
        let root = data_dir.join("voices");
        fs::create_dir_all(&root)
            .map_err(|e| ServerCoreError::io(&root.display().to_string(), e))?;
        let mut store = VoiceStore {
            root,
            lock: Mutex::new(()),
            rev: AtomicU64::new(0),
            renamed: Vec::new(),
        };
        store.migrate_ids();
        Ok(store)
    }

    /// 前の版で作った声 (id が名前から作った文字列) に、UUID を振り直す。フォルダ名と meta.json の id を付け替える。
    /// 失敗した声は、前の id のまま残す。
    fn migrate_ids(&mut self) {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return;
        };
        let old_ids: Vec<String> = entries
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter(|id| !is_uuid(id))
            .collect();
        for old in old_ids {
            let Ok(mut meta) = self.get(&old) else {
                continue; // 声のフォルダではない
            };
            let new = new_uuid();
            if fs::rename(self.root.join(&old), self.root.join(&new)).is_err() {
                continue;
            }
            meta.id = new.clone();
            if self.save(&meta).is_ok() {
                self.renamed.push((old, new));
            }
        }
    }

    /// 開いたときに id を UUID に付け替えた声 (前の id, 新しい id)。
    pub fn renamed(&self) -> &[(String, String)] {
        &self.renamed
    }

    /// 一覧か中身が変わるたびに増える。
    pub fn rev(&self) -> u64 {
        self.rev.load(Ordering::Relaxed)
    }

    fn dir(&self, id: &str) -> ServerCoreResult<PathBuf> {
        check_id(id, "voice")?;
        Ok(self.root.join(id))
    }

    pub fn get(&self, id: &str) -> ServerCoreResult<VoiceMeta> {
        let meta = self.dir(id)?.join("meta.json");
        if !meta.is_file() {
            return Err(ServerCoreError::not_found(format!("voice not found: {id}")));
        }
        read_json(&meta)
    }

    /// 作成順 (同時刻なら id 順)。
    pub fn list(&self) -> ServerCoreResult<Vec<VoiceMeta>> {
        let entries = fs::read_dir(&self.root)
            .map_err(|e| ServerCoreError::io(&self.root.display().to_string(), e))?;
        let mut out: Vec<VoiceMeta> = entries
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter_map(|id| self.get(&id).ok())
            .collect();
        out.sort_by(|a, b| (a.created_unix, &a.id).cmp(&(b.created_unix, &b.id)));
        Ok(out)
    }

    fn save(&self, meta: &VoiceMeta) -> ServerCoreResult<()> {
        write_json(&self.dir(&meta.id)?.join("meta.json"), meta)?;
        self.rev.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// 空の声を作る (参照音声と説明文は後から入れる)。
    pub fn create(&self, name: &str) -> ServerCoreResult<VoiceMeta> {
        let name = check_name(name)?;
        let _guard = self.lock.lock().unwrap();
        let id = new_uuid();
        let dir = self.root.join(&id);
        fs::create_dir_all(&dir).map_err(|e| ServerCoreError::io(&dir.display().to_string(), e))?;
        let meta = VoiceMeta {
            id,
            name: name.to_string(),
            description: String::new(),
            voice_caption: String::new(),
            style_caption: String::new(),
            has_ref: false,
            ref_seconds: 0.0,
            ref_sample_rate: 0,
            ref_channels: 0,
            ref_bytes: 0,
            ref_rev: 0,
            has_icon: false,
            icon_type: String::new(),
            icon_rev: 0,
            settings: VoiceSettings::default(),
            created_unix: unix_now(),
        };
        if let Err(e) = self.save(&meta) {
            let _ = fs::remove_dir_all(&dir);
            return Err(e);
        }
        Ok(meta)
    }

    pub fn update(&self, id: &str, patch: &VoicePatch) -> ServerCoreResult<VoiceMeta> {
        let _guard = self.lock.lock().unwrap();
        let mut meta = self.get(id)?;
        if let Some(name) = &patch.name {
            meta.name = check_name(name)?.to_string();
        }
        if let Some(description) = &patch.description {
            if description.chars().count() > 2000 {
                return Err(ServerCoreError::invalid("the description is too long"));
            }
            meta.description = description.clone();
        }
        if let Some(text) = &patch.voice_caption {
            meta.voice_caption = check_caption(text, "voice_caption")?;
        }
        if let Some(text) = &patch.style_caption {
            meta.style_caption = check_caption(text, "style_caption")?;
        }
        if let Some(settings) = &patch.settings {
            settings.validate()?;
            meta.settings = settings.clone();
        }
        self.save(&meta)?;
        Ok(meta)
    }

    fn remove_latents(dir: &Path) {
        for entry in fs::read_dir(dir).into_iter().flatten().flatten() {
            if entry.file_name().to_string_lossy().starts_with("latent-") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    /// 参照音声 (WAV) を登録 / 差し替える。読める WAV かを確かめてから置く。
    pub fn set_ref(&self, id: &str, wav_bytes: &[u8]) -> ServerCoreResult<VoiceMeta> {
        if wav_bytes.len() > MAX_REF_BYTES {
            return Err(ServerCoreError::new(
                "too_large",
                "the reference audio is too large",
            ));
        }
        let audio = wav::parse(wav_bytes)?;
        if audio.seconds() < 0.5 {
            return Err(ServerCoreError::invalid(
                "the reference audio is shorter than 0.5 seconds",
            ));
        }
        let _guard = self.lock.lock().unwrap();
        let mut meta = self.get(id)?;
        let dir = self.dir(id)?;
        write_atomic(&dir.join("ref.wav"), wav_bytes)
            .map_err(|e| ServerCoreError::io("ref.wav", e))?;
        Self::remove_latents(&dir);
        meta.has_ref = true;
        meta.ref_seconds = audio.seconds();
        meta.ref_sample_rate = audio.sample_rate;
        meta.ref_channels = audio.channels;
        meta.ref_bytes = wav_bytes.len() as u64;
        meta.ref_rev += 1;
        self.save(&meta)?;
        Ok(meta)
    }

    pub fn remove_ref(&self, id: &str) -> ServerCoreResult<VoiceMeta> {
        let _guard = self.lock.lock().unwrap();
        let mut meta = self.get(id)?;
        let dir = self.dir(id)?;
        let _ = fs::remove_file(dir.join("ref.wav"));
        Self::remove_latents(&dir);
        meta.has_ref = false;
        meta.ref_seconds = 0.0;
        meta.ref_sample_rate = 0;
        meta.ref_channels = 0;
        meta.ref_bytes = 0;
        meta.ref_rev += 1;
        self.save(&meta)?;
        Ok(meta)
    }

    pub fn set_icon(&self, id: &str, bytes: &[u8]) -> ServerCoreResult<VoiceMeta> {
        if bytes.len() > MAX_ICON_BYTES {
            return Err(ServerCoreError::new("too_large", "the icon is too large"));
        }
        let kind = image_type(bytes)
            .ok_or_else(|| ServerCoreError::invalid("the icon must be PNG, JPEG, WebP or GIF"))?;
        let _guard = self.lock.lock().unwrap();
        let mut meta = self.get(id)?;
        write_atomic(&self.dir(id)?.join("icon"), bytes)
            .map_err(|e| ServerCoreError::io("icon", e))?;
        meta.has_icon = true;
        meta.icon_type = kind.into();
        meta.icon_rev += 1;
        self.save(&meta)?;
        Ok(meta)
    }

    pub fn remove_icon(&self, id: &str) -> ServerCoreResult<VoiceMeta> {
        let _guard = self.lock.lock().unwrap();
        let mut meta = self.get(id)?;
        let _ = fs::remove_file(self.dir(id)?.join("icon"));
        meta.has_icon = false;
        meta.icon_type.clear();
        meta.icon_rev += 1;
        self.save(&meta)?;
        Ok(meta)
    }

    /// アイコンの MIME 型と中身。
    pub fn icon(&self, id: &str) -> ServerCoreResult<(String, Vec<u8>)> {
        let meta = self.get(id)?;
        let bytes = fs::read(self.dir(id)?.join("icon"))
            .map_err(|_| ServerCoreError::not_found(format!("voice {id} has no icon")))?;
        Ok((meta.icon_type, bytes))
    }

    /// 全部の声の潜在表現のキャッシュを消す。消したバイト数を返す。
    pub fn clear_latents(&self) -> u64 {
        let _guard = self.lock.lock().unwrap();
        let mut freed = 0;
        for voice in fs::read_dir(&self.root).into_iter().flatten().flatten() {
            for entry in fs::read_dir(voice.path()).into_iter().flatten().flatten() {
                if crate::data::is_latent(&entry.path()) {
                    freed += entry.metadata().map(|m| m.len()).unwrap_or(0);
                    let _ = fs::remove_file(entry.path());
                }
            }
        }
        freed
    }

    /// 参照音声のファイルの中身 (試聴用)。
    pub fn ref_bytes(&self, id: &str) -> ServerCoreResult<Vec<u8>> {
        let path = self.dir(id)?.join("ref.wav");
        fs::read(&path)
            .map_err(|_| ServerCoreError::not_found(format!("voice {id} has no reference audio")))
    }

    pub fn delete(&self, id: &str) -> ServerCoreResult<()> {
        let _guard = self.lock.lock().unwrap();
        let dir = self.dir(id)?;
        if !dir.is_dir() {
            return Err(ServerCoreError::not_found(format!("voice not found: {id}")));
        }
        fs::remove_dir_all(&dir).map_err(|e| ServerCoreError::io(&dir.display().to_string(), e))?;
        self.rev.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    fn latent_path(&self, meta: &VoiceMeta) -> ServerCoreResult<PathBuf> {
        Ok(self
            .dir(&meta.id)?
            .join(format!("latent-{}.bin", meta.ref_rev)))
    }

    /// 潜在表現のキャッシュ (無ければ None)。
    pub(crate) fn latent(&self, meta: &VoiceMeta) -> Option<Vec<u8>> {
        fs::read(self.latent_path(meta).ok()?).ok()
    }

    /// 潜在表現のキャッシュを書く。失敗しても合成は続けられるので、エラーは返さない。
    pub(crate) fn store_latent(&self, meta: &VoiceMeta, blob: &[u8]) {
        let _guard = self.lock.lock().unwrap();
        // 書く前に参照音声が差し替わっていたら、古い音声の潜在表現なので捨てる
        if self
            .get(&meta.id)
            .is_ok_and(|now| now.ref_rev == meta.ref_rev)
            && let Ok(path) = self.latent_path(meta)
        {
            let _ = write_atomic(&path, blob);
        }
    }
}
