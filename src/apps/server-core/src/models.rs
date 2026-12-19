//! モデルの保管庫。データディレクトリの下に、モデルごとのフォルダと、全モデル共通の codec を持つ:
//!
//! ```text
//! models/<id>/model.safetensors       本体 (必須)
//!             tokenizer/tokenizer.json, tokenizer_config.json
//!             meta.json               情報
//! codec/fast-decoder.pth              高速デコーダつきの codec (24 kHz。既定。全モデル共通)
//! codec/weights.pth                   高品質版の codec = 元の DACVAE (48 kHz。任意)
//! ```
//!
//! モデルの種類と受け付ける条件は、取り込み時にファイルのヘッダーから読む (読み込みはしない)。
//! 本体は約 4.7 GB あるので、取り込みは同じファイルシステムならハードリンクで済ませる。
use crate::{
    error::{ServerCoreError, ServerCoreResult},
    store::{check_id, link_or_copy, new_id, read_json, unix_now, write_json},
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

const TOKENIZER_FILES: [&str; 2] = ["tokenizer.json", "tokenizer_config.json"];

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct ModelMeta {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
    /// "pdd" / "meanflow"。
    pub kind: String,
    /// サンプリングのステップ数。
    pub steps: u32,
    /// 参照音声 / 声の説明文 / 話し方の説明文を受け付けるか。
    pub has_speaker: bool,
    pub has_voice_caption: bool,
    pub has_style_caption: bool,
    /// 長さを自分で予測するか。
    pub has_duration: bool,
    pub max_ref_seconds: f32,
    pub file_bytes: u64,
    /// 取得元の一覧 ([`crate::downloads::CATALOG`]) の id (手で取り込んだものは空)。
    #[serde(default)]
    pub source: String,
    /// 取り込み時刻 (UNIX 秒)。
    pub created_unix: u64,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct CodecStatus {
    pub present: bool,
    pub file_bytes: u64,
}

pub struct ModelStore {
    root: PathBuf,
    codec: PathBuf,
    /// 高速デコーダつきの codec (同じエンコーダ + 24 kHz のデコーダ)。既定で使うのはこちらで、`codec` は高品質版 (48 kHz、任意)。
    fast_codec: PathBuf,
    /// meta.json の読み替えと取り込みを直列にする。
    lock: Mutex<()>,
    /// 一覧が変わるたびに増える。
    rev: AtomicU64,
}

impl ModelStore {
    pub fn open(data_dir: &Path) -> ServerCoreResult<ModelStore> {
        let root = data_dir.join("models");
        let codec = data_dir.join("codec");
        for dir in [&root, &codec] {
            fs::create_dir_all(dir)
                .map_err(|e| ServerCoreError::io(&dir.display().to_string(), e))?;
        }
        Ok(ModelStore {
            root,
            codec: codec.join("weights.pth"),
            fast_codec: codec.join("fast-decoder.pth"),
            lock: Mutex::new(()),
            rev: AtomicU64::new(0),
        })
    }

    pub fn rev(&self) -> u64 {
        self.rev.load(Ordering::Relaxed)
    }

    fn dir(&self, id: &str) -> ServerCoreResult<PathBuf> {
        check_id(id, "model")?;
        Ok(self.root.join(id))
    }

    /// エンジンに渡す本体のパス (隣に tokenizer/ がある)。
    pub fn model_path(&self, id: &str) -> ServerCoreResult<PathBuf> {
        let path = self.dir(id)?.join("model.safetensors");
        if path.is_file() {
            Ok(path)
        } else {
            Err(ServerCoreError::not_found(format!("model not found: {id}")))
        }
    }

    pub fn get(&self, id: &str) -> ServerCoreResult<ModelMeta> {
        let meta = self.dir(id)?.join("meta.json");
        if !meta.is_file() {
            return Err(ServerCoreError::not_found(format!("model not found: {id}")));
        }
        read_json(&meta)
    }

    /// 取り込み順 (同時刻なら id 順)。meta.json が読めないフォルダは飛ばす。
    pub fn list(&self) -> ServerCoreResult<Vec<ModelMeta>> {
        let entries = fs::read_dir(&self.root)
            .map_err(|e| ServerCoreError::io(&self.root.display().to_string(), e))?;
        let mut out: Vec<ModelMeta> = entries
            .flatten()
            .filter_map(|e| e.file_name().into_string().ok())
            .filter_map(|id| self.get(&id).ok())
            .collect();
        out.sort_by(|a, b| (a.created_unix, &a.id).cmp(&(b.created_unix, &b.id)));
        Ok(out)
    }

    /// モデルを取り込む。`tokenizer_dir` が None なら、本体の隣の `tokenizer` フォルダを使う。
    /// エンジンが動かせないモデル (蒸留前の teacher) は断る。
    pub fn import(
        &self,
        model: &Path,
        tokenizer_dir: Option<&Path>,
        name: &str,
    ) -> ServerCoreResult<ModelMeta> {
        self.import_with_source(model, tokenizer_dir, name, "")
    }

    /// `source`: 取得元の一覧の id (手で取り込むときは空)。
    pub fn import_with_source(
        &self,
        model: &Path,
        tokenizer_dir: Option<&Path>,
        name: &str,
        source: &str,
    ) -> ServerCoreResult<ModelMeta> {
        let name = name.trim();
        if name.is_empty() || name.chars().count() > 100 {
            return Err(ServerCoreError::invalid(
                "the name must have 1 to 100 characters",
            ));
        }
        let info = irn::probe_model(model)?;
        if !info.supported {
            return Err(ServerCoreError::new(
                "unsupported",
                "this model needs guidance (teacher); use a distilled model (PDD or MeanFlow)",
            ));
        }
        let tokenizer = match tokenizer_dir {
            Some(dir) => dir.to_path_buf(),
            None => model.parent().unwrap_or(Path::new(".")).join("tokenizer"),
        };
        for file in TOKENIZER_FILES {
            if !tokenizer.join(file).is_file() {
                return Err(ServerCoreError::invalid(format!(
                    "tokenizer file not found: {}",
                    tokenizer.join(file).display()
                )));
            }
        }
        let _guard = self.lock.lock().unwrap();
        let id = new_id(&self.root, name, "model");
        let dir = self.root.join(&id);
        let result = (|| {
            fs::create_dir_all(dir.join("tokenizer"))
                .map_err(|e| ServerCoreError::io(&dir.display().to_string(), e))?;
            for file in TOKENIZER_FILES {
                fs::copy(tokenizer.join(file), dir.join("tokenizer").join(file))
                    .map_err(|e| ServerCoreError::io(file, e))?;
            }
            let file_bytes = link_or_copy(model, &dir.join("model.safetensors"))?;
            let meta = ModelMeta {
                id: id.clone(),
                name: name.to_string(),
                description: String::new(),
                kind: info.kind.name().to_string(),
                steps: info.steps,
                has_speaker: info.has_speaker,
                has_voice_caption: info.has_voice_caption,
                has_style_caption: info.has_style_caption,
                has_duration: info.has_duration,
                max_ref_seconds: info.max_ref_seconds,
                file_bytes,
                source: source.to_string(),
                created_unix: unix_now(),
            };
            write_json(&dir.join("meta.json"), &meta)?;
            Ok(meta)
        })();
        if result.is_err() {
            let _ = fs::remove_dir_all(&dir);
        } else {
            self.rev.fetch_add(1, Ordering::Relaxed);
        }
        result
    }

    pub fn update_info(
        &self,
        id: &str,
        name: Option<&str>,
        description: Option<&str>,
    ) -> ServerCoreResult<ModelMeta> {
        let _guard = self.lock.lock().unwrap();
        let mut meta = self.get(id)?;
        if let Some(name) = name {
            let name = name.trim();
            if name.is_empty() || name.chars().count() > 100 {
                return Err(ServerCoreError::invalid(
                    "the name must have 1 to 100 characters",
                ));
            }
            meta.name = name.to_string();
        }
        if let Some(description) = description {
            if description.chars().count() > 2000 {
                return Err(ServerCoreError::invalid("the description is too long"));
            }
            meta.description = description.to_string();
        }
        write_json(&self.dir(id)?.join("meta.json"), &meta)?;
        self.rev.fetch_add(1, Ordering::Relaxed);
        Ok(meta)
    }

    pub fn delete(&self, id: &str) -> ServerCoreResult<()> {
        let _guard = self.lock.lock().unwrap();
        let dir = self.dir(id)?;
        if !dir.is_dir() {
            return Err(ServerCoreError::not_found(format!("model not found: {id}")));
        }
        fs::remove_dir_all(&dir).map_err(|e| ServerCoreError::io(&dir.display().to_string(), e))?;
        self.rev.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// codec (DACVAE の weights.pth) を登録 / 差し替える。中身の検査はエンジンの読み込み時に行われる。
    pub fn set_codec(&self, source: &Path) -> ServerCoreResult<CodecStatus> {
        self.put_codec(source, &self.codec)?;
        Ok(self.codec_status())
    }

    /// 高速デコーダつきの codec を登録 / 差し替える。
    pub fn set_fast_codec(&self, source: &Path) -> ServerCoreResult<CodecStatus> {
        self.put_codec(source, &self.fast_codec)?;
        Ok(self.fast_codec_status())
    }

    fn put_codec(&self, source: &Path, target: &Path) -> ServerCoreResult<()> {
        if !source.is_file() {
            return Err(ServerCoreError::not_found(format!(
                "codec file not found: {}",
                source.display()
            )));
        }
        let _guard = self.lock.lock().unwrap();
        let mut tmp = target.to_path_buf().into_os_string();
        tmp.push(".new");
        let tmp = PathBuf::from(tmp);
        let _ = fs::remove_file(&tmp);
        link_or_copy(source, &tmp)?;
        fs::rename(&tmp, target).map_err(|e| ServerCoreError::io("codec", e))?;
        self.rev.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }

    /// codec を消す (高速デコーダつきのものも。無ければ何もしない)。
    pub fn remove_codec(&self) -> ServerCoreResult<()> {
        let _guard = self.lock.lock().unwrap();
        for path in [&self.codec, &self.fast_codec] {
            match fs::remove_file(path) {
                Ok(()) => {
                    self.rev.fetch_add(1, Ordering::Relaxed);
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(ServerCoreError::io("codec", e)),
            }
        }
        Ok(())
    }

    pub fn fast_codec_status(&self) -> CodecStatus {
        let bytes = fs::metadata(&self.fast_codec).map(|m| m.len()).ok();
        CodecStatus {
            present: bytes.is_some(),
            file_bytes: bytes.unwrap_or(0),
        }
    }

    /// codec が 1 つでもあるか (高速デコーダつきのものか、高品質版)。
    pub fn any_codec(&self) -> bool {
        self.codec.is_file() || self.fast_codec.is_file()
    }

    /// エンジンに渡す codec のファイル。`fast`: 高速デコーダつきのものを望む (false: 高品質版)。
    /// 望んだほうが無く、もう一方があれば、そちらを返す (2 つ目の値が、実際に返したのが高速デコーダつきか)。
    pub fn codec_path_for(&self, fast: bool) -> ServerCoreResult<(PathBuf, bool)> {
        let (first, second) = if fast {
            (&self.fast_codec, &self.codec)
        } else {
            (&self.codec, &self.fast_codec)
        };
        if first.is_file() {
            Ok((first.clone(), fast))
        } else if second.is_file() {
            Ok((second.clone(), !fast))
        } else {
            Err(ServerCoreError::not_found("no codec is downloaded"))
        }
    }

    pub fn codec_status(&self) -> CodecStatus {
        let bytes = fs::metadata(&self.codec).map(|m| m.len()).ok();
        CodecStatus {
            present: bytes.is_some(),
            file_bytes: bytes.unwrap_or(0),
        }
    }

    pub fn codec_path(&self) -> ServerCoreResult<PathBuf> {
        if self.codec.is_file() {
            Ok(self.codec.clone())
        } else {
            Err(ServerCoreError::not_found(
                "the codec (weights.pth) is not registered",
            ))
        }
    }
}
