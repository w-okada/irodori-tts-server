//! 全体の設定 (データディレクトリの settings.json)。
use crate::error::{ServerCoreError, ServerCoreResult};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct GlobalSettings {
    /// 使うモデル (null: 未選択)。
    pub model_id: Option<String>,
    /// 発話で声を指定しなかったときに使う声 (null: 声なし)。
    pub voice_id: Option<String>,
    /// "cpu" / "cuda" (Linux) / "dx" (Windows) / "metal" (macOS)。GPU のものはライブラリが要る ([`crate::backends`])。
    pub backend: String,
    /// デコーダ。"fast": 高速デコーダ (24 kHz。既定)。"standard": 高品質版 = 元の DACVAE (48 kHz。追加で取得する)。
    /// 選んだほうのファイルが無く、もう一方があれば、そちらで動く。
    pub decoder: String,
    /// CPU スレッド数 (0: エンジンの既定 = min(8, ハードウェアスレッド数))。
    pub threads: u32,
    /// スレッドごとの論理 CPU (空: 固定しない)。
    pub cpu_affinity: Vec<u32>,
    /// GPU の番号 (null: 既定のデバイス)。
    pub gpu_device: Option<u32>,
    /// 1 発話 (セグメント) の最長 (秒。0: モデルの上限 60)。小さくするとメモリが減る。
    pub max_seconds: f64,
    /// 長い文章を分けるときの、1 セグメントの文字数の目安 (10〜300)。短いほど最初の音が早い。
    pub segment_max_chars: u32,
    /// 話速 (0.5〜2。1: そのまま)。合成した音声を、音の高さを変えずに伸び縮みさせる (モデルには渡さない)。
    pub speed: f64,
}

impl Default for GlobalSettings {
    fn default() -> Self {
        Self {
            model_id: None,
            voice_id: None,
            backend: "cpu".into(),
            decoder: "fast".into(),
            threads: 0,
            cpu_affinity: Vec::new(),
            gpu_device: None,
            max_seconds: 0.0,
            segment_max_chars: 60,
            speed: 1.0,
        }
    }
}

/// 変えるとエンジンの作り直しが要る項目。
const ENGINE_KEYS: [&str; 7] = [
    "model_id",
    "backend",
    "decoder",
    "threads",
    "cpu_affinity",
    "gpu_device",
    "max_seconds",
];

impl GlobalSettings {
    pub fn validate(&self) -> ServerCoreResult<()> {
        if irn::Backend::from_name(&self.backend).is_none() {
            return Err(ServerCoreError::invalid(format!(
                "unknown backend: {}",
                self.backend
            )));
        }
        if self.decoder != "standard" && self.decoder != "fast" {
            return Err(ServerCoreError::invalid(format!(
                "unknown decoder: {}",
                self.decoder
            )));
        }
        if self.threads > 256 {
            return Err(ServerCoreError::invalid("threads must be at most 256"));
        }
        if !(0.0..=60.0).contains(&self.max_seconds) {
            return Err(ServerCoreError::invalid(
                "max_seconds must be between 0 and 60",
            ));
        }
        if !(10..=300).contains(&self.segment_max_chars) {
            return Err(ServerCoreError::invalid(
                "segment_max_chars must be between 10 and 300",
            ));
        }
        if !(crate::stretch::MIN_SPEED..=crate::stretch::MAX_SPEED).contains(&self.speed) {
            return Err(ServerCoreError::invalid("speed must be between 0.5 and 2"));
        }
        Ok(())
    }

    /// JSON のオブジェクトで渡された項目だけを差し替えた設定を返す (知らない項目はエラー)。
    /// 2 つ目の値は、エンジンの作り直しが要る項目が変わったか。
    pub fn patched(&self, patch: &Value) -> ServerCoreResult<(GlobalSettings, bool)> {
        let Some(patch) = patch.as_object() else {
            return Err(ServerCoreError::invalid(
                "the settings patch must be an object",
            ));
        };
        let Value::Object(mut merged) = serde_json::to_value(self).unwrap() else {
            unreachable!()
        };
        let mut engine = false;
        for (key, value) in patch {
            match merged.get_mut(key) {
                Some(slot) => {
                    engine |= ENGINE_KEYS.contains(&key.as_str()) && slot != value;
                    *slot = value.clone();
                }
                None => return Err(ServerCoreError::invalid(format!("unknown setting: {key}"))),
            }
        }
        let next: GlobalSettings = serde_json::from_value(Value::Object(merged))
            .map_err(|e| ServerCoreError::invalid(format!("settings: {e}")))?;
        next.validate()?;
        Ok((next, engine))
    }
}
