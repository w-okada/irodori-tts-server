// REST / WebSocket の JSON の型 (irodori-server の docs/api.md に対応)。

export type EngineState = "stopped" | "loading" | "ready" | "error";

export interface EngineStatus {
  model_id: string;
  backend: string;
  /** 実際に使っているデコーダ。 */
  decoder: "fast" | "standard";
  model_kind: string;
  steps: number;
  sample_rate: number;
  threads: number;
  max_seconds: number;
  has_speaker: boolean;
  has_voice_caption: boolean;
  has_style_caption: boolean;
  max_ref_seconds: number;
  load_ms: number;
}

export interface Status {
  state: EngineState;
  engine: EngineStatus | null;
  error: string | null;
  speaking: number | null;
  queued: number;
  voices_loaded: number;
  models_rev: number;
  voices_rev: number;
  downloads: Download[];
}

/** 取得できるモデル / codec の 1 件と、その状態。 */
export interface Download {
  id: string;
  name: string;
  kind: "model" | "codec" | "runtime";
  repo: string;
  /** 配布元のページ。 */
  url: string;
  license: string;
  default: boolean;
  total_bytes: number;
  done_bytes: number;
  state: "none" | "downloading" | "installing" | "failed" | "cancelled" | "installed";
  error: string | null;
}

export interface Settings {
  model_id: string | null;
  voice_id: string | null;
  backend: string;
  /** "standard": 元のデコーダ (48 kHz)。"fast": 高速デコーダ (24 kHz。取得済みのときだけ)。 */
  decoder: "standard" | "fast";
  threads: number;
  cpu_affinity: number[];
  gpu_device: number | null;
  max_seconds: number;
  segment_max_chars: number;
  /** 話速 (0.5〜2)。合成した音声を、サーバが伸び縮みさせる。 */
  speed: number;
}

export interface Model {
  id: string;
  name: string;
  description: string;
  kind: string;
  steps: number;
  has_speaker: boolean;
  has_voice_caption: boolean;
  has_style_caption: boolean;
  has_duration: boolean;
  max_ref_seconds: number;
  file_bytes: number;
  created_unix: number;
}

export interface Codec {
  present: boolean;
  file_bytes: number;
}

export interface VoiceSettings {
  duration_scale: number;
  seed: number | null;
  prefer_caption: boolean;
}

export interface Voice {
  id: string;
  name: string;
  description: string;
  voice_caption: string;
  style_caption: string;
  has_ref: boolean;
  ref_seconds: number;
  ref_sample_rate: number;
  ref_channels: number;
  ref_bytes: number;
  ref_rev: number;
  has_icon: boolean;
  icon_rev: number;
  settings: VoiceSettings;
  created_unix: number;
}

export interface VoicePatch {
  name?: string;
  description?: string;
  voice_caption?: string;
  style_caption?: string;
  settings?: VoiceSettings;
}

export interface SpeakRequest {
  text: string;
  voice_id?: string | null;
  voice_caption?: string | null;
  style_caption?: string | null;
  seed?: number | null;
  duration_scale?: number | null;
  segment_max_chars?: number | null;
  split?: boolean | null;
  /** 話速 (0.5〜2。省略: 設定の speed)。 */
  speed?: number | null;
}

export interface SpeechStats {
  segments: number;
  samples: number;
  seconds: number;
  queue_ms: number;
  first_audio_ms: number;
  total_ms: number;
  voice_ms: number;
  seed: number;
  ignored: string[];
}

export interface Info {
  name: string;
  version: string;
  api: number;
  /** this_os: この OS 向けのバックエンドか (古いサーバには無い) */
  backends: { name: string; available: boolean; reason: string; this_os?: boolean }[];
  data_dir: string;
}

/** /ws/speak でサーバから届く JSON。波形は別にバイナリ (float32 リトルエンディアン) で届く。 */
export type SpeakMessage =
  | { type: "accepted"; id: number; sample_rate: number; segments: number }
  | { type: "segment"; index: number; text: string; samples: number; begin_ms: number }
  | { type: "done"; id: number; stats: SpeechStats }
  | { type: "failed"; id?: number; code: string; message: string }
  | { type: "cancelled"; id: number };

export interface LogLine {
  seq: number;
  unix_ms: number;
  level: "info" | "warn" | "error";
  text: string;
}

export interface DataUsage {
  models_bytes: number;
  codec_bytes: number;
  voices_bytes: number;
  cache_bytes: number;
  downloads_bytes: number;
  runtime_bytes: number;
  models: number;
  voices: number;
  settings: boolean;
}

export type ResetTarget = "settings" | "voices" | "cache" | "models" | "codec" | "downloads" | "runtime";

export interface ResetReport {
  done: string[];
  freed_bytes: number;
  failed: string[];
}
