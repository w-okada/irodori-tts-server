//! [`ServerCore`]: 状態機械。モデルと声の保管庫、設定、合成スレッド、発話の待ち行列を持つ。
//!
//! 合成スレッドがエンジン ([`irn::Engine`]) を 1 つ持ち、命令 (読み込み / 破棄 / 発話) を届いた順に処理する。
//! 発話は先着順で 1 つずつ。長い文章はセグメントに分け ([`crate::split`])、セグメントごとに合成して、できた波形を
//! ブロック単位で [`Speech`] に流す。制御は `&self` のメソッドで、REST などの制御層はこれを呼ぶだけ。
use crate::{
    error::{ServerCoreError, ServerCoreResult},
    models::ModelStore,
    settings::GlobalSettings,
    split, store,
    stretch::Stretcher,
    voices::{VoiceMeta, VoiceStore},
    wav,
};
use serde::{Deserialize, Serialize};
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError, Sender, TryRecvError},
    },
    thread::JoinHandle,
    time::{Duration, Instant},
};

#[derive(Clone, Debug)]
pub struct ServerCoreOptions {
    /// モデル、声、設定を置くフォルダ (無ければ作る)。
    pub data_dir: PathBuf,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum State {
    /// エンジンなし。
    Stopped,
    /// エンジンを読み込み中 (数秒)。発話は受け付け、読み込みが終わってから処理する。
    Loading,
    /// 発話できる。
    Ready,
    /// 読み込みに失敗した (`Status::error`)。
    Error,
}

/// 動作中のエンジンの情報。
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct EngineStatus {
    pub model_id: String,
    pub backend: String,
    /// 実際に使っているデコーダ。"fast" (24 kHz) / "standard" (高品質、48 kHz)。
    pub decoder: String,
    /// "pdd" / "meanflow"。
    pub model_kind: String,
    pub steps: u32,
    pub sample_rate: u32,
    pub threads: u32,
    pub max_seconds: f32,
    pub has_speaker: bool,
    pub has_voice_caption: bool,
    pub has_style_caption: bool,
    pub max_ref_seconds: f32,
    pub load_ms: f64,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Status {
    pub state: State,
    pub engine: Option<EngineStatus>,
    /// 直近の読み込みの失敗。
    pub error: Option<String>,
    /// 合成中の発話の id。
    pub speaking: Option<u64>,
    /// 順番を待っている発話の数 (合成中のものは含まない)。
    pub queued: usize,
    /// エンジンの上に読み込み済みの声の数。
    pub voices_loaded: usize,
}

/// 発話の指定。None はその声 / 全体の設定に従う。
#[derive(Clone, Debug, Default, Deserialize, PartialEq)]
#[serde(default, deny_unknown_fields)]
pub struct SpeakRequest {
    pub text: String,
    /// 声の id (None: 設定の `voice_id`。それも無ければ声なし)。
    pub voice_id: Option<String>,
    /// 声の説明文 (声に保存されたものの代わりに使う)。
    pub voice_caption: Option<String>,
    /// 話し方の説明文 (声の既定の代わりに使う。空文字列: なし)。
    pub style_caption: Option<String>,
    pub seed: Option<u64>,
    pub duration_scale: Option<f64>,
    /// 1 セグメントの文字数の目安。
    pub segment_max_chars: Option<u32>,
    /// 文の切れ目 (句読点と改行) でセグメントに分けるか (None: 分ける)。false: 全体を 1 回で合成する
    /// (文をまたいだ抑揚がつながる代わりに、最初の音が遅くなる。長さの上限を超える分は生成されない)。
    pub split: Option<bool>,
    /// 話速 (0.5〜2。None: 設定の `speed`)。合成した音声を、音の高さを変えずに伸び縮みさせる。
    pub speed: Option<f64>,
    /// 呼び出し側が発話の全体を待つ (できた分から流さない)。最初の音を早く出すための分割をやめる。
    /// API の項目ではなく、呼び出し方で決める。
    #[serde(skip)]
    pub whole: bool,
}

/// 発話の進み。`Audio` がブロックごとに届き、最後に `Done` / `Failed` / `Cancelled` のどれかが 1 つ届く。
#[derive(Clone, Debug, PartialEq)]
pub enum SpeechEvent {
    /// セグメントの合成が始まり、長さが決まった。直後にその `Audio` が続く。
    Segment {
        index: usize,
        text: String,
        samples: usize,
        /// begin (本文のエンコードからサンプリングまで) にかかった時間。
        begin_ms: f64,
    },
    /// 波形のブロック (モノラル float32、[`Speech::sample_rate`])。
    Audio(Vec<f32>),
    Done(SpeechStats),
    Failed(ServerCoreError),
    Cancelled,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct SpeechStats {
    pub segments: usize,
    pub samples: usize,
    /// 音声の長さ (秒)。
    pub seconds: f64,
    /// 待ち行列で待った時間 (ms)。
    pub queue_ms: f64,
    /// 処理を始めてから最初の波形のブロックを渡すまで (ms。声の読み込みを含む)。
    pub first_audio_ms: f64,
    /// 処理を始めてから最後まで (ms)。
    pub total_ms: f64,
    /// 声を用意した時間 (ms。読み込み済みなら 0)。
    pub voice_ms: f64,
    pub seed: u64,
    /// モデルが受け付けないので使わなかった条件 ("voice" / "voice_caption" / "style_caption")。
    pub ignored: Vec<String>,
}

/// 受け付けた発話。イベントを受け取る口。手放すと (受け取り手がいなくなると) その発話は打ち切られる。
#[derive(Debug)]
pub struct Speech {
    pub id: u64,
    pub sample_rate: u32,
    /// セグメントの数。
    pub segments: usize,
    events: Receiver<SpeechEvent>,
}

impl Speech {
    /// 次のイベントを待つ。終わりのイベントを受け取った後は None。
    pub fn recv(&self) -> Option<SpeechEvent> {
        self.events.recv().ok()
    }
    /// 待たずに取る。`Ok(None)`: まだ無い。`Err(())`: 終わった後。
    #[allow(clippy::result_unit_err)]
    pub fn try_recv(&self) -> Result<Option<SpeechEvent>, ()> {
        match self.events.try_recv() {
            Ok(e) => Ok(Some(e)),
            Err(TryRecvError::Empty) => Ok(None),
            Err(TryRecvError::Disconnected) => Err(()),
        }
    }
    /// `timeout` まで待つ。`Ok(None)`: 時間切れ。`Err(())`: 終わった後。
    #[allow(clippy::result_unit_err)]
    pub fn recv_timeout(&self, timeout: Duration) -> Result<Option<SpeechEvent>, ()> {
        match self.events.recv_timeout(timeout) {
            Ok(e) => Ok(Some(e)),
            Err(RecvTimeoutError::Timeout) => Ok(None),
            Err(RecvTimeoutError::Disconnected) => Err(()),
        }
    }
    /// 最後まで待って、波形の全体を返す。
    pub fn collect(self) -> ServerCoreResult<(Vec<f32>, SpeechStats)> {
        let mut audio = Vec::new();
        loop {
            match self.recv() {
                Some(SpeechEvent::Audio(block)) => audio.extend_from_slice(&block),
                Some(SpeechEvent::Segment { .. }) => {}
                Some(SpeechEvent::Done(stats)) => return Ok((audio, stats)),
                Some(SpeechEvent::Failed(e)) => return Err(e),
                Some(SpeechEvent::Cancelled) => {
                    return Err(ServerCoreError::new(
                        "cancelled",
                        "the speech was cancelled",
                    ));
                }
                None => {
                    return Err(ServerCoreError::new(
                        "internal",
                        "the synthesis thread is gone",
                    ));
                }
            }
        }
    }
}

struct Job {
    id: u64,
    request: SpeakRequest,
    segments: Vec<String>,
    cancelled: AtomicBool,
    events: Mutex<Sender<SpeechEvent>>,
    queued_at: Instant,
}

impl Job {
    /// false: 受け取り手がいない。
    fn send(&self, event: SpeechEvent) -> bool {
        self.events.lock().unwrap().send(event).is_ok()
    }
}

enum Command {
    Load {
        model_id: String,
        config: irn::Config,
        /// 高速デコーダつきの codec を渡したか。
        fast: bool,
    },
    Unload,
    Speak(Arc<Job>),
    Shutdown,
}

struct Shared {
    state: State,
    engine: Option<EngineStatus>,
    error: Option<String>,
    canceller: Option<irn::Canceller>,
    /// 待っている発話と合成中の発話 (受け付けた順)。
    jobs: Vec<Arc<Job>>,
    speaking: Option<u64>,
    voices_loaded: usize,
    /// まだ処理されていない Load の数 (最後の Load が終わるまで Loading のまま)。
    loads_pending: usize,
}

struct Inner {
    models: ModelStore,
    voices: VoiceStore,
    settings_path: PathBuf,
    settings: Mutex<GlobalSettings>,
    shared: Mutex<Shared>,
    changed: Condvar,
    next_id: AtomicU64,
    logs: crate::log::Logs,
    downloads: crate::downloads::Downloads,
}

pub struct ServerCore {
    inner: Arc<Inner>,
    options: ServerCoreOptions,
    commands: Mutex<Sender<Command>>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl ServerCore {
    pub fn new(options: ServerCoreOptions) -> ServerCoreResult<ServerCore> {
        std::fs::create_dir_all(&options.data_dir)
            .map_err(|e| ServerCoreError::io(&options.data_dir.display().to_string(), e))?;
        let settings_path = options.data_dir.join("settings.json");
        let settings: GlobalSettings = if settings_path.is_file() {
            store::read_json(&settings_path)?
        } else {
            GlobalSettings::default()
        };
        settings.validate()?;
        let voices = VoiceStore::open(&options.data_dir)?;
        // 声の id を UUID に付け替えたら、選んでいた声の id も合わせる
        let mut settings = settings;
        let renamed = voices
            .renamed()
            .iter()
            .find(|(old, _)| settings.voice_id.as_deref() == Some(old.as_str()));
        if let Some((_, new)) = renamed {
            settings.voice_id = Some(new.clone());
            store::write_json(&settings_path, &settings)?;
        }
        let inner = Arc::new(Inner {
            models: ModelStore::open(&options.data_dir)?,
            voices,
            settings_path,
            settings: Mutex::new(settings),
            shared: Mutex::new(Shared {
                state: State::Stopped,
                engine: None,
                error: None,
                canceller: None,
                jobs: Vec::new(),
                speaking: None,
                voices_loaded: 0,
                loads_pending: 0,
            }),
            changed: Condvar::new(),
            next_id: AtomicU64::new(1),
            logs: Default::default(),
            downloads: crate::downloads::Downloads::new(&options.data_dir),
        });
        // 取得してある CUDA ランタイムは、バックエンドを調べる前に読み込んでおく
        match crate::runtime::preload_cuda(&options.data_dir) {
            Ok(true) => inner.logs.info("CUDA runtime: loaded from the data folder"),
            Ok(false) => {}
            Err(e) => inner.logs.error(format!("CUDA runtime: {e}")),
        }
        for (old, new) in inner.voices.renamed() {
            inner
                .logs
                .info(format!("voice id changed to a UUID: {old} -> {new}"));
        }
        let (tx, rx) = mpsc::channel();
        let worker = std::thread::Builder::new()
            .name("irodori-synth".into())
            .spawn({
                let inner = inner.clone();
                move || Worker::new(inner).run(rx)
            })
            .map_err(|e| ServerCoreError::io("spawn the synthesis thread", e))?;
        Ok(ServerCore {
            inner,
            options,
            commands: Mutex::new(tx),
            worker: Mutex::new(Some(worker)),
        })
    }

    pub fn options(&self) -> &ServerCoreOptions {
        &self.options
    }
    pub fn models(&self) -> &ModelStore {
        &self.inner.models
    }
    pub fn voices(&self) -> &VoiceStore {
        &self.inner.voices
    }
    /// 動作の記録。
    pub fn logs(&self) -> &crate::log::Logs {
        &self.inner.logs
    }

    fn send(&self, command: Command) {
        // 合成スレッドは ServerCore が生きている間は受け取り続ける
        let _ = self.commands.lock().unwrap().send(command);
    }

    pub fn settings(&self) -> GlobalSettings {
        self.inner.settings.lock().unwrap().clone()
    }

    /// 渡された項目だけ設定を変えて保存する。戻り値の 2 つ目は、反映にエンジンの作り直し ([`ServerCore::start`]) が要るか
    /// (エンジンが動いていて、その構成に関わる項目が変わったとき)。
    pub fn patch_settings(
        &self,
        patch: &serde_json::Value,
    ) -> ServerCoreResult<(GlobalSettings, bool)> {
        let mut settings = self.inner.settings.lock().unwrap();
        let (next, engine_changed) = settings.patched(patch)?;
        if let Some(id) = &next.model_id {
            self.inner.models.get(id)?;
        }
        if let Some(id) = &next.voice_id {
            self.inner.voices.get(id)?;
        }
        store::write_json(&self.inner.settings_path, &next)?;
        *settings = next.clone();
        let running = self.inner.shared.lock().unwrap().state != State::Stopped;
        Ok((next, engine_changed && running))
    }

    /// 設定のモデルでエンジンを読み込む (動いていれば作り直す)。すぐ戻る。終わりは [`ServerCore::wait_settled`] か
    /// [`ServerCore::status`] で知る。待っている発話と合成中の発話は打ち切られる。
    pub fn start(&self) -> ServerCoreResult<()> {
        let settings = self.settings();
        let model_id = settings
            .model_id
            .clone()
            .ok_or_else(|| ServerCoreError::conflict("no model is selected"))?;
        let want_fast = settings.decoder == "fast";
        let (codec, fast) = self.inner.models.codec_path_for(want_fast)?;
        if fast != want_fast {
            self.inner.logs.info(format!(
                "decoder: {} is not downloaded, using {}",
                if want_fast { "fast" } else { "standard" },
                if fast { "fast" } else { "standard" }
            ));
        }
        let config = irn::Config {
            model: self.inner.models.model_path(&model_id)?,
            tokenizer_dir: None,
            codec,
            backend: irn::Backend::from_name(&settings.backend).unwrap_or_default(),
            gpu_device: settings.gpu_device,
            threads: (settings.threads > 0).then_some(settings.threads),
            cpu_affinity: settings.cpu_affinity.clone(),
            max_seconds: (settings.max_seconds > 0.0).then_some(settings.max_seconds as f32),
            ..irn::Config::default()
        };
        self.cancel_all();
        {
            let mut shared = self.inner.shared.lock().unwrap();
            shared.state = State::Loading;
            shared.error = None;
            shared.loads_pending += 1;
        }
        self.inner.changed.notify_all();
        self.send(Command::Load {
            model_id,
            config,
            fast,
        });
        Ok(())
    }

    /// エンジンを破棄してメモリを返す。待っている発話と合成中の発話は打ち切られる。
    pub fn stop(&self) {
        self.cancel_all();
        self.send(Command::Unload);
    }

    pub fn status(&self) -> Status {
        let shared = self.inner.shared.lock().unwrap();
        Status {
            state: shared.state,
            engine: shared.engine.clone(),
            error: shared.error.clone(),
            speaking: shared.speaking,
            queued: shared.jobs.len() - usize::from(shared.speaking.is_some()),
            voices_loaded: shared.voices_loaded,
        }
    }

    /// 読み込み中でなくなるまで待つ。戻り値は、その時点の状態が `Ready` か。
    pub fn wait_settled(&self, timeout: Duration) -> bool {
        let shared = self.inner.shared.lock().unwrap();
        let (shared, _) = self
            .inner
            .changed
            .wait_timeout_while(shared, timeout, |s| s.state == State::Loading)
            .unwrap();
        shared.state == State::Ready
    }

    /// 発話を待ち行列に入れる。エンジンが読み込み中でも受け付ける (読み込みが終わってから処理される)。
    pub fn speak(&self, request: SpeakRequest) -> ServerCoreResult<Speech> {
        let settings = self.settings();
        let max_chars = request
            .segment_max_chars
            .unwrap_or(settings.segment_max_chars);
        if !(10..=300).contains(&max_chars) {
            return Err(ServerCoreError::invalid(
                "segment_max_chars must be between 10 and 300",
            ));
        }
        if request
            .duration_scale
            .is_some_and(|s| !(0.5..=2.0).contains(&s))
        {
            return Err(ServerCoreError::invalid(
                "duration_scale must be between 0.5 and 2",
            ));
        }
        let speed = request.speed.unwrap_or(settings.speed);
        if !(crate::stretch::MIN_SPEED..=crate::stretch::MAX_SPEED).contains(&speed) {
            return Err(ServerCoreError::invalid("speed must be between 0.5 and 2"));
        }
        if request.text.chars().count() > 20000 {
            return Err(ServerCoreError::new("too_large", "the text is too long"));
        }
        let segments = if request.split == Some(false) {
            let whole = request.text.trim();
            if whole.is_empty() {
                Vec::new()
            } else {
                vec![whole.to_string()]
            }
        } else {
            split::split(&request.text, max_chars as usize)
        };
        if segments.is_empty() {
            return Err(ServerCoreError::invalid("the text is empty"));
        }
        let mut request = request;
        request.speed = Some(speed); // 受け付けた時点の設定で決める
        if request.voice_id.is_none() {
            request.voice_id = settings.voice_id;
        }
        if let Some(id) = &request.voice_id {
            self.inner.voices.get(id)?; // 無い声は、待ち行列に入れる前に断る
        }
        let (tx, rx) = mpsc::channel();
        let mut shared = self.inner.shared.lock().unwrap();
        let sample_rate = match (shared.state, &shared.engine) {
            (State::Ready, Some(engine)) => engine.sample_rate,
            (State::Loading, _) => 48000,
            _ => return Err(ServerCoreError::conflict("the engine is not started")),
        };
        let job = Arc::new(Job {
            id: self.inner.next_id.fetch_add(1, Ordering::Relaxed),
            request,
            segments,
            cancelled: AtomicBool::new(false),
            events: Mutex::new(tx),
            queued_at: Instant::now(),
        });
        shared.jobs.push(job.clone());
        drop(shared);
        let speech = Speech {
            id: job.id,
            sample_rate,
            segments: job.segments.len(),
            events: rx,
        };
        self.send(Command::Speak(job));
        Ok(speech)
    }

    /// 発話を打ち切る (待っているものも合成中のものも)。戻り値は、その発話がまだあったか。
    pub fn cancel(&self, id: u64) -> bool {
        let shared = self.inner.shared.lock().unwrap();
        let Some(job) = shared.jobs.iter().find(|j| j.id == id) else {
            return false;
        };
        job.cancelled.store(true, Ordering::Relaxed);
        if shared.speaking == Some(id)
            && let Some(canceller) = &shared.canceller
        {
            canceller.cancel();
        }
        true
    }

    /// 全部の発話を打ち切る。戻り値は打ち切った数。
    pub fn cancel_all(&self) -> usize {
        let shared = self.inner.shared.lock().unwrap();
        for job in &shared.jobs {
            job.cancelled.store(true, Ordering::Relaxed);
        }
        if shared.speaking.is_some()
            && let Some(canceller) = &shared.canceller
        {
            canceller.cancel();
        }
        shared.jobs.len()
    }
}

impl Drop for ServerCore {
    fn drop(&mut self) {
        self.inner.downloads.stop_all();
        self.cancel_all();
        self.send(Command::Shutdown);
        if let Some(worker) = self.worker.lock().unwrap().take() {
            let _ = worker.join();
        }
    }
}

/// 合成スレッドの中身。エンジンと、その上に読み込んだ声を持つ。
struct Worker {
    inner: Arc<Inner>,
    engine: Option<irn::Engine>,
    /// 声の id → (参照音声の版, 声)。声はエンジンに属するので、エンジンを作り直すと空になる。
    voices: HashMap<String, (u64, irn::Voice)>,
}

/// 1 つのセグメントの結果。
enum Outcome {
    Done,
    Cancelled,
    /// 受け取り手がいなくなった。
    Dropped,
}

impl Worker {
    fn new(inner: Arc<Inner>) -> Worker {
        Worker {
            inner,
            engine: None,
            voices: HashMap::new(),
        }
    }

    fn run(mut self, commands: Receiver<Command>) {
        for command in commands {
            match command {
                Command::Load {
                    model_id,
                    config,
                    fast,
                } => self.load(model_id, config, fast),
                Command::Unload => {
                    self.unload();
                    let mut shared = self.inner.shared.lock().unwrap();
                    if shared.loads_pending == 0 {
                        shared.state = State::Stopped;
                    }
                    drop(shared);
                    self.inner.changed.notify_all();
                }
                Command::Speak(job) => self.speak(job),
                Command::Shutdown => break,
            }
        }
        self.unload();
    }

    fn unload(&mut self) {
        self.voices.clear();
        self.engine = None;
        let mut shared = self.inner.shared.lock().unwrap();
        shared.engine = None;
        shared.canceller = None;
        shared.voices_loaded = 0;
    }

    fn load(&mut self, model_id: String, config: irn::Config, fast: bool) {
        self.unload(); // 先に手放す (2 つ同時に持つと約 10 GB になる)
        self.inner
            .logs
            .info(format!("engine: loading model {model_id}"));
        let result = irn::Engine::new(&config);
        match &result {
            Ok(engine) => {
                let i = engine.info();
                self.inner.logs.info(format!(
                    "engine: ready ({}, {} threads, {} {} step, loaded in {:.0} ms)",
                    i.backend.name(),
                    i.threads,
                    i.model_kind.name(),
                    i.steps,
                    i.load_ms
                ));
            }
            Err(e) => self.inner.logs.error(format!("engine: load failed: {e}")),
        }
        let mut shared = self.inner.shared.lock().unwrap();
        shared.loads_pending -= 1;
        match result {
            Ok(engine) => {
                let info = engine.info();
                shared.engine = Some(EngineStatus {
                    model_id,
                    backend: info.backend.name().into(),
                    decoder: if fast { "fast" } else { "standard" }.into(),
                    model_kind: info.model_kind.name().into(),
                    steps: info.steps,
                    sample_rate: info.sample_rate,
                    threads: info.threads,
                    max_seconds: info.max_seconds,
                    has_speaker: info.has_speaker,
                    has_voice_caption: info.has_voice_caption,
                    has_style_caption: info.has_style_caption,
                    max_ref_seconds: info.max_ref_seconds,
                    load_ms: info.load_ms,
                });
                shared.canceller = Some(engine.canceller());
                self.engine = Some(engine);
                if shared.loads_pending == 0 {
                    shared.state = State::Ready;
                }
            }
            Err(e) => {
                shared.error = Some(e.to_string());
                if shared.loads_pending == 0 {
                    shared.state = State::Error;
                }
            }
        }
        drop(shared);
        self.inner.changed.notify_all();
    }

    fn speak(&mut self, job: Arc<Job>) {
        let started = Instant::now();
        let queue_ms = started.duration_since(job.queued_at).as_secs_f64() * 1e3;
        self.inner.shared.lock().unwrap().speaking = Some(job.id);
        let last = if job.cancelled.load(Ordering::Relaxed) {
            SpeechEvent::Cancelled
        } else {
            match self.synthesize(&job, started) {
                Ok((Outcome::Done, mut stats)) => {
                    stats.queue_ms = queue_ms;
                    stats.total_ms = started.elapsed().as_secs_f64() * 1e3;
                    SpeechEvent::Done(stats)
                }
                Ok(_) => SpeechEvent::Cancelled,
                Err(e) => SpeechEvent::Failed(e),
            }
        };
        match &last {
            SpeechEvent::Done(s) => self.inner.logs.info(format!(
                "speech {}: {:.2} s of audio in {:.0} ms (first audio {:.0} ms, voice {:.0} ms, {} segments)",
                job.id, s.seconds, s.total_ms, s.first_audio_ms, s.voice_ms, s.segments
            )),
            SpeechEvent::Failed(e) => self.inner.logs.error(format!("speech {}: failed: {e}", job.id)),
            _ => self.inner.logs.info(format!("speech {}: cancelled", job.id)),
        }
        job.send(last);
        let mut shared = self.inner.shared.lock().unwrap();
        shared.speaking = None;
        shared.jobs.retain(|j| j.id != job.id);
        shared.voices_loaded = self.voices.len();
    }

    /// 声をエンジンの上に用意する (読み込み済みならそのまま)。潜在表現のキャッシュがあればそこから、無ければ参照音声から作る。
    fn prepare_voice(&mut self, meta: &VoiceMeta) -> ServerCoreResult<()> {
        if self
            .voices
            .get(&meta.id)
            .is_some_and(|(rev, _)| *rev == meta.ref_rev)
        {
            return Ok(());
        }
        self.voices.remove(&meta.id);
        let engine = self.engine.as_mut().unwrap();
        let cached = self
            .inner
            .voices
            .latent(meta)
            .and_then(|blob| engine.load_voice(&blob).ok());
        let voice = match cached {
            Some(voice) => voice,
            None => {
                let audio = wav::parse(&self.inner.voices.ref_bytes(&meta.id)?)?;
                let voice = engine.voice_from_pcm(&audio.pcm, audio.sample_rate, audio.channels)?;
                if let Ok(blob) = voice.save() {
                    self.inner.voices.store_latent(meta, &blob);
                }
                voice
            }
        };
        self.voices.insert(meta.id.clone(), (meta.ref_rev, voice));
        Ok(())
    }

    fn synthesize(
        &mut self,
        job: &Job,
        started: Instant,
    ) -> ServerCoreResult<(Outcome, SpeechStats)> {
        let Some(info) = self.engine.as_ref().map(|e| *e.info()) else {
            return Err(ServerCoreError::conflict("the engine is not started"));
        };
        let request = &job.request;
        let meta = request
            .voice_id
            .as_deref()
            .map(|id| self.inner.voices.get(id))
            .transpose()?;
        let voice_settings = meta
            .as_ref()
            .map(|m| m.settings.clone())
            .unwrap_or_default();
        let non_empty = |text: String| (!text.trim().is_empty()).then_some(text);
        let mut ignored = Vec::new();

        // 声を決めるもの: 発話で指定した説明文 > 声の設定 (参照音声か説明文)
        let stored_caption = meta
            .as_ref()
            .and_then(|m| non_empty(m.voice_caption.clone()));
        let has_ref = meta.as_ref().is_some_and(|m| m.has_ref);
        let mut voice_caption = match &request.voice_caption {
            Some(text) => non_empty(text.clone()),
            None if !has_ref || voice_settings.prefer_caption => stored_caption,
            None => None,
        };
        if voice_caption.is_some() && !info.has_voice_caption {
            voice_caption = None;
            ignored.push("voice_caption".to_string());
        }
        let mut use_ref = has_ref && voice_caption.is_none();
        if use_ref && !info.has_speaker {
            use_ref = false;
            ignored.push("voice".to_string());
        }
        let mut style_caption = match &request.style_caption {
            Some(text) => non_empty(text.clone()),
            None => meta
                .as_ref()
                .and_then(|m| non_empty(m.style_caption.clone())),
        };
        if style_caption.is_some() && !info.has_style_caption {
            style_caption = None;
            ignored.push("style_caption".to_string());
        }

        let mut voice_ms = 0.0;
        if use_ref {
            let t = Instant::now();
            let meta = meta.as_ref().unwrap();
            let loaded = self.voices.contains_key(&meta.id);
            self.prepare_voice(meta)?;
            if !loaded {
                voice_ms = t.elapsed().as_secs_f64() * 1e3;
            }
        }
        let seed = request
            .seed
            .or(voice_settings.seed)
            // 既定の種は 2^53 未満にする (JSON を読む側が JavaScript でも値が変わらないように)
            .unwrap_or_else(|| (store::nanos() as u64 ^ job.id.rotate_left(32)) & ((1 << 53) - 1));
        let duration_scale = request
            .duration_scale
            .unwrap_or(voice_settings.duration_scale) as f32;

        let engine = self.engine.as_mut().unwrap();
        let voice = match (&meta, use_ref) {
            (Some(meta), true) => self.voices.get(&meta.id).map(|(_, v)| v),
            _ => None,
        };
        let mut stats = SpeechStats {
            segments: job.segments.len(),
            voice_ms,
            seed,
            ignored,
            ..SpeechStats::default()
        };
        let mut block = vec![0.0f32; info.max_block_samples.max(1)];
        let speed = job.request.speed.unwrap_or(1.0);
        for (index, text) in job.segments.iter().enumerate() {
            let request = irn::Request {
                text,
                voice,
                voice_caption: voice_caption.as_deref(),
                style_caption: style_caption.as_deref(),
                seed,
                duration_scale,
                whole: job.request.whole,
                ..irn::Request::default()
            };
            // キャンセルが発話の切り替わりと重なると、次の発話に当たることがある。この発話が止められたのでなければやり直す
            let outcome = loop {
                match segment(
                    engine,
                    &request,
                    job,
                    index,
                    &mut block,
                    &mut stats,
                    started,
                    (speed, info.sample_rate),
                ) {
                    Err(irn::Error::Cancelled) if !job.cancelled.load(Ordering::Relaxed) => {
                        continue;
                    }
                    Err(irn::Error::Cancelled) => break Outcome::Cancelled,
                    Err(e) => return Err(e.into()),
                    Ok(outcome) => break outcome,
                }
            };
            if !matches!(outcome, Outcome::Done) {
                return Ok((outcome, stats));
            }
        }
        stats.seconds = stats.samples as f64 / info.sample_rate.max(1) as f64;
        Ok((Outcome::Done, stats))
    }
}

/// セグメントを 1 つ合成して、ブロックごとに流す。`speed` (話速, サンプリング周波数) の話速が 1 でなければ、話速変換を通す。
#[allow(clippy::too_many_arguments)]
fn segment(
    engine: &mut irn::Engine,
    request: &irn::Request<'_>,
    job: &Job,
    index: usize,
    block: &mut [f32],
    stats: &mut SpeechStats,
    started: Instant,
    speed: (f64, u32),
) -> Result<Outcome, irn::Error> {
    if job.cancelled.load(Ordering::Relaxed) {
        return Ok(Outcome::Cancelled);
    }
    let info = engine.begin(request)?;
    // 話速変換器は、途中の音声を中に持つので、セグメントごとに作る
    let mut stretcher = (speed.0 != 1.0).then(|| Stretcher::new(speed.1, speed.0));
    let event = SpeechEvent::Segment {
        index,
        text: request.text.to_string(),
        samples: (info.total_samples as f64 / speed.0).round() as usize,
        begin_ms: engine.times().begin_ms,
    };
    if !job.send(event) {
        return Ok(Outcome::Dropped);
    }
    loop {
        if job.cancelled.load(Ordering::Relaxed) {
            return Ok(Outcome::Cancelled);
        }
        let (n, done) = engine.read(block)?;
        let audio = match &mut stretcher {
            None => block[..n].to_vec(),
            Some(stretcher) => {
                let mut out = Vec::new();
                stretcher.push(&block[..n], &mut out);
                if done {
                    stretcher.finish(&mut out);
                }
                out
            }
        };
        if !audio.is_empty() {
            if stats.samples == 0 {
                stats.first_audio_ms = started.elapsed().as_secs_f64() * 1e3;
            }
            stats.samples += audio.len();
            if !job.send(SpeechEvent::Audio(audio)) {
                return Ok(Outcome::Dropped);
            }
        }
        if done {
            return Ok(Outcome::Done);
        }
    }
}

// ------------------------------------------------------------------------------------------------ 取得
impl ServerCore {
    /// 取得できるモデルと codec の一覧と、それぞれの状態。
    pub fn downloads(&self) -> Vec<crate::downloads::DownloadStatus> {
        let models = self.inner.models.list().unwrap_or_default();
        let codec = self.inner.models.codec_status().present;
        let fast_codec = self.inner.models.fast_codec_status().present;
        crate::downloads::CATALOG
            .iter()
            .filter(|item| item.for_this_os())
            .map(|item| {
                let installed = if item.id == crate::downloads::FAST_DECODER_ID {
                    fast_codec
                } else if item.kind == "codec" {
                    codec
                } else if item.kind == "runtime" {
                    crate::runtime::cuda_installed(&self.options.data_dir)
                } else {
                    models.iter().any(|m| m.source == item.id)
                };
                self.inner.downloads.status(item, installed)
            })
            .collect()
    }

    /// 取得を始める (別スレッド。すぐ戻る)。既に取得中なら何もしない。
    pub fn download(self: &Arc<Self>, id: &str) -> ServerCoreResult<()> {
        self.download_as(id, false)
    }

    fn download_as(self: &Arc<Self>, id: &str, auto: bool) -> ServerCoreResult<()> {
        let item = crate::downloads::catalog_item(id)
            .ok_or_else(|| ServerCoreError::not_found(format!("unknown download: {id}")))?;
        let Some(job) = self.inner.downloads.begin(item.id, auto) else {
            return Ok(());
        };
        let core = Arc::downgrade(self);
        let inner = self.inner.clone();
        std::thread::Builder::new()
            .name("irodori-download".into())
            .spawn(move || {
                use crate::downloads::Phase;
                let dir = inner.downloads.root.join(item.id);
                inner.logs.info(format!(
                    "download {}: started ({} from {})",
                    item.id, item.name, item.repo
                ));
                let mut before = 0;
                let mut result = Ok(());
                for file in item.files {
                    let dest = dir.join(file.path);
                    if let Some(parent) = dest.parent()
                        && let Err(e) = std::fs::create_dir_all(parent)
                    {
                        result = Err(format!("cannot create {}: {e}", parent.display()));
                        break;
                    }
                    result = crate::fetch::fetch_verified(&crate::fetch::Job {
                        url: &item.url(file),
                        bytes: file.bytes,
                        sha256: file.sha256,
                        dest: &dest,
                        allow_http: false,
                        fast_retry: false,
                        stop: &|| job.stop.load(Ordering::Relaxed),
                        progress: &|n| job.done.store(before + n, Ordering::Relaxed),
                    });
                    if result.is_err() {
                        break;
                    }
                    before += file.bytes;
                }
                if job.stop.load(Ordering::Relaxed) {
                    // 途中のファイルは残す (次は続きから)
                    job.set(Phase::Cancelled, None);
                    inner.logs.info(format!("download {}: cancelled", item.id));
                    return;
                }
                let result = result.and_then(|()| {
                    job.set(Phase::Installing, None);
                    let core = core.upgrade().ok_or("the server is shutting down")?;
                    core.install_download(item, &dir, job.auto)
                        .map_err(|e| e.to_string())
                });
                match result {
                    Ok(()) => {
                        let _ = std::fs::remove_dir_all(&dir);
                        job.set(Phase::Done, None);
                        inner.logs.info(format!("download {}: installed", item.id));
                    }
                    Err(e) => {
                        inner
                            .logs
                            .error(format!("download {}: failed: {e}", item.id));
                        job.set(Phase::Failed, Some(e));
                    }
                }
            })
            .map_err(|e| ServerCoreError::io("spawn the download thread", e))?;
        Ok(())
    }

    /// 取得したファイルを保管庫へ入れる。最初の起動の自動取得なら、そろったところでエンジンを開始する。
    fn install_download(
        &self,
        item: &crate::downloads::CatalogItem,
        dir: &std::path::Path,
        auto: bool,
    ) -> ServerCoreResult<()> {
        if item.kind == "runtime" {
            // wheel から取り出して、このプロセスに読み込む (再起動なしで CUDA が選べるようになる)
            let data_dir = &self.options.data_dir;
            crate::runtime::install_cuda(dir, data_dir, &|| false)
                .and_then(|()| crate::runtime::preload_cuda(data_dir))
                .map_err(ServerCoreError::invalid)?;
            return Ok(());
        }
        if item.id == crate::downloads::FAST_DECODER_ID {
            self.inner.models.set_fast_codec(&dir.join("weights.pth"))?;
        } else if item.kind == "codec" {
            self.inner.models.set_codec(&dir.join("weights.pth"))?;
        } else {
            let meta = self.inner.models.import_with_source(
                &dir.join("model.safetensors"),
                None,
                item.name,
                item.id,
            )?;
            if self.settings().model_id.is_none() {
                self.patch_settings(&serde_json::json!({ "model_id": meta.id }))?;
            }
        }
        if auto
            && self.status().state == State::Stopped
            && self.settings().model_id.is_some()
            && self.inner.models.any_codec()
        {
            let _ = self.start();
        }
        Ok(())
    }

    pub fn cancel_download(&self, id: &str) -> bool {
        self.inner.downloads.stop(id)
    }

    /// 最初の起動: codec が 1 つも無ければ既定の codec (高速デコーダつき) を、モデルが 1 つも無ければ既定のモデルを取得する。
    pub fn download_missing(self: &Arc<Self>) {
        let codec = self.inner.models.any_codec();
        let no_models = self.inner.models.list().is_ok_and(|m| m.is_empty());
        for item in crate::downloads::CATALOG.iter().filter(|i| i.default) {
            if (item.kind == "codec" && !codec) || (item.kind == "model" && no_models) {
                let _ = self.download_as(item.id, true);
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------- 初期化
impl ServerCore {
    /// 選んだ区分のデータを消す ([`crate::data::RESET_TARGETS`])。元には戻せない。
    /// 取得の途中のファイルとキャッシュ以外を消すときは、先にエンジンを止める (自動では再開しない)。
    pub fn reset(&self, targets: &[String]) -> ServerCoreResult<crate::data::ResetReport> {
        if targets.is_empty() {
            return Err(ServerCoreError::invalid("no reset target is given"));
        }
        if let Some(unknown) = targets
            .iter()
            .find(|t| !crate::data::RESET_TARGETS.contains(&t.as_str()))
        {
            return Err(ServerCoreError::invalid(format!(
                "unknown reset target: {unknown}"
            )));
        }
        let has = |name: &str| targets.iter().any(|t| t == name);
        let data_dir = &self.options.data_dir;
        let before = crate::data::usage(data_dir);
        if targets.iter().any(|t| t != "cache" && t != "downloads") {
            self.stop();
        }
        let mut failed = Vec::new();
        let mut note = |target: &str, result: ServerCoreResult<()>| {
            if let Err(e) = result {
                failed.push(format!("{target}: {e}"));
            }
        };
        if has("downloads") || has("models") || has("codec") || has("runtime") {
            // 取得が動いていると、消したそばから書かれる (取り込まれる)。止まるのを少し待つ
            self.inner.downloads.stop_all();
            let until = Instant::now() + Duration::from_secs(5);
            while self.inner.downloads.busy() && Instant::now() < until {
                std::thread::sleep(Duration::from_millis(50));
            }
        }
        if has("downloads") {
            let dir = &self.inner.downloads.root;
            if dir.is_dir() {
                note(
                    "downloads",
                    std::fs::remove_dir_all(dir).map_err(|e| ServerCoreError::io("downloads", e)),
                );
            }
        }
        if has("runtime") {
            // 読み込み済みのものは、このプロセスが終わるまで使われ続ける (ファイルだけが消える)
            let dir = data_dir.join("runtime");
            if dir.is_dir() {
                note(
                    "runtime",
                    std::fs::remove_dir_all(&dir).map_err(|e| ServerCoreError::io("runtime", e)),
                );
            }
        }
        if has("cache") {
            self.inner.voices.clear_latents();
        }
        // 選択を外してから消す (設定が、無いものを指したままにならないように)
        {
            let mut settings = self.inner.settings.lock().unwrap();
            let mut next = if has("settings") {
                GlobalSettings {
                    model_id: settings.model_id.clone(),
                    voice_id: settings.voice_id.clone(),
                    ..GlobalSettings::default()
                }
            } else {
                settings.clone()
            };
            if has("models") {
                next.model_id = None;
            }
            if has("voices") {
                next.voice_id = None;
            }
            note(
                "settings",
                store::write_json(&self.inner.settings_path, &next),
            );
            *settings = next;
        }
        if has("voices") {
            for voice in self.inner.voices.list().unwrap_or_default() {
                note("voices", self.inner.voices.delete(&voice.id));
            }
        }
        if has("models") {
            for model in self.inner.models.list().unwrap_or_default() {
                note("models", self.inner.models.delete(&model.id));
            }
        }
        if has("codec") {
            note("codec", self.inner.models.remove_codec());
        }
        let after = crate::data::usage(data_dir);
        let total = |u: &crate::data::DataUsage| {
            u.models_bytes
                + u.codec_bytes
                + u.voices_bytes
                + u.cache_bytes
                + u.downloads_bytes
                + u.runtime_bytes
        };
        let report = crate::data::ResetReport {
            done: targets.to_vec(),
            freed_bytes: total(&before).saturating_sub(total(&after)),
            failed,
        };
        self.inner.logs.info(format!(
            "data: reset {} ({} bytes freed, {} failed)",
            report.done.join(", "),
            report.freed_bytes,
            report.failed.len()
        ));
        Ok(report)
    }
}
