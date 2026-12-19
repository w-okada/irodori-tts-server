//! irodori-server: server-core に REST と WebSocket の口を付けたもの。仕様は docs/api.md。
//!
//! - REST (`/api/v1/...`): 状態、設定、モデル、声、エンジンの開始 / 停止、発話 (WAV で一括)。
//! - WebSocket (`/ws/speak`): 発話を送ると、進みの JSON と波形 (float32 のバイナリ) がブロックごとに届く。
//! - OpenAI の Speech API と同じ形の口 (`POST /v1/audio/speech`): 合成できた分から、チャンク転送で返す。
//! - `web_dir` を指定すると、そのフォルダ (GUI の dist) を配信する。
//!
//! 守り: API と WebSocket はトークン (設定した場合) と Origin を確かめる。Origin はブラウザが付けるもので、
//! 付いていれば、このサーバ自身・Tauri の画面・明示的に許可したものだけを通す (別サイトのページからの操作を防ぐ)。
use axum::{
    Json, Router,
    body::Bytes,
    extract::{
        DefaultBodyLimit, Path, Query, Request, State,
        ws::{Message, WebSocket, WebSocketUpgrade},
    },
    http::{HeaderMap, HeaderValue, Method, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::{get, patch, post, put},
};
use serde::Deserialize;
use serde_json::{Value, json};
use server_core::{
    ServerCore, ServerCoreError, SpeakRequest, SpeechEvent, VoicePatch,
    voices::{MAX_ICON_BYTES, MAX_REF_BYTES},
    wav,
};
use std::{future::Future, path::PathBuf, sync::Arc, time::Duration};

mod openai;

#[derive(Clone, Debug, Default)]
pub struct ServerConfig {
    /// API と WebSocket に要求するトークン (None: 要求しない)。`Authorization: Bearer <token>` か `?token=<token>`。
    pub token: Option<String>,
    /// 追加で許可する Origin (自分自身と Tauri の Origin は常に許可)。
    pub allow_origins: Vec<String>,
    /// 配信する画面のフォルダ (GUI の dist)。
    pub web_dir: Option<PathBuf>,
    /// ほかの計算機からの接続を受ける (`--host` で 127.0.0.1 以外に待ち受けるとき)。
    /// 自分自身が配信した画面の Origin を、Host の名前を問わず通す (守りはトークン)。
    pub remote: bool,
}

#[derive(Clone)]
struct App {
    core: Arc<ServerCore>,
    cfg: Arc<ServerConfig>,
}

struct ApiError(ServerCoreError);

impl From<ServerCoreError> for ApiError {
    fn from(e: ServerCoreError) -> ApiError {
        ApiError(e)
    }
}

fn status_of(code: &str) -> StatusCode {
    match code {
        "invalid_argument" => StatusCode::BAD_REQUEST,
        "unauthorized" => StatusCode::UNAUTHORIZED,
        "forbidden" => StatusCode::FORBIDDEN,
        "not_found" => StatusCode::NOT_FOUND,
        "conflict" | "cancelled" => StatusCode::CONFLICT,
        "too_large" => StatusCode::PAYLOAD_TOO_LARGE,
        "unsupported" => StatusCode::UNPROCESSABLE_ENTITY,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

fn error_response(code: &str, message: &str) -> Response {
    (
        status_of(code),
        Json(json!({ "error": { "code": code, "message": message } })),
    )
        .into_response()
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        error_response(self.0.code, &self.0.message)
    }
}

type Api = Result<Json<Value>, ApiError>;

fn ok<T: serde::Serialize>(value: T) -> Api {
    Ok(Json(serde_json::to_value(value).map_err(|e| {
        ServerCoreError::new("internal", e.to_string())
    })?))
}

fn parse<T: serde::de::DeserializeOwned>(body: &Bytes) -> Result<T, ApiError> {
    serde_json::from_slice(body)
        .map_err(|e| ApiError(ServerCoreError::invalid(format!("JSON: {e}"))))
}

/// 時間のかかる呼び出し (ファイルの取り込み、発話の待ち) を、非同期の実行スレッドの外で行う。
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> Result<T, ServerCoreError> + Send + 'static,
) -> Result<T, ApiError> {
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|e| ApiError(ServerCoreError::new("internal", e.to_string())))?
        .map_err(ApiError)
}

fn same_token(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

const TAURI_ORIGINS: [&str; 3] = [
    "tauri://localhost",
    "http://tauri.localhost",
    "https://tauri.localhost",
];

fn origin_allowed(cfg: &ServerConfig, origin: &str, host: &str) -> bool {
    // 自分自身が配信した画面: Origin = http://<Host ヘッダ>。Host は 127.0.0.1 / localhost に限る
    // (任意の名前を受けると、攻撃者のドメインをこの計算機に解決させる手口で一致してしまう)。
    // ほかの計算機から受けるとき (remote) は名前を限れないので問わない。その場合はトークンが必須 (main.rs)
    let own = origin.strip_prefix("http://").is_some_and(|o| {
        o == host && {
            let name = o.rsplit_once(':').map_or(o, |(name, _)| name);
            cfg.remote || matches!(name, "127.0.0.1" | "localhost" | "[::1]")
        }
    });
    own || TAURI_ORIGINS.contains(&origin) || cfg.allow_origins.iter().any(|o| o == origin)
}

async fn guard(State(app): State<App>, request: Request, next: Next) -> Response {
    let headers = request.headers();
    let text = |name: header::HeaderName| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or("")
            .to_string()
    };
    let origin = text(header::ORIGIN);
    let path = request.uri().path().to_string();
    let api = path.starts_with("/api/") || path.starts_with("/ws/") || path.starts_with("/v1/");
    if !origin.is_empty() && !origin_allowed(&app.cfg, &origin, &text(header::HOST)) {
        return error_response("forbidden", "this origin is not allowed");
    }
    let cors = |mut response: Response| {
        if let Ok(value) = HeaderValue::from_str(&origin)
            && !origin.is_empty()
        {
            let h = response.headers_mut();
            h.insert(header::ACCESS_CONTROL_ALLOW_ORIGIN, value);
            h.insert(header::VARY, HeaderValue::from_static("Origin"));
            h.insert(
                header::ACCESS_CONTROL_ALLOW_HEADERS,
                HeaderValue::from_static("authorization, content-type"),
            );
            h.insert(
                header::ACCESS_CONTROL_ALLOW_METHODS,
                HeaderValue::from_static("GET, POST, PUT, PATCH, DELETE"),
            );
            h.insert(
                header::ACCESS_CONTROL_EXPOSE_HEADERS,
                HeaderValue::from_static("x-speech-stats"),
            );
        }
        response
    };
    if request.method() == Method::OPTIONS {
        return cors(StatusCode::NO_CONTENT.into_response());
    }
    if let Some(token) = app.cfg.token.as_ref().filter(|_| api) {
        let auth = text(header::AUTHORIZATION);
        let bearer = auth.strip_prefix("Bearer ").unwrap_or("");
        let query = request.uri().query().unwrap_or("");
        let query = query
            .split('&')
            .find_map(|kv| kv.strip_prefix("token="))
            .unwrap_or("");
        if !same_token(bearer, token) && !same_token(query, token) {
            return cors(error_response("unauthorized", "missing or wrong token"));
        }
    }
    cors(next.run(request).await)
}

// ------------------------------------------------------------------------------------------ 状態と設定
async fn info(State(app): State<App>) -> Api {
    let backends: Vec<Value> = server_core::backends()
        .into_iter()
        .map(|b| json!({ "name": b.backend.name(), "available": b.available, "reason": b.reason, "this_os": server_core::backend_for_this_os(b.backend) }))
        .collect();
    ok(json!({
        "name": "irodori-server",
        "version": env!("CARGO_PKG_VERSION"),
        "api": 1,
        "backends": backends,
        "data_dir": app.core.options().data_dir.display().to_string(),
    }))
}

fn status_json(app: &App) -> Value {
    let mut status = serde_json::to_value(app.core.status()).unwrap_or(Value::Null);
    status["models_rev"] = json!(app.core.models().rev());
    status["voices_rev"] = json!(app.core.voices().rev());
    status["downloads"] = json!(app.core.downloads());
    status
}

async fn status(State(app): State<App>) -> Api {
    ok(status_json(&app))
}

async fn settings_get(State(app): State<App>) -> Api {
    ok(json!({ "settings": app.core.settings() }))
}

async fn settings_patch(State(app): State<App>, body: Bytes) -> Api {
    let patch: Value = parse(&body)?;
    let (settings, restart_required) = app.core.patch_settings(&patch)?;
    ok(json!({ "settings": settings, "restart_required": restart_required }))
}

#[derive(Deserialize, Default)]
struct WaitQuery {
    /// 1: 読み込みが終わるまで待ってから答える (最長 120 秒)。
    wait: Option<u8>,
}

async fn engine_start(State(app): State<App>, Query(q): Query<WaitQuery>) -> Api {
    app.core.start()?;
    if q.wait == Some(1) {
        let core = app.core.clone();
        blocking(move || Ok(core.wait_settled(Duration::from_secs(120)))).await?;
    }
    ok(status_json(&app))
}

async fn engine_stop(State(app): State<App>) -> Api {
    app.core.stop();
    ok(status_json(&app))
}

// ------------------------------------------------------------------------------------------------ モデル
fn models_json(app: &App) -> Result<Value, ServerCoreError> {
    Ok(json!({
        "models": app.core.models().list()?,
        "codec": app.core.models().codec_status(),
        "fast_decoder": app.core.models().fast_codec_status(),
        "rev": app.core.models().rev(),
    }))
}

async fn models_list(State(app): State<App>) -> Api {
    ok(models_json(&app)?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ImportBody {
    /// このサーバが動いている計算機の上のパス。
    path: String,
    tokenizer_dir: Option<String>,
    name: String,
}

async fn models_import(State(app): State<App>, body: Bytes) -> Api {
    let body: ImportBody = parse(&body)?;
    let core = app.core.clone();
    let meta = blocking(move || {
        let tokenizer = body.tokenizer_dir.as_deref().map(std::path::Path::new);
        core.models()
            .import(body.path.as_ref(), tokenizer, &body.name)
    })
    .await?;
    ok(json!({ "model": meta }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ModelPatchBody {
    name: Option<String>,
    description: Option<String>,
}

async fn model_patch(State(app): State<App>, Path(id): Path<String>, body: Bytes) -> Api {
    let body: ModelPatchBody = parse(&body)?;
    ok(
        json!({ "model": app.core.models().update_info(&id, body.name.as_deref(), body.description.as_deref())? }),
    )
}

async fn model_delete(State(app): State<App>, Path(id): Path<String>) -> Api {
    if app.core.status().engine.is_some_and(|e| e.model_id == id) {
        return Err(ServerCoreError::conflict("the model is in use; stop the engine first").into());
    }
    app.core.models().delete(&id)?;
    if app.core.settings().model_id.as_deref() == Some(&id) {
        app.core.patch_settings(&json!({ "model_id": null }))?;
    }
    ok(models_json(&app)?)
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CodecBody {
    path: String,
}

async fn codec_put(State(app): State<App>, body: Bytes) -> Api {
    let body: CodecBody = parse(&body)?;
    let core = app.core.clone();
    let codec = blocking(move || core.models().set_codec(body.path.as_ref())).await?;
    ok(json!({ "codec": codec }))
}

// --------------------------------------------------------------------------------------------------- 声
async fn voices_list(State(app): State<App>) -> Api {
    ok(json!({ "voices": app.core.voices().list()?, "rev": app.core.voices().rev() }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct VoiceCreateBody {
    name: String,
}

async fn voice_create(State(app): State<App>, body: Bytes) -> Api {
    let body: VoiceCreateBody = parse(&body)?;
    ok(json!({ "voice": app.core.voices().create(&body.name)? }))
}

async fn voice_get(State(app): State<App>, Path(id): Path<String>) -> Api {
    ok(json!({ "voice": app.core.voices().get(&id)? }))
}

async fn voice_patch(State(app): State<App>, Path(id): Path<String>, body: Bytes) -> Api {
    let patch: VoicePatch = parse(&body)?;
    ok(json!({ "voice": app.core.voices().update(&id, &patch)? }))
}

async fn voice_delete(State(app): State<App>, Path(id): Path<String>) -> Api {
    app.core.voices().delete(&id)?;
    if app.core.settings().voice_id.as_deref() == Some(&id) {
        app.core.patch_settings(&json!({ "voice_id": null }))?;
    }
    ok(json!({ "voices": app.core.voices().list()?, "rev": app.core.voices().rev() }))
}

async fn voice_ref_put(State(app): State<App>, Path(id): Path<String>, body: Bytes) -> Api {
    let core = app.core.clone();
    let meta = blocking(move || core.voices().set_ref(&id, &body)).await?;
    ok(json!({ "voice": meta }))
}

async fn voice_ref_get(
    State(app): State<App>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let bytes = app.core.voices().ref_bytes(&id)?;
    Ok((
        [
            (header::CONTENT_TYPE, "audio/wav"),
            (header::CACHE_CONTROL, "no-store"),
        ],
        bytes,
    )
        .into_response())
}

async fn voice_icon_put(State(app): State<App>, Path(id): Path<String>, body: Bytes) -> Api {
    ok(json!({ "voice": app.core.voices().set_icon(&id, &body)? }))
}

async fn voice_icon_get(
    State(app): State<App>,
    Path(id): Path<String>,
) -> Result<Response, ApiError> {
    let (kind, bytes) = app.core.voices().icon(&id)?;
    let mut headers = HeaderMap::new();
    if let Ok(value) = HeaderValue::from_str(&kind) {
        headers.insert(header::CONTENT_TYPE, value);
    }
    // 画像として開かれても、中身をスクリプトとして解釈させない
    headers.insert(
        header::X_CONTENT_TYPE_OPTIONS,
        HeaderValue::from_static("nosniff"),
    );
    headers.insert(header::CACHE_CONTROL, HeaderValue::from_static("no-cache"));
    Ok((headers, bytes).into_response())
}

async fn voice_icon_delete(State(app): State<App>, Path(id): Path<String>) -> Api {
    ok(json!({ "voice": app.core.voices().remove_icon(&id)? }))
}

// ------------------------------------------------------------------------------------- ログとデータ
#[derive(Deserialize, Default)]
struct LogsQuery {
    /// この通し番号より新しい行だけ。
    after: Option<u64>,
}

async fn logs(State(app): State<App>, Query(q): Query<LogsQuery>) -> Api {
    let lines = app.core.logs().list(q.after.unwrap_or(0));
    let last_seq = lines.last().map_or(q.after.unwrap_or(0), |l| l.seq);
    ok(json!({ "lines": lines, "last_seq": last_seq }))
}

async fn downloads_list(State(app): State<App>) -> Api {
    ok(json!({ "downloads": app.core.downloads() }))
}

/// 取得を始める (すぐ戻る。進み具合は status の `downloads`)。
async fn download_start(State(app): State<App>, Path(id): Path<String>) -> Api {
    app.core.download(&id)?;
    ok(json!({ "downloads": app.core.downloads() }))
}

/// 取得を打ち切る (途中のファイルは残り、次は続きから)。
async fn download_cancel(State(app): State<App>, Path(id): Path<String>) -> Api {
    app.core.cancel_download(&id);
    ok(json!({ "downloads": app.core.downloads() }))
}

async fn data_get(State(app): State<App>) -> Api {
    let core = app.core.clone();
    let usage = blocking(move || Ok(server_core::data::usage(&core.options().data_dir))).await?;
    ok(json!({ "data_dir": app.core.options().data_dir.display().to_string(), "usage": usage }))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct ResetBody {
    targets: Vec<String>,
    /// 誤操作の防止: "reset" でなければ断る。
    confirm: String,
}

/// 選んだ区分のデータを消す (元には戻せない)。
async fn data_reset(State(app): State<App>, body: Bytes) -> Api {
    let body: ResetBody = parse(&body)?;
    if body.confirm != "reset" {
        return Err(ServerCoreError::invalid("confirm must be \"reset\"").into());
    }
    let core = app.core.clone();
    let (report, usage) = blocking(move || {
        let report = core.reset(&body.targets)?;
        Ok((report, server_core::data::usage(&core.options().data_dir)))
    })
    .await?;
    ok(json!({ "reset": report, "usage": usage, "status": status_json(&app) }))
}

async fn voice_ref_delete(State(app): State<App>, Path(id): Path<String>) -> Api {
    ok(json!({ "voice": app.core.voices().remove_ref(&id)? }))
}

// ------------------------------------------------------------------------------------------------- 発話
/// 発話を最後まで合成して、WAV (16 bit) で返す。統計は `X-Speech-Stats` ヘッダー (JSON)。
async fn speak(State(app): State<App>, body: Bytes) -> Result<Response, ApiError> {
    let mut request: SpeakRequest = parse(&body)?;
    // 全体ができてから返すので、最初の音を早く出すための分割は要らない
    request.whole = true;
    let speech = app.core.speak(request)?;
    let sample_rate = speech.sample_rate;
    let (audio, stats) = blocking(move || speech.collect()).await?;
    let mut headers = HeaderMap::new();
    headers.insert(header::CONTENT_TYPE, HeaderValue::from_static("audio/wav"));
    if let Ok(value) = HeaderValue::from_str(&serde_json::to_string(&stats).unwrap_or_default()) {
        headers.insert("x-speech-stats", value);
    }
    Ok((headers, wav::encode_pcm16(&audio, sample_rate)).into_response())
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct CancelBody {
    /// 打ち切る発話 (省略: 全部)。
    id: Option<u64>,
}

async fn speak_cancel(State(app): State<App>, body: Bytes) -> Api {
    let body: CancelBody = if body.is_empty() {
        CancelBody::default()
    } else {
        parse(&body)?
    };
    let cancelled = match body.id {
        Some(id) => usize::from(app.core.cancel(id)),
        None => app.core.cancel_all(),
    };
    ok(json!({ "cancelled": cancelled }))
}

async fn ws_speak(State(app): State<App>, ws: WebSocketUpgrade) -> Response {
    ws.max_message_size(1 << 20)
        .on_upgrade(move |socket| speak_session(socket, app))
}

async fn send_json(socket: &mut WebSocket, value: Value) -> bool {
    socket.send(Message::Text(value.to_string())).await.is_ok()
}

/// 1 本の接続で、発話を 1 つずつ何度でも受ける。接続が切れると、進行中の発話は打ち切られる。
async fn speak_session(mut socket: WebSocket, app: App) {
    while let Some(Ok(message)) = socket.recv().await {
        let text = match message {
            Message::Text(text) => text,
            Message::Close(_) => break,
            _ => continue,
        };
        let request: SpeakRequest = match serde_json::from_str::<Value>(&text) {
            Ok(v) if v.get("type").and_then(Value::as_str) == Some("cancel") => continue, // 発話していないときの cancel
            Ok(v) => match serde_json::from_value(v) {
                Ok(request) => request,
                Err(e) => {
                    let _ = send_json(&mut socket, json!({ "type": "failed", "code": "invalid_argument", "message": format!("JSON: {e}") })).await;
                    continue;
                }
            },
            Err(e) => {
                let _ = send_json(&mut socket, json!({ "type": "failed", "code": "invalid_argument", "message": format!("JSON: {e}") })).await;
                continue;
            }
        };
        let speech = match app.core.speak(request) {
            Ok(speech) => speech,
            Err(e) => {
                let _ = send_json(
                    &mut socket,
                    json!({ "type": "failed", "code": e.code, "message": e.message }),
                )
                .await;
                continue;
            }
        };
        let id = speech.id;
        if !send_json(&mut socket, json!({ "type": "accepted", "id": id, "sample_rate": speech.sample_rate, "segments": speech.segments })).await {
            break;
        }
        // 合成スレッドからのイベントを非同期の側へ運ぶ。受け取り手 (rx) が消えると Speech も手放され、発話は打ち切られる
        let (tx, mut rx) = tokio::sync::mpsc::channel::<SpeechEvent>(64);
        tokio::task::spawn_blocking(move || {
            while let Some(event) = speech.recv() {
                if tx.blocking_send(event).is_err() {
                    break;
                }
            }
        });
        let mut alive = true;
        loop {
            tokio::select! {
                event = rx.recv() => {
                    let (message, last) = match event {
                        Some(SpeechEvent::Audio(block)) => {
                            let bytes: Vec<u8> = block.iter().flat_map(|v| v.to_le_bytes()).collect();
                            (Message::Binary(bytes), false)
                        }
                        Some(SpeechEvent::Segment { index, text, samples, begin_ms }) => (
                            Message::Text(json!({ "type": "segment", "index": index, "text": text, "samples": samples, "begin_ms": begin_ms }).to_string()),
                            false,
                        ),
                        Some(SpeechEvent::Done(stats)) => (Message::Text(json!({ "type": "done", "id": id, "stats": stats }).to_string()), true),
                        Some(SpeechEvent::Failed(e)) => (Message::Text(json!({ "type": "failed", "id": id, "code": e.code, "message": e.message }).to_string()), true),
                        Some(SpeechEvent::Cancelled) => (Message::Text(json!({ "type": "cancelled", "id": id }).to_string()), true),
                        None => (Message::Text(json!({ "type": "failed", "id": id, "code": "internal", "message": "the synthesis thread is gone" }).to_string()), true),
                    };
                    if socket.send(message).await.is_err() {
                        alive = false;
                        break;
                    }
                    if last {
                        break;
                    }
                }
                incoming = socket.recv() => match incoming {
                    Some(Ok(Message::Text(text))) => {
                        if serde_json::from_str::<Value>(&text).ok().and_then(|v| v.get("type").and_then(Value::as_str).map(|t| t == "cancel")) == Some(true) {
                            app.core.cancel(id);
                        }
                    }
                    Some(Ok(Message::Close(_))) | Some(Err(_)) | None => {
                        alive = false;
                        break;
                    }
                    _ => {}
                },
            }
        }
        if !alive {
            app.core.cancel(id);
            break;
        }
    }
}

// --------------------------------------------------------------------------------------------- 画面の配信
fn content_type(path: &std::path::Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).unwrap_or("") {
        "html" => "text/html; charset=utf-8",
        "js" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "json" => "application/json",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        _ => "application/octet-stream",
    }
}

async fn fallback(State(app): State<App>, request: Request) -> Response {
    let path = request.uri().path();
    let not_found = || error_response("not_found", "not found");
    let Some(dir) = app.cfg.web_dir.as_ref() else {
        return not_found();
    };
    if request.method() != Method::GET || path.starts_with("/api/") || path.starts_with("/ws/") {
        return not_found();
    }
    if path.contains("..") || path.contains('\\') || path.contains('%') {
        return not_found();
    }
    let relative = path.trim_start_matches('/');
    let file = dir.join(if relative.is_empty() {
        "index.html"
    } else {
        relative
    });
    // 解決後の実体がフォルダの外 (リンク) なら返さない
    let (Ok(real_dir), Ok(real)) = (dir.canonicalize(), file.canonicalize()) else {
        return not_found();
    };
    if !real.starts_with(&real_dir) || !real.is_file() {
        return not_found();
    }
    match tokio::fs::read(&real).await {
        Ok(bytes) => (
            [
                (header::CONTENT_TYPE, content_type(&real)),
                (header::CACHE_CONTROL, "no-cache"),
            ],
            bytes,
        )
            .into_response(),
        Err(_) => not_found(),
    }
}

pub fn router(core: Arc<ServerCore>, cfg: ServerConfig) -> Router {
    let app = App {
        core,
        cfg: Arc::new(cfg),
    };
    let api = Router::new()
        .route("/info", get(info))
        .route("/status", get(status))
        .route("/settings", get(settings_get).patch(settings_patch))
        .route("/engine/start", post(engine_start))
        .route("/engine/stop", post(engine_stop))
        .route("/models", get(models_list))
        .route("/models/import", post(models_import))
        .route("/models/:id", patch(model_patch).delete(model_delete))
        .route("/codec", put(codec_put))
        .route("/voices", get(voices_list).post(voice_create))
        .route(
            "/voices/:id",
            get(voice_get).patch(voice_patch).delete(voice_delete),
        )
        .route(
            "/voices/:id/ref",
            put(voice_ref_put)
                .layer(DefaultBodyLimit::max(MAX_REF_BYTES))
                .get(voice_ref_get)
                .delete(voice_ref_delete),
        )
        .route(
            "/voices/:id/icon",
            put(voice_icon_put)
                .layer(DefaultBodyLimit::max(MAX_ICON_BYTES))
                .get(voice_icon_get)
                .delete(voice_icon_delete),
        )
        .route("/downloads", get(downloads_list))
        .route(
            "/downloads/:id",
            post(download_start).delete(download_cancel),
        )
        .route("/logs", get(logs))
        .route("/data", get(data_get))
        .route("/data/reset", post(data_reset))
        .route("/speak", post(speak))
        .route("/speak/cancel", post(speak_cancel));
    Router::new()
        .nest("/api/v1", api)
        .route("/ws/speak", get(ws_speak))
        .route("/v1/audio/speech", post(openai::speech))
        .fallback(fallback)
        .layer(middleware::from_fn_with_state(app.clone(), guard))
        .with_state(app)
}

/// `shutdown` が終わるまで動かす。
pub async fn serve(
    listener: tokio::net::TcpListener,
    core: Arc<ServerCore>,
    cfg: ServerConfig,
    shutdown: impl Future<Output = ()> + Send + 'static,
) -> std::io::Result<()> {
    axum::serve(listener, router(core, cfg))
        .with_graceful_shutdown(shutdown)
        .await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remote_origins() {
        let cfg = ServerConfig {
            remote: true,
            ..Default::default()
        };
        assert!(origin_allowed(
            &cfg,
            "http://192.168.0.10:18889",
            "192.168.0.10:18889"
        ));
        assert!(!origin_allowed(
            &cfg,
            "http://evil.example",
            "192.168.0.10:18889"
        ));
        assert!(!origin_allowed(
            &ServerConfig::default(),
            "http://192.168.0.10:18889",
            "192.168.0.10:18889"
        ));
    }

    #[test]
    fn origins() {
        let cfg = ServerConfig {
            allow_origins: vec!["http://127.0.0.1:5173".into()],
            ..Default::default()
        };
        assert!(origin_allowed(
            &cfg,
            "http://127.0.0.1:18889",
            "127.0.0.1:18889"
        ));
        assert!(origin_allowed(
            &cfg,
            "http://localhost:18889",
            "localhost:18889"
        ));
        assert!(origin_allowed(&cfg, "tauri://localhost", "127.0.0.1:18889"));
        assert!(origin_allowed(
            &cfg,
            "http://127.0.0.1:5173",
            "127.0.0.1:18889"
        ));
        assert!(!origin_allowed(
            &cfg,
            "http://evil.example",
            "127.0.0.1:18889"
        ));
        assert!(!origin_allowed(
            &cfg,
            "http://evil.example:18889",
            "evil.example:18889"
        )); // DNS リバインディング
        assert!(!origin_allowed(
            &cfg,
            "http://127.0.0.1:9999",
            "127.0.0.1:18889"
        ));
    }
}
