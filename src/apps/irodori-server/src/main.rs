//! irodori-server: Irodori 音声合成のサーバ (GUI なし)。
//!
//!   irodori-server [--data-dir <フォルダ>] [--host 127.0.0.1] [--port 18889] [--token <文字列>]
//!                  [--web-dir <GUI の dist>] [--allow-origin <Origin>]... [--start] [--no-download]
//!                  [--backend-dir <GPU ライブラリのフォルダ>] [--gui] [--gui-app <irodori-app のパス>]
//!
//! `--port` を省くと 18889。使われていたら、空いているポートを 18890 から順に探す (実際の場所は起動時に表示する)。
//! `--port` を指定したときは、そのポートだけを使う (使われていたらエラー)。
//! `--data-dir` を省くと、OS ごとの既定の置き場 (Linux: ~/.local/share/irodori-tts-server、Windows: %APPDATA%\irodori-tts-server、
//! macOS: ~/Library/Application Support/irodori-tts-server)。
//! `--gui` は、サーバを立てたあとにウィンドウ (irodori-app。既定はこの実行ファイルと同じフォルダ) を子プロセスとして開く。
//! ウィンドウを閉じるとサーバも終わり、サーバが終わるとウィンドウも閉じる。このときは `--port` を省くと空きポート、
//! `--token` を省くとその場で作ったトークンになり、設定にモデルが選ばれていればエンジンも読み込む。
//! 既定は 127.0.0.1 だけで待ち受ける。`--host 0.0.0.0` などでほかの計算機からも受けるときは `--token` が必須
//! (API はサーバの上のファイルをパスで取り込めるので、無防備には開けない)。通信は平文 (TLS なし)。
//! codec とモデルが無ければ、起動時に Hugging Face から取得する (`--no-download` で止める)。
//! `--backend-dir` は GPU バックエンドのライブラリ (libirn_cuda.so / irn_dx.dll / libirn_metal.dylib) を探す
//! フォルダ (既定: 環境変数 IRN_BACKEND_DIR → 実行ファイルと同じフォルダ → OS の検索パス)。
//! `--start` は、設定にモデルが選ばれていれば起動時にエンジンを読み込む。
use irodori_server::{ServerConfig, serve};
use server_core::{ServerCore, ServerCoreOptions};
use std::{
    net::{IpAddr, SocketAddr},
    path::PathBuf,
    sync::Arc,
};

/// データの既定の置き場 (OS ごと)。
fn default_data_dir() -> Option<PathBuf> {
    let env = |name: &str| {
        std::env::var_os(name)
            .map(PathBuf::from)
            .filter(|p| p.is_absolute())
    };
    if cfg!(windows) {
        env("APPDATA").map(|d| d.join("irodori-tts-server"))
    } else if cfg!(target_os = "macos") {
        env("HOME").map(|d| d.join("Library/Application Support/irodori-tts-server"))
    } else {
        env("XDG_DATA_HOME")
            .or_else(|| env("HOME").map(|d| d.join(".local/share")))
            .map(|d| d.join("irodori-tts-server"))
    }
}

/// 推測されにくいトークン (このプロセスの間だけ有効)。標準ライブラリのハッシュの種 (プロセスごとに乱数) から作る。
fn random_token() -> String {
    use std::hash::{BuildHasher, Hasher};
    (0..4)
        .map(|i| {
            let mut h = std::collections::hash_map::RandomState::new().build_hasher();
            h.write_u64(i);
            format!("{:016x}", h.finish())
        })
        .collect()
}

/// ウィンドウ (irodori-app) の場所: `--gui-app`、無ければこの実行ファイルと同じフォルダ。
fn gui_app(given: Option<String>) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let path = match given {
        Some(path) => PathBuf::from(path),
        None => std::env::current_exe()?
            .parent()
            .ok_or("the folder of this executable is unknown")?
            .join(format!("irodori-app{}", std::env::consts::EXE_SUFFIX)),
    };
    if !path.is_file() {
        return Err(format!("--gui: {} was not found", path.display()).into());
    }
    Ok(path)
}

fn in_app_bundle() -> bool {
    cfg!(target_os = "macos")
        && std::env::current_exe()
            .is_ok_and(|exe| exe.to_string_lossy().contains(".app/Contents/MacOS/"))
}

/// 配布物に入っている画面 (GUI の dist): 実行ファイルと同じフォルダの `web`、macOS の .app では `Contents/Resources/web`。
fn bundled_web_dir() -> Option<PathBuf> {
    let exe = std::env::current_exe().ok()?;
    let dir = exe.parent()?;
    [dir.join("web"), dir.join("../Resources/web")]
        .into_iter()
        .find(|d| d.join("index.html").is_file())
}

/// 既定のポート。使われていたら、この数だけ先まで順に試す。
const DEFAULT_PORT: u16 = 18889;
const PORT_TRIES: u16 = 20;

/// 待ち受けるポートを取る。
/// - `--port` の指定あり: そのポートだけ (使われていたらエラー)。0 は OS が選ぶ空きポート
/// - ウィンドウつき: OS が選ぶ空きポート (場所はウィンドウに直接渡すので、番号は決まっていなくてよい)
/// - サーバだけ: 18889 から順に、空いている最初のポート
async fn bind(
    host: IpAddr,
    port: Option<u16>,
    gui: bool,
) -> Result<tokio::net::TcpListener, Box<dyn std::error::Error>> {
    use tokio::net::TcpListener;
    if let Some(port) = port {
        return TcpListener::bind(SocketAddr::new(host, port))
            .await
            .map_err(|e| format!("--port {port}: {e}").into());
    }
    if gui {
        return Ok(TcpListener::bind(SocketAddr::new(host, 0)).await?);
    }
    for port in DEFAULT_PORT..DEFAULT_PORT + PORT_TRIES {
        match TcpListener::bind(SocketAddr::new(host, port)).await {
            Ok(listener) => {
                if port != DEFAULT_PORT {
                    eprintln!("irodori-server: port {DEFAULT_PORT} is in use, using {port}");
                }
                return Ok(listener);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {}
            Err(e) => return Err(format!("port {port}: {e}").into()),
        }
    }
    Err(format!(
        "ports {DEFAULT_PORT} to {} are all in use (choose one with --port)",
        DEFAULT_PORT + PORT_TRIES - 1
    )
    .into())
}

fn options(name: &str) -> Vec<String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    args.windows(2)
        .filter(|w| w[0] == name)
        .map(|w| w[1].clone())
        .collect()
}

#[tokio::main(flavor = "multi_thread", worker_threads = 2)]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let option = |name: &str| options(name).into_iter().next();
    let flag = |name: &str| std::env::args().any(|a| a == name);
    // macOS の .app の中の実行ファイルとして、引数なしで起動された (アイコンをダブルクリックした) ときはウィンドウつき
    let gui = flag("--gui") || (std::env::args().len() == 1 && in_app_bundle());
    let data_dir = option("--data-dir")
        .map(PathBuf::from)
        .or_else(default_data_dir)
        .ok_or("--data-dir is required (no default location on this system)")?;
    let port: Option<u16> = option("--port").map(|p| p.parse()).transpose()?;
    let host: IpAddr = option("--host")
        .map(|h| h.parse())
        .transpose()
        .map_err(|_| "--host must be an IP address (e.g. 127.0.0.1, 0.0.0.0, 192.168.0.10)")?
        .unwrap_or(IpAddr::from([127, 0, 0, 1]));
    let remote = !host.is_loopback();
    // ウィンドウつきのときは、同じ PC のほかのプログラムから勝手に操作されないように、トークンを必ず付ける
    let token = option("--token")
        .filter(|t| !t.is_empty())
        .or_else(|| gui.then(random_token));
    let gui_app = if gui {
        Some(gui_app(option("--gui-app"))?)
    } else {
        None
    };
    if remote && token.is_none() {
        return Err("--token is required when --host is not a loopback address".into());
    }
    if let Some(dir) = option("--backend-dir") {
        server_core::set_backend_dir(&PathBuf::from(dir))?;
    }
    // 先にポートを取る (取れなければ、データの置き場を作ったり取得を始めたりする前に終わる)
    let listener = bind(host, port, gui).await?;
    let core = Arc::new(ServerCore::new(ServerCoreOptions { data_dir })?);
    // 最初の起動: codec とモデルが無ければ取得する (終わったらエンジンを開始する)
    if !flag("--no-download") {
        core.download_missing();
    }
    if flag("--start") || gui {
        match core.start() {
            Ok(()) => eprintln!("irodori-server: loading the engine"),
            Err(e) => eprintln!("irodori-server: the engine was not started: {e}"),
        }
    }
    let config = ServerConfig {
        token,
        allow_origins: options("--allow-origin"),
        web_dir: option("--web-dir")
            .map(PathBuf::from)
            .or_else(bundled_web_dir),
        remote,
    };
    eprintln!(
        "irodori-server: http://{} (token {})",
        listener.local_addr()?,
        if config.token.is_some() {
            "required"
        } else {
            "not required"
        }
    );
    // ウィンドウ: サーバの場所とトークンは環境変数で渡す。標準入力のパイプは何も書かずに持っておき、
    // このプロセスが (異常終了も含めて) 終わると閉じるので、ウィンドウの側はそれを見て終わる。
    let window = match &gui_app {
        Some(app) => {
            let mut command = tokio::process::Command::new(app);
            command
                .env(
                    "IRODORI_SERVER_URL",
                    format!("http://{}", listener.local_addr()?),
                )
                .env(
                    "IRODORI_SERVER_TOKEN",
                    config.token.as_deref().unwrap_or(""),
                )
                .env("IRODORI_SERVER_PIPE", "1")
                .stdin(std::process::Stdio::piped())
                .kill_on_drop(true);
            let child = command
                .spawn()
                .map_err(|e| format!("--gui: {} could not be started: {e}", app.display()))?;
            eprintln!("irodori-server: window started ({})", app.display());
            Some(child)
        }
        None => None,
    };
    // closed: ウィンドウが閉じた → サーバを終える。ended: サーバが終わった → ウィンドウを閉じる。
    let (closed_tx, closed_rx) = tokio::sync::oneshot::channel::<()>();
    let (ended_tx, ended_rx) = tokio::sync::oneshot::channel::<()>();
    // パイプは、このプロセスが終わるまで持っておく (wait は標準入力を閉じてしまうので、先に取り出す)
    let mut window = window;
    let _pipe = window.as_mut().and_then(|child| child.stdin.take());
    let watcher = window.map(|mut child| {
        tokio::spawn(async move {
            tokio::select! {
                status = child.wait() => {
                    eprintln!("irodori-server: the window was closed ({status:?})");
                    let _ = closed_tx.send(());
                }
                _ = ended_rx => {
                    let _ = child.kill().await;
                }
            }
        })
    });
    let with_window = watcher.is_some();
    serve(listener, core, config, async move {
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            // (ウィンドウなしのときは、送る側が残らないのですぐに Err で返る。そのときは待ち続ける)
            closed = closed_rx => if closed.is_err() || !with_window {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    })
    .await?;
    let _ = ended_tx.send(());
    if let Some(watcher) = watcher {
        let _ = watcher.await;
    }
    Ok(())
}
