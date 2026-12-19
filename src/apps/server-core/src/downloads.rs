//! 取得できるモデルと codec の一覧 (Hugging Face)、取得の進み具合。
//!
//! アプリにはモデルを同梱せず、最初の起動のときに既定の組 (codec と PDD 2 step) を取得する。ほかのモデルは画面から選んで取得する。
//! 版 (revision) と大きさと SHA-256 を固定してあるので、配布元の中身が替わったら取得は失敗する (別のものを黙って入れない)。
//! 取得中のファイルは `downloads/<id>/` に置き、そろって照合が済んだら保管庫へ移す。
use serde::Serialize;
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
    },
};

pub struct CatalogFile {
    /// リポジトリの中のパス (置き場の中のパスも同じ)。
    pub path: &'static str,
    pub bytes: u64,
    pub sha256: &'static str,
    /// 取得元の URL。空なら Hugging Face の `repo` / `revision` / `path` から作る。
    pub url: &'static str,
}

pub struct CatalogItem {
    pub id: &'static str,
    pub name: &'static str,
    /// `model` / `codec` / `runtime` (GPU バックエンドが頼るライブラリ。[`crate::runtime`])
    pub kind: &'static str,
    /// Hugging Face のリポジトリ (`runtime` では配布元のパッケージ名)。
    pub repo: &'static str,
    /// 配布元のページ。空なら Hugging Face の `repo`。
    pub page: &'static str,
    pub revision: &'static str,
    pub license: &'static str,
    /// 最初の起動のときに取得する組に入るか。
    pub default: bool,
    pub files: &'static [CatalogFile],
}

impl CatalogItem {
    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|f| f.bytes).sum()
    }
    pub fn url(&self, file: &CatalogFile) -> String {
        if !file.url.is_empty() {
            return file.url.into();
        }
        format!(
            "https://huggingface.co/{}/resolve/{}/{}",
            self.repo, self.revision, file.path
        )
    }
    pub fn page(&self) -> String {
        if self.page.is_empty() {
            format!("https://huggingface.co/{}", self.repo)
        } else {
            self.page.into()
        }
    }
    /// この OS で意味があるか (`runtime` は Linux x86_64 の CUDA 用だけ)。
    pub fn for_this_os(&self) -> bool {
        self.kind != "runtime" || cfg!(all(target_os = "linux", target_arch = "x86_64"))
    }
}

// tokenizer はどのモデルも同じファイル (元のモデルから変わっていない)
const TOKENIZER_JSON: CatalogFile = CatalogFile {
    path: "tokenizer/tokenizer.json",
    bytes: 6_721_090,
    sha256: "49db3a9c8fd42d33e573900414a3533867ba50119853cea8efeca9c451b2d785",
    url: "",
};
const TOKENIZER_CONFIG: CatalogFile = CatalogFile {
    path: "tokenizer/tokenizer_config.json",
    bytes: 928,
    sha256: "f099107fde98d0c2d77a759f0f0212ae941ae2c55251be1f95147e0d0a9dc877",
    url: "",
};

/// 高速デコーダつきの codec (既定で取得して使う)。もう 1 つの `codec` は高品質版 (48 kHz) で、任意の取得物。
pub const FAST_DECODER_ID: &str = "fast-decoder";

pub const CATALOG: &[CatalogItem] = &[
    CatalogItem {
        id: "codec",
        name: "Semantic-DACVAE-Japanese-32dim",
        kind: "codec",
        repo: "Aratako/Semantic-DACVAE-Japanese-32dim",
        revision: "2ad9673b0a5e8c81a387e50fe5a83b5d9af97444",
        page: "",
        license: "MIT",
        default: false,
        files: &[CatalogFile {
            path: "weights.pth",
            bytes: 429_620_065,
            sha256: "db120339c5ee7eca1912cdf29bc612b947a0808e69c3cebfb4936b45a762c1d5",
            url: "",
        }],
    },
    CatalogItem {
        id: "fast-decoder",
        name: "Semantic-DACVAE-Japanese-32dim-Fast-Decoder",
        kind: "codec",
        repo: "Aratako/Semantic-DACVAE-Japanese-32dim-Fast-Decoder",
        revision: "07a777cadedefe89c69a542abf3299b9f90e98c0",
        page: "",
        license: "MIT",
        default: true,
        files: &[CatalogFile {
            path: "weights.pth",
            bytes: 146_453_769,
            sha256: "32a47bc08975f17a62d1b706f55b1d1971d0cd8df23670a16d12c76c07bce032",
            url: "",
        }],
    },
    CatalogItem {
        id: "pdd-2-step",
        name: "PDD 2 step",
        kind: "model",
        repo: "dena-ai/Irodori-TTS-v5-Small-PDD-2step",
        revision: "13233a00063cfd5fd7b8252fcc9a489771fba70e",
        page: "",
        license: "MIT",
        default: true,
        files: &[
            TOKENIZER_JSON,
            TOKENIZER_CONFIG,
            CatalogFile {
                path: "model.safetensors",
                bytes: 4_748_132_794,
                sha256: "d4743f3fd21c94ac15458dd920a7ba5c62a19f872676c2a886f3f2539fcb05e7",
                url: "",
            },
        ],
    },
    CatalogItem {
        id: "pdd-4-step",
        name: "PDD 4 step",
        kind: "model",
        repo: "dena-ai/Irodori-TTS-v5-Small-PDD-4step",
        revision: "a18e2a2f21398e3b870af86110804d551a6d216c",
        page: "",
        license: "MIT",
        default: false,
        files: &[
            TOKENIZER_JSON,
            TOKENIZER_CONFIG,
            CatalogFile {
                path: "model.safetensors",
                bytes: 4_748_460_730,
                sha256: "d012100123a4ac959a6911d3137a015a8dffd00d639e0e6050193442f96a6ddd",
                url: "",
            },
        ],
    },
    CatalogItem {
        id: "meanflow-4-step",
        name: "MeanFlow 4 step",
        kind: "model",
        repo: "Aratako/Irodori-TTS-v5-Small-MF",
        revision: "c11b228953b63bd2d6eaaa214045988ed954c42e",
        page: "",
        license: "MIT",
        default: false,
        files: &[
            TOKENIZER_JSON,
            TOKENIZER_CONFIG,
            CatalogFile {
                path: "model.safetensors",
                bytes: 4_776_804_970,
                sha256: "0672748d5bde94c2a177e94a8cc78a3bdb1cc29ec518f57bf48cbd295a308b8f",
                url: "",
            },
        ],
    },
    // NVIDIA が PyPI で配っている wheel (中身は zip)。アプリには同梱せず、利用者の指示で取得して中の .so を取り出す
    CatalogItem {
        id: crate::runtime::CUDA_ID,
        name: "NVIDIA CUDA runtime + cuBLAS 12.8",
        kind: "runtime",
        repo: "nvidia-cublas-cu12",
        page: "https://pypi.org/project/nvidia-cublas-cu12/12.8.4.1/",
        revision: "12.8.4.1",
        license: "NVIDIA CUDA Toolkit EULA",
        default: false,
        files: &[
            CatalogFile {
                path: crate::runtime::CUDART_WHEEL,
                bytes: 954_765,
                sha256: "adade8dcbd0edf427b7204d480d6066d33902cab2a4707dcfc48a2d0fd44ab90",
                url: "https://files.pythonhosted.org/packages/0d/9b/a997b638fcd068ad6e4d53b8551a7d30fe8b404d6f1804abf1df69838932/nvidia_cuda_runtime_cu12-12.8.90-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl",
            },
            CatalogFile {
                path: crate::runtime::CUBLAS_WHEEL,
                bytes: 594_346_921,
                sha256: "8ac4e771d5a348c551b2a426eda6193c19aa630236b418086020df5ba9667142",
                url: "https://files.pythonhosted.org/packages/dc/61/e24b560ab2e2eaeb3c839129175fb330dfcfc29e5203196e5541a4c44682/nvidia_cublas_cu12-12.8.4.1-py3-none-manylinux_2_27_x86_64.whl",
            },
        ],
    },
];

pub fn catalog_item(id: &str) -> Option<&'static CatalogItem> {
    CATALOG.iter().find(|i| i.id == id && i.for_this_os())
}

/// 画面に見せる 1 件の状態。
#[derive(Clone, Debug, Serialize)]
pub struct DownloadStatus {
    pub id: &'static str,
    pub name: &'static str,
    pub kind: &'static str,
    pub repo: &'static str,
    /// 配布元のページ。
    pub url: String,
    pub license: &'static str,
    pub default: bool,
    pub total_bytes: u64,
    pub done_bytes: u64,
    /// `none` (未取得) / `downloading` / `installing` (照合と保管庫への取り込み) / `failed` / `cancelled` / `installed`
    pub state: &'static str,
    pub error: Option<String>,
}

#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Phase {
    Downloading,
    Installing,
    Failed,
    Cancelled,
    Done,
}

pub(crate) struct Job {
    pub done: AtomicU64,
    pub stop: AtomicBool,
    /// 最初の起動の自動取得か (終わったらエンジンを開始する)。
    pub auto: bool,
    pub phase: Mutex<(Phase, Option<String>)>,
}

impl Job {
    pub fn set(&self, phase: Phase, error: Option<String>) {
        *self.phase.lock().unwrap() = (phase, error);
    }
}

pub(crate) struct Downloads {
    pub root: PathBuf,
    pub jobs: Mutex<HashMap<&'static str, Arc<Job>>>,
}

impl Downloads {
    pub fn new(data_dir: &Path) -> Downloads {
        Downloads {
            root: data_dir.join("downloads"),
            jobs: Mutex::new(HashMap::new()),
        }
    }

    /// 動いていなければ新しい取得を登録して返す (動いていれば None)。
    pub fn begin(&self, id: &'static str, auto: bool) -> Option<Arc<Job>> {
        let mut jobs = self.jobs.lock().unwrap();
        if let Some(job) = jobs.get(id) {
            let phase = job.phase.lock().unwrap().0;
            if phase == Phase::Downloading || phase == Phase::Installing {
                return None;
            }
        }
        let job = Arc::new(Job {
            done: AtomicU64::new(0),
            stop: AtomicBool::new(false),
            auto,
            phase: Mutex::new((Phase::Downloading, None)),
        });
        jobs.insert(id, job.clone());
        Some(job)
    }

    pub fn stop(&self, id: &str) -> bool {
        match self.jobs.lock().unwrap().get(id) {
            Some(job) => {
                job.stop.store(true, Ordering::Relaxed);
                true
            }
            None => false,
        }
    }

    /// 取得か取り込みが動いているか。
    pub fn busy(&self) -> bool {
        self.jobs.lock().unwrap().values().any(|job| {
            let phase = job.phase.lock().unwrap().0;
            phase == Phase::Downloading || phase == Phase::Installing
        })
    }

    pub fn stop_all(&self) {
        for job in self.jobs.lock().unwrap().values() {
            job.stop.store(true, Ordering::Relaxed);
        }
    }

    pub fn status(&self, item: &'static CatalogItem, installed: bool) -> DownloadStatus {
        let job = self.jobs.lock().unwrap().get(item.id).cloned();
        let total = item.total_bytes();
        let (state, done, error) = match job.map(|j| {
            let (phase, error) = j.phase.lock().unwrap().clone();
            (phase, j.done.load(Ordering::Relaxed), error)
        }) {
            Some((Phase::Downloading, done, _)) => ("downloading", done, None),
            Some((Phase::Installing, _, _)) => ("installing", total, None),
            _ if installed => ("installed", total, None),
            Some((Phase::Failed, done, error)) => ("failed", done, error),
            Some((Phase::Cancelled, done, _)) => ("cancelled", done, None),
            Some((Phase::Done, _, _)) | None => ("none", 0, None),
        };
        DownloadStatus {
            id: item.id,
            name: item.name,
            kind: item.kind,
            repo: item.repo,
            url: item.page(),
            license: item.license,
            default: item.default,
            total_bytes: total,
            done_bytes: done,
            state,
            error,
        }
    }
}
