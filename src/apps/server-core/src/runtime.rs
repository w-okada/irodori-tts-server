//! Linux の CUDA バックエンド (`libirn_cuda.so`) が頼る NVIDIA のライブラリ (CUDA ランタイムと cuBLAS)。
//!
//! アプリには同梱しない。利用者の指示で NVIDIA の wheel (zip) を取得し ([`crate::downloads::CATALOG`] の `runtime`)、
//! 中の `.so` を書き換えずに `<data>/runtime/cuda/` へ取り出す。使うときは、バックエンドを読み込む前にこのプロセスへ
//! 先に読み込んでおく (同じ soname の依存として使われる)。OS に CUDA が入っていれば、これは要らない。
use std::path::{Path, PathBuf};

pub const CUDA_ID: &str = "cuda-runtime";
pub const CUDART_WHEEL: &str = "nvidia_cuda_runtime_cu12.whl";
pub const CUBLAS_WHEEL: &str = "nvidia_cublas_cu12.whl";

/// (wheel、wheel の中のパス、置く名前)。ライブラリは読み込む順 (頼られる側が先)。
const FILES: [(&str, &str, &str); 4] = [
    (
        CUDART_WHEEL,
        "nvidia/cuda_runtime/lib/libcudart.so.12",
        "libcudart.so.12",
    ),
    (
        CUBLAS_WHEEL,
        "nvidia/cublas/lib/libcublasLt.so.12",
        "libcublasLt.so.12",
    ),
    (
        CUBLAS_WHEEL,
        "nvidia/cublas/lib/libcublas.so.12",
        "libcublas.so.12",
    ),
    (
        CUBLAS_WHEEL,
        "nvidia_cublas_cu12-12.8.4.1.dist-info/License.txt",
        "License.txt",
    ),
];
/// 取り出しが済んだ印 (最後に置く)。
const MARK: &str = "installed";

pub fn cuda_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("runtime").join("cuda")
}

pub fn cuda_installed(data_dir: &Path) -> bool {
    let dir = cuda_dir(data_dir);
    dir.join(MARK).is_file() && FILES.iter().all(|f| dir.join(f.2).is_file())
}

/// 取得した wheel (`downloads` の中) からライブラリを取り出して置く。
pub fn install_cuda(wheels: &Path, data_dir: &Path, stop: &dyn Fn() -> bool) -> Result<(), String> {
    use std::io::{Read, Write};
    let dir = cuda_dir(data_dir);
    let _ = std::fs::remove_file(dir.join(MARK));
    std::fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    for (wheel, inside, name) in FILES {
        let path = wheels.join(wheel);
        let file = std::fs::File::open(&path)
            .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let mut zip = zip::ZipArchive::new(std::io::BufReader::new(file))
            .map_err(|e| format!("{wheel} is not a zip archive: {e}"))?;
        let mut entry = zip
            .by_name(inside)
            .map_err(|e| format!("{wheel} has no {inside}: {e}"))?;
        let dest = dir.join(name);
        let part = dir.join(format!("{name}.part"));
        let mut out = std::fs::File::create(&part)
            .map_err(|e| format!("cannot write {}: {e}", part.display()))?;
        let mut buf = vec![0u8; 1 << 20];
        loop {
            if stop() {
                drop(out);
                let _ = std::fs::remove_file(&part);
                return Err("stopped".into());
            }
            // 読み切ったところで zip の CRC も照合される
            let n = entry
                .read(&mut buf)
                .map_err(|e| format!("cannot unpack {inside}: {e}"))?;
            if n == 0 {
                break;
            }
            out.write_all(&buf[..n])
                .map_err(|e| format!("cannot write {}: {e}", part.display()))?;
        }
        out.flush()
            .and_then(|()| std::fs::rename(&part, &dest))
            .map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
    }
    std::fs::write(
        dir.join(MARK),
        "nvidia-cuda-runtime-cu12 12.8.90, nvidia-cublas-cu12 12.8.4.1\n",
    )
    .map_err(|e| format!("cannot write {}: {e}", dir.display()))
}

/// 取り出してあるライブラリをこのプロセスに読み込む (無ければ何もしない)。
pub fn preload_cuda(data_dir: &Path) -> Result<bool, String> {
    if !cuda_installed(data_dir) {
        return Ok(false);
    }
    let dir = cuda_dir(data_dir);
    for (_, _, name) in FILES.iter().filter(|f| f.2.contains(".so")) {
        irn::preload_library(&dir.join(name)).map_err(|e| e.to_string())?;
    }
    Ok(true)
}
