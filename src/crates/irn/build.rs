//! エンジンのコア API (src/engines/irodori の irn_tts.h) をリンクする。
//!   IRN_LIB_DIR    … ビルド済みの共有ライブラリ (libirn.so / libirn.dylib / irn.dll) があるディレクトリ。
//!                     指定があればそれを動的リンクする (実行時にもそのライブラリが見つかる必要がある)。
//!   IRN_ENGINE_DIR … src/engines/irodori の場所 (既定: この crate から見た ../../engines/irodori)。
//!   CXX            … C++ コンパイラ (既定: clang++-18 / clang++ があればそれ。エンジンは clang で計測・検証している)。
//! IRN_LIB_DIR が無ければ、cc crate でコア API (C++20、ヘッダ主体 + src/irn_tts_c.cpp) をその場でビルドして
//! 静的リンクする (CMake 不要)。
use std::{env, path::PathBuf, process::Command};

fn has(cmd: &str) -> bool {
    Command::new(cmd)
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false)
}

fn main() {
    for name in ["IRN_LIB_DIR", "IRN_ENGINE_DIR", "CXX"] {
        println!("cargo:rerun-if-env-changed={name}");
    }
    let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap());
    let engine = env::var_os("IRN_ENGINE_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest.join("../../engines/irodori"));
    let engine = engine.canonicalize().unwrap_or(engine);
    // 開発時に GPU ライブラリのビルドフォルダを見つけるため (lib.rs の use_dev_backend_dir)
    println!("cargo:rustc-env=IRN_ENGINE_DIR_BUILT={}", engine.display());
    let os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let arch = env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();

    if let Some(dir) = env::var_os("IRN_LIB_DIR") {
        let dir = PathBuf::from(dir);
        assert!(dir.is_dir(), "IRN_LIB_DIR: {} not found", dir.display());
        println!("cargo:rerun-if-changed={}", dir.display());
        println!("cargo:rustc-link-search=native={}", dir.display());
        println!("cargo:rustc-link-lib=dylib=irn");
        return;
    }

    for sub in ["include", "src/irn_tts_c.cpp"] {
        println!("cargo:rerun-if-changed={}", engine.join(sub).display());
    }
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++20")
        .include(engine.join("include"))
        .file(engine.join("src/irn_tts_c.cpp"))
        .opt_level(3)
        .define("NDEBUG", None)
        // 静的リンクなので、関数に dllexport / dllimport も可視性の指定も付けない
        .define("IRN_API", "")
        .warnings(false)
        .flag("-ffp-contract=off");
    // クロスビルド (例: Linux から x86_64-pc-windows-gnu) では cc crate の規則 (CXX_<target> など) に任せる。
    let native = env::var("HOST").ok() == env::var("TARGET").ok();
    if native && env::var_os("CXX").is_none() {
        // エンジンの速度と正確さは clang で確認している。無ければ cc crate の既定 (g++ など) に任せる。
        if let Some(cxx) = ["clang++-18", "clang++"].into_iter().find(|c| has(c)) {
            build.compiler(cxx);
        }
    }
    // ISA: CMakeLists.txt と同じ既定 (x86-64: AVX2+FMA+F16C、Apple シリコン: apple-m1、その他の AArch64: armv8-a)。
    match (arch.as_str(), os.as_str()) {
        ("x86_64", _) => {
            for f in ["-mavx2", "-mfma", "-mf16c"] {
                build.flag(f);
            }
        }
        ("aarch64", "macos") => {
            // 行列積に Accelerate を使う
            build.flag("-mcpu=apple-m1");
            build.define("IRN_USE_ACCELERATE", None);
            println!("cargo:rustc-link-lib=framework=Accelerate");
        }
        ("aarch64", _) => {
            build.flag("-march=armv8-a");
        }
        _ => panic!("the irodori engine supports x86-64 and AArch64 only"),
    }
    // Windows (MinGW): C++ の実行時ライブラリを実行ファイルに含める (libstdc++-6.dll を一緒に配らなくて済むように)
    let mingw = os == "windows" && env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu");
    if mingw {
        build.cpp_link_stdlib(None);
    }
    // ライブラリの場所はコンパイラに聞く
    let static_dirs: Vec<PathBuf> = if mingw {
        let compiler = build.get_compiler();
        ["libstdc++.a", "libwinpthread.a"]
            .iter()
            .filter_map(|lib| {
                let out = compiler
                    .to_command()
                    .arg(format!("-print-file-name={lib}"))
                    .output()
                    .ok()?;
                let path = PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
                path.is_absolute()
                    .then(|| path.parent().map(PathBuf::from))?
            })
            .collect()
    } else {
        Vec::new()
    };
    build.compile("irn");
    if mingw {
        for dir in static_dirs {
            println!("cargo:rustc-link-search=native={}", dir.display());
        }
        println!("cargo:rustc-link-lib=static=stdc++");
        println!("cargo:rustc-link-lib=static=winpthread");
    }
    if os == "linux" {
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=dl");
    }
}
