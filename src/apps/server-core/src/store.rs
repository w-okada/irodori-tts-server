//! 保管庫 (モデル / 声) が共通で使う小さい部品: id の検証、名前からの id 作り、壊れないファイルの書き込み。
use crate::error::{ServerCoreError, ServerCoreResult};
use serde::{Serialize, de::DeserializeOwned};
use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

/// id は英数字と `-` `_` だけからなる文字列。パスの部品として使う前に必ず検証する。
pub fn valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
}

pub(crate) fn check_id(id: &str, what: &str) -> ServerCoreResult<()> {
    if valid_id(id) {
        Ok(())
    } else {
        Err(ServerCoreError::invalid(format!("invalid {what} id")))
    }
}

fn slug(name: &str, fallback: &str) -> String {
    let mut s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_lowercase()
            } else {
                '-'
            }
        })
        .collect();
    while s.contains("--") {
        s = s.replace("--", "-");
    }
    let s: String = s.trim_matches('-').chars().take(40).collect();
    if s.is_empty() { fallback.into() } else { s }
}

/// ランダムな UUID (v4。小文字、ハイフン区切り)。乱数は、標準ライブラリが OS から取る種 (ハッシュの種) に、時刻を混ぜて作る。
pub fn new_uuid() -> String {
    use std::hash::{BuildHasher, Hasher};
    let word = |salt: u64| {
        let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
        hasher.write_u128(nanos());
        hasher.write_u64(salt);
        hasher.finish()
    };
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&word(1).to_be_bytes());
    bytes[8..].copy_from_slice(&word(2).to_be_bytes());
    bytes[6] = (bytes[6] & 0x0f) | 0x40; // version 4
    bytes[8] = (bytes[8] & 0x3f) | 0x80; // variant
    let hex: String = bytes.iter().map(|b| format!("{b:02x}")).collect();
    format!(
        "{}-{}-{}-{}-{}",
        &hex[..8],
        &hex[8..12],
        &hex[12..16],
        &hex[16..20],
        &hex[20..]
    )
}

/// UUID の形 (8-4-4-4-12 桁の小文字の 16 進数) か。
pub fn is_uuid(id: &str) -> bool {
    id.len() == 36
        && id.bytes().enumerate().all(|(i, b)| match i {
            8 | 13 | 18 | 23 => b == b'-',
            _ => b.is_ascii_digit() || (b'a'..=b'f').contains(&b),
        })
}

pub(crate) fn nanos() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

pub(crate) fn unix_now() -> u64 {
    (nanos() / 1_000_000_000) as u64
}

/// `root` の下にまだ無い id を名前から作る (日本語だけの名前は `fallback` になる)。
pub(crate) fn new_id(root: &Path, name: &str, fallback: &str) -> String {
    let base = slug(name, fallback);
    if !root.join(&base).exists() {
        return base;
    }
    (2..)
        .map(|n| format!("{base}-{n}"))
        .find(|id| !root.join(id).exists())
        .unwrap()
}

/// 一時ファイルに書いてから rename する (途中で落ちても壊れたファイルが残らない)。
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut tmp = path.as_os_str().to_owned();
    tmp.push(format!(".tmp-{}-{}", std::process::id(), nanos()));
    let tmp = PathBuf::from(tmp);
    let result = (|| {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        fs::rename(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

pub(crate) fn write_json<T: Serialize>(path: &Path, value: &T) -> ServerCoreResult<()> {
    let text = serde_json::to_vec_pretty(value)
        .map_err(|e| ServerCoreError::new("internal", format!("serialize: {e}")))?;
    write_atomic(path, &text).map_err(|e| ServerCoreError::io(&path.display().to_string(), e))
}

pub(crate) fn read_json<T: DeserializeOwned>(path: &Path) -> ServerCoreResult<T> {
    let text = fs::read(path).map_err(|e| ServerCoreError::io(&path.display().to_string(), e))?;
    serde_json::from_slice(&text)
        .map_err(|e| ServerCoreError::new("io", format!("{}: {e}", path.display())))
}

/// 大きいファイルを保管庫へ入れる: 同じファイルシステムならハードリンク (一瞬で、容量も増えない)、だめなら複製。
pub(crate) fn link_or_copy(source: &Path, dest: &Path) -> ServerCoreResult<u64> {
    let source = source
        .canonicalize()
        .map_err(|e| ServerCoreError::io(&source.display().to_string(), e))?;
    if fs::hard_link(&source, dest).is_err() {
        fs::copy(&source, dest).map_err(|e| ServerCoreError::io(&dest.display().to_string(), e))?;
    }
    fs::metadata(dest)
        .map(|m| m.len())
        .map_err(|e| ServerCoreError::io(&dest.display().to_string(), e))
}
