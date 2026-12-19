//! 動作の記録 (メモリの上に、新しいものから一定の行数だけ持つ)。画面の「ログ」が読む。ファイルには書かない。
use crate::store::nanos;
use serde::Serialize;
use std::{collections::VecDeque, sync::Mutex};

const MAX_LINES: usize = 1000;

#[derive(Clone, Debug, Serialize)]
pub struct LogLine {
    /// 通し番号 (1 から)。`after` に渡すと、それより新しい行だけを読める。
    pub seq: u64,
    pub unix_ms: u64,
    /// `info` / `warn` / `error`
    pub level: &'static str,
    pub text: String,
}

#[derive(Default)]
pub struct Logs {
    inner: Mutex<(u64, VecDeque<LogLine>)>,
}

impl Logs {
    pub fn push(&self, level: &'static str, text: impl Into<String>) {
        let mut inner = self.inner.lock().unwrap();
        inner.0 += 1;
        let line = LogLine {
            seq: inner.0,
            unix_ms: (nanos() / 1_000_000) as u64,
            level,
            text: text.into(),
        };
        if inner.1.len() == MAX_LINES {
            inner.1.pop_front();
        }
        inner.1.push_back(line);
    }
    pub fn info(&self, text: impl Into<String>) {
        self.push("info", text)
    }
    pub fn error(&self, text: impl Into<String>) {
        self.push("error", text)
    }
    /// `after` より新しい行 (古い順)。
    pub fn list(&self, after: u64) -> Vec<LogLine> {
        let inner = self.inner.lock().unwrap();
        inner.1.iter().filter(|l| l.seq > after).cloned().collect()
    }
}
