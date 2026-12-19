//! server-core 共通のエラー。REST 層はこの `code` をそのまま応答に使う。
use std::fmt;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ServerCoreError {
    /// 機械可読な種類: invalid_argument / not_found / conflict / unsupported / too_large / cancelled / engine / io / internal
    pub code: &'static str,
    pub message: String,
}

impl ServerCoreError {
    pub fn new(code: &'static str, message: impl Into<String>) -> ServerCoreError {
        ServerCoreError {
            code,
            message: message.into(),
        }
    }
    pub fn invalid(message: impl Into<String>) -> ServerCoreError {
        Self::new("invalid_argument", message)
    }
    pub fn not_found(message: impl Into<String>) -> ServerCoreError {
        Self::new("not_found", message)
    }
    pub fn conflict(message: impl Into<String>) -> ServerCoreError {
        Self::new("conflict", message)
    }
    pub fn io(what: &str, e: std::io::Error) -> ServerCoreError {
        Self::new("io", format!("{what}: {e}"))
    }
}

impl fmt::Display for ServerCoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.code, self.message)
    }
}
impl std::error::Error for ServerCoreError {}

impl From<irn::Error> for ServerCoreError {
    fn from(e: irn::Error) -> ServerCoreError {
        let code = match &e {
            irn::Error::Argument(_) => "invalid_argument",
            irn::Error::Unsupported(_) => "unsupported",
            irn::Error::Cancelled => "cancelled",
            _ => "engine",
        };
        ServerCoreError::new(code, e.message())
    }
}

pub type ServerCoreResult<T> = Result<T, ServerCoreError>;
