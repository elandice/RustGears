//! 라이브러리 공통 에러 타입.

use std::{fmt, io};

/// RustGears의 실패 가능한 API가 반환하는 에러.
///
/// `std::error::Error`를 구현하므로 `Box<dyn Error>`나 `anyhow`와 `?`로 바로 섞어 쓸 수 있습니다.
/// 형상 불일치처럼 호출 코드의 버그인 경우는 에러가 아니라 패닉으로 알립니다.
#[derive(Debug)]
pub enum Error {
    /// 파일 입출력 실패 또는 손상된 파일 내용 (메시지에 파일 경로 포함).
    Io(io::Error),
    /// 잘못된 인자 또는 지원하지 않는 구성.
    Invalid(String),
}

/// [`Error`]를 에러로 갖는 `Result` 별칭.
pub type Result<T> = std::result::Result<T, Error>;

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(e) => e.fmt(f),
            Error::Invalid(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for Error {}

impl From<io::Error> for Error {
    fn from(e: io::Error) -> Self {
        Error::Io(e)
    }
}

impl From<String> for Error {
    fn from(msg: String) -> Self {
        Error::Invalid(msg)
    }
}

impl From<&str> for Error {
    fn from(msg: &str) -> Self {
        Error::Invalid(msg.into())
    }
}
