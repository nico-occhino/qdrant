use std::sync::atomic::{AtomicBool, Ordering};

use crate::common::operation_error::OperationError;

static ASYNC_SCORER: AtomicBool = AtomicBool::new(false);

pub fn set_async_scorer(async_scorer: bool) {
    ASYNC_SCORER.store(async_scorer, Ordering::Relaxed);
}

pub fn get_async_scorer() -> bool {
    ASYNC_SCORER.load(Ordering::Relaxed)
}

/// Minimal number of bytes we read from disk in one go
/// WARN: this might be system dependent, so we assume 4Kb, which might be wrong
/// ToDo: read this from system
pub const PAGE_SIZE_BYTES: usize = 4096;

/// Number of vectors we read from storage in one batch
/// in case we need to score an iterator of vector ids
pub const VECTOR_READ_BATCH_SIZE: usize = 64;

#[cfg(any(test, feature = "testing"))]
pub const CHUNK_SIZE: usize = 512 * 1024;

/// Vector storage chunk size in bytes
#[cfg(not(any(test, feature = "testing")))]
pub const CHUNK_SIZE: usize = 32 * 1024 * 1024;

/// Research (A13 E-11): environment variable that sets the chunk size, in bytes, of chunked mmap vector storages
/// created by a test build. The 512 KiB test chunk makes a 100M-vector collection hold hundreds of thousands of
/// chunk files, one mapping each, past the kernel's `vm.max_map_count`.
pub const CHUNK_SIZE_ENV: &str = "QDRANT_TEST_VECTOR_CHUNK_BYTES";

/// Chunk size, in bytes, for a newly created chunked mmap vector storage. An existing storage keeps the size stored
/// in its own config. Production builds: always [`CHUNK_SIZE`]. Test builds: [`CHUNK_SIZE_ENV`] if set, read once.
#[cfg(not(any(test, feature = "testing")))]
pub fn new_storage_chunk_size() -> usize {
    CHUNK_SIZE
}

#[cfg(any(test, feature = "testing"))]
pub fn new_storage_chunk_size() -> usize {
    static SIZE: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| chunk_size_from_env(std::env::var(CHUNK_SIZE_ENV).ok().as_deref()))
}

/// Parse a [`CHUNK_SIZE_ENV`] value; unset means [`CHUNK_SIZE`]. Panics on anything but a positive integer, so a
/// mistyped value cannot silently fall back to the default.
#[cfg(any(test, feature = "testing"))]
pub fn chunk_size_from_env(value: Option<&str>) -> usize {
    match value {
        None => CHUNK_SIZE,
        Some(v) => match v.trim().parse::<usize>() {
            Ok(n) if n > 0 => n,
            _ => panic!("{CHUNK_SIZE_ENV}={v:?}: expected a positive integer number of bytes"),
        },
    }
}

pub fn error_immutable_insert() -> OperationError {
    OperationError::service_error("Cannot insert into an immutable vector storage")
}

#[cfg(test)]
mod chunk_size_env_tests {
    use super::*;

    #[test]
    fn unset_means_the_build_default() {
        assert_eq!(chunk_size_from_env(None), CHUNK_SIZE);
    }

    #[test]
    fn a_positive_integer_is_used() {
        assert_eq!(chunk_size_from_env(Some("33554432")), 32 * 1024 * 1024);
        assert_eq!(chunk_size_from_env(Some(" 1048576\n")), 1024 * 1024);
    }

    #[test]
    #[should_panic(expected = "expected a positive integer")]
    fn zero_is_refused() {
        chunk_size_from_env(Some("0"));
    }

    #[test]
    #[should_panic(expected = "expected a positive integer")]
    fn a_unit_suffix_is_refused() {
        chunk_size_from_env(Some("32MiB"));
    }
}
