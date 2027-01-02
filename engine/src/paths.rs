//! Where things are when the caller doesn't say: libraries beside the exe, as the release
//! archives have them, and everything else in stackvox's cache folder.

use std::env;
use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
use std::path::PathBuf;

use anyhow::{Context, Result};

/// The Python package's rules, so the two share one copy of the model.
pub fn cache_dir() -> Result<PathBuf> {
    if let Some(chosen) = env::var_os("STACKVOX_CACHE_DIR").filter(|dir| !dir.is_empty()) {
        return Ok(chosen.into());
    }
    #[cfg(windows)]
    let found = env::var_os("LOCALAPPDATA").map(|dir| PathBuf::from(dir).join("stackvox"));
    #[cfg(not(windows))]
    let found = env::var_os("HOME").map(|home| PathBuf::from(home).join(".cache/stackvox"));
    found.context("no home folder to keep the model in; set STACKVOX_CACHE_DIR")
}

pub fn beside_exe(name: &str) -> Result<PathBuf> {
    let exe = env::current_exe()?;
    // Someone may have put a link to it on their PATH. Not on Windows, where the result
    // is a \\?\ path that espeak-ng can't open.
    #[cfg(not(windows))]
    let exe = exe.canonicalize()?;
    Ok(exe.with_file_name(name))
}

pub fn library(name: &str) -> Result<PathBuf> {
    beside_exe(&format!("{DLL_PREFIX}{name}{DLL_SUFFIX}"))
}

/// What ONNX Runtime and espeak-ng need on Windows, and the archives can't include.
const VC_RUNTIME: [&str; 4] = [
    "msvcp140.dll",
    "msvcp140_1.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
];

#[derive(Debug)]
pub struct MissingVcRuntime;

impl MissingVcRuntime {
    /// For apps, which may want to offer the download themselves.
    pub const CODE: &str = "missing_vc_runtime";
}

impl std::fmt::Display for MissingVcRuntime {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(
            "the Microsoft Visual C++ runtime isn't installed; \
             get it from https://aka.ms/vs/17/release/vc_redist.x64.exe",
        )
    }
}

impl std::error::Error for MissingVcRuntime {}

/// Looks for the runtime itself, as Windows doesn't say which library was missing when
/// one that needs it fails to load.
pub fn check_vc_runtime() -> Result<()> {
    // SAFETY: Microsoft's own libraries, which the ones that need them load anyway.
    let is_there = |name: &str| unsafe { libloading::Library::new(name) }.is_ok();
    if cfg!(windows) && !VC_RUNTIME.into_iter().all(is_there) {
        return Err(MissingVcRuntime.into());
    }
    Ok(())
}
