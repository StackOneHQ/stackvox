//! Where things are when the caller doesn't say: libraries beside the exe, as the release
//! archives have them, and everything else in stackvox's cache folder.

use std::env;
use std::env::consts::{DLL_PREFIX, DLL_SUFFIX};
use std::path::{Path, PathBuf};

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

/// Why a library that is there may not load, if there's a likely reason.
pub fn load_hint(library: &Path) -> &'static str {
    if cfg!(windows) && library.exists() {
        " (it needs the Microsoft Visual C++ runtime, from https://aka.ms/vs/17/release/vc_redist.x64.exe)"
    } else {
        ""
    }
}
