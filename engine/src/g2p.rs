//! Text to phonemes with espeak-ng, loaded from a separate library at run time.
//!
//! Follows Python's phonemizer, which kokoro-onnx uses, so the two produce the same speech.

use std::ffi::{CStr, CString, c_char, c_int, c_uchar, c_void};
use std::path::Path;
use std::sync::LazyLock;

use anyhow::{Context, Result, bail, ensure};
use fancy_regex::Regex;
use libloading::Library;

const ESPEAK_RETRIEVAL: c_int = 1;
const ESPEAK_UTF8: c_int = 1;
const ESPEAK_IPA: c_int = 0x02;

/// Punctuation with the space around it. A point or comma between digits is part of a number.
static MARKS: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"(?:\s*(?:[;:!?¡¿—…"«»“”(){}\[\]]|(?<![0-9])[.,]|[.,](?![0-9]))+\s*)+"#)
        .expect("valid pattern")
});
/// These don't interrupt speech, so the words either side are pronounced together.
const INLINE_MARKS: &str = "\"«»“”()[]{}";

/// espeak marks where a foreign word starts and ends, as in "(en)wˈɛb(fr)". Python leaves
/// these in and Kokoro reads them out.
static LANGUAGE_MARKERS: LazyLock<Regex> =
    LazyLock::new(|| Regex::new(r"\([a-z]{2,3}(?:-[a-z0-9]+)*\)").expect("valid pattern"));

/// The start of espeak-ng's `espeak_VOICE`.
#[repr(C)]
struct VoiceEntry {
    name: *const c_char,
    /// A priority byte, then the language code.
    languages: *const c_char,
    identifier: *const c_char,
    gender: c_uchar,
}

enum Part {
    Words(String),
    Mark(String),
}

/// espeak-ng keeps global state, so use one per process.
pub struct Espeak {
    library: Library,
    lang: Option<String>,
}

impl Espeak {
    /// Changes the working directory to the one `data` is in, so other paths have to be
    /// absolute. espeak has room for 160 bytes of path, which on Windows it reads in the
    /// system's code page, and it goes back for more files with each new language.
    pub fn load(library: &Path, data: &Path) -> Result<Self> {
        let (Some(parent), Some(name)) = (data.parent(), data.file_name()) else {
            bail!("{} isn't an espeak-ng-data folder", data.display());
        };
        std::env::set_current_dir(parent)
            .with_context(|| format!("could not open {}", parent.display()))?;
        let name = CString::new(name.to_string_lossy().as_bytes())?;
        // SAFETY: the signature matches espeak-ng's speak_lib.h.
        let library = unsafe {
            let library = Library::new(library).with_context(|| {
                format!(
                    "could not load espeak-ng from {}{}",
                    library.display(),
                    crate::paths::load_hint(library)
                )
            })?;
            let initialize =
                library.get::<unsafe extern "C" fn(c_int, c_int, *const c_char, c_int) -> c_int>(
                    b"espeak_Initialize\0",
                )?;
            ensure!(
                initialize(ESPEAK_RETRIEVAL, 0, name.as_ptr(), 0) > 0,
                "espeak-ng could not read its data in {}",
                data.display()
            );
            library
        };
        Ok(Self {
            library,
            lang: None,
        })
    }

    fn use_lang(&mut self, lang: &str) -> Result<()> {
        if self.lang.as_deref() == Some(lang) {
            return Ok(());
        }
        // SAFETY: espeak returns a null-terminated array it owns, valid until the next call.
        unsafe {
            let list =
                self.library
                    .get::<unsafe extern "C" fn(*const c_void) -> *const *const VoiceEntry>(
                        b"espeak_ListVoices\0",
                    )?;
            let set_voice = self
                .library
                .get::<unsafe extern "C" fn(*const c_char) -> c_int>(b"espeak_SetVoiceByName\0")?;
            let mut entry = list(std::ptr::null());
            while !(*entry).is_null() {
                let voice = &**entry;
                let code = CStr::from_ptr(voice.languages.add(1));
                let identifier = CStr::from_ptr(voice.identifier);
                // MBROLA voices need a program espeak doesn't include.
                let is_mbrola = identifier.to_bytes().starts_with(b"mb");
                if code.to_bytes() == lang.as_bytes() && !is_mbrola {
                    let identifier = identifier.to_owned();
                    ensure!(
                        set_voice(identifier.as_ptr()) == 0,
                        "espeak-ng could not use {identifier:?}"
                    );
                    self.lang = Some(lang.to_owned());
                    return Ok(());
                }
                entry = entry.add(1);
            }
        }
        bail!("espeak-ng has no language {lang}")
    }

    fn words(&self, text: &str) -> Result<String> {
        let text = CString::new(text)?;
        let mut cursor: *const c_void = text.as_ptr().cast();
        let mut said = Vec::new();
        // SAFETY: espeak advances the cursor through `text`, which outlives the loop,
        // and nulls it at the end. The returned string is copied before the next call.
        unsafe {
            let to_phonemes =
                self.library.get::<unsafe extern "C" fn(
                    *mut *const c_void,
                    c_int,
                    c_int,
                ) -> *const c_char>(b"espeak_TextToPhonemes\0")?;
            while !cursor.is_null() {
                let phonemes = to_phonemes(&mut cursor, ESPEAK_UTF8, ESPEAK_IPA);
                if !phonemes.is_null() {
                    said.push(CStr::from_ptr(phonemes).to_string_lossy().into_owned());
                }
            }
        }
        let said = said.join(" ");
        Ok(join_words(&LANGUAGE_MARKERS.replace_all(&said, "")))
    }

    /// espeak drops punctuation, which Kokoro uses for phrasing, so it is put back.
    pub fn phonemize(&mut self, text: &str, lang: &str) -> Result<String> {
        self.use_lang(lang)?;
        let parts = split_marks(text)?;
        let mut alone = Vec::with_capacity(parts.len());
        for part in &parts {
            alone.push(match part {
                Part::Words(words) => self.words(words)?,
                Part::Mark(mark) => mark.clone(),
            });
        }
        let mut said = alone.clone();
        for span in inline_spans(&parts) {
            let words: Vec<&str> = span
                .iter()
                .filter_map(|index| match &parts[*index] {
                    Part::Words(words) => Some(words.as_str()),
                    Part::Mark(_) => None,
                })
                .collect();
            let together = self.words(&words.join(" "))?;
            let counts: Vec<usize> = span
                .iter()
                .map(|index| alone[*index].split_whitespace().count())
                .collect();
            let together: Vec<&str> = together.split_whitespace().collect();
            // espeak can join or split words; then there's no telling where the mark goes.
            if counts.contains(&0) || counts.iter().sum::<usize>() != together.len() {
                continue;
            }
            let mut start = 0;
            for (index, count) in span.iter().zip(counts) {
                said[*index] = together[start..start + count].join(" ");
                start += count;
            }
        }
        let mut punctuated = String::new();
        for (part, said) in parts.iter().zip(&said) {
            // Two marks close up when nothing between them is spoken.
            if matches!(part, Part::Mark(_)) && punctuated.ends_with(' ') {
                punctuated.pop();
            }
            punctuated.push_str(said);
        }
        Ok(join_words(&punctuated))
    }
}

fn join_words(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn split_marks(text: &str) -> Result<Vec<Part>> {
    let mut parts = Vec::new();
    let mut cursor = 0;
    for mark in MARKS.find_iter(text) {
        let mark = mark?;
        if cursor < mark.start() {
            parts.push(Part::Words(text[cursor..mark.start()].to_owned()));
        }
        parts.push(Part::Mark(mark.as_str().to_owned()));
        cursor = mark.end();
    }
    if cursor < text.len() {
        parts.push(Part::Words(text[cursor..].to_owned()));
    }
    Ok(parts)
}

/// Runs of words with only inline marks between them, as indices into `parts`.
fn inline_spans(parts: &[Part]) -> Vec<Vec<usize>> {
    let mut spans: Vec<Vec<usize>> = Vec::new();
    let mut joined = false;
    for (index, part) in parts.iter().enumerate() {
        match part {
            Part::Mark(mark) => {
                joined = mark
                    .chars()
                    .all(|symbol| symbol.is_whitespace() || INLINE_MARKS.contains(symbol));
            }
            Part::Words(_) => match spans.last_mut() {
                Some(span) if joined => span.push(index),
                _ => spans.push(vec![index]),
            },
        }
    }
    spans.retain(|span| span.len() > 1);
    spans
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decimals_are_not_split() {
        let actual = split_marks("took 1.5s, done.").unwrap();
        let words: Vec<&str> = actual
            .iter()
            .filter_map(|part| match part {
                Part::Words(words) => Some(words.as_str()),
                Part::Mark(_) => None,
            })
            .collect();
        assert_eq!(words, ["took 1.5s", "done"]);
    }

    #[test]
    fn brackets_join_words_but_commas_do_not() {
        let parts = split_marks("run (the tests) now, please").unwrap();
        assert_eq!(inline_spans(&parts), [vec![0, 2, 4]]);
    }
}
