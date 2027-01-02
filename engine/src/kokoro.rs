//! Kokoro inference, matching what kokoro-onnx does for a single sentence.

use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use anyhow::{Context, Result, ensure};
use ort::environment::Environment;
use ort::session::Session;
use ort::value::Tensor;

pub const SAMPLE_RATE: u32 = 24_000;
pub const SPEEDS: std::ops::RangeInclusive<f32> = 0.5..=2.0;
const MAX_PHONEMES: usize = 510;
const STYLE_WIDTH: usize = 256;
const TRIM_FRAME: usize = 2048;
const TRIM_HOP: usize = 512;
const TRIM_BELOW_PEAK_DB: f64 = 60.0;

/// The voices in the voice pack, known without it so they can be listed before the
/// download.
pub fn voice_names() -> impl Iterator<Item = &'static str> {
    include_str!("voices.txt").lines()
}

pub struct Kokoro {
    session: Session,
    voices: HashMap<String, Vec<f32>>,
    vocab: HashMap<char, i64>,
}

impl Kokoro {
    pub fn load(
        environment: &Environment,
        model: &Path,
        voices: &Path,
        threads: Option<usize>,
    ) -> Result<Self> {
        let mut builder = Session::builder(environment)?;
        if let Some(threads) = threads {
            builder = builder
                .with_intra_threads(threads)
                .map_err(|error| anyhow::anyhow!("could not set the thread count: {error}"))?;
        }
        let session = builder
            .commit_from_file(model)
            .with_context(|| format!("could not load the model {}", model.display()))?;
        let vocab: HashMap<String, i64> = serde_json::from_str(include_str!("vocab.json"))?;
        Ok(Self {
            session,
            voices: read_voices(voices)?,
            vocab: vocab
                .into_iter()
                .filter_map(|(symbol, id)| symbol.chars().next().map(|first| (first, id)))
                .collect(),
        })
    }

    pub fn has_voice(&self, name: &str) -> bool {
        self.voices.contains_key(name)
    }

    /// The phonemes the model knows, in pieces it can take. None if it knows none.
    pub fn parts(&self, phonemes: &str) -> Vec<Vec<char>> {
        let known: Vec<char> = phonemes
            .chars()
            .filter(|symbol| self.vocab.contains_key(symbol))
            .collect();
        split_to_fit(&known)
            .into_iter()
            .map(<[char]>::to_vec)
            .collect()
    }

    /// Speaks one of `parts`.
    pub fn synthesize(&mut self, part: &[char], voice: &str, speed: f32) -> Result<Vec<f32>> {
        ensure!(
            SPEEDS.contains(&speed),
            "speed must be between {} and {}, got {speed}",
            SPEEDS.start(),
            SPEEDS.end()
        );
        let styles = self
            .voices
            .get(voice)
            .with_context(|| format!("unknown voice {voice}"))?;
        let ids: Vec<i64> = part.iter().map(|symbol| self.vocab[symbol]).collect();

        // One style vector per phoneme count, so n phonemes use row n - 1.
        let row = ids.len().min(styles.len() / STYLE_WIDTH) - 1;
        let style = styles[row * STYLE_WIDTH..(row + 1) * STYLE_WIDTH].to_vec();
        let mut tokens = Vec::with_capacity(ids.len() + 2);
        tokens.push(0);
        tokens.extend(ids);
        tokens.push(0);

        let outputs = self.session.run(ort::inputs![
            "tokens" => Tensor::from_array(([1, tokens.len()], tokens))?,
            "style" => Tensor::from_array(([1, STYLE_WIDTH], style))?,
            "speed" => Tensor::from_array(([1], vec![speed]))?,
        ])?;
        let (_, audio) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(trim(audio).to_vec())
    }
}

/// Cuts a sentence too long for the model after a punctuation mark, or failing that
/// between words.
fn split_to_fit(mut phonemes: &[char]) -> Vec<&[char]> {
    let mut parts = Vec::new();
    while phonemes.len() > MAX_PHONEMES {
        let window = &phonemes[..MAX_PHONEMES];
        let cut = window
            .iter()
            .rposition(|symbol| ";:,.!?—…".contains(*symbol))
            .or_else(|| window.iter().rposition(|symbol| *symbol == ' '))
            .map_or(MAX_PHONEMES, |last| last + 1);
        let (part, rest) = phonemes.split_at(cut);
        parts.push(part);
        phonemes = rest;
    }
    if phonemes.iter().any(|symbol| *symbol != ' ') {
        parts.push(phonemes);
    }
    parts
}

/// Drops leading and trailing silence, as `librosa.effects.trim` does with its defaults.
fn trim(audio: &[f32]) -> &[f32] {
    let half = TRIM_FRAME / 2;
    let power: Vec<f64> = (0..=audio.len() / TRIM_HOP)
        .map(|frame| {
            let centre = frame * TRIM_HOP;
            let window = &audio[centre.saturating_sub(half)..(centre + half).min(audio.len())];
            window
                .iter()
                .map(|sample| f64::from(*sample).powi(2))
                .sum::<f64>()
                / TRIM_FRAME as f64
        })
        .collect();
    let threshold =
        power.iter().copied().fold(0.0, f64::max) * 10f64.powf(-TRIM_BELOW_PEAK_DB / 10.0);
    let loud = |value: &f64| *value > threshold;
    match (power.iter().position(loud), power.iter().rposition(loud)) {
        (Some(first), Some(last)) => {
            &audio[first * TRIM_HOP..((last + 1) * TRIM_HOP).min(audio.len())]
        }
        _ => &[],
    }
}

/// The voice pack is a NumPy .npz: a zip holding one float32 .npy array per voice.
fn read_voices(path: &Path) -> Result<HashMap<String, Vec<f32>>> {
    let file = File::open(path)
        .with_context(|| format!("could not open the voice pack {}", path.display()))?;
    let mut archive = zip::ZipArchive::new(file)?;
    let mut voices = HashMap::new();
    for index in 0..archive.len() {
        let mut entry = archive.by_index(index)?;
        let name = entry.name()?.trim_end_matches(".npy").to_owned();
        let mut bytes = Vec::new();
        entry.read_to_end(&mut bytes)?;
        voices.insert(
            name.clone(),
            read_npy(&bytes).with_context(|| format!("voice {name}"))?,
        );
    }
    Ok(voices)
}

fn read_npy(bytes: &[u8]) -> Result<Vec<f32>> {
    ensure!(
        bytes.len() > 10 && bytes.starts_with(b"\x93NUMPY\x01"),
        "not a version 1 .npy file"
    );
    let start = 10 + usize::from(u16::from_le_bytes([bytes[8], bytes[9]]));
    let header = String::from_utf8_lossy(bytes.get(10..start).context("truncated header")?);
    ensure!(
        header.contains("'<f4'") && header.contains("'fortran_order': False"),
        "unexpected layout: {header}"
    );
    let data = &bytes[start..];
    ensure!(
        !data.is_empty() && data.len().is_multiple_of(STYLE_WIDTH * 4),
        "unexpected size"
    );
    Ok(data
        .as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| f32::from_le_bytes(*chunk))
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trim_drops_silence_around_speech() {
        let mut audio = vec![0.0; 10 * TRIM_HOP];
        audio.extend(vec![0.5; 10 * TRIM_HOP]);
        audio.extend(vec![0.0; 10 * TRIM_HOP]);
        let actual = trim(&audio);
        assert!(actual.len() >= 10 * TRIM_HOP && actual.len() < 16 * TRIM_HOP);
    }

    #[test]
    fn trim_of_silence_is_empty() {
        assert!(trim(&[0.0; 5000]).is_empty());
    }

    fn split_lengths(text: &str) -> Vec<usize> {
        let phonemes: Vec<char> = text.chars().collect();
        split_to_fit(&phonemes)
            .into_iter()
            .map(<[char]>::len)
            .collect()
    }

    #[test]
    fn long_sentences_split_at_marks_then_words_then_anywhere() {
        assert_eq!(split_lengths(&"a".repeat(510)), [510]);
        let words = "aaaa ".repeat(120);
        assert_eq!(split_lengths(&words), [510, 90]);
        let clause = format!("{},{}", "aaaa ".repeat(60), "aaaa ".repeat(60));
        assert_eq!(split_lengths(&clause), [301, 300]);
        assert_eq!(split_lengths(&"a".repeat(600)), [510, 90]);
    }

    #[test]
    fn nothing_to_say_has_no_parts() {
        assert!(split_lengths("").is_empty());
        assert!(split_lengths("  ").is_empty());
    }
}
