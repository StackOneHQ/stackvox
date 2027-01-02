/// `eprintln!` panics once whoever was reading stderr has gone, which would stop the
/// daemon from exiting along with the app that started it.
macro_rules! log {
    ($($message:tt)*) => {{
        let _ = std::io::Write::write_fmt(
            &mut std::io::stderr(),
            format_args!("{}\n", format_args!($($message)*)),
        );
    }};
}

mod audio;
mod g2p;
mod kokoro;
mod models;
mod paths;
mod resample;
mod server;
mod text;
mod watchdog;

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use anyhow::{Context, Result, ensure};
use clap::{Args, Parser, Subcommand};
use ort::environment::Environment;
use serde_json::{Value, json};

use g2p::Espeak;
use kokoro::{Kokoro, SAMPLE_RATE};
use watchdog::Watchdog;

/// sysexits' EX_TEMPFAIL. An app that restarts right after a crash can find the old daemon
/// still on its way out, and this tells it to try again.
const EXIT_PIPE_IN_USE: u8 = 75;

/// stackvox without Python: speaks text with Kokoro, on this machine.
#[derive(Parser)]
#[command(version)]
struct Cli {
    /// Pipe (Windows) or socket to use, by name or path; defaults to one per user.
    #[arg(long, global = true)]
    pipe: Option<String>,
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Write each line of a file to its own wav, with timings on stdout.
    Batch {
        #[command(flatten)]
        engine: EngineArgs,
        lines: PathBuf,
        out_dir: PathBuf,
        #[arg(long, default_value_t = 1.0)]
        speed: f32,
    },
    /// Show what would be said: reads lines of {"text", "lang", "markdown"} on stdin.
    Inspect {
        #[command(flatten)]
        espeak: EspeakArgs,
    },
    /// Speak requests from the pipe, once the model is there.
    Serve {
        #[command(flatten)]
        engine: EngineArgs,
        /// Give every utterance this many seconds, to try the watchdog out.
        #[arg(long, hide = true)]
        utterance_budget: Option<u64>,
        /// Unload the model after this many seconds without speech; 0 keeps it loaded.
        #[arg(long, default_value_t = 600)]
        idle_unload: u64,
        /// Exit when stdin closes. An app that starts the daemon with a pipe for stdin,
        /// and holds on to it, then takes the daemon with it however it ends.
        #[arg(long)]
        exit_with_stdin: bool,
    },
    /// Print what the daemon is doing, as JSON.
    Status,
    /// Print the voices and their languages, as JSON.
    Voices,
    /// Have the daemon fetch the model files it lacks; `status` has the progress.
    Download,
    CancelDownload,
    /// Ask the daemon to speak.
    Say {
        text: String,
        #[arg(long)]
        voice: Option<String>,
        /// Say Markdown and engineering shorthand the way a person would.
        #[arg(long)]
        normalize: bool,
    },
    /// Stop the current speech and empty the queue.
    Cancel,
    /// Shut the daemon down.
    Stop,
}

#[derive(Args)]
struct EngineArgs {
    /// Folder for the model files; defaults to stackvox's cache folder.
    #[arg(long)]
    models: Option<PathBuf>,
    /// The ONNX Runtime library; defaults to the one beside this program.
    #[arg(long)]
    onnxruntime: Option<PathBuf>,
    #[arg(long, default_value = "af_sarah")]
    voice: String,
    #[command(flatten)]
    espeak: EspeakArgs,
    #[arg(long)]
    threads: Option<usize>,
}

#[derive(Args)]
struct EspeakArgs {
    /// The espeak-ng library; defaults to the one beside this program.
    #[arg(long)]
    espeak: Option<PathBuf>,
    /// The espeak-ng-data folder; defaults to the one beside this program.
    #[arg(long)]
    espeak_data: Option<PathBuf>,
}

/// Everything `Engine::load` opens.
struct EnginePaths {
    models: PathBuf,
    onnxruntime: PathBuf,
    espeak: EspeakPaths,
}

struct EspeakPaths {
    library: PathBuf,
    data: PathBuf,
}

/// Absolute, as loading espeak changes the working directory. So these have to be worked
/// out before the first load, and kept for the later ones.
fn chosen(path: Option<PathBuf>, default: impl Fn() -> Result<PathBuf>) -> Result<PathBuf> {
    let path = path.map_or_else(default, Ok)?;
    Ok(std::path::absolute(path)?)
}

impl EngineArgs {
    fn paths(&self) -> Result<EnginePaths> {
        Ok(EnginePaths {
            models: chosen(self.models.clone(), paths::cache_dir)?,
            onnxruntime: chosen(self.onnxruntime.clone(), || paths::library("onnxruntime"))?,
            espeak: self.espeak.paths()?,
        })
    }
}

impl EspeakArgs {
    fn paths(&self) -> Result<EspeakPaths> {
        Ok(EspeakPaths {
            library: chosen(self.espeak.clone(), || paths::library("espeak-ng"))?,
            data: chosen(self.espeak_data.clone(), || {
                paths::beside_exe("espeak-ng-data")
            })?,
        })
    }
}

impl EspeakPaths {
    fn load(&self) -> Result<Espeak> {
        paths::check_vc_runtime()?;
        Espeak::load(&self.library, &self.data)
    }
}

/// Set up once and kept: ONNX Runtime refuses a second time, even after a failed load.
fn onnxruntime(library: &Path) -> Result<&'static Environment> {
    static ENVIRONMENT: OnceLock<Environment> = OnceLock::new();
    if let Some(environment) = ENVIRONMENT.get() {
        return Ok(environment);
    }
    let environment = ort::init_from(library)
        .with_context(|| format!("could not load ONNX Runtime from {}", library.display()))?
        .with_telemetry(false)
        .build()?;
    Ok(ENVIRONMENT.get_or_init(|| environment))
}

fn exit_once_stdin_closes() {
    // A read error means the other end is gone as well.
    let _ = std::io::copy(&mut std::io::stdin(), &mut std::io::sink());
    log!("stdin closed; exiting");
    std::process::exit(0);
}

pub struct Engine {
    espeak: Espeak,
    kokoro: Kokoro,
}

impl Engine {
    fn load(args: &EngineArgs, paths: &EnginePaths) -> Result<Self> {
        let espeak = paths.espeak.load()?;
        let kokoro = Kokoro::load(
            onnxruntime(&paths.onnxruntime)?,
            &paths.models.join(models::MODEL.name),
            &paths.models.join(models::VOICES.name),
            args.threads,
        )?;
        ensure!(
            kokoro.has_voice(&args.voice),
            "unknown voice {}",
            args.voice
        );
        Ok(Self { espeak, kokoro })
    }

    /// Hands over the audio a piece at a time, so the first plays while the rest is
    /// being made. Stops early once `cancelled` says so.
    pub fn synthesize(
        &mut self,
        request: &server::Request,
        cancelled: &impl Fn() -> bool,
        mut play: impl FnMut(Vec<f32>) -> Result<()>,
    ) -> Result<()> {
        for sentence in sentences(&request.text) {
            if cancelled() {
                return Ok(());
            }
            let phonemes = self.espeak.phonemize(sentence, &request.lang)?;
            for part in self.kokoro.parts(&phonemes) {
                if cancelled() {
                    return Ok(());
                }
                play(
                    self.kokoro
                        .synthesize(&part, &request.voice, request.speed)?,
                )?;
            }
        }
        Ok(())
    }
}

/// Kokoro names each voice after its language, so "ff_siwis" is French.
pub fn voice_lang(voice: &str) -> &'static str {
    match voice.chars().next() {
        Some('b') => "en-gb",
        Some('e') => "es",
        Some('f') => "fr-fr",
        Some('h') => "hi",
        Some('i') => "it",
        Some('j') => "ja",
        Some('p') => "pt-br",
        Some('z') => "cmn",
        _ => "en-us",
    }
}

/// Splits after . ! or ? followed by whitespace, and on newlines, as stackvox does.
pub fn sentences(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut start = 0;
    let mut previous = ' ';
    for (index, symbol) in text.char_indices() {
        let ends_sentence = matches!(previous, '.' | '!' | '?') && symbol.is_whitespace();
        if symbol == '\n' || ends_sentence {
            found.push(&text[start..index]);
            start = index;
        }
        previous = symbol;
    }
    found.push(&text[start..]);
    found
        .into_iter()
        .map(str::trim)
        .filter(|part| !part.is_empty())
        .collect()
}

fn batch(args: &EngineArgs, lines: &PathBuf, out_dir: &PathBuf, speed: f32) -> Result<()> {
    let loading = Instant::now();
    let mut engine = Engine::load(args, &args.paths()?)?;
    println!(
        "{}",
        json!({"load_ms": loading.elapsed().as_secs_f64() * 1000.0})
    );
    std::fs::create_dir_all(out_dir)?;
    let text = std::fs::read_to_string(lines)?;
    for (index, line) in text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .enumerate()
    {
        let started = Instant::now();
        let phonemes = engine.espeak.phonemize(line, voice_lang(&args.voice))?;
        let phonemized = started.elapsed();
        let mut samples = Vec::new();
        for part in engine.kokoro.parts(&phonemes) {
            samples.extend(engine.kokoro.synthesize(&part, &args.voice, speed)?);
        }
        let total = started.elapsed();
        let mut wav = hound::WavWriter::create(
            out_dir.join(format!("{index:02}.wav")),
            hound::WavSpec {
                channels: 1,
                sample_rate: SAMPLE_RATE,
                bits_per_sample: 32,
                sample_format: hound::SampleFormat::Float,
            },
        )?;
        for sample in &samples {
            wav.write_sample(*sample)?;
        }
        wav.finalize()?;
        println!(
            "{}",
            json!({
                "text": line,
                "phonemes": phonemes,
                "phonemize_ms": phonemized.as_secs_f64() * 1000.0,
                "total_ms": total.as_secs_f64() * 1000.0,
                "audio_s": samples.len() as f64 / f64::from(SAMPLE_RATE),
            })
        );
    }
    Ok(())
}

fn inspect(mut espeak: Espeak) -> Result<()> {
    for line in std::io::stdin().lines() {
        let request: Value = serde_json::from_str(&line?)?;
        let text = request["text"].as_str().context("missing text")?;
        let lang = request["lang"].as_str().unwrap_or("en-us");
        let normalized = text::normalize(text, request["markdown"].as_bool().unwrap_or(true));
        let phonemes = sentences(&normalized)
            .into_iter()
            .map(|sentence| espeak.phonemize(sentence, lang))
            .collect::<Result<Vec<_>>>()?;
        println!(
            "{}",
            json!({"normalized": normalized, "phonemes": phonemes})
        );
    }
    Ok(())
}

fn default_pipe() -> String {
    let user = std::env::var("USERNAME")
        .or_else(|_| std::env::var("USER"))
        .unwrap_or_else(|_| "default".to_owned());
    format!("stackvox-engine-{user}")
}

fn main() -> ExitCode {
    let Err(error) = run() else {
        return ExitCode::SUCCESS;
    };
    log!("Error: {error:?}");
    if error.is::<server::PipeInUse>() {
        ExitCode::from(EXIT_PIPE_IN_USE)
    } else {
        ExitCode::FAILURE
    }
}

fn run() -> Result<()> {
    let cli = Cli::parse();
    let pipe = cli.pipe.unwrap_or_else(default_pipe);
    let request = match cli.command {
        Command::Batch {
            engine,
            lines,
            out_dir,
            speed,
        } => {
            let (lines, out_dir) = (std::path::absolute(lines)?, std::path::absolute(out_dir)?);
            return batch(&engine, &lines, &out_dir, speed);
        }
        Command::Serve {
            engine,
            utterance_budget,
            idle_unload,
            exit_with_stdin,
        } => {
            if exit_with_stdin {
                std::thread::spawn(exit_once_stdin_closes);
            }
            let idle_after = (idle_unload > 0).then(|| Duration::from_secs(idle_unload));
            let watchdog = Watchdog::start(utterance_budget.map(Duration::from_secs));
            let paths = engine.paths()?;
            let (models, voice) = (paths.models.clone(), engine.voice.clone());
            return server::serve(&pipe, &models, &voice, watchdog, idle_after, move || {
                Engine::load(&engine, &paths)
            });
        }
        Command::Status => {
            println!("{}", server::send(&pipe, &json!({"command": "status"}))?);
            return Ok(());
        }
        Command::Voices => {
            println!("{}", server::send(&pipe, &json!({"command": "voices"}))?);
            return Ok(());
        }
        Command::Download => json!({"command": "download"}),
        Command::CancelDownload => json!({"command": "cancel-download"}),
        Command::Inspect { espeak } => return inspect(espeak.paths()?.load()?),
        Command::Say {
            text,
            voice,
            normalize,
        } => json!({"text": text, "voice": voice, "normalize": normalize}),
        Command::Cancel => json!({"command": "cancel"}),
        Command::Stop => json!({"command": "stop"}),
    };
    let reply = server::send(&pipe, &request)?;
    println!("{reply}");
    ensure!(reply == "ok", "the daemon refused the request");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sentences_split_on_stops_but_not_decimals() {
        let actual = sentences("Took 1.5s. Done!\nmain.rs changed");
        assert_eq!(actual, ["Took 1.5s.", "Done!", "main.rs changed"]);
    }
}
