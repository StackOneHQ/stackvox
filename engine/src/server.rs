//! The daemon and its client: one line of JSON per connection, one line back.
//! A named pipe on Windows, a socket elsewhere.
//!
//! Replies are `ok`, `busy` or `err: <why>`, except `status`, which is a JSON object.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, RecvTimeoutError, Sender, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[cfg(unix)]
use anyhow::ensure;
use anyhow::{Context, Result, anyhow};
use interprocess::local_socket::{Listener, ListenerOptions, Name, Stream, prelude::*};
use serde_json::{Value, json};

use crate::kokoro;
use crate::models::{self, Download};
#[cfg(unix)]
use crate::paths;
use crate::paths::MissingVcRuntime;
use crate::watchdog::Watchdog;
use crate::{Engine, text, voice_lang};

/// Requests that may wait behind the one being spoken.
const MAX_QUEUE: usize = 2;
/// Goes up when a client written for the old messages would misread the new ones.
const PROTOCOL: u32 = 1;
/// How long `stop` waits for its client to read the reply.
const STOP_GRACE: Duration = Duration::from_secs(1);

const NOTHING_TO_SAY: &str = "nothing in the text can be spoken";

enum Work {
    Load,
    Speak(Request),
}

enum Model {
    Missing,
    Downloading(Arc<Download>),
    Loading,
    Ready,
    /// Unloaded after a quiet spell; the next request brings it back.
    Idle,
    Failed {
        why: String,
        /// For the failures an app can help with.
        code: Option<&'static str>,
    },
}

impl Model {
    fn is_under_way(&self) -> bool {
        matches!(
            self,
            Self::Downloading(_) | Self::Loading | Self::Ready | Self::Idle
        )
    }
}

struct State {
    model: Model,
    waiting: usize,
    speaking: bool,
    /// Requests accepted and then not spoken, so a client can tell one was lost.
    failures: u64,
    last_error: Option<String>,
}

struct Daemon {
    models: PathBuf,
    default_voice: String,
    state: Mutex<State>,
    /// Counts cancellations, so a request accepted before one can tell it is stale.
    generation: Arc<AtomicU64>,
    work: Mutex<Sender<Work>>,
}

pub struct Request {
    pub text: String,
    pub voice: String,
    pub lang: String,
    pub speed: f32,
    /// Stale once `cancel` has moved the daemon's count past it.
    generation: u64,
    accepted: Instant,
}

#[cfg(windows)]
fn pipe_name(name: &str) -> Result<Name<'static>> {
    use interprocess::local_socket::GenericNamespaced;
    Ok(name.to_owned().to_ns_name::<GenericNamespaced>()?)
}

/// A name with a slash in it is a path; any other goes in the cache folder.
#[cfg(unix)]
fn socket_path(name: &str) -> Result<PathBuf> {
    let path = if name.contains('/') {
        name.into()
    } else {
        paths::cache_dir()?
            .join("engine")
            .join(format!("{name}.sock"))
    };
    // The system's limit is about 100 bytes, and its own error doesn't name the path.
    std::os::unix::net::SocketAddr::from_pathname(&path).with_context(|| {
        format!(
            "the socket's path is too long, at {} bytes: {}",
            path.as_os_str().len(),
            path.display()
        )
    })?;
    Ok(path)
}

#[cfg(unix)]
fn pipe_name(name: &str) -> Result<Name<'static>> {
    use interprocess::local_socket::GenericFilePath;
    Ok(socket_path(name)?.to_fs_name::<GenericFilePath>()?)
}

#[cfg(windows)]
fn listen(name: &str) -> Result<Listener> {
    use interprocess::os::windows::local_socket::ListenerOptionsExt;
    use interprocess::os::windows::security_descriptor::SecurityDescriptor;
    // Full access for the owner only; the default lets every local user read.
    let owner_only = widestring::u16cstr!("D:P(A;;GA;;;OW)");
    ListenerOptions::new()
        .name(pipe_name(name)?)
        .security_descriptor(SecurityDescriptor::deserialize(owner_only)?)
        .create_sync()
        .map_err(|error| match error.kind() {
            // How Windows refuses to create a pipe that exists.
            std::io::ErrorKind::PermissionDenied => PipeInUse(name.to_owned()).into(),
            _ => anyhow!(error).context(format!("could not listen on {name}")),
        })
}

#[cfg(unix)]
fn listen(name: &str) -> Result<Listener> {
    use std::fs::{self, File, Permissions, TryLockError};
    use std::os::unix::fs::{DirBuilderExt, FileTypeExt, PermissionsExt};

    let path = socket_path(name)?;
    let failed = || format!("could not listen on {}", path.display());
    if let Some(dir) = path.parent() {
        fs::DirBuilder::new()
            .recursive(true)
            .mode(0o700)
            .create(dir)
            .with_context(failed)?;
    }
    // A daemon that was killed leaves its socket behind. The lock goes with the process,
    // so holding it means a socket that's there is nobody's.
    let mut lock_path = path.clone().into_os_string();
    lock_path.push(".lock");
    let lock = File::create(lock_path).with_context(failed)?;
    match lock.try_lock() {
        Ok(()) => {}
        Err(TryLockError::WouldBlock) => {
            return Err(PipeInUse(path.display().to_string()).into());
        }
        Err(TryLockError::Error(error)) => return Err(error).with_context(failed),
    }
    if let Ok(found) = fs::symlink_metadata(&path) {
        ensure!(
            found.file_type().is_socket(),
            "{} exists and isn't a socket",
            path.display()
        );
        fs::remove_file(&path).with_context(failed)?;
    }
    let listener = ListenerOptions::new()
        .name(pipe_name(name)?)
        .create_sync()
        .with_context(failed)?;
    fs::set_permissions(&path, Permissions::from_mode(0o600)).with_context(failed)?;
    std::mem::forget(lock);
    Ok(listener)
}

pub fn send(name: &str, request: &Value) -> Result<String> {
    let mut connection = Stream::connect(pipe_name(name)?).context("daemon not running")?;
    connection.write_all(format!("{request}\n").as_bytes())?;
    let mut reply = String::new();
    BufReader::new(connection).read_line(&mut reply)?;
    Ok(reply.trim().to_owned())
}

/// Claims the pipe before loading, so a second copy exits without loading its own model.
pub fn serve(
    name: &str,
    models: &Path,
    default_voice: &str,
    watchdog: Watchdog,
    idle_after: Option<Duration>,
    load: impl Fn() -> Result<Engine> + Send + 'static,
) -> Result<()> {
    let listener = listen(name)?;
    let (work, todo) = channel();
    let daemon = Arc::new(Daemon {
        models: models.to_owned(),
        default_voice: default_voice.to_owned(),
        state: Mutex::new(State {
            model: Model::Missing,
            waiting: 0,
            speaking: false,
            failures: 0,
            last_error: None,
        }),
        generation: Arc::new(AtomicU64::new(0)),
        work: Mutex::new(work),
    });
    if models::are_present(models) {
        daemon.load();
    }
    let worker = Arc::clone(&daemon);
    std::thread::spawn(move || worker.run(&todo, load, &watchdog, idle_after));

    log!("listening on {name}");
    for connection in listener.incoming() {
        let Ok(connection) = connection else { continue };
        let daemon = Arc::clone(&daemon);
        // A thread each, so a client that connects and says nothing holds up nobody.
        std::thread::spawn(move || daemon.handle(connection));
    }
    Ok(())
}

impl Daemon {
    fn handle(self: &Arc<Self>, connection: Stream) {
        let mut connection = BufReader::new(connection);
        let mut line = String::new();
        if connection.read_line(&mut line).is_err() {
            return;
        }
        let message = serde_json::from_str::<Value>(line.trim()).unwrap_or_default();
        let reply = self.answer(&message);
        // A client that hangs up before the reply is its own problem.
        let _ = writeln!(connection.get_mut(), "{reply}");
        if message["command"] == "stop" {
            std::thread::spawn(|| {
                std::thread::sleep(STOP_GRACE);
                std::process::exit(0);
            });
            let _ = connection.get_mut().flush();
            std::process::exit(0);
        }
    }

    fn answer(self: &Arc<Self>, message: &Value) -> String {
        if !message.is_object() {
            return "err: not a JSON object".to_owned();
        }
        match message["command"].as_str() {
            Some("ping" | "stop") => "ok".to_owned(),
            Some("status") => self.status().to_string(),
            Some("voices") => voices().to_string(),
            Some("download") => self.download(),
            Some("cancel-download") => self.cancel_download(),
            Some("cancel") => {
                self.generation.fetch_add(1, Ordering::SeqCst);
                "ok".to_owned()
            }
            Some(_) => "err: unknown command".to_owned(),
            None => self.accept(message),
        }
    }

    fn accept(&self, message: &Value) -> String {
        let Some(text) = message["text"].as_str().filter(|text| !text.is_empty()) else {
            return "err: missing text".to_owned();
        };
        let voice = message["voice"].as_str().unwrap_or(&self.default_voice);
        if !kokoro::voice_names().any(|known| known == voice) {
            return format!("err: unknown voice {voice}");
        }
        let speed = message["speed"].as_f64().unwrap_or(1.0) as f32;
        if !kokoro::SPEEDS.contains(&speed) {
            return format!("err: speed {speed} is out of range");
        }
        let text = if message["normalize"] == true {
            text::normalize(text, message["markdown"] != false)
        } else {
            text.to_owned()
        };
        let request = Request {
            text,
            voice: voice.to_owned(),
            lang: message["lang"]
                .as_str()
                .unwrap_or_else(|| voice_lang(voice))
                .to_owned(),
            speed,
            generation: self.generation.load(Ordering::SeqCst),
            accepted: Instant::now(),
        };
        let mut state = self.state.lock().expect("state lock");
        match &state.model {
            Model::Loading | Model::Ready | Model::Idle => {}
            Model::Missing => return "err: the voice model isn't downloaded".to_owned(),
            Model::Downloading(_) => return "err: the voice model is downloading".to_owned(),
            Model::Failed { why, .. } => return format!("err: {why}"),
        }
        if state.waiting >= MAX_QUEUE {
            return "busy".to_owned();
        }
        if matches!(state.model, Model::Idle) {
            state.model = Model::Loading;
            self.send(Work::Load);
        }
        state.waiting += 1;
        self.send(Work::Speak(request));
        "ok".to_owned()
    }

    fn status(&self) -> Value {
        let state = self.state.lock().expect("state lock");
        let mut status = json!({
            "version": env!("CARGO_PKG_VERSION"),
            "protocol": PROTOCOL,
            "failures": state.failures,
            "last_error": state.last_error,
            "speaking": state.speaking,
            "waiting": state.waiting,
            "model": match &state.model {
                Model::Missing => "missing",
                Model::Downloading(_) => "downloading",
                Model::Loading => "loading",
                Model::Ready => "ready",
                Model::Idle => "idle",
                Model::Failed { .. } => "failed",
            },
        });
        match &state.model {
            Model::Downloading(download) => {
                status["received_bytes"] = download.received_bytes().into();
                status["total_bytes"] = download.total_bytes().into();
            }
            Model::Failed { why, code } => {
                status["error"] = why.as_str().into();
                status["error_code"] = (*code).into();
            }
            _ => {}
        }
        status
    }

    /// Fetches whatever is missing or damaged, then loads. Also the way to retry after
    /// a failure.
    fn download(self: &Arc<Self>) -> String {
        if self.state.lock().expect("state lock").model.is_under_way() {
            return "ok".to_owned();
        }
        let needed = Download::needed(&self.models);
        let mut state = self.state.lock().expect("state lock");
        // Checking the files takes a moment, in which another client may have asked too.
        if state.model.is_under_way() {
            return "ok".to_owned();
        }
        let Some(download) = needed else {
            state.model = Model::Loading;
            self.send(Work::Load);
            return "ok".to_owned();
        };
        let download = Arc::new(download);
        state.model = Model::Downloading(Arc::clone(&download));
        let daemon = Arc::clone(self);
        std::thread::spawn(move || match download.run() {
            Ok(()) => daemon.load(),
            Err(_) if download.is_cancelled() => daemon.set_model(Model::Missing),
            Err(error) => daemon.fail(&error),
        });
        "ok".to_owned()
    }

    /// The state changes once the download has actually let go of its files.
    fn cancel_download(&self) -> String {
        match &self.state.lock().expect("state lock").model {
            Model::Downloading(download) => {
                download.cancel();
                "ok".to_owned()
            }
            _ => "err: nothing is downloading".to_owned(),
        }
    }

    fn load(&self) {
        self.set_model(Model::Loading);
        self.send(Work::Load);
    }

    fn speak(&self, engine: &mut Engine, request: &Request, watchdog: &Watchdog) -> Result<()> {
        let (current, accepted) = (Arc::clone(&self.generation), request.generation);
        let cancelled = move || current.load(Ordering::SeqCst) != accepted;
        watchdog.arm(&request.text);
        let mut spoken = speak(engine, request, &cancelled);
        if spoken.as_ref().is_err_and(|error| error.is::<Stalled>()) {
            log!("the output device stopped taking audio; replaying");
            watchdog.arm(&request.text);
            spoken = speak(engine, request, &cancelled);
        }
        watchdog.disarm();
        spoken
    }

    /// False if a request got in just as the time ran out.
    fn go_idle(&self) -> bool {
        let mut state = self.state.lock().expect("state lock");
        let is_quiet = state.waiting == 0;
        if is_quiet {
            state.model = Model::Idle;
        }
        is_quiet
    }

    fn fail(&self, error: &anyhow::Error) {
        let why = format!("{error:#}").replace('\n', " ");
        log!("{why}");
        let code = error
            .is::<MissingVcRuntime>()
            .then_some(MissingVcRuntime::CODE);
        self.set_model(Model::Failed { why, code });
    }

    fn set_model(&self, model: Model) {
        self.state.lock().expect("state lock").model = model;
    }

    fn send(&self, work: Work) {
        self.work
            .lock()
            .expect("work lock")
            .send(work)
            .expect("the worker outlives the daemon");
    }

    fn run(
        &self,
        todo: &Receiver<Work>,
        load: impl Fn() -> Result<Engine>,
        watchdog: &Watchdog,
        idle_after: Option<Duration>,
    ) {
        let mut engine = None;
        loop {
            let next = match idle_after.filter(|_| engine.is_some()) {
                Some(quiet) => todo.recv_timeout(quiet),
                None => todo.recv().map_err(RecvTimeoutError::from),
            };
            let work = match next {
                Ok(work) => work,
                Err(RecvTimeoutError::Timeout) => {
                    if self.go_idle() {
                        engine = None;
                        give_back_memory();
                    }
                    continue;
                }
                Err(RecvTimeoutError::Disconnected) => return,
            };
            let request = match work {
                Work::Load => {
                    match load() {
                        Ok(loaded) => {
                            engine = Some(loaded);
                            self.set_model(Model::Ready);
                        }
                        Err(error) => self.fail(&error),
                    }
                    continue;
                }
                Work::Speak(request) => request,
            };
            {
                let mut state = self.state.lock().expect("state lock");
                state.waiting -= 1;
                state.speaking = true;
            }
            let spoken = match &mut engine {
                Some(engine) => self.speak(engine, &request, watchdog),
                None => Err(anyhow!("the voice model failed to load")),
            };
            let mut state = self.state.lock().expect("state lock");
            state.speaking = false;
            if let Err(error) = spoken {
                let why = format!("{error:#}");
                log!("not spoken: {why}");
                state.failures += 1;
                state.last_error = Some(why);
            }
        }
    }
}

/// Allocators keep hold of what's been freed in case it's wanted again, which here is most
/// of the model. Windows gives it back unasked.
fn give_back_memory() {
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: as in malloc/malloc.h, where null is every zone and 0 is all there is.
        unsafe { malloc_zone_pressure_relief(std::ptr::null_mut(), 0) };
    }
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> std::ffi::c_int;
        }
        // SAFETY: as in malloc.h; 0 keeps nothing back.
        unsafe { malloc_trim(0) };
    }
}

/// Every voice, and the language its requests get if they don't name one.
fn voices() -> Value {
    kokoro::voice_names()
        .map(|name| json!({"name": name, "lang": voice_lang(name)}))
        .collect()
}

#[derive(Debug)]
pub struct PipeInUse(String);

impl std::fmt::Display for PipeInUse {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "another daemon is listening on {}", self.0)
    }
}

impl std::error::Error for PipeInUse {}

/// The output device took no audio for too long. Worth one replay, on whatever the
/// default device is by then.
#[derive(Debug)]
pub struct Stalled;

impl std::fmt::Display for Stalled {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("the output device stopped taking audio")
    }
}

impl std::error::Error for Stalled {}

fn speak(
    engine: &mut Engine,
    request: &Request,
    cancelled: &(impl Fn() -> bool + Clone + Send + 'static),
) -> Result<()> {
    let mut player = None;
    engine.synthesize(request, cancelled, |samples| {
        if player.is_none() {
            player = Some(crate::audio::Player::open(cancelled.clone())?);
            log!(
                "spoke {} chars: first audio after {:.0}ms",
                request.text.chars().count(),
                request.accepted.elapsed().as_secs_f64() * 1000.0
            );
        }
        if let Some(player) = &player {
            player.push(samples);
        }
        Ok(())
    })?;
    if cancelled() {
        return Ok(());
    }
    player.context(NOTHING_TO_SAY)?.finish(cancelled)
}
