//! Playback through the system default output device.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{BufferSize, StreamConfig};

use crate::kokoro::SAMPLE_RATE;
use crate::resample::resample;
use crate::server::Stalled;

const POLL: Duration = Duration::from_millis(5);
/// How long the device may take no audio before playback gives up on it.
const STALL: Duration = Duration::from_secs(5);
/// The callback empties our buffer before the device has played what it took.
const DEVICE_TAIL: Duration = Duration::from_millis(150);

pub struct Player {
    sample_rate: u32,
    pending: Arc<Mutex<VecDeque<f32>>>,
    _stream: cpal::Stream,
}

impl Player {
    /// Opens the current default device, so each utterance follows a device change.
    /// Once `cancelled` says so it plays silence, whatever is still being synthesized.
    pub fn open(cancelled: impl Fn() -> bool + Send + 'static) -> Result<Self> {
        let device = cpal::default_host()
            .default_output_device()
            .context("no audio output device")?;
        let config = device.default_output_config()?;
        let channels = config.channels();
        // Windows converts for us in shared mode. On macOS asking for our own rate would
        // change the device's, and so everything else that's playing.
        let sample_rate = if cfg!(windows) {
            SAMPLE_RATE
        } else {
            config.sample_rate()
        };
        let pending = Arc::new(Mutex::new(VecDeque::<f32>::new()));
        let source = Arc::clone(&pending);
        let mut has_failed = false;
        let stream = device.build_output_stream::<f32, _, _>(
            StreamConfig {
                channels,
                sample_rate,
                buffer_size: BufferSize::Default,
            },
            move |output, _| {
                let mut samples = source.lock().expect("audio buffer lock");
                if cancelled() {
                    samples.clear();
                }
                for frame in output.chunks_mut(usize::from(channels)) {
                    frame.fill(samples.pop_front().unwrap_or(0.0));
                }
            },
            // Only the first: ALSA can repeat one hundreds of times and then play anyway.
            move |error| {
                if !std::mem::replace(&mut has_failed, true) {
                    log!("audio stream error: {error}");
                }
            },
            None,
        )?;
        stream.play()?;
        Ok(Self {
            sample_rate,
            pending,
            _stream: stream,
        })
    }

    pub fn push(&self, samples: Vec<f32>) {
        // Before taking the lock, as the audio callback waits on it.
        let samples = resample(samples, SAMPLE_RATE, self.sample_rate);
        self.pending
            .lock()
            .expect("audio buffer lock")
            .extend(samples);
    }

    /// Waits for everything pushed to play; returns early once `cancelled` says so.
    pub fn finish(&self, cancelled: impl Fn() -> bool) -> Result<()> {
        let mut left = usize::MAX;
        let mut last_progress = Instant::now();
        while left > 0 {
            if cancelled() {
                return Ok(());
            }
            let now_left = self.pending.lock().expect("audio buffer lock").len();
            if now_left < left {
                left = now_left;
                last_progress = Instant::now();
            } else if last_progress.elapsed() > STALL {
                return Err(Stalled.into());
            }
            std::thread::sleep(POLL);
        }
        std::thread::sleep(DEVICE_TAIL);
        Ok(())
    }
}
