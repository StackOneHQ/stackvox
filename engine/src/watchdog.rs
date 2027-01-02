//! Ends the process when one utterance takes far too long.
//!
//! Audio drivers have been seen to hang inside native calls, which nothing in this
//! process can interrupt. Exiting closes the pipe, so whoever starts the daemon on
//! demand gets a fresh one instead of `busy` forever.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// The Python daemon's figures: an allowance for synthesis and the device, plus the text
/// read slower than any voice reads it.
const GRACE: Duration = Duration::from_secs(60);
const SECONDS_PER_CHAR: f64 = 0.5;
const POLL: Duration = Duration::from_secs(1);
/// sysexits' EX_SOFTWARE, as the Python daemon uses.
const EXIT_WEDGED: i32 = 70;

#[derive(Clone)]
pub struct Watchdog {
    deadline: Arc<Mutex<Option<Instant>>>,
    fixed_budget: Option<Duration>,
}

impl Watchdog {
    /// `fixed_budget` replaces the calculated one, to see the watchdog work without a hang.
    pub fn start(fixed_budget: Option<Duration>) -> Self {
        let watchdog = Self {
            deadline: Arc::default(),
            fixed_budget,
        };
        let watched = watchdog.clone();
        std::thread::spawn(move || {
            loop {
                std::thread::sleep(POLL);
                if watched.is_overdue(Instant::now()) {
                    log!("playback is past its deadline; exiting so a fresh daemon can start");
                    std::process::exit(EXIT_WEDGED);
                }
            }
        });
        watchdog
    }

    pub fn arm(&self, text: &str) {
        let budget = self.fixed_budget.unwrap_or_else(|| budget(text));
        *self.deadline.lock().expect("deadline lock") = Some(Instant::now() + budget);
    }

    pub fn disarm(&self) {
        *self.deadline.lock().expect("deadline lock") = None;
    }

    fn is_overdue(&self, now: Instant) -> bool {
        self.deadline
            .lock()
            .expect("deadline lock")
            .is_some_and(|deadline| now > deadline)
    }
}

fn budget(text: &str) -> Duration {
    GRACE + Duration::from_secs_f64(text.chars().count() as f64 * SECONDS_PER_CHAR)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn idle() -> Watchdog {
        Watchdog {
            deadline: Arc::default(),
            fixed_budget: None,
        }
    }

    #[test]
    fn overdue_only_past_the_budget() {
        let subject = idle();
        subject.arm("ten chars.");
        let now = Instant::now();
        assert!(!subject.is_overdue(now + Duration::from_secs(64)));
        assert!(subject.is_overdue(now + Duration::from_secs(66)));
    }

    #[test]
    fn never_overdue_while_idle() {
        let subject = idle();
        let later = Instant::now() + Duration::from_secs(9999);
        assert!(!subject.is_overdue(later));
        subject.arm("text");
        subject.disarm();
        assert!(!subject.is_overdue(later));
    }
}
