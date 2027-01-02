//! Converts speech to the output device's sample rate.

use std::f64::consts::PI;

/// Samples either side of each point, at the lower of the two rates.
const REACH: f64 = 16.0;

/// Windowed sinc interpolation. Each call stands alone, which is fine for speech that
/// starts and ends quiet.
pub fn resample(samples: Vec<f32>, from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return samples;
    }
    let step = f64::from(from) / f64::from(to);
    // Going down, anything the lower rate can't hold has to be filtered out.
    let cutoff = (1.0 / step).min(1.0);
    let reach = REACH / cutoff;
    let length = (samples.len() as f64 / step).ceil() as usize;
    (0..length)
        .map(|index| {
            let centre = index as f64 * step;
            let first = (centre - reach).ceil().max(0.0) as usize;
            let last = ((centre + reach).floor() as usize).min(samples.len() - 1);
            let sum: f64 = samples[first..=last]
                .iter()
                .zip(first..)
                .map(|(sample, position)| {
                    let distance = position as f64 - centre;
                    f64::from(*sample) * sinc(distance * cutoff) * hann(distance / reach)
                })
                .sum();
            (sum * cutoff) as f32
        })
        .collect()
}

fn sinc(position: f64) -> f64 {
    if position == 0.0 {
        1.0
    } else {
        (PI * position).sin() / (PI * position)
    }
}

/// From 1 in the middle to 0 at -1 and 1.
fn hann(position: f64) -> f64 {
    0.5 + 0.5 * (PI * position).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(frequency: f64, rate: u32, length: usize) -> Vec<f32> {
        (0..length)
            .map(|index| (2.0 * PI * frequency * index as f64 / f64::from(rate)).sin() as f32)
            .collect()
    }

    fn loudest(samples: &[f32]) -> f32 {
        samples
            .iter()
            .fold(0.0, |peak, sample| peak.max(sample.abs()))
    }

    #[test]
    fn a_tone_comes_out_the_same_at_any_rate() {
        for rate in [16_000, 44_100, 48_000, 96_000] {
            let actual = resample(tone(1000.0, 24_000, 2400), 24_000, rate);
            let expected = tone(1000.0, rate, rate as usize / 10);
            assert_eq!(actual.len(), expected.len());
            // The ends lack neighbours to interpolate from.
            let edge = expected.len() / 50;
            for index in edge..expected.len() - edge {
                let error = (actual[index] - expected[index]).abs();
                assert!(error < 0.01, "off by {error} at {index} of {rate}Hz");
            }
        }
    }

    #[test]
    fn what_a_lower_rate_cannot_hold_is_removed() {
        let actual = resample(tone(11_000.0, 24_000, 2400), 24_000, 16_000);
        assert!(loudest(&actual[100..1500]) < 0.01);
    }

    #[test]
    fn nothing_stays_nothing() {
        assert!(resample(Vec::new(), 24_000, 48_000).is_empty());
    }
}
