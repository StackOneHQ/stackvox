# stackvox-engine

stackvox as one native program, for Windows, macOS and Linux. It doesn't need Python, and it's made for apps that want to start a voice engine and talk to it, like [stack-nudge](https://github.com/StackOneHQ/stack-nudge) on Windows, where the Python daemon can't run.

It sounds the same as the Python package: same model, same espeak-ng, same text rules. It isn't faster at making speech, as nearly all of that time is spent in ONNX Runtime, which both use.

If you want the library, voice mixes, MLX or pronunciation settings, use the [Python package](https://github.com/StackOneHQ/stackvox#readme). None of those are in here yet.

## Getting it

Every [release](https://github.com/StackOneHQ/stackvox/releases) has an archive per platform, with everything except the voice model. Unpack it anywhere and keep the files together.

- `windows-x64`: needs the [Visual C++ runtime](https://aka.ms/vs/17/release/vc_redist.x64.exe), which most machines already have
- `macos-arm64` and `macos-x64`: macOS 13.4 or newer
- `linux-x64` and `linux-arm64`: glibc 2.35 or newer (Ubuntu 22.04, Debian 12) and ALSA (`libasound2`)

The programs aren't signed. If you download one with a browser on macOS, run `xattr -dr com.apple.quarantine <folder>` before you start it.

## Using it

```bash
stackvox-engine serve &           # the daemon
stackvox-engine download          # fetch the model, 354MB, the first time
stackvox-engine status            # "model" goes from downloading to ready
stackvox-engine say "Hello world"
stackvox-engine say --voice bf_emma --normalize "tests failed at src/engine.py:42"
stackvox-engine cancel            # stop talking
stackvox-engine stop
```

The model goes in `~/.cache/stackvox`, or `%LOCALAPPDATA%\stackvox` on Windows. The Python package uses the same folder on macOS and Linux, so if you already have that there's nothing to download. Change it with `STACKVOX_CACHE_DIR` or `serve --models <folder>`.

## Using it from an app

Start `serve` with a pipe for its stdin and add `--exit-with-stdin`. It then exits when your app does, crashes included. Use `--pipe <name>` if you want one of your own rather than the one all apps share.

On Windows it listens on the named pipe `\\.\pipe\<name>`, and elsewhere on the unix socket `engine/<name>.sock` in the cache folder, or wherever you like if the name is a path. Only your user can open either.

Send one line of JSON per connection and you get one line back:

```json
{"text": "The build passed.", "voice": "af_sarah", "speed": 1.0, "normalize": true, "markdown": false}
```

- `ok` means accepted rather than spoken
- `busy` means two are already waiting
- `err: <why>` is everything else, like a voice it doesn't know

Only `text` is needed. Without a `lang` it uses the voice's own language, so `ff_siwis` speaks French. `normalize` turns on the [rules for engineering text](https://github.com/StackOneHQ/stackvox/blob/main/docs/speech-normalization.md), and `"markdown": false` leaves Markdown out of them.

Commands are sent as `{"command": "status"}`: `status`, `voices`, `download`, `cancel-download`, `cancel`, `ping` and `stop`. `status` and `voices` reply with JSON. When `model` is `failed`, `error` says why, and `error_code` is `missing_vc_runtime` if it's the Visual C++ runtime that's missing, or null. If something was accepted and then couldn't be spoken, `failures` in `status` goes up and `last_error` says why. `protocol` goes up if the messages ever change in a way that would break your app.

## Good to know

- After 10 minutes without speech it unloads the model, which takes it from roughly 440MB of memory to about 50MB. The next request loads it again and takes about a second longer. Change it with `--idle-unload <seconds>`, 0 keeps it loaded. On Apple silicon `ps` still shows a few hundred MB afterwards, that's memory macOS can take back when it needs it. Activity Monitor has the real figure
- If the audio device hangs it exits with code 70, so start it again if you see that
- Code 75 means another one is already listening on that pipe or socket. If you've just restarted it, the old one may still be closing, so try again
- Downloads are checked against a SHA-256 before they're used. A cancelled one starts again from zero
- There's no limit on the length of the text. Kokoro takes 510 phonemes at a time, so longer sentences are split at a comma or between words
- espeak-ng marks foreign words in a sentence and the Python package reads those markers out. This doesn't, so a French sentence with an English word in it won't sound exactly the same

## Working on it

You need Rust, and on Linux `libasound2-dev`.

```bash
cd engine
cargo test
cargo build --release
python scripts/package.py aarch64-apple-darwin target/release/stackvox-engine dist
python scripts/smoke.py dist/stackvox-engine-*/ ~/.cache/stackvox --playback
```

`package.py` makes the same archive as a release, and leaves it unpacked so you can run it. `smoke.py` runs that the way an app would.

`src/text.rs` has the same rules as `stackvox/text.py`, so change them together. `compare.py` checks the two agree, with stackvox installed:

```bash
python scripts/compare.py target/release/stackvox-engine
```

## Licence

The engine is Apache-2.0 like the rest of stackvox. The archives also include espeak-ng, which is GPL-3.0-or-later, and its source is on each release page. If you ship an archive with something of your own, read [NOTICE](./NOTICE) first.
