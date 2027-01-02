"""Run a packaged engine the way an app would, and check it speaks.

    python scripts/smoke.py <unpacked archive> <model folder> [--playback]

Has the engine download the model (354MB) into the folder unless it's there already.
Without an output device, as on most CI machines, leave out --playback and it only checks
that speech comes out as a file.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from array import array
from pathlib import Path

SAMPLE_RATE = 24_000
PIPE = "stackvox-smoke-test"
TEXT = "The build passed, and your pull request is ready for review."


class Engine:
    def __init__(self, package: Path, models: Path) -> None:
        self.program = package / ("stackvox-engine" + (".exe" if sys.platform == "win32" else ""))
        self.models = models
        self.process: subprocess.Popen | None = None

    def start(self, *options: str) -> None:
        command = [
            self.program,
            "--pipe",
            PIPE,
            "serve",
            "--models",
            self.models,
            "--exit-with-stdin",
            *options,
        ]
        self.process = subprocess.Popen(command, stdin=subprocess.PIPE)
        self.wait_for(lambda: self.ask("status").returncode == 0, 10, "the daemon to answer")

    def ask(self, *arguments: str) -> subprocess.CompletedProcess:
        command = [self.program, "--pipe", PIPE, *arguments]
        return subprocess.run(command, capture_output=True, text=True, encoding="utf-8", timeout=60)

    def status(self) -> dict:
        return json.loads(self.ask("status").stdout)

    def memory_mb(self) -> int:
        """What Activity Monitor shows on a Mac, and resident memory elsewhere."""
        pid = str(self.process.pid)
        if sys.platform == "darwin":
            summary = self.measure("footprint", pid)
            print(f"resident: {int(self.measure('ps', '-o', 'rss=', '-p', pid)) // 1000}MB")
            size, unit = re.search(r"Footprint: ([\d.]+) (KB|MB|GB)", summary).groups()
            return round(float(size) * {"KB": 0.001, "MB": 1, "GB": 1000}[unit])
        if sys.platform == "win32":
            listed = self.measure("tasklist", "/fi", f"PID eq {pid}", "/fo", "csv", "/nh")
            return int(re.sub(r"\D", "", listed.strip().split('","')[-1])) // 1000
        return int(self.measure("ps", "-o", "rss=", "-p", pid)) // 1000

    def measure(self, *command: str) -> str:
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout

    def wait_for(self, is_done, seconds: float, what: str) -> None:
        deadline = time.monotonic() + seconds
        while not is_done():
            assert self.process.poll() is None, f"exited with {self.process.returncode} before {what}"
            assert time.monotonic() < deadline, f"waited {seconds}s for {what}: {self.ask('status').stdout}"
            time.sleep(0.2)


def check_daemon(engine: Engine, has_playback: bool) -> None:
    engine.start()
    assert len(json.loads(engine.ask("voices").stdout)) > 50
    second = subprocess.run(
        [engine.program, "--pipe", PIPE, "serve", "--models", engine.models],
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert second.returncode == 75, f"a second daemon on the same pipe exited with {second.returncode}"
    if sys.platform != "win32":
        command = [engine.program, "--pipe", "/tmp/" + "long" * 50, "status"]
        too_long = subprocess.run(command, capture_output=True, text=True, timeout=10)
        assert "205 bytes" in too_long.stderr, too_long.stderr

    if engine.status()["model"] == "missing":
        assert "isn't downloaded" in engine.ask("say", TEXT).stdout
    assert engine.ask("download").returncode == 0
    engine.wait_for(lambda: engine.status()["model"] in ("ready", "failed"), 600, "the model")
    status = engine.status()
    assert status["model"] == "ready", status

    # Gone without a chance to tidy up, as in a crash; the next one has to manage.
    engine.process.kill()
    engine.process.wait()
    engine.start()
    engine.wait_for(lambda: engine.status()["model"] == "ready", 60, "the model again")

    if has_playback:
        assert engine.ask("say", TEXT).returncode == 0
        engine.wait_for(lambda: engine.status()["speaking"], 10, "it to start")
        engine.wait_for(lambda: not engine.status()["speaking"], 30, "it to finish")
        status = engine.status()
        assert status["failures"] == 0, status

    engine.process.stdin.close()
    assert engine.process.wait(10) == 0, "it didn't exit along with its parent"


def check_unload(engine: Engine) -> None:
    engine.start("--idle-unload", "3")
    for _ in range(3):
        engine.wait_for(lambda: engine.status()["model"] == "ready", 60, "the model")
        loaded = engine.memory_mb()
        engine.wait_for(lambda: engine.status()["model"] == "idle", 20, "it to unload")
        time.sleep(1)
        unloaded = engine.memory_mb()
        print(f"{loaded}MB loaded, {unloaded}MB unloaded")
        assert unloaded < 150, f"it kept {unloaded}MB of {loaded}MB"
        # The request needs no output device to bring the model back.
        assert engine.ask("say", TEXT).returncode == 0
    engine.process.stdin.close()
    engine.process.wait(10)


def check_speech(engine: Engine, folder: Path) -> None:
    (folder / "lines.txt").write_text(TEXT)
    command = [engine.program, "batch", "--models", engine.models, folder / "lines.txt", folder]
    print(subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8").stdout)
    # Past the header it's 32-bit floats, which Python's wave module can't read.
    _, samples = (folder / "00.wav").read_bytes().split(b"data", 1)
    speech = array("f", samples[4:])
    seconds = len(speech) / SAMPLE_RATE
    loudest = max(map(abs, speech))
    assert 2 < seconds < 8, f"{seconds:.1f}s of speech"
    assert 0.1 < loudest < 1.5, f"the loudest sample is {loudest:.3f}"


def main() -> None:
    # For the phonemes, which a Windows console can't always print.
    sys.stdout.reconfigure(encoding="utf-8")
    package = Path(sys.argv[1]).resolve()
    # Relative, as the engine changes folder when it loads and has to allow for that.
    models = Path(os.path.relpath(sys.argv[2]))
    engine = Engine(package, models)
    with tempfile.TemporaryDirectory() as folder:
        check_daemon(engine, has_playback="--playback" in sys.argv)
        check_unload(engine)
        check_speech(engine, Path(folder))
    print("ok")


if __name__ == "__main__":
    main()
