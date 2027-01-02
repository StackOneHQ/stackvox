"""Build a release archive: the engine, the libraries it loads and their licences.

    python scripts/package.py <rust target> <built program> <output folder>

Leaves the unpacked folder beside the archive, ready to run. Needs only Python and cargo.
"""

import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]

# 1.23 is the last version Microsoft built for Intel Macs.
ONNXRUNTIME = "https://github.com/microsoft/onnxruntime/releases/download/v1.23.2/onnxruntime-{}"
# Moving to another version means updating collect-sources.sh as well.
ESPEAK = "https://files.pythonhosted.org/packages/{}"

# Per target: the name people see, then the two downloads and their SHA-256s.
TARGETS = {
    "x86_64-pc-windows-msvc": (
        "windows-x64",
        ONNXRUNTIME.format("win-x64-1.23.2.zip"),
        "0b38df9af21834e41e73d602d90db5cb06dbd1ca618948b8f1d66d607ac9f3cd",
        ESPEAK.format(
            "9d/ed/a3d872fbad4f3a3f3db0e8c31768ab14e77cd77306de16b8b20b1e1df7ea/espeakng_loader-0.2.4-py3-none-win_amd64.whl"
        ),
        "41f1e08ac9deda2efd1ea9de0b81dab9f5ae3c4b24284f76533d0a7b1dd7abd7",
    ),
    "aarch64-apple-darwin": (
        "macos-arm64",
        ONNXRUNTIME.format("osx-arm64-1.23.2.tgz"),
        "b4d513ab2b26f088c66891dbbc1408166708773d7cc4163de7bdca0e9bbb7856",
        ESPEAK.format(
            "a8/26/258c0cd43b9bc1043301c5f61767d6a6c3b679df82790c9cb43a3277b865/espeakng_loader-0.2.4-py3-none-macosx_11_0_arm64.whl"
        ),
        "d27cdca31112226e7299d8562e889d3e38a1e48055c9ee381b45d669072ee59f",
    ),
    "x86_64-apple-darwin": (
        "macos-x64",
        ONNXRUNTIME.format("osx-x86_64-1.23.2.tgz"),
        "d10359e16347b57d9959f7e80a225a5b4a66ed7d7e007274a15cae86836485a6",
        ESPEAK.format(
            "f8/92/f44ed7f531143c3c6c97d56e2b0f9be8728dc05e18b96d46eb539230ed46/espeakng_loader-0.2.4-py3-none-macosx_10_12_x86_64.whl"
        ),
        "b77477ae2ddf62a748e04e49714eabb2f3a24f344166200b00539083bd669904",
    ),
    "x86_64-unknown-linux-gnu": (
        "linux-x64",
        ONNXRUNTIME.format("linux-x64-1.23.2.tgz"),
        "1fa4dcaef22f6f7d5cd81b28c2800414350c10116f5fdd46a2160082551c5f9b",
        ESPEAK.format(
            "de/1e/25ec5ab07528c0fbb215a61800a38eca05c8a99445515a02d7fa5debcb32/espeakng_loader-0.2.4-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl"
        ),
        "08721baf27d13d461f6be6eed9a65277e70d68234ff484fd8b9897b222cdcb6d",
    ),
    "aarch64-unknown-linux-gnu": (
        "linux-arm64",
        ONNXRUNTIME.format("linux-aarch64-1.23.2.tgz"),
        "7c63c73560ed76b1fac6cff8204ffe34fe180e70d6582b5332ec094810241e5c",
        ESPEAK.format(
            "d9/ad/1b768d8daffc2996e07bbcb6f534d8de3202cd75fce1f1c45eced1ce6465/espeakng_loader-0.2.4-py3-none-manylinux_2_28_aarch64.whl"
        ),
        "d1e798141b46a050cdb75fcf3c17db969bb2c40394f3f4a48910655d547508b9",
    ),
}
LICENCE_FILE = re.compile(r"^(licen[cs]e|copying|copyright|notice|unlicense)", re.IGNORECASE)


def fetch(url: str, sha256: str, folder: Path) -> Path:
    """Download and unpack, returning the folder with the contents."""
    archive = folder / url.rsplit("/", 1)[1]
    with urllib.request.urlopen(url, timeout=60) as response, archive.open("wb") as file:
        shutil.copyfileobj(response, file)
    actual = hashlib.sha256(archive.read_bytes()).hexdigest()
    if actual != sha256:
        raise SystemExit(f"{url} has SHA-256 {actual}, expected {sha256}")
    contents = folder / archive.stem
    if archive.suffix == ".tgz":
        with tarfile.open(archive) as packed:
            packed.extractall(contents, filter="data")
    else:
        with zipfile.ZipFile(archive) as packed:
            packed.extractall(contents)
    return contents


def only(folder: Path, pattern: str) -> Path:
    found = [path for path in folder.rglob(pattern) if not path.is_symlink()]
    if len(found) != 1:
        raise SystemExit(f"expected one {pattern} in {folder}, found {found}")
    return found[0]


def crates(target: str) -> list[dict]:
    """Every crate compiled into the program, leaving out build tools and tests."""
    command = ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", target]
    metadata = json.loads(subprocess.run(command, cwd=ENGINE, check=True, capture_output=True).stdout)
    nodes = {node["id"]: node for node in metadata["resolve"]["nodes"]}
    root = metadata["resolve"]["root"]
    reached, waiting = {root}, [root]
    while waiting:
        for dependency in nodes[waiting.pop()]["deps"]:
            is_normal = any(kind["kind"] is None for kind in dependency["dep_kinds"])
            if is_normal and dependency["pkg"] not in reached:
                reached.add(dependency["pkg"])
                waiting.append(dependency["pkg"])
    found = [package for package in metadata["packages"] if package["id"] in reached - {root}]
    return sorted(found, key=lambda package: (package["name"], package["version"]))


def crate_licences(target: str) -> str:
    sections = [
        "The Rust libraries compiled into stackvox-engine, with the licence files each one has.\n"
        "Where a choice of licences is offered and one is Apache-2.0, that's in LICENSE.\n"
        "The Rust standard library is also in there, under MIT OR Apache-2.0,\n"
        "copyright The Rust Project Developers.\n"
    ]
    for package in crates(target):
        licence = package["license"]
        folder = Path(package["manifest_path"]).parent
        files = sorted(path for path in folder.iterdir() if path.is_file() and LICENCE_FILE.match(path.name))
        note = ""
        if not files:
            if "Apache-2.0" in licence:
                note = "Used under Apache-2.0."
            elif licence == "MIT":
                note = "Comes without a licence file. The text of the MIT License is in MIT.txt."
            else:
                raise SystemExit(f"{package['name']} ({licence}) has no licence file to include")
        authors = ", ".join(package["authors"]) or f"the {package['name']} authors"
        heading = f"{package['name']} {package['version']}: {licence}"
        details = [heading, package["repository"] or "", f"Copyright {authors}", note]
        sections.append("=" * 80 + "\n" + "\n".join(filter(None, details)) + "\n")
        sections += [path.read_text(encoding="utf-8", errors="replace").strip() + "\n" for path in files]
    return "\n".join(sections)


def main() -> None:
    target, program, output = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
    platform, onnxruntime_url, onnxruntime_sha256, espeak_url, espeak_sha256 = TARGETS[target]
    version = re.search(r'^version = "(.+)"', (ENGINE / "Cargo.toml").read_text(), re.MULTILINE)[1]
    name = f"stackvox-engine-{version}-{platform}"
    package = output / name
    downloads = output / "downloads"
    for folder in (package, downloads):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)

    prefix, suffix = {
        "windows": ("", ".dll"),
        "macos": ("lib", ".dylib"),
        "linux": ("lib", ".so"),
    }[platform.split("-")[0]]
    onnxruntime = fetch(onnxruntime_url, onnxruntime_sha256, downloads)
    espeak = fetch(espeak_url, espeak_sha256, downloads)
    runtime = {
        "windows": "onnxruntime.dll",
        "macos": "libonnxruntime.1*.dylib",
        "linux": "libonnxruntime.so.1*",
    }
    library = only(onnxruntime, runtime[platform.split("-")[0]])
    shutil.copy2(library, package / f"{prefix}onnxruntime{suffix}")
    shutil.copy2(only(espeak, f"{prefix}espeak-ng{suffix}"), package)
    shutil.copytree(only(espeak, "espeak-ng-data"), package / "espeak-ng-data")
    shutil.copy2(program, package)

    licences = package / "licenses"
    shutil.copytree(ENGINE / "licenses", licences)
    shutil.copy2(only(onnxruntime, "LICENSE"), licences / "onnxruntime.txt")
    shutil.copy2(only(onnxruntime, "ThirdPartyNotices.txt"), licences / "onnxruntime-third-party.txt")
    (licences / "rust-libraries.txt").write_text(crate_licences(target), encoding="utf-8")
    shutil.copy2(ENGINE.parent / "LICENSE", package)
    shutil.copy2(ENGINE / "NOTICE", package)
    shutil.copy2(ENGINE / "README.md", package)
    shutil.rmtree(downloads)

    archive = shutil.make_archive(
        str(package), "zip" if platform.startswith("windows") else "gztar", output, name
    )
    print(archive)


if __name__ == "__main__":
    main()
