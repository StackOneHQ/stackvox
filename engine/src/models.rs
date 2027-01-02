//! The model files: whether they're here, and fetching them if not.

use std::fs::{self, File};
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::Duration;

use anyhow::{Context, Result, bail, ensure};
use sha2::{Digest, Sha256};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(15);
/// How long the connection may go quiet, however long the whole download takes.
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const CHUNK_BYTES: usize = 64 * 1024;

pub struct ModelFile {
    pub name: &'static str,
    url: &'static str,
    bytes: u64,
    sha256: &'static str,
}

pub const MODEL: ModelFile = ModelFile {
    name: "kokoro-v1.0.onnx",
    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/kokoro-v1.0.onnx",
    bytes: 325_532_387,
    sha256: "7d5df8ecf7d4b1878015a32686053fd0eebe2bc377234608764cc0ef3636a6c5",
};
pub const VOICES: ModelFile = ModelFile {
    name: "voices-v1.0.bin",
    url: "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/voices-v1.0.bin",
    bytes: 28_214_398,
    sha256: "bca610b8308e8d99f32e6fe4197e7ec01679264efed0cac9140fe9c29f1fbf7d",
};

impl ModelFile {
    /// By size, which catches a download cut short without hashing 325MB at every start.
    fn is_present(&self, dir: &Path) -> bool {
        fs::metadata(dir.join(self.name)).is_ok_and(|found| found.len() == self.bytes)
    }

    fn is_intact(&self, dir: &Path) -> bool {
        let mut hash = Sha256::new();
        self.is_present(dir)
            && File::open(dir.join(self.name))
                .and_then(|mut file| io::copy(&mut file, &mut HashWriter(&mut hash)))
                .is_ok()
            && hex(hash) == self.sha256
    }
}

struct HashWriter<'hash>(&'hash mut Sha256);

impl Write for HashWriter<'_> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.update(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn hex(hash: Sha256) -> String {
    hash.finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

pub fn are_present(dir: &Path) -> bool {
    [&MODEL, &VOICES].iter().all(|file| file.is_present(dir))
}

pub struct Download {
    dir: PathBuf,
    files: Vec<&'static ModelFile>,
    received: AtomicU64,
    cancelled: AtomicBool,
}

impl Download {
    /// Everything missing or damaged, or `None` if the files are all good. Hashes what's
    /// there, so it can take a second.
    pub fn needed(dir: &Path) -> Option<Self> {
        let files: Vec<_> = [&MODEL, &VOICES]
            .into_iter()
            .filter(|file| !file.is_intact(dir))
            .collect();
        (!files.is_empty()).then(|| Self {
            dir: dir.to_owned(),
            files,
            received: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
        })
    }

    pub fn total_bytes(&self) -> u64 {
        self.files.iter().map(|file| file.bytes).sum()
    }

    pub fn received_bytes(&self) -> u64 {
        self.received.load(Ordering::Relaxed)
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::SeqCst)
    }

    /// Fetches each file under a temporary name, and only renames one that checks out.
    pub fn run(&self) -> Result<()> {
        fs::create_dir_all(&self.dir)
            .with_context(|| format!("could not create {}", self.dir.display()))?;
        for file in &self.files {
            let partial = self.dir.join(format!("{}.part", file.name));
            let fetched = self.fetch(file, &partial).and_then(|()| {
                fs::rename(&partial, self.dir.join(file.name))
                    .with_context(|| format!("could not save {}", file.name))
            });
            if let Err(error) = fetched {
                // It may never have been created; the failure itself is what matters.
                let _ = fs::remove_file(&partial);
                return Err(error);
            }
        }
        Ok(())
    }

    fn fetch(&self, file: &ModelFile, partial: &Path) -> Result<()> {
        let mut response = agent()
            .get(file.url)
            .call()
            .with_context(|| format!("could not download {}", file.name))?;
        let mut body = response.body_mut().as_reader();
        let mut output = File::create(partial)
            .with_context(|| format!("could not write {}", partial.display()))?;
        let mut hash = Sha256::new();
        let mut buffer = vec![0; CHUNK_BYTES];
        let mut received = 0;
        loop {
            ensure!(!self.is_cancelled(), "download cancelled");
            let count = body
                .read(&mut buffer)
                .with_context(|| format!("the download of {} was interrupted", file.name))?;
            if count == 0 {
                break;
            }
            output
                .write_all(&buffer[..count])
                .with_context(|| format!("could not write {}", partial.display()))?;
            hash.update(&buffer[..count]);
            received += count as u64;
            self.received.fetch_add(count as u64, Ordering::Relaxed);
        }
        output.sync_all()?;
        if received != file.bytes {
            bail!("{} is {received} bytes, expected {}", file.name, file.bytes);
        }
        ensure!(
            hex(hash) == file.sha256,
            "{} doesn't match its checksum",
            file.name
        );
        Ok(())
    }
}

fn agent() -> ureq::Agent {
    let config = ureq::Agent::config_builder()
        .timeout_connect(Some(CONNECT_TIMEOUT))
        .timeout_per_read(Some(READ_TIMEOUT));
    // Windows' own TLS and certificates, so a company proxy's certificate is trusted.
    #[cfg(windows)]
    let config = config.tls_config(
        ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::NativeTls)
            .root_certs(ureq::tls::RootCerts::PlatformVerifier)
            .build(),
    );
    config.build().into()
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader};
    use std::net::TcpListener;

    use super::*;

    const HELLO_SHA256: &str = "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824";

    /// Serves one response claiming `length` bytes, and returns a file pointing at it.
    fn served(
        name: &'static str,
        body: &'static str,
        length: usize,
        bytes: u64,
    ) -> &'static ModelFile {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/file", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            let (mut connection, _) = listener.accept().unwrap();
            let request = BufReader::new(connection.try_clone().unwrap());
            for line in request.lines() {
                if line.unwrap().is_empty() {
                    break;
                }
            }
            write!(
                connection,
                "HTTP/1.1 200 OK\r\nContent-Length: {length}\r\nConnection: close\r\n\r\n{body}"
            )
            .unwrap();
        });
        Box::leak(Box::new(ModelFile {
            name,
            url: url.leak(),
            bytes,
            sha256: HELLO_SHA256,
        }))
    }

    fn download(test: &str, file: &'static ModelFile) -> Download {
        let dir = std::env::temp_dir().join(format!("stackvox-{test}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        Download {
            dir,
            files: vec![file],
            received: AtomicU64::new(0),
            cancelled: AtomicBool::new(false),
        }
    }

    fn files_left(download: &Download) -> usize {
        let count = fs::read_dir(&download.dir).unwrap().count();
        fs::remove_dir_all(&download.dir).unwrap();
        count
    }

    #[test]
    fn a_good_file_is_kept_under_its_own_name() {
        let subject = download("good", served("good.bin", "hello", 5, 5));
        subject.run().unwrap();
        assert_eq!(fs::read(subject.dir.join("good.bin")).unwrap(), b"hello");
        assert_eq!(subject.received_bytes(), subject.total_bytes());
        assert!(subject.files[0].is_intact(&subject.dir));
        assert_eq!(files_left(&subject), 1);
    }

    #[test]
    fn a_damaged_file_of_the_right_size_is_present_but_not_intact() {
        let subject = download("damaged", served("damaged.bin", "hello", 5, 5));
        fs::create_dir_all(&subject.dir).unwrap();
        fs::write(subject.dir.join("damaged.bin"), "jello").unwrap();
        assert!(subject.files[0].is_present(&subject.dir));
        assert!(!subject.files[0].is_intact(&subject.dir));
        subject.run().unwrap();
        assert!(subject.files[0].is_intact(&subject.dir));
        assert_eq!(files_left(&subject), 1);
    }

    #[test]
    fn a_file_with_the_wrong_contents_is_discarded() {
        let subject = download("corrupt", served("corrupt.bin", "jello", 5, 5));
        let actual = subject.run().unwrap_err().to_string();
        assert!(actual.contains("checksum"), "{actual}");
        assert_eq!(files_left(&subject), 0);
    }

    #[test]
    fn a_file_cut_short_is_discarded() {
        let subject = download("short", served("short.bin", "hel", 5, 5));
        assert!(subject.run().is_err());
        assert_eq!(files_left(&subject), 0);
    }

    #[test]
    fn a_cancelled_download_leaves_nothing() {
        let subject = download("cancel", served("cancel.bin", "hello", 5, 5));
        subject.cancel();
        let actual = subject.run().unwrap_err().to_string();
        assert!(actual.contains("cancelled"), "{actual}");
        assert_eq!(files_left(&subject), 0);
    }
}
