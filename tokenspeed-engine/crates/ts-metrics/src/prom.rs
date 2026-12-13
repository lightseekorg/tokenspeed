// Copyright (c) 2026 LightSeek Foundation
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

//! Prometheus multiprocess files, in the format `prometheus_client` reads
//! (`mmap_dict.py`): the engine's `/metrics` endpoint aggregates every
//! process's files, so the host's series join the same scrape as the Python
//! processes' under the same names. Each exporter owns a directory below
//! `PROMETHEUS_MULTIPROC_DIR/rust`; Python retains the root directory. Files
//! keep their standard names and real PID for aggregation and dead-gauge cleanup.
//!
//! A file is a 4-byte used length and 4 bytes of padding, then entries: a
//! 4-byte key length, the UTF-8 key padded with spaces to 8-byte alignment,
//! and two doubles, the value and a timestamp. Integers and doubles are in
//! native byte order. Readers take the used length first and read only up
//! to it, so an entry is written before the length that publishes it.

use std::{
    collections::HashMap,
    fs::{self, File, OpenOptions},
    io,
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicU64, Ordering},
        mpsc, Arc, Mutex,
    },
    thread,
    time::Duration,
};

/// The size `prometheus_client` gives a new file.
const INITIAL_SIZE: u64 = 1 << 16;

static NEXT_WRITER: AtomicU64 = AtomicU64::new(0);

// Values are absolute totals (including each histogram bucket), or the latest gauge.
type Batch = HashMap<(&'static str, Arc<str>), f64>;

/// One pending value per sample, independent of the number of scheduler rounds.
#[derive(Debug)]
pub(crate) struct BatchWriter {
    pending: Arc<Mutex<Batch>>,
    stop: mpsc::Sender<()>,
    worker: Option<thread::JoinHandle<()>>,
}

impl BatchWriter {
    pub(crate) fn start(directory: PathBuf, interval: Duration) -> io::Result<Self> {
        let pending = Arc::new(Mutex::new(Batch::new()));
        let queue = Arc::clone(&pending);
        let (stop, shutdown) = mpsc::channel();
        let worker = thread::Builder::new()
            .name("ts-prometheus".into())
            .spawn(move || {
                let mut files = PromFiles::new(directory);
                let mut batch = Batch::new();
                loop {
                    let tick = shutdown.recv_timeout(interval);
                    flush(&mut files, &queue, &mut batch);
                    if !matches!(tick, Err(mpsc::RecvTimeoutError::Timeout)) {
                        break;
                    }
                }
            })?;
        Ok(Self {
            pending,
            stop,
            worker: Some(worker),
        })
    }

    pub(crate) fn record<'a>(
        &self,
        prefix: &'static str,
        samples: impl Iterator<Item = (&'a Arc<str>, f64)>,
    ) {
        let mut pending = self.pending.lock().expect("pending metric samples");
        for (key, value) in samples {
            pending.insert((prefix, Arc::clone(key)), value);
        }
    }
}

fn flush(files: &mut PromFiles, pending: &Mutex<Batch>, batch: &mut Batch) {
    {
        let mut pending = pending.lock().unwrap_or_else(|e| e.into_inner());
        std::mem::swap(&mut *pending, batch);
    }
    // Keep filesystem operations outside the producer lock, including first use.
    let mut failure = None;
    for ((prefix, key), value) in batch.drain() {
        if let Err(error) = files.write(prefix, &key, value) {
            failure = Some(error);
            // A producer may already have published a newer total for the next tick.
            pending
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry((prefix, key))
                .or_insert(value);
        }
    }
    if let Some(error) = failure {
        tracing::warn!(%error, "writing a Prometheus batch failed");
    }
}

impl Drop for BatchWriter {
    fn drop(&mut self) {
        let _ = self.stop.send(());
        if let Some(worker) = self.worker.take() {
            if worker.join().is_err() {
                tracing::warn!("Prometheus writer panicked");
            }
        }
    }
}

/// A private initialization file must never be visible to the collector.
struct PendingFile<'a>(&'a Path);

impl Drop for PendingFile<'_> {
    fn drop(&mut self) {
        if let Err(error) = fs::remove_file(self.0) {
            if error.kind() != io::ErrorKind::NotFound {
                tracing::warn!(%error, "removing an unpublished metrics file failed");
            }
        }
    }
}

/// One `{kind}_{pid}.db` file.
#[derive(Debug)]
pub(crate) struct PromFile {
    file: File,
    used: u64,
    /// Where each key's value lives.
    positions: HashMap<String, u64>,
}

impl PromFile {
    /// Publish an initialized file without replacing any existing inode.
    pub(crate) fn create(path: &Path) -> io::Result<Self> {
        let pending_path = path.with_extension("pending");
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create_new(true)
            .open(&pending_path)?;
        let _pending = PendingFile(&pending_path);
        file.set_len(INITIAL_SIZE)?;
        let used = 8;
        file.write_all_at(&(used as i32).to_ne_bytes(), 0)?;
        // A hard link publishes atomically and fails if the target exists.
        // A rename could replace a file another writer still has mapped.
        fs::hard_link(&pending_path, path)?;
        Ok(Self {
            file,
            used,
            positions: HashMap::new(),
        })
    }

    /// Store `value` under `key`, adding the key on first use.
    pub(crate) fn write(&mut self, key: &str, value: f64, timestamp: f64) -> io::Result<()> {
        let position = match self.positions.get(key) {
            Some(&position) => position,
            None => self.append(key)?,
        };
        let mut doubles = [0u8; 16];
        doubles[..8].copy_from_slice(&value.to_ne_bytes());
        doubles[8..].copy_from_slice(&timestamp.to_ne_bytes());
        self.file.write_all_at(&doubles, position)
    }

    fn append(&mut self, key: &str) -> io::Result<u64> {
        let encoded = key.as_bytes();
        let padding = 8 - (encoded.len() + 4) % 8;
        let mut entry = Vec::with_capacity(4 + encoded.len() + padding + 16);
        entry.extend_from_slice(&(encoded.len() as i32).to_ne_bytes());
        entry.extend_from_slice(encoded);
        entry.resize(entry.len() + padding, b' ');
        entry.extend_from_slice(&[0u8; 16]);
        self.file.write_all_at(&entry, self.used)?;
        let used = self.used + entry.len() as u64;
        self.file.write_all_at(&(used as i32).to_ne_bytes(), 0)?;
        self.used = used;
        let position = self.used - 16;
        self.positions.insert(key.to_owned(), position);
        Ok(position)
    }
}

/// One exporter's files, opened lazily in an exclusively owned directory.
#[derive(Debug)]
pub(crate) struct PromFiles {
    directory: PathBuf,
    writer_directory: Option<PathBuf>,
    pid: u32,
    files: HashMap<&'static str, PromFile>,
}

impl PromFiles {
    pub(crate) fn new(directory: PathBuf) -> Self {
        Self {
            directory,
            writer_directory: None,
            pid: std::process::id(),
            files: HashMap::new(),
        }
    }

    /// Store `value` under `key` in the file for `prefix` (`counter`,
    /// `gauge_livemax`, `histogram`).
    pub(crate) fn write(&mut self, prefix: &'static str, key: &str, value: f64) -> io::Result<()> {
        if !self.files.contains_key(prefix) {
            let pid = self.pid;
            let directory = self.writer_directory()?;
            let path = directory.join(format!("{prefix}_{pid}.db"));
            self.files.insert(prefix, PromFile::create(&path)?);
        }
        self.files
            .get_mut(prefix)
            .expect("the metrics file was just opened")
            .write(key, value, 0.0)
    }

    fn writer_directory(&mut self) -> io::Result<&Path> {
        if self.writer_directory.is_none() {
            let root = self.directory.join("rust");
            fs::create_dir_all(&root)?;
            loop {
                let sequence = NEXT_WRITER.fetch_add(1, Ordering::Relaxed);
                let directory = root.join(format!("{}-{sequence}", self.pid));
                match fs::create_dir(&directory) {
                    Ok(()) => {
                        self.writer_directory = Some(directory);
                        break;
                    }
                    // Another exporter, a loaded library with its own sequence,
                    // or an earlier process with this PID may own this path.
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => return Err(error),
                }
            }
        }
        Ok(self
            .writer_directory
            .as_deref()
            .expect("the writer directory was just created"))
    }
}

impl Drop for PromFiles {
    fn drop(&mut self) {
        let Some(directory) = &self.writer_directory else {
            return;
        };
        // Counters and histograms retain history, as the Python collector does
        // after a producer exits. Only this producer's live gauges disappear.
        for prefix in self
            .files
            .keys()
            .filter(|prefix| prefix.starts_with("gauge_live"))
        {
            let path = directory.join(format!("{prefix}_{}.db", self.pid));
            if let Err(error) = fs::remove_file(path) {
                if error.kind() != io::ErrorKind::NotFound {
                    tracing::warn!(%error, "removing an exporter's live gauge failed");
                }
            }
        }
    }
}

/// The key `prometheus_client` stores a sample under (`mmap_key`):
/// `json.dumps([metric_name, name, labels, help_text], sort_keys=True)`,
/// byte for byte, so a series another process writes merges with it.
pub(crate) fn sample_key(
    metric_name: &str,
    name: &str,
    labels: &[(&str, &str)],
    help_text: &str,
) -> String {
    let mut sorted: Vec<&(&str, &str)> = labels.iter().collect();
    sorted.sort_by(|a, b| a.0.cmp(b.0));
    let mut key = String::from("[");
    push_json_str(&mut key, metric_name);
    key.push_str(", ");
    push_json_str(&mut key, name);
    key.push_str(", {");
    for (index, (label, value)) in sorted.iter().enumerate() {
        if index > 0 {
            key.push_str(", ");
        }
        push_json_str(&mut key, label);
        key.push_str(": ");
        push_json_str(&mut key, value);
    }
    key.push_str("}, ");
    push_json_str(&mut key, help_text);
    key.push(']');
    key
}

/// A JSON string as Python's `json.dumps` writes it (`ensure_ascii`).
fn push_json_str(out: &mut String, value: &str) {
    out.push('"');
    for ch in value.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0c}' => out.push_str("\\f"),
            ' '..='~' => out.push(ch),
            _ => {
                let mut units = [0u16; 2];
                for unit in ch.encode_utf16(&mut units) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
    }
    out.push('"');
}

/// A histogram bound as its `le` label (`floatToGoString`): Python's float
/// repr, with Go's earlier switch to an exponent.
pub(crate) fn le_label(bound: f64) -> String {
    if bound == f64::INFINITY {
        return "+Inf".to_owned();
    }
    let repr = python_float_repr(bound);
    if let Some(dot) = repr.find('.') {
        if bound > 0.0 && dot > 6 {
            let digits = format!("{}{}", &repr[1..dot], &repr[dot + 1..]);
            let mantissa = format!("{}.{digits}", &repr[..1]);
            let mantissa = mantissa.trim_end_matches(['0', '.']);
            return format!("{mantissa}e+{:02}", dot - 1);
        }
    }
    repr
}

/// `repr(float)`: the shortest round-trip digits, fixed between 1e-4 and
/// 1e16, else an exponent of at least two digits.
fn python_float_repr(value: f64) -> String {
    let shortest = format!("{value:e}");
    let (mantissa, exponent) = shortest.split_once('e').expect("`{:e}` has an exponent");
    let exponent: i32 = exponent.parse().expect("an integer exponent");
    if (-4..16).contains(&exponent) {
        let fixed = format!("{value}");
        if fixed.contains('.') {
            fixed
        } else {
            format!("{fixed}.0")
        }
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{mantissa}e{sign}{:02}", exponent.abs())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            loop {
                let id = NEXT_WRITER.fetch_add(1, Ordering::Relaxed);
                let path =
                    std::env::temp_dir().join(format!("ts-prom-{}-{id}", std::process::id()));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("creating a test directory: {error}"),
                }
            }
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn process_files(root: &Path, prefix: &str) -> Vec<PathBuf> {
        let name = format!("{prefix}_{}.db", std::process::id());
        fs::read_dir(root.join("rust"))
            .unwrap()
            .map(|entry| entry.unwrap().path().join(&name))
            .filter(|path| path.exists())
            .collect()
    }

    #[test]
    fn shutdown_publishes_the_last_snapshot_before_the_first_tick() {
        let scratch = Scratch::new();
        let writer = BatchWriter::start(scratch.0.clone(), Duration::from_secs(60)).unwrap();
        let key = Arc::<str>::from("sample");
        for value in 1..=100 {
            writer.record("counter", std::iter::once((&key, f64::from(value))));
        }
        assert!(!scratch.0.join("rust").exists());
        drop(writer);
        assert_eq!(counter_value(&scratch.0), 100.0);
    }

    fn counter_value(root: &Path) -> f64 {
        let bytes = fs::read(&process_files(root, "counter")[0]).unwrap();
        let used = i32::from_ne_bytes(bytes[..4].try_into().unwrap()) as usize;
        f64::from_ne_bytes(bytes[used - 16..used - 8].try_into().unwrap())
    }

    #[test]
    fn a_failed_flush_retries_the_latest_value_after_the_root_recovers() {
        let scratch = Scratch::new();
        let root = scratch.0.join("root");
        fs::write(&root, b"blocked").unwrap();
        let mut files = PromFiles::new(root.clone());
        let key = ("counter", Arc::<str>::from("sample"));
        let pending = Mutex::new(Batch::from([(key.clone(), 7.0)]));
        let mut batch = Batch::new();
        flush(&mut files, &pending, &mut batch);
        assert_eq!(pending.lock().unwrap().get(&key), Some(&7.0));
        pending.lock().unwrap().insert(key, 9.0);
        fs::remove_file(&root).unwrap();
        flush(&mut files, &pending, &mut batch);
        assert_eq!(counter_value(&root), 9.0);
    }

    #[test]
    fn creating_a_file_never_truncates_an_existing_writer() {
        let scratch = Scratch::new();
        let path = scratch.0.join("counter.db");
        let original = vec![0x5a; 2 * INITIAL_SIZE as usize];
        fs::write(&path, &original).unwrap();
        let error = PromFile::create(&path).unwrap_err();
        assert_eq!(error.kind(), io::ErrorKind::AlreadyExists);
        assert_eq!(fs::read(&path).unwrap(), original);
        assert!(!path.with_extension("pending").exists());
    }

    #[test]
    fn independent_exporters_keep_each_others_files_intact() {
        let scratch = Scratch::new();
        let mut first = PromFiles::new(scratch.0.clone());
        let mut second = PromFiles::new(scratch.0.clone());
        first.write("counter", "first", 3.0).unwrap();
        let first_path = process_files(&scratch.0, "counter").pop().unwrap();
        let first_bytes = fs::read(&first_path).unwrap();
        second.write("counter", "second", 7.0).unwrap();
        assert_eq!(process_files(&scratch.0, "counter").len(), 2);
        assert_eq!(fs::read(&first_path).unwrap(), first_bytes);
        first.write("counter", "first", 9.0).unwrap();
        assert_eq!(process_files(&scratch.0, "counter").len(), 2);
        assert!(!scratch
            .0
            .join(format!("counter_{}.db", std::process::id()))
            .exists());
    }

    #[test]
    fn dropping_a_producer_removes_only_its_own_live_gauges() {
        let scratch = Scratch::new();
        let mut first = PromFiles::new(scratch.0.clone());
        let mut second = PromFiles::new(scratch.0.clone());
        for producer in [&mut first, &mut second] {
            producer.write("counter", "counter", 3.0).unwrap();
            producer.write("histogram", "histogram", 5.0).unwrap();
            producer.write("gauge_livemax", "gauge", 7.0).unwrap();
        }
        assert_eq!(process_files(&scratch.0, "gauge_livemax").len(), 2);
        drop(first);
        assert_eq!(process_files(&scratch.0, "gauge_livemax").len(), 1);
        assert_eq!(process_files(&scratch.0, "counter").len(), 2);
        assert_eq!(process_files(&scratch.0, "histogram").len(), 2);
        drop(second);
        assert!(process_files(&scratch.0, "gauge_livemax").is_empty());
        assert_eq!(process_files(&scratch.0, "counter").len(), 2);
        assert_eq!(process_files(&scratch.0, "histogram").len(), 2);
    }

    #[test]
    fn later_exporters_preserve_retired_counter_history() {
        let scratch = Scratch::new();
        let mut first = PromFiles::new(scratch.0.clone());
        first.write("counter", "history", 11.0).unwrap();
        let first_path = process_files(&scratch.0, "counter").pop().unwrap();
        let original = fs::read(&first_path).unwrap();
        drop(first);
        let mut replacement = PromFiles::new(scratch.0.clone());
        replacement.write("counter", "history", 2.0).unwrap();
        assert_eq!(process_files(&scratch.0, "counter").len(), 2);
        assert_eq!(fs::read(first_path).unwrap(), original);
    }

    #[test]
    fn keys_are_python_json() {
        assert_eq!(
            sample_key(
                "tokenspeed:x",
                "tokenspeed:x_total",
                &[("dp_rank", "0"), ("app_key", "")],
                "Help \"text\".",
            ),
            r#"["tokenspeed:x", "tokenspeed:x_total", {"app_key": "", "dp_rank": "0"}, "Help \"text\"."]"#
        );
        assert_eq!(
            sample_key("m", "m", &[], "é"),
            r#"["m", "m", {}, "\u00e9"]"#
        );
    }

    #[test]
    fn bounds_format_like_float_to_go_string() {
        let cases = [
            (0.001, "0.001"),
            (0.3, "0.3"),
            (1.0, "1.0"),
            (7680.0, "7680.0"),
            (100000.0, "100000.0"),
            (1000000.0, "1e+06"),
            (2000000.0, "2e+06"),
            (1234567.0, "1.234567e+06"),
            (f64::INFINITY, "+Inf"),
        ];
        for (bound, expected) in cases {
            assert_eq!(le_label(bound), expected, "{bound}");
        }
    }
}
