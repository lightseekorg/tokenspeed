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

// Shared by metric-consuming tests in the engine crates.

#[allow(dead_code)]
pub fn samples(directory: &std::path::Path) -> Vec<serde_json::Value> {
    let output = std::process::Command::new(
        std::env::var("TS_TEST_PYTHON")
            .or_else(|_| std::env::var("PYO3_PYTHON"))
            .unwrap_or_else(|_| "python3".to_owned()),
    )
    .arg(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/prometheus.py"
    ))
    .arg(directory)
    .arg("--samples")
    .output()
    .expect("reading the real multiprocess metric files");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

#[allow(dead_code)]
pub fn values(directory: &std::path::Path) -> serde_json::Value {
    serde_json::Value::Object(
        samples(directory)
            .into_iter()
            .map(|row| {
                (
                    row["name"].as_str().unwrap().to_owned(),
                    row["value"].clone(),
                )
            })
            .collect(),
    )
}

/// A direct-byte assertion must identify one current-process Rust writer.
#[allow(dead_code)]
pub fn unique_process_file(directory: &std::path::Path, prefix: &str) -> std::path::PathBuf {
    let pid = std::process::id();
    let owner = format!("{pid}-");
    let filename = format!("{prefix}_{pid}.db");
    let files: Vec<_> = std::fs::read_dir(directory.join("rust"))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .filter(|path| {
            path.file_name()
                .and_then(|name| name.to_str())
                .and_then(|name| name.strip_prefix(owner.as_str()))
                .is_some_and(|sequence| {
                    !sequence.is_empty() && sequence.bytes().all(|byte| byte.is_ascii_digit())
                })
        })
        .map(|path| path.join(&filename))
        .filter(|path| path.is_file())
        .collect();
    assert_eq!(
        files.len(),
        1,
        "expected one owned {filename}, found {files:?}"
    );
    files.into_iter().next().unwrap()
}
