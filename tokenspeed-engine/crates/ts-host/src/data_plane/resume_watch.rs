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

//! Sample a stalled rank from outside the interpreter, even when a native call
//! holds the GIL. No process-wide timers or signal handlers are installed.

use std::{
    process::Command,
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
    thread,
    time::Duration,
};

const TIMEOUT_ENV: &str = "TOKENSPEED_MEMORY_RESUME_DUMP_TIMEOUT_SECS";
const DEFAULT_SECS: u64 = 30;

pub(super) fn start(rank: usize) -> Option<Sender<&'static str>> {
    let seconds = std::env::var(TIMEOUT_ENV).map_or(DEFAULT_SECS, |s| {
        s.parse().unwrap_or_else(|_| {
            tracing::warn!(rank, "invalid {TIMEOUT_ENV}, using {DEFAULT_SECS}s");
            DEFAULT_SECS
        })
    });
    if seconds == 0 {
        return None;
    }
    let (tx, rx) = mpsc::channel();
    match thread::Builder::new()
        .name("ts-resume-watch".into())
        .spawn(move || {
            if let Some(phase) = stalled_phase(rx, Duration::from_secs(seconds)) {
                let pid = std::process::id();
                tracing::warn!(rank, pid, phase, seconds, "memory resume stalled");
                match sample(pid) {
                    Ok(stacks) => {
                        for stack in stacks {
                            tracing::warn!(rank, pid, phase, %stack, "memory resume stack");
                        }
                    }
                    Err(error) => {
                        tracing::warn!(rank, pid, phase, %error, "memory resume stack unavailable")
                    }
                }
            }
        }) {
        Ok(_) => Some(tx),
        Err(error) => {
            tracing::warn!(rank, %error, "cannot start memory resume diagnostics");
            None
        }
    }
}

fn stalled_phase(rx: Receiver<&'static str>, timeout: Duration) -> Option<&'static str> {
    let mut phase = "resume_memory";
    loop {
        match rx.recv_timeout(timeout) {
            Ok(next) => phase = next,
            Err(RecvTimeoutError::Disconnected) => return None,
            Err(RecvTimeoutError::Timeout) => return Some(phase),
        }
    }
}

fn sample(pid: u32) -> Result<Vec<String>, String> {
    // Never stop the target. JSON lets us omit the command line and locals.
    let output = Command::new("timeout")
        .args([
            "-k",
            "1s",
            "5s",
            "py-spy",
            "dump",
            "--nonblocking",
            "--json",
            "--pid",
        ])
        .arg(pid.to_string())
        .output()
        .map_err(|e| format!("cannot run timeout/py-spy: {e}"))?;
    if !output.status.success() {
        let message = String::from_utf8_lossy(&output.stderr);
        return Err(format!(
            "py-spy {}: {}",
            output.status,
            message.lines().next().unwrap_or_default()
        ));
    }
    format_stacks(&output.stdout)
}

fn format_stacks(json: &[u8]) -> Result<Vec<String>, String> {
    let threads: Vec<serde_json::Value> =
        serde_json::from_slice(json).map_err(|e| e.to_string())?;
    let mut stacks = Vec::new();
    for t in threads {
        let Some(frames) = t["frames"].as_array() else {
            continue;
        };
        if frames.is_empty() {
            continue;
        }
        let mut stack = format!("thread={} tid={}", t["thread_name"], t["os_thread_id"]);
        for f in frames.iter().take(64) {
            let file = f["short_filename"]
                .as_str()
                .or_else(|| f["filename"].as_str())
                .unwrap_or("?");
            let name = f["name"].as_str().unwrap_or("?");
            stack.push_str(&format!(" <- {name} ({file}:{})", f["line"]));
        }
        stacks.push(stack);
    }
    if stacks.is_empty() {
        return Err("py-spy reported no Python frames".into());
    }
    Ok(stacks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completed_or_failed_resume_disarms_the_watch() {
        for phases in [
            vec![],
            vec!["all_rank_gate"],
            vec!["all_rank_gate", "finish_memory_resume"],
        ] {
            let (tx, rx) = mpsc::channel();
            for phase in phases {
                tx.send(phase).unwrap();
            }
            drop(tx);
            assert_eq!(stalled_phase(rx, Duration::ZERO), None);
        }
    }

    #[test]
    fn a_stall_reports_the_last_progress_once() {
        let (tx, rx) = mpsc::channel();
        tx.send("all_rank_gate").unwrap();
        tx.send("finish_memory_resume").unwrap();
        assert_eq!(
            stalled_phase(rx, Duration::ZERO),
            Some("finish_memory_resume")
        );
        assert!(tx.send("late").is_err());
        let (_tx, rx) = mpsc::channel();
        assert_eq!(stalled_phase(rx, Duration::ZERO), Some("resume_memory"));
    }

    #[test]
    fn stack_records_keep_call_sites_and_omit_argument_values() {
        let json = br#"[{"thread_name":"forward","os_thread_id":42,"frames":[
            {"name":"restore","short_filename":"device.py","line":123,"locals":["secret"]},
            {"name":"wake","filename":"host.py","line":22}]},
            {"thread_name":"control","os_thread_id":43,"frames":[
            {"name":"gate","filename":"control.py","line":1}]}]"#;
        let stacks = format_stacks(json).unwrap();
        assert_eq!(stacks.len(), 2);
        assert!(stacks[0].contains("restore (device.py:123) <- wake (host.py:22)"));
        assert!(stacks[1].contains("tid=43"));
        assert!(!stacks[0].contains("secret"));
        assert!(format_stacks(b"[]").is_err());
        assert!(format_stacks(b"unavailable").is_err());
    }
}
