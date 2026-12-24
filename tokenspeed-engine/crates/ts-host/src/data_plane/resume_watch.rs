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
    path::{Path, PathBuf},
    process::Command,
    sync::mpsc::{self, Receiver, RecvTimeoutError, Sender},
    thread,
    time::Duration,
};

pub(super) const TIMEOUT_ENV: &str = "TOKENSPEED_MEMORY_RESUME_DUMP_TIMEOUT_SECS";
const DEFAULT_SECS: u64 = 30;

pub(super) fn sampler(executable: Option<&Path>) -> PathBuf {
    // Keep the venv path even when its Python is a symlink.
    executable
        .filter(|path| path.is_absolute())
        .map(|path| path.with_file_name("py-spy"))
        .filter(|path| path.is_file())
        .unwrap_or_else(|| PathBuf::from("py-spy"))
}

pub(super) fn resolve_timeout(
    env: Result<String, std::env::VarError>,
) -> Result<Option<Duration>, String> {
    let seconds = match env {
        Err(std::env::VarError::NotPresent) => DEFAULT_SECS,
        Err(std::env::VarError::NotUnicode(_)) => {
            return Err(format!("{TIMEOUT_ENV} must be valid Unicode"))
        }
        Ok(value) => value.parse::<u64>().map_err(|_| {
            format!("{TIMEOUT_ENV} must be a non-negative integer number of seconds")
        })?,
    };
    Ok((seconds != 0).then(|| Duration::from_secs(seconds)))
}

pub(super) fn start(
    rank: usize,
    sampler: PathBuf,
    timeout: Duration,
) -> Option<Sender<Option<&'static str>>> {
    let (tx, rx) = mpsc::channel();
    match thread::Builder::new()
        .name("ts-resume-watch".into())
        .spawn(move || {
            if let Some(phase) = stalled_phase(rx, timeout) {
                let pid = std::process::id();
                tracing::warn!(
                    rank,
                    pid,
                    phase,
                    seconds = timeout.as_secs(),
                    "memory resume stalled"
                );
                match sample(pid, &sampler) {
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

fn stalled_phase(rx: Receiver<Option<&'static str>>, timeout: Duration) -> Option<&'static str> {
    let mut phase = Some("resume_memory");
    loop {
        phase = if phase.is_none() {
            // An operator can intentionally leave another rank asleep.
            rx.recv().ok()?
        } else {
            match rx.recv_timeout(timeout) {
                Ok(next) => next,
                Err(RecvTimeoutError::Disconnected) => return None,
                Err(RecvTimeoutError::Timeout) => return phase,
            }
        };
    }
}

// Yama mode 1 allows a process to nominate a debugger. Keep the child
// behind a pipe until the grant is installed, since spawn alone races dump.
#[cfg(target_os = "linux")]
fn scoped_output(command: &Command) -> std::io::Result<std::process::Output> {
    use std::{
        io::{self, Write},
        process::Stdio,
        sync::Mutex,
    };

    // Yama stores one exception per process. A later wake cannot replace
    // or revoke an in-flight sampler's grant.
    static SAMPLING: Mutex<()> = Mutex::new(());
    let _lock = SAMPLING
        .try_lock()
        .map_err(|_| io::Error::other("sampler already active"))?;

    #[allow(unsafe_code)]
    fn set_tracer(pid: libc::c_ulong) -> io::Result<()> {
        // SAFETY: PR_SET_PTRACER takes a PID (zero to revoke) and no pointers.
        if unsafe { libc::prctl(libc::PR_SET_PTRACER, pid, 0_usize, 0_usize, 0_usize) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    struct Grant;
    impl Drop for Grant {
        fn drop(&mut self) {
            if let Err(error) = set_tracer(0) {
                tracing::warn!(%error, "cannot revoke resume sampler grant");
            }
        }
    }

    let mut child = Command::new("/bin/sh")
        .args(["-c", r#"read -r ready && exec "$@""#, "ts-resume"])
        .arg(command.get_program())
        .args(command.get_args())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()?;
    // The shell execs timeout with the same PID. Its py-spy child is
    // covered too. On failure, closing stdin without a line cancels exec.
    let mut gate = child.stdin.take().expect("piped sampler stdin");
    if let Err(error) = set_tracer(child.id().into()) {
        drop(gate);
        let _ = child.wait();
        return Err(error);
    }
    let _grant = Grant;
    let sent = gate.write_all(b"go\n");
    drop(gate);
    let output = child.wait_with_output();
    sent?;
    output
}

fn sample(pid: u32, sampler: &Path) -> Result<Vec<String>, String> {
    // Never stop the target. JSON lets us omit the command line and locals.
    let mut command = Command::new("timeout");
    command
        .args(["-k", "1s", "5s"])
        .arg(sampler)
        .args(["dump", "--nonblocking", "--json", "--pid"])
        .arg(pid.to_string());
    #[cfg(target_os = "linux")]
    let output = if std::fs::read_to_string("/proc/sys/kernel/yama/ptrace_scope")
        .is_ok_and(|mode| mode.trim() == "1")
    {
        scoped_output(&command)
    } else {
        command.output()
    };
    #[cfg(not(target_os = "linux"))]
    let output = command.output();
    let output = output.map_err(|e| format!("cannot run timeout/py-spy: {e}"))?;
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
    fn timeout_defaults_only_when_unset_and_zero_disables_sampling() {
        use std::env::VarError;
        assert_eq!(
            resolve_timeout(Err(VarError::NotPresent)),
            Ok(Some(Duration::from_secs(30)))
        );
        assert_eq!(resolve_timeout(Ok("0".into())), Ok(None));
        assert_eq!(
            resolve_timeout(Ok("17".into())),
            Ok(Some(Duration::from_secs(17)))
        );
        for value in ["", "30s", "-1", "18446744073709551616"] {
            assert!(resolve_timeout(Ok(value.into()))
                .unwrap_err()
                .contains(TIMEOUT_ENV));
        }
        assert!(
            resolve_timeout(Err(VarError::NotUnicode(Default::default())))
                .unwrap_err()
                .contains(TIMEOUT_ENV)
        );
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn scoped_sampler_passes_arguments_literally_and_reaps_the_child() {
        crate::tests::run_in_child(
            "data_plane::resume_watch::tests::scoped_sampler_passes_arguments_literally_and_reaps_the_child",
            || {
                if !Path::new("/proc/sys/kernel/yama/ptrace_scope").exists() {
                    return;
                }
                let mut command = Command::new("/bin/sh");
                command.args(["-c", r#"printf '%s' "$1"; exit 7"#, "probe", "a $HOME path"]);
                let output = scoped_output(&command).unwrap();
                assert_eq!(output.status.code(), Some(7));
                assert_eq!(output.stdout, b"a $HOME path");
                let next = scoped_output(&Command::new("/bin/true")).unwrap();
                assert!(next.status.success());
            },
        );
    }

    #[test]
    fn sampler_prefers_the_interpreters_own_directory() {
        let dir = std::env::temp_dir().join(format!("ts-sampler-{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let python = dir.join("python");
        let spy = dir.join("py-spy");
        assert_eq!(sampler(None), Path::new("py-spy"));
        assert_eq!(sampler(Some(&python)), Path::new("py-spy"));
        std::fs::File::create(&spy).unwrap();
        assert_eq!(sampler(Some(&python)), spy);
        std::fs::remove_file(spy).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn waiting_for_an_independent_wake_suspends_only_the_gate_timer() {
        let (tx, rx) = mpsc::channel();
        tx.send(None).unwrap();
        let observer = thread::spawn(move || stalled_phase(rx, Duration::ZERO));
        thread::sleep(Duration::from_millis(10));
        tx.send(Some("finish_memory_resume")).unwrap();
        assert_eq!(observer.join().unwrap(), Some("finish_memory_resume"));
    }

    #[test]
    fn completed_or_failed_resume_disarms_the_watch() {
        for phases in [
            vec![],
            vec![None],
            vec![Some("all_rank_gate")],
            vec![Some("all_rank_gate"), Some("finish_memory_resume")],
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
        tx.send(Some("all_rank_gate")).unwrap();
        tx.send(Some("finish_memory_resume")).unwrap();
        assert_eq!(
            stalled_phase(rx, Duration::ZERO),
            Some("finish_memory_resume")
        );
        assert!(tx.send(Some("late")).is_err());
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
