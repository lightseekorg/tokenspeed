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

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use crate::PdError;

#[derive(Default)]
struct State {
    reason: Option<String>,
    reporter: Option<fn(&str)>,
}

/// Sticky loss of a rank's PD/EPD control service, not an individual peer's I/O error.
#[derive(Clone, Default)]
pub struct Failure(Arc<Mutex<State>>);

impl Failure {
    /// Install the host's native failure notifier. Replay an earlier failure so
    /// a task that exits during construction cannot escape host supervision.
    /// The reporter must not panic and must notify before potentially blocking logging.
    pub fn set_reporter(&self, reporter: fn(&str)) {
        let reason = {
            let mut state = self.0.lock().unwrap_or_else(|error| error.into_inner());
            state.reporter = Some(reporter);
            state.reason.clone()
        };
        if let Some(reason) = reason {
            reporter(&reason);
        }
    }

    /// Refuse further work after loss of the control service, including when idle.
    pub fn check(&self) -> Result<(), PdError> {
        match &self
            .0
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .reason
        {
            Some(reason) => Err(PdError::Peer(reason.clone())),
            None => Ok(()),
        }
    }

    pub(crate) fn fail(&self, reason: String) {
        let reporter = {
            let mut state = self.0.lock().unwrap_or_else(|error| error.into_inner());
            if state.reason.is_some() {
                return;
            }
            state.reason = Some(reason.clone());
            state.reporter
        };
        // Publish before invoking host code; never hold the latch through logging.
        if let Some(reporter) = reporter {
            reporter(&reason);
        }
    }

    pub(crate) fn guard(&self, task: &'static str, stopping: Arc<AtomicBool>) -> ExitGuard {
        ExitGuard {
            failure: self.clone(),
            task,
            stopping,
        }
    }
}

/// Owned by the task, including while queued but not yet polled. Runtime
/// cancellation, unwinding and an unexpected successful return all report loss.
/// The owner publishes its intentional stop before dropping tasks or channels.
pub(crate) struct ExitGuard {
    failure: Failure,
    task: &'static str,
    stopping: Arc<AtomicBool>,
}

impl Drop for ExitGuard {
    fn drop(&mut self) {
        if !self.stopping.load(Ordering::Acquire) {
            self.failure
                .fail(format!("{} exited unexpectedly", self.task));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{atomic::AtomicUsize, mpsc};

    #[test]
    fn core_task_panic_is_sticky_and_late_reporter_observes_it() {
        static REPORTED: AtomicUsize = AtomicUsize::new(0);
        let failure = Failure::default();
        let guard = failure.guard("test listener", Arc::new(AtomicBool::new(false)));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let task = runtime.spawn(async move {
            let _guard = guard;
            panic!("injected core task panic");
        });
        assert!(runtime.block_on(task).unwrap_err().is_panic());
        let first = failure.check().unwrap_err().to_string();
        assert!(first.contains("test listener exited unexpectedly"));
        failure.set_reporter(|reason| {
            assert!(reason.contains("test listener"));
            REPORTED.fetch_add(1, Ordering::Relaxed);
        });
        failure.fail("later failure".to_owned());
        assert_eq!(failure.check().unwrap_err().to_string(), first);
        assert_eq!(REPORTED.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn runtime_cancellation_before_first_poll_is_fatal_unless_stopping() {
        for stopping in [false, true] {
            let failure = Failure::default();
            let guard = failure.guard("test listener", Arc::new(AtomicBool::new(stopping)));
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            runtime.spawn(async move {
                let _guard = guard;
                std::future::pending::<()>().await;
            });
            drop(runtime);
            assert_eq!(failure.check().is_err(), !stopping);
        }
    }

    #[test]
    fn business_channel_disconnect_is_fatal_unless_stopping() {
        for stopping in [false, true] {
            let failure = Failure::default();
            let stop = Arc::new(AtomicBool::new(false));
            let guard = failure.guard("test business receiver", stop.clone());
            let (sender, receiver) = mpsc::channel::<()>();
            let task = std::thread::spawn(move || {
                let _guard = guard;
                assert!(receiver.recv().is_err());
            });
            stop.store(stopping, Ordering::Release);
            drop(sender);
            task.join().unwrap();
            assert_eq!(failure.check().is_err(), !stopping);
        }
    }
}
