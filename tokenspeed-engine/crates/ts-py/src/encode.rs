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

//! Python ownership of one encoder prompt.

use bytes::Bytes;
use pyo3::{create_exception, prelude::*, pybacked::PyBackedBytes};
use ts_client::InputError;

use super::{engine_error, EngineError};

create_exception!(
    tokenspeed_engine._native,
    EncoderOverloaded,
    EngineError,
    "Other inputs occupy the encoder window."
);
create_exception!(
    tokenspeed_engine._native,
    EncoderInputTooLarge,
    EngineError,
    "The prompt exceeds an empty input window."
);

pub(super) fn input_error(error: InputError) -> PyErr {
    match error {
        InputError::Overloaded => EncoderOverloaded::new_err(error.to_string()),
        InputError::InputTooLarge => EncoderInputTooLarge::new_err(error.to_string()),
        InputError::Client(_) => engine_error(error),
    }
}

#[pyclass(module = "tokenspeed_engine._native")]
pub(super) struct InputReservation(Option<ts_client::InputReservation>);

impl InputReservation {
    pub(super) fn new(reservation: ts_client::InputReservation) -> Self {
        Self(Some(reservation))
    }
}

#[pymethods]
impl InputReservation {
    /// Create the next reserved pixel segment. The caller owns the returned
    /// file descriptor. The reservation owns the name until dispatch.
    #[cfg(unix)]
    fn create_shm(&mut self, py: Python<'_>, nbytes: u64) -> PyResult<(String, i32)> {
        use std::{io::ErrorKind, os::fd::IntoRawFd};

        let reservation = self
            .0
            .as_mut()
            .ok_or_else(|| engine_error("encoder reservation already consumed"))?;
        let (name, file) =
            py.detach(|| reservation.create_shm(nbytes))
                .map_err(|error| match error.kind() {
                    ErrorKind::StorageFull | ErrorKind::QuotaExceeded => {
                        EncoderOverloaded::new_err("insufficient space in /dev/shm")
                    }
                    _ => PyErr::from(error),
                })?;
        Ok((name, file.into_raw_fd()))
    }

    /// Give an unused reservation back, including on a preparation error.
    fn close(&mut self, py: Python<'_>) {
        if let Some(reservation) = self.0.take() {
            py.detach(move || drop(reservation));
        }
    }

    /// Validate and charge the prompt on the worker preparing its tensors.
    fn prepare(
        &mut self,
        py: Python<'_>,
        items: Vec<Vec<PyBackedBytes>>,
    ) -> PyResult<PreparedInputs> {
        let reservation = self
            .0
            .take()
            .ok_or_else(|| engine_error("encoder reservation already consumed"))?;
        let frames = items
            .into_iter()
            .map(|frames| frames.into_iter().map(Bytes::from_owner).collect())
            .collect();
        py.detach(move || reservation.prepare_frames(frames))
            .map(|inputs| PreparedInputs(Some(inputs)))
            .map_err(input_error)
    }

    /// Validate the whole prompt and start all writes.
    fn submit(
        &mut self,
        py: Python<'_>,
        items: Vec<Vec<PyBackedBytes>>,
    ) -> PyResult<EncodeSubmission> {
        self.prepare(py, items)?.submit()
    }
}

#[pyclass(module = "tokenspeed_engine._native")]
pub(super) struct PreparedInputs(Option<ts_client::PreparedInputs>);

#[pymethods]
impl PreparedInputs {
    fn close(&mut self, py: Python<'_>) {
        if let Some(inputs) = self.0.take() {
            py.detach(move || drop(inputs));
        }
    }

    fn submit(&mut self) -> PyResult<EncodeSubmission> {
        let inputs = self
            .0
            .take()
            .ok_or_else(|| engine_error("encoder inputs already consumed"))?;
        Ok(EncodeSubmission(Some(inputs.submit())))
    }
}

#[pyclass(module = "tokenspeed_engine._native")]
pub(super) struct EncodeSubmission(Option<ts_client::EncodeSubmission>);

#[pymethods]
impl EncodeSubmission {
    /// Await the socket writes once, independently of prefill registration.
    fn wait_sent<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let sent = self
            .0
            .as_mut()
            .ok_or_else(|| engine_error("encoder inputs withdrawn"))?
            .wait_sent();
        pyo3_async_runtimes::tokio::future_into_py(
            py,
            async move { sent.await.map_err(engine_error) },
        )
    }

    /// Cancel outstanding inputs if the prompt failed before all embeddings arrived.
    fn withdraw(&mut self) {
        if let Some(submission) = self.0.take() {
            submission.withdraw();
        }
    }
}
