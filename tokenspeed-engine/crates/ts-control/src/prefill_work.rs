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

//! Bounded, rank-local prefill cost learned from completed forwards.

use std::{
    collections::VecDeque,
    time::{Duration, Instant},
};

use ts_scheduler::ForwardBatchView;

#[derive(Debug, Clone, Copy)]
pub(crate) struct Features {
    tokens: f64,
    context_work: f64,
}

impl Features {
    pub(crate) fn of(batch: &ForwardBatchView) -> Option<Self> {
        if batch.num_extends == 0 || batch.num_extends != batch.request_ids.len() {
            return None;
        }
        let mut tokens = 0_i64;
        let mut context_work = 0.;
        for i in 0..batch.num_extends {
            let query = i64::from(batch.input_lengths[i]);
            let prefix = i64::from(batch.extend_prefix_lens[i]);
            let replay = i64::from(batch.extend_replay_lens[i]);
            assert!(query >= replay && replay >= 0 && prefix >= 0);
            let end = prefix + query;
            tokens = tokens.checked_add(query).expect("prefill tokens fit int64");
            context_work += query as f64 * end as f64;
        }
        (tokens > 0).then_some(Self {
            tokens: tokens as f64,
            context_work,
        })
    }

    fn row(self) -> [f64; 3] {
        [
            1.,
            self.tokens / 32768.,
            self.context_work / (32768. * 131072.),
        ]
    }
}

#[derive(Debug, Clone, Copy)]
struct Observation {
    features: Features,
    seconds: f64,
}

pub(crate) struct Estimator {
    observations: VecDeque<Observation>,
    capacity: usize,
    minimum: usize,
    coefficients: Option<[f64; 3]>,
    token_rate: f64,
}

impl Estimator {
    pub(crate) fn new(capacity: usize, minimum: usize) -> Self {
        assert!(minimum >= 3 && minimum <= capacity);
        Self {
            observations: VecDeque::with_capacity(capacity),
            capacity,
            minimum,
            coefficients: None,
            token_rate: 0.,
        }
    }

    pub(crate) fn observe(&mut self, features: Features, duration: Duration) {
        let seconds = duration.as_secs_f64();
        assert!(seconds > 0. && seconds.is_finite());
        if self.observations.len() == self.capacity {
            self.observations.pop_front();
        }
        self.observations
            .push_back(Observation { features, seconds });
        if self.observations.len() < self.minimum {
            return;
        }
        self.token_rate = self
            .observations
            .iter()
            .map(|o| o.features.tokens)
            .sum::<f64>()
            / self.observations.iter().map(|o| o.seconds).sum::<f64>();
        self.coefficients = Some(fit(&self.observations));
    }

    pub(crate) fn predict(&self, features: Features) -> Option<(f64, f64)> {
        self.coefficients
            .map(|coefficients| (dot(coefficients, features.row()), self.token_rate))
    }
}

/// An immutable load snapshot. Its clock is read when the transport encodes it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Projection {
    /// No forward is dispatched.
    Idle,
    /// Estimated duration of the current forward and any queued forwards.
    Active {
        /// When the oldest forward became runnable.
        started_at: Instant,
        /// Predicted duration from that instant.
        seconds: f64,
        /// Completed-forward input tokens per second.
        token_rate: f64,
    },
}

impl Projection {
    /// Remaining token-work and its decay rate at the transport sample instant.
    pub fn sample(self, now: Instant) -> (f64, f64) {
        match self {
            Self::Idle => (0., 0.),
            Self::Active {
                started_at,
                seconds,
                token_rate,
            } => (
                (seconds - now.duration_since(started_at).as_secs_f64()).max(0.) * token_rate,
                token_rate,
            ),
        }
    }
}

fn dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a.into_iter().zip(b).map(|(x, y)| x * y).sum()
}

// Three nonnegative coefficients have only seven nonempty active sets.
fn fit(observations: &VecDeque<Observation>) -> [f64; 3] {
    let mut gram = [[0.; 3]; 3];
    let mut rhs = [0.; 3];
    for observation in observations {
        let x = observation.features.row();
        for i in 0..3 {
            rhs[i] += x[i] * observation.seconds;
            for j in 0..3 {
                gram[i][j] += x[i] * x[j];
            }
        }
    }
    let mut best = [0.; 3];
    let mut best_error = f64::INFINITY;
    for mask in 1_u8..8 {
        let indices: Vec<_> = (0..3).filter(|i| mask & (1 << i) != 0).collect();
        let n = indices.len();
        let mut matrix = [[0.; 4]; 3];
        for (i, &source_i) in indices.iter().enumerate() {
            for (j, &source_j) in indices.iter().enumerate() {
                matrix[i][j] = gram[source_i][source_j];
            }
            matrix[i][n] = rhs[source_i];
        }
        let mut singular = false;
        for col in 0..n {
            let pivot = (col..n)
                .max_by(|&i, &j| matrix[i][col].abs().total_cmp(&matrix[j][col].abs()))
                .unwrap();
            if matrix[pivot][col].abs() <= 1e-12 {
                singular = true;
                break;
            }
            matrix.swap(col, pivot);
            let divisor = matrix[col][col];
            for value in &mut matrix[col][col..=n] {
                *value /= divisor;
            }
            let pivot_row = matrix[col];
            for (i, row) in matrix.iter_mut().enumerate().take(n) {
                if i == col {
                    continue;
                }
                let scale = row[col];
                for (value, pivot) in row[col..=n].iter_mut().zip(&pivot_row[col..=n]) {
                    *value -= scale * pivot;
                }
            }
        }
        if singular {
            continue;
        }
        let mut coefficients = [0.; 3];
        for (i, &source) in indices.iter().enumerate() {
            coefficients[source] = matrix[i][n];
        }
        if coefficients.iter().any(|c| *c < 0. || !c.is_finite()) {
            continue;
        }
        let error = observations
            .iter()
            .map(|o| (dot(coefficients, o.features.row()) - o.seconds).powi(2))
            .sum();
        if error < best_error {
            best = coefficients;
            best_error = error;
        }
    }
    assert!(
        best_error.is_finite(),
        "prefill cost has a nonnegative constant fit"
    );
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn features_count_replay_and_large_context_work() {
        let batch = ForwardBatchView {
            request_ids: vec!["long".into()],
            request_pool_indices: vec![0],
            input_lengths: vec![70000],
            prefill_lengths: vec![150000],
            extend_prefix_lens: vec![80000],
            extend_replay_lens: vec![128],
            num_extends: 1,
        };
        let features = Features::of(&batch).unwrap();
        assert_eq!(features.tokens, 70000.);
        assert_eq!(features.context_work, 10_500_000_000.);
    }

    #[test]
    fn learns_tokens_and_context_from_completed_forwards() {
        let mut estimator = Estimator::new(64, 8);
        let test = Features {
            tokens: 24000.,
            context_work: 24000. * 200000.,
        };
        assert!(estimator.predict(test).is_none());
        for i in 0..64 {
            let tokens = 1024. * (1 + i % 31) as f64;
            let context = 16384. * (1 + i % 13) as f64;
            let f = Features {
                tokens,
                context_work: tokens * context,
            };
            estimator.observe(f, Duration::from_secs_f64(dot([0.1, 2., 0.4], f.row())));
        }
        let (seconds, rate) = estimator.predict(test).unwrap();
        assert!((seconds - dot([0.1, 2., 0.4], test.row())).abs() < 1e-7);
        assert!(rate > 0.);
    }

    #[test]
    fn adapts_after_old_samples_leave_the_window() {
        let mut estimator = Estimator::new(8, 8);
        let f = Features {
            tokens: 8192.,
            context_work: 8192. * 131072.,
        };
        for _ in 0..8 {
            estimator.observe(f, Duration::from_secs(2));
        }
        assert!((estimator.predict(f).unwrap().0 - 2.).abs() < 1e-7);
        for _ in 0..8 {
            estimator.observe(f, Duration::from_secs(1));
        }
        assert!((estimator.predict(f).unwrap().0 - 1.).abs() < 1e-7);
        assert_eq!(estimator.observations.len(), 8);
    }

    #[test]
    fn sampling_tracks_progress_without_changing_the_snapshot() {
        let start = Instant::now();
        let projection = Projection::Active {
            started_at: start,
            seconds: 4.,
            token_rate: 8000.,
        };
        assert_eq!(
            projection.sample(start + Duration::from_secs(1)),
            (24000., 8000.)
        );
        assert_eq!(
            projection.sample(start + Duration::from_secs(5)),
            (0., 8000.)
        );
        assert_eq!(Projection::Idle.sample(start), (0., 0.));
    }
}
