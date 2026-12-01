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

use super::*;

#[derive(Clone, Copy, Debug)]
enum HealthSource {
    Pd,
    Epd,
}

#[derive(Clone, Copy, Debug)]
enum Intake {
    Healthy,
    FailedBefore,
    FailsDuring,
    NoFrontend,
    NonOwner,
}

struct IntakeFrontend {
    queue: Arc<Mutex<Vec<EngineRequest>>>,
    fail_on_receive: Option<Arc<AtomicBool>>,
}

impl Frontend for IntakeFrontend {
    fn receive(&mut self, _: Option<Duration>) -> Vec<EngineRequest> {
        let received = std::mem::take(&mut *self.queue.lock().unwrap());
        // The service fails while an otherwise successful receive is in progress.
        if let Some(failed) = &self.fail_on_receive {
            failed.store(true, Ordering::SeqCst);
        }
        received
    }

    fn closed(&self) -> bool {
        false
    }

    fn send(&mut self, _: Vec<StreamedOutput>, _: Load) {}

    fn reply(&mut self, _: ControlOutput) {}
}

fn intake_ranks(non_owner: bool) -> Ranks {
    let world = if non_owner { 2 } else { 1 };
    let rank = world - 1;
    let (mut listeners, addresses) = mesh_listeners(world);
    let listener = listeners.pop().unwrap();
    let owner = non_owner.then(|| {
        let listener = listeners.pop().unwrap();
        let addresses = addresses.clone();
        thread::spawn(move || {
            Mesh::connect(0, listener, &addresses, Duration::from_secs(5)).unwrap()
        })
    });
    let mesh = Mesh::connect(rank, listener, &addresses, Duration::from_secs(5)).unwrap();
    if let Some(owner) = owner {
        // A missing health guard must fail with a collective error, not hang
        // waiting for a rank which this single-round test never drives.
        drop(owner.join().unwrap());
    }
    Ranks {
        mesh,
        replica: Group::new(1, (0..world).collect(), rank).unwrap(),
        pp: None,
        dp: None,
        ep: None,
    }
}

fn check_intake(source: HealthSource, intake: Intake) {
    let failed = Arc::new(AtomicBool::new(matches!(
        intake,
        Intake::FailedBefore | Intake::NoFrontend | Intake::NonOwner
    )));
    let wire = Arc::new(Mutex::new(Wire::default()));
    let role = match source {
        HealthSource::Pd => Role::Prefill,
        HealthSource::Epd => Role::Plain,
    };
    let setup = Setup {
        pd: matches!(source, HealthSource::Pd).then(|| Pd {
            role,
            wire: wire.clone(),
        }),
        epd_receive_enabled: matches!(source, HealthSource::Epd),
        ..Setup::default()
    };
    let scheduler = Arc::new(parking_lot::Mutex::new(new_scheduler(
        Tiers::DeviceOnly,
        role,
        1,
        &setup,
    )));
    let rank = usize::from(matches!(intake, Intake::NonOwner));
    let device = fake_device(Layout::Single, rank, &setup);
    let admitted = device.admitted.clone();
    let plans = device.plans.clone();
    let device_ops = device.device_ops.clone();
    let request = match source {
        HealthSource::Pd => disaggregated("checked-intake", 7, 8, 3),
        // Receiver health gates ordinary text requests too, with no staged images.
        HealthSource::Epd => request("checked-intake", 8, budget(3)),
    };
    let queue = Arc::new(Mutex::new(vec![EngineRequest::Add(Box::new(request))]));
    let frontend =
        (!matches!(intake, Intake::NoFrontend | Intake::NonOwner)).then(|| IntakeFrontend {
            queue: queue.clone(),
            fail_on_receive: matches!(intake, Intake::FailsDuring).then(|| failed.clone()),
        });
    let subsystems = match source {
        HealthSource::Pd => Subsystems {
            transfer: Some(Box::new(FakePeer {
                health_failure: Some(failed),
                role,
                rank,
                wire,
                deferred: false,
                tracked: Vec::new(),
            })),
            ..Subsystems::default()
        },
        HealthSource::Epd => Subsystems {
            embeddings: Some(Box::new(FakeReceiver {
                health_failure: Some(failed),
                rank,
                staged: Vec::new(),
                free: (0..8).collect(),
                awaiting: Vec::new(),
            })),
            ..Subsystems::default()
        },
    };
    let mut event_loop = EventLoop::new(
        scheduler.clone(),
        device,
        frontend,
        OutputProcessor::new(
            None,
            1,
            None,
            role,
            false,
            FinishLog {
                enabled: false,
                request_stats: false,
                ttft_percentage: 0,
            },
            false,
            None,
        ),
        loop_config(0, false, &setup),
        intake_ranks(matches!(intake, Intake::NonOwner)),
        subsystems,
    );
    let result = event_loop.round(false);
    // EventLoop holds the scheduler mutex between rounds, too.
    drop(event_loop);
    let remaining = queue.lock().unwrap().len();
    if matches!(intake, Intake::Healthy) {
        assert!(result.is_ok(), "{source:?}: {result:?}");
        assert_eq!(remaining, 0);
        assert_eq!(*admitted.lock().unwrap(), ["checked-intake"]);
    } else {
        let expected = match source {
            HealthSource::Pd => "PD intake failure",
            HealthSource::Epd => "EPD intake failure",
        };
        assert!(
            matches!(&result, Err(LoopError::Transfer(PdError::Peer(message))) if message == expected),
            "{source:?}, {intake:?}: {result:?}"
        );
        assert_eq!(
            remaining,
            usize::from(!matches!(intake, Intake::FailsDuring))
        );
        assert!(admitted.lock().unwrap().is_empty());
        assert!(scheduler.lock().request_token_size("checked-intake") < 0);
        assert!(plans.lock().unwrap().is_empty());
        assert!(device_ops.lock().unwrap().is_empty());
    }
}

#[test]
fn checked_intake_rejects_failure_before_consuming_frontend_queue() {
    for source in [HealthSource::Pd, HealthSource::Epd] {
        check_intake(source, Intake::FailedBefore);
    }
}

#[test]
fn checked_intake_rejects_failure_during_receive_before_admission() {
    for source in [HealthSource::Pd, HealthSource::Epd] {
        check_intake(source, Intake::FailsDuring);
        check_intake(source, Intake::Healthy);
    }
}

#[test]
fn checked_intake_checks_health_without_a_frontend_and_on_non_owner() {
    for source in [HealthSource::Pd, HealthSource::Epd] {
        check_intake(source, Intake::NoFrontend);
        check_intake(source, Intake::NonOwner);
    }
}
