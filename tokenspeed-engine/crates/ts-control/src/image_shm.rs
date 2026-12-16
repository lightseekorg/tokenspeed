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

//! Receive producer-owned POSIX image tensors without racing cancellation.

use std::{
    collections::BTreeMap,
    fs, io,
    path::{Path, PathBuf},
    sync::{Arc, OnceLock},
};

use ts_wire::{multimodal::IMAGE_SHM_PREFIX, EngineRequest, Modality, ShmTensorHandle};

/// The receiver's links survive sender cancellation. On refusal or a dropped
/// admission the last owner removes them. After collective attachment Python's
/// ordinary consume/release path owns unlinking, including prefix-cache hits.
#[derive(Debug, Default, PartialEq)]
pub struct ImageClaim {
    links: Vec<PathBuf>,
    attached: OnceLock<()>,
}

impl ImageClaim {
    /// All ranks have opened the segments and assumed cleanup responsibility.
    pub fn attached(&self) {
        let _ = self.attached.set(());
    }

    fn take(&mut self, handle: &mut ShmTensorHandle, suffix: &str) -> io::Result<()> {
        if suffix.len() != 32 || !suffix.bytes().all(|c| c.is_ascii_alphanumeric()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid image segment name",
            ));
        }
        let root = Path::new("/dev/shm");
        let source = root.join(&handle.shm_name);
        let name = format!("tsimg_attached_{suffix}");
        let destination = root.join(&name);
        // Create without replacing an existing file. Either this wins and the
        // receiver owns a second name, or cancellation has removed the source.
        fs::hard_link(&source, &destination)?;
        self.links.push(destination.clone());
        if !fs::symlink_metadata(&destination)?.is_file() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid image segment",
            ));
        }
        unlink(&source);
        handle.shm_name = name;
        Ok(())
    }
}

fn unlink(path: &Path) {
    if let Err(error) = fs::remove_file(path) {
        if error.kind() != io::ErrorKind::NotFound {
            tracing::warn!(%error, "could not unlink image shared memory");
        }
    }
}

impl Drop for ImageClaim {
    fn drop(&mut self) {
        if self.attached.get().is_none() {
            for path in &self.links {
                unlink(path);
            }
        }
    }
}

// Use the round's message index, not rid: a duplicate must not steal the
// first request's links. Relaying preserves this order.
pub(crate) type Claims = BTreeMap<usize, Arc<ImageClaim>>;

pub(crate) fn claim_images(messages: &mut [EngineRequest]) -> Claims {
    let mut claims = Claims::new();
    for (index, message) in messages.iter_mut().enumerate() {
        let EngineRequest::Add(request) = message else {
            continue;
        };
        let Some(inputs) = &mut request.multimodal_inputs else {
            continue;
        };
        let mut claim = ImageClaim::default();
        for item in &mut inputs.mm_items {
            let Some(handle) = &mut item.feature_shm else {
                continue;
            };
            let Some(suffix) = handle.shm_name.strip_prefix(IMAGE_SHM_PREFIX) else {
                continue;
            };
            let suffix = suffix.to_owned();
            if item.modality != Modality::Image
                || item.feature.is_some()
                || claim.take(handle, &suffix).is_err()
            {
                // Do not let an abandoned Add reach the collective attach.
                request.validation_error = Some("image shared memory is unavailable".into());
                break;
            }
        }
        if !claim.links.is_empty() && request.validation_error.is_none() {
            claims.insert(index, Arc::new(claim));
        }
    }
    claims
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::{Builder, TempPath};
    use ts_wire::{MultimodalDataItem, MultimodalInputs, TokenizedGenerateReqInput};

    fn publish() -> TempPath {
        let mut file = Builder::new()
            .prefix(IMAGE_SHM_PREFIX)
            .rand_bytes(32)
            .tempfile_in("/dev/shm")
            .unwrap();
        file.write_all(&[0x80, 0x3f]).unwrap();
        file.into_temp_path()
    }

    fn add(paths: &[&TempPath]) -> EngineRequest {
        let mm_items = paths
            .iter()
            .map(|p| MultimodalDataItem {
                modality: Modality::Image,
                hash: None,
                pad_value: None,
                offsets: None,
                feature: None,
                feature_shm: Some(ShmTensorHandle {
                    shm_name: p.file_name().unwrap().to_str().unwrap().to_owned(),
                    shape: vec![1],
                    dtype: "bfloat16".into(),
                }),
                model_specific_data: Default::default(),
                encoded: None,
                encoded_deepstack: None,
                encode_handshake: None,
            })
            .collect();
        EngineRequest::Add(Box::new(TokenizedGenerateReqInput {
            multimodal_inputs: Some(MultimodalInputs {
                mm_items,
                im_token_id: None,
                video_token_id: None,
                mrope_positions: None,
                mrope_position_delta: None,
                mrope_position_delta_scalar: None,
                mrope_position_delta_repeated_cache: None,
            }),
            ..TokenizedGenerateReqInput::new("image", Default::default())
        }))
    }

    fn segment(message: &EngineRequest) -> PathBuf {
        let EngineRequest::Add(req) = message else {
            panic!()
        };
        let item = &req.multimodal_inputs.as_ref().unwrap().mm_items[0];
        Path::new("/dev/shm").join(&item.feature_shm.as_ref().unwrap().shm_name)
    }

    #[test]
    fn sender_drop_does_not_race_attach_and_refusal_reclaims_the_claim() {
        let first = publish();
        let second = publish();
        let mut messages = [add(&[&first]), add(&[&second])];
        let mut claims = claim_images(&mut messages);
        assert!(!first.exists() && !second.exists());
        drop((first, second));
        let accepted = claims.remove(&0).unwrap();
        drop(claims); // Duplicate rid refused, independently of the first.
        assert!(!segment(&messages[1]).exists());
        let name = segment(&messages[0]);
        assert_eq!(fs::read(&name).unwrap(), [0x80, 0x3f]);
        accepted.attached();
        drop(accepted);
        assert_eq!(fs::read(&name).unwrap(), [0x80, 0x3f]);
        fs::remove_file(name).unwrap(); // Consumer release.
    }

    #[test]
    fn cancelled_second_image_refuses_whole_add_and_unwinds_first_link() {
        let first = publish();
        let second = publish();
        let mut messages = [add(&[&first, &second])];
        drop(second);
        assert!(claim_images(&mut messages).is_empty());
        assert!(!segment(&messages[0]).exists());
        let EngineRequest::Add(req) = &messages[0] else {
            panic!()
        };
        assert!(req.validation_error.is_some());
    }

    #[test]
    fn read_ahead_relays_the_name_and_keeps_ownership_on_the_first_member() {
        use crate::relay::{ForwardWaitAction, RoundInputs};
        let sender = publish();
        let inputs = RoundInputs::local(false, vec![add(&[&sender])], Vec::new());
        let action = ForwardWaitAction::CommitWithNextInputs(inputs);
        let peer = ForwardWaitAction::decode(&action.encode()).unwrap();
        drop(sender);
        let ForwardWaitAction::CommitWithNextInputs(peer) = peer else {
            panic!()
        };
        let path = segment(&peer.messages[0]);
        drop(peer);
        assert_eq!(fs::read(&path).unwrap(), [0x80, 0x3f]);
        drop(action);
        assert!(!path.exists());
    }

    #[test]
    fn failed_forward_queue_releases_only_after_the_last_admission_copy() {
        let source = publish();
        let mut messages = [add(&[&source])];
        let claims = claim_images(&mut messages);
        let queued = claims[&0].clone();
        drop(claims);
        assert!(segment(&messages[0]).exists());
        drop(queued);
        assert!(!segment(&messages[0]).exists());
    }
}
