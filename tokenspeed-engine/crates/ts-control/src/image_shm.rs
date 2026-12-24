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
    collections::{btree_map::Entry, BTreeMap},
    fs, io,
    path::Path,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, OnceLock,
    },
};

use ts_wire::{multimodal::IMAGE_SHM_PREFIX, EngineRequest, Modality, ShmTensorHandle};

const SHM_DIR: &str = "/dev/shm";
const ATTACHED_PREFIX: &str = "tsimg_attached_";

/// Count bytes using the torch dtype names carried by ShmTensorHandle.
/// Reject empty dimensions and products outside the signed tensor size range.
fn image_bytes(handle: &ShmTensorHandle) -> Option<u64> {
    let width: i64 = match handle.dtype.as_str() {
        "bool" | "uint8" | "int8" | "float8_e4m3fn" | "float8_e4m3fnuz" | "float8_e5m2"
        | "float8_e5m2fnuz" | "float8_e8m0fnu" => 1,
        "int16" | "uint16" | "float16" | "bfloat16" | "short" | "half" => 2,
        "int32" | "uint32" | "float32" | "complex32" | "int" | "float" | "chalf" => 4,
        "int64" | "uint64" | "float64" | "complex64" | "long" | "double" | "cfloat" => 8,
        "complex128" | "cdouble" => 16,
        _ => return None,
    };
    let size = handle.shape.iter().try_fold(width, |bytes, &dim| {
        if dim <= 0 {
            None
        } else {
            bytes.checked_mul(dim)
        }
    })?;
    u64::try_from(size).ok()
}

/// The receiver's links survive sender cancellation. On refusal or a dropped
/// admission the last owner removes them. After collective attachment Python's
/// ordinary consume/release path owns unlinking, including prefix-cache hits.
#[derive(Debug, Default, PartialEq)]
pub struct ImageClaim {
    // Each Add owns one receiver name per distinct producer name.
    links: BTreeMap<String, String>,
    attached: OnceLock<()>,
}

impl ImageClaim {
    /// All ranks have opened the segments and assumed cleanup responsibility.
    pub fn attached(&self) {
        let _ = self.attached.set(());
    }

    fn take(&mut self, handle: &mut ShmTensorHandle) -> io::Result<()> {
        static NEXT_LINK: AtomicU64 = AtomicU64::new(0);
        let bytes = image_bytes(handle).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "invalid image shape or dtype")
        })?;
        let root = Path::new(SHM_DIR);
        let name = match self.links.entry(handle.shm_name.clone()) {
            Entry::Occupied(link) => link.into_mut(),
            Entry::Vacant(link) => {
                let suffix = &link.key()[IMAGE_SHM_PREFIX.len()..];
                if suffix.len() != 32 || !suffix.bytes().all(|c| c.is_ascii_alphanumeric()) {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidInput,
                        "invalid image segment name",
                    ));
                }
                // Different Adds can outlive one another even when they refer
                // to the same source. The sender alone unlinks that source.
                let id = NEXT_LINK.fetch_add(1, Ordering::Relaxed);
                let name = format!("{ATTACHED_PREFIX}{}_{id}_{suffix}", std::process::id());
                fs::hard_link(root.join(link.key()), root.join(&name))?;
                link.insert(name)
            }
        };
        handle.shm_name.clone_from(name);
        // Validate every reference, including aliases with their own metadata.
        // The claim already owns the link if this check fails.
        let metadata = fs::symlink_metadata(root.join(name))?;
        if !metadata.is_file() || metadata.len() != bytes {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid image segment size or type",
            ));
        }
        Ok(())
    }
}

/// The encode wire transfers a POSIX segment to its consumers, including
/// legacy producers' custom names. After all ranks have opened a segment,
/// one rank unlinks it and a new publication can reuse the name.
#[derive(Debug)]
pub(crate) struct EncoderSegment {
    pub inode: u64,
    pub bytes: Option<u64>,
    name: String,
    disposable: bool,
}

impl EncoderSegment {
    pub(crate) fn inspect(handle: &ShmTensorHandle) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;

        let name = handle
            .shm_name
            .strip_prefix('/')
            .unwrap_or(&handle.shm_name);
        if name.is_empty() || name.contains('/') || matches!(name, "." | "..") {
            return None;
        }
        let meta = fs::symlink_metadata(Path::new(SHM_DIR).join(name)).ok()?;
        if !meta.is_file() {
            return None;
        }
        let bytes = image_bytes(handle).filter(|&size| meta.len() == size);
        // Legacy producers may grant read access to peers. Only accept
        // custom names for cleanup when the tensor fills the segment.
        let published = name.strip_prefix("psm_").is_some_and(|suffix| {
            suffix.len() == 8 && suffix.bytes().all(|c| c.is_ascii_hexdigit())
        });
        let mode = meta.mode() & 0o777;
        let disposable = !name.starts_with(IMAGE_SHM_PREFIX)
            && !name.starts_with(ATTACHED_PREFIX)
            && !name.starts_with("sem.")
            && meta.nlink() == 1
            && ((published && mode == 0o600) || (bytes.is_some() && mode & !0o044 == 0o600));
        Some(Self {
            inode: meta.ino(),
            bytes,
            name: name.to_owned(),
            disposable,
        })
    }

    /// A refused input never reaches the Python consumers. The name
    /// might already refer to a subsequent publication.
    pub(crate) fn discard(self) {
        use std::os::unix::fs::MetadataExt;

        let path = Path::new(SHM_DIR).join(self.name);
        if self.disposable && fs::symlink_metadata(&path).is_ok_and(|m| m.ino() == self.inode) {
            unlink(&path);
        }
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
            for name in self.links.values() {
                unlink(&Path::new(SHM_DIR).join(name));
            }
        }
    }
}

// Use the round's message index, not rid: a duplicate must not steal the
// first request's links. Relaying preserves this order.
pub(crate) type Claims = BTreeMap<usize, Arc<ImageClaim>>;

pub(crate) fn claim_images(messages: &mut [EngineRequest], enabled: bool) -> Claims {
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
            if !handle.shm_name.starts_with(IMAGE_SHM_PREFIX) {
                continue;
            }
            if !enabled {
                request.validation_error = Some("image SHM handoff is disabled".into());
                break;
            }
            if item.modality != Modality::Image || item.feature.is_some() {
                request.validation_error = Some("invalid shared image item".into());
                break;
            }
            if let Err(error) = claim.take(handle) {
                // Ingress logs the refusal with the request id on each rank.
                request.validation_error = Some(format!(
                    "cannot claim shared image ({:?}): {error}",
                    error.kind()
                ));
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
    use std::{io::Write, path::PathBuf};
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

    fn request(message: &EngineRequest) -> &TokenizedGenerateReqInput {
        let EngineRequest::Add(req) = message else {
            panic!()
        };
        req
    }

    fn segment(message: &EngineRequest, index: usize) -> PathBuf {
        let item = &request(message)
            .multimodal_inputs
            .as_ref()
            .unwrap()
            .mm_items[index];
        Path::new("/dev/shm").join(&item.feature_shm.as_ref().unwrap().shm_name)
    }

    #[test]
    fn sender_drop_does_not_race_attach_and_refusal_reclaims_the_claim() {
        let first = publish();
        let second = publish();
        let mut messages = [add(&[&first]), add(&[&second])];
        let mut claims = claim_images(&mut messages, true);
        // The producer is still responsible for deleting both source names.
        first.close().unwrap();
        second.close().unwrap();
        let accepted = claims.remove(&0).unwrap();
        drop(claims); // Duplicate rid refused, independently of the first.
        assert!(!segment(&messages[1], 0).exists());
        let name = segment(&messages[0], 0);
        assert_eq!(fs::read(&name).unwrap(), [0x80, 0x3f]);
        accepted.attached();
        drop(accepted);
        assert_eq!(fs::read(&name).unwrap(), [0x80, 0x3f]);
        fs::remove_file(name).unwrap(); // Consumer release.
    }

    #[test]
    fn disabled_handoff_refuses_reserved_names_and_leaves_legacy_handles_alone() {
        let source = publish();
        let mut legacy = add(&[&source]);
        let EngineRequest::Add(req) = &mut legacy else {
            panic!()
        };
        let item = &mut req.multimodal_inputs.as_mut().unwrap().mm_items[0];
        item.feature_shm.as_mut().unwrap().shm_name = "psm_legacy".into();
        let mut messages = [add(&[&source]), legacy.clone()];
        assert!(claim_images(&mut messages, false).is_empty());
        assert!(request(&messages[0]).validation_error.is_some());
        assert_eq!(segment(&messages[0], 0), source.to_path_buf());
        assert!(source.exists());
        assert_eq!(messages[1], legacy);
    }

    #[test]
    fn wrong_byte_count_refuses_only_the_bad_add_and_unwinds_its_links() {
        for bytes in [0, 1, 3] {
            let first = publish();
            let malformed = publish();
            fs::File::options()
                .write(true)
                .open(&malformed)
                .unwrap()
                .set_len(bytes)
                .unwrap();
            let valid = publish();
            let mut messages = [add(&[&first, &malformed]), add(&[&valid])];
            let claims = claim_images(&mut messages, true);
            assert!(request(&messages[0]).validation_error.is_some());
            assert!(!claims.contains_key(&0));
            for index in 0..2 {
                assert!(!segment(&messages[0], index).exists());
            }
            assert!(request(&messages[1]).validation_error.is_none());
            assert_eq!(fs::read(segment(&messages[1], 0)).unwrap(), [0x80, 0x3f]);
            assert!(claims.contains_key(&1));
            assert!(first.exists() && malformed.exists() && valid.exists());
        }
    }

    #[test]
    fn repeated_handles_share_a_link_only_within_the_same_add() {
        let source = publish();
        let mut messages = [add(&[&source, &source]), add(&[&source])];
        let mut claims = claim_images(&mut messages, true);
        assert!(messages
            .iter()
            .all(|m| request(m).validation_error.is_none()));
        let name = segment(&messages[0], 0);
        let other = segment(&messages[1], 0);
        assert_eq!(name, segment(&messages[0], 1));
        assert_ne!(name, other);
        source.close().unwrap();
        assert_eq!(fs::read(&name).unwrap(), [0x80, 0x3f]);
        drop(claims.remove(&0));
        assert!(!name.exists());
        assert_eq!(fs::read(&other).unwrap(), [0x80, 0x3f]);
        drop(claims);
        assert!(!other.exists());
    }

    #[test]
    fn multidimensional_images_use_the_declared_element_width() {
        for (dtype, width) in [
            ("uint8", 1),
            ("float16", 2),
            ("bfloat16", 2),
            ("float32", 4),
            ("float64", 8),
            ("complex128", 16),
        ] {
            let source = publish();
            let data = vec![42; 2 * 3 * width];
            fs::write(&source, &data).unwrap();
            let mut messages = [add(&[&source])];
            let EngineRequest::Add(req) = &mut messages[0] else {
                panic!()
            };
            let item = &mut req.multimodal_inputs.as_mut().unwrap().mm_items[0];
            let handle = item.feature_shm.as_mut().unwrap();
            handle.shape = vec![2, 3];
            handle.dtype = dtype.into();
            let claims = claim_images(&mut messages, true);
            assert!(request(&messages[0]).validation_error.is_none());
            source.close().unwrap();
            let path = segment(&messages[0], 0);
            assert_eq!(fs::read(&path).unwrap(), data);
            drop(claims);
            assert!(!path.exists());
        }
    }

    #[test]
    fn every_reference_must_have_a_valid_size() {
        for (shape, dtype) in [
            (vec![0], "bfloat16"),
            (vec![-1], "bfloat16"),
            (vec![i64::MAX, 2], "bfloat16"),
            (vec![i64::MAX, 2], "uint8"),
            (vec![2], "bfloat16"),
            (vec![1], "float32"),
            (vec![1], "unknown"),
        ] {
            let source = publish();
            let mut messages = [add(&[&source, &source])];
            let EngineRequest::Add(req) = &mut messages[0] else {
                panic!()
            };
            let item = &mut req.multimodal_inputs.as_mut().unwrap().mm_items[1];
            let handle = item.feature_shm.as_mut().unwrap();
            handle.shape = shape;
            handle.dtype = dtype.into();
            assert!(claim_images(&mut messages, true).is_empty());
            assert!(request(&messages[0]).validation_error.is_some());
            assert!(!segment(&messages[0], 0).exists());
            assert!(source.exists());
        }
    }

    #[test]
    fn cancelled_second_image_refuses_whole_add_and_unwinds_first_link() {
        let first = publish();
        let second = publish();
        let mut messages = [add(&[&first, &second])];
        drop(second);
        assert!(claim_images(&mut messages, true).is_empty());
        assert!(!segment(&messages[0], 0).exists());
        let EngineRequest::Add(req) = &messages[0] else {
            panic!()
        };
        assert!(req.validation_error.is_some());
    }

    #[test]
    fn read_ahead_relays_the_name_and_keeps_ownership_on_the_first_member() {
        use crate::relay::{ForwardWaitAction, RoundInputs};
        let sender = publish();
        let inputs = RoundInputs::local(false, vec![add(&[&sender])], Vec::new(), true);
        let action = ForwardWaitAction::CommitWithNextInputs(inputs);
        let peer = ForwardWaitAction::decode(&action.encode()).unwrap();
        drop(sender);
        let ForwardWaitAction::CommitWithNextInputs(peer) = peer else {
            panic!()
        };
        let path = segment(&peer.messages[0], 0);
        drop(peer);
        assert_eq!(fs::read(&path).unwrap(), [0x80, 0x3f]);
        drop(action);
        assert!(!path.exists());
    }

    #[test]
    fn failed_forward_queue_releases_only_after_the_last_admission_copy() {
        let source = publish();
        let mut messages = [add(&[&source])];
        let claims = claim_images(&mut messages, true);
        let queued = claims[&0].clone();
        drop(claims);
        assert!(segment(&messages[0], 0).exists());
        drop(queued);
        assert!(!segment(&messages[0], 0).exists());
    }
}
