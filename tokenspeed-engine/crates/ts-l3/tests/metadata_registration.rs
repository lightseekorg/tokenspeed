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

//! Exercise real L3 metadata ownership with only the native SDK replaced.

use std::{fs, path::PathBuf, process::Command, sync::Arc, thread};
use ts_l3::{mooncake::MooncakeStore, HostBuffer, Store};
use ts_mooncake::store::StoreSetup;

struct NativeLibrary(PathBuf);
impl Drop for NativeLibrary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn metadata_is_registered_before_background_io() {
    let directory = std::env::temp_dir().join(format!("ts-l3-context-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let fixture = NativeLibrary(directory);
    let source = fixture.0.join("context_store.c");
    fs::write(&source, include_str!("context_store.c")).unwrap();
    let library = fixture.0.join("libcontext_store.so");
    let output = Command::new("cc")
        .args(["-shared", "-fPIC", "-pthread", "-o"])
        .arg(&library)
        .arg(&source)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let setup = StoreSetup {
        local_hostname: "127.0.0.1".into(),
        metadata_server: "P2PHANDSHAKE".into(),
        global_segment_size: 0,
        local_buffer_size: 0,
        protocol: "ascend".into(),
        device_name: String::new(),
        master_server_address: "127.0.0.1:1".into(),
        tenant_id: "default".into(),
    };
    let store = Arc::new(
        MooncakeStore::connect(&library, &setup, HostBuffer { base: 0, len: 0 }, 1, None).unwrap(),
    );
    let background = Arc::clone(&store);
    thread::spawn(move || {
        assert_eq!(background.metadata_get("layout").unwrap(), None);
        background
            .metadata_put("layout", b"complete layout")
            .unwrap();
        assert_eq!(
            background.metadata_get("layout").unwrap().as_deref(),
            Some(b"complete layout".as_slice())
        );
        assert!(background.metadata_retired());
    })
    .join()
    .unwrap();
    store.close();
    assert!(store.metadata_get("layout").is_err());
}
