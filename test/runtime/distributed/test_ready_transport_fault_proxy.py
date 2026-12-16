# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""Exercise the fault proxy against an owned CPU native ABI fixture.

These tests validate interception ordering and lifetime, not RDMA or GPU work.
The two-host script separately requires the real Mooncake library and GPU trace.
"""

import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
from test.runtime.distributed.test_ready_transport_fault import fault_events

import pytest

FIXTURE = r"""
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <pthread.h>
int ts_mooncake_abi_version(void) { return 97; }
void fixture_thread(const char *name) {
#ifdef __APPLE__
    pthread_setname_np(name);
#else
    pthread_setname_np(pthread_self(), name);
#endif
}
int ts_mooncake_write(void *engine, const char *session, const uint64_t *a,
                     const uint64_t *b, const uint64_t *size, size_t count) {
    (void)engine; (void)session;
    FILE *out = fopen(getenv("TS_READY_FIXTURE_COPIED"), "wb");
    if (!out) abort();
    for (size_t i = 0; i < count; ++i) {
        memcpy((void *)(uintptr_t)b[i], (void *)(uintptr_t)a[i], size[i]);
        fwrite((void *)(uintptr_t)b[i], 1, size[i], out);
    }
    fclose(out);
    return 0;
}
int ts_mooncake_write_pages(void *engine, const char *session, const int64_t *a,
        const int64_t *b, size_t count, const int64_t *fields, size_t field_count,
        size_t batch) {
    (void)batch;
    for (size_t f = 0; f < field_count; ++f) {
        for (size_t i = 0; i < count; ++i) {
            uint64_t src = fields[f*5] + a[i]*fields[f*5+1];
            uint64_t dst = fields[f*5+2] + b[i]*fields[f*5+3];
            uint64_t size = fields[f*5+4];
            ts_mooncake_write(engine, session, &src, &dst, &size, 1);
        }
    }
    return 0;
}

"""

CHILD = r"""
import ctypes, json, os
from pathlib import Path
real = ctypes.CDLL(os.environ["TS_READY_REAL_LIBRARY"])
real.fixture_thread.argtypes = [ctypes.c_char_p]
real.fixture_thread(os.environ["FIXTURE_THREAD"].encode())
proxy = ctypes.CDLL(os.environ["TOKENSPEED_MOONCAKE_LIBRARY"])
assert proxy.ts_mooncake_abi_version() == 97
source = ctypes.create_string_buffer(b"real-native-bytes")
destination = ctypes.create_string_buffer(len(source))
vector = ctypes.c_uint64 * 1
proxy.ts_mooncake_write.argtypes = [ctypes.c_void_p, ctypes.c_char_p,
    ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ctypes.POINTER(ctypes.c_uint64), ctypes.c_size_t]
rc = proxy.ts_mooncake_write(None, b"owned-peer", vector(ctypes.addressof(source)),
    vector(ctypes.addressof(destination)), vector(len(source)), 1)
assert destination.raw == source.raw
Path(os.environ["FIXTURE_RESULT"]).write_text(json.dumps({"rc": rc}))
"""


@pytest.fixture(scope="module")
def libraries(tmp_path_factory):
    root = tmp_path_factory.mktemp("ready-fault-native")
    real = root / "real.c"
    real.write_text(FIXTURE)
    shared = "-dynamiclib" if platform.system() == "Darwin" else "-shared"
    paths = []
    for source in (real, Path(__file__).with_name("ready_transport_fault.c")):
        library = root / f"{source.stem}.so"
        command = [
            "cc",
            shared,
            "-fPIC",
            "-O2",
            "-std=c11",
            str(source),
            "-o",
            str(library),
            "-pthread",
        ]
        if platform.system() != "Darwin":
            command.append("-ldl")
        subprocess.run(command, check=True, capture_output=True, text=True, timeout=30)
        paths.append(library)
    return paths


@pytest.mark.parametrize(
    "mode,thread,expected",
    [
        ("off", "ts-ready-write", 0),
        ("hold-success", "ts-ready-write", 0),
        ("error-after-success", "ts-ready-write", -5),
        ("error-after-success", "ts-pd-copy", 0),
    ],
)
def test_proxy_runs_native_copy_before_holding_or_injecting_error(
    tmp_path, libraries, mode, thread, expected
):
    real, proxy = libraries
    copied, result = tmp_path / "copied", tmp_path / "result.json"
    env = dict(
        os.environ,
        TS_READY_REAL_LIBRARY=str(real),
        TOKENSPEED_MOONCAKE_LIBRARY=str(proxy),
        TS_READY_FAULT_MODE=mode,
        TS_READY_FAULT_ROOT=str(tmp_path),
        TS_READY_FAULT_MAX_WAIT_S="10",
        TS_READY_FIXTURE_COPIED=str(copied),
        FIXTURE_RESULT=str(result),
        FIXTURE_THREAD=thread,
    )
    process = subprocess.Popen(
        [sys.executable, "-c", CHILD],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        if mode == "hold-success":
            end = time.monotonic() + 5
            while not fault_events(tmp_path):
                assert process.poll() is None
                assert time.monotonic() < end
                time.sleep(0.01)
            assert copied.read_bytes() == b"real-native-bytes\0"
            assert not result.exists()
            assert process.poll() is None
            (tmp_path / "release").touch()
        stdout, stderr = process.communicate(timeout=10)
        assert process.returncode == 0, (stdout, stderr)
        assert copied.read_bytes() == b"real-native-bytes\0"
        assert json.loads(result.read_text())["rc"] == expected
        events = fault_events(tmp_path)
        if mode == "off" or thread != "ts-ready-write":
            assert events == []
        else:
            assert [event["stage"] for event in events] == [
                "real_write_returned",
                "released" if mode == "hold-success" else "injected_error",
            ]
            assert all(event["real_rc"] == 0 for event in events)
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()


PARTIAL_CHILD = r"""
import ctypes, json, os
from pathlib import Path
real = ctypes.CDLL(os.environ["TS_READY_REAL_LIBRARY"])
real.fixture_thread.argtypes = [ctypes.c_char_p]
real.fixture_thread(os.environ["FIXTURE_THREAD"].encode())
proxy = ctypes.CDLL(os.environ["TOKENSPEED_MOONCAKE_LIBRARY"])
source = ctypes.create_string_buffer(bytes(range(64)))
destination = ctypes.create_string_buffer(b"?" * len(source))
U = ctypes.c_uint64
I = ctypes.c_int64
shape = os.environ["FIXTURE_SHAPE"]
size = int(os.environ["FIXTURE_SIZE"])
if shape == "pages":
    write = proxy.ts_mooncake_write_pages
    write.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(I),
        ctypes.POINTER(I), ctypes.c_size_t, ctypes.POINTER(I), ctypes.c_size_t,
        ctypes.c_size_t]
    pages = (I * 2)(0, 1)
    fields = (I * 10)(ctypes.addressof(source),16,ctypes.addressof(destination),16,size,
        ctypes.addressof(source)+32,16,ctypes.addressof(destination)+32,16,size)
    args = (None,b"owned-peer",pages,pages,2,fields,2,4)
    requested = size*4
    offsets = [0,16,32,48]
else:
    write = proxy.ts_mooncake_write
    write.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(U),
        ctypes.POINTER(U), ctypes.POINTER(U), ctypes.c_size_t]
    count = 1 if shape == "single" else 2
    sources = (U * count)(*[ctypes.addressof(source)+i*16 for i in range(count)])
    destinations = (U * count)(*[ctypes.addressof(destination)+i*16 for i in range(count)])
    sizes = (U * count)(*[size]*count)
    args = (None,b"owned-peer",sources,destinations,sizes,count)
    requested = count*size
    offsets = [i*16 for i in range(count)]
rc = write(*args)
expected = bytearray(b"?" * len(source) + b"\0")
intercept = os.environ["FIXTURE_THREAD"] == "ts-ready-write"
if intercept and requested < 2:
    assert rc == -22, rc
    assert not Path(os.environ["TS_READY_FIXTURE_COPIED"]).exists()
    copied = 0
else:
    copied = max(1,size//2) if intercept else requested
    assert rc == (-5 if intercept else 0), rc
    for start in ([0] if intercept else offsets):
        n = copied if intercept else size
        expected[start:start+n] = source.raw[start:start+n]
assert destination.raw == bytes(expected), (destination.raw,bytes(expected))
# A later call on the same thread must pass through completely.
if requested >= 2:
    assert write(*args) == 0
    for start in offsets:
        expected[start:start+size] = source.raw[start:start+size]
    assert destination.raw == bytes(expected)
Path(os.environ["FIXTURE_RESULT"]).write_text(json.dumps({"requested":requested,"copied":copied}))
"""


@pytest.mark.parametrize(
    "shape,size,thread",
    [
        (shape, size, thread)
        for shape, size in [
            ("spans", 8),
            ("pages", 8),
            ("single", 8),
            ("spans", 1),
            ("single", 1),
            ("single", 0),
        ]
        for thread in ("ts-ready-write", "ts-pd-copy")
        if size or thread == "ts-ready-write"
    ],
)
def test_partial_proxy_changes_only_a_nonempty_strict_subset(
    tmp_path, libraries, shape, size, thread
):
    real, proxy = libraries
    result = tmp_path / "result.json"
    env = dict(
        os.environ,
        TS_READY_REAL_LIBRARY=str(real),
        TOKENSPEED_MOONCAKE_LIBRARY=str(proxy),
        TS_READY_FAULT_MODE="partial-write-error",
        TS_READY_FAULT_ROOT=str(tmp_path),
        TS_READY_FIXTURE_COPIED=str(tmp_path / "copied"),
        FIXTURE_RESULT=str(result),
        FIXTURE_THREAD=thread,
        FIXTURE_SHAPE=shape,
        FIXTURE_SIZE=str(size),
    )
    child = subprocess.run(
        [sys.executable, "-c", PARTIAL_CHILD],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert child.returncode == 0, (child.stdout, child.stderr)
    measured = json.loads(result.read_text())
    events = fault_events(tmp_path)
    if thread != "ts-ready-write":
        assert events == []
    elif measured["requested"] < 2:
        assert [e["stage"] for e in events] == ["partial_invalid"]
    else:
        assert [e["stage"] for e in events] == [
            "real_partial_write_returned",
            "injected_error",
        ]
        for event in events:
            assert event["real_rc"] == 0
            assert event["requested_bytes"] == measured["requested"]
            assert event["copied_bytes"] == measured["copied"]
            assert (
                event["unsubmitted_bytes"]
                == measured["requested"] - measured["copied"]
                > 0
            )


@pytest.mark.parametrize("shape", ["spans", "pages"])
def test_partial_proxy_rejects_byte_count_overflow_without_native_write(
    tmp_path, libraries, shape
):
    real, proxy = libraries
    code = PARTIAL_CHILD[: PARTIAL_CHILD.index("source =")]
    code += r"""
U, I = ctypes.c_uint64, ctypes.c_int64
if os.environ['FIXTURE_SHAPE'] == 'spans':
    call = proxy.ts_mooncake_write
    call.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(U), ctypes.POINTER(U), ctypes.POINTER(U), ctypes.c_size_t]
    rc = call(None,b'owned-peer',(U*2)(0,0),(U*2)(0,0),(U*2)((1<<64)-1,1),2)
else:
    call = proxy.ts_mooncake_write_pages
    call.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.POINTER(I), ctypes.POINTER(I), ctypes.c_size_t, ctypes.POINTER(I), ctypes.c_size_t, ctypes.c_size_t]
    rc = call(None,b'owned-peer',(I*3)(0,1,2),(I*3)(0,1,2),3,(I*5)(0,1,0,1,(1<<63)-1),1,1)
assert rc == -22, rc
assert not Path(os.environ['TS_READY_FIXTURE_COPIED']).exists()
"""
    env = dict(
        os.environ,
        TS_READY_REAL_LIBRARY=str(real),
        TOKENSPEED_MOONCAKE_LIBRARY=str(proxy),
        TS_READY_FAULT_MODE="partial-write-error",
        TS_READY_FAULT_ROOT=str(tmp_path),
        TS_READY_FIXTURE_COPIED=str(tmp_path / "copied"),
        FIXTURE_THREAD="ts-ready-write",
        FIXTURE_SHAPE=shape,
    )
    child = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert child.returncode == 0, (child.stdout, child.stderr)
    assert [e["stage"] for e in fault_events(tmp_path)] == ["partial_invalid"]
