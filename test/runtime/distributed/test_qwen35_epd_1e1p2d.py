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

"""
Qwen3.5-VL EPD (1-encode-1-prefill-2-decode) disaggregation smoke test.

Runs nvidia/Qwen3.5-122B-A10B-NVFP4 by default (override via MODEL) on a 4-GPU
1E-1P-2D layout: 1 encode + 1 prefill + 2 independent decode instances, all
TP1, with the gateway round-robining requests across the two decode workers.
Launches the EPD serve script (encode + prefill + decode workers behind the SMG
gateway) and validates that the vision path works end to end via the
/v1/chat/completions API: it posts a self-contained image (rendered with PIL, no
network fixture) plus a prompt and asserts the model reads it correctly: a
functional gate that the encode->prefill->decode embedding transfer does not
silently corrupt the image.
The smoke requests disable thinking explicitly so their 32-token budget tests
the vision result instead of reasoning length; the OCRBench eval remains native-think.

The encode worker serves with a small VRAM (L1) embedding cache and a host-DRAM
(L2) tier, so a second pass over more images than L1 holds must be answered from
L2: ``test_l2_embedding_reuse`` checks the encoder's cache counters and that the
reloaded embeddings still give the same answers. The OCRBench eval keeps the
default cache settings.

Usage:
    pytest test/runtime/distributed/test_qwen35_epd_1e1p2d.py -v -s
"""

import base64
import io
import os
import subprocess
import sys
import threading
import time

import pytest
import requests
from PIL import Image, ImageDraw, ImageFont

SERVE_SCRIPT = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "ci_system",
    "serve_qwen35_122b_nvfp4_epd_1e1p2d.sh",
)
LB_PORT = int(os.environ.get("LB_PORT", "19345"))
MODEL = os.environ.get("MODEL", "nvidia/Qwen3.5-122B-A10B-NVFP4")
SERVED_MODEL_NAME = os.environ.get("SERVED_MODEL_NAME", MODEL)
STARTUP_TIMEOUT = int(os.environ.get("EPD_STARTUP_TIMEOUT", "7200"))
LOG_DIR = os.environ.get("EPD_CI_LOG_DIR", ".ci-artifacts/epd-qwen35-122b-1e1p2d")
ENCODE_METRICS_PORT = int(os.environ.get("ENCODE_METRICS_PORT", "29081"))

# One 512x256 test image is 128 vision tokens of 3072 bf16 values, 0.75 MiB
# (2 MiB once the cache rounds entries to whole pages). A 4 MiB L1 holds at most
# five of them, fewer than L2_IMAGE_COUNT, so replaying the images in the same
# order misses L1 every time (LRU) and each hit must come from L2. 64 MiB of L2
# holds them all.
L1_CACHE_MB = 4
L2_CACHE_MB = 64
L2_NUMBERS = ["17", "23", "38", "46", "59", "61", "74", "85"]
L2_IMAGE_COUNT = len(L2_NUMBERS)


def _truetype_font(size: int):
    """A large TrueType face if the runner ships one, else None (the caller then
    renders with the bitmap default and upscales so glyphs stay legible)."""
    for path in (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return None


def _image_data_uri(text: str, *, bg: str, fg: str = "black") -> str:
    """Render ``text`` centered on a solid ``bg`` canvas and return it as an
    OpenAI ``data:image/png;base64,...`` URI. Big, high-contrast glyphs so the
    smoke test exercises the real vision path without depending on a hosted
    fixture (CI has no guaranteed network)."""
    w, h = 512, 256
    font = _truetype_font(160)
    if font is not None:
        img = Image.new("RGB", (w, h), bg)
        draw = ImageDraw.Draw(img)
        box = draw.textbbox((0, 0), text, font=font)
        tw, th = box[2] - box[0], box[3] - box[1]
        draw.text(
            ((w - tw) / 2 - box[0], (h - th) / 2 - box[1]), text, fill=fg, font=font
        )
    else:
        # No TrueType face: draw with the tiny bitmap default, then upscale 8x
        # with nearest-neighbor so the glyphs are big and blocky but legible.
        small = Image.new("RGB", (w // 8, h // 8), bg)
        ImageDraw.Draw(small).text((4, 6), text, fill=fg)
        img = small.resize((w, h), Image.NEAREST)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


# (image, prompt, expected-substring) -- expected is matched case-insensitively.
QUALITY_CHECKS = [
    {
        "image": _image_data_uri("STOP", bg="red", fg="white"),
        "prompt": "What is the background color of this image? Answer in one word.",
        "expected": "red",
        "max_tokens": 32,
    },
    {
        "image": _image_data_uri("42", bg="white", fg="black"),
        "prompt": "What number is written in this image? Reply with digits only.",
        "expected": "42",
        "max_tokens": 32,
    },
    {
        "image": _image_data_uri("CAT", bg="white", fg="black"),
        "prompt": "What single word is written in this image? Reply with just the word.",
        "expected": "cat",
        "max_tokens": 32,
    },
]


def _wait_for_server(proc: subprocess.Popen, port: int, timeout: int) -> bool:
    base = f"http://127.0.0.1:{port}"
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            return False
        try:
            # Ready once every engine registered with the gateway; require a
            # real model list too, so a port squatter cannot fake readiness.
            ready = requests.get(f"{base}/readiness", timeout=5)
            models = requests.get(f"{base}/v1/models", timeout=5)
            if (
                ready.status_code == 200
                and models.status_code == 200
                and "data" in models.json()
            ):
                return True
        except Exception:
            pass
        time.sleep(10)
    return False


def _chat(port: int, image: str, prompt: str, max_tokens=32, temperature=0):
    resp = requests.post(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        json={
            "model": SERVED_MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image}},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        timeout=300,
    )
    resp.raise_for_status()
    return resp.json()


def _encoder_cache_counters(port: int) -> tuple[float, float]:
    """``(lookups, hits)`` summed over label sets from the encode worker's
    Prometheus endpoint."""
    resp = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=10)
    resp.raise_for_status()
    totals = {"lookups": 0.0, "hits": 0.0}
    for line in resp.text.splitlines():
        if line.startswith("#"):
            continue
        for kind in totals:
            name = f"tokenspeed:encoder_cache_{kind}"
            metric = line.split("{", 1)[0].split(" ", 1)[0]
            if metric in (name, f"{name}_total"):
                totals[kind] += float(line.rsplit(" ", 1)[1])
    return totals["lookups"], totals["hits"]


def _wait_for_lookups(port: int, lookups: float, timeout: float = 30):
    """Counters reach the endpoint through an asynchronous relay; wait until
    ``lookups`` lookups are visible, then return ``(lookups, hits)``."""
    deadline = time.time() + timeout
    while True:
        counters = _encoder_cache_counters(port)
        if counters[0] >= lookups or time.time() > deadline:
            return counters
        time.sleep(0.5)


def _settled_counters(port: int, quiet_s: float = 3, timeout: float = 30):
    """Counters once they stop changing, so lookups from earlier tests still in
    the relay do not land inside this test's deltas."""
    deadline = time.time() + timeout
    counters = _encoder_cache_counters(port)
    while time.time() < deadline:
        time.sleep(quiet_s)
        latest = _encoder_cache_counters(port)
        if latest == counters:
            return counters
        counters = latest
    raise AssertionError(f"encoder cache counters kept changing: {counters}")


def _tail_file(path: str, stop_event: threading.Event, prefix: str = "[encode] "):
    while not os.path.exists(path):
        if stop_event.wait(1):
            return
    with open(path) as f:
        while not stop_event.is_set():
            line = f.readline()
            if line:
                sys.stdout.write(f"{prefix}{line}")
                sys.stdout.flush()
            else:
                stop_event.wait(0.5)


@pytest.fixture(scope="session")
def epd_server():
    env = os.environ.copy()
    env.setdefault("LB_PORT", str(LB_PORT))
    env.setdefault("ENCODE_METRICS_PORT", str(ENCODE_METRICS_PORT))
    env.setdefault("TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB", str(L1_CACHE_MB))
    env.setdefault("TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB", str(L2_CACHE_MB))
    proc = subprocess.Popen(
        ["bash", os.path.abspath(SERVE_SCRIPT)],
        env=env,
    )
    stop_event = threading.Event()
    tail_thread = threading.Thread(
        target=_tail_file,
        args=(os.path.join(LOG_DIR, "encode.log"), stop_event),
        daemon=True,
    )
    tail_thread.start()
    try:
        if not _wait_for_server(proc, LB_PORT, STARTUP_TIMEOUT):
            rc = proc.poll()
            pytest.fail(
                f"EPD server did not become ready within {STARTUP_TIMEOUT}s"
                f" (exit_code={rc})"
            )
        time.sleep(5)
        yield proc
    finally:
        from tokenspeed.runtime.utils.process import kill_process_tree

        kill_process_tree(proc.pid)
        stop_event.set()
        tail_thread.join(timeout=5)


def test_quality(epd_server):
    assert epd_server.poll() is None, "EPD server exited unexpectedly"
    failures = []
    for i, check in enumerate(QUALITY_CHECKS):
        data = _chat(
            LB_PORT, check["image"], check["prompt"], max_tokens=check["max_tokens"]
        )
        content = data["choices"][0]["message"]["content"]
        print(f"\n[Q{i}] {check['prompt']}")
        print(f"[A{i}] {content}")
        if check["expected"].lower() not in content.lower():
            failures.append(
                f"  check[{i}]: expected {check['expected']!r} in {content!r}"
            )
    assert not failures, "Quality check failures:\n" + "\n".join(failures)


def test_l2_embedding_reuse(epd_server):
    """A second pass over images L1 cannot hold is served from L2, correctly."""
    assert epd_server.poll() is None, "EPD server exited unexpectedly"
    images = [_image_data_uri(n, bg="white", fg="black") for n in L2_NUMBERS]
    prompt = "What number is written in this image? Reply with digits only."
    lookups, hits = _settled_counters(ENCODE_METRICS_PORT)

    answers = {}
    for round_index in range(2):
        for number, image in zip(L2_NUMBERS, images):
            data = _chat(LB_PORT, image, prompt)
            content = data["choices"][0]["message"]["content"]
            print(f"[L2 round {round_index}] {number} -> {content!r}")
            answers.setdefault(number, []).append(content)
        lookups_after, hits_after = _wait_for_lookups(
            ENCODE_METRICS_PORT, lookups + L2_IMAGE_COUNT
        )
        new_lookups, new_hits = lookups_after - lookups, hits_after - hits
        print(f"[L2 round {round_index}] lookups={new_lookups} hits={new_hits}")
        assert new_lookups == L2_IMAGE_COUNT
        # Round 0 sees new images; in round 1, L1 alone would hit none of them.
        assert new_hits == (0 if round_index == 0 else L2_IMAGE_COUNT)
        lookups, hits = lookups_after, hits_after

    # Reading the digits exactly is test_quality's job (the model can misread
    # one, e.g. 38 as 39). Here the claim is that L2 hands back each image's own
    # embedding: under greedy decoding the reloaded one repeats the first
    # answer, and distinct first answers make a swapped embedding visible.
    first_answers = [first for first, _ in answers.values()]
    assert len(set(first_answers)) == L2_IMAGE_COUNT, first_answers
    for number, (first, second) in answers.items():
        assert first == second, f"{number}: {first!r} then {second!r} after L2 reuse"
