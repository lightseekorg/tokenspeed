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

The TP1 encoder uses small device and Host caches and a process-local memory
store. Replay after L1 eviction exercises L2. The L3 test first checks that
greedy answers repeat locally. After eviction from both tiers, it verifies
the L3 hit count and compares the answers with the original ones.
The separate OCRBench eval keeps its default cache settings.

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
from typing import NamedTuple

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
# order misses L1 every time (LRU). L2 holds all eight even with write-through.
L1_CACHE_MB = 4
L2_CACHE_MB = 24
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
    return _png_data_uri(img)


def _png_data_uri(img: Image.Image) -> str:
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


class CacheCounters(NamedTuple):
    lookups: float
    hits: float
    l3_hits: float


def _encoder_cache_counters(port: int) -> CacheCounters:
    """Sum over label sets on the encoder, including lazily created counters."""
    resp = requests.get(f"http://127.0.0.1:{port}/metrics", timeout=10)
    resp.raise_for_status()
    totals = {
        "tokenspeed:encoder_cache_lookups": 0.0,
        "tokenspeed:encoder_cache_hits": 0.0,
        "tokenspeed:encoder_l3_hits": 0.0,
    }
    for line in resp.text.splitlines():
        name = line.split("{", 1)[0].split(" ", 1)[0].removesuffix("_total")
        if name in totals:
            totals[name] += float(line.rsplit(" ", 1)[1])
    return CacheCounters(*totals.values())


def _check_cache_delta(
    before: CacheCounters, expected: CacheCounters, timeout: float = 30
) -> CacheCounters:
    """Wait for all three counters, which can reach the scrape independently."""
    deadline = time.monotonic() + timeout
    previous = None
    while True:
        after = _encoder_cache_counters(ENCODE_METRICS_PORT)
        delta = CacheCounters(*(a - b for a, b in zip(after, before)))
        # A scrape can land between the writer's updates to hits and L3
        # hits. Confirm a local hit across two separate scrapes.
        local = expected.hits > 0 and expected.l3_hits == 0
        if delta == expected and (not local or after == previous):
            return after
        previous = after
        if any(a > e for a, e in zip(delta, expected)) or time.monotonic() >= deadline:
            pytest.fail(
                f"expected cache delta {expected}, got {delta} (baseline {before})"
            )
        time.sleep(0.5)


def _settled_counters(port: int, quiet_s: float = 3, timeout: float = 30):
    """Counters once they stop changing, so lookups from earlier tests still in
    the relay do not land inside this test's deltas."""
    deadline = time.monotonic() + timeout
    counters = _encoder_cache_counters(port)
    while time.monotonic() < deadline:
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
    # The eviction checks depend on these budgets, including in manual runs.
    env["TOKENSPEED_EPD_ENCODE_EMBED_CACHE_MB"] = str(L1_CACHE_MB)
    env["TOKENSPEED_EPD_ENCODE_EMBED_CACHE_DRAM_MB"] = str(L2_CACHE_MB)
    env["EPD_TEST_MEMORY_L3"] = "1"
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


# Fixed 5x7 glyphs keep the L3 images independent of the runner's fonts.
_DIGITS = {
    "0": ".###. #...# #...# #...# #...# #...# .###.",
    "1": "..#.. .##.. ..#.. ..#.. ..#.. ..#.. #####",
    "2": ".###. #...# ....# ...#. ..#.. .#... #####",
    "3": "####. ....# ....# .###. ....# ....# ####.",
    "4": "...#. ..##. .#.#. #..#. ##### ...#. ...#.",
    "5": "##### #.... #.... ####. ....# ....# ####.",
    "6": ".###. #.... #.... ####. #...# #...# .###.",
    "7": "##### ....# ...#. ..#.. .#... .#... .#...",
    "8": ".###. #...# #...# .###. #...# #...# .###.",
    "9": ".###. #...# #...# .#### ....# ....# .###.",
}


def _number_image(number: str) -> str:
    img = Image.new("RGB", (512, 256), "white")
    draw = ImageDraw.Draw(img)
    scale = 24
    left = (img.width - (6 * len(number) - 1) * scale) // 2
    top = (img.height - 7 * scale) // 2
    for digit in number:
        for row, pixels in enumerate(_DIGITS[digit].split()):
            for col, pixel in enumerate(pixels):
                if pixel == "#":
                    x, y = left + col * scale, top + row * scale
                    draw.rectangle((x, y, x + scale - 1, y + scale - 1), fill="black")
        left += 6 * scale
    return _png_data_uri(img)


def _read_number(image: str) -> str:
    prompt = "What number is written in this image? Reply with digits only."
    data = _chat(LB_PORT, image, prompt)
    return data["choices"][0]["message"]["content"].strip()


def test_l2_embedding_reuse(epd_server):
    """Check both write-through mirrors and subsequent L1 evictions."""
    assert epd_server.poll() is None, "EPD server exited unexpectedly"
    counters = _settled_counters(ENCODE_METRICS_PORT)
    images = [_image_data_uri(n, bg="white") for n in L2_NUMBERS]
    cold = [_read_number(image) for image in images]
    # Distinct greedy answers make swapped embeddings visible.
    assert all(cold) and len(set(cold)) == L2_IMAGE_COUNT, cold
    counters = _check_cache_delta(counters, CacheCounters(L2_IMAGE_COUNT, 0, 0))

    # The first replay consumes the Host mirrors. The second needs copies
    # demoted back to L2. An L3 restore must not hide a missing demotion.
    for round_index in (1, 2):
        replay = [_read_number(image) for image in images]
        counters = _check_cache_delta(
            counters, CacheCounters(L2_IMAGE_COUNT, L2_IMAGE_COUNT, 0)
        )
        assert replay == cold, (
            f"L2 replay {round_index} for {L2_NUMBERS} returned {replay}, "
            f"expected {cold}"
        )


def test_l3_embedding_reuse(epd_server):
    """Check local replay before eviction and after restoring both images from L3."""
    assert epd_server.poll() is None, "EPD server exited unexpectedly"
    counters = _settled_counters(ENCODE_METRICS_PORT)
    numbers = ("26", "93")
    images = [_number_image(n) for n in numbers]
    cold = [_read_number(image) for image in images]
    counters = _check_cache_delta(counters, CacheCounters(2, 0, 0))
    assert all(cold) and len(set(cold)) == len(
        numbers
    ), f"Expected distinct nonempty cold answers for {numbers}, got {cold}"

    # Reverse the order to exercise the other round-robin decode worker for
    # each image while the embeddings are still local.
    local = [_read_number(image) for image in reversed(images)]
    counters = _check_cache_delta(counters, CacheCounters(2, 2, 0))
    assert local == cold[::-1], (
        f"Local replay of {numbers[::-1]} before eviction returned {local}, "
        f"expected {cold[::-1]}"
    )

    # L1 holds at most five of these images and L2 has twelve pages. More
    # distinct cold fills than both capacities combined evict both targets
    # and let their asynchronous PUTs complete before the L3 lookup.
    fills = L1_CACHE_MB * 4 // 3 + L2_CACHE_MB // 2 + 1
    for i in range(fills):
        _read_number(_number_image(str(100 + i)))
    counters = _check_cache_delta(counters, CacheCounters(fills, 0, 0))

    restored = [_read_number(image) for image in images]
    counters = _check_cache_delta(counters, CacheCounters(2, 2, 2))
    assert (
        restored == cold
    ), f"L3 restore of {numbers} returned {restored}, expected {cold}"

    replay = _read_number(images[-1])
    _check_cache_delta(counters, CacheCounters(1, 1, 0))
    assert replay == cold[-1], (
        f"Local replay of {numbers[-1]} after L3 restore returned {replay!r}, "
        f"expected {cold[-1]!r}"
    )
