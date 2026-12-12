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

"""Offline-tuned BLAS solutions (TunableOp) for dense GEMMs on ROCm.

On ROCm, ``torch.mm`` takes the hipBLASLt heuristic's solution for each GEMM
shape. For skinny shapes, such as speculative-decoding verify projections, a
measured solution can be much faster. PyTorch's TunableOp times both
hipBLASLt and rocBLAS solutions, and can replay the fastest one from a results
file, so a tuned file can list solutions from either library.

Tuned files live next to this module, one per GPU architecture:
``configs/gcn_arch=<architecture>.csv`` serves every GPU whose ``gcnArchName``
equals the file's ``GCN_ARCH_NAME`` stamp. A file has one section per software
stack: a ``Validator`` block, the stamp TunableOp writes (PyTorch, HIP,
hipBLASLt and rocBLAS builds, and the architecture), followed by the GEMM rows
tuned on that stack. TunableOp checks solutions against the stamp, and the
file is chosen by the architecture stamp alone, never by the GPU model's name
(``torch.cuda.get_device_name()``), which some drivers report as a generic
``AMD Radeon Graphics``. So every GPU model of an architecture loads the same
rows, and they agree with each other. A row may change result bits against
the default solution, within BF16 rounding, but it must be correct on every
GPU model of the architecture and not slower than the default on any of them.

Serving loads the GPU's architecture file, read-only:

* lookups only, so serving never tunes;
* only the section of the running stack is replayed;
* GEMM shapes the section does not list keep PyTorch's default solution;
* a file with no section for the running PyTorch, HIP, hipBLASLt and rocBLAS
  builds, or an unreadable one, is skipped with a warning;
* with no file to load, a warning says the GEMMs run untuned, and every GEMM
  keeps the defaults.

Opt-in online tuning, ``hipblaslt_online_tuning``, times the GEMMs no loaded
file lists while a block runs (serving runs its warmup decode steps there,
before graph capture) and keeps the picks in the process; it writes no file.

Generate or extend the running stack's section with
``python -m tokenspeed_kernel.ops.gemm._hipblaslt.tuning`` (see ``--help``) on the
software stack that serves, then check each new row on every GPU model of the
architecture before committing it.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import logging
import math
import os
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Sequence

import torch

__all__ = [
    "TUNED_CONFIG_DIR",
    "default_hipblaslt_tuned_file",
    "find_hipblaslt_tuned_file",
    "hipblaslt_file_sections",
    "hipblaslt_online_tuning",
    "load_hipblaslt_tuned_solutions",
    "on_hipblaslt_replay_change",
    "replays_hipblaslt_tuned_solution",
    "tune_hipblaslt_solutions",
]

logger = logging.getLogger(__name__)

TUNED_CONFIG_DIR = os.path.join(os.path.dirname(os.path.realpath(__file__)), "configs")

# (op, params) of each GEMM whose tuned solution this process replays: the
# loaded section's rows and the online-tuned GEMMs, except those whose
# solution is TunableOp's "Default".
_replayed: frozenset[tuple[str, str]] = frozenset()
_replay_listeners: list[Callable[[], None]] = []


def replays_hipblaslt_tuned_solution(op: str, params: str) -> bool:
    """Whether this process replays a tuned solution for a GEMM.

    Args:
        op: TunableOp signature of the GEMM, such as
            ``GemmTunableOp_BFloat16_TN``.
        params: Its shape and layout, such as
            ``tn_34816_12_5120_ld_5120_5120_34816``.

    Returns:
        True when ``load_hipblaslt_tuned_solutions`` loaded a section that
        lists the GEMM, or ``hipblaslt_online_tuning`` tuned it, with a
        solution other than ``Default`` (the untuned default solution).
    """
    return (op, params) in _replayed


def on_hipblaslt_replay_change(callback: Callable[[], None]) -> None:
    """Call ``callback`` whenever the set of replayed GEMMs changes.

    For caches of choices made with ``replays_hipblaslt_tuned_solution``,
    such as a kernel selection cache to clear.

    Args:
        callback: Called with no arguments after each change.
    """
    _replay_listeners.append(callback)


def _set_replayed(gemms: frozenset[tuple[str, str]]) -> None:
    global _replayed
    if gemms == _replayed:
        return
    _replayed = gemms
    for callback in _replay_listeners:
        callback()


def _add_replayed(results: Iterable[Sequence[str]]) -> None:
    # (op, params, solution, ...) TunableOp results or file rows. TunableOp
    # records "Default" when no candidate beat the default solution; the GEMM
    # then runs it, untuned, so it is not counted as replayed.
    _set_replayed(
        _replayed
        | frozenset(
            (op, params)
            for op, params, solution, *_ in results
            if solution != "Default"
        )
    )


def _disable_tunable() -> None:
    # Off, TunableOp replays nothing: every GEMM takes the default solution.
    torch.cuda.tunable.enable(False)
    _set_replayed(frozenset())


def hipblaslt_file_sections(path: str) -> list[tuple[dict[str, str], list[str]]]:
    """Read the per-stack sections of a tuned file.

    A section starts at a run of ``Validator`` rows and holds the GEMM rows
    up to the next run.

    Args:
        path: Tuned file, one or more TunableOp results CSVs in a row.

    Returns:
        ``(stamp, rows)`` per section, in file order. ``stamp`` holds the
        ``Validator`` rows as ``{key: value}`` (such as ``PT_VERSION``,
        ``HIPBLASLT_VERSION``, ``GCN_ARCH_NAME``); ``rows`` holds the GEMM
        rows as written. Rows before the first ``Validator`` row get an
        empty stamp.

    Raises:
        OSError: The file cannot be read.
    """
    sections = []
    with open(path) as f:
        for line in f:
            line = line.rstrip("\n")
            if not line:
                continue
            fields = line.split(",")
            is_validator = len(fields) == 3 and fields[0] == "Validator"
            if not sections or (is_validator and sections[-1][1]):
                sections.append(({}, []))
            if is_validator:
                sections[-1][0][fields[1]] = fields[2]
            else:
                sections[-1][1].append(line)
    return sections


def _format_section(stamp: dict[str, str], rows: list[str]) -> str:
    validators = "".join(f"Validator,{key},{value}\n" for key, value in stamp.items())
    return validators + "".join(f"{row}\n" for row in rows)


def _stamp_mismatch(
    stamp: dict[str, str], current: dict[str, str]
) -> dict[str, tuple[str | None, str | None]]:
    # {key: (file, running)} for every key on which the two stamps differ.
    keys = sorted(stamp.keys() | current.keys())
    return {
        key: (stamp.get(key), current.get(key))
        for key in keys
        if stamp.get(key) != current.get(key)
    }


def _read_section(stamp: dict[str, str], rows: list[str]) -> bool:
    # TunableOp reads results from a file only, and checks its stamp there.
    with tempfile.NamedTemporaryFile("w", suffix=".csv") as f:
        f.write(_format_section(stamp, rows))
        f.flush()
        return torch.cuda.tunable.read_file(f.name)


def find_hipblaslt_tuned_file(arch_name: str) -> str | None:
    """The committed tuned file for a GPU architecture.

    Args:
        arch_name: ``gcnArchName`` of the GPU's properties, such as
            ``gfx950:sramecc+:xnack-``.

    Returns:
        The ``gcn_arch=`` file with a section stamped with ``arch_name``, or
        None when none is committed. A file that cannot be read is left out
        with a warning.

    Raises:
        ValueError: Several committed files are stamped with ``arch_name``.
    """
    stamped = []
    for path in sorted(glob.glob(os.path.join(TUNED_CONFIG_DIR, "gcn_arch=*.csv"))):
        try:
            sections = hipblaslt_file_sections(path)
        except OSError as e:
            logger.warning("Ignoring tuned BLAS solutions %s: %s", path, e)
            continue
        if any(stamp.get("GCN_ARCH_NAME") == arch_name for stamp, _ in sections):
            stamped.append(path)
    if len(stamped) > 1:
        raise ValueError(f"several committed tuned files for {arch_name}: {stamped}")
    return stamped[0] if stamped else None


def default_hipblaslt_tuned_file(arch_name: str) -> str:
    """Where tuning writes by default for a GPU architecture.

    Args:
        arch_name: ``gcnArchName`` of the GPU's properties, such as
            ``gfx950:sramecc+:xnack-``.

    Returns:
        The committed file stamped with ``arch_name``, or else a new
        ``gcn_arch=<base architecture>.csv`` in ``TUNED_CONFIG_DIR``.

    Raises:
        ValueError: No file is stamped with ``arch_name`` but the new file's
            name is taken, for example by the file of another variant of the
            same base architecture (``xnack+`` against ``xnack-``).
    """
    path = find_hipblaslt_tuned_file(arch_name)
    if path is not None:
        return path
    path = os.path.join(TUNED_CONFIG_DIR, f"gcn_arch={arch_name.split(':')[0]}.csv")
    if os.path.exists(path):
        raise ValueError(
            f"{path} exists but is not stamped {arch_name}; pass another path"
        )
    return path


def _current_arch_name() -> str:
    return torch.cuda.get_device_properties(torch.cuda.current_device()).gcnArchName


def _current_validators() -> dict[str, str]:
    # TunableOp registers the BLAS library stamps when its first GEMM runs.
    a = torch.zeros(16, 16, device="cuda", dtype=torch.bfloat16)
    torch.mm(a, a)
    return dict(torch.cuda.tunable.get_validators())


def load_hipblaslt_tuned_solutions(path: str | None = None) -> bool:
    """Replay the BLAS solutions (hipBLASLt or rocBLAS) of the running stack's section.

    Process-wide: every later ``torch.mm``-family GEMM whose shape, layout
    and dtype the section lists uses the recorded solution; other GEMMs keep
    PyTorch's default. Call before CUDA graph capture, on every process that
    runs GEMMs. Nothing is tuned or written while serving.

    Args:
        path: Tuned file (``hipblaslt_file_sections``) for the GPU
            architecture. Defaults to the committed file of the current GPU's
            architecture, ``find_hipblaslt_tuned_file``.

    Returns:
        Whether a section was loaded: the one whose stamp equals the running
        stack's. False when this is not a ROCm build, the GPU's architecture
        has no tuned file, the file cannot be read, or no section was made
        for the running stack (logged); TunableOp then stays disabled.

    Raises:
        ValueError: ``path`` is omitted and several committed files carry the
            current GPU's architecture stamp.
    """
    tunable = torch.cuda.tunable
    if torch.version.hip is None:
        logger.warning("Ignoring tuned BLAS solutions %s: not a ROCm build", path)
        return False
    if path is None:
        arch_name = _current_arch_name()
        path = find_hipblaslt_tuned_file(arch_name)
        if path is None:
            logger.warning(
                "No tuned BLAS solutions for %s in %s: "
                "no gcn_arch= file is committed with this architecture's stamp; "
                "GEMMs run untuned, with the BLAS libraries' default solutions",
                arch_name,
                TUNED_CONFIG_DIR,
            )
            return False
    # Lookups only: no tuning on a miss and no untuned-shape log. TunableOp
    # rewrites its file at exit only when it tuned something new; it also
    # reads that file lazily before its first GEMM. Point it at os.devnull, so
    # it reads nothing on its own (only the section whose stamp matches below
    # is read) and never picks up a stray default-named file from the working
    # directory.
    tunable.tuning_enable(False)
    tunable.record_untuned_enable(False)
    tunable.set_filename(os.devnull, insert_device_ordinal=False)
    tunable.enable(True)
    current = _current_validators()
    try:
        sections = hipblaslt_file_sections(path)
    except OSError as e:
        logger.warning("Ignoring tuned BLAS solutions %s: %s", path, e)
        _disable_tunable()
        return False
    rows = next((rows for stamp, rows in sections if stamp == current), None)
    if rows is None:
        mismatches = [_stamp_mismatch(stamp, current) for stamp, _ in sections]
        logger.warning(
            "Ignoring tuned BLAS solutions %s: no section was made for "
            "the running stack (per section, file vs running: %s); "
            "GEMMs use default solutions",
            path,
            mismatches,
        )
        _disable_tunable()
        return False
    if not _read_section(current, rows):
        logger.warning(
            "Could not load tuned BLAS solutions %s; GEMMs use default solutions",
            path,
        )
        _disable_tunable()
        return False
    _add_replayed(row.split(",") for row in rows)
    logger.info(
        "Loaded %d tuned BLAS solutions (TunableOp) from %s",
        len(tunable.get_results()),
        path,
    )
    return True


@contextlib.contextmanager
def hipblaslt_online_tuning(cold_bytes: int = 512 * 2**20) -> Iterator[None]:
    """Tune, in this process, the GEMMs no loaded file lists.

    Inside the block, the first ``torch.mm``-family GEMM of each new shape,
    layout and dtype times every hipBLASLt and rocBLAS solution TunableOp
    offers and keeps the fastest; GEMMs already loaded (such as from
    ``load_hipblaslt_tuned_solutions``) are not re-timed. As in the offline
    tool, operands rotate through ``cold_bytes`` of copies, so each timing
    reads the weight from HBM. On exit tuning stops and TunableOp stays on,
    so later GEMMs replay the loaded and the new solutions and other GEMMs
    keep the default. The new solutions live in this process only: no file
    is written, the committed one included. Use it outside graph capture.

    Args:
        cold_bytes: Rotating buffer size in bytes while tuning.

    Yields:
        None.
    """
    tunable = torch.cuda.tunable
    if not tunable.is_enabled():
        # No file loaded. Point TunableOp away from its default file in the
        # working directory before its first lookup reads it.
        tunable.set_filename(os.devnull, insert_device_ordinal=False)
        tunable.record_untuned_enable(False)
        tunable.enable(True)
    loaded = len(tunable.get_results())
    # TunableOp appends each new result to its file as it tunes; os.devnull
    # keeps them in memory and the loaded file unchanged. The loaded entries
    # stay in memory, so the file name is not restored.
    tunable.set_filename(os.devnull, insert_device_ordinal=False)
    rotating_mb = tunable.get_rotating_buffer_size()
    tunable.set_rotating_buffer_size(math.ceil(cold_bytes / 2**20))
    tunable.tuning_enable(True)
    tic = time.perf_counter()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        tunable.tuning_enable(False)
        tunable.set_rotating_buffer_size(rotating_mb)
        _add_replayed(tunable.get_results())
        logger.info(
            "Tuned %d BLAS solutions (TunableOp) online in %.1fs",
            len(tunable.get_results()) - loaded,
            time.perf_counter() - tic,
        )


def tune_hipblaslt_solutions(
    *,
    shapes: list[tuple[int, int]],
    rows: list[int],
    dtype: torch.dtype,
    path: str | None = None,
    cold_bytes: int,
) -> int:
    """Measure the fastest BLAS solution for ``x @ weight.T`` and save them.

    Times every solution TunableOp offers for each ``[m, k] @ [n, k].T`` GEMM,
    with weights rotated through ``cold_bytes`` of copies so each measurement
    reads its weight from HBM, as a decode step does.

    Args:
        shapes: ``(n, k)`` weight shapes, as in ``nn.Linear.weight``.
        rows: Activation row counts ``m`` to tune, such as the token counts
            of captured verify or decode graphs.
        dtype: Activation and weight dtype.
        path: Output tuned file. Defaults to
            ``default_hipblaslt_tuned_file`` of the current GPU. In an
            existing file, the running stack's section keeps its GEMMs, not
            re-timed, and gets the new ones; without such a section a new
            one is added. Sections of other stacks are kept as they are.
        cold_bytes: Rotating buffer size in bytes.

    Returns:
        Number of tuned GEMMs in the running stack's section of ``path``:
        those already in it and the new ones.

    Raises:
        ValueError: ``path`` exists and cannot be read or has a section for
            another GPU architecture, or ``path`` is omitted and no default
            can be chosen (``default_hipblaslt_tuned_file``).
    """
    if path is None:
        path = default_hipblaslt_tuned_file(_current_arch_name())
    tunable = torch.cuda.tunable
    tunable.tuning_enable(False)
    tunable.record_untuned_enable(False)
    # TunableOp reads its file before its first GEMM and writes its results
    # there at process exit. Point it at os.devnull, so neither uses a file
    # in the working directory; the sections are read and written below.
    tunable.set_filename(os.devnull, insert_device_ordinal=False)
    tunable.set_rotating_buffer_size(math.ceil(cold_bytes / 2**20))
    tunable.enable(True)
    # Stamp with tuning still off, so its probe GEMM is not tuned.
    current = _current_validators()
    sections = []
    if os.path.exists(path):
        try:
            sections = hipblaslt_file_sections(path)
        except OSError as e:
            _disable_tunable()
            raise ValueError(f"Could not read tuned BLAS solutions {path}") from e
    for stamp, section_rows in sections:
        if stamp.get("GCN_ARCH_NAME") != current["GCN_ARCH_NAME"]:
            _disable_tunable()
            raise ValueError(
                f"{path} has a section for another architecture (file "
                f"{stamp}, running {current}); pass another path"
            )
        if stamp == current and not _read_section(stamp, section_rows):
            _disable_tunable()
            raise ValueError(f"Could not read tuned BLAS solutions {path}")
    tunable.tuning_enable(True)
    for n, k in shapes:
        weight = torch.randn(n, k, device="cuda", dtype=dtype)
        for m in rows:
            x = torch.randn(m, k, device="cuda", dtype=dtype)
            torch.mm(x, weight.t())
    torch.cuda.synchronize()
    _disable_tunable()
    results = [
        f"{op},{params},{solution},{ms}"
        for op, params, solution, ms in tunable.get_results()
    ]
    merged = [
        (stamp, results if stamp == current else section_rows)
        for stamp, section_rows in sections
    ]
    if all(stamp != current for stamp, _ in sections):
        merged.append((current, results))
    # Write a temporary file and replace path with it, so a failed write
    # cannot lose the sections of other stacks, which only those stacks can
    # tune again.
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=directory, suffix=".csv")
    try:
        with os.fdopen(fd, "w") as f:
            for stamp, section_rows in merged:
                f.write(_format_section(stamp, section_rows))
        # mkstemp makes the file private; a tuned file is readable by all.
        os.chmod(tmp, 0o644)
        os.replace(tmp, path)
    except BaseException:
        os.unlink(tmp)
        raise
    return len(results)


def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Tune BLAS solutions (hipBLASLt and rocBLAS, via TunableOp) "
        "for dense projections "
        "(writes or extends the file load_hipblaslt_tuned_solutions reads)."
    )
    parser.add_argument(
        "--shapes",
        required=True,
        help="comma-separated NxK weight shapes, e.g. 14336x5120,5120x6144",
    )
    parser.add_argument(
        "--rows", required=True, help="comma-separated row counts, e.g. 64,128,256"
    )
    parser.add_argument("--dtype", required=True, choices=("bfloat16", "float16"))
    parser.add_argument(
        "--out",
        default=None,
        help="output results CSV (default: the in-repo file of this GPU's "
        "architecture, configs/gcn_arch=<architecture>.csv)",
    )
    parser.add_argument(
        "--cold-bytes",
        type=int,
        default=512 * 2**20,
        help="rotating weight buffer, larger than the last-level cache",
    )
    args = parser.parse_args()
    shapes = [tuple(map(int, s.split("x"))) for s in args.shapes.split(",")]
    rows = [int(m) for m in args.rows.split(",")]
    count = tune_hipblaslt_solutions(
        shapes=shapes,
        rows=rows,
        dtype=getattr(torch, args.dtype),
        path=args.out,
        cold_bytes=args.cold_bytes,
    )
    out = args.out or f"this GPU architecture's file in {TUNED_CONFIG_DIR}"
    print(f"wrote {count} tuned GEMMs to {out}")


if __name__ == "__main__":
    _main()
