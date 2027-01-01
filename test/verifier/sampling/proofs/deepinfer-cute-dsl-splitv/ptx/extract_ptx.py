#!/usr/bin/env python3
"""Extract and audit all 12 distinct single-entry PTX kernels from Split-V CuTe DSL exports."""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import re


SHARED_NAMES = [
    "00_norm_chunk",
    "01_radix_hist_chunk_d0",
    "02_radix_reduce_d0",
    "03_radix_hist_chunk_d1",
    "04_radix_reduce_d1",
    "05_radix_hist_chunk_d2",
    "06_radix_reduce_d2",
    "07_retained_chunk",
]
SAMPLE_ONLY = [
    (8, "08s_write_totals_chunk_sample"),
    (9, "09s_draw_or_verify_sample"),
]
VERIFY_ONLY = [
    (8, "08v_write_totals_chunk_verify"),
    (9, "09v_draw_or_verify_verify"),
]


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def split_entries(ptx: str) -> tuple[str, list[tuple[str, str]]]:
    matches = list(re.finditer(r"(?m)^\.visible \.entry\s+([^(\s]+)", ptx))
    assert len(matches) == 10, f"Expected 10 entries, got {len(matches)}"
    header = ptx[: matches[0].start()]
    # Drop trailing // .globl comment for the first entry from header so header is pure prologue.
    header_lines = header.splitlines(keepends=True)
    while header_lines and (
        header_lines[-1].strip() == "" or header_lines[-1].lstrip().startswith("// .globl")
    ):
        header_lines.pop()
    clean_header = "".join(header_lines) + "\n"

    entries: list[tuple[str, str]] = []
    for i, m in enumerate(matches):
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(ptx)
        body = ptx[start:end]
        # Strip trailing // .globl comment belonging to the next entry.
        lines = body.splitlines(keepends=True)
        while lines and (
            lines[-1].strip() == "" or lines[-1].lstrip().startswith("// .globl")
        ):
            lines.pop()
        clean_body = "".join(lines).rstrip("\n") + "\n"
        entries.append((m.group(1), clean_header + clean_body))
    return clean_header, entries


def add_explicit_rn(ptx: str) -> tuple[str, int, int]:
    """Add explicit `.rn` to unmarked `add.f32`/`sub.f32`/`mul.f32` (both unpredicated and predicated)."""
    out, n_unpred = re.subn(
        r"(?m)^([ \t]*)(add|sub|mul)(\.f32)(?=\s)",
        r"\1\2.rn\3",
        ptx,
    )
    out, n_pred = re.subn(
        r"(?m)^([ \t]*@!?%[A-Za-z0-9_]+[ \t]+)(add|sub|mul)(\.f32)(?=\s)",
        r"\1\2.rn\3",
        out,
    )
    return out, n_unpred, n_pred


def opcode_audit(ptx: str) -> dict[str, int]:
    return {
        "atom_global": len(re.findall(r"\batom\.global\b", ptx)),
        "atom_shared": len(re.findall(r"\batom\.shared\b", ptx)),
        "grid_sync": len(re.findall(r"\bgriddepcontrol\b|\bbar\.grid\b|\bcooperative\b", ptx)),
        "div_approx": len(re.findall(r"\bdiv\.approx\b|\brcp\.approx\b", ptx)),
        "div_full": len(re.findall(r"\bdiv\.full\b", ptx)),
        "div_rn": len(re.findall(r"\bdiv\.rn\b", ptx)),
        "rcp_rn": len(re.findall(r"\brcp\.rn\b", ptx)),
        "ex2_approx": len(re.findall(r"\bex2\.approx\b", ptx)),
        "lg2_approx": len(re.findall(r"\blg2\.approx\b", ptx)),
        "fma_rn": len(re.findall(r"\bfma\.rn\b", ptx)),
        "fma_rm": len(re.findall(r"\bfma\.rm\b", ptx)),
        "unmarked_fp32": len(re.findall(r"\b(?:add|sub|mul)\.f32\b", ptx)),
    }


def single_ptx(directory: pathlib.Path) -> pathlib.Path:
    found = sorted(directory.glob("*.ptx"))
    if len(found) != 1:
        raise SystemExit(f"{directory}: expected exactly one .ptx export, found {len(found)}")
    return found[0]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "src_base",
        type=pathlib.Path,
        help="directory holding the sample/ and verify/ CuTe DSL PTX exports",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path(__file__).resolve().parent,
        help="where to write the slices and manifests (default: this directory)",
    )
    args = parser.parse_args()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    sample_src = single_ptx(args.src_base / "sample")
    verify_src = single_ptx(args.src_base / "verify")
    sample_raw = sample_src.read_text()
    verify_raw = verify_src.read_text()

    (out_dir / "sample_all.ptx").write_text(sample_raw)
    (out_dir / "verify_all.ptx").write_text(verify_raw)

    _, s_entries = split_entries(sample_raw)
    _, v_entries = split_entries(verify_raw)

    # Confirm entries 0..7 are byte-for-byte identical across sample and verify!
    for idx in range(8):
        assert s_entries[idx][0] == v_entries[idx][0], f"Entry {idx} symbol mismatch"
        assert s_entries[idx][1] == v_entries[idx][1], f"Entry {idx} body mismatch"

    manifest: dict[str, object] = {
        "raw_multi_entry": {
            "sample_all.ptx": {
                "source": sample_src.name,
                "bytes": len(sample_raw.encode()),
                "sha256": sha256_bytes(sample_raw.encode()),
            },
            "verify_all.ptx": {
                "source": verify_src.name,
                "bytes": len(verify_raw.encode()),
                "sha256": sha256_bytes(verify_raw.encode()),
            },
        },
        "shared_entries_0_to_7_identical": True,
        "kernels": {},
    }

    plan: list[tuple[str, str, str]] = []
    for idx, stem in enumerate(SHARED_NAMES):
        plan.append((stem, s_entries[idx][0], s_entries[idx][1]))
    for idx, stem in SAMPLE_ONLY:
        plan.append((stem, s_entries[idx][0], s_entries[idx][1]))
    for idx, stem in VERIFY_ONLY:
        plan.append((stem, v_entries[idx][0], v_entries[idx][1]))

    sha_lines = [
        f"{sha256_bytes(sample_raw.encode())}  sample_all.ptx",
        f"{sha256_bytes(verify_raw.encode())}  verify_all.ptx",
    ]

    for stem, symbol, raw_txt in plan:
        rn_txt, n_unpred, n_pred = add_explicit_rn(raw_txt)
        raw_path = out_dir / f"{stem}.ptx"
        rn_path = out_dir / f"{stem}.rn.ptx"
        raw_path.write_text(raw_txt)
        rn_path.write_text(rn_txt)

        raw_audit = opcode_audit(raw_txt)
        rn_audit = opcode_audit(rn_txt)
        assert rn_audit["unmarked_fp32"] == 0, f"{stem}.rn.ptx still has unmarked fp32!"
        assert rn_audit["atom_global"] == 0, f"{stem} has atom.global!"
        assert rn_audit["grid_sync"] == 0, f"{stem} has grid_sync!"
        assert rn_audit["div_approx"] == 0, f"{stem} has div.approx/rcp.approx!"

        raw_sha = sha256_bytes(raw_txt.encode())
        rn_sha = sha256_bytes(rn_txt.encode())
        sha_lines.append(f"{raw_sha}  {raw_path.name}")
        sha_lines.append(f"{rn_sha}  {rn_path.name}")

        manifest["kernels"][stem] = {
            "symbol": symbol,
            "raw_sha256": raw_sha,
            "rn_sha256": rn_sha,
            "raw_bytes": len(raw_txt.encode()),
            "rn_bytes": len(rn_txt.encode()),
            "unmarked_rewritten_unpred": n_unpred,
            "unmarked_rewritten_pred": n_pred,
            "raw_audit": raw_audit,
            "rn_audit": rn_audit,
        }
        print(
            f"{stem:32s} | unpred={n_unpred:3d} pred={n_pred:2d} | "
            f"atom_s={rn_audit['atom_shared']:3d} ex2={rn_audit['ex2_approx']:3d} "
            f"div_rn={rn_audit['div_rn']} rcp_rn={rn_audit['rcp_rn']} | "
            f"raw={raw_sha[:12]} rn={rn_sha[:12]}"
        )

    (out_dir / "MANIFEST.sha256").write_text("\n".join(sha_lines) + "\n")
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("ALL_12_EXTRACTED_AND_AUDITED_OK")


if __name__ == "__main__":
    main()
