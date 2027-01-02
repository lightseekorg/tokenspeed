#!/usr/bin/env python3
"""Export NVIDIA B300 CUDA PTX + metadata for all DeepInfer Triton sampling kernels.

Compiles all 10 kernels (11 instantiations with draw_kernel wide=False/True)
for canonical V=163840, groups=2048, slots=128 under BOTH:
  - default Triton CUDA launch options (enable_fp_fusion=True by default)
  - explicit enable_fp_fusion=False
"""

import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "pkg"))

import torch
import torch.nn.functional as F
import tokenspeed_triton as triton

from tokenspeed_kernel.thirdparty.deepinfer.triton import _draw, _math, _transform, sampling


VOCAB = 163840
GROUPS = 2048
SLOTS = 128
ROWS = 4


def parse_ptx_header(ptx_text: str) -> dict:
    lines = ptx_text.splitlines()
    target = None
    version = None
    entry_names = []
    reqntid = []
    maxntid = []
    shared_decls = []
    params = []
    in_entry_params = False
    for line in lines:
        s = line.strip()
        if s.startswith(".version "):
            version = s
        elif s.startswith(".target "):
            target = s
        elif ".visible .entry " in s or ".entry " in s:
            m = re.search(r"\.entry\s+([^\s(]+)", s)
            if m:
                entry_names.append(m.group(1))
            in_entry_params = True
        elif in_entry_params:
            if s.startswith(".param "):
                params.append(s.rstrip(","))
            elif s.startswith(")"):
                in_entry_params = False
        if s.startswith(".reqntid "):
            reqntid.append(s)
        if s.startswith(".maxntid "):
            maxntid.append(s)
        if ".shared " in s and not s.startswith("//"):
            shared_decls.append(s)

    # PTX-level opcode counts (excluding comments/directives/labels)
    op_counts = {
        "bar_sync": 0,
        "bar_other": 0,
        "shfl": 0,
        "atom": 0,
        "ld_total": 0,
        "ld_global": 0,
        "ld_shared": 0,
        "ld_param": 0,
        "st_total": 0,
        "st_global": 0,
        "st_shared": 0,
        "fma_f32": 0,
        "add_sub_mul_f32_unmarked": 0,
        "add_sub_mul_f32_rn": 0,
        "div_f32": 0,
        "ex2_lg2": 0,
        "vote_redux": 0,
        "ptx_insns_approx": 0,
    }
    in_body = False
    for line in lines:
        s = line.strip()
        if not s or s.startswith("//"):
            continue
        if s == "{":
            in_body = True
            continue
        if s == "}":
            in_body = False
            continue
        if not in_body:
            continue
        if s.startswith(".") or s.endswith(":"):
            continue
        # Strip optional guard predicate @p or @!p
        body = re.sub(r"^@!?\S+\s+", "", s)
        tok = body.split()[0] if body.split() else ""
        if not tok:
            continue
        op_counts["ptx_insns_approx"] += 1
        if tok.startswith("bar.sync") or tok.startswith("barrier.sync"):
            op_counts["bar_sync"] += 1
        elif tok.startswith("bar.") or tok.startswith("barrier."):
            op_counts["bar_other"] += 1
        if tok.startswith("shfl."):
            op_counts["shfl"] += 1
        if tok.startswith("atom.") or tok.startswith("red."):
            op_counts["atom"] += 1
        if tok.startswith("ld."):
            op_counts["ld_total"] += 1
            if ".global" in tok:
                op_counts["ld_global"] += 1
            elif ".shared" in tok:
                op_counts["ld_shared"] += 1
            elif ".param" in tok:
                op_counts["ld_param"] += 1
        if tok.startswith("st."):
            op_counts["st_total"] += 1
            if ".global" in tok:
                op_counts["st_global"] += 1
            elif ".shared" in tok:
                op_counts["st_shared"] += 1
        if tok.startswith("fma.") and ".f32" in tok:
            op_counts["fma_f32"] += 1
        if re.match(r"^(add|sub|mul)(\.ftz)?\.f32$", tok):
            op_counts["add_sub_mul_f32_unmarked"] += 1
        if re.match(r"^(add|sub|mul)\.rn(\.ftz)?\.f32$", tok):
            op_counts["add_sub_mul_f32_rn"] += 1
        if tok.startswith("div.") and ".f32" in tok:
            op_counts["div_f32"] += 1
        if tok.startswith("ex2.") or tok.startswith("lg2."):
            op_counts["ex2_lg2"] += 1
        if tok.startswith("vote.") or tok.startswith("redux."):
            op_counts["vote_redux"] += 1

    return {
        "ptx_lines": len(lines),
        "ptx_bytes": len(ptx_text.encode("utf-8")),
        "version": version,
        "target": target,
        "entry_names": entry_names,
        "reqntid": reqntid,
        "maxntid": maxntid,
        "shared_decls": shared_decls,
        "params": params,
        "ptx_op_counts": op_counts,
    }


def extract_compiled_meta(compiled) -> dict:
    meta = getattr(compiled, "metadata", None)
    meta_dict = {}
    if meta is not None:
        if hasattr(meta, "_asdict"):
            raw = meta._asdict()
        elif hasattr(meta, "__dict__"):
            raw = dict(meta.__dict__)
        else:
            raw = {k: getattr(meta, k) for k in dir(meta) if not k.startswith("_")}
        for k, v in raw.items():
            if isinstance(v, (int, float, str, bool, type(None))):
                meta_dict[k] = v
            else:
                meta_dict[k] = repr(v)
    return {
        "compiled_name": getattr(compiled, "name", None),
        "n_regs": getattr(compiled, "n_regs", None),
        "n_spills": getattr(compiled, "n_spills", None),
        "metadata": meta_dict,
    }


def make_inputs(device):
    torch.manual_seed(42)
    table = torch.tensor(_math.EXP2_COEFFICIENTS, device=device, dtype=torch.int32)
    logits = torch.randn((ROWS, VOCAB), device=device, dtype=torch.float32)
    temperatures = torch.tensor([1.0, 0.7, 0.0, 1.2], device=device, dtype=torch.float32)
    top_ps = torch.tensor([0.9, 0.95, 1.0, 0.8], device=device, dtype=torch.float32)
    top_ks = torch.tensor([50, 0, -1, 1000], device=device, dtype=torch.int32)
    max_gaps = torch.tensor([float("inf"), 5.0, float("inf"), 3.0], device=device, dtype=torch.float32)
    seeds = torch.tensor([12345, 67890, 11111, 22222], device=device, dtype=torch.int64)
    positions = torch.tensor([0, 1, 2, 3], device=device, dtype=torch.int64)
    eos = 2

    sorted_logits, order = torch.sort(logits, descending=True, stable=True)

    bound = max(64, 1 << (VOCAB - 1).bit_length())
    threads = min(256, bound // 8)
    block = min(512, bound)
    blocks = (VOCAB + block - 1) // block
    groups, slots = sampling._layout(VOCAB)
    assert groups == GROUPS and slots == SLOTS, (groups, slots)

    stats = torch.empty((ROWS, 4), device=device, dtype=torch.float32)
    parts = torch.empty((ROWS, blocks), device=device, dtype=torch.int64)
    threshold = torch.empty(ROWS, device=device, dtype=torch.float32)
    cut_id = torch.empty(ROWS, device=device, dtype=torch.int32)
    filtered = torch.empty_like(stats)
    probs = torch.empty_like(logits)
    mass = torch.empty((ROWS, groups), device=device, dtype=torch.int64)
    ids = torch.empty(ROWS, device=device, dtype=torch.int32)

    draft_logits = torch.randn((ROWS, VOCAB), device=device, dtype=torch.float32)
    draft_probs = torch.softmax(draft_logits, dim=-1).contiguous()
    draft_ids = torch.tensor([10, 20, 30, 40], device=device, dtype=torch.int32)
    verify = torch.tensor([True, True, False, True], device=device, dtype=torch.bool)

    return {
        "table": table,
        "logits": logits,
        "sorted_logits": sorted_logits,
        "order": order,
        "temperatures": temperatures,
        "top_ps": top_ps,
        "top_ks": top_ks,
        "max_gaps": max_gaps,
        "seeds": seeds,
        "positions": positions,
        "eos": eos,
        "bound": bound,
        "threads": threads,
        "block": block,
        "blocks": blocks,
        "groups": groups,
        "slots": slots,
        "stats": stats,
        "parts": parts,
        "threshold": threshold,
        "cut_id": cut_id,
        "filtered": filtered,
        "probs": probs,
        "mass": mass,
        "ids": ids,
        "draft_probs": draft_probs,
        "draft_ids": draft_ids,
        "verify": verify,
    }


def run_export_mode(mode_name: str, launch_opts: dict, out_dir: Path, device):
    out_dir.mkdir(parents=True, exist_ok=True)
    inp = make_inputs(device)
    records = {}

    def record(name: str, module_src: str, grid, args_desc: dict, constexprs: dict, compiled):
        torch.cuda.synchronize()
        ptx = compiled.asm["ptx"]
        cubin = compiled.asm.get("cubin", b"")
        ptx_path = out_dir / f"{name}.ptx"
        ptx_path.write_text(ptx, encoding="utf-8")
        cubin_sha = None
        if isinstance(cubin, (bytes, bytearray)) and len(cubin) > 0:
            cubin_path = out_dir / f"{name}.cubin"
            cubin_path.write_bytes(bytes(cubin))
            cubin_sha = hashlib.sha256(bytes(cubin)).hexdigest()
        ptx_sha = hashlib.sha256(ptx.encode("utf-8")).hexdigest()
        hdr = parse_ptx_header(ptx)
        cmeta = extract_compiled_meta(compiled)
        rec = {
            "name": name,
            "mode": mode_name,
            "source_file": module_src,
            "launch_options": launch_opts,
            "grid": list(grid),
            "constexprs": constexprs,
            "args_desc": args_desc,
            "ptx_path": str(ptx_path),
            "ptx_sha256": ptx_sha,
            "cubin_sha256": cubin_sha,
            "cubin_bytes": len(cubin) if isinstance(cubin, (bytes, bytearray)) else 0,
            "triton": cmeta,
            "ptx_summary": hdr,
        }
        records[name] = rec
        print(
            f"[{mode_name}] {name:22s} lines={hdr['ptx_lines']:5d} insns~={hdr['ptx_op_counts']['ptx_insns_approx']:5d} "
            f"warps={cmeta['metadata'].get('num_warps')} smem={cmeta['metadata'].get('shared')} "
            f"unmarked_fp32={hdr['ptx_op_counts']['add_sub_mul_f32_unmarked']} "
            f"rn_fp32={hdr['ptx_op_counts']['add_sub_mul_f32_rn']} target={hdr['target']}"
        )

    # 1. lse_kernel
    lse_bd = min(8192, inp["bound"])
    lse_levels = inp["threads"].bit_length() - 1
    c = _transform.lse_kernel[(ROWS,)](
        inp["table"],
        inp["logits"],
        inp["temperatures"],
        inp["stats"],
        VOCAB,
        lse_bd,
        inp["threads"],
        lse_levels,
        **launch_opts,
    )
    record(
        "lse_kernel",
        "_transform.py",
        (ROWS,),
        {"table": "i32[3,64]", "x": f"f32[{ROWS},{VOCAB}]", "temperatures": f"f32[{ROWS}]", "stats": f"f32[{ROWS},4]"},
        {"VOCAB": VOCAB, "BD": lse_bd, "THREADS": inp["threads"], "LEVELS": lse_levels},
        c,
    )

    # 2. quantile_parts_kernel
    tasks = ROWS * inp["blocks"]
    qp_programs = min(tasks, sampling._MAX_CORE_DIM)
    c = _transform.quantile_parts_kernel[(qp_programs,)](
        inp["table"],
        inp["sorted_logits"],
        inp["temperatures"],
        inp["top_ps"],
        inp["top_ks"],
        inp["stats"],
        inp["parts"],
        tasks,
        qp_programs,
        VOCAB,
        inp["blocks"],
        inp["block"],
        **launch_opts,
    )
    record(
        "quantile_parts_kernel",
        "_transform.py",
        (qp_programs,),
        {
            "table": "i32[3,64]",
            "sorted_x": f"f32[{ROWS},{VOCAB}]",
            "temperatures": f"f32[{ROWS}]",
            "top_ps": f"f32[{ROWS}]",
            "top_ks": f"i32[{ROWS}]",
            "stats": f"f32[{ROWS},4]",
            "parts": f"i64[{ROWS},{inp['blocks']}]",
            "tasks": f"i32({tasks}, do_not_specialize)",
            "programs": f"i32({qp_programs}, do_not_specialize)",
        },
        {"VOCAB": VOCAB, "BLOCKS": inp["blocks"], "BLOCK": inp["block"]},
        c,
    )
    cdf = inp["parts"].cumsum(-1)

    # 3. cutoff_kernel
    block_levels = inp["block"].bit_length() - 1
    row_levels = VOCAB.bit_length()
    cdf_bound = 1 << (inp["blocks"] - 1).bit_length()
    c = _transform.cutoff_kernel[(ROWS,)](
        inp["table"],
        inp["sorted_logits"],
        inp["order"],
        inp["temperatures"],
        inp["top_ps"],
        inp["top_ks"],
        inp["max_gaps"],
        inp["stats"],
        cdf,
        inp["threshold"],
        inp["cut_id"],
        VOCAB,
        inp["blocks"],
        inp["block"],
        block_levels,
        row_levels,
        cdf_bound,
        **launch_opts,
    )
    record(
        "cutoff_kernel",
        "_transform.py",
        (ROWS,),
        {
            "table": "i32[3,64]",
            "sorted_x": f"f32[{ROWS},{VOCAB}]",
            "order": f"i64[{ROWS},{VOCAB}]",
            "temperatures": f"f32[{ROWS}]",
            "top_ps": f"f32[{ROWS}]",
            "top_ks": f"i32[{ROWS}]",
            "max_gaps": f"f32[{ROWS}]",
            "stats": f"f32[{ROWS},4]",
            "cdf": f"i64[{ROWS},{inp['blocks']}]",
            "threshold": f"f32[{ROWS}]",
            "cut_id": f"i32[{ROWS}]",
        },
        {
            "VOCAB": VOCAB,
            "BLOCKS": inp["blocks"],
            "BLOCK": inp["block"],
            "BLOCK_LEVELS": block_levels,
            "ROW_LEVELS": row_levels,
            "CDF_BOUND": cdf_bound,
        },
        c,
    )

    # 4. filter_stats_kernel
    fs_bd = min(2048, inp["bound"])
    c = _transform.filter_stats_kernel[(ROWS,)](
        inp["table"],
        inp["logits"],
        inp["temperatures"],
        inp["stats"],
        inp["threshold"],
        inp["cut_id"],
        inp["filtered"],
        VOCAB,
        fs_bd,
        inp["threads"],
        lse_levels,
        **launch_opts,
    )
    record(
        "filter_stats_kernel",
        "_transform.py",
        (ROWS,),
        {
            "table": "i32[3,64]",
            "x": f"f32[{ROWS},{VOCAB}]",
            "temperatures": f"f32[{ROWS}]",
            "stats": f"f32[{ROWS},4]",
            "threshold": f"f32[{ROWS}]",
            "cut_id": f"i32[{ROWS}]",
            "output": f"f32[{ROWS},4]",
        },
        {"VOCAB": VOCAB, "BD": fs_bd, "THREADS": inp["threads"], "LEVELS": lse_levels},
        c,
    )

    # 5. probabilities_kernel
    prob_programs = min(inp["blocks"], max(1, sampling._MAX_CORE_DIM // ROWS))
    c = _transform.probabilities_kernel[(ROWS, prob_programs)](
        inp["table"],
        inp["logits"],
        inp["temperatures"],
        inp["filtered"],
        inp["threshold"],
        inp["cut_id"],
        inp["probs"],
        prob_programs,
        inp["eos"],
        VOCAB,
        inp["block"],
        **launch_opts,
    )
    record(
        "probabilities_kernel",
        "_transform.py",
        (ROWS, prob_programs),
        {
            "table": "i32[3,64]",
            "x": f"f32[{ROWS},{VOCAB}]",
            "temperatures": f"f32[{ROWS}]",
            "stats": f"f32[{ROWS},4]",
            "threshold": f"f32[{ROWS}]",
            "cut_id": f"i32[{ROWS}]",
            "output": f"f32[{ROWS},{VOCAB}]",
            "step": f"i32({prob_programs}, do_not_specialize)",
            "EOS": f"i32({inp['eos']}, do_not_specialize)",
        },
        {"VOCAB": VOCAB, "BLOCK": inp["block"]},
        c,
    )

    # 6. group_mass_kernel
    c = _draw.group_mass_kernel[(ROWS,)](
        inp["probs"],
        inp["mass"],
        VOCAB,
        GROUPS,
        **launch_opts,
    )
    record(
        "group_mass_kernel",
        "_draw.py",
        (ROWS,),
        {"p": f"f32[{ROWS},{VOCAB}]", "pg": f"i64[{ROWS},{GROUPS}]"},
        {"VOCAB": VOCAB, "GROUPS": GROUPS},
        c,
    )
    cdf_p = inp["mass"].cumsum(-1)

    # 7a. draw_kernel (wide=False)
    masses_narrow = cdf_p[:, -1].contiguous()
    draw_out_narrow = torch.empty_like(masses_narrow)
    c = _draw.draw_kernel[(masses_narrow.numel(),)](
        masses_narrow,
        inp["seeds"],
        inp["positions"],
        draw_out_narrow,
        False,
        **launch_opts,
    )
    record(
        "draw_kernel_wide_false",
        "_draw.py",
        (masses_narrow.numel(),),
        {
            "masses": f"i64[{ROWS}]",
            "seeds": f"i64[{ROWS}]",
            "positions": f"i64[{ROWS}]",
            "output": f"i64[{ROWS}]",
        },
        {"WIDE": False},
        c,
    )

    # 8. grouped_draw_kernel
    slot_levels = SLOTS.bit_length() - 1
    c = _draw.grouped_draw_kernel[(ROWS,)](
        inp["probs"],
        cdf_p,
        inp["seeds"],
        inp["positions"],
        inp["ids"],
        VOCAB,
        GROUPS,
        SLOTS,
        slot_levels,
        **launch_opts,
    )
    record(
        "grouped_draw_kernel",
        "_draw.py",
        (ROWS,),
        {
            "p": f"f32[{ROWS},{VOCAB}]",
            "cdf": f"i64[{ROWS},{GROUPS}]",
            "seeds": f"i64[{ROWS}]",
            "positions": f"i64[{ROWS}]",
            "output": f"i32[{ROWS}]",
        },
        {"VOCAB": VOCAB, "GROUPS": GROUPS, "SLOTS": SLOTS, "SLOT_LEVELS": slot_levels},
        c,
    )

    # Prepare speculative verification tensors matching sampling.py
    candidates = torch.where(inp["verify"], inp["draft_ids"], inp["ids"].clamp_min(0)).to(torch.int64)
    q = torch.where(inp["verify"][:, None], inp["draft_probs"], inp["probs"])
    mass_q_groups = torch.empty((ROWS, GROUPS), dtype=torch.int64, device=device)
    _draw.group_mass_kernel[(ROWS,)](q, mass_q_groups, VOCAB, GROUPS, **launch_opts)
    cdf_q = mass_q_groups.cumsum(-1)
    mass_p = cdf_p[:, -1:]
    mass_q = cdf_q[:, -1:]
    boundaries = F.pad(mass_q * cdf_p - mass_p * cdf_q, (1, 0))
    ps = (mass_q * sampling._weights(inp["probs"].gather(1, candidates[:, None]))).flatten()
    qs = (mass_p * sampling._weights(q.gather(1, candidates[:, None]))).flatten()

    # 7b. draw_kernel (wide=True)
    rejection_draw = torch.empty_like(qs)
    c = _draw.draw_kernel[(qs.numel(),)](
        qs,
        inp["seeds"],
        inp["positions"],
        rejection_draw,
        True,
        **launch_opts,
    )
    record(
        "draw_kernel_wide_true",
        "_draw.py",
        (qs.numel(),),
        {
            "masses": f"i64[{ROWS}]",
            "seeds": f"i64[{ROWS}]",
            "positions": f"i64[{ROWS}]",
            "output": f"i64[{ROWS}]",
        },
        {"WIDE": True},
        c,
    )

    offsets = torch.arange(SLOTS, device=device) * GROUPS
    heights = sampling._local_heights(
        inp["probs"], q, candidates % GROUPS, offsets, mass_p, mass_q, boundaries
    )
    interval = torch.empty((3, ROWS), dtype=torch.int64, device=device)
    accepted = torch.empty_like(inp["verify"])
    group_levels = GROUPS.bit_length() - 1

    # 9. tree_kernel
    c = _draw.tree_kernel[(ROWS,)](
        boundaries,
        heights,
        candidates,
        ps,
        rejection_draw,
        inp["verify"],
        interval,
        accepted,
        ROWS,
        GROUPS,
        SLOTS,
        group_levels,
        slot_levels,
        **launch_opts,
    )
    record(
        "tree_kernel",
        "_draw.py",
        (ROWS,),
        {
            "boundaries": f"i64[{ROWS},{GROUPS+1}]",
            "heights": f"i64[{ROWS},{SLOTS+1}]",
            "candidates": f"i64[{ROWS}]",
            "pstar": f"i64[{ROWS}]",
            "draws": f"i64[{ROWS}]",
            "verify": f"bool[{ROWS}]",
            "interval": f"i64[3,{ROWS}]",
            "accepted": f"bool[{ROWS}]",
            "rows": f"i32({ROWS}, do_not_specialize)",
        },
        {
            "GROUPS": GROUPS,
            "SLOTS": SLOTS,
            "GROUP_LEVELS": group_levels,
            "SLOT_LEVELS": slot_levels,
        },
        c,
    )

    selected = interval[0] // SLOTS
    other = sampling._local_heights(
        inp["probs"], q, selected, offsets, mass_p, mass_q, boundaries
    )

    # 10. slot_kernel
    c = _draw.slot_kernel[(ROWS,)](
        other,
        interval,
        inp["verify"],
        inp["ids"],
        ROWS,
        GROUPS,
        SLOTS,
        slot_levels,
        **launch_opts,
    )
    record(
        "slot_kernel",
        "_draw.py",
        (ROWS,),
        {
            "heights": f"i64[{ROWS},{SLOTS+1}]",
            "interval": f"i64[3,{ROWS}]",
            "verify": f"bool[{ROWS}]",
            "output": f"i32[{ROWS}]",
            "rows": f"i32({ROWS}, do_not_specialize)",
        },
        {"GROUPS": GROUPS, "SLOTS": SLOTS, "LEVELS": slot_levels},
        c,
    )

    return records


def main():
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    env_info = {
        "device_name": props.name,
        "compute_capability": f"{props.major}.{props.minor}",
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "hip_version": torch.version.hip,
        "triton_version": triton.__version__,
        "triton_file": triton.__file__,
        "native_fma_constexpr": bool(_math._NATIVE_FMA),
        "sampling_launch_options": sampling._LAUNCH_OPTIONS,
        "canonical": {"VOCAB": VOCAB, "GROUPS": GROUPS, "SLOTS": SLOTS, "ROWS": ROWS},
    }
    print("ENV:", json.dumps(env_info, indent=2))

    # End-to-end smoke check via triton_deepinfer_sample
    inp = make_inputs(device)
    ids_ord, probs_ord, acc_ord = sampling.triton_deepinfer_sample(
        inp["logits"],
        inp["temperatures"],
        inp["top_ps"],
        inp["top_ks"],
        inp["seeds"],
        inp["positions"],
        draft_probs=None,
        draft_ids=None,
        verify=None,
        eos_token_id=inp["eos"],
        table=inp["table"],
        max_gaps=inp["max_gaps"],
    )
    ids_ver, probs_ver, acc_ver = sampling.triton_deepinfer_sample(
        inp["logits"],
        inp["temperatures"],
        inp["top_ps"],
        inp["top_ks"],
        inp["seeds"],
        inp["positions"],
        draft_probs=inp["draft_probs"],
        draft_ids=inp["draft_ids"],
        verify=inp["verify"],
        eos_token_id=inp["eos"],
        table=inp["table"],
        max_gaps=inp["max_gaps"],
    )
    torch.cuda.synchronize()
    print("E2E smoke OK: ord_ids=", ids_ord.tolist(), "ver_ids=", ids_ver.tolist(), "acc=", acc_ver.tolist())

    default_recs = run_export_mode("default", {}, ROOT / "ptx", device)
    nofuse_recs = run_export_mode("nofuse", {"enable_fp_fusion": False}, ROOT / "ptx_nofuse", device)

    manifest = {
        "env": env_info,
        "default": default_recs,
        "nofuse": nofuse_recs,
    }
    manifest_path = ROOT / "meta" / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("Wrote manifest to", manifest_path)


if __name__ == "__main__":
    main()
