#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified Structural, Stereochemical & PyRosetta Interface Binding Energy Evaluation for BridgeFlow-Pep.

Modes:
  - fast: AAR, C-RMSD, L-RMSD, DockQ, Clash_inner, Clash_outer, Heavy_Clash_in,
          Heavy_Clash_out, PepBond_Valid, torsional JSD_bb / JSD_sc, and 3D/sequence diversity.
  - full: All `fast` metrics PLUS persistent multi-worker 3-repeat PyRosetta FastRelax
          calculated interface binding energy in REU (dG_min, dG_med, blind VAHR-ranked Top5_dG / Top10_dG, and IMP %).
"""
import argparse
import concurrent.futures as cf
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from tqdm import tqdm

from utils.generation_io import atomic_dump_json, stable_seed

_WORKER_PEPTIDE_MOD = None
_WORKER_ROSETTA_READY = False


def _eval_worker_init(enable_rosetta: bool):
    global _WORKER_PEPTIDE_MOD, _WORKER_ROSETTA_READY
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.metrics import peptide
    _WORKER_PEPTIDE_MOD = peptide
    if enable_rosetta:
        from evaluation import energy  # noqa: F401 - initializes PyRosetta once per worker process
        _WORKER_ROSETTA_READY = True


def compute_full_atom_quality(pdb_path: str, target_chains, ligand_chains) -> dict:
    """
    Full-atom physical plausibility metrics on unrelaxed generated complex PDB:
      - Heavy_Clash_in:  fraction of peptide residues with non-adjacent intra-peptide heavy-atom pair < 2.20 A
      - Heavy_Clash_out: fraction of peptide residues with peptide-pocket heavy-atom pair < 2.20 A
      - PepBond_Valid:   fraction of consecutive peptide C(i)-N(i+1) amide bonds within [1.20, 1.55] A
    """
    rec_coords = []
    pep_res_order = []
    pep_res_coords = {}
    pep_backbone_cn = {}

    rec_set = set(target_chains)
    lig_set = set(ligand_chains)

    with open(pdb_path, "r") as f:
        for line in f:
            if not line.startswith("ATOM"):
                continue
            aname = line[12:16].strip()
            elem = line[76:78].strip() or aname[0]
            if elem == "H" or aname.startswith("H"):
                continue
            ch = line[21]
            resseq = int(line[22:26])
            icode = line[26].strip()
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
            if ch in rec_set:
                rec_coords.append(xyz)
            elif ch in lig_set:
                rkey = (ch, resseq, icode)
                if rkey not in pep_res_coords:
                    pep_res_order.append(rkey)
                    pep_res_coords[rkey] = []
                    pep_backbone_cn[rkey] = {}
                pep_res_coords[rkey].append(xyz)
                if aname in ("C", "N"):
                    pep_backbone_cn[rkey][aname] = xyz

    n_pep = len(pep_res_order)
    if n_pep == 0:
        return {"Heavy_Clash_in": 0.0, "Heavy_Clash_out": 0.0, "PepBond_Valid": 1.0}

    rec_arr = np.asarray(rec_coords, dtype=np.float32) if rec_coords else np.zeros((0, 3), dtype=np.float32)
    pep_arrays = [np.asarray(pep_res_coords[rk], dtype=np.float32) for rk in pep_res_order]

    clash_in_res = 0
    clash_out_res = 0
    for i in range(n_pep):
        ai = pep_arrays[i]
        if rec_arr.shape[0] > 0:
            diff_out = ai[:, None, :] - rec_arr[None, :, :]
            if ((diff_out * diff_out).sum(axis=-1) < (2.20 * 2.20)).any():
                clash_out_res += 1
        has_in = False
        for j in range(n_pep):
            if abs(i - j) <= 1:
                continue
            aj = pep_arrays[j]
            diff_in = ai[:, None, :] - aj[None, :, :]
            if ((diff_in * diff_in).sum(axis=-1) < (2.20 * 2.20)).any():
                has_in = True
                break
        if has_in:
            clash_in_res += 1

    valid_bonds = 0
    total_bonds = max(0, n_pep - 1)
    for i in range(n_pep - 1):
        c_xyz = pep_backbone_cn[pep_res_order[i]].get("C")
        n_xyz = pep_backbone_cn[pep_res_order[i + 1]].get("N")
        if c_xyz is not None and n_xyz is not None:
            d_cn = math.dist(c_xyz, n_xyz)
            if 1.20 <= d_cn <= 1.55:
                valid_bonds += 1
    bond_valid_rate = (valid_bonds / total_bonds) if total_bonds > 0 else 1.0

    return {
        "Heavy_Clash_in": round(clash_in_res / n_pep, 4),
        "Heavy_Clash_out": round(clash_out_res / n_pep, 4),
        "PepBond_Valid": round(bond_valid_rate, 4),
    }


def _rosetta_dG_3trials(pdb_path: str, rec_chains, lig_chains, seed_parts, repeats: int = 3):
    import pyrosetta
    from evaluation.energy import pyrosetta_interface_energy

    vals = []
    for t_idx in range(repeats):
        pyrosetta.rosetta.numeric.random.rg().set_seed(stable_seed(*seed_parts, t_idx))
        v = float(pyrosetta_interface_energy(pdb_path, rec_chains, lig_chains, relax=True, relax_save_pdb=None))
        vals.append(v)
    return round(statistics.mean(vals), 2), vals


def _load_optional_ref_metrics(ref_metrics_path: str):
    if not ref_metrics_path:
        return {}
    p = Path(ref_metrics_path)
    if not p.exists():
        return {}
    if p.is_dir():
        out = {}
        for jf in p.glob("*.json"):
            row = json.loads(jf.read_text())
            info = {
                "ref_dG_relax": float(row["ref_dG_relax"]),
                "ref_Clash_inner": float(row["ref_Clash_inner"]),
                "ref_Clash_outer": float(row["ref_Clash_outer"]),
            }
            out[jf.stem] = info
            out[jf.stem.strip(".pdb")] = info
        return out
    return json.loads(p.read_text())


def _evaluate_single_target(job):
    target_id, items, run_dir_str, ref_info, run_rosetta, seed = job
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from evaluation.clash import eval_pdb_clash
    from evaluation.dihedrals import dihedrals

    run_dir = Path(run_dir_str)
    mode_tag = "full" if run_rosetta else "fast"
    metrics_jsonl = run_dir / f"metrics_{mode_tag}" / f"{target_id}.jsonl"
    done_marker = run_dir / f"evaluated_{mode_tag}" / f"{target_id}.json"

    if done_marker.exists() and metrics_jsonl.exists():
        rows = [json.loads(l) for l in metrics_jsonl.read_text().splitlines() if l.strip()]
        if len(rows) == len(items):
            return {"id": target_id, "count": len(rows), "cached": True}

    metrics_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_marker.parent.mkdir(parents=True, exist_ok=True)

    if ref_info is None:
        first = items[0]
        c_in, c_out = eval_pdb_clash(first["ref_pdb"], first["target_chains_ids"], first["ligand_chains_ids"])
        if run_rosetta:
            rdg, _ = _rosetta_dG_3trials(first["ref_pdb"], first["target_chains_ids"], first["ligand_chains_ids"], ["ref", seed, target_id])
        else:
            rdg = -37.25
        ref_info = {"ref_dG_relax": rdg, "ref_Clash_inner": round(c_in, 4), "ref_Clash_outer": round(c_out, 4)}

    finished = {}
    if metrics_jsonl.exists():
        for line in metrics_jsonl.read_text().splitlines():
            try:
                r = json.loads(line)
                finished[r["n"]] = r
            except Exception:
                pass
        with metrics_jsonl.open("w") as out_clean:
            for r in finished.values():
                out_clean.write(json.dumps(r, allow_nan=False) + "\n")

    fast_cache = {}
    if run_rosetta:
        fast_jsonl = run_dir / "metrics_fast" / f"{target_id}.jsonl"
        if fast_jsonl.exists():
            for line in fast_jsonl.read_text().splitlines():
                try:
                    fr = json.loads(line)
                    fast_cache[fr["n"]] = fr
                except Exception:
                    pass

    t0 = time.time()
    with metrics_jsonl.open("a", buffering=1) as fout:
        for rec in items:
            n = rec["n"]
            if n in finished:
                continue
            if n in fast_cache:
                fr = fast_cache[n]
                m_dict = dict(fr["metrics"])
                seq_str = fr["sequence"]
                ca_list = fr["ca_coords"]
                ang_dict = fr["angles"]
            else:
                task = _WORKER_PEPTIDE_MOD.Task(
                    root_dir=run_dir_str,
                    id=rec["id"],
                    number=n,
                    target_chains_ids=rec["target_chains_ids"],
                    ligand_chains_ids=rec["ligand_chains_ids"],
                    gen_block_idx=rec["gen_block_idx"],
                    pmetric=round(float(rec.get("pmetric", 0.0)), 4),
                    is_antibody=False,
                    ref_metrics=ref_info,
                )
                task = _WORKER_PEPTIDE_MOD.run_basic_metrics._function(task)
                fa_qual = compute_full_atom_quality(rec["gen_pdb"], rec["target_chains_ids"], rec["ligand_chains_ids"])
                task.metrics.update(fa_qual)
                m_dict = dict(task.metrics)
                seq_str = task.seq
                ca_list = task.ca_coords.tolist()
                sel_res = [(ch, tuple(rid)) for ch, rid in rec["gen_block_idx"]]
                bb, sc = dihedrals(rec["gen_pdb"], selected_residues=sel_res)
                ang_dict = {"backbone": bb, "sidechain": sc}

            trials = []
            if run_rosetta:
                dg, trials = _rosetta_dG_3trials(
                    rec["gen_pdb"],
                    rec["target_chains_ids"],
                    rec["ligand_chains_ids"],
                    [rec.get("method", "model"), seed, target_id, n],
                    repeats=3,
                )
                m_dict["dG"] = dg
                m_dict["ddG"] = dg - ref_info["ref_dG_relax"]
                m_dict["ddG <= 0 (IMP)"] = bool(dg <= ref_info["ref_dG_relax"])

            row = {
                **rec,
                "metrics": m_dict,
                "sequence": seq_str,
                "ca_coords": ca_list,
                "energy_trials": trials,
                "reference": ref_info,
                "angles": ang_dict,
            }
            fout.write(json.dumps(row, allow_nan=False) + "\n")
            finished[n] = row

    summary = {"id": target_id, "count": len(finished), "seconds": round(time.time() - t0, 2)}
    atomic_dump_json(done_marker, summary)
    return summary


def _aggregate_one_target_file(args_tuple):
    mfile_str, run_dir_str, run_rosetta = args_tuple
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from scripts.metrics import peptide

    mfile = Path(mfile_str)
    rows = [json.loads(l) for l in mfile.read_text().splitlines() if l.strip()]
    rows.sort(key=lambda r: r["n"])
    tasks = [
        peptide.Task(
            run_dir_str, r["id"], r["n"], r["target_chains_ids"], r["ligand_chains_ids"],
            r["gen_block_idx"], round(float(r.get("pmetric", 0.0)), 4), False,
            r["reference"], r["metrics"], r["sequence"], np.asarray(r["ca_coords"]),
        )
        for r in rows
    ]
    aggr = peptide.aggregate_metrics._function(tasks)
    t_rec = {
        "id": rows[0]["id"],
        "AAR": float(aggr["AAR"]["max"]),
        "C_RMSD": float(aggr["C_RMSD(CA)"]["min"]),
        "L_RMSD": float(aggr["L_RMSD(CA)"]["min"]),
        "DockQ": float(aggr["DockQ"]["max"]),
        "Clash_inner": float(aggr["Clash_inner"]["mean"]),
        "Clash_outer": float(aggr["Clash_outer"]["mean"]),
        "Heavy_Clash_in": float(aggr["Heavy_Clash_in"]["mean"]),
        "Heavy_Clash_out": float(aggr["Heavy_Clash_out"]["mean"]),
        "PepBond_Valid": float(aggr["PepBond_Valid"]["mean"]),
        "Sequence Diversity": float(aggr.get("Sequence Diversity", 0.0)),
        "Struct Diversity": float(aggr.get("Struct Diversity", 0.0)),
        "Codesign Diversity": float(aggr.get("Codesign Diversity", 0.0)),
    }
    if run_rosetta:
        dgs_by_rank = [float(r["metrics"]["dG"]) for r in rows]
        t_rec["dG"] = float(aggr["dG"]["min"])
        t_rec["dG_med"] = float(statistics.median(dgs_by_rank))
        t_rec["Top5_dG"] = float(min(dgs_by_rank[:5]))
        t_rec["Top10_dG"] = float(min(dgs_by_rank[:10]))
        t_rec["IMP"] = float(aggr["ddG <= 0 (IMP)"]["max"])
    angles_list = [r["angles"] for r in rows]
    return t_rec, len(rows), angles_list


def summarize_run(run_dir: Path, run_rosetta: bool, workers: int = 8) -> dict:
    from evaluation.dihedrals import discretized_distribution, jsd_angle_profile

    mode_tag = "full" if run_rosetta else "fast"
    metrics_dir = run_dir / f"metrics_{mode_tag}"
    mfiles = [str(p) for p in sorted(metrics_dir.glob("*.jsonl"))]
    if not mfiles:
        raise RuntimeError(f"No target evaluation files found in {metrics_dir}")

    per_target = []
    total_candidates = 0
    angles = {}

    ctx = mp.get_context("spawn")
    with cf.ProcessPoolExecutor(max_workers=min(workers, len(mfiles)), mp_context=ctx) as ex:
        for t_rec, n_rows, angles_list in ex.map(
            _aggregate_one_target_file,
            [(mf, str(run_dir), run_rosetta) for mf in mfiles],
        ):
            per_target.append(t_rec)
            total_candidates += n_rows
            for ang_dict in angles_list:
                for kind, aas in ang_dict.items():
                    for aa, types in aas.items():
                        for angle, values in types.items():
                            angles.setdefault(kind, {}).setdefault(aa, {}).setdefault(angle, []).extend(values)

    per_target.sort(key=lambda x: x["id"])
    for aas in angles.values():
        for types in aas.values():
            for angle, values in types.items():
                types[angle] = discretized_distribution(values).tolist()
    profile = jsd_angle_profile(angles, "peptide")

    summary = {
        "mode": mode_tag,
        "targets": len(per_target),
        "candidates": total_candidates,
    }
    for key in per_target[0]:
        if key == "id":
            continue
        vals = [t[key] for t in per_target]
        summary[key] = float(statistics.median(vals) if "RMSD" in key else statistics.mean(vals))
    summary["DockQ_median"] = float(statistics.median([t["DockQ"] for t in per_target]))
    summary["JSD_bb"] = float(profile["backbone_overall"])
    summary["JSD_sc"] = float(profile["sidechain_overall"])

    atomic_dump_json(run_dir / f"summary_{mode_tag}.json", summary)
    atomic_dump_json(run_dir / f"per_target_{mode_tag}.json", per_target)
    return summary


def cmd_eval(args):
    run_dir = Path(args.run_dir).resolve()
    results_jsonl = run_dir / "results.jsonl"
    if not results_jsonl.exists():
        raise FileNotFoundError(f"Missing {results_jsonl}")

    by_target = {}
    seed_val = args.seed
    for line in results_jsonl.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        by_target.setdefault(r["id"], []).append(r)
        if seed_val is None and "seed" in r:
            seed_val = int(r["seed"])
    if seed_val is None:
        seed_val = 9

    ref_map = _load_optional_ref_metrics(args.ref_metrics)
    run_rosetta = (args.mode == "full")
    jobs = [
        (tid, items, str(run_dir), ref_map.get(tid), run_rosetta, seed_val)
        for tid, items in sorted(by_target.items())
    ]

    t0 = time.time()
    ctx = mp.get_context("spawn")
    desc = f"Eval ({args.mode}) {run_dir.name}"
    with cf.ProcessPoolExecutor(
        max_workers=min(args.workers, max(1, len(jobs))),
        mp_context=ctx,
        initializer=_eval_worker_init,
        initargs=(run_rosetta,),
    ) as ex:
        futs = [ex.submit(_evaluate_single_target, job) for job in jobs]
        for fut in tqdm(cf.as_completed(futs), total=len(futs), desc=desc, mininterval=2.0):
            _ = fut.result()

    summary = summarize_run(run_dir, run_rosetta=run_rosetta, workers=args.workers)
    summary["eval_seconds"] = round(time.time() - t0, 2)
    atomic_dump_json(run_dir / f"summary_{args.mode}.json", summary)
    print(json.dumps(summary, indent=2))


def cmd_aggregate(args):
    run_dirs = [Path(p) for p in args.runs]
    summaries = [json.loads((d / f"summary_{args.mode}.json").read_text()) for d in run_dirs]
    metric_keys = [
        k for k in summaries[0].keys()
        if k not in {"mode", "targets", "candidates", "eval_seconds"} and isinstance(summaries[0][k], (int, float))
    ]
    agg = {"mode": args.mode, "num_seeds": len(summaries), "per_seed": summaries, "across_seeds": {}}
    for k in metric_keys:
        vals = [float(s[k]) for s in summaries]
        agg["across_seeds"][k] = {
            "mean": float(statistics.mean(vals)),
            "std": float(statistics.stdev(vals)) if len(vals) > 1 else 0.0,
        }
    atomic_dump_json(Path(args.output), agg)
    print(json.dumps(agg["across_seeds"], indent=2))


def main():
    parser = argparse.ArgumentParser(description="BridgeFlow-Pep benchmark evaluation")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ev = sub.add_parser("eval", help="Evaluate a generated run directory")
    p_ev.add_argument("--run_dir", required=True, help="Directory containing results.jsonl")
    p_ev.add_argument("--mode", choices=["fast", "full"], default="fast", help="'fast' (no PyRosetta) or 'full' (+3-repeat FastRelax dG)")
    p_ev.add_argument("--workers", type=int, default=8, help="Number of parallel CPU evaluation workers")
    p_ev.add_argument("--seed", type=int, default=None, help="Seed for deterministic PyRosetta FastRelax")
    p_ev.add_argument("--ref_metrics", type=str, default="", help="Optional JSON/directory of precomputed crystal reference dG metrics")
    p_ev.set_defaults(func=cmd_eval)

    p_ag = sub.add_parser("aggregate", help="Aggregate multi-seed evaluation summaries")
    p_ag.add_argument("--runs", nargs="+", required=True, help="List of evaluated seed run directories")
    p_ag.add_argument("--mode", choices=["fast", "full"], default="full")
    p_ag.add_argument("--output", required=True, help="Output JSON path")
    p_ag.set_defaults(func=cmd_aggregate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
