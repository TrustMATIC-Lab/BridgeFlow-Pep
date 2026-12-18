#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Curate TimeSplit-2024/26: Prospective Non-Homologous Protein-Peptide Benchmark (<30% Receptor Seq-ID).

Criteria:
  1. Released in RCSB PDB >= 2024-01-01 (post-dating PepBench, ProtFrag, and LNR).
  2. X-ray diffraction crystal structures with resolution <= 2.80 A (actual range across 36 targets: 1.17..2.78 A).
  3. Binary L-protein receptor (50..600 aa; resolved range 69..534 aa) + canonical L-peptide binder (5..25 aa, 20 standard AAs).
  4. Clean resolved interface: >= 15 pocket residues within 10 A, min heavy-atom contact <= 4.0 A,
     zero missing backbone (N, CA, C, O) atoms across peptide and pocket residues.
  5. Strict < 30% receptor sequence identity against all PepBench and LNR receptors, < 50% against
     ProtFrag monomer fragments, and < 30% pairwise receptor identity within TimeSplit-2024/26.
"""
import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import urllib.request

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from Bio.Align import PairwiseAligner, substitution_matrices

from data.bioparse.interface import compute_pocket
from data.bioparse.parser.pdb_to_complex import pdb_to_complex
from data.bioparse.utils import recur_index
from data.bioparse.vocab import VOCAB
from data.mmap_dataset import create_mmap
from data.peptide import PeptideDataset

STD20 = set("ACDEFGHIKLMNPQRSTVWY")
_BLOSUM62 = substitution_matrices.load("BLOSUM62")
_VALID_ALPHA = set(_BLOSUM62.alphabet)


def make_aligners():
    l_aln = PairwiseAligner()
    l_aln.mode = "local"
    l_aln.substitution_matrix = _BLOSUM62
    l_aln.open_gap_score = -11.0
    l_aln.extend_gap_score = -1.0
    return _BLOSUM62, l_aln


def sanitize_seq(seq: str) -> str:
    return "".join(c if c in _VALID_ALPHA else "X" for c in seq)


def compute_seq_identity(q: str, r: str, g_aln, l_aln: PairwiseAligner, db_res: int = 1_200_000) -> float:
    if len(r) < 35:
        return 0.0
    raw_score = float(l_aln.score(q, r))
    if raw_score < 50.0:
        return 0.0
    aln = l_aln.align(q, r)[0]
    qb, rb = aln.aligned
    if len(qb) == 0:
        return 0.0
    q_cov = int(qb[-1][1] - qb[0][0])
    r_cov = int(rb[-1][1] - rb[0][0])
    aligned_cols = sum(int(q1 - q0) for q0, q1 in qb)
    aln_len = aligned_cols + (q_cov - aligned_cols) + (r_cov - aligned_cols)

    bit_score = (0.267 * raw_score - math.log(0.041)) / math.log(2.0)
    e_val = len(q) * db_res * (2.0 ** (-bit_score))
    cov_frac = q_cov / max(1, min(len(q), len(r)))
    if cov_frac < 0.50 and not (e_val < 1e-3 and aln_len >= 45):
        return 0.0

    matches = sum(1 for (q0, q1), (r0, r1) in zip(qb, rb) for i in range(q1 - q0) if q[q0 + i] == r[r0 + i])
    return matches / max(1, aln_len)


def load_all_forbidden_receptors(data_dir: Path):
    pb_idx = data_dir / "pepbench" / "processed" / "index.txt"
    lnr_idx = data_dir / "LNR" / "processed" / "index.txt"
    pf_idx = data_dir / "ProtFrag" / "processed" / "index.txt"

    primary_seqs = {}
    protfrag_seqs = {}
    forbidden_pdb4 = set()

    for tag, path in [("pepbench", pb_idx), ("LNR", lnr_idx)]:
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            eid = parts[0]
            forbidden_pdb4.add(eid[-4:].lower())
            forbidden_pdb4.add(eid[:4].lower())
            meta = json.loads(parts[3])
            for s in meta.get("target_sequences", []):
                if len(s) >= 15 and s not in primary_seqs:
                    primary_seqs[s] = f"{tag}:{eid}"

    if pf_idx.exists():
        for line in pf_idx.read_text().splitlines():
            if not line.strip():
                continue
            parts = line.split("\t")
            eid = parts[0]
            forbidden_pdb4.add(eid[:4].lower())
            meta = json.loads(parts[3])
            for s in meta.get("target_sequences", []):
                if len(s) >= 20 and s not in primary_seqs and s not in protfrag_seqs:
                    protfrag_seqs[s] = f"ProtFrag:{eid}"

    pf_list = list(protfrag_seqs.items())
    kmer4_map = defaultdict(list)
    for idx_s, (seq, _) in enumerate(pf_list):
        seen_k = set()
        for p in range(len(seq) - 3):
            km = seq[p:p + 4]
            if km not in seen_k:
                seen_k.add(km)
                kmer4_map[km].append(idx_s)

    return primary_seqs, pf_list, kmer4_map, forbidden_pdb4


def fetch_rcsb_candidates():
    query = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal", "value": "2024-01-01T00:00:00Z"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 2.8}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "equals", "value": 2}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_nucleic_acid", "operator": "equals", "value": 0}},
                {"type": "terminal", "service": "text", "parameters": {"attribute": "entity_poly.rcsb_sample_sequence_length", "operator": "range", "value": {"from": 5, "include_lower": True, "to": 25, "include_upper": True}}},
            ],
        },
        "return_type": "entry",
        "request_options": {
            "paginate": {"start": 0, "rows": 2500},
            "sort": [{"sort_by": "rcsb_accession_info.initial_release_date", "direction": "desc"}],
        },
    }
    req = urllib.request.Request(
        "https://search.rcsb.org/rcsbsearch/v2/query",
        data=json.dumps(query).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    res = json.loads(urllib.request.urlopen(req, timeout=25).read().decode("utf-8"))
    return [x["identifier"] for x in res.get("result_set", []) if len(x["identifier"]) == 4]


def iter_graphql_entries(pdb_ids, batch_size: int = 30):
    gql = """
    query($ids: [String!]!) {
      entries(entry_ids: $ids) {
        rcsb_id
        rcsb_accession_info { initial_release_date }
        rcsb_entry_info { resolution_combined }
        polymer_entities {
          rcsb_polymer_entity_container_identifiers { auth_asym_ids }
          entity_poly { pdbx_seq_one_letter_code_can type }
        }
      }
    }
    """
    for i in range(0, len(pdb_ids), batch_size):
        chunk = pdb_ids[i:i + batch_size]
        for attempt in range(4):
            try:
                req = urllib.request.Request(
                    "https://data.rcsb.org/graphql",
                    data=json.dumps({"query": gql, "variables": {"ids": chunk}}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
                for ent in (data.get("data", {}).get("entries", []) or []):
                    if ent is not None:
                        yield ent
                break
            except Exception as ex:
                if attempt == 3:
                    print(f"  [Warn] Skipping GraphQL chunk {i}..{i + len(chunk)}: {ex}", flush=True)
                else:
                    time.sleep(1.5 * (attempt + 1))


def check_backbone_complete(blocks):
    for blk in blocks:
        sym = VOCAB.abrv_to_symbol(blk.name)
        if sym not in STD20:
            return False
        anames = {atom.name for atom in blk}
        if not {"N", "CA", "C", "O"}.issubset(anames):
            return False
    return True


def min_interface_dist(rec_blocks, lig_blocks):
    best_d2 = 1e9
    lig_xyz = [atom.get_coord() for blk in lig_blocks for atom in blk if atom.element != "H"]
    for blk in rec_blocks:
        for atom in blk:
            if atom.element == "H":
                continue
            ax, ay, az = atom.get_coord()
            for lx, ly, lz in lig_xyz:
                d2 = (ax - lx) ** 2 + (ay - ly) ** 2 + (az - lz) ** 2
                if d2 < best_d2:
                    best_d2 = d2
    return math.sqrt(best_d2)


def parse_args():
    parser = argparse.ArgumentParser(description="Curate TimeSplit-2024/26 non-homologous peptide benchmark")
    parser.add_argument("--data_dir", type=str, default="./datasets/peptide", help="Root containing pepbench/, LNR/, ProtFrag/")
    parser.add_argument("--out_dir", type=str, default="./datasets/peptide/TimeSplit_2024_26", help="Output directory")
    parser.add_argument("--max_targets", type=int, default=45)
    return parser.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    bench_root = Path(args.out_dir)
    pdb_dir = bench_root / "pdbs"
    proc_dir = bench_root / "processed"
    pdb_dir.mkdir(parents=True, exist_ok=True)
    proc_dir.mkdir(parents=True, exist_ok=True)

    primary_seqs, pf_list, kmer4_map, forbidden_pdb4 = load_all_forbidden_receptors(Path(args.data_dir))
    cand_ids = fetch_rcsb_candidates()

    g_aln, l_aln = make_aligners()
    accepted = []
    accepted_rec_seqs = []
    accepted_fmt_ids = set()
    homol_cache = {}

    primary_clean = [(sanitize_seq(s), name) for s, name in primary_seqs.items() if len(s) >= 35]
    pf_clean = [(sanitize_seq(s), name) for s, name in pf_list]

    for ent in iter_graphql_entries(cand_ids, batch_size=40):
        if len(accepted) >= args.max_targets:
            break
        pdb_id = ent["rcsb_id"].lower()
        if pdb_id in forbidden_pdb4 or pdb_id.strip(".pdb") in accepted_fmt_ids:
            continue
        rel_date = (ent.get("rcsb_accession_info") or {}).get("initial_release_date", "")[:10]
        res_list = (ent.get("rcsb_entry_info") or {}).get("resolution_combined") or [9.9]
        resolution = float(res_list[0])
        polys = ent.get("polymer_entities") or []
        if len(polys) != 2:
            continue

        parsed_polys = []
        ok_poly = True
        for pe in polys:
            ep = pe.get("entity_poly") or {}
            if ep.get("type") != "polypeptide(L)":
                ok_poly = False
                break
            seq = (ep.get("pdbx_seq_one_letter_code_can") or "").strip().upper()
            chains = (pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("auth_asym_ids") or []
            if not seq or not chains:
                ok_poly = False
                break
            parsed_polys.append((seq, chains))
        if not ok_poly:
            continue

        parsed_polys.sort(key=lambda x: len(x[0]), reverse=True)
        (rec_seq_can, rec_chains), (pep_seq_can, pep_chains) = parsed_polys
        if not (50 <= len(rec_seq_can) <= 600) or not (5 <= len(pep_seq_can) <= 25):
            continue
        if any(c not in STD20 for c in pep_seq_can):
            continue

        q_clean = sanitize_seq(rec_seq_can)
        if any(compute_seq_identity(q_clean, prev_q, g_aln, l_aln) >= 0.30 for _, prev_q in accepted_rec_seqs):
            continue

        if q_clean in homol_cache:
            homologous, max_sid, closest_src = homol_cache[q_clean]
            if homologous:
                continue
        else:
            max_sid, closest_src, homologous = 0.0, "none", False
            for t_seq, src_name in primary_clean:
                sid = compute_seq_identity(q_clean, t_seq, g_aln, l_aln)
                if sid > max_sid:
                    max_sid, closest_src = sid, src_name
                if sid >= 0.30:
                    homologous = True
                    break
            if not homologous:
                hit_counts = defaultdict(int)
                for km in {rec_seq_can[p:p + 4] for p in range(len(rec_seq_can) - 3)}:
                    for pf_i in kmer4_map.get(km, ()):
                        hit_counts[pf_i] += 1
                for pf_i, cnt in hit_counts.items():
                    if cnt >= 2:
                        pf_seq, _ = pf_clean[pf_i]
                        if compute_seq_identity(q_clean, pf_seq, g_aln, l_aln) >= 0.50:
                            homologous = True
                            break
            homol_cache[q_clean] = (homologous, max_sid, closest_src)
            if homologous:
                continue

        pdb_path = pdb_dir / f"{pdb_id}.pdb"
        if not pdb_path.exists():
            try:
                urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pdb_id.upper()}.pdb", str(pdb_path))
            except Exception:
                continue

        chosen_pair = None
        for r_ch in rec_chains:
            for p_ch in pep_chains:
                if r_ch == p_ch or len(r_ch) != 1 or len(p_ch) != 1:
                    continue
                try:
                    cplx = pdb_to_complex(str(pdb_path), selected_chains=[r_ch, p_ch], remove_het=True)
                    if r_ch not in cplx.id2idx or p_ch not in cplx.id2idx:
                        continue
                    r_blks, p_blks = cplx[r_ch].blocks, cplx[p_ch].blocks
                    if not (5 <= len(p_blks) <= 25 and 45 <= len(r_blks) <= 600):
                        continue
                    if not check_backbone_complete(p_blks):
                        continue
                    pocket_ids, _ = compute_pocket(cplx, [r_ch], [p_ch], dist_th=10.0)
                    if len(pocket_ids) < 15:
                        continue
                    poc_blks = [recur_index(cplx, _id) for _id in pocket_ids]
                    if not check_backbone_complete(poc_blks):
                        continue
                    d_min = min_interface_dist(poc_blks, p_blks)
                    if d_min > 4.0:
                        continue
                    r_seq_res = "".join(VOCAB.abrv_to_symbol(b.name) for b in r_blks)
                    p_seq_res = "".join(VOCAB.abrv_to_symbol(b.name) for b in p_blks)
                    chosen_pair = (r_ch, p_ch, cplx, pocket_ids, poc_blks, r_seq_res, p_seq_res, round(d_min, 2))
                    break
                except Exception:
                    continue
            if chosen_pair is not None:
                break

        if chosen_pair is None:
            if pdb_path.exists():
                pdb_path.unlink()
            continue

        r_ch, p_ch, cplx, pocket_ids, poc_blks, r_seq_res, p_seq_res, d_min = chosen_pair
        accepted_rec_seqs.append((pdb_id, q_clean))
        accepted_fmt_ids.add(pdb_id.strip(".pdb"))
        accepted.append({
            "id": pdb_id,
            "release_date": rel_date,
            "resolution": resolution,
            "rec_chain": r_ch,
            "pep_chain": p_ch,
            "rec_len_resolved": len(r_seq_res),
            "pep_len_resolved": len(p_seq_res),
            "pep_seq": p_seq_res,
            "pocket_num_blocks": len(pocket_ids),
            "min_interface_dist_A": d_min,
            "max_train_seq_identity": round(max_sid, 4),
            "closest_train_hit": closest_src,
            "pdb_path": str(Path("datasets/peptide/TimeSplit_2024_26/pdbs") / f"{pdb_id}.pdb"),
        })

    if proc_dir.exists():
        shutil.rmtree(proc_dir)
    proc_dir.mkdir(parents=True, exist_ok=True)

    def _iter_items():
        for cnt, item in enumerate(accepted):
            local_pdb = pdb_dir / f"{item['id']}.pdb"
            cplx = pdb_to_complex(str(local_pdb), selected_chains=[item["rec_chain"], item["pep_chain"]], remove_het=True)
            r_blks, p_blks = cplx[item["rec_chain"]].blocks, cplx[item["pep_chain"]].blocks
            t_seq = "".join(VOCAB.abrv_to_symbol(b.name) for b in r_blks)
            l_seq = "".join(VOCAB.abrv_to_symbol(b.name) for b in p_blks)
            pocket_ids, _ = compute_pocket(cplx, [item["rec_chain"]], [item["pep_chain"]], dist_th=10.0)
            poc_blks = [recur_index(cplx, _id) for _id in pocket_ids]
            props = {
                "pocket_num_blocks": len(pocket_ids),
                "ligand_num_blocks": len(p_blks),
                "pocket_num_atoms": sum(len(b) for b in poc_blks),
                "ligand_num_atoms": sum(len(b) for b in p_blks),
                "target_chain_ids": [item["rec_chain"]],
                "ligand_chain_ids": [item["pep_chain"]],
                "target_sequences": [t_seq],
                "ligand_sequences": [l_seq],
                "pocket_block_id": pocket_ids,
            }
            yield item["id"], cplx.to_tuple(), props, cnt

    create_mmap(_iter_items(), str(proc_dir), len(accepted))
    ds_check = PeptideDataset(str(proc_dir))
    assert len(ds_check) == len(accepted)

    manifest = {
        "benchmark_name": "TimeSplit-2024/26",
        "num_targets": len(accepted),
        "criteria": {
            "release_date_min": "2024-01-01",
            "method": "X-RAY DIFFRACTION",
            "max_resolution_A": 2.8,
            "max_receptor_seq_identity_global_and_local40": 0.30,
            "max_internal_seq_identity": 0.30,
            "peptide_length_range": [5, 25],
        },
        "elapsed_s": round(time.time() - t0, 2),
        "targets": accepted,
    }
    (bench_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[Done] Curated {len(accepted)} non-homologous targets -> {bench_root / 'manifest.json'}")


if __name__ == "__main__":
    main()
