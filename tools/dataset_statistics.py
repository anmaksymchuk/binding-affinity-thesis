"""
Descriptive statistics of the complexes the model actually uses.

Counts are taken after the whole preprocessing: CleanSplit IDs, R1 structures,
label filters and graph building. Each complex is read and turned into a graph
with the same functions as dataset.py (load_ligand, load_pocket_file,
pocket_hydrogen_view, ligand_to_graph, protein_to_graph,
covalent_and_intermolecular_interactions_graph), and the sets come from
cleansplit.make_split, so a complex is counted exactly when training or testing
sees it.

    python tools/dataset_statistics.py [--workers 2] [--verify_cache]

Hydrogens of the pocket in the graph follow config.pocket_hydrogens. The main
5-fold result was trained with pocket_hydrogens = "none"; pass
--pocket_hydrogens none (or set it in config.py) to describe that graph.

Outputs (in outputs/dataset_statistics_<dataset_tag>/ unless --out_dir):
    complex_statistics.csv   one row per used complex, with the set flags
    dataset_summary.csv      per set: counts and percentages of categories,
                             and mean, sd, min, Q1, median, Q3, P95, max of
                             every numeric column
    summary_table.md         the Section 4.2 table, median [Q1-Q3]
    excluded_complexes.csv   complexes of the sets that the model never sees,
                             with the reason
    run_info.json            config, cutoff, file hashes, git commit

Columns of complex_statistics.csv
---------------------------------
Labels
    pk, label_type (Kd / Ki / IC50), precision (= or ~; censored are dropped)
Ligand (the graph keeps every ligand hydrogen of the file)
    ligand_atoms           atoms = ligand nodes of the graph
    ligand_heavy_atoms     atoms other than H
    ligand_h               H in the file
    ligand_metal_atoms     metal atoms in the ligand (organometallics)
Pocket as read from the file (QM system size)
    pocket_atoms_all_h     every atom of the pocket file, water included
    pocket_h               H present in the file
    pocket_implicit_h      H that RDKit adds on pocket heavy atoms because
                           they are missing in the file (e.g. waters without H,
                           ions given no H). 0 means the file is fully protonated
                           in RDKit's view; a lower bound on missing H, not a
                           protonation model.
    pocket_heavy_atoms     non-H atoms, water O and ions included
    pocket_protein_heavy_atoms   non-H atoms outside water
    pocket_residues        distinct non-water residues (chain, number,
                           insertion code, name): amino acids, ions, cofactors
    pocket_aa_residues     of those, the 20 standard amino acids
    waters, water_atoms, water_h
    pocket_metal_atoms, metal_elements (e.g. "MG;ZN")
Graph of the model (pocket hydrogens as pocket_hydrogens)
    pocket_nodes           pocket atoms in the graph, water included
    total_nodes            ligand_atoms + pocket_nodes
    ligand_bonds           ligand covalent edges, unique atom pairs
    pocket_bonds           pocket covalent edges, unique atom pairs
    contacts               ligand-pocket atom pairs within the cutoff (5 A),
                           unique pairs; the graph's contact edges, so ligand
                           H are included, pocket H only if they are nodes
    contacts_heavy         the same between heavy atoms only (independent of
                           the hydrogen setting)
    total_edges            ligand_bonds + pocket_bonds + contacts, unique pairs
    total_edges_directed   edges as PyG stores them (each pair twice) = the
                           message-passing load of the full branch
Whole complex
    complex_atoms_all_h            ligand_atoms + pocket_atoms_all_h
    complex_atoms_all_h_no_water   the same without water atoms
    has_metal (ligand or pocket), has_water

Unique pairs: every bond and contact is stored twice in edge_index (u->v and
v->u); the script counts it once and checks that the stored count is exactly
twice that.
"""
import os
import sys
import json
import inspect
import argparse
import subprocess
from types import SimpleNamespace
from multiprocessing import Pool

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.getcwd())

import numpy as np
import pandas as pd
from scipy.spatial import KDTree
from tqdm import tqdm
from rdkit import RDLogger

from config import Config
from cleansplit import load_complexes_table, make_split, label_exclusion_reason, sha256_of
from dataset import load_ligand, load_pocket_file, pocket_hydrogen_view
from utils import (
    AA_MAP,
    ligand_to_graph,
    protein_to_graph,
    covalent_and_intermolecular_interactions_graph,
)


# Cutoff used for contact edges when dataset.py builds the graph.
CONTACT_CUTOFF = inspect.signature(
    covalent_and_intermolecular_interactions_graph
).parameters["cutoff"].default

WATER_NAMES = {"HOH", "WAT", "DOD", "H2O", "TIP", "TIP3", "SOL"}

# Everything outside this set counts as a metal (metalloids B, Si, As, Te are
# in the set; Ge and Sb would count as metals but do not occur in practice).
NON_METALS = {1, 2, 5, 6, 7, 8, 9, 10, 14, 15, 16, 17, 18, 33, 34, 35, 36, 52, 53, 54, 85, 86}

# Sets summarized, in table order. The indep sets are extra columns.
SETS = ["development", "casf2016", "casf2013", "casf2016_indep", "casf2013_indep"]
SET_TITLES = {
    "development": "Development",
    "casf2016": "CASF-2016",
    "casf2013": "CASF-2013",
    "casf2016_indep": "CASF-2016 indep",
    "casf2013_indep": "CASF-2013 indep",
}

CATEGORY_COLUMNS = ["label_type", "precision"]


# ============================================================
# One complex
# ============================================================
_WORKER = {}


def _init_worker(data_dir, pocket_hydrogens):
    RDLogger.DisableLog("rdApp.*")
    _WORKER["data_dir"] = data_dir
    _WORKER["pocket_hydrogens"] = pocket_hydrogens


def residue_key(atom):
    info = atom.GetPDBResidueInfo()
    if info is None:
        return ("", 0, "", "UNK")
    return (
        info.GetChainId().strip(),
        info.GetResidueNumber(),
        info.GetInsertionCode().strip(),
        info.GetResidueName().strip().upper(),
    )


def unique_pairs(edge_index):
    """Number of distinct unordered atom pairs in a directed edge list."""
    if edge_index.shape[1] == 0:
        return 0
    a = np.minimum(edge_index[0], edge_index[1])
    b = np.maximum(edge_index[0], edge_index[1])
    return len(set(zip(a.tolist(), b.tolist())))


def pocket_composition(pocket):
    """Counts on the pocket as read from the file (every H of the file)."""
    n_h = n_implicit = n_heavy = n_protein_heavy = 0
    water_atoms = water_h = 0
    waters = set()
    residues = set()
    metals = []

    for atom in pocket.GetAtoms():
        z = atom.GetAtomicNum()
        key = residue_key(atom)
        is_water = key[3] in WATER_NAMES

        if z == 1:
            n_h += 1
        else:
            n_heavy += 1
            n_implicit += atom.GetNumImplicitHs()
            if not is_water:
                n_protein_heavy += 1

        if is_water:
            waters.add(key)
            water_atoms += 1
            water_h += int(z == 1)
        else:
            residues.add(key)

        if z not in NON_METALS:
            metals.append(atom.GetSymbol().upper())

    return {
        "pocket_atoms_all_h": pocket.GetNumAtoms(),
        "pocket_h": n_h,
        "pocket_implicit_h": n_implicit,
        "pocket_heavy_atoms": n_heavy,
        "pocket_protein_heavy_atoms": n_protein_heavy,
        "pocket_residues": len(residues),
        "pocket_aa_residues": sum(1 for r in residues if r[3] in AA_MAP),
        "waters": len(waters),
        "water_atoms": water_atoms,
        "water_h": water_h,
        "pocket_metal_atoms": len(metals),
        "metal_elements": ";".join(sorted(set(metals))),
    }


def heavy_contacts(ligand, pocket, cutoff):
    """Ligand-pocket heavy-atom pairs within cutoff, unique pairs."""
    lig = ligand.GetConformer().GetPositions()
    poc = pocket.GetConformer().GetPositions()
    lig = lig[[a.GetAtomicNum() > 1 for a in ligand.GetAtoms()]]
    poc = poc[[a.GetAtomicNum() > 1 for a in pocket.GetAtoms()]]

    if len(lig) == 0 or len(poc) == 0:
        return 0

    return int(sum(len(n) for n in KDTree(poc).query_ball_point(lig, r=cutoff)))


def complex_statistics(pdb_id, ligand_file, pocket_file, data_dir, pocket_hydrogens):
    """
    Returns (stats dict, "") or (None, reason). Reasons are the ones dataset.py
    writes for graphs it cannot build.
    """
    ligand = load_ligand(os.path.join(data_dir, ligand_file))
    if ligand is None:
        return None, "ligand_parse_failed"

    pocket_file_mol = load_pocket_file(os.path.join(data_dir, pocket_file))
    pocket = pocket_hydrogen_view(pocket_file_mol, pocket_hydrogens)
    if pocket is None:
        return None, "pocket_parse_failed"

    ligand_graph = ligand_to_graph(ligand)
    protein_graph = protein_to_graph(pocket)
    if ligand_graph is None or protein_graph is None:
        return None, "no_coordinates"

    graph = covalent_and_intermolecular_interactions_graph(ligand_graph, protein_graph)
    if graph is None:
        return None, "bad_graph"

    edge_index = graph["edge_index"]
    n_cov = graph["num_covalent_bonds"]
    n_lig_nodes = ligand_graph["num_nodes"]
    n_pocket_nodes = protein_graph["num_nodes"]

    lig_ei = ligand_graph["edge_index"]
    poc_ei = protein_graph["edge_index"]
    contact_ei = edge_index[:, n_cov:]

    ligand_bonds = unique_pairs(lig_ei)
    pocket_bonds = unique_pairs(poc_ei)
    contacts = unique_pairs(contact_ei)

    # Every edge must be stored exactly twice (u->v and v->u).
    if (
        lig_ei.shape[1] != 2 * ligand_bonds
        or poc_ei.shape[1] != 2 * pocket_bonds
        or contact_ei.shape[1] != 2 * contacts
        or n_cov != lig_ei.shape[1] + poc_ei.shape[1]
        or graph["num_contact_edges"] != contact_ei.shape[1]
    ):
        return None, "edge_count_inconsistent"

    lig_h = sum(1 for a in ligand.GetAtoms() if a.GetAtomicNum() == 1)
    lig_metals = sum(1 for a in ligand.GetAtoms() if a.GetAtomicNum() not in NON_METALS)

    comp = pocket_composition(pocket_file_mol)

    stats = {
        "pdb_id": pdb_id,
        "ligand_atoms": n_lig_nodes,
        "ligand_heavy_atoms": n_lig_nodes - lig_h,
        "ligand_h": lig_h,
        "ligand_metal_atoms": lig_metals,
        **comp,
        "pocket_nodes": n_pocket_nodes,
        "total_nodes": n_lig_nodes + n_pocket_nodes,
        "ligand_bonds": ligand_bonds,
        "pocket_bonds": pocket_bonds,
        "contacts": contacts,
        "contacts_heavy": heavy_contacts(ligand, pocket_file_mol, CONTACT_CUTOFF),
        "total_edges": ligand_bonds + pocket_bonds + contacts,
        "total_edges_directed": int(edge_index.shape[1]),
        "complex_atoms_all_h": n_lig_nodes + comp["pocket_atoms_all_h"],
        "complex_atoms_all_h_no_water": n_lig_nodes + comp["pocket_atoms_all_h"] - comp["water_atoms"],
        "has_metal": bool(lig_metals + comp["pocket_metal_atoms"]),
        "has_water": comp["waters"] > 0,
    }
    return stats, ""


def _work(item):
    pdb_id, ligand_file, pocket_file = item
    try:
        return pdb_id, *complex_statistics(
            pdb_id, ligand_file, pocket_file,
            _WORKER["data_dir"], _WORKER["pocket_hydrogens"],
        )
    except Exception as e:  # report, do not lose the whole run
        return pdb_id, None, f"error:{type(e).__name__}:{e}"


# ============================================================
# Which complexes the model uses
# ============================================================
def cached_graph_ids(config, dataset_tag):
    """
    IDs processed / skipped in the graph cache of this dataset_tag, read from
    the shard .json files (the .pt files are not loaded). None if no cache.
    """
    if not os.path.isdir(config.processed_dir):
        return None

    prefix = f"graphs_{dataset_tag}_shard"
    names = sorted(
        n for n in os.listdir(config.processed_dir)
        if n.startswith(prefix) and n.endswith(".json")
    )
    if not names:
        return None

    processed, skipped = set(), {}
    for name in names:
        with open(os.path.join(config.processed_dir, name)) as f:
            info = json.load(f)
        processed.update(info["processed"])
        skipped.update(info["skipped"])

    return processed, skipped


def dataset_tag_for(config, pocket_hydrogens):
    return f"v2020R1_cleansplit_{config.label_source}" + (
        "" if pocket_hydrogens == "all" else f"_pocketH-{pocket_hydrogens}"
    )


# ============================================================
# Summaries
# ============================================================
def numeric_summary(values):
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return {}
    q1, med, q3, p95 = np.percentile(v, [25, 50, 75, 95])
    return {
        "n": len(v),
        "mean": v.mean(),
        "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
        "min": v.min(),
        "q1": q1,
        "median": med,
        "q3": q3,
        "p95": p95,
        "max": v.max(),
    }


NUMERIC_COLUMNS = [
    "pk",
    "ligand_atoms", "ligand_heavy_atoms", "ligand_h",
    "pocket_nodes", "pocket_heavy_atoms", "pocket_protein_heavy_atoms",
    "pocket_atoms_all_h", "pocket_h", "pocket_implicit_h",
    "pocket_residues", "pocket_aa_residues",
    "waters", "water_atoms", "pocket_metal_atoms",
    "total_nodes",
    "ligand_bonds", "pocket_bonds", "contacts", "contacts_heavy",
    "total_edges", "total_edges_directed",
    "complex_atoms_all_h", "complex_atoms_all_h_no_water",
    "resolution",
]


def summarize(df):
    rows = []

    for s in SETS:
        sub = df[df[f"in_{s}"]]
        n = len(sub)
        if n == 0:
            continue

        rows.append({"set": s, "property": "complexes", "kind": "count", "n": n, "count": n, "percent": 100.0})

        for t in ("Kd", "Ki", "IC50"):
            of_type = sub["label_type"] == t
            approx = of_type & (sub["precision"] == "~")
            rows.append({"set": s, "property": f"label_type={t}", "kind": "count",
                         "n": n, "count": int(of_type.sum()), "percent": 100 * of_type.mean()})
            rows.append({"set": s, "property": f"approx_label {t}", "kind": "count",
                         "n": n, "count": int(approx.sum()), "percent": 100 * approx.mean()})

        for p, count in sub["precision"].value_counts().sort_index().items():
            rows.append({"set": s, "property": f"precision {p}", "kind": "count",
                         "n": n, "count": int(count), "percent": 100 * count / n})

        for flag in ("has_metal", "has_water"):
            c = int(sub[flag].sum())
            rows.append({"set": s, "property": flag, "kind": "count",
                         "n": n, "count": c, "percent": 100 * c / n})

        metals = sub["metal_elements"].fillna("").str.split(";").explode()
        for el, count in metals[metals != ""].value_counts().items():
            rows.append({"set": s, "property": f"pocket_metal={el}", "kind": "count",
                         "n": n, "count": int(count), "percent": 100 * count / n})

        for col in NUMERIC_COLUMNS:
            st = numeric_summary(pd.to_numeric(sub[col], errors="coerce"))
            if st:
                rows.append({"set": s, "property": col, "kind": "numeric", **st})

    cols = ["set", "property", "kind", "n", "count", "percent",
            "mean", "sd", "min", "q1", "median", "q3", "p95", "max"]
    out = pd.DataFrame(rows)[cols]
    out["n"] = out["n"].astype("Int64")
    out["count"] = out["count"].astype("Int64")
    return out


def markdown_table(summary, pocket_hydrogens):
    def get(s, prop):
        r = summary[(summary["set"] == s) & (summary["property"] == prop)]
        return None if r.empty else r.iloc[0]

    def iqr(s, prop, digits=0):
        r = get(s, prop)
        if r is None:
            return "—"
        f = f"{{:.{digits}f}}"
        return f"{f.format(r['median'])} [{f.format(r['q1'])}–{f.format(r['q3'])}]"

    def pct(s, prop):
        r = get(s, prop)
        return "—" if r is None else f"{int(r['count']):,} ({r['percent']:.1f})"

    def mean_sd(s, prop):
        r = get(s, prop)
        if r is None:
            return "—"
        return f"{r['mean']:.2f}" + ("" if pd.isna(r["sd"]) else f" ± {r['sd']:.2f}")

    sets = [s for s in SETS if get(s, "complexes") is not None]
    gnn_pocket = {
        "none": "Pocket heavy atoms (graph nodes)",
        "polar": "Pocket nodes (heavy + polar H)",
        "all": "Pocket nodes (all H)",
    }[pocket_hydrogens]

    lines = [
        "| Property | " + " | ".join(SET_TITLES[s] for s in sets) + " |",
        "|---|" + "---:|" * len(sets),
        "| Complexes | " + " | ".join(f"{int(get(s, 'complexes')['count']):,}" for s in sets) + " |",
    ]
    for t in ("Kd", "Ki", "IC50"):
        lines.append(f"| {t}, n (%) | " + " | ".join(pct(s, f"label_type={t}") for s in sets) + " |")
    for t in ("Kd", "Ki", "IC50"):
        lines.append(f"| of them approximate (~) {t}, n (%) | "
                     + " | ".join(pct(s, f"approx_label {t}") for s in sets) + " |")
    lines.append("| pK, mean ± SD | " + " | ".join(mean_sd(s, "pk") for s in sets) + " |")
    lines.append("| pK, median [Q1–Q3] | " + " | ".join(iqr(s, "pk", 2) for s in sets) + " |")

    for title, prop in [
        ("Ligand atoms (all H)", "ligand_atoms"),
        ("Ligand heavy atoms", "ligand_heavy_atoms"),
        (gnn_pocket, "pocket_nodes"),
        ("Pocket heavy atoms", "pocket_heavy_atoms"),
        ("Pocket residues", "pocket_residues"),
        ("Graph nodes", "total_nodes"),
        ("Ligand covalent edges", "ligand_bonds"),
        ("Pocket covalent edges", "pocket_bonds"),
        (f"Intermolecular contacts (≤ {CONTACT_CUTOFF:g} Å, graph)", "contacts"),
        (f"Heavy-atom contacts (≤ {CONTACT_CUTOFF:g} Å)", "contacts_heavy"),
        ("Total edges (unique pairs)", "total_edges"),
        ("Pocket atoms including H (file)", "pocket_atoms_all_h"),
        ("Complex atoms including H (file)", "complex_atoms_all_h"),
        ("Complex atoms including H, no water", "complex_atoms_all_h_no_water"),
    ]:
        if prop == "pocket_heavy_atoms" and pocket_hydrogens == "none":
            continue  # identical to the graph nodes row
        lines.append(f"| {title} | " + " | ".join(iqr(s, prop) for s in sets) + " |")

    lines.append("| Complexes with metals, n (%) | " + " | ".join(pct(s, "has_metal") for s in sets) + " |")
    lines.append("| Complexes with crystallographic water, n (%) | "
                 + " | ".join(pct(s, "has_water") for s in sets) + " |")

    lines += [
        "",
        f"Median [Q1–Q3] per complex. Graph: pocket_hydrogens = \"{pocket_hydrogens}\", "
        "ligand with all H; edges are unique atom pairs (PyG stores each twice). "
        "CASF-2016 and CASF-2013 share complexes.",
    ]
    return "\n".join(lines)


# ============================================================
# Optional check against the graph cache used in training
# ============================================================
def verify_against_cache(config, pocket_hydrogens, dataset_tag, stats):
    """Compare node and edge counts with the cached graphs, complex by complex."""
    from dataset import Ligand_Protein_Dataset

    dataset = Ligand_Protein_Dataset(
        root=config.root,
        data_dir=config.data_dir,
        complexes_csv=config.complexes_csv,
        dataset_tag=dataset_tag,
        shard_size=config.graph_shard_size,
        pocket_hydrogens=pocket_hydrogens,
        esm_path=config.esm_path,
        esm_dim=config.esm_dim,
    )

    by_id = stats.set_index("pdb_id")
    n_checked, bad = 0, []

    for i in tqdm(range(len(dataset)), desc="Checking against graph cache"):
        data = dataset.get(i)
        pdb_id = data.pdb_id[0] if isinstance(data.pdb_id, list) else data.pdb_id
        if pdb_id not in by_id.index:
            continue

        r = by_id.loc[pdb_id]
        n_contact_directed = int((data.edge_type == 1).sum())
        got = (data.x.size(0), data.edge_index_1.size(1), data.edge_index_2.size(1), n_contact_directed)
        want = (
            int(r.total_nodes),
            2 * int(r.ligand_bonds + r.pocket_bonds),
            int(r.total_edges_directed),
            2 * int(r.contacts),
        )
        n_checked += 1
        if got != want:
            bad.append((pdb_id, got, want))

    print(f"Checked {n_checked} complexes against the cache: {len(bad)} differ")
    for pdb_id, got, want in bad[:10]:
        print(f"  {pdb_id}: cache (nodes, cov, all, contact) = {got}, recomputed = {want}")

    return n_checked, len(bad)


# ============================================================
# Main
# ============================================================
def git_commit():
    try:
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        return subprocess.check_output(
            ["git", "-C", root, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pocket_hydrogens", choices=["all", "polar", "none"], default=None,
                        help="pocket H in the graph (default: config.pocket_hydrogens)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--out_dir", default=None)
    parser.add_argument("--limit", type=int, default=None,
                        help="only the first N complexes (quick test; sets are then incomplete)")
    parser.add_argument("--verify_cache", action="store_true",
                        help="also load the graph cache and compare node/edge counts per complex")
    args = parser.parse_args()

    RDLogger.DisableLog("rdApp.*")

    config = Config()
    pocket_hydrogens = args.pocket_hydrogens or config.pocket_hydrogens
    dataset_tag = dataset_tag_for(config, pocket_hydrogens)
    out_dir = args.out_dir or os.path.join(config.project_dir, "outputs", f"dataset_statistics_{dataset_tag}")
    os.makedirs(out_dir, exist_ok=True)

    print(f"pocket_hydrogens = {pocket_hydrogens}, dataset_tag = {dataset_tag}")
    print(f"label_source = {config.label_source}, contact cutoff = {CONTACT_CUTOFF} A")

    table = load_complexes_table(config.complexes_csv)

    # The same rows dataset.py builds graphs for; labels the split drops anyway
    # (censored) are skipped to save time.
    rows = table[table["has_structure"] & table["pk"].notna()].sort_values("pdb_id")
    rows = rows[[label_exclusion_reason(p, config) == "" for p in rows["precision"]]]
    if args.limit:
        rows = rows.head(args.limit)

    items = list(zip(rows["pdb_id"], rows["ligand_file"], rows["pocket_file"]))
    print(f"Reading {len(items)} complexes with {args.workers} worker(s) ...")

    results, failed = [], {}
    with Pool(args.workers, initializer=_init_worker, initargs=(config.data_dir, pocket_hydrogens)) as pool:
        for pdb_id, stats, reason in tqdm(pool.imap(_work, items, chunksize=8), total=len(items)):
            if stats is None:
                failed[pdb_id] = reason
            else:
                results.append(stats)

    built = {r["pdb_id"] for r in results}

    # ---------------------------
    # Which graphs exist: the training cache if there is one, else this run
    # ---------------------------
    cache = cached_graph_ids(config, dataset_tag)
    disagree = {}
    if cache is not None and not args.limit:
        cached_ids, skipped = cache
        print(f"Graph cache found for {dataset_tag}: {len(cached_ids)} graphs")
        available = cached_ids
        for pdb_id in sorted(set(cached_ids) ^ built):
            if pdb_id in rows["pdb_id"].values:
                disagree[pdb_id] = "in cache only" if pdb_id in cached_ids else "built here only"
        if disagree:
            print(f"  Warning: {len(disagree)} complexes differ between the cache and this run "
                  f"(e.g. {list(disagree.items())[:5]}); the cache decides what is used.")
    else:
        if cache is None:
            print(f"No graph cache for {dataset_tag} in {config.processed_dir}: "
                  "the complexes built here are taken as the model's graphs.")
        available, skipped = built, failed

    split = make_split(table, available, config, skipped=skipped)
    sets = {
        "development": set(split["train_ids"]) | set(split["val_ids"]),
        **{k: set(split["test_ids"].get(k, [])) for k in SETS[1:]},
    }

    stats = pd.DataFrame(results)
    labels = table.set_index("pdb_id")[["pk", "label_type", "precision", "measurement", "resolution"]]
    stats = stats.join(labels, on="pdb_id")
    for s in SETS:
        stats[f"in_{s}"] = stats["pdb_id"].isin(sets[s])

    used = stats[stats[[f"in_{s}" for s in SETS]].any(axis=1)].copy()
    first = ["pdb_id"] + [f"in_{s}" for s in SETS] + ["pk", "label_type", "precision", "measurement", "resolution"]
    used = used[first + [c for c in used.columns if c not in first]]

    missing = sorted(set().union(*sets.values()) - set(used["pdb_id"]))
    if missing:
        print(f"  Warning: {len(missing)} used complexes have no statistics here "
              f"(e.g. {missing[:5]}); see excluded_complexes.csv")

    # ---------------------------
    # Excluded complexes of the summarized sets
    # ---------------------------
    excluded = []
    for s in SETS:
        key = "train" if s == "development" else s
        for pdb_id, reason in split["excluded"].get(key, {}).items():
            excluded.append({"set": s, "pdb_id": pdb_id, "reason": reason})
        for pdb_id in sorted(sets[s] & set(missing)):
            excluded.append({"set": s, "pdb_id": pdb_id, "reason": f"used_but_no_stats:{failed.get(pdb_id, '')}"})
    excluded = pd.DataFrame(excluded, columns=["set", "pdb_id", "reason"])

    summary = summarize(used)
    md = markdown_table(summary, pocket_hydrogens)

    used.to_csv(os.path.join(out_dir, "complex_statistics.csv"), index=False)
    summary.to_csv(os.path.join(out_dir, "dataset_summary.csv"), index=False, float_format="%.4f")
    excluded.to_csv(os.path.join(out_dir, "excluded_complexes.csv"), index=False)
    with open(os.path.join(out_dir, "summary_table.md"), "w") as f:
        f.write(md + "\n")

    verify = None
    if args.verify_cache and (cache is None or args.limit):
        print("--verify_cache skipped: it needs the full graph cache of this dataset_tag "
              "and no --limit (it would otherwise build the graphs).")
    elif args.verify_cache:
        n_checked, n_bad = verify_against_cache(config, pocket_hydrogens, dataset_tag, used)
        verify = {"checked": n_checked, "differ": n_bad}

    info = {
        "pocket_hydrogens": pocket_hydrogens,
        "dataset_tag": dataset_tag,
        "label_source": config.label_source,
        "drop_censored_labels": config.drop_censored_labels,
        "keep_approx_labels": config.keep_approx_labels,
        "contact_cutoff_A": CONTACT_CUTOFF,
        "complexes_csv_sha256": sha256_of(config.complexes_csv),
        "git_commit": git_commit(),
        "graph_cache_used": cache is not None and not args.limit,
        "limit": args.limit,
        "set_sizes": {s: len(v) for s, v in sets.items()},
        "failed_here": failed,
        "cache_disagreements": disagree,
        "verify_cache": verify,
    }
    with open(os.path.join(out_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=1)

    print("\nSet sizes: " + ", ".join(f"{SET_TITLES[s]} {len(v)}" for s, v in sets.items()))
    print("\n" + md)
    print(f"\nSaved to {out_dir}")

    if verify and verify["differ"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
