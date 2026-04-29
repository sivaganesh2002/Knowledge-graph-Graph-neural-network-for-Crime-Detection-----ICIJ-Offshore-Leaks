"""
data_loader.py

Loads the ICIJ Offshore Leaks CSV files and builds a PyG HeteroData graph.

Download the data from:
  https://offshoreleaks.icij.org/pages/database
  → "full-oldb.LATEST.zip"

After unzipping you get these files (put them in data/icij/):
  nodes-entities.csv       - offshore companies, trusts, foundations
  nodes-officers.csv       - directors, shareholders, beneficial owners
  nodes-intermediaries.csv - law firms and registered agents
  nodes-addresses.csv      - registered addresses
  relationships.csv        - ALL edges across the whole graph
"""

import os
import pandas as pd
import torch
from torch_geometric.data import HeteroData
from sklearn.preprocessing import LabelEncoder

# Jurisdictions that forensic teams flag as structurally high-risk.
# This isn't a judgment call — it's a standard AML watchlist derived from
# FATF non-cooperative territories and common secrecy haven lists.
HIGH_RISK_JURISDICTIONS = {
    "British Virgin Islands", "Panama", "Seychelles", "Cayman Islands",
    "Marshall Islands", "Vanuatu", "Niue", "Cook Islands", "Samoa",
    "Belize", "Anguilla", "Bahamas", "Nevis"
}

# ICIJ source leak identifiers — we use these as a feature because
# Panama Papers entities are structurally different from Paradise Papers ones.
KNOWN_LEAKS = ["Panama Papers", "Pandora Papers", "Paradise Papers",
               "Bahamas Leaks", "Offshore Leaks"]


def load_csvs(data_dir: str) -> dict:
    """Just loads the five ICIJ CSVs into dataframes, nothing fancy."""
    paths = {
        "entities":       os.path.join(data_dir, "nodes-entities.csv"),
        "officers":       os.path.join(data_dir, "nodes-officers.csv"),
        "intermediaries": os.path.join(data_dir, "nodes-intermediaries.csv"),
        "addresses":      os.path.join(data_dir, "nodes-addresses.csv"),
        "edges":          os.path.join(data_dir, "relationships.csv"),
    }
    dfs = {}
    for name, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Missing {path}. Download the ICIJ zip from "
                "https://offshoreleaks.icij.org/pages/database"
            )
        dfs[name] = pd.read_csv(path, low_memory=False)
        print(f"  Loaded {name}: {len(dfs[name]):,} rows")
    return dfs


def featurize_entities(df: pd.DataFrame) -> torch.Tensor:
    """
    Turns the entities CSV into a float feature matrix.
    Columns we care about from nodes-entities.csv:
      node_id, name, jurisdiction, jurisdiction_description,
      incorporation_date, inactivation_date, struck_off_date,
      status, service_provider, countries, sourceID
    """
    feats = pd.DataFrame()

    # Is the jurisdiction on the high-risk list?
    feats["high_risk_jurisdiction"] = (
        df["jurisdiction_description"]
        .fillna("")
        .apply(lambda x: float(any(h in x for h in HIGH_RISK_JURISDICTIONS)))
    )

    # Has the company been struck off / inactivated?
    feats["is_inactive"] = df["status"].fillna("").str.lower().apply(
        lambda s: float("inact" in s or "struck" in s or "dissolved" in s)
    )

    # Which leak did this entity come from?
    for leak in KNOWN_LEAKS:
        feats[f"from_{leak.replace(' ', '_').lower()}"] = (
            df["sourceID"].fillna("").str.contains(leak, case=False).astype(float)
        )

    # How old is the company (years since incorporation)?
    # Missing dates get filled with 0.
    feats["age_years"] = (
        pd.to_datetime(df["incorporation_date"], errors="coerce")
        .apply(lambda d: (pd.Timestamp.now() - d).days / 365 if pd.notna(d) else 0.0)
    )

    return torch.tensor(feats.values.astype("float32"))


def featurize_officers(df: pd.DataFrame) -> torch.Tensor:
    """Feature matrix for officers (persons / nominee directors)."""
    feats = pd.DataFrame()

    # Country of the officer — encode high-risk country presence
    feats["high_risk_country"] = (
        df["countries"].fillna("").apply(
            lambda c: float(any(h in c for h in HIGH_RISK_JURISDICTIONS))
        )
    )

    for leak in KNOWN_LEAKS:
        feats[f"from_{leak.replace(' ', '_').lower()}"] = (
            df["sourceID"].fillna("").str.contains(leak, case=False).astype(float)
        )

    return torch.tensor(feats.values.astype("float32"))


def featurize_intermediaries(df: pd.DataFrame) -> torch.Tensor:
    """Feature matrix for intermediaries (law firms, agents)."""
    feats = pd.DataFrame()
    feats["high_risk_country"] = (
        df["countries"].fillna("").apply(
            lambda c: float(any(h in c for h in HIGH_RISK_JURISDICTIONS))
        )
    )
    for leak in KNOWN_LEAKS:
        feats[f"from_{leak.replace(' ', '_').lower()}"] = (
            df["sourceID"].fillna("").str.contains(leak, case=False).astype(float)
        )
    return torch.tensor(feats.values.astype("float32"))


# The actual edge types in relationships.csv under the "rel_type" column:
#   officer_of, intermediary_of, registered_address,
#   same_name_as, same_id_as, underlying
EDGE_TYPES_WE_CARE_ABOUT = {
    "officer_of":         ("officer",       "officer_of",       "entity"),
    "intermediary_of":    ("intermediary",   "intermediary_of",  "entity"),
    "registered_address": ("entity",         "registered_at",    "address"),
    "underlying":         ("entity",         "underlying",       "entity"),
    "same_name_as":       ("officer",        "same_name_as",     "officer"),
}


def build_hetero_graph(dfs: dict) -> tuple[HeteroData, dict]:
    """
    Assembles the PyG HeteroData object from the ICIJ dataframes.
    Returns (graph, node_id_maps) where node_id_maps lets you look up
    original ICIJ node_ids from PyG integer indices.
    """
    data = HeteroData()

    # --- Node features ---
    data["entity"].x        = featurize_entities(dfs["entities"])
    data["officer"].x       = featurize_officers(dfs["officers"])
    data["intermediary"].x  = featurize_intermediaries(dfs["intermediaries"])
    # Addresses don't have meaningful features — just give them a constant
    data["address"].x       = torch.ones(len(dfs["addresses"]), 1)

    # Build lookup tables: ICIJ node_id (string) → PyG integer index
    id_maps = {
        "entity":       {str(v): i for i, v in enumerate(dfs["entities"]["node_id"])},
        "officer":      {str(v): i for i, v in enumerate(dfs["officers"]["node_id"])},
        "intermediary": {str(v): i for i, v in enumerate(dfs["intermediaries"]["node_id"])},
        "address":      {str(v): i for i, v in enumerate(dfs["addresses"]["node_id"])},
    }

    # Build a single lookup from node_id → (node_type, pyg_index)
    global_id_map = {}
    for ntype, mapping in id_maps.items():
        for icij_id, pyg_idx in mapping.items():
            global_id_map[icij_id] = (ntype, pyg_idx)

    # --- Edges ---
    edge_buckets = {k: ([], []) for k in EDGE_TYPES_WE_CARE_ABOUT}

    for _, row in dfs["edges"].iterrows():
        rel = str(row.get("rel_type", "")).strip()
        if rel not in EDGE_TYPES_WE_CARE_ABOUT:
            continue

        src_id = str(row["node_1"])
        dst_id = str(row["node_2"])

        if src_id not in global_id_map or dst_id not in global_id_map:
            continue  # node might be in a CSV we didn't load

        src_type, src_idx = global_id_map[src_id]
        dst_type, dst_idx = global_id_map[dst_id]

        edge_buckets[rel][0].append(src_idx)
        edge_buckets[rel][1].append(dst_idx)

    for rel_name, (src_type, pyg_rel, dst_type) in EDGE_TYPES_WE_CARE_ABOUT.items():
        srcs, dsts = edge_buckets[rel_name]
        if len(srcs) == 0:
            continue
        edge_index = torch.tensor([srcs, dsts], dtype=torch.long)
        data[src_type, pyg_rel, dst_type].edge_index = edge_index

    print(f"\nGraph summary:")
    for ntype in ["entity", "officer", "intermediary", "address"]:
        if ntype in data.node_types:
            print(f"  {ntype}: {data[ntype].x.shape[0]:,} nodes, "
                  f"{data[ntype].x.shape[1]} features")
    for etype in data.edge_types:
        print(f"  {etype}: {data[etype].edge_index.shape[1]:,} edges")

    return data, id_maps
