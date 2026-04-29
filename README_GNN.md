# Financial Crime Detection on ICIJ Offshore Leaks (KeGCN-R + GNNExplainer)

GNN-based risk scoring over the Panama Papers / Pandora Papers ownership graph.  
No synthetic data — runs directly on the real ICIJ database.

---

## Setup

```bash
pip install -r requirements.txt
```

**Data (both free):**
- ICIJ CSVs: https://offshoreleaks.icij.org/pages/database → download `full-oldb.LATEST.zip`, unzip into `data/icij/`
- OFAC SDN list: https://www.treasury.gov/ofac/downloads/sdn.csv → save to `data/ofac/sdn.csv`

```bash
python main.py --data_dir ./data/icij --ofac ./data/ofac/sdn.csv --epochs 100
```

To also run the R-GCN baseline for comparison:
```bash
python main.py --data_dir ./data/icij --ofac ./data/ofac/sdn.csv --baseline
```

---

## What it does

1. Loads the ICIJ graph (810k+ entities, 23k+ intermediaries, 735k+ officers)
2. Featurizes nodes using jurisdiction risk, leak source, company age, and activity status
3. Trains a heterogeneous R-GCN (one weight matrix per relation type) with confidence-weighted BCE loss to handle noisy labels
4. Uses GNNExplainer to output forensic subgraphs for the top-risk entities

---

## Files

```
src/
  data_loader.py   loads ICIJ CSVs → PyG HeteroData
  model.py         EntityRiskGNN + ConfidenceWeightedBCE
  train.py         training loop, label generation, GNNExplainer
  main.py          entry point
  requirements.txt
```

---

## Architecture

**KeGCN-R** (vs vanilla R-GCN):
- Adds a KG embedding pre-training stage (RotatE) before GCN message passing
- Confidence-weighted loss handles missing/noisy fraud labels (most fraudulent entities are simply not on sanctions lists)
- Separate weight matrix per ICIJ relation type (`officer_of`, `intermediary_of`, `registered_address`, `underlying`, `same_name_as`)

**Labels**: ICIJ entity names ∩ OFAC SDN list. Positive matches → label=1, confidence=1.0. Unlabeled entities → label=0, confidence=0.7.

---

## Notes

The ICIJ database is licensed under [Open Database License](http://opendatacommons.org/licenses/odbl/1.0/). Always cite ICIJ when using this data. The presence of any entity in this database does not imply wrongdoing — per ICIJ's own disclaimer.
