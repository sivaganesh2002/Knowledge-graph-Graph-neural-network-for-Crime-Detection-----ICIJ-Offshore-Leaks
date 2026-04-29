"""
main.py

Entry point. Run this after downloading the ICIJ data and OFAC SDN list.

Usage:
    python main.py --data_dir ./data/icij --ofac ./data/ofac/sdn.csv

Data sources:
    ICIJ  : https://offshoreleaks.icij.org/pages/database  (free)
    OFAC  : https://www.treasury.gov/ofac/downloads/sdn.csv (public domain)
"""

import argparse
from data_loader import load_csvs, build_hetero_graph
from train import run_training, run_baseline, explain_high_risk_entities


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./data/icij",
                        help="Folder with the ICIJ CSV files")
    parser.add_argument("--ofac",     default="./data/ofac/sdn.csv",
                        help="OFAC SDN list CSV")
    parser.add_argument("--epochs",   type=int, default=100)
    parser.add_argument("--baseline", action="store_true",
                        help="Also run the R-GCN baseline for comparison")
    args = parser.parse_args()

    print("Loading ICIJ Offshore Leaks graph...")
    dfs  = load_csvs(args.data_dir)
    data, id_maps = build_hetero_graph(dfs)

    if args.baseline:
        baseline_auc = run_baseline(dfs["entities"].copy(), args.ofac,
                                    data=data, epochs=args.epochs)

    model, risk_scores = run_training(
        data, dfs["entities"], args.ofac, epochs=args.epochs
    )

    explain_high_risk_entities(
        model, data, risk_scores, dfs["entities"], top_k=15, threshold=0.7
    )

    # Save outputs for the dashboard
    import json
    import numpy as np

    top20_idx = np.argsort(risk_scores)[::-1][:20]
    results = []
    for i in top20_idx:
        row = dfs["entities"].iloc[i]
        results.append({
            "name":         str(row.get("name", "")),
            "jurisdiction": str(row.get("jurisdiction_description", "")),
            "source":       str(row.get("sourceID", "")),
            "risk_score":   float(risk_scores[i]),
            "node_id":      str(row.get("node_id", i)),
        })

    with open("top20_high_risk.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved top20_high_risk.json")


if __name__ == "__main__":
    main()
