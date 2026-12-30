"""
Build the DNN category JSON from summary_all_masses.csv.

  python make_dnn_category_json.py               # region A (signal region)
  python make_dnn_category_json.py --region D    # also B, C
"""
import argparse
import csv
import json
import math

SUMMARY = ("/eos/user/b/bbapi/www/Analysis_plots/DisCO_DNN_full_d0p01_c0p12_m0p015_bs12288_v3_test/"
           "DNN_plots_param/summary_all_masses.csv")

OPS = {"A": (">=", ">="), "B": (">=", "<"), "C": ("<", ">="), "D": ("<", "<")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", default=SUMMARY)
    ap.add_argument("--region", default="A", choices=list(OPS))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or f"dnn_categories_region{args.region}.json"
    op1, op2 = OPS[args.region]

    lines = []
    with open(args.summary) as f:
        for row in csv.DictReader(f):
            m = int(float(row["mass"]))
            t1, t2 = (float(row[k]) if row[k] else math.nan for k in ("CUT1", "CUT2"))
            if math.isnan(t1) or math.isnan(t2):
                print(f"M{m}: no cuts in summary, left out")
                continue
            cat = {"cat_filter": [["n_bJets", ">=", 2],
                                  [f"DNN1_M{m}", op1, round(t1, 4)],
                                  [f"DNN2_M{m}", op2, round(t2, 4)]]}
            lines.append(f'"M{m}": {json.dumps(cat)}')

    text = "{\n" + ",\n".join(lines) + "\n}\n"
    json.loads(text)                      # sanity check
    with open(out, "w") as f:
        f.write(text)
    print(text)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
