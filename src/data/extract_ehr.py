"""
Parse IU X-Ray reports from Kaggle CSV format.
  indiana_reports.csv     : uid, filename, tags, impression, findings
  indiana_projections.csv : uid, filename, projection (frontal/lateral)

Output: data/processed/ehr_data.csv
"""

import csv
import pandas as pd
from collections import Counter
from pathlib import Path
from omegaconf import OmegaConf


def main():
    cfg         = OmegaConf.load("configs/config.yaml")
    reports_dir = Path(cfg.data.raw_dir) / "reports"
    out_path    = Path(cfg.data.processed_dir) / "ehr_data.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    reports_df     = pd.read_csv(reports_dir / "indiana_reports.csv")
    projections_df = pd.read_csv(reports_dir / "indiana_projections.csv")

    print(f"Reports:     {len(reports_df)} rows")
    print(f"Projections: {len(projections_df)} rows")
    print(f"Report columns: {list(reports_df.columns)}")

    # Map uid -> list of image filenames (strip extension for image_id)
    uid_to_images = (
        projections_df
        .groupby("uid")["filename"]
        .apply(lambda x: "|".join(str(f).replace(".png", "") for f in x))
        .to_dict()
    )

    records = []
    for _, row in reports_df.iterrows():
        findings   = str(row.get("findings",   "") or "").strip()
        impression = str(row.get("impression", "") or "").strip()

        if not findings and not impression:
            continue

        # tags column has semicolon or comma separated MeSH conditions
        raw_tags   = str(row.get("MeSH", "") or "")
        conditions = [t.strip() for t in raw_tags.replace(";", "|").split("|") if t.strip()]
        conditions = [c for c in conditions if c.lower() != "normal"]

        parts = []
        if findings:
            parts.append(f"FINDINGS: {findings}")
        if impression:
            parts.append(f"IMPRESSION: {impression}")
        full_report = " ".join(parts)

        uid       = row["uid"]
        image_ids = uid_to_images.get(uid, "")

        records.append({
            "report_id":   uid,
            "image_ids":   image_ids,
            "conditions":  "|".join(conditions),
            "findings":    findings,
            "impression":  impression,
            "full_report": full_report,
        })

    fieldnames = ["report_id", "image_ids", "conditions",
                  "findings", "impression", "full_report"]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nSaved {len(records)} records -> {out_path}")

    all_conds = []
    for r in records:
        all_conds.extend(c for c in r["conditions"].split("|") if c)
    print("\nTop 10 conditions:")
    for cond, cnt in Counter(all_conds).most_common(10):
        print(f"  {cond}: {cnt}")


if __name__ == "__main__":
    main()