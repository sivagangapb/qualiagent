"""
Block 1 – Fill the archive.

Downloads vehicle complaints + recalls from the NHTSA API,
saves the raw responses (so we never download twice),
then cleans them into two tables:
    data/processed/complaints.parquet
    data/processed/recalls.parquet

Run from the project root:
    uv run python -m qualiagent.ingest
"""

import json
import re
import time
from pathlib import Path

import pandas as pd
import requests

# ── Settings ──────────────────────────────────────────────────────────────
BASE_URL = "https://api.nhtsa.gov"
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")

# Exact model names as NHTSA uses them
VEHICLES = {
    "BMW": ["X3", "X5"],
    "TOYOTA": ["RAV4", "CAMRY"],
    "HONDA": ["CR-V", "ACCORD"],
}
YEARS = range(2019, 2024)  # 2019, 2020, 2021, 2022, 2023


# ── 1. Talking to the API ─────────────────────────────────────────────────
def fetch_json(url: str, params: dict, tries: int = 3) -> dict:
    """Call the API and return the JSON packet. Retries if Wi-Fi hiccups."""
    for attempt in range(1, tries + 1):
        try:
            response = requests.get(url, params=params, timeout=30)
            response.raise_for_status()          # error if status is 4xx/5xx
            time.sleep(0.3)                      # be polite to the server
            return response.json()
        except (requests.RequestException, ValueError) as err:
            print(f"  ! attempt {attempt} failed: {err}")
            time.sleep(2 * attempt)              # wait a bit longer each time
    return {}                                    # gave up → empty packet


def cached_fetch(cache_file: Path, url: str, params: dict) -> dict:
    """
    Like fetch_json, but saves the result to disk the first time,
    and reads from disk next time. → Reruns work offline.
    """
    if cache_file.exists():
        return json.loads(cache_file.read_text())

    data = fetch_json(url, params)
    if data:  # only cache successful downloads
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(data))
    return data


def safe_name(*parts) -> str:
    """'HONDA', 'CR-V', 2021 → 'HONDA_CR_V_2021' (safe as a file name)"""
    return re.sub(r"[^A-Za-z0-9]+", "_", "_".join(map(str, parts))).strip("_")


# ── 2. Downloading complaints + recalls ───────────────────────────────────
ENDPOINTS = {
    "complaints": "/complaints/complaintsByVehicle",
    "recalls": "/recalls/recallsByVehicle",
}


def download(kind: str, make: str, model: str, year: int) -> list[dict]:
    """Return the list of records ('results') for one car + year."""
    data = cached_fetch(
        RAW_DIR / kind / f"{safe_name(make, model, year)}.json",
        BASE_URL + ENDPOINTS[kind],
        {"make": make, "model": model, "modelYear": year},
    )
    return data.get("results", [])


# ── 3. Cleaning helper ────────────────────────────────────────────────────
def split_components(text: str) -> list[str]:
    """
    'POWER TRAIN,ELECTRICAL SYSTEM'                → ['ELECTRICAL SYSTEM', 'POWER TRAIN']
    'SERVICE BRAKES, HYDRAULIC'                     → ['SERVICE BRAKES']
    'SERVICE BRAKES, HYDRAULIC:CRITICAL FASTENERS'  → ['SERVICE BRAKES']

    Rule: a comma WITHOUT a space separates different parts.
          ':' and ', ' introduce sub-parts → we keep only the main category.
    """
    if not text:
        return []
    parts = re.split(r",(?! )", text)  # split only on commas not followed by a space
    main = {p.split(":")[0].split(", ")[0].strip().upper() for p in parts}
    return sorted(m for m in main if m)


# ── 4. Main pipeline ──────────────────────────────────────────────────────
def main() -> None:
    complaint_rows, recall_rows = [], []

    for make, models in VEHICLES.items():
        for year in YEARS:
            for model in models:
                complaints_raw = download("complaints", make, model, year)
                recalls_raw = download("recalls", make, model, year)
                print(f"{make} {model} {year}: "
                      f"{len(complaints_raw)} complaints, {len(recalls_raw)} recalls")

                # --- complaints: keep only the fields we need, rename to lowercase
                for r in complaints_raw:
                    complaint_rows.append({
                        "complaint_id": str(r.get("odiNumber")),
                        "make": make,
                        "model": model,
                        "year": year,
                        "components_raw": r.get("components", ""),
                        "components": split_components(r.get("components", "")),
                        "summary": (r.get("summary") or "").strip(),
                        "crash": bool(r.get("crash")),
                        "fire": bool(r.get("fire")),
                        "date_filed": r.get("dateComplaintFiled"),
                    })

                # --- recalls: note the CAPITALISED field names here
                for r in recalls_raw:
                    recall_rows.append({
                        "campaign_id": r.get("NHTSACampaignNumber"),
                        "make": make,
                        "vehicle": f"{model} {year}",
                        "component_raw": r.get("Component", ""),
                        "components": split_components(r.get("Component", "")),
                        "summary": (r.get("Summary") or "").strip(),
                        "consequence": (r.get("Consequence") or "").strip(),
                        "remedy": (r.get("Remedy") or "").strip(),
                        "report_date": r.get("ReportReceivedDate"),
                    })

    # ── Clean complaints
    complaints = pd.DataFrame(complaint_rows)
    complaints = complaints[complaints["summary"] != ""]
    complaints = complaints.drop_duplicates("complaint_id")
    complaints["date_filed"] = pd.to_datetime(
        complaints["date_filed"], format="%m/%d/%Y", errors="coerce"   # US: month/day
    )

    # ── Clean recalls
    # One recall can cover many models/years → it appears many times.
    # Merge into ONE row per recall, with a list of affected vehicles.
    recalls = pd.DataFrame(recall_rows)
    recalls = recalls[recalls["summary"] != ""]
    recalls = recalls.groupby("campaign_id", as_index=False).agg(
        make=("make", "first"),
        component_raw=("component_raw", "first"),
        components=("components", "first"),
        summary=("summary", "first"),
        consequence=("consequence", "first"),
        remedy=("remedy", "first"),
        report_date=("report_date", "first"),
        vehicles=("vehicle", lambda s: sorted(set(s))),
    )
    recalls["report_date"] = pd.to_datetime(
        recalls["report_date"], format="%d/%m/%Y", errors="coerce"     # day/month here!
    )

    # ── Save
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    complaints.to_parquet(PROCESSED_DIR / "complaints.parquet", index=False)
    recalls.to_parquet(PROCESSED_DIR / "recalls.parquet", index=False)

    # ── Sanity check: does the data look reasonable?
    print("\n" + "=" * 50)
    print(f"complaints: {len(complaints):,} rows | recalls: {len(recalls):,} rows")
    print("\ncomplaints per make:")
    print(complaints["make"].value_counts().to_string())
    print("\ntop 10 components:")
    print(complaints["components"].explode().value_counts().head(10).to_string())
    print(f"\nunparsed dates: {complaints['date_filed'].isna().sum()} complaints, "
          f"{recalls['report_date'].isna().sum()} recalls")


if __name__ == "__main__":
    main()