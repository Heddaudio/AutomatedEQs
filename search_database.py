# -*- coding: utf-8 -*-
"""
Search the optimization database by driver type and sample number (SN).

Usage examples:
  python search_database.py --driver 002 --sn 460
  python search_database.py --driver Tweeter --sn 15

Driver codes:
  - 001, 002, 003, 004, Tweeter

Output: matching row(s) printed to the console.
"""

import argparse
import os
import glob
import sys
import pandas as pd

DATA_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"

VALID_DRIVERS = ["001", "002", "003", "004", "Tweeter"]


def get_latest_db():
    pattern = os.path.join(DATA_DIR, "supplier_samples_database_*.xlsx")
    files = glob.glob(pattern)
    if not files:
        sys.exit(f"No database files found matching {pattern}")
    return max(files, key=os.path.getmtime)


DB_PATH = get_latest_db()


def resolve_sheet(driver: str) -> str:
    if driver.lower() == "tweeter":
        return "Driver_Tweeter"
    # Normalize numeric codes to 3 digits with leading zeros
    try:
        driver_num = f"{int(driver):03d}"
    except Exception:
        driver_num = driver
    return f"Driver_{driver_num}"


def search_entry(driver: str, sn: int):
    sheet = resolve_sheet(driver)
    if not os.path.exists(DB_PATH):
        sys.exit(f"Database not found: {DB_PATH}")

    try:
        df = pd.read_excel(DB_PATH, sheet_name=sheet, engine="openpyxl")
    except Exception as e:
        sys.exit(f"Failed to read sheet '{sheet}': {e}")

    # Normalize driver type column if present
    if "Driver_Type" in df.columns:
        df["Driver_Type"] = df["Driver_Type"].astype(str)
        df["Driver_Type"] = df["Driver_Type"].apply(
            lambda x: f"{int(float(x)):03d}" if x.replace(".", "").isdigit() else x
        )

    matches = df[df["SN"] == sn]
    if matches.empty:
        print(f"No entry found for driver '{driver}' (sheet '{sheet}') with SN {sn}.")
        return

    print(f"Matches in sheet '{sheet}' for SN {sn}:")
    print(matches.to_string(index=False))


def prompt_for_input():
    """
    Small interactive UI: prompts for driver and SN.
    """
    print("=== Database Search UI ===")
    print(f"DB: {DB_PATH}")
    print("Available drivers: 001, 002, 003, 004, Tweeter")
    while True:
        driver = input("Enter driver (001/002/003/004/Tweeter, or 'q' to quit): ").strip()
        if driver.lower() in ("q", "quit", "exit"):
            sys.exit(0)
        # Normalize
        if driver.lower() == "tweeter":
            driver_norm = "Tweeter"
        else:
            try:
                driver_norm = f"{int(driver):03d}"
            except Exception:
                print("Invalid driver. Try again.")
                continue
        if driver_norm not in VALID_DRIVERS:
            print("Unsupported driver. Try again.")
            continue

        sn_str = input("Enter sample number (SN): ").strip()
        try:
            sn = int(sn_str)
        except Exception:
            print("SN must be an integer. Try again.")
            continue

        return driver_norm, sn


def main():
    parser = argparse.ArgumentParser(description="Search the optimization database by driver and SN.")
    parser.add_argument("--driver", help="Driver code: 001, 002, 003, 004, or Tweeter")
    parser.add_argument("--sn", type=int, help="Sample number (SN) to search for")
    args = parser.parse_args()

    if args.driver and args.sn is not None:
        search_entry(args.driver, args.sn)
    else:
        driver, sn = prompt_for_input()
        search_entry(driver, sn)


if __name__ == "__main__":
    main()

