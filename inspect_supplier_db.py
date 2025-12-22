# -*- coding: utf-8 -*-
"""
Inspect the supplier samples database file and print row counts and sample rows.
"""

import os
import pandas as pd

DATA_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"
DB_PATH = os.path.join(DATA_DIR, "supplier_samples_database_20251209_122559.xlsx")


def main():
    if not os.path.exists(DB_PATH):
        print(f"Database not found: {DB_PATH}")
        return

    xls = pd.ExcelFile(DB_PATH, engine="openpyxl")
    for sheet in xls.sheet_names:
        df = pd.read_excel(DB_PATH, sheet_name=sheet, engine="openpyxl")
        print(f"{sheet}: {len(df)} rows")
        if "Gain" in df.columns:
            print(df[["SN", "Driver_Type", "Gain"]].head())
        else:
            print(df[["SN", "Driver_Type", "Gain_1", "Gain_2"]].head())
        print()


if __name__ == "__main__":
    main()

