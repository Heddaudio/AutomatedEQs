# -*- coding: utf-8 -*-
"""
Simple GUI to search the optimization database by Driver Type and SN.
"""

import os
import glob
import tkinter as tk
from tkinter import ttk, messagebox
import pandas as pd

DATA_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"
VALID_DRIVERS = ["001", "002", "003", "004", "Tweeter"]


def get_latest_db():
    pattern = os.path.join(DATA_DIR, "supplier_samples_database_*.xlsx")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No database files found matching {pattern}")
    return max(files, key=os.path.getmtime)


def resolve_sheet(driver: str) -> str:
    if driver.lower() == "tweeter":
        return "Driver_Tweeter"
    try:
        driver_num = f"{int(driver):03d}"
    except Exception:
        driver_num = driver
    return f"Driver_{driver_num}"


def search(driver: str, sn: str) -> pd.DataFrame:
    sheet = resolve_sheet(driver)
    db_path = get_latest_db()
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")
    try:
        df = pd.read_excel(db_path, sheet_name=sheet, engine="openpyxl")
    except Exception as e:
        raise RuntimeError(f"Failed to read sheet '{sheet}': {e}")

    if "Driver_Type" in df.columns:
        df["Driver_Type"] = df["Driver_Type"].astype(str)
        df["Driver_Type"] = df["Driver_Type"].apply(
            lambda x: f"{int(float(x)):03d}" if x.replace(".", "").isdigit() else x
        )

    try:
        sn_int = int(sn)
    except Exception:
        raise ValueError("SN must be an integer")

    return df[df["SN"] == sn_int]


class SearchApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Database Search")
        self.geometry("520x360")
        self.resizable(False, False)
        self._build_ui()

    def _build_ui(self):
        pad = {"padx": 10, "pady": 8}

        tk.Label(self, text="Driver (001/002/003/004/Tweeter):").grid(row=0, column=0, sticky="w", **pad)
        self.driver_var = tk.StringVar(value=VALID_DRIVERS[0])
        self.driver_combo = ttk.Combobox(self, textvariable=self.driver_var, values=VALID_DRIVERS, state="readonly")
        self.driver_combo.grid(row=0, column=1, sticky="we", **pad)

        tk.Label(self, text="Sample Number (SN):").grid(row=1, column=0, sticky="w", **pad)
        self.sn_var = tk.StringVar()
        tk.Entry(self, textvariable=self.sn_var).grid(row=1, column=1, sticky="we", **pad)

        btn_frame = tk.Frame(self)
        btn_frame.grid(row=2, column=0, columnspan=2, sticky="e", **pad)
        tk.Button(btn_frame, text="Search", command=self.on_search).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Clear", command=self.clear_results).pack(side="left", padx=5)

        self.text = tk.Text(self, height=14, width=60, wrap="none")
        self.text.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=10, pady=(0, 10))
        self.grid_columnconfigure(1, weight=1)

    def clear_results(self):
        self.text.delete("1.0", tk.END)

    def on_search(self):
        driver = self.driver_var.get().strip()
        sn = self.sn_var.get().strip()
        if not sn:
            messagebox.showwarning("Input required", "Please enter a sample number (SN).")
            return
        try:
            matches = search(driver, sn)
            self.clear_results()
            if matches.empty:
                self.text.insert(tk.END, f"No entry found for driver {driver} with SN {sn}.\n")
            else:
                # Format gains to 1 decimal place for display (DB remains unrounded)
                display_df = matches.copy()
                for col in ["Gain", "Gain_1", "Gain_2"]:
                    if col in display_df.columns:
                        display_df[col] = display_df[col].apply(
                            lambda v: f"{v:.1f}" if pd.notna(v) else ""
                        )

                self.text.insert(tk.END, f"Matches in {resolve_sheet(driver)} (SN {sn}):\n\n")
                self.text.insert(tk.END, display_df.to_string(index=False))
                self.text.insert(tk.END, "\n")
        except Exception as e:
            messagebox.showerror("Error", str(e))


if __name__ == "__main__":
    app = SearchApp()
    app.mainloop()

