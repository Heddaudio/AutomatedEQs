# -*- coding: utf-8 -*-
"""
Automated gain computation for drivers 001–004.

For each driver type (001 mid, 002/003/004 woofers) this script:
- Picks 3 random sample numbers from the supplier Excel file.
- Runs the existing optimizer flow (gain-only) using optimizer_shared helpers.
- Saves the gains into the shared Excel database.

Database path: saves to `\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data\supplier_samples_database_20251209_122559.xlsx`.
"""

import os
import glob
import random
from datetime import datetime
import numpy as np
import pandas as pd

import optimizer_shared as opt_shared
import driver_configs as drv_cfg


# ---- Config ----
DATA_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"


def get_latest_db():
    """Return the most recent supplier_samples_database_*.xlsx in DATA_DIR."""
    pattern = os.path.join(DATA_DIR, "supplier_samples_database_*.xlsx")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No database files found matching {pattern}")
    return max(files, key=os.path.getmtime)


DB_PATH = get_latest_db()
SAMPLES_PER_DRIVER = 2

BASE_PATH = r"\\ds415play\HEDD\Entwicklung\HEDD QM\QM nach Supplier\Zvox\MP 202308"

DRIVER_FILES = {
    "001": "Z-2105-001 MP measurement template - 20230815.xlsx",            # Mid-range (3-way)
    "002": "Z-2105-002 MP measurement template - 135~508# 20231101.xlsx",    # Woofer Type05
    "003": "Z-2105-003 MP measurement template -120~513# 20231031.xlsx",     # Woofer Type07
    "004": "Z-2105-004 MP measurement template - 20230812 (127~504).xlsx",   # Woofer Type20
}


def list_available_samples(filepath):
    """
    Return all sample numbers in the supplier Excel file (column A, rows 7+).
    """
    df = pd.read_excel(filepath, sheet_name="SPL", header=None, usecols=[0], engine="openpyxl")
    samples = []
    for val in df.iloc[6:, 0].tolist():  # rows starting at index 6 == row 7
        if pd.isna(val):
            continue
        try:
            samples.append(int(val))
        except Exception:
            continue
    return samples


def load_samples(filepath, sample_numbers):
    """
    Load specific samples from supplier Excel (minimal logging).
    """
    freqs_list = []
    amp_list = []
    for sn in sample_numbers:
        freqs, amp = opt_shared.read_supplier_excel_spl(filepath, sample_number=sn)
        freqs_list.append(freqs)
        amp_list.append(amp)
    return freqs_list, amp_list


def compute_gain(driver_code, filepath):
    """
    Compute gains for SAMPLES_PER_DRIVER random samples of the given driver.
    """
    config_key = "mid" if driver_code == "001" else "woofer"
    config = drv_cfg.get_driver_config(config_key)

    print(f"\n=== Driver {driver_code} ({config['name']}) ===")
    print(f"Reading: {filepath}")

    available = list_available_samples(filepath)
    if len(available) < SAMPLES_PER_DRIVER:
        raise ValueError(f"Only {len(available)} samples available in {filepath}")
    sample_numbers = random.sample(available, SAMPLES_PER_DRIVER)
    print(f"Selected samples: {sample_numbers}")

    freqs_list, amp_list = load_samples(filepath, sample_numbers)

    # Build frequency grid
    all_freqs_min = max([freqs.min() for freqs in freqs_list])
    all_freqs_max = min([freqs.max() for freqs in freqs_list])
    freq_min = max(all_freqs_min, config["frequency_range"][0])
    freq_max = min(all_freqs_max, config["frequency_range"][1])

    target_freqs = drv_cfg.create_high_res_frequency_grid(
        freq_min, freq_max, config["target_frequency_resolution"]
    )

    # Interpolate measurements
    amplitude_interp_list = opt_shared.interpolate_to_high_resolution(
        freqs_list, amp_list, target_freqs
    )

    # Create driver-specific target function
    target_amplitude_db = drv_cfg.create_target_function(target_freqs, driver_code)
    smooth_target = opt_shared.smooth_spectrum_db(target_amplitude_db, target_freqs, 1 / 3)

    # Gain optimization per sample
    for amp_interp, sn in zip(amplitude_interp_list, sample_numbers):
        lower, upper = config["frequency_range"]
        optimized_gain, adjusted_amp, _ = opt_shared.optimizeGain_short(
            amp_interp, None, target_freqs, lower, upper, smooth_target
        )
        print(f"  SN {sn}: gain {optimized_gain:.2f} dB over {lower}-{upper} Hz")

        notes = f"AutoGain {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        opt_shared.save_filter_settings_to_database(
            database_path=DB_PATH,
            driver_type=driver_code,
            sample_number=sn,
            gain=optimized_gain,
            filters=None,
            notes=notes,
        )


def main():
    random.seed()  # Use system entropy

    for driver_code, filename in DRIVER_FILES.items():
        filepath = os.path.join(BASE_PATH, filename)
        if not os.path.exists(filepath):
            print(f"⚠️  Missing file for driver {driver_code}: {filepath}")
            continue

        try:
            compute_gain(driver_code, filepath)
        except Exception as e:
            print(f"❌ Driver {driver_code} failed: {e}")

    print("\n✅ AutoGain run complete.")
    print(f"Database updated: {DB_PATH}")


if __name__ == "__main__":
    main()

