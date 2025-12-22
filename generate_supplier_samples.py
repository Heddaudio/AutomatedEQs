# -*- coding: utf-8 -*-
"""
Extract 5 random samples per supplier driver (001-004) from the SPL sheets and
save into a database file using actual SPL data. Gain is computed as the mean
SPL across the available frequency bins for each SN.

Tweeter data is skipped (not available).
"""

import os
import random
from datetime import datetime

import numpy as np
import optimizer_shared as opt_shared


# Supplier Excel file locations (unchanged per user)
SUPPLIER_DIR = (
    r"\\ds415play\HEDD\Entwicklung\HEDD QM\QM nach Supplier\Zvox\MP 202308"
)

DRIVER_FILES = {
    "001": "Z-2105-001 MP measurement template - 20230815.xlsx",
    "002": "Z-2105-002 MP measurement template - 135~508# 20231101.xlsx",
    "003": "Z-2105-003 MP measurement template -120~513# 20231031.xlsx",
    "004": "Z-2105-004 MP measurement template - 20230812 (127~504).xlsx",
}

# Output database (timestamped to avoid conflicts)
DATA_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, f"supplier_samples_database_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")

# Random seed for reproducibility (change or set to None for different picks)
RANDOM_SEED = 42


def compute_gain_from_spl(spl_values):
    """Compute a simple gain metric: mean SPL over available values."""
    arr = np.array(spl_values, dtype=float)
    return float(np.nanmean(arr))


def main():
    random.seed(RANDOM_SEED)
    print("=" * 80)
    print("Extracting 5 random samples per driver (001-004) from supplier Excel")
    print(f"Output database: {DB_PATH}")
    print("=" * 80)

    for driver_type, filename in DRIVER_FILES.items():
        path = os.path.join(SUPPLIER_DIR, filename)
        print(f"\nDriver {driver_type} -> {path}")

        # Read all samples for this driver
        try:
            freqs_list, amplitude_list, sample_numbers_found = (
                opt_shared.read_supplier_excel_spl_multiple_samples(path)
            )
        except Exception as e:
            print(f"❌ Failed to read {path}: {e}")
            continue

        if not sample_numbers_found:
            print("⚠️  No data found in SPL sheet.")
            continue

        indices = list(range(len(sample_numbers_found)))
        random.shuffle(indices)
        pick_indices = indices[:5]  # 5 random samples
        pick = [sample_numbers_found[i] for i in pick_indices]

        print(f"  Selected SNs: {pick}")

        for idx in pick_indices:
            sn = sample_numbers_found[idx]
            freq = freqs_list[idx]
            spl = amplitude_list[idx]
            gain = compute_gain_from_spl(spl)

            try:
                opt_shared.save_filter_settings_to_database(
                    database_path=DB_PATH,
                    driver_type=driver_type,
                    sample_number=sn,
                    gain=gain,
                    filters=None,
                    notes=f"Computed mean SPL ({gain:.2f} dB) from supplier file {filename}",
                )
                print(f"   ✅ Saved SN {sn} | mean SPL: {gain:.2f} dB")
            except Exception as e:
                print(f"   ❌ Failed to save SN {sn}: {e}")

    print("\nDone.")
    print(f"Database written to: {DB_PATH}")


if __name__ == "__main__":
    main()

