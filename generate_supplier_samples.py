# -*- coding: utf-8 -*-
"""
Extract 5 random samples per supplier driver (001-004) from the SPL sheets and
save into a database file with optimized gain values.

For each sample:
1. Reads SPL data from supplier Excel files
2. Interpolates to high-resolution frequency grid
3. Creates driver-specific target function
4. Optimizes gain adjustment using the same algorithm as Optimization_Woofer.py
5. Saves optimized gain value to database

The gain value saved is the optimized gain adjustment (negative dB value like -40 dB),
not the mean SPL measurement (positive dB value like 113 dB).

Tweeter data is skipped (not available).
"""

import os
import random
from datetime import datetime

import numpy as np
import optimizer_shared as opt_shared
import driver_configs as drv_cfg


# ========== PATH CONFIGURATION ==========
# Configuration: Set to True when working on travel laptop
USE_TRAVEL_LAPTOP_PATHS = True # Change to True for travel laptop

# Default paths (network)
DEFAULT_SUPPLIER_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD QM\QM nach Supplier\Zvox\MP 202308"
DEFAULT_DATA_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"

# Travel laptop paths
TRAVEL_SUPPLIER_DIR = r"F:\CursorData\MP 202308"
TRAVEL_DATA_DIR = r"F:\CursorData\Data"

# Select paths based on configuration
SUPPLIER_DIR = TRAVEL_SUPPLIER_DIR if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_SUPPLIER_DIR

DRIVER_FILES = {
    "001": "Z-2105-001 MP measurement template - 20230815.xlsx",
    "002": "Z-2105-002 MP measurement template - 135~508# 20231101.xlsx",
    "003": "Z-2105-003 MP measurement template -120~513# 20231031.xlsx",
    "004": "Z-2105-004 MP measurement template - 20230812 (127~504).xlsx",
}

# Output database (timestamped to avoid conflicts)
DATA_DIR = TRAVEL_DATA_DIR if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_DATA_DIR
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, f"supplier_samples_database_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx")

# Random seed for reproducibility (change or set to None for different picks)
RANDOM_SEED = 42


def compute_optimized_gain(driver_type, freqs, amplitude):
    """
    Compute optimized gain adjustment for a driver measurement.
    
    Parameters:
        driver_type (str): Driver type ('001', '002', '003', '004')
        freqs (np.ndarray): Frequency values in Hz
        amplitude (np.ndarray): Amplitude values in dB SPL
    
    Returns:
        float: Optimized gain adjustment in dB (negative value to bring measurement to target)
    """
    # Get driver configuration
    if driver_type == '001':
        config = drv_cfg.get_driver_config('mid')
    else:
        config = drv_cfg.get_driver_config('woofer')
    
    # Find common frequency range
    freq_min = max(freqs.min(), config['frequency_range'][0])
    freq_max = min(freqs.max(), config['frequency_range'][1])
    
    # Create high-resolution frequency grid
    target_freqs = drv_cfg.create_high_res_frequency_grid(
        freq_min, freq_max, config['target_frequency_resolution']
    )
    
    # Interpolate measurement to high-resolution grid
    from scipy.interpolate import interp1d
    valid_mask = ~(np.isnan(freqs) | np.isnan(amplitude))
    freqs_clean = freqs[valid_mask]
    amplitude_clean = amplitude[valid_mask]
    
    if len(freqs_clean) == 0:
        return 0.0
    
    interp_func = interp1d(
        freqs_clean, amplitude_clean, kind='linear',
        bounds_error=False,
        fill_value=(amplitude_clean[0], amplitude_clean[-1])
    )
    amplitude_interp = interp_func(target_freqs)
    
    # Create target function
    target_amplitude_db = drv_cfg.create_target_function(target_freqs, driver_type)
    
    # Smooth target
    smooth_target = opt_shared.smooth_spectrum_db(target_amplitude_db, target_freqs, 1/3)
    
    # Optimize gain
    lowerFreq = config['frequency_range'][0]
    upperFreq = config['frequency_range'][1]
    
    optimizedGain, _, _ = opt_shared.optimizeGain_short(
        amplitude_interp, None, target_freqs,
        lowerFreq, upperFreq,
        smooth_target
    )
    
    return optimizedGain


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
            unique_sn = opt_shared.build_unique_sn(driver_type, sn)

            # Calculate optimized gain (not just mean SPL)
            try:
                optimized_gain = compute_optimized_gain(driver_type, freq, spl)
                
                opt_shared.save_filter_settings_to_database(
                    database_path=DB_PATH,
                    driver_type=driver_type,
                    sample_number=unique_sn,
                    gain=optimized_gain,
                    filters=None,
                    notes=(
                        f"Optimized gain ({optimized_gain:.2f} dB) computed from supplier file {filename}; "
                        f"orig SN {sn}"
                    ),
                )
                print(f"   ✅ Saved SN {unique_sn} (orig {sn}) | optimized gain: {optimized_gain:.2f} dB")
            except Exception as e:
                print(f"   ❌ Failed to process SN {sn}: {e}")

    print("\nDone.")
    print(f"Database written to: {DB_PATH}")
    print("✅ All samples saved with optimized gain values (not mean SPL)")


if __name__ == "__main__":
    main()

