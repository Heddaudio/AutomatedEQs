# -*- coding: utf-8 -*-
"""
Plot all target functions for drivers 001-004 and Tweeter on a single plot.
Shows both theoretical targets and measured targets (for Woofer 003 and Tweeter).
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
import driver_configs as drv_cfg

# ========== PATH CONFIGURATION ==========
# Configuration: Set to True when working on travel laptop
USE_TRAVEL_LAPTOP_PATHS = True  # Change to True for travel laptop

# Default paths (network/server)
DEFAULT_CLIO_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\TestMessplatzCarlos\Clio Messungen\16_12_25"

# Travel laptop paths
TRAVEL_CLIO_DIR = r"C:\Users\dmitr\Documents\Projects\16_12_25"

# Select paths based on configuration
CLIO_DIR = TRAVEL_CLIO_DIR if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_CLIO_DIR

# Measured target file names
WOOFER_003_TARGET_FILE = "Woofer only 128k Produktionsreferenz 100mV.txt"
TWEETER_TARGET_FILE = "Tweeter only 128k Produktionsreferenz 100mV.txt"

def read_clio_frequency_response(filepath):
    """
    Read Clio measurement file with Freq, Real, Imag columns.
    Handles scientific notation (E+...) properly.
    
    Parameters
    ----------
    filepath : str
        Path to the Clio measurement file
        
    Returns
    -------
    df : pd.DataFrame
        DataFrame with columns: freq, real, Imag
    """
    print(f"Reading Clio file: {os.path.basename(filepath)}")
    
    # Read file - pandas can handle scientific notation automatically
    df = pd.read_csv(
        filepath,
        sep='\s+',  # Use regex for whitespace separator
        skiprows=1,  # Skip the header row
        names=["freq", "real", "Imag"]  # Use simple column names
    )
    
    # Convert to float (pandas handles E+ notation automatically)
    df['freq'] = pd.to_numeric(df['freq'], errors='coerce')
    df['real'] = pd.to_numeric(df['real'], errors='coerce')
    df['Imag'] = pd.to_numeric(df['Imag'], errors='coerce')
    
    # Remove any rows with NaN values
    df = df.dropna().reset_index(drop=True)
    
    print(f"   ✅ Read {len(df)} frequency points")
    print(f"   Frequency range: {df['freq'].min():.2f} - {df['freq'].max():.2f} Hz")
    
    return df

def calculate_frequency_response_from_real_imag(df, p0=2e-5):
    """
    Calculate frequency response from real and imag parts.
    Uses the same approach as in automatisierte_filter_onefile_V4.py
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame with columns: freq, real, Imag
    p0 : float
        Reference pressure in Pa (default: 2e-5)
        
    Returns
    -------
    freqs : np.ndarray
        Frequency array
    amplitude_db : np.ndarray
        Amplitude in dB SPL
    pressure : np.ndarray
        Pressure magnitude in Pa
    """
    # Create complex spectrum from real and imag parts
    K = df['real'].values + 1j * df['Imag'].values
    
    # Calculate magnitude (pressure)
    A = np.abs(K)
    
    # Convert to dB SPL
    amplitude_db = 20 * np.log10(A / p0 + 1e-12)
    
    return df['freq'].values, amplitude_db, A

# Driver configurations
drivers = {
    '001': {'name': 'Mid-Range (3-way)', 'freq_range': (150, 6000), 'color': 'blue'},
    '002': {'name': 'Woofer Type05 (5")', 'freq_range': (30, 1500), 'color': 'orange'},
    '003': {'name': 'Woofer Type07 (7")', 'freq_range': (30, 1500), 'color': 'green'},
    '004': {'name': 'Woofer Type20 (3-way)', 'freq_range': (30, 1500), 'color': 'red'},
    'Tweeter': {'name': 'Tweeter', 'freq_range': (1000, 20000), 'color': 'purple'},
}

print("=" * 80)
print("Generating Combined Target Functions Plot")
print("=" * 80)

# Create figure with three subplots: full range, zoomed, and measured targets
fig = plt.figure(figsize=(16, 14))

# Full range plot
ax1 = plt.subplot(3, 1, 1)

for driver_code, info in drivers.items():
    freq_min, freq_max = info['freq_range']
    
    # Create high-res frequency grid
    target_freqs = drv_cfg.create_high_res_frequency_grid(
        freq_min, freq_max, 8192
    )
    
    # Generate target function
    target_amplitude_db = drv_cfg.create_target_function(target_freqs, driver_code)
    
    # Plot
    ax1.semilogx(target_freqs, target_amplitude_db, 
                color=info['color'], linewidth=2.5, 
                label=f"Driver {driver_code}: {info['name']}")
    
    # Print summary
    mean_spl = np.mean(target_amplitude_db)
    min_spl = np.min(target_amplitude_db)
    max_spl = np.max(target_amplitude_db)
    
    print(f"\nDriver {driver_code} ({info['name']}):")
    print(f"  Frequency range: {freq_min} - {freq_max} Hz")
    print(f"  Mean SPL: {mean_spl:.2f} dB")
    print(f"  Min SPL: {min_spl:.2f} dB")
    print(f"  Max SPL: {max_spl:.2f} dB")

ax1.set_xlabel('Frequency [Hz]', fontsize=12)
ax1.set_ylabel('Target SPL [dB]', fontsize=12)
ax1.set_title('All Driver Target Functions (Full Range)', fontsize=14, fontweight='bold')
ax1.grid(True, which='both', linestyle=':', linewidth=0.5, alpha=0.7)
ax1.legend(loc='best', fontsize=10, framealpha=0.9)
ax1.set_xlim(20, 25000)
ax1.set_ylim(65, 77)

# Zoomed plot (overlapping frequency ranges)
ax2 = plt.subplot(3, 1, 2)

# Plot woofers and mid-range in overlapping range
for driver_code, info in drivers.items():
    if driver_code == 'Tweeter':
        continue  # Skip tweeter in zoomed view
    
    freq_min, freq_max = info['freq_range']
    
    # Create high-res frequency grid
    target_freqs = drv_cfg.create_high_res_frequency_grid(
        freq_min, freq_max, 8192
    )
    
    # Generate target function
    target_amplitude_db = drv_cfg.create_target_function(target_freqs, driver_code)
    
    # Plot
    ax2.semilogx(target_freqs, target_amplitude_db, 
                color=info['color'], linewidth=2.5, 
                label=f"Driver {driver_code}: {info['name']}")

ax2.set_xlabel('Frequency [Hz]', fontsize=12)
ax2.set_ylabel('Target SPL [dB]', fontsize=12)
ax2.set_title('Woofer and Mid-Range Targets (Zoomed: 30-6000 Hz)', fontsize=14, fontweight='bold')
ax2.grid(True, which='both', linestyle=':', linewidth=0.5, alpha=0.7)
ax2.legend(loc='best', fontsize=10, framealpha=0.9)
ax2.set_xlim(30, 6000)
ax2.set_ylim(67, 73)

# Measured targets plot (Woofer 003 and Tweeter)
ax3 = plt.subplot(3, 1, 3)
p0 = 2e-5  # Reference pressure in Pa

# Load and plot Woofer 003 measured target
woofer_003_path = os.path.join(CLIO_DIR, WOOFER_003_TARGET_FILE)
try:
    if os.path.exists(woofer_003_path):
        print(f"\nLoading measured target for Woofer 003...")
        df_woofer = read_clio_frequency_response(woofer_003_path)
        woofer_freqs, woofer_spl, _ = calculate_frequency_response_from_real_imag(df_woofer, p0)
        ax3.semilogx(woofer_freqs, woofer_spl, 
                    color='green', linewidth=2.5, linestyle='--',
                    label='Woofer 003 (Measured)')
        print(f"   ✅ Loaded Woofer 003 measured target: {len(woofer_freqs)} points")
    else:
        print(f"   ⚠️  Woofer 003 target file not found: {woofer_003_path}")
except Exception as e:
    print(f"   ⚠️  Error loading Woofer 003 target: {e}")

# Load and plot Tweeter measured target
tweeter_path = os.path.join(CLIO_DIR, TWEETER_TARGET_FILE)
try:
    if os.path.exists(tweeter_path):
        print(f"\nLoading measured target for Tweeter...")
        df_tweeter = read_clio_frequency_response(tweeter_path)
        tweeter_freqs, tweeter_spl, _ = calculate_frequency_response_from_real_imag(df_tweeter, p0)
        ax3.semilogx(tweeter_freqs, tweeter_spl, 
                    color='purple', linewidth=2.5, linestyle='--',
                    label='Tweeter (Measured)')
        print(f"   ✅ Loaded Tweeter measured target: {len(tweeter_freqs)} points")
    else:
        print(f"   ⚠️  Tweeter target file not found: {tweeter_path}")
except Exception as e:
    print(f"   ⚠️  Error loading Tweeter target: {e}")

# Also plot theoretical targets for comparison
woofer_003_info = drivers['003']
tweeter_info = drivers['Tweeter']

# Plot theoretical Woofer 003
woofer_003_freqs = drv_cfg.create_high_res_frequency_grid(
    woofer_003_info['freq_range'][0], woofer_003_info['freq_range'][1], 8192
)
woofer_003_theoretical = drv_cfg.create_target_function(woofer_003_freqs, '003')
ax3.semilogx(woofer_003_freqs, woofer_003_theoretical,
            color='green', linewidth=2.5, linestyle='-', alpha=0.7,
            label='Woofer 003 (Theoretical)')

# Plot theoretical Tweeter
tweeter_freqs = drv_cfg.create_high_res_frequency_grid(
    tweeter_info['freq_range'][0], tweeter_info['freq_range'][1], 8192
)
tweeter_theoretical = drv_cfg.create_target_function(tweeter_freqs, 'Tweeter')
ax3.semilogx(tweeter_freqs, tweeter_theoretical,
            color='purple', linewidth=2.5, linestyle='-', alpha=0.7,
            label='Tweeter (Theoretical)')

ax3.set_xlabel('Frequency [Hz]', fontsize=12)
ax3.set_ylabel('Target SPL [dB]', fontsize=12)
ax3.set_title('Measured vs Theoretical Targets (Woofer 003 & Tweeter)', fontsize=14, fontweight='bold')
ax3.grid(True, which='both', linestyle=':', linewidth=0.5, alpha=0.7)
ax3.legend(loc='best', fontsize=10, framealpha=0.9)
ax3.set_xlim(20, 25000)
ax3.set_ylim(40, 120)

plt.tight_layout()
output_file = 'all_target_functions.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"\n✅ Saved plot to: {output_file}")
plt.show(block=True)  # Changed to block=True to keep plot open

print("\n✅ Target functions plot complete!")

