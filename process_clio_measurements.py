# -*- coding: utf-8 -*-
"""
Process Clio measurement files and calculate frequency response from real and imag parts.

This script:
1. Reads the two files from Clio Messungen folder
2. Converts format (handles scientific notation E+...)
3. Creates properly formatted files with "freq", "real", "Imag" columns
4. Calculates frequency response using existing function
"""

import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt

# Reference pressure
p0 = 2e-5  # Pa

# Paths
input_dir = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\TestMessplatzCarlos\Clio Messungen"
output_dir = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\TestMessplatzCarlos\Clio Messungen\Processed"

# Create output directory if it doesn't exist
os.makedirs(output_dir, exist_ok=True)

# File names
messreferenz_file = "Messreferenz Produktion 80mV 128k.txt"
transfer_file = "TransferMessbogen 80mV Woofer Sample 505.txt"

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
    print(f"Reading file: {os.path.basename(filepath)}")
    
    # Read file - pandas can handle scientific notation automatically
    # The file uses whitespace as delimiter, first row is header
    # Read without dtype first, then convert (more robust for scientific notation)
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
    
    print(f"  Read {len(df)} frequency points")
    print(f"  Frequency range: {df['freq'].min():.2f} - {df['freq'].max():.2f} Hz")
    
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
    complex_spectrum : np.ndarray
        Complex spectrum
    """
    # Create complex spectrum from real and imag parts
    K = df['real'].values + 1j * df['Imag'].values
    
    # Calculate magnitude (pressure)
    A = np.abs(K)
    
    # Convert to dB SPL
    amplitude_db = 20 * np.log10(A / p0 + 1e-12)
    
    return df['freq'].values, amplitude_db, A, K

def save_formatted_file(df, output_path):
    """
    Save DataFrame with proper formatting: first row as "freq", "real", "Imag"
    
    Parameters
    ----------
    df : pd.DataFrame
        DataFrame to save
    output_path : str
        Output file path
    """
    # Ensure columns are named correctly
    df_output = df[['freq', 'real', 'Imag']].copy()
    
    # Save with tab separator and proper header
    df_output.to_csv(
        output_path,
        sep='\t',
        index=False,
        header=True,
        float_format='%.6E'  # Use scientific notation for output
    )
    print(f"  Saved formatted file to: {os.path.basename(output_path)}")

# ========== MAIN PROCESSING ==========

print("=" * 80)
print("Processing Clio Measurement Files")
print("=" * 80)

# Step 1: Read messreferenz (target measurement)
print(f"\n1. Reading messreferenz file (target measurement)")
messreferenz_path = os.path.join(input_dir, messreferenz_file)
df_messreferenz = read_clio_frequency_response(messreferenz_path)

# Step 2: Read transfer messbogen (SN 505 measurement)
# Note: SN 505 refers to batch serial 505. Unique SN format: Z-2105-003_PO-Number_505 (for driver 003)
print(f"\n2. Reading transfer messbogen file (SN 505 measurement)")
transfer_path = os.path.join(input_dir, transfer_file)
df_transfer = read_clio_frequency_response(transfer_path)

# Step 3: Save formatted files
print(f"\n3. Saving formatted files")
save_formatted_file(
    df_messreferenz,
    os.path.join(output_dir, "messreferenz_formatted.txt")
)
save_formatted_file(
    df_transfer,
    os.path.join(output_dir, "transfer_messbogen_formatted.txt")
)

# Step 4: Calculate frequency response from real and imag
print(f"\n4. Calculating frequency response from real and imag parts")

# Messreferenz frequency response
freqs_messreferenz, amp_messreferenz, pressure_messreferenz, complex_messreferenz = \
    calculate_frequency_response_from_real_imag(df_messreferenz, p0)

# Transfer messbogen frequency response
freqs_transfer, amp_transfer, pressure_transfer, complex_transfer = \
    calculate_frequency_response_from_real_imag(df_transfer, p0)

print(f"  Messreferenz: {len(freqs_messreferenz)} points, SPL range: {amp_messreferenz.min():.1f} - {amp_messreferenz.max():.1f} dB")
print(f"  Transfer: {len(freqs_transfer)} points, SPL range: {amp_transfer.min():.1f} - {amp_transfer.max():.1f} dB")

# Step 5: Calculate transfer function
print(f"\n5. Calculating transfer function")
# Import the transfer function calculation function
import sys
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import automatisierte_filter_onefile_V4 as auto_filter

# Interpolate to common frequency grid
from scipy.interpolate import interp1d

# Find common frequency range
freq_min = max(freqs_messreferenz.min(), freqs_transfer.min())
freq_max = min(freqs_messreferenz.max(), freqs_transfer.max())

# Create common frequency grid (use higher resolution)
num_points = max(len(freqs_messreferenz), len(freqs_transfer))
common_freqs = np.logspace(np.log10(freq_min), np.log10(freq_max), num_points)

# Interpolate both to common grid
interp_messreferenz = interp1d(
    freqs_messreferenz, pressure_messreferenz,
    kind='linear', bounds_error=False, fill_value=np.nan
)
interp_transfer = interp1d(
    freqs_transfer, pressure_transfer,
    kind='linear', bounds_error=False, fill_value=np.nan
)

pressure_messreferenz_interp = interp_messreferenz(common_freqs)
pressure_transfer_interp = interp_transfer(common_freqs)

# Remove NaN values
valid_mask = ~(np.isnan(pressure_messreferenz_interp) | np.isnan(pressure_transfer_interp))
transfer_freqs = common_freqs[valid_mask]
pressure_messreferenz_clean = pressure_messreferenz_interp[valid_mask]
pressure_transfer_clean = pressure_transfer_interp[valid_mask]

# Calculate transfer function (messreferenz / transfer_messbogen)
transfer_function = auto_filter.calculateTransferFunction(
    pressure_messreferenz_clean,  # output (target)
    pressure_transfer_clean  # input (messbox)
)

# Remove NaN values
valid_tf_mask = ~np.isnan(transfer_function)
transfer_freqs_final = transfer_freqs[valid_tf_mask]
transfer_function_final = transfer_function[valid_tf_mask]

print(f"  Transfer function calculated: {len(transfer_freqs_final)} points")
print(f"  Frequency range: {transfer_freqs_final.min():.1f} - {transfer_freqs_final.max():.1f} Hz")
print(f"  Transfer function range: {transfer_function_final.min():.4f} - {transfer_function_final.max():.4f}")

# Step 6: Save results
print(f"\n6. Saving results")
np.savez(
    os.path.join(output_dir, "transfer_function_clio.npz"),
    frequencies=transfer_freqs_final,
    transfer_function=transfer_function_final,
    messreferenz_freqs=freqs_messreferenz,
    messreferenz_pressure=pressure_messreferenz,
    messreferenz_amplitude_db=amp_messreferenz,
    transfer_freqs=freqs_transfer,
    transfer_pressure=pressure_transfer,
    transfer_amplitude_db=amp_transfer
)
print(f"  Saved transfer function to: transfer_function_clio.npz")

# Step 7: Plot results
print(f"\n7. Generating plots")
fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Plot 1: Frequency responses
ax1 = axes[0, 0]
ax1.semilogx(freqs_messreferenz, amp_messreferenz, label='Messreferenz (Target)', linewidth=2)
ax1.semilogx(freqs_transfer, amp_transfer, label='Transfer Messbogen (SN 505)', linewidth=2)
ax1.set_xlabel('Frequency [Hz]')
ax1.set_ylabel('SPL [dB]')
ax1.set_title('Frequency Response Comparison')
ax1.legend()
ax1.grid(True, which='both', linestyle=':', alpha=0.5)
ax1.set_xlim([freq_min, freq_max])

# Plot 2: Transfer function (linear)
ax2 = axes[0, 1]
ax2.semilogx(transfer_freqs_final, transfer_function_final, linewidth=2, color='green')
ax2.set_xlabel('Frequency [Hz]')
ax2.set_ylabel('Transfer Function (linear)')
ax2.set_title('Transfer Function (Linear)')
ax2.grid(True, which='both', linestyle=':', alpha=0.5)
ax2.set_xlim([freq_min, freq_max])

# Plot 3: Transfer function (dB)
ax3 = axes[1, 0]
transfer_db = 20 * np.log10(transfer_function_final + 1e-12)
ax3.semilogx(transfer_freqs_final, transfer_db, linewidth=2, color='purple')
ax3.axhline(y=0, color='black', linestyle='--', linewidth=1, alpha=0.5)
ax3.set_xlabel('Frequency [Hz]')
ax3.set_ylabel('Transfer Function [dB]')
ax3.set_title('Transfer Function (dB)')
ax3.grid(True, which='both', linestyle=':', alpha=0.5)
ax3.set_xlim([freq_min, freq_max])

# Plot 4: Simulated response
ax4 = axes[1, 1]
simulated_pressure = pressure_transfer_clean * transfer_function_final
simulated_spl = 20 * np.log10(simulated_pressure / p0 + 1e-12)
target_spl_clean = 20 * np.log10(pressure_messreferenz_clean / p0 + 1e-12)
ax4.semilogx(transfer_freqs_final, simulated_spl, 
            label='Simulated (Transfer × TF)', linewidth=2, color='orange')
ax4.semilogx(transfer_freqs_final, target_spl_clean,
            label='Target (Messreferenz)', linewidth=2, color='blue', linestyle='--')
ax4.set_xlabel('Frequency [Hz]')
ax4.set_ylabel('SPL [dB]')
ax4.set_title('Simulated vs Target Response')
ax4.legend()
ax4.grid(True, which='both', linestyle=':', alpha=0.5)
ax4.set_xlim([freq_min, freq_max])

plt.suptitle('Clio Measurement Analysis: Messreferenz vs Transfer Messbogen (SN 505)', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plot_file = os.path.join(output_dir, "clio_analysis_plots.png")
plt.savefig(plot_file, dpi=150, bbox_inches='tight')
print(f"  Saved plot to: {os.path.basename(plot_file)}")
plt.show(block=False)

print(f"\n{'='*80}")
print("✅ Processing complete!")
print(f"{'='*80}")
print(f"\nOutput files saved to: {output_dir}")
print(f"  - messreferenz_formatted.txt")
print(f"  - transfer_messbogen_formatted.txt")
print(f"  - transfer_function_clio.npz")
print(f"  - clio_analysis_plots.png")

