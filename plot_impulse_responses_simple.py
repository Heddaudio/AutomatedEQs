# -*- coding: utf-8 -*-
"""
Stripped-down script to plot two impulse responses and show their sampling frequencies.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import automatisierte_filter_onefile_V4 as auto_filter
from automatisierte_filter_onefile_V4 import calculateTransferFunction, align_signals_by_peak

# File paths
base_path = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\Data\ImpulseResponses"
clio_dir = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\TestMessplatzCarlos\Clio Messungen\16_12_25"

messbox_file = "data_Results_ImpulseResponse_Messbox.txt"
messplatz_file = "Impulse Tweeter Transfer Ref only 128k RunTest STD Einstellungen 100mV.txt"

messbox_path = os.path.join(base_path, messbox_file)
messplatz_path = os.path.join(clio_dir, messplatz_file)

print("=" * 80)
print("Reading Impulse Responses")
print("=" * 80)

# Read messbox impulse response (tab-separated format)
print(f"\nReading messbox IR: {messbox_file}")
time_messbox, impulse_messbox_df = auto_filter.read_impulse_response_txt_with_time(messbox_path)
time_values_messbox = time_messbox[0, 1:].astype(float)
impulse_values_messbox = impulse_messbox_df.iloc[0, 1:].values.astype(float)

# Ensure time and impulse arrays have the same length
min_len_messbox = min(len(time_values_messbox), len(impulse_values_messbox))
time_values_messbox = time_values_messbox[:min_len_messbox]
impulse_values_messbox = impulse_values_messbox[:min_len_messbox]

# Convert messbox time from milliseconds to seconds
time_values_messbox_sec = time_values_messbox / 1000.0

print(f"   Points: {len(impulse_values_messbox)}")
print(f"   Time range (ms): {time_values_messbox.min():.6f} - {time_values_messbox.max():.6f} ms")
print(f"   Time range (s): {time_values_messbox_sec.min():.6f} - {time_values_messbox_sec.max():.6f} s")
print(f"   Impulse range: {impulse_values_messbox.min():.2f} - {impulse_values_messbox.max():.2f}")

# Calculate sampling rate for messbox
if len(time_values_messbox_sec) > 1:
    fs_messbox = (len(time_values_messbox_sec) - 1) / (time_values_messbox_sec[-1] - time_values_messbox_sec[0])
else:
    fs_messbox = None

print(f"   Sampling frequency: {fs_messbox:.1f} Hz" if fs_messbox else "   Sampling frequency: Cannot calculate")

# Read Messplatz impulse response (Clio format)
print(f"\nReading Messplatz IR: {messplatz_file}")
try:
    # Try Clio format first (Time[s], Real[Pa], Imag[Pa])
    data = pd.read_csv(
        messplatz_path,
        sep='\s+',
        skiprows=1,
        names=["Time[s]", "Real[Pa]", "Imag[Pa]"]
    )
    time_values_messplatz = data["Time[s]"].values
    K = data["Real[Pa]"].values
    impulse_values_messplatz = K
    print(f"   ✅ Read as Clio format")
except Exception as e:
    # Fall back to tab-separated format
    print(f"   ⚠️  Clio format failed, trying tab-separated: {e}")
    time_messplatz, impulse_messplatz_df = auto_filter.read_impulse_response_txt_with_time(messplatz_path)
    time_values_messplatz = time_messplatz[0, 1:].astype(float)
    impulse_values_messplatz = impulse_messplatz_df.iloc[0, 1:].values.astype(float)

print(f"   Points: {len(impulse_values_messplatz)}")
print(f"   Time range: {time_values_messplatz.min():.6f} - {time_values_messplatz.max():.6f} s")
print(f"   Impulse range: {impulse_values_messplatz.min():.6f} - {impulse_values_messplatz.max():.6f} Pa")

# Calculate sampling rate for Messplatz
if len(time_values_messplatz) > 1:
    fs_messplatz = (len(time_values_messplatz) - 1) / (time_values_messplatz[-1] - time_values_messplatz[0])
else:
    fs_messplatz = None

print(f"   Sampling frequency: {fs_messplatz:.1f} Hz" if fs_messplatz else "   Sampling frequency: Cannot calculate")

# Calculate Transfer Function
print("\n" + "=" * 80)
print("Calculating Transfer Function")
print("=" * 80)

# Align signals by peak before FFT
print("\nAligning signals by peak...")
impulse_values_messbox_aligned, impulse_values_messplatz_aligned = align_signals_by_peak(
    impulse_values_messbox, impulse_values_messplatz
)
print(f"   ✅ Signals aligned")

# Compute FFT and extract magnitude spectra for Messbox
print("\nComputing FFT for Messbox...")
N_messbox = len(impulse_values_messbox_aligned)
n_fft_messbox = 2**int(np.ceil(np.log2(N_messbox)))
fft_messbox = np.fft.rfft(impulse_values_messbox_aligned, n=n_fft_messbox) / N_messbox
real_messbox = np.abs(fft_messbox)
freqs_messbox = np.fft.rfftfreq(n_fft_messbox, 1/fs_messbox)
print(f"   Points: {N_messbox}, FFT size: {n_fft_messbox}, Frequency bins: {len(freqs_messbox)}")

# Compute FFT and extract magnitude spectra for Messplatz
print("\nComputing FFT for Messplatz...")
N_messplatz = len(impulse_values_messplatz_aligned)
n_fft_messplatz = 2**int(np.ceil(np.log2(N_messplatz)))
fft_messplatz = np.fft.rfft(impulse_values_messplatz_aligned, n=n_fft_messplatz) / N_messplatz
real_messplatz = np.abs(fft_messplatz)
freqs_messplatz = np.fft.rfftfreq(n_fft_messplatz, 1/fs_messplatz)
print(f"   Points: {N_messplatz}, FFT size: {n_fft_messplatz}, Frequency bins: {len(freqs_messplatz)}")

# Adjust Messplatz amplitude to read 86 dB at 3 kHz
print("\nAdjusting Messplatz amplitude to 86 dB at 3 kHz...")
p0 = 2e-5  # Reference pressure in Pa
mag_messplatz_db_temp = 20 * np.log10(real_messplatz / p0 + 1e-20)
# Find closest frequency to 3 kHz
target_freq = 3000  # 3 kHz
idx_3khz = np.argmin(np.abs(freqs_messplatz - target_freq))
current_value_3khz = mag_messplatz_db_temp[idx_3khz]
offset_db = 86.0 - current_value_3khz
gain_factor = 10 ** (offset_db / 20)
real_messplatz = real_messplatz * gain_factor
print(f"   Value at {freqs_messplatz[idx_3khz]:.1f} Hz: {current_value_3khz:.2f} dB")
print(f"   Applying offset: {offset_db:.2f} dB (gain factor: {gain_factor:.6f})")
print(f"   ✅ Adjusted to 86 dB at 3 kHz")

# Interpolate to common frequency axis
print("\nInterpolating to common frequency axis...")
# Create common frequency axis up to minimum Nyquist frequency
max_freq = min(24000, fs_messbox/2, fs_messplatz/2)
freqs_common = np.linspace(20, max_freq, int(max_freq/10))  # 10 Hz resolution

# Filter valid frequencies for interpolation
valid_messbox = freqs_messbox <= max_freq
valid_messplatz = freqs_messplatz <= max_freq

# Interpolate both spectra to common frequency axis
interp_messbox = interp1d(
    freqs_messbox[valid_messbox], 
    real_messbox[valid_messbox], 
    kind='linear', 
    bounds_error=False, 
    fill_value="extrapolate"
)
interp_messplatz = interp1d(
    freqs_messplatz[valid_messplatz], 
    real_messplatz[valid_messplatz], 
    kind='linear', 
    bounds_error=False, 
    fill_value="extrapolate"
)

real_messbox_interp = interp_messbox(freqs_common)
real_messplatz_interp = interp_messplatz(freqs_common)
print(f"   ✅ Interpolated to common frequency axis: {len(freqs_common)} points, 20-{max_freq:.0f} Hz")

# Calculate transfer function
print("\nCalculating transfer function...")
Transfer = calculateTransferFunction(real_messplatz_interp, real_messbox_interp)
transfer_db = 20 * np.log10(Transfer + 1e-20)
print(f"   ✅ Transfer function calculated: {len(Transfer)} points")
print(f"   Transfer function range: {np.nanmin(Transfer):.6f} - {np.nanmax(Transfer):.6f}")
print(f"   Transfer function range (dB): {np.nanmin(transfer_db):.2f} - {np.nanmax(transfer_db):.2f} dB")

# Convert magnitude spectra to dB for plotting
mag_messbox_db = 20 * np.log10(real_messbox / p0 + 1e-20)
mag_messplatz_db = 20 * np.log10(real_messplatz / p0 + 1e-20)

# Plot both impulse responses
print("\n" + "=" * 80)
print("Plotting Impulse Responses")
print("=" * 80)

fig, axes = plt.subplots(4, 1, figsize=(12, 14))

# Plot messbox IR
ax1 = axes[0]
ax1.plot(time_values_messbox_sec * 1000, impulse_values_messbox, 'b-', linewidth=1, label='Messbox IR')
ax1.set_xlabel('Time (ms)')
ax1.set_ylabel('Amplitude')
ax1.set_title(f'Messbox Impulse Response\nSampling Frequency: {fs_messbox:.1f} Hz | Points: {len(impulse_values_messbox)}')
ax1.grid(True, alpha=0.3)
ax1.legend()
ax1.set_xlim(0, min(20, time_values_messbox_sec.max() * 1000))  # Show first 20 ms

# Plot Messplatz IR
ax2 = axes[1]
ax2.plot(time_values_messplatz * 1000, impulse_values_messplatz, 'r-', linewidth=1, label='Messplatz IR')
ax2.set_xlabel('Time (ms)')
ax2.set_ylabel('Amplitude (Pa)')
ax2.set_title(f'Messplatz Impulse Response\nSampling Frequency: {fs_messplatz:.1f} Hz | Points: {len(impulse_values_messplatz)}')
ax2.grid(True, alpha=0.3)
ax2.legend()
ax2.set_xlim(0, min(20, time_values_messplatz.max() * 1000))  # Show first 20 ms

# Plot Messbox Amplitude Spectrum
ax3 = axes[2]
valid_messbox_plot = freqs_messbox <= max_freq
ax3.semilogx(freqs_messbox[valid_messbox_plot], mag_messbox_db[valid_messbox_plot], 'b-', linewidth=1.5, label='Messbox Amplitude')
ax3.set_xlabel('Frequency (Hz)')
ax3.set_ylabel('Magnitude (dB SPL)')
ax3.set_title(f'Messbox Amplitude Spectrum\nSampling Frequency: {fs_messbox:.1f} Hz')
ax3.grid(True, alpha=0.3, which='both')
ax3.legend()
ax3.set_xlim(20, max_freq)

# Plot Transfer Function
ax4 = axes[3]
ax4.semilogx(freqs_common, transfer_db, 'g-', linewidth=1.5, label='Transfer Function')
ax4.set_xlabel('Frequency (Hz)')
ax4.set_ylabel('Magnitude (dB)')
ax4.set_title('Transfer Function: Messplatz / Messbox')
ax4.grid(True, alpha=0.3, which='both')
ax4.legend()
ax4.set_xlim(20, max_freq)
ax4.axhline(0, color='k', linestyle='--', linewidth=0.5, alpha=0.5)

plt.tight_layout()

# Save main plot
output_path = os.path.join(os.path.dirname(__file__), "impulse_responses_comparison.png")
plt.savefig(output_path, dpi=150, bbox_inches='tight')
print(f"\n✅ Main plot saved to: {output_path}")

# Create separate figure for Messplatz Amplitude Spectrum
print("\nCreating separate plot for Messplatz Amplitude Spectrum...")
fig2, ax_messplatz = plt.subplots(1, 1, figsize=(12, 6))
valid_messplatz_plot = freqs_messplatz <= max_freq
ax_messplatz.semilogx(freqs_messplatz[valid_messplatz_plot], mag_messplatz_db[valid_messplatz_plot], 'r-', linewidth=2, label='Messplatz Amplitude')
ax_messplatz.set_xlabel('Frequency (Hz)', fontsize=12)
ax_messplatz.set_ylabel('Magnitude (dB SPL)', fontsize=12)
ax_messplatz.set_title(f'Messplatz Amplitude Spectrum\nSampling Frequency: {fs_messplatz:.1f} Hz | Points: {len(impulse_values_messplatz)}', fontsize=14, fontweight='bold')
ax_messplatz.grid(True, alpha=0.3, which='both')
ax_messplatz.legend(fontsize=11)
ax_messplatz.set_xlim(20, max_freq)
plt.tight_layout()

# Save separate Messplatz plot
output_path_messplatz = os.path.join(os.path.dirname(__file__), "messplatz_amplitude_spectrum.png")
plt.savefig(output_path_messplatz, dpi=150, bbox_inches='tight')
print(f"✅ Messplatz amplitude plot saved to: {output_path_messplatz}")

# Print summary
print("\n" + "=" * 80)
print("Summary")
print("=" * 80)
print(f"Messbox IR:")
print(f"  - Points: {len(impulse_values_messbox)}")
print(f"  - Sampling Frequency: {fs_messbox:.1f} Hz" if fs_messbox else "  - Sampling Frequency: Cannot calculate")
print(f"  - Time Range: {time_values_messbox_sec.min():.6f} - {time_values_messbox_sec.max():.6f} s")
print(f"  - Impulse Range: {impulse_values_messbox.min():.2f} - {impulse_values_messbox.max():.2f}")
print(f"\nMessplatz IR:")
print(f"  - Points: {len(impulse_values_messplatz)}")
print(f"  - Sampling Frequency: {fs_messplatz:.1f} Hz" if fs_messplatz else "  - Sampling Frequency: Cannot calculate")
print(f"  - Time Range: {time_values_messplatz.min():.6f} - {time_values_messplatz.max():.6f} s")
print(f"  - Impulse Range: {impulse_values_messplatz.min():.6f} - {impulse_values_messplatz.max():.6f} Pa")
print(f"\nTransfer Function:")
print(f"  - Frequency Range: 20 - {max_freq:.0f} Hz")
print(f"  - Points: {len(Transfer)}")
print(f"  - Magnitude Range: {np.nanmin(Transfer):.6f} - {np.nanmax(Transfer):.6f}")
print(f"  - Magnitude Range (dB): {np.nanmin(transfer_db):.2f} - {np.nanmax(transfer_db):.2f} dB")

# Show both figures
plt.figure(fig.number)  # Show main figure
plt.show(block=False)
plt.figure(fig2.number)  # Show Messplatz amplitude figure
plt.show()

