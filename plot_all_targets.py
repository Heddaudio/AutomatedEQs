# -*- coding: utf-8 -*-
"""
Plot all target functions for drivers 001-004 and Tweeter on a single plot.
"""

import numpy as np
import matplotlib.pyplot as plt
import driver_configs as drv_cfg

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

# Create figure with two subplots: full range and zoomed
fig = plt.figure(figsize=(16, 10))

# Full range plot
ax1 = plt.subplot(2, 1, 1)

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
ax2 = plt.subplot(2, 1, 2)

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

plt.tight_layout()
output_file = 'all_target_functions.png'
plt.savefig(output_file, dpi=150, bbox_inches='tight')
print(f"\n✅ Saved plot to: {output_file}")
plt.show(block=False)

print("\n✅ Target functions plot complete!")

