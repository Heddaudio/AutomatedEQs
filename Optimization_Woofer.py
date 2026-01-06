# -*- coding: utf-8 -*-
"""
Woofer Driver Optimization Script
Optimizes gain only (no EQ filters) to adjust woofer frequency response to target.
Uses sparse frequency response data from supplier (Klippel TXT files).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os

import optimizer_shared as opt_shared
import driver_configs as drv_cfg
import transfer_functions as tf


def optimize_woofer_measurements(
    measurement_directory,
    target_amplitude_db=None,
    num_measurements=None,
    output_dir=None,
    transfer_function_path=None,
    database_path=None,
    driver_type=None
):
    """
    Main function to optimize woofer measurements.
    
    Parameters:
        measurement_directory (str): Path to directory containing Klippel TXT files or Excel file
        target_amplitude_db (np.ndarray, optional): Target frequency response in dB.
            If None, uses flat target at 70 dB SPL
        num_measurements (int, optional): Number of measurements to process (None = all)
        output_dir (str, optional): Directory to save results
        transfer_function_path (str, optional): Path to transfer function file.
            If None, supplier measurements are used directly (no transfer function applied)
        database_path (str, optional): Path to Excel database file to save results.
            If None, results are not saved to database
        driver_type (str, optional): Driver type code ('002', '003', or '004').
            If None, will try to determine from Excel file path
    
    Returns:
        dict: Results containing optimized gain adjustments
    """
    # #region agent log
    import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'START','location':'Optimization_Woofer.py:46','message':'optimize_woofer_measurements entry','data':{'database_path':str(database_path) if database_path else None,'driver_type':str(driver_type) if driver_type else None},'timestamp':int(__import__('time').time()*1000)})+'\n')
    # #endregion
    print("=" * 80)
    print("Woofer Driver Optimization")
    print("=" * 80)
    
    # Get driver configuration
    config = drv_cfg.get_driver_config('woofer')
    print(f"\nDriver: {config['name']}")
    print(f"Frequency Range: {config['frequency_range'][0]}-{config['frequency_range'][1]} Hz")
    print(f"Uses Impulse Response: {config['uses_impulse_response']}")
    
    # Read frequency response files
    print(f"\n{'='*80}")
    print("Reading Frequency Response Files")
    print(f"{'='*80}")
    
    # Check if measurement_directory is an Excel file or a directory
    sample_numbers = None
    if os.path.isfile(measurement_directory) and measurement_directory.lower().endswith(('.xls', '.xlsx')):
        # Read from Excel file
        print(f"Reading from Excel file: {measurement_directory}")
        
        # Try to determine driver type from file path if not provided
        if driver_type is None:
            filename = os.path.basename(measurement_directory)
            if 'Z-2105-001' in filename or '001' in filename:
                driver_type = '001'
            elif 'Z-2105-002' in filename or '002' in filename:
                driver_type = '002'
            elif 'Z-2105-003' in filename or '003' in filename:
                driver_type = '003'
            elif 'Z-2105-004' in filename or '004' in filename:
                driver_type = '004'
            else:
                print("⚠️  Warning: Could not determine driver type from file path.")
                print("   Please specify driver_type parameter (002, 003, or 004 for woofer)")
        
        if num_measurements is None:
            # Read all samples
            freqs_list, amplitude_list, sample_numbers = opt_shared.read_supplier_excel_spl_multiple_samples(
                measurement_directory, sample_numbers=None
            )
            filenames = [f"Sample_{sn}" for sn in sample_numbers]
        else:
            # For Excel, num_measurements could be a list of sample numbers or a count
            # For now, treat it as "read first N samples found"
            all_freqs, all_amps, all_samples = opt_shared.read_supplier_excel_spl_multiple_samples(
                measurement_directory, sample_numbers=None
            )
            # Limit to num_measurements
            freqs_list = all_freqs[:num_measurements]
            amplitude_list = all_amps[:num_measurements]
            sample_numbers = all_samples[:num_measurements]
            filenames = [f"Sample_{sn}" for sn in sample_numbers]
    else:
        # Read from directory of TXT files
        if num_measurements is None:
            num_measurements = 10  # Default like V0.1
        
        freqs_list, amplitude_list, filenames = opt_shared.read_klippel_frequency_response_directory(
            measurement_directory, num_files=num_measurements
        )
        
        # Try to extract sample numbers from filenames (e.g., "Sample356.txt" -> 356)
        sample_numbers = []
        for filename in filenames:
            # Try to find numbers in filename
            import re
            numbers = re.findall(r'\d+', filename)
            if numbers:
                sample_numbers.append(int(numbers[0]))
            else:
                sample_numbers.append(None)
    
    print(f"\n✅ Successfully read {len(freqs_list)} measurement(s)\n")
    
    # Find common frequency range
    all_freqs_min = max([freqs.min() for freqs in freqs_list])
    all_freqs_max = min([freqs.max() for freqs in freqs_list])
    
    print(f"Common frequency range: {all_freqs_min:.2f} Hz - {all_freqs_max:.2f} Hz")
    
    # Create high-resolution frequency grid
    freq_min = max(all_freqs_min, config['frequency_range'][0])
    freq_max = min(all_freqs_max, config['frequency_range'][1])
    
    target_freqs = drv_cfg.create_high_res_frequency_grid(
        freq_min, freq_max, config['target_frequency_resolution']
    )
    
    print(f"High-resolution frequency grid: {len(target_freqs)} points")
    print(f"  Range: {target_freqs.min():.2f} - {target_freqs.max():.2f} Hz")
    
    # Interpolate all measurements to high-resolution grid
    print(f"\n{'='*80}")
    print("Interpolating to High-Resolution Grid")
    print(f"{'='*80}")
    
    amplitude_interp_list = opt_shared.interpolate_to_high_resolution(
        freqs_list, amplitude_list, target_freqs
    )
    
    # Apply transfer function if provided
    if transfer_function_path is not None:
        print(f"\n{'='*80}")
        print("Applying Transfer Function")
        print(f"{'='*80}")
        
        try:
            tf_freqs, tf_function, _ = tf.load_transfer_function(transfer_function_path)
            
            # Interpolate transfer function to target frequency grid
            tf_interp = tf.interpolate_transfer_function(tf_freqs, tf_function, target_freqs)
            
            # Apply transfer function to each measurement
            p0 = 2e-5
            for i, amplitude_interp in enumerate(amplitude_interp_list):
                # Convert to linear pressure
                supplier_pressure = p0 * 10 ** (amplitude_interp / 20)
                
                # Apply transfer function
                in_house_pressure = supplier_pressure * tf_interp
                
                # Convert back to dB SPL
                amplitude_interp_list[i] = 20 * np.log10(in_house_pressure / p0 + 1e-12)
            
            print(f"✅ Applied transfer function to {len(amplitude_interp_list)} measurement(s)")
            
        except FileNotFoundError:
            print(f"⚠️  Warning: Transfer function file not found: {transfer_function_path}")
            print(f"   Continuing without transfer function (using supplier measurements directly)")
        except Exception as e:
            print(f"⚠️  Warning: Error applying transfer function: {e}")
            print(f"   Continuing without transfer function (using supplier measurements directly)")
    else:
        print(f"\n⚠️  No transfer function provided - using supplier measurements directly")
        print(f"   To apply transfer function, provide transfer_function_path parameter")
    
    # Create or use provided target
    if target_amplitude_db is None:
        # Flat target at 70 dB SPL
        target_amplitude_db = np.full_like(target_freqs, 70.0)
        print("\n⚠️  Using default flat target (70 dB SPL)")
        print("   Provide target_amplitude_db parameter to use custom target")
    else:
        # Interpolate target to high-res grid if needed
        if len(target_amplitude_db) != len(target_freqs):
            target_freqs_orig = np.linspace(target_freqs.min(), target_freqs.max(), len(target_amplitude_db))
            interp_target = interp1d(
                target_freqs_orig, target_amplitude_db, kind='linear',
                bounds_error=False, fill_value='extrapolate'
            )
            target_amplitude_db = interp_target(target_freqs)
    
    # Smooth target
    smooth_target = opt_shared.smooth_spectrum_db(target_amplitude_db, target_freqs, 1/3)
    
    # Process each measurement
    print(f"\n{'='*80}")
    print("Optimizing Measurements")
    print(f"{'='*80}")
    
    all_results = []
    
    for idx, (amplitude_interp, filename) in enumerate(zip(amplitude_interp_list, filenames)):
        print(f"\n{'─'*80}")
        print(f"Processing Measurement {idx+1}/{len(amplitude_interp_list)}: {filename}")
        print(f"{'─'*80}")
        
        # Skip if all NaN
        if np.all(np.isnan(amplitude_interp)):
            print(f"⚠️  Skipping measurement {idx+1}: All NaN values")
            continue
        
        # Gain optimization only (no filters)
        # Use the full frequency range for gain optimization
        lowerFreq = config['frequency_range'][0]
        upperFreq = config['frequency_range'][1]
        
        optimizedGain, adjustedAmplitude, _ = opt_shared.optimizeGain_short(
            amplitude_interp, None, target_freqs,
            lowerFreq, upperFreq,
            smooth_target
        )
        # #region agent log
        import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'A','location':'Optimization_Woofer.py:229','message':'After optimizeGain_short return','data':{'optimizedGain':float(optimizedGain),'amplitude_interp_mean':float(np.nanmean(amplitude_interp)),'target_mean':float(np.nanmean(smooth_target))},'timestamp':int(__import__('time').time()*1000)})+'\n')
        # #endregion
        print(f"  ➤ Optimized Gain: {optimizedGain:.2f} dB")
        print(f"  ➤ Frequency Range: {lowerFreq} - {upperFreq} Hz")
        
        # Extract sample number
        sample_number = None
        if sample_numbers is not None and idx < len(sample_numbers):
            sample_number = sample_numbers[idx]
        else:
            # Try to extract from filename
            import re
            numbers = re.findall(r'\d+', filename)
            if numbers:
                sample_number = int(numbers[0])
        
        # Store results
        all_results.append({
            'filename': filename,
            'sample_number': sample_number,
            'original_amplitude': amplitude_interp.copy(),
            'optimized_gain': optimizedGain,
            'adjusted_amplitude': adjustedAmplitude.copy(),
            'frequencies': target_freqs.copy()
        })
        
        # Save to database if database_path is provided
        if database_path is not None and sample_number is not None and driver_type is not None:
            try:
                # Convert numeric SN to unique format if not already in unique format
                if isinstance(sample_number, (int, float)) or (isinstance(sample_number, str) and sample_number.isdigit()):
                    # Numeric SN - convert to unique format
                    unique_sn = opt_shared.build_unique_sn(driver_type, str(int(float(sample_number))))
                elif isinstance(sample_number, str) and "_" in sample_number:
                    # Already in unique format
                    unique_sn = sample_number
                else:
                    # Fallback: try to convert
                    unique_sn = opt_shared.build_unique_sn(driver_type, str(sample_number))
                
                # #region agent log
                import json; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'C','location':'Optimization_Woofer.py:267','message':'Before save_filter_settings_to_database call','data':{'optimizedGain':float(optimizedGain),'unique_sn':str(unique_sn),'driver_type':str(driver_type)},'timestamp':int(__import__('time').time()*1000)})+'\n')
                # #endregion
                opt_shared.save_filter_settings_to_database(
                    database_path=database_path,
                    driver_type=driver_type,
                    sample_number=unique_sn,
                    gain=optimizedGain,
                    notes=f"Optimized from {filename}"
                )
            except Exception as e:
                print(f"⚠️  Warning: Failed to save to database: {e}")
        
        print(f"✅ Done with measurement {idx+1} | Gain: {optimizedGain:.2f} dB")
    
    # Plot results
    print(f"\n{'='*80}")
    print("Generating Plots")
    print(f"{'='*80}")
    
    plot_results(all_results, smooth_target, target_freqs, config)
    
    # Save results if output directory specified
    if output_dir is not None:
        save_results(all_results, output_dir, config)
    
    print(f"\n{'='*80}")
    print("Optimization Complete!")
    print(f"{'='*80}")
    
    return {
        'results': all_results,
        'target': smooth_target,
        'frequencies': target_freqs,
        'config': config
    }


def plot_results(all_results, smooth_target, target_freqs, config):
    """Plot optimization results."""
    # Plot 1: All measurements - original vs gain-adjusted
    plt.figure(figsize=(14, 8))
    
    plt.subplot(2, 1, 1)
    for i, result in enumerate(all_results):
        plt.semilogx(result['frequencies'], result['original_amplitude'], 
                    alpha=0.5, linewidth=1, label=f"Original {i+1}")
    plt.semilogx(target_freqs, smooth_target, 'k--', linewidth=2, label='Target (smoothed)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude (dB SPL)')
    plt.title(f'{config["name"]} - Original Measurements')
    plt.xlim(config['frequency_range'][0], config['frequency_range'][1])
    plt.grid(True, which='both', linestyle=':')
    plt.legend(loc='best', fontsize='small', ncol=2)
    
    plt.subplot(2, 1, 2)
    for i, result in enumerate(all_results):
        plt.semilogx(result['frequencies'], result['adjusted_amplitude'], 
                    alpha=0.7, linewidth=1.5, 
                    label=f"Adjusted {i+1} (G={result['optimized_gain']:.2f}dB)")
    plt.semilogx(target_freqs, smooth_target, 'k--', linewidth=2, label='Target (smoothed)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude (dB SPL)')
    plt.title(f'{config["name"]} - Gain-Adjusted Measurements')
    plt.xlim(config['frequency_range'][0], config['frequency_range'][1])
    plt.grid(True, which='both', linestyle=':')
    plt.legend(loc='best', fontsize='small', ncol=2)
    
    plt.tight_layout()
    plt.show(block=False)


def save_results(all_results, output_dir, config):
    """Save optimization results to files."""
    import pickle
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save all results as pickle
    results_file = os.path.join(output_dir, f'{config["name"].lower()}_optimization_results.pkl')
    with open(results_file, 'wb') as f:
        pickle.dump(all_results, f)
    print(f"✅ Saved results to {results_file}")
    
    # Save gain values as text
    gains_file = os.path.join(output_dir, f'{config["name"].lower()}_gains.txt')
    with open(gains_file, 'w') as f:
        f.write(f"{config['name']} Gain Optimization Results\n")
        f.write("=" * 80 + "\n\n")
        for i, result in enumerate(all_results):
            f.write(f"Measurement {i+1}: {result['filename']}\n")
            f.write("-" * 80 + "\n")
            f.write(f"  Optimized Gain: {result['optimized_gain']:.2f} dB\n")
            f.write(f"  Frequency Range: {config['frequency_range'][0]}-{config['frequency_range'][1]} Hz\n\n")
    print(f"✅ Saved gain values to {gains_file}")


# ========== PATH CONFIGURATION ==========
# Configuration: Set to True when working on travel laptop
USE_TRAVEL_LAPTOP_PATHS = True  # Change to True for travel laptop

# Default paths (network)
DEFAULT_WOOFER_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Klippel Extract Folder\Z-VOX Woofer Klippel Data\ZVox Klippel TxtDateien"

# Travel laptop paths
TRAVEL_WOOFER_DIR = r"C:\Users\dmitr\Documents\Projects\ZVox Klippel TxtDateien"

# Select paths based on configuration
WOOFER_DIRECTORY = TRAVEL_WOOFER_DIR if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_WOOFER_DIR

# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    # Configuration
    woofer_directory = WOOFER_DIRECTORY
    
    # Optional: specify target function (None = flat 70 dB SPL)
    target_amplitude = None
    
    # Optional: limit number of measurements
    num_measurements = 10
    
    # Optional: output directory for results
    output_directory = None  # Set to path if you want to save results
    
    # Database path (for saving results)
    # #region agent log
    import json, os, glob; db_dir = r"F:\CursorData\Data" if True else r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"; db_pattern = os.path.join(db_dir, "supplier_samples_database_*.xlsx"); db_files = glob.glob(db_pattern); db_path = max(db_files, key=os.path.getmtime) if db_files else None; open(r'c:\Users\dmitr\Documents\Projects\.cursor\debug.log', 'a').write(json.dumps({'sessionId':'debug-session','runId':'run1','hypothesisId':'START','location':'Optimization_Woofer.py:394','message':'Script start','data':{'database_path':str(db_path) if db_path else None},'timestamp':int(__import__('time').time()*1000)})+'\n')
    # #endregion
    database_path = db_path  # Use latest database file
    
    # Run optimization
    results = optimize_woofer_measurements(
        measurement_directory=woofer_directory,
        target_amplitude_db=target_amplitude,
        num_measurements=num_measurements,
        output_dir=output_directory,
        database_path=database_path,
        driver_type='002'  # Default to driver 002 for woofer
    )
    
    # Keep plots open
    plt.show()




