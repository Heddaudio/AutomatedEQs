# -*- coding: utf-8 -*-
"""
Mid-Range Driver Optimization Script
Optimizes 3 parametric EQs to linearize mid-range frequency response to target.
Uses sparse frequency response data from supplier (Klippel TXT files).
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os

import optimizer_shared as opt_shared
import driver_configs as drv_cfg
import transfer_functions as tf


def optimize_mid_measurements(
    measurement_directory,
    target_amplitude_db=None,
    num_measurements=None,
    output_dir=None,
    transfer_function_path=None,
    database_path=None,
    driver_type='001'
):
    """
    Main function to optimize mid-range measurements.
    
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
        driver_type (str): Driver type code (default: '001' for mid-range)
    
    Returns:
        dict: Results containing optimized filters and responses
    """
    print("=" * 80)
    print("Mid-Range Driver Optimization")
    print("=" * 80)
    
    # Get driver configuration
    config = drv_cfg.get_driver_config('mid')
    print(f"\nDriver: {config['name']}")
    print(f"Frequency Range: {config['frequency_range'][0]}-{config['frequency_range'][1]} Hz")
    print(f"Uses Impulse Response: {config['uses_impulse_response']}")
    
    # Read frequency response files
    print(f"\n{'='*80}")
    print("Reading Frequency Response Files")
    print(f"{'='*80}")
    
    sample_numbers = None
    # Check if measurement_directory is an Excel file or a directory
    if os.path.isfile(measurement_directory) and measurement_directory.lower().endswith(('.xls', '.xlsx')):
        # Read from Excel file
        print(f"Reading from Excel file: {measurement_directory}")
        if num_measurements is None:
            freqs_list, amplitude_list, sample_numbers = opt_shared.read_supplier_excel_spl_multiple_samples(
                measurement_directory, sample_numbers=None
            )
            filenames = [f"Sample_{sn}" for sn in sample_numbers]
        else:
            all_freqs, all_amps, all_samples = opt_shared.read_supplier_excel_spl_multiple_samples(
                measurement_directory, sample_numbers=None
            )
            freqs_list = all_freqs[:num_measurements]
            amplitude_list = all_amps[:num_measurements]
            sample_numbers = all_samples[:num_measurements]
            filenames = [f"Sample_{sn}" for sn in sample_numbers]
    else:
        # Read from directory of TXT files
        freqs_list, amplitude_list, filenames = opt_shared.read_klippel_frequency_response_directory(
            measurement_directory, num_files=num_measurements
        )
        
        # Try to extract sample numbers from filenames
        sample_numbers = []
        import re
        for filename in filenames:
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
        
        # Smooth current measurement
        smoothed_current = opt_shared.smooth_spectrum_db(amplitude_interp, target_freqs, 1/3)
        
        # First gain adjustment
        first_gain_config = config['gain_optimization_ranges'][0]
        firstGain, adjustedAmplitude, _ = opt_shared.optimizeGain_short(
            amplitude_interp, None, target_freqs,
            first_gain_config['lowerFreq'], first_gain_config['upperFreq'],
            smooth_target
        )
        print(f"  ➤ First gain adjustment: {firstGain:.2f} dB")
        
        smoothed_adjusted = opt_shared.smooth_spectrum_db(adjustedAmplitude, target_freqs, 1/3)
        
        # Filter optimization (iterations)
        optimizedResults = []
        current_amplitude = adjustedAmplitude.copy()
        
        for j, filter_config in enumerate(config['optimization_bands']):
            print(f"    🔧 Filter Iteration {j+1}: {filter_config['lowerFreq']}–{filter_config['upperFreq']} Hz")
            
            params, filteredAmp, smoothFilteredAmp = opt_shared.optimizeFilterSimple_DE_freqdomain(
                lowerFreq=filter_config['lowerFreq'],
                upperFreq=filter_config['upperFreq'],
                measured_amplitude_db=current_amplitude,
                smoothTarget=smooth_target,
                f=target_freqs,
                fs=config['fs'],
                p0=2e-5,
                Q_bounds=config['filter_bounds']['Q'],
                G_bounds=config['filter_bounds']['G'],
                maxiter=300
            )
            
            Q, fc, G = params
            print(f"      ➤ Params: Q={Q:.3f}, fc={fc:.1f} Hz, G={G:.2f} dB")
            
            optimizedResults.append({
                'params': params,
                'smoothed': smoothFilteredAmp.copy(),
                'filtered': filteredAmp.copy()
            })
            
            current_amplitude = filteredAmp.copy()
        
        # Final gain adjustment
        final_gain_config = config['gain_optimization_ranges'][1]
        finalGain, finalResult, _ = opt_shared.optimizeGain_short(
            optimizedResults[-1]['smoothed'], None, target_freqs,
            final_gain_config['lowerFreq'], final_gain_config['upperFreq'],
            smooth_target
        )
        print(f"  ➤ Final gain adjustment: {finalGain:.2f} dB")
        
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
        
        # Convert filter params to dict format
        filters = []
        for params in [r['params'] for r in optimizedResults]:
            Q, fc, G = params
            filters.append({'Q': Q, 'fc': fc, 'G': G})
        
        # Store results
        all_results.append({
            'filename': filename,
            'sample_number': sample_number,
            'originalAmplitude': smoothed_current.copy(),
            'afterFirstGain': smoothed_adjusted.copy(),
            'afterFinalGain': finalResult.copy(),
            'iterations': optimizedResults.copy(),
            'filters': filters,
            'gains': [firstGain, finalGain],
            'frequencies': target_freqs.copy()
        })
        
        # Save to database if database_path is provided
        # Note: Driver 001 (mid-range) saves only final gain (like woofers), not filters
        if database_path is not None and sample_number is not None:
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
                
                opt_shared.save_filter_settings_to_database(
                    database_path=database_path,
                    driver_type=driver_type,
                    sample_number=unique_sn,
                    gain=finalGain,  # Only final gain (like woofers)
                    filters=None,  # No filters saved for mid-range
                    notes=f"Optimized from {filename} (mid-range, filters used but not saved)"
                )
            except Exception as e:
                print(f"⚠️  Warning: Failed to save to database: {e}")
        
        print(f"✅ Done with measurement {idx+1} | Final Gain: {finalGain:.2f} dB")
    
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
    # Plot 1: All measurements - original vs optimized
    plt.figure(figsize=(14, 8))
    
    plt.subplot(2, 1, 1)
    for i, result in enumerate(all_results):
        plt.semilogx(result['frequencies'], result['originalAmplitude'], 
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
        plt.semilogx(result['frequencies'], result['afterFinalGain'], 
                    alpha=0.7, linewidth=1.5, label=f"Optimized {i+1}")
    plt.semilogx(target_freqs, smooth_target, 'k--', linewidth=2, label='Target (smoothed)')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude (dB SPL)')
    plt.title(f'{config["name"]} - Optimized Measurements')
    plt.xlim(config['frequency_range'][0], config['frequency_range'][1])
    plt.grid(True, which='both', linestyle=':')
    plt.legend(loc='best', fontsize='small', ncol=2)
    
    plt.tight_layout()
    plt.show(block=False)
    
    # Plot 2: Detailed view of first measurement
    if len(all_results) > 0:
        result = all_results[0]
        plt.figure(figsize=(12, 8))
        
        plt.semilogx(target_freqs, smooth_target, label='Smooth Target', 
                    color='black', linewidth=1.5)
        plt.semilogx(result['frequencies'], result['originalAmplitude'], 
                    label='Original', linestyle='--', color='gray')
        plt.semilogx(result['frequencies'], result['afterFirstGain'], 
                    label='After First Gain', linestyle=':', color='blue')
        
        for i, iteration in enumerate(result['iterations']):
            plt.semilogx(result['frequencies'], iteration['smoothed'], 
                        label=f'After Filter {i+1}', linestyle='-', alpha=0.8)
        
        plt.semilogx(result['frequencies'], result['afterFinalGain'], 
                    label='After Final Gain', linestyle='-', color='red', linewidth=2)
        
        plt.title(f"All Processing Stages – {config['name']} Measurement 1")
        plt.xlabel("Frequency [Hz]")
        plt.ylabel("Amplitude [dB SPL]")
        plt.xlim(config['frequency_range'][0], config['frequency_range'][1])
        plt.grid(True, which='both', linestyle=':', linewidth=0.5)
        plt.legend(fontsize=8, loc='best')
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
    
    # Save filter coefficients as text
    filters_file = os.path.join(output_dir, f'{config["name"].lower()}_filters.txt')
    with open(filters_file, 'w') as f:
        f.write(f"{config['name']} Filter Coefficients\n")
        f.write("=" * 80 + "\n\n")
        for i, result in enumerate(all_results):
            f.write(f"Measurement {i+1}: {result['filename']}\n")
            f.write("-" * 80 + "\n")
            for j, (Q, fc, G) in enumerate(result['filters']):
                f.write(f"  Filter {j+1}: Q={Q:.3f}, fc={fc:.1f} Hz, G={G:.2f} dB\n")
            f.write(f"  Gains: First={result['gains'][0]:.2f} dB, Final={result['gains'][1]:.2f} dB\n\n")
    print(f"✅ Saved filter coefficients to {filters_file}")


# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    # Configuration
    # TODO: Update this path to your mid-range measurement directory
    mid_directory = r"PATH_TO_MID_RANGE_MEASUREMENTS"
    
    # Optional: specify target function (None = flat 70 dB SPL)
    target_amplitude = None
    
    # Optional: limit number of measurements
    num_measurements = None  # None = all files
    
    # Optional: output directory for results
    output_directory = None  # Set to path if you want to save results
    
    # Run optimization
    results = optimize_mid_measurements(
        measurement_directory=mid_directory,
        target_amplitude_db=target_amplitude,
        num_measurements=num_measurements,
        output_dir=output_directory
    )
    
    # Keep plots open
    plt.show()




