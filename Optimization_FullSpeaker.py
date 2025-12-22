# -*- coding: utf-8 -*-
"""
Full Speaker Optimization Script
Optimizes all three drivers (woofer, mid-range, tweeter) and combines results
to linearize the entire speaker frequency response.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import os

import optimizer_shared as opt_shared
import driver_configs as drv_cfg
import transfer_functions as tf
import Optimization_Woofer as opt_woofer
import Optimization_Mid as opt_mid
# Tweeter optimization uses existing script with globals_shared
import globals_shared
import automatisierte_filter_onefile_V4


def optimize_full_speaker(
    woofer_directory=None,
    mid_directory=None,
    woofer_transfer_function_path=None,
    mid_transfer_function_path=None,
    num_measurements_woofer=None,
    num_measurements_mid=None,
    target_amplitude_db=None,
    output_dir=None
):
    """
    Optimize all three drivers and combine results for full speaker linearization.
    
    Parameters
    ----------
    woofer_directory : str, optional
        Path to directory containing woofer supplier TXT files
    mid_directory : str, optional
        Path to directory containing mid-range supplier TXT files
    woofer_transfer_function_path : str, optional
        Path to woofer transfer function file
    mid_transfer_function_path : str, optional
        Path to mid-range transfer function file
    num_measurements_woofer : int, optional
        Number of woofer measurements to process
    num_measurements_mid : int, optional
        Number of mid-range measurements to process
    target_amplitude_db : np.ndarray, optional
        Target frequency response for full speaker (dB SPL)
    output_dir : str, optional
        Directory to save combined results
    
    Returns
    -------
    dict: Combined results from all three drivers
    """
    print("=" * 80)
    print("FULL SPEAKER OPTIMIZATION")
    print("Woofer + Mid-Range + Tweeter")
    print("=" * 80)
    
    all_results = {}
    
    # ========== STEP 1: Optimize Tweeter ==========
    print(f"\n{'='*80}")
    print("STEP 1: Optimizing Tweeter")
    print(f"{'='*80}")
    
    try:
        # Setup tweeter data (uses existing automatisierte_filter_onefile_V4)
        automatisierte_filter_onefile_V4.setup_shared_variables()
        
        # Get tweeter data from globals_shared
        tweeter_freqs = np.asarray(globals_shared.f_192k)
        tweeter_config = drv_cfg.get_driver_config('tweeter')
        
        # Use existing tweeter optimization results if available
        # For now, we'll note that tweeter optimization runs separately
        print("✅ Tweeter optimization uses existing pipeline (Optimization_fasterExecution_V4.py)")
        print("   Tweeter results should be loaded from saved files or run separately")
        
        all_results['tweeter'] = {
            'status': 'separate_script',
            'note': 'Run Optimization_fasterExecution_V4.py separately for tweeter'
        }
        
    except Exception as e:
        print(f"⚠️  Warning: Tweeter setup encountered issue: {e}")
        print("   Continuing with woofer and mid-range only")
        all_results['tweeter'] = {'status': 'error', 'error': str(e)}
    
    # ========== STEP 2: Optimize Woofer ==========
    print(f"\n{'='*80}")
    print("STEP 2: Optimizing Woofer")
    print(f"{'='*80}")
    
    if woofer_directory is not None:
        try:
            woofer_results = opt_woofer.optimize_woofer_measurements(
                measurement_directory=woofer_directory,
                target_amplitude_db=target_amplitude_db,
                num_measurements=num_measurements_woofer,
                output_dir=None,  # Don't save individual results yet
                transfer_function_path=woofer_transfer_function_path
            )
            all_results['woofer'] = woofer_results
            print("✅ Woofer optimization completed")
        except Exception as e:
            print(f"❌ Error optimizing woofer: {e}")
            all_results['woofer'] = {'status': 'error', 'error': str(e)}
    else:
        print("⚠️  Skipping woofer optimization (no directory provided)")
        all_results['woofer'] = {'status': 'skipped'}
    
    # ========== STEP 3: Optimize Mid-Range ==========
    print(f"\n{'='*80}")
    print("STEP 3: Optimizing Mid-Range")
    print(f"{'='*80}")
    
    if mid_directory is not None:
        try:
            mid_results = opt_mid.optimize_mid_measurements(
                measurement_directory=mid_directory,
                target_amplitude_db=target_amplitude_db,
                num_measurements=num_measurements_mid,
                output_dir=None,  # Don't save individual results yet
                transfer_function_path=mid_transfer_function_path
            )
            all_results['mid'] = mid_results
            print("✅ Mid-range optimization completed")
        except Exception as e:
            print(f"❌ Error optimizing mid-range: {e}")
            all_results['mid'] = {'status': 'error', 'error': str(e)}
    else:
        print("⚠️  Skipping mid-range optimization (no directory provided)")
        all_results['mid'] = {'status': 'skipped'}
    
    # ========== STEP 4: Combine Results ==========
    print(f"\n{'='*80}")
    print("STEP 4: Combining Results")
    print(f"{'='*80}")
    
    combined_results = combine_driver_results(all_results, target_amplitude_db)
    
    # ========== STEP 5: Plot Combined Results ==========
    print(f"\n{'='*80}")
    print("STEP 5: Generating Combined Plots")
    print(f"{'='*80}")
    
    plot_combined_results(combined_results, all_results)
    
    # ========== STEP 6: Save Results ==========
    if output_dir is not None:
        save_combined_results(combined_results, all_results, output_dir)
    
    print(f"\n{'='*80}")
    print("Full Speaker Optimization Complete!")
    print(f"{'='*80}")
    
    return {
        'individual_results': all_results,
        'combined_results': combined_results
    }


def combine_driver_results(all_results, target_amplitude_db=None):
    """
    Combine optimized results from all three drivers.
    
    Parameters
    ----------
    all_results : dict
        Results from individual driver optimizations
    target_amplitude_db : np.ndarray, optional
        Target frequency response
    
    Returns
    -------
    dict: Combined results with full speaker response
    """
    # Get frequency ranges for each driver
    woofer_config = drv_cfg.get_driver_config('woofer')
    mid_config = drv_cfg.get_driver_config('mid')
    tweeter_config = drv_cfg.get_driver_config('tweeter')
    
    # Create unified frequency grid (20 Hz to 20 kHz)
    unified_freqs = np.logspace(np.log10(20), np.log10(20000), 8192)
    
    # Initialize combined response
    combined_response = np.full_like(unified_freqs, np.nan)
    
    driver_responses = {}
    
    # Extract woofer response
    if 'woofer' in all_results and 'results' in all_results['woofer']:
        woofer_data = all_results['woofer']
        if len(woofer_data['results']) > 0:
            # Use first measurement as representative
            woofer_freqs = woofer_data['frequencies']
            woofer_response = woofer_data['results'][0]['adjusted_amplitude']
            
            # Interpolate to unified grid
            interp_woofer = interp1d(
                woofer_freqs, woofer_response,
                kind='linear', bounds_error=False, fill_value=np.nan
            )
            woofer_interp = interp_woofer(unified_freqs)
            
            # Apply to woofer frequency range
            woofer_mask = (unified_freqs >= woofer_config['frequency_range'][0]) & \
                         (unified_freqs <= woofer_config['frequency_range'][1])
            combined_response[woofer_mask] = woofer_interp[woofer_mask]
            driver_responses['woofer'] = woofer_interp
    
    # Extract mid-range response
    if 'mid' in all_results and 'results' in all_results['mid']:
        mid_data = all_results['mid']
        if len(mid_data['results']) > 0:
            # Use first measurement as representative
            mid_freqs = mid_data['frequencies']
            mid_response = mid_data['results'][0]['afterFinalGain']
            
            # Interpolate to unified grid
            interp_mid = interp1d(
                mid_freqs, mid_response,
                kind='linear', bounds_error=False, fill_value=np.nan
            )
            mid_interp = interp_mid(unified_freqs)
            
            # Apply to mid-range frequency range
            mid_mask = (unified_freqs >= mid_config['frequency_range'][0]) & \
                      (unified_freqs <= mid_config['frequency_range'][1])
            combined_response[mid_mask] = mid_interp[mid_mask]
            driver_responses['mid'] = mid_interp
    
    # Extract tweeter response (if available from globals_shared)
    try:
        if globals_shared.optimized_spl_all is not None:
            tweeter_freqs = np.asarray(globals_shared.f_192k)
            # Use first tweeter measurement
            tweeter_response = np.asarray(globals_shared.optimized_spl_all)[0]
            
            # Interpolate to unified grid
            interp_tweeter = interp1d(
                tweeter_freqs, tweeter_response,
                kind='linear', bounds_error=False, fill_value=np.nan
            )
            tweeter_interp = interp_tweeter(unified_freqs)
            
            # Apply to tweeter frequency range
            tweeter_mask = (unified_freqs >= tweeter_config['frequency_range'][0]) & \
                          (unified_freqs <= tweeter_config['frequency_range'][1])
            combined_response[tweeter_mask] = tweeter_interp[tweeter_mask]
            driver_responses['tweeter'] = tweeter_interp
    except:
        print("⚠️  Tweeter response not available from globals_shared")
    
    # Create target if not provided
    if target_amplitude_db is None:
        target_amplitude_db = np.full_like(unified_freqs, 70.0)
    
    # Interpolate target to unified grid if needed
    if len(target_amplitude_db) != len(unified_freqs):
        target_freqs_orig = np.linspace(unified_freqs.min(), unified_freqs.max(), len(target_amplitude_db))
        interp_target = interp1d(
            target_freqs_orig, target_amplitude_db,
            kind='linear', bounds_error=False, fill_value='extrapolate'
        )
        target_amplitude_db = interp_target(unified_freqs)
    
    return {
        'frequencies': unified_freqs,
        'combined_response': combined_response,
        'driver_responses': driver_responses,
        'target': target_amplitude_db
    }


def plot_combined_results(combined_results, all_results):
    """Plot combined results from all drivers."""
    unified_freqs = combined_results['frequencies']
    combined_response = combined_results['combined_response']
    target = combined_results['target']
    driver_responses = combined_results['driver_responses']
    
    # Main combined plot
    plt.figure(figsize=(14, 10))
    
    # Plot 1: Individual driver responses
    plt.subplot(3, 1, 1)
    if 'woofer' in driver_responses:
        plt.semilogx(unified_freqs, driver_responses['woofer'], 
                    label='Woofer', linewidth=2, alpha=0.8)
    if 'mid' in driver_responses:
        plt.semilogx(unified_freqs, driver_responses['mid'], 
                    label='Mid-Range', linewidth=2, alpha=0.8)
    if 'tweeter' in driver_responses:
        plt.semilogx(unified_freqs, driver_responses['tweeter'], 
                    label='Tweeter', linewidth=2, alpha=0.8)
    plt.semilogx(unified_freqs, target, 'k--', linewidth=2, label='Target')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude (dB SPL)')
    plt.title('Individual Driver Responses (Optimized)')
    plt.xlim(20, 20000)
    plt.grid(True, which='both', linestyle=':')
    plt.legend(loc='best')
    
    # Plot 2: Combined response
    plt.subplot(3, 1, 2)
    plt.semilogx(unified_freqs, combined_response, 
                label='Combined Speaker Response', linewidth=2, color='red')
    plt.semilogx(unified_freqs, target, 'k--', linewidth=2, label='Target')
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Amplitude (dB SPL)')
    plt.title('Full Speaker Combined Response')
    plt.xlim(20, 20000)
    plt.grid(True, which='both', linestyle=':')
    plt.legend(loc='best')
    
    # Plot 3: Error from target
    plt.subplot(3, 1, 3)
    error = combined_response - target
    plt.semilogx(unified_freqs, error, linewidth=2, color='blue')
    plt.axhline(0, color='k', linestyle='--', linewidth=1)
    plt.xlabel('Frequency (Hz)')
    plt.ylabel('Error (dB)')
    plt.title('Combined Response Error from Target')
    plt.xlim(20, 20000)
    plt.grid(True, which='both', linestyle=':')
    
    plt.tight_layout()
    plt.show(block=False)


def save_combined_results(combined_results, all_results, output_dir):
    """Save combined optimization results."""
    import pickle
    
    os.makedirs(output_dir, exist_ok=True)
    
    # Save combined results
    combined_file = os.path.join(output_dir, 'full_speaker_optimization_results.pkl')
    with open(combined_file, 'wb') as f:
        pickle.dump({
            'combined': combined_results,
            'individual': all_results
        }, f)
    print(f"✅ Saved combined results to {combined_file}")
    
    # Save summary text file
    summary_file = os.path.join(output_dir, 'full_speaker_summary.txt')
    with open(summary_file, 'w') as f:
        f.write("Full Speaker Optimization Summary\n")
        f.write("=" * 80 + "\n\n")
        
        f.write("Driver Status:\n")
        f.write("-" * 80 + "\n")
        for driver in ['woofer', 'mid', 'tweeter']:
            if driver in all_results:
                status = all_results[driver].get('status', 'unknown')
                f.write(f"  {driver.capitalize()}: {status}\n")
                if 'error' in all_results[driver]:
                    f.write(f"    Error: {all_results[driver]['error']}\n")
        f.write("\n")
        
        f.write("Combined Response:\n")
        f.write("-" * 80 + "\n")
        f.write(f"  Frequency range: {combined_results['frequencies'].min():.2f} - {combined_results['frequencies'].max():.2f} Hz\n")
        f.write(f"  Frequency points: {len(combined_results['frequencies'])}\n")
        
    print(f"✅ Saved summary to {summary_file}")


# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    # Configuration
    # TODO: Update these paths when ready to run
    
    # Woofer configuration
    woofer_directory = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Klippel Extract Folder\Z-VOX Woofer Klippel Data\ZVox Klippel TxtDateien"
    woofer_transfer_function_path = None  # Set path when transfer function is available
    
    # Mid-range configuration
    mid_directory = None  # TODO: Set path when mid-range measurements are available
    mid_transfer_function_path = None  # Set path when transfer function is available
    
    # Optimization settings
    num_measurements_woofer = 10
    num_measurements_mid = None  # None = all files
    
    # Target (None = flat 70 dB SPL)
    target_amplitude_db = None
    
    # Output directory
    output_directory = None  # Set to path if you want to save results
    
    # Run full speaker optimization
    results = optimize_full_speaker(
        woofer_directory=woofer_directory,
        mid_directory=mid_directory,
        woofer_transfer_function_path=woofer_transfer_function_path,
        mid_transfer_function_path=mid_transfer_function_path,
        num_measurements_woofer=num_measurements_woofer,
        num_measurements_mid=num_measurements_mid,
        target_amplitude_db=target_amplitude_db,
        output_dir=output_directory
    )
    
    # Keep plots open
    plt.show()

