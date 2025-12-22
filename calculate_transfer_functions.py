# -*- coding: utf-8 -*-
"""
Script to calculate transfer functions for woofer and mid-range drivers.

This script will be used when in-house installed measurements are available.
It reads both supplier measurements and in-house installed measurements,
calculates the transfer function, and saves it for use in optimization.

USAGE (when measurements are available):
    python calculate_transfer_functions.py
"""

import numpy as np
import os
import transfer_functions as tf
import optimizer_shared as opt_shared


def calculate_woofer_transfer_function_from_files(
    in_house_measurement_path,
    supplier_measurement_path,
    output_path=None
):
    """
    Calculate woofer transfer function from measurement files.
    
    This function will be implemented when in-house measurements are available.
    
    Parameters
    ----------
    in_house_measurement_path : str
        Path to in-house installed measurement file
    supplier_measurement_path : str
        Path to supplier measurement file (Klippel TXT format)
    output_path : str, optional
        Path to save transfer function. If None, uses standard location.
    
    Returns
    -------
    freqs : np.ndarray
        Frequency axis
    transfer_function : np.ndarray
        Transfer function
    """
    print("=" * 80)
    print("Calculating Woofer Transfer Function")
    print("=" * 80)
    
    # Read supplier measurement (Klippel TXT format or Excel)
    print(f"\nReading supplier measurement: {supplier_measurement_path}")
    if supplier_measurement_path.lower().endswith(('.xls', '.xlsx')):
        # Excel format - extract sample number from path or use default
        # If path contains sample number, extract it; otherwise use 356 as default
        import re
        sample_match = re.search(r'sample[_\s]*(\d+)', supplier_measurement_path.lower())
        if sample_match:
            sample_num = int(sample_match.group(1))
        else:
            # Default to sample 356 for woofer transfer function calculation
            sample_num = 356
            print(f"  No sample number in path, using default: {sample_num}")
        
        supplier_freqs, supplier_amplitude_db = opt_shared.read_supplier_excel_spl(
            supplier_measurement_path, sample_number=sample_num
        )
        print(f"  Supplier (Sample {sample_num}): {len(supplier_freqs)} frequency points")
    else:
        # TXT format
        supplier_freqs, supplier_amplitude_db = opt_shared.read_klippel_frequency_response(
            supplier_measurement_path
        )
        print(f"  Supplier: {len(supplier_freqs)} frequency points")
    print(f"  Range: {supplier_freqs.min():.2f} - {supplier_freqs.max():.2f} Hz")
    
    # Read in-house measurement
    print(f"\nReading in-house measurement: {in_house_measurement_path}")
    
    # Check file format and read accordingly
    if in_house_measurement_path.lower().endswith(('.xls', '.xlsx')):
        # Excel format - extract sample number from path or use default
        import re
        sample_match = re.search(r'sample[_\s]*(\d+)', in_house_measurement_path.lower())
        if sample_match:
            sample_num = int(sample_match.group(1))
        else:
            # Default to sample 356 for woofer transfer function calculation
            sample_num = 356
            print(f"  No sample number in path, using default: {sample_num}")
        
        in_house_freqs, in_house_amplitude_db = opt_shared.read_supplier_excel_spl(
            in_house_measurement_path, sample_number=sample_num
        )
        print(f"  In-house (Sample {sample_num}): {len(in_house_freqs)} frequency points")
    else:
        # TXT format (Klippel or other)
        try:
            in_house_freqs, in_house_amplitude_db = opt_shared.read_klippel_frequency_response(
                in_house_measurement_path
            )
            print(f"  In-house: {len(in_house_freqs)} frequency points")
        except:
            # Option: If in-house measurement is in different format
            # TODO: Add reader for other formats (impulse response, etc.)
            raise NotImplementedError(
                "In-house measurement format not yet implemented. "
                "Please implement reader for the actual file format."
            )
    print(f"  Range: {in_house_freqs.min():.2f} - {in_house_freqs.max():.2f} Hz")
    
    # Calculate transfer function
    print(f"\nCalculating transfer function...")
    freqs, transfer_function = tf.calculate_transfer_function_from_frequency_response(
        in_house_freqs, in_house_amplitude_db,
        supplier_freqs, supplier_amplitude_db
    )
    
    print(f"  Transfer function calculated: {len(freqs)} frequency points")
    print(f"  Range: {freqs.min():.2f} - {freqs.max():.2f} Hz")
    print(f"  Transfer function range: {np.nanmin(transfer_function):.4f} - {np.nanmax(transfer_function):.4f}")
    
    # Save transfer function
    if output_path is None:
        output_path = tf.get_transfer_function_path('woofer')
    
    tf.save_transfer_function(freqs, transfer_function, output_path, driver_type='woofer')
    
    print(f"\n✅ Woofer transfer function saved to: {output_path}")
    
    return freqs, transfer_function


def calculate_mid_transfer_function_from_files(
    in_house_measurement_path,
    supplier_measurement_path,
    output_path=None
):
    """
    Calculate mid-range transfer function from measurement files.
    
    This function will be implemented when in-house measurements are available.
    
    Parameters
    ----------
    in_house_measurement_path : str
        Path to in-house installed measurement file
    supplier_measurement_path : str
        Path to supplier measurement file (Klippel TXT format)
    output_path : str, optional
        Path to save transfer function. If None, uses standard location.
    
    Returns
    -------
    freqs : np.ndarray
        Frequency axis
    transfer_function : np.ndarray
        Transfer function
    """
    print("=" * 80)
    print("Calculating Mid-Range Transfer Function")
    print("=" * 80)
    
    # Read supplier measurement (Klippel TXT format or Excel)
    print(f"\nReading supplier measurement: {supplier_measurement_path}")
    if supplier_measurement_path.lower().endswith(('.xls', '.xlsx')):
        # Excel format - extract sample number from path or use default
        import re
        sample_match = re.search(r'sample[_\s]*(\d+)', supplier_measurement_path.lower())
        if sample_match:
            sample_num = int(sample_match.group(1))
        else:
            # Default sample number for mid-range (can be adjusted)
            sample_num = None
            print(f"  No sample number in path, will read all samples or use first")
        
        if sample_num is not None:
            supplier_freqs, supplier_amplitude_db = opt_shared.read_supplier_excel_spl(
                supplier_measurement_path, sample_number=sample_num
            )
            print(f"  Supplier (Sample {sample_num}): {len(supplier_freqs)} frequency points")
        else:
            # Read first sample
            freqs_list, amp_list, samples = opt_shared.read_supplier_excel_spl_multiple_samples(
                supplier_measurement_path, sample_numbers=None
            )
            supplier_freqs, supplier_amplitude_db = freqs_list[0], amp_list[0]
            print(f"  Supplier (Sample {samples[0]}): {len(supplier_freqs)} frequency points")
    else:
        # TXT format
        supplier_freqs, supplier_amplitude_db = opt_shared.read_klippel_frequency_response(
            supplier_measurement_path
        )
        print(f"  Supplier: {len(supplier_freqs)} frequency points")
    print(f"  Range: {supplier_freqs.min():.2f} - {supplier_freqs.max():.2f} Hz")
    
    # Read in-house measurement
    print(f"\nReading in-house measurement: {in_house_measurement_path}")
    
    # Check file format and read accordingly
    if in_house_measurement_path.lower().endswith(('.xls', '.xlsx')):
        # Excel format
        import re
        sample_match = re.search(r'sample[_\s]*(\d+)', in_house_measurement_path.lower())
        if sample_match:
            sample_num = int(sample_match.group(1))
        else:
            sample_num = None
        
        if sample_num is not None:
            in_house_freqs, in_house_amplitude_db = opt_shared.read_supplier_excel_spl(
                in_house_measurement_path, sample_number=sample_num
            )
            print(f"  In-house (Sample {sample_num}): {len(in_house_freqs)} frequency points")
        else:
            freqs_list, amp_list, samples = opt_shared.read_supplier_excel_spl_multiple_samples(
                in_house_measurement_path, sample_numbers=None
            )
            in_house_freqs, in_house_amplitude_db = freqs_list[0], amp_list[0]
            print(f"  In-house (Sample {samples[0]}): {len(in_house_freqs)} frequency points")
    else:
        # TXT format
        try:
            in_house_freqs, in_house_amplitude_db = opt_shared.read_klippel_frequency_response(
                in_house_measurement_path
            )
            print(f"  In-house: {len(in_house_freqs)} frequency points")
        except:
            raise NotImplementedError(
                "In-house measurement format not yet implemented. "
                "Please implement reader for the actual file format."
            )
    print(f"  Range: {in_house_freqs.min():.2f} - {in_house_freqs.max():.2f} Hz")
    
    # Calculate transfer function
    print(f"\nCalculating transfer function...")
    freqs, transfer_function = tf.calculate_transfer_function_from_frequency_response(
        in_house_freqs, in_house_amplitude_db,
        supplier_freqs, supplier_amplitude_db
    )
    
    print(f"  Transfer function calculated: {len(freqs)} frequency points")
    print(f"  Range: {freqs.min():.2f} - {freqs.max():.2f} Hz")
    print(f"  Transfer function range: {np.nanmin(transfer_function):.4f} - {np.nanmax(transfer_function):.4f}")
    
    # Save transfer function
    if output_path is None:
        output_path = tf.get_transfer_function_path('mid')
    
    tf.save_transfer_function(freqs, transfer_function, output_path, driver_type='mid')
    
    print(f"\n✅ Mid-range transfer function saved to: {output_path}")
    
    return freqs, transfer_function


# ========== MAIN EXECUTION ==========
if __name__ == "__main__":
    print("=" * 80)
    print("Transfer Function Calculation Script")
    print("=" * 80)
    print("\nThis script calculates transfer functions for woofer and mid-range drivers.")
    print("It requires both supplier measurements and in-house installed measurements.")
    print("\n⚠️  NOTE: This script is a placeholder structure.")
    print("   It will be fully implemented when in-house measurements are available.")
    print("\nExpected usage:")
    print("  1. Place in-house installed measurements in appropriate directory")
    print("  2. Update file path variables below")
    print("  3. Run this script to calculate and save transfer functions")
    print("=" * 80)
    
    # TODO: Update these paths when measurements are available
    # Example paths (to be updated):
    
    # Woofer transfer function calculation
    # For now, using Excel file with sample 356
    # woofer_excel = r"\\ds415play\HEDD\Entwicklung\HEDD Measurements\Loudspeaker Measurements\Klippel\Data\ImpulseResponses\Z-2105-004 MP measurement template - 20230812 (127~504).xlsx"
    # woofer_supplier = woofer_excel  # Supplier measurement (sample 356 from Excel)
    # woofer_in_house = r"PATH_TO_WOOFER_IN_HOUSE_MEASUREMENT.txt"  # In-house installed measurement
    # calculate_woofer_transfer_function_from_files(woofer_in_house, woofer_supplier)
    
    # Mid-range transfer function calculation
    # mid_in_house = r"PATH_TO_MID_IN_HOUSE_MEASUREMENT.txt"
    # mid_supplier = r"PATH_TO_MID_SUPPLIER_MEASUREMENT.txt"
    # calculate_mid_transfer_function_from_files(mid_in_house, mid_supplier)
    
    print("\n⚠️  Script not executed - update paths above when measurements are available.")
    print("\nFor woofer sample 356 from Excel file:")
    print("  Use: read_supplier_excel_spl(filepath, sample_number=356)")

