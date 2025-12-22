# Measurement Data Structure for Transfer Function Calculation

This document defines the expected structure for in-house installed measurements that will be used to calculate transfer functions for woofer and mid-range drivers.

## Overview

Transfer functions convert supplier measurements (how drivers are measured by the supplier) to in-house installed measurements (how they look when installed in the speaker and measured in our setup).

**Transfer Function = In-House Installed / Supplier Measurement**

## File Structure

### Expected Directory Structure

```
measurements/
├── woofer/
│   ├── in_house_installed/
│   │   ├── measurement_001.txt  (or .xls, .xlsx, etc.)
│   │   ├── measurement_002.txt
│   │   └── ...
│   └── supplier/
│       └── (already have Klippel TXT files)
│
├── mid_range/
│   ├── in_house_installed/
│   │   ├── measurement_001.txt
│   │   ├── measurement_002.txt
│   │   └── ...
│   └── supplier/
│       └── (already have Klippel TXT files)
│
└── tweeter/
    └── (already handled via impulse responses)
```

## Expected File Formats

### Option 1: Frequency Response (TXT format)
Similar to supplier Klippel format:
- Row 1: Frequency header + tab-separated frequency values (Hz)
- Row 2: Amplitude header + tab-separated dB SPL values
- Row 3: Empty

### Option 2: Frequency Response (Excel format)
- Columns: Frequency (Hz), Amplitude (dB SPL), [optional: Phase]
- Standard Excel format (.xls or .xlsx)

### Option 3: Impulse Response
- Time-domain impulse response (similar to tweeter)
- Will be converted to frequency domain via FFT

## Measurement Requirements

### For Transfer Function Calculation:

1. **In-House Installed Measurement:**
   - Driver installed in actual speaker/enclosure
   - Measured in your measurement setup (same as tweeter measurements)
   - Frequency range should cover driver's operating range
   - Format: Frequency response (dB SPL) or impulse response

2. **Supplier Measurement:**
   - Already available as Klippel TXT files
   - Frequency response in dB SPL
   - Same driver unit (or representative sample)

3. **Alignment:**
   - Measurements should be from the same or equivalent driver units
   - Frequency ranges should overlap sufficiently for interpolation

## Usage

Once measurements are available:

1. Place in-house installed measurements in appropriate directory
2. Use `transfer_functions.calculate_transfer_function_from_frequency_response()` or similar
3. Save transfer function using `transfer_functions.save_transfer_function()`
4. Load and apply in optimization scripts

## Placeholder Implementation

The functions `calculate_woofer_transfer_function()` and `calculate_mid_transfer_function()` in `transfer_functions.py` are placeholders that will be implemented once the measurement format is confirmed.

