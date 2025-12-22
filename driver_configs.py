# -*- coding: utf-8 -*-
"""
Driver configuration settings for tweeter, mid-range, and woofer optimization.
"""

# Driver configurations
DRIVER_CONFIGS = {
    'tweeter': {
        'name': 'Tweeter',
        'frequency_range': (1000, 20000),  # Hz - typical tweeter range
        'filter_bounds': {
            'Q': (0.01, 3),
            'G': (-12, 12)  # dB
        },
        'optimization_bands': [
            {'lowerFreq': 10000, 'upperFreq': 20000, 'initialParams': [1, 6500, 2]},
            {'lowerFreq': 4000, 'upperFreq': 20000, 'initialParams': [1, 11500, 1]},
            {'lowerFreq': 4000, 'upperFreq': 21000, 'initialParams': [1, 17000, 2]},
        ],
        'gain_optimization_ranges': [
            {'lowerFreq': 3000, 'upperFreq': 5000},      # Pre-filtering gain alignment
            {'lowerFreq': 3000, 'upperFreq': 20000}      # Final broad-band gain alignment
        ],
        'target_frequency_resolution': 8192,  # Points for high-res frequency grid
        'fs': 192000,  # Sampling frequency for filter design
        'uses_impulse_response': True,  # Tweeter uses impulse response data
        'target_function': {
            'type': 'flat',
            'level': 75.0,  # dB SPL - slightly higher for tweeter
        },
    },
    
    'mid': {
        'name': 'Mid-Range',
        'frequency_range': (150, 6000),  # Hz - typical mid-range
        'filter_bounds': {
            'Q': (0.3, 8),
            'G': (-6, 6)  # dB
        },
        'optimization_bands': [
            {'lowerFreq': 2000, 'upperFreq': 6000, 'initialParams': [1, 3500, 1]},
            {'lowerFreq': 500, 'upperFreq': 6000, 'initialParams': [1, 2500, 1]},
            {'lowerFreq': 200, 'upperFreq': 6000, 'initialParams': [1, 1000, 1]},
        ],
        'gain_optimization_ranges': [
            {'lowerFreq': 500, 'upperFreq': 2000},      # Pre-filtering gain alignment
            {'lowerFreq': 200, 'upperFreq': 6000}      # Final broad-band gain alignment
        ],
        'target_frequency_resolution': 8192,  # Points for high-res frequency grid
        'fs': 192000,  # Sampling frequency for filter design
        'uses_impulse_response': False,  # Mid uses frequency response data only
        'target_function': {
            'type': 'tilted',
            'level_low': 72.0,   # dB SPL at low end
            'level_high': 68.0,  # dB SPL at high end
            'tilt_freq_low': 150,  # Hz - start of tilt
            'tilt_freq_high': 6000, # Hz - end of tilt
        },
    },
    
    'woofer': {
        'name': 'Woofer',
        'frequency_range': (30, 1500),  # Hz - typical woofer range
        'filter_bounds': {
            'Q': (0.3, 8),
            'G': (-6, 6)  # dB
        },
        'optimization_bands': [
            {'lowerFreq': 500, 'upperFreq': 1500, 'initialParams': [1, 800, 1]},
            {'lowerFreq': 100, 'upperFreq': 1500, 'initialParams': [1, 500, 1]},
            {'lowerFreq': 50, 'upperFreq': 1500, 'initialParams': [1, 200, 1]},
        ],
        'gain_optimization_ranges': [
            {'lowerFreq': 100, 'upperFreq': 500},      # Pre-filtering gain alignment
            {'lowerFreq': 50, 'upperFreq': 1500}      # Final broad-band gain alignment
        ],
        'target_frequency_resolution': 8192,  # Points for high-res frequency grid
        'fs': 192000,  # Sampling frequency for filter design
        'uses_impulse_response': False,  # Woofer uses frequency response data only
        'target_function': {
            'type': 'flat',
            'level': 70.0,  # dB SPL - default woofer target
        },
    }
}

# Driver-specific target functions for drivers 001-004 and Tweeter
DRIVER_TARGET_CONFIGS = {
    '001': {  # Mid-range (3-way speaker)
        'type': 'tilted',
        'level_low': 72.0,   # dB SPL at low end
        'level_high': 68.0,  # dB SPL at high end
        'tilt_freq_low': 150,  # Hz - start of tilt
        'tilt_freq_high': 6000, # Hz - end of tilt
    },
    '002': {  # Woofer Type05 (5 inch)
        'type': 'flat',
        'level': 70.0,  # dB SPL
    },
    '003': {  # Woofer Type07 (7 inch)
        'type': 'flat',
        'level': 68.0,  # dB SPL - slightly lower for larger woofer
    },
    '004': {  # Woofer Type20 (3-way)
        'type': 'flat',
        'level': 71.0,  # dB SPL - slightly higher for 3-way system
    },
    'Tweeter': {
        'type': 'flat',
        'level': 75.0,  # dB SPL - higher for tweeter
    },
}


def get_driver_config(driver_type):
    """
    Get configuration for a specific driver type.
    
    Parameters:
        driver_type (str): 'tweeter', 'mid', or 'woofer'
    
    Returns:
        dict: Driver configuration
    """
    if driver_type not in DRIVER_CONFIGS:
        raise ValueError(f"Unknown driver type: {driver_type}. Must be one of {list(DRIVER_CONFIGS.keys())}")
    
    return DRIVER_CONFIGS[driver_type].copy()


def create_high_res_frequency_grid(freq_min, freq_max, num_points=8192):
    """
    Create a high-resolution logarithmic frequency grid.
    
    Parameters:
        freq_min (float): Minimum frequency in Hz
        freq_max (float): Maximum frequency in Hz
        num_points (int): Number of points in the grid
    
    Returns:
        np.ndarray: Frequency grid
    """
    import numpy as np
    return np.logspace(np.log10(freq_min), np.log10(freq_max), num_points)


def create_target_function(freqs, driver_code):
    """
    Create target function for a specific driver code (001-004 or 'Tweeter').
    
    Parameters:
        freqs (np.ndarray): Frequency axis in Hz
        driver_code (str): Driver code ('001', '002', '003', '004', or 'Tweeter')
    
    Returns:
        np.ndarray: Target amplitude in dB SPL (same length as freqs)
    """
    import numpy as np
    
    if driver_code not in DRIVER_TARGET_CONFIGS:
        # Default to flat 70 dB if driver not found
        return np.full_like(freqs, 70.0)
    
    config = DRIVER_TARGET_CONFIGS[driver_code]
    
    if config['type'] == 'flat':
        return np.full_like(freqs, config['level'])
    
    elif config['type'] == 'tilted':
        # Linear tilt in dB from low to high frequency
        level_low = config['level_low']
        level_high = config['level_high']
        freq_low = config['tilt_freq_low']
        freq_high = config['tilt_freq_high']
        
        target = np.zeros_like(freqs)
        
        # Below tilt range: use low level
        mask_low = freqs < freq_low
        target[mask_low] = level_low
        
        # Above tilt range: use high level
        mask_high = freqs > freq_high
        target[mask_high] = level_high
        
        # In tilt range: linear interpolation in log space
        mask_tilt = (freqs >= freq_low) & (freqs <= freq_high)
        if np.any(mask_tilt):
            freqs_tilt = freqs[mask_tilt]
            # Linear interpolation in log frequency space
            log_freq_low = np.log10(freq_low)
            log_freq_high = np.log10(freq_high)
            log_freqs_tilt = np.log10(freqs_tilt)
            
            # Normalize to [0, 1]
            t = (log_freqs_tilt - log_freq_low) / (log_freq_high - log_freq_low)
            
            # Linear interpolation in dB
            target[mask_tilt] = level_low + t * (level_high - level_low)
        
        return target
    
    else:
        # Unknown type, default to flat 70 dB
        return np.full_like(freqs, 70.0)




