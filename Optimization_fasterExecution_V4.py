import numpy as np
import pandas as pd
import os
import warnings
import matplotlib.ticker as ticker
from scipy.signal import decimate, lfilter, freqz
import matplotlib.pyplot as plt
from scipy.optimize import differential_evolution, minimize
import matplotlib.ticker as ticker
from scipy.interpolate import interp1d
import globals_shared
import automatisierte_filter_onefile_V4  # this runs nothing yet
import matplotlib.cm as cm
from scipy.signal import resample
import optimizer_shared as opt_shared

automatisierte_filter_onefile_V4.setup_shared_variables()


# === Utility Functions ===
def readHEDDInkImpulse(directory, fs):

    p0 = 2e-5  # Reference pressure in Pa
    files = sorted([
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f)) and f.lower().endswith('.txt')
    ])

    ImpulseSchalldruck = []
    ImpulseAmplitude = []
    ImpulseComplex = []
    PhaseList = []
    s = None

    for filename in files:
        filepath = os.path.join(directory, filename)
        try:
            # Read with whitespace splitting and header skipping
            data = pd.read_csv(
                filepath,
                delim_whitespace=True,
                skiprows=1,
                names=["Time[s]", "Real[Pa]", "Imag[Pa]"]
            )

            s = data["Time[s]"].values
            K = data["Real[Pa]"].values + 1j * data["Imag[Pa]"].values

            A = np.abs(K)
            # dB SPL, with floor to avoid log(0)
            a = 20 * np.log10(A / p0 + 1e-12)
            phase = np.angle(K)

            ImpulseSchalldruck.append(A)
            ImpulseAmplitude.append(a)
            ImpulseComplex.append(K)
            PhaseList.append(phase)

            print(f"✅ Read: {filename}")

        except Exception as e:
            print(f"❌ Error reading {filename}: {e}")

    if s is None:
        raise ValueError("No valid impulse files were read. 's' is undefined.")

    return ImpulseSchalldruck, ImpulseAmplitude, s, files, ImpulseComplex, PhaseList


def read_impulse_response_txt_with_time(network_path):
    """
    Reads a tab-separated impulse response .txt file and extracts both
    the time vector and the response data.

    Parameters:
    - network_path: str, full UNC path to the .txt file

    Returns:
    - time: np.ndarray, 1D array with descriptor at index 0 and time values as floats
    - df: pd.DataFrame, the impulse response data
    """
    with open(network_path, 'r') as f:
        first_line = f.readline()

    tokens = first_line.strip().split('\t')
    
    # Join the non-time descriptor fields into a single string
    time_descriptor = '\t'.join(tokens[:1])  # left, center, right
    
    # Convert numeric values to float
    time_values = [float(t) for t in tokens[1:]]
    
    # Combine descriptor and time values into 1 row
    time = np.array([[time_descriptor] + time_values], dtype=object)

    # Read the rest of the file (impulse response data)
    df = pd.read_csv(network_path, sep='\t', skiprows=1, header=None)

    return time, df


def fast_smooth(arr, window_len=7):
    window = np.ones(window_len) / window_len
    return np.convolve(arr, window, mode='same')


def smooth_spectrum_db(spectrum_db, freqs, smoothing_fraction=1/3):
    """
    Fast fractional-octave smoothing (vectorized, no quality loss).
    """
    spectrum_db = np.asarray(spectrum_db)
    freqs = np.asarray(freqs)
    N = len(freqs)

    if N != len(spectrum_db):
        raise ValueError(
            "Spectrum and frequency arrays must be the same length.")

    smoothed = np.empty_like(spectrum_db)

    # Precompute log-frequencies for efficient search
    log_freqs = np.log(freqs + 1e-20)  # add epsilon to avoid log(0)
    bandwidth = np.log(2) * smoothing_fraction

    for i, log_fi in enumerate(log_freqs):
        if freqs[i] <= 0:
            smoothed[i] = spectrum_db[i]
            continue

        log_f_low = log_fi - bandwidth / 2
        log_f_high = log_fi + bandwidth / 2

        idx_low = np.searchsorted(log_freqs, log_f_low, side='left')
        idx_high = np.searchsorted(log_freqs, log_f_high, side='right')

        # Calculate mean in this window
        smoothed[i] = np.mean(spectrum_db[idx_low:idx_high]
                              ) if idx_high > idx_low else spectrum_db[i]

    return smoothed

def smooth_spectrum_db_fast(spectrum_db, freqs, smoothing_fraction=1/3):
    """
    Fast fractional-octave smoothing using vectorized index windows.
    """
    spectrum_db = np.asarray(spectrum_db)
    freqs = np.asarray(freqs)
    N = len(freqs)

    if N != len(spectrum_db):
        raise ValueError("Spectrum and frequency arrays must be the same length.")

    log_freqs = np.log(freqs + 1e-20)
    bandwidth = np.log(2) * smoothing_fraction

    # Precompute all window bounds
    log_f_lows  = log_freqs - bandwidth / 2
    log_f_highs = log_freqs + bandwidth / 2

    # Find left/right bounds for all at once (vectorized)
    idx_lows  = np.searchsorted(log_freqs, log_f_lows,  side='left')
    idx_highs = np.searchsorted(log_freqs, log_f_highs, side='right')

    smoothed = np.empty_like(spectrum_db)

    # Vectorized for speed (still 1 Python loop, but the search is vectorized)
    for i in range(N):
        # For negative or zero frequencies, keep original value
        if freqs[i] <= 0:
            smoothed[i] = spectrum_db[i]
        else:
            idx0 = idx_lows[i]
            idx1 = idx_highs[i]
            if idx1 > idx0:
                smoothed[i] = np.mean(spectrum_db[idx0:idx1])
            else:
                smoothed[i] = spectrum_db[i]

    return smoothed

def readHEDDInk(directory, fs):
    p0 = 2e-5
    files = sorted([
        f for f in os.listdir(directory)
        if os.path.isfile(os.path.join(directory, f)) and f.lower().endswith(('.xls', '.xlsx'))
    ])

    Schalldruck = []
    amplitude = []
    Complex = []
    Phase = []
    f = None  # So we can return it if at least one file succeeds

    for filename in files:
        filepath = os.path.join(directory, filename)
        try:
            data = pd.read_excel(filepath)

            # Sanitize column headers (like MATLAB's auto-renaming)
            data.columns = (
                data.columns
                .str.strip()
                .str.replace(r'\s+', '', regex=True)
                .str.replace(r'[^\w]', '', regex=True)
            )

            # Define flexible column name mapping
            col_map = {
                'Freq_Hz_': ['Freq_Hz_', 'FreqHz', 'Frequency', 'Freq'],
                'Real_Pa_': ['Real_Pa_', 'RealPa', 'Real', 'Re'],
                'Imag_Pa_': ['Imag_Pa_', 'ImagPa', 'Imag', 'Im']
            }

            resolved = {}
            for key, options in col_map.items():
                found = next(
                    (col for col in options if col in data.columns), None)
                if not found:
                    print(f"⚠️ {filename} is missing column for '{
                          key}'. Found: {list(data.columns)}")
                    raise KeyError("Missing required columns.")
                resolved[key] = found

            f = data[resolved['Freq_Hz_']]
            K = data[resolved['Real_Pa_']] + 1j * data[resolved['Imag_Pa_']]

            A = np.abs(K)
            a = 20 * np.log10(A / p0)
            phase = np.angle(K)

            # Optional smoothing (not used here)
            _ = smooth_spectrum_db(A, f, 1/3)

            Schalldruck.append(A)
            amplitude.append(a)
            Complex.append(K)
            Phase.append(phase)

            print(f"Measurement {filename[:-4]} read.")

        except Exception as e:
            print(f"Error reading {filename}: {e}")

    if f is None:
        raise ValueError("No valid files were read. 'f' is undefined.")

    return Schalldruck, amplitude, Phase, f, files, Complex

def align_signals_by_peak(sig1, sig2):
    idx1 = np.argmax(np.abs(sig1))
    idx2 = np.argmax(np.abs(sig2))
    shift = idx1 - idx2

    if shift > 0:
        sig2_aligned = np.pad(sig2, (shift, 0), mode='constant')[:len(sig2)]
        sig1_aligned = sig1
    else:
        sig1_aligned = np.pad(sig1, (-shift, 0), mode='constant')[:len(sig1)]
        sig2_aligned = sig2

    return sig1_aligned, sig2_aligned


def transformImptoAmp(ImpulseResponse, p0=2e-5, n_fft=None):
    """
    Full FFT-based transformation (like MATLAB fft).
    Returns frequency response in dB and phase from full spectrum.
    """
    if n_fft is None:
        n_fft = len(ImpulseResponse)

    spectrum = np.fft.rfft(ImpulseResponse, n=n_fft, norm="forward")
    Amp = np.abs(spectrum)
    FrequencyResponse = 20 * np.log10(Amp / p0 + 1e-12)  # dB scale
    return FrequencyResponse


def transformImptoAmpwithFilter(ImpulseResponse, Transfer, p0=2e-5, n_fft=None):
    """
    Full FFT-based transformation (like MATLAB fft).
    Returns frequency response in dB and phase from full spectrum.
    """
    if n_fft is None:
        n_fft = len(ImpulseResponse)

    spectrum = np.fft.rfft(ImpulseResponse, n=n_fft, norm="forward")
    Amp = np.abs(spectrum)
    AmpFilter = Amp*Transfer
    FrequencyResponse = 20 * np.log10(AmpFilter / p0 + 1e-12)  # dB scale
    return FrequencyResponse


def transformAmptoImp(FrequencyResponse, phase, p0=2e-5, n_fft=None):
    """
    Inverse of transformImptoAmp using full IFFT (like MATLAB ifft(..., 'symmetric')).
    Returns real-valued impulse response.
    """
    Amp = p0 * 10 ** (FrequencyResponse / 20)
    spectrum = Amp * np.exp(1j * phase)

    if n_fft is None:
        n_fft = len(spectrum)

    # Perform full IFFT and ensure real-valued output (like MATLAB 'symmetric')
    impulse = np.fft.ifft(spectrum, n=n_fft).real
    return impulse





def test_filter_Q_accuracy(optimizedResults, fs=192000, tolerance_frac=0.1, min_effective_gain=0.5):
    """
    Tests Q of each filter by measuring bandwidth at half the peak gain/cut.
    - If the filter's gain/cut is less than 0.5dB, it skips the check (not meaningful).
    """
    from scipy.signal import freqz
    print("Testing filter Q accuracy at half-maximum points:")
    for idx, result in enumerate(optimizedResults):
        Q_design, fc, G = result['params']
        b, a = peaking_eq_biquad_constQ(Q_design, fc, G, fs)
        w, h = freqz(b, a, worN=16384, fs=fs)
        magnitude = 20 * np.log10(np.abs(h))
        center_idx = np.argmin(np.abs(w - fc))
        center_db = magnitude[center_idx]
        # Estimate "flat" region away from the center frequency
        side_idxs = ((w < fc * 0.7) | (w > fc * 1.3))
        baseline_db = np.median(magnitude[side_idxs])
        # Effective gain (boost or cut)
        effective_gain = center_db - baseline_db
        if abs(effective_gain) < min_effective_gain:
            print(f"  Filter {idx+1}: Gain too small ({effective_gain:.2f} dB), skipping.")
            continue
        # Use half the effective gain as the reference bandwidth point
        half_gain_db = baseline_db + effective_gain / 2
        if effective_gain > 0:  # Boost
            crossing = np.where(magnitude <= half_gain_db)[0]
        else:  # Cut
            crossing = np.where(magnitude >= half_gain_db)[0]
        # Find left and right crossings around the center frequency
        lower = crossing[crossing < center_idx]
        upper = crossing[crossing > center_idx]
        if len(lower) == 0 or len(upper) == 0:
            print(f"  Filter {idx+1}: Cannot find half-gain bandwidth for fc={fc:.0f}Hz, G={G:.2f}dB")
            continue
        f_lo = w[lower[-1]]
        f_hi = w[upper[0]]
        bw_hz = f_hi - f_lo
        Q_measured = fc / bw_hz
        Q_error = abs(Q_measured - Q_design) / Q_design
        print(f"  Filter {idx+1}: fc={fc:.0f}Hz, Q_designed={Q_design:.2f}, Q_measured={Q_measured:.2f}, rel error={Q_error:.2%}")
        if Q_error > tolerance_frac:
            print(f"    ⚠️  Q mismatch: Measured Q differs by more than {tolerance_frac*100:.1f}%")



def calculateIIRCoefficients(Q, fc, G, fs):
    omega0 = 2 * np.pi * fc / fs
    alpha = np.sin(omega0) / (2 * Q)
    A = 10 ** (G / 40)
    b0 = 1 + alpha * A
    b1 = -2 * np.cos(omega0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(omega0)
    a2 = 1 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])  # Standard: a[0] == 1.0
    return b, a

def peaking_eq_biquad_constQ(Q, fc, G, fs):
    A = 10 ** (G / 40)
    omega0 = 2 * np.pi * fc / fs
    alpha = np.sin(omega0) / (2 * Q) * np.sqrt(A + 1/A)
    b0 = 1 + alpha * A
    b1 = -2 * np.cos(omega0)
    b2 = 1 - alpha * A
    a0 = 1 + alpha / A
    a1 = -2 * np.cos(omega0)
    a2 = 1 - alpha / A
    b = np.array([b0, b1, b2]) / a0
    a = np.array([1.0, a1 / a0, a2 / a0])
    return b, a




def errorFunctionGain(G, measured, target):
    return np.linalg.norm((measured + G) - target)


def optimizeGain_short(Amplitude, impulse, freqs, lowerFreq, upperFreq, smoothTarget):
    """
    Optimizes a scalar gain to align InputFunction with a target function over a frequency range.

    Parameters:
        InputFunction (np.ndarray): The measured or simulated SPL (in dB).
        freqs (np.ndarray): Frequency axis corresponding to InputFunction.
        lowerFreq (float): Lower bound of frequency range for gain optimization.
        upperFreq (float): Upper bound of frequency range.
        smoothTarget (np.ndarray): Smoothed target SPL (in dB), same shape as InputFunction.

    Returns:
        optimizedGain (float): Optimal gain (in dB).
        adjustedFilter (np.ndarray): InputFunction after gain adjustment.
    """
    freqMask = (freqs >= lowerFreq) & (freqs <= upperFreq)
    measured = Amplitude[freqMask]
    target = smoothTarget[freqMask]

    result = minimize(lambda G: errorFunctionGain(
        G, measured, target), x0=[0], tol=1e-6)
    optimizedGain = result.x[0]
    adjustedFilter = Amplitude + optimizedGain

    gain_lin = 10 ** (optimizedGain / 20)
    optimizedImpulse = impulse * gain_lin

    return optimizedGain, adjustedFilter, optimizedImpulse


def optimizeFilterSimple_DE(
        lowerFreq, upperFreq, Transfer, firstImpulse, smoothTarget, f, fs, p0,
        n_fft=None, maxiter=300):
    """
    Simple filter optimizer for external DSP usage using Differential Evolution only.
    Returns: filter parameters (Q, fc, G), unsmoothed amplitude, and filtered impulse.
    """

    if n_fft is None:
        n_fft = len(firstImpulse)

    # Only optimize in the specified frequency band
    band_mask = (f >= lowerFreq) & (f <= upperFreq)
    target_band = smoothTarget[band_mask]
    bounds = [
        (0.01, 3),             # Q: typical usable range for parametric EQs
        (lowerFreq, upperFreq),# Center frequency
        (-12, 12)              # Gain in dB
    ]

    def cost(params):
        Q, fc, G = params
        b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
        filteredImp = lfilter(b, a, firstImpulse)
        filteredAmp = transformImptoAmpwithFilter(filteredImp, Transfer_192k, p0, n_fft=n_fft)
        error = filteredAmp[band_mask] - target_band
        mean_error = np.mean(np.abs(error))
        #print(f"Q={Q:.4f}, fc={fc:.2f} Hz, G={G:.2f} dB -> error={mean_error:.4f}")
        return mean_error

    # Differential Evolution global optimizer
    result = differential_evolution(
        cost, bounds, strategy='best1bin', tol=1e-2, maxiter=maxiter, polish=True, workers=1, popsize=50
    )
    optimizedParams = result.x

    # Get final filtered impulse and amplitude
    b, a = peaking_eq_biquad_constQ(*optimizedParams, fs)
    filteredImpulse = lfilter(b, a, firstImpulse)
    filteredAmp = transformImptoAmpwithFilter(filteredImpulse, Transfer_192k, p0, n_fft=n_fft)
    smoothedAmp = smooth_spectrum_db(filteredAmp, f, 1/3)
    trimFilteredAmp = filteredAmp[:len(f)]
    trimSmoothedAmp = smoothedAmp[:len(f)]

    return optimizedParams, trimFilteredAmp, trimSmoothedAmp, filteredImpulse.copy()






### ======== MAIN PROCESS ========= ###
fs_new = 192000  # Target sample rate

fs_old = 48000

# [0] ───── Database Configuration ─────
# Note: This script optimizes tweeter (internal measurements, not supplier measurements)
# Driver types 001-004 are for supplier-measured drivers:
#   - Driver 001: Mid-range (3-way speaker) - saves gain only (like woofers)
#   - Driver 002: Woofer Type05 (5 inch) - saves gain only
#   - Driver 003: Woofer Type07 (7 inch) - saves gain only
#   - Driver 004: Woofer Type20 (3-way) - saves gain only
# Tweeter is measured internally and has its own sheet (Driver_Tweeter) with filters + gains
database_path = None  # Set to path like "filter_settings_database.xlsx" to enable saving
driver_type = 'Tweeter'  # Will save to Driver_Tweeter sheet with filters and gains

# [1] ───── Initialization ─────
fs = 192000                          # Sampling frequency (Hz)
p0 = 2e-5                           # Reference pressure (Pa)
f3 = np.linspace(0, fs, 6820)     # Frequency vector

flat_target = np.full_like(f3, 70.0)


# Hole die gespeicherten Variablen
f = np.asarray(globals_shared.f)
f_192k = np.asarray(globals_shared.f_192k)
AmplitudeTarget = np.asarray(globals_shared.AmplitudeTarget)
diffMeasured_all = np.asarray(globals_shared.diffMeasured_all)
AmplitudeFernfeld = np.asarray(globals_shared.AmplitudeFernfeld)
AmplitudeFernfeldFiltered = np.asarray(globals_shared.AmplitudeFernfeldFiltered)
simulated_spl_all = np.asarray(globals_shared.simulated_spl_all)
ImpulseResponse = np.asarray(globals_shared.impulseResponse)
ImpulseFernfeld = np.asarray(globals_shared.fernfeld_long_aligned_cropped)
Transfer_192k = np.asarray(globals_shared.Transfer)
# PhaseList = np.asarray(globals_shared.PhaseList)
target_192k = np.asarray(globals_shared.target_192k)
fernfeld_192k = np.asarray(globals_shared.fernfeld_192k)




# Interpolate over frequency axis (for freq-domain data)
interp_amp_target = interp1d(f, AmplitudeTarget, kind='linear', bounds_error=False, fill_value="extrapolate")
AmplitudeTarget_192k = interp_amp_target(f3)

# Interpolate over frequency axis (for freq-domain data)
interp_amp_fernfeld = interp1d(f, AmplitudeFernfeld, kind='linear', bounds_error=False, fill_value="extrapolate")
AmplitudeFernfeld_192k = interp_amp_fernfeld(f3)


simulated_spl_all_192k = np.array([
    interp1d(f, spl, kind='linear', bounds_error=False, fill_value="extrapolate")(f3)
    for spl in simulated_spl_all
])


plt.figure(figsize=(12, 6))
plt.semilogx(f3, simulated_spl_all_192k[0], label='simulated 192k 0')
plt.semilogx(f3, simulated_spl_all_192k[1], label='simulated 192k 1')
plt.title('First Gain Adjustment: Frequency Response')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude (V/V)')
plt.legend()
plt.xlim(1000, 20000)
plt.ylim(40,90)
plt.grid(True)
plt.tight_layout()
plt.show(block=False)





# Resample ImpulseResponse in time (for time-domain signals)
orig_N = ImpulseResponse.shape[-1]
new_N = int(orig_N * (192000 / 48000))


FernfeldImpulse_192k = resample(ImpulseFernfeld, new_N)

ImpulseResponse_192k = np.array([
    resample(ir, new_N)
    for ir in ImpulseResponse
])

N = ImpulseResponse_192k[0].size  # or the signal length you want for the FFT
n_fft = 2**int(np.ceil(np.log2(N)))
f_192k = np.fft.rfftfreq(n_fft, 1/fs)  # FFT-based frequency axis

# Interpolate AmplitudeTarget_192k to f_192k
interp_target_192k = interp1d(f3, AmplitudeTarget_192k, kind='linear', bounds_error=False, fill_value="extrapolate")
AmplitudeTarget_on_f_192k = interp_target_192k(f_192k)

interp_fernfeld_192k = interp1d(f3, AmplitudeFernfeld_192k, kind='linear', bounds_error=False, fill_value="extrapolate")
AmplitudeFernfeld_on_f_192k = interp_fernfeld_192k(f_192k)


# Interpolate the first SPL curve to f_192k
interp_currentAmp_192k = interp1d(f3, simulated_spl_all_192k[0], kind='linear', bounds_error=False, fill_value="extrapolate")
currentAmplitude_on_f_192k = interp_currentAmp_192k(f_192k)




# Do smoothing on the new axis
smoothTarget = smooth_spectrum_db(AmplitudeTarget_on_f_192k, f_192k, 1/3)
smoothFernfeld = smooth_spectrum_db(AmplitudeFernfeld_on_f_192k, f_192k, 1/3)
currentAmplitude = currentAmplitude_on_f_192k  # use this from now on



#currentAmplitude = AmplitudeFernfeld_on_f_192k  #Überschreibt current Amplitude so das direkte Messung genommen wird


plt.figure(figsize=(12, 6))
plt.semilogx(f, AmplitudeFernfeld, label='Amplitude Fernfeld')
plt.semilogx(f3, AmplitudeFernfeld_192k, label='Amplitude Fernfeld 192k')
plt.semilogx(f_192k, AmplitudeFernfeld_on_f_192k, label='Amplitude on f 192k')
plt.semilogx(f3, simulated_spl_all_192k[0], label='simulated 192k 0')
plt.semilogx(f_192k, currentAmplitude_on_f_192k, label='Amplitude Fernfeld 192k')
plt.title('First Gain Adjustment: Frequency Response')
plt.xlabel('Frequency (Hz)')
plt.ylabel('Amplitude (V/V)')
plt.legend()
plt.xlim(2000, 20000)
plt.ylim(73,80)
plt.grid(True)
plt.tight_layout()
plt.show(block=False)






# plt.figure(figsize=(10,5))
# plt.plot(f_192k, currentAmplitudeDirectly, '-', label='FernfeldAmp', alpha=0.7)
# plt.plot(f_192k, currentAmplitude, '-', label='simulated[0]', alpha=0.7)
# plt.title('AmplitudeTarget: Original vs. Interpolated')
# plt.xlabel('Frequency [Hz]')
# plt.ylabel('Amplitude [dB]')
# plt.xlim(1000, 20000)
# plt.ylim(50,90)
# plt.legend()
# plt.grid(True)
# plt.tight_layout()
# plt.show()







print(f"f_192k: {f_192k.shape}, smoothTarget: {smoothTarget.shape}, currentAmplitude: {currentAmplitude.shape}")


# [5] ───── Gain Optimization (pre-filtering) ─────
optimizeGainConfigs = [
    {'lowerFreq': 3000, 'upperFreq': 5000},      # Pre-filtering gain alignment
    # Final broad-band gain alignment
    {'lowerFreq': 3000, 'upperFreq': 20000}
]


# [6] ───── Define Filter Stages ─────
iterationsConfig = [
    {'lowerFreq': 10000, 'upperFreq': 20000, 'initialParams': [1, 6500, 2]},
    {'lowerFreq': 4000, 'upperFreq': 20000, 'initialParams': [1, 11500, 1]},
    {'lowerFreq': 4000, 'upperFreq': 21000, 'initialParams': [1, 17000, 2]},
]


optimized_spl_all = []
smooth_optimized_spl_all = []
interpolated_spl_all = []
all_iterations_per_measurement = []
smoothed_spl_all = []
all_iterations_per_measurement = []


currentImpulse = ImpulseResponse_192k[0]

#currentImpulse = FernfeldImpulse_192k #Überschreibt currentImpulse auf Fernfeld dierkt aus Messung kopiert



N = len(currentImpulse)
# zero-pad to next power of two for better freq resolution
n_fft = 2**int(np.ceil(np.log2(N)))
freqs = np.fft.rfftfreq(n_fft, 1/fs)  # positive frequencies only


firstAmp = transformImptoAmpwithFilter(currentImpulse, Transfer_192k, p0=p0, n_fft=n_fft)


plt.figure(figsize=(12, 6))
plt.semilogx(f_192k, firstAmp, label='firstAmp')
plt.semilogx(f3, simulated_spl_all_192k[0], label="simulated[0]")
plt.semilogx(f, AmplitudeFernfeld, label='Amplitude Fernfeld')
plt.title('Long Impulse Responses: Messbox vs Fernfeld (Aligned)')
plt.xlabel('Time (ms)')
plt.ylabel('Amplitude (V/V)')
plt.legend()
plt.xlim(1000, 20000)
plt.ylim(60,100)
plt.grid(True)
plt.tight_layout()
plt.show(block=False)


amp_before = smooth_spectrum_db(firstAmp, f_192k, 1/3)


smoothedCurrent = smooth_spectrum_db(currentAmplitude, f_192k, 1/3)




plt.figure(figsize=(10,5))
plt.semilogx(f3, AmplitudeFernfeld_192k, '-', label='Fernfeld', alpha=0.7)
plt.semilogx(f3, simulated_spl_all_192k[0], label="simulated[0]")
plt.semilogx(f, AmplitudeFernfeld, label='Amplitude Fernfeld')
#plt.semilogx(f3, AmplitudeTarget_192k, '-', label='Target', alpha=0.7)
plt.title('AmplitudeTarget: Original vs. Interpolated')
plt.xlabel('Frequency [Hz]')
plt.ylabel('Amplitude [dB]')
plt.xlim(1000, 20000)
plt.ylim(50,90)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show(block=False)




plt.figure(figsize=(10,5))
plt.plot(f, AmplitudeTarget, 'o-', label='Original (48kHz)', alpha=0.7)
plt.plot(f3, AmplitudeTarget_192k, '-', label='Interpolated (192kHz)', alpha=0.7)
plt.title('AmplitudeTarget: Original vs. Interpolated')
plt.xlabel('Frequency [Hz]')
plt.ylabel('Amplitude [dB]')
plt.xlim(1000, 15000)
plt.ylim(75,80)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show(block=False)


plt.figure(figsize=(10,5))
plt.plot(f, simulated_spl_all[0], 'o-', label='Original (48kHz)', alpha=0.7)
plt.plot(f3, simulated_spl_all_192k[0], '-', label='Interpolated (192kHz)', alpha=0.7)
plt.title('simulated_spl_all[0]: Original vs. Interpolated')
plt.xlabel('Frequency [Hz]')
plt.ylabel('SPL [dB]')
plt.xlim(20, 20000)
plt.ylim(60,90)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show(block=False)




orig_dt = 1/48000
orig_time = np.arange(ImpulseResponse[0].size) * orig_dt

resamp_dt = 1/192000
resamp_time = np.arange(ImpulseResponse_192k[0].size) * resamp_dt

plt.figure(figsize=(10,5))
plt.plot(orig_time*1000, ImpulseResponse[0], 'o-', label='Original (48kHz)', alpha=0.7)
plt.plot(resamp_time*1000, ImpulseResponse_192k[0], '-', label='Resampled (192kHz)', alpha=0.7)
plt.title('Impulse Response: Original vs. Resampled')
plt.xlabel('Time [ms]')
plt.ylabel('Amplitude')
plt.ylim(-500,500)
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show(block=False)


colors = ['r', 'g', 'b']
plt.figure(figsize=(12, 6))

# === User selection: How many entries to process? ===
N_to_use = 6  # Change this to 17 (or any number <= len(ImpulseResponse_192k))

optimized_spl_all = []
smooth_optimized_spl_all = []
all_iterations_per_measurement = []

for idx in range(N_to_use):
    print(f"\n=== Processing Impulse #{idx+4} of {N_to_use+3} ===")
    
    # Extract sample number (assuming measurement number is idx+4, or adjust as needed)
    sample_number = idx + 4  # Adjust this if your sample numbering is different

    # 1. Select current impulse and simulated SPL
    currentImpulse = ImpulseResponse_192k[idx]
    currentAmplitude_on_f_192k = interp1d(
        f3, simulated_spl_all_192k[idx],
        kind='linear', bounds_error=False, fill_value="extrapolate"
    )(f_192k)
    
    # 2. Smooth as before
    smoothedCurrent = smooth_spectrum_db(currentAmplitude_on_f_192k, f_192k, 1/3)
    
    # 3. First gain adjustment
    firstGain, adjustedAmplitude, adjustedImpulse = optimizeGain_short(
        currentAmplitude_on_f_192k, currentImpulse, f_192k,
        **optimizeGainConfigs[0],
        smoothTarget=smoothTarget
    )
    print(f"  ➤ First gain adjustment: {firstGain:.2f} dB")

    smoothed_adjustedAmplitude = smooth_spectrum_db(adjustedAmplitude, f_192k, 1/3 )

    # 4. Filter optimization (iterations)
    optimizedResults = []
    all_impulses = [currentImpulse.copy()]
    currentImpulse_filter = adjustedImpulse

    for j, config in enumerate(iterationsConfig):
        print(f"    🔧 Iteration {j+1}: {config['lowerFreq']}–{config['upperFreq']} Hz")
        params, optimizedAmp, smoothOptimizedAmp, newImpulse = optimizeFilterSimple_DE(
            lowerFreq=config['lowerFreq'],
            upperFreq=config['upperFreq'],
            Transfer=Transfer_192k,
            firstImpulse=currentImpulse_filter,
            smoothTarget=smoothTarget,
            f=f_192k,
            fs=fs,
            p0=p0,
            n_fft=n_fft
        )
        Q, fc, G = params
        print(f"      ➤ Params: Q={Q:.3f}, fc={fc:.1f} Hz, G={G:.2f} dB")
        optimizedResults.append({
            'params': params,
            'smoothed': smoothOptimizedAmp,
            'impulse': newImpulse.copy()
        })
        all_impulses.append(newImpulse.copy())
        currentImpulse_filter = newImpulse.copy()


    #plt.semilogx(f_192k, optimizedResults[idx]['smoothed'], color=colors[idx % len(colors)], linestyle='--', linewidth=2, label=f'Optimized Result #{idx+4}')


    # 5. Final gain adjustment
    finalGain, finalResult, lastImpulse = optimizeGain_short(
        optimizedResults[-1]['smoothed'], currentImpulse_filter, f_192k,
        **optimizeGainConfigs[1],
        smoothTarget=smoothTarget
    )
    print(f"  ➤ Final gain adjustment: {finalGain:.2f} dB")

    #plt.semilogx(f_192k, finalResult, color=colors[idx % len(colors)], linestyle='-', linewidth=2, label=f'final Result #{idx+4}')
    
    Amplitude = optimizedResults[-1]['smoothed']
    reconstructed = Amplitude + finalGain
    difference = finalResult - reconstructed

    print(f"{difference}")
    
    # 6. Collect/store results
    optimized_spl_all.append(finalResult)
    smooth_optimized_spl_all.append(finalResult)
    
    all_iterations_per_measurement.append({
    'originalAmplitude': smoothedCurrent.copy(),
    'afterFirstGain': smoothed_adjustedAmplitude.copy(),
    'afterFinalGain': finalResult.copy(),
    'iterations': optimizedResults.copy()
    })
    
    # 7. Save to database if database_path is provided
    # Note: Tweeter is measured internally and has its own sheet (Driver_Tweeter)
    if database_path is not None:
        try:
            # Convert filter params to dict format
            filters = []
            for result in optimizedResults:
                Q, fc, G = result['params']
                filters.append({'Q': Q, 'fc': fc, 'G': G})
            
            # Save to Tweeter sheet (driver_type='Tweeter' or None will use 'Tweeter')
            tweeter_driver_type = driver_type if driver_type is not None else 'Tweeter'
            
            # Convert numeric SN to unique format if not already in unique format
            if isinstance(sample_number, (int, float)) or (isinstance(sample_number, str) and sample_number.isdigit()):
                # Numeric SN - convert to unique format
                unique_sn = opt_shared.build_unique_sn(tweeter_driver_type, str(int(float(sample_number))))
            elif isinstance(sample_number, str) and "_" in sample_number:
                # Already in unique format
                unique_sn = sample_number
            else:
                # Fallback: try to convert
                unique_sn = opt_shared.build_unique_sn(tweeter_driver_type, str(sample_number))
            
            opt_shared.save_filter_settings_to_database(
                database_path=database_path,
                driver_type=tweeter_driver_type,  # Will create/use Driver_Tweeter sheet
                sample_number=unique_sn,
                gain=(firstGain, finalGain),  # Two gain values
                filters=filters,  # Up to 3 filters
                notes=f"Optimized from impulse measurement #{idx+4} (Tweeter - internal measurement)"
            )
        except Exception as e:
            print(f"⚠️  Warning: Failed to save to database: {e}")

    
    print(f"✅ Done with measurement #{idx+4} | Final Gain: {finalGain:.2f} dB")

# import pickle
# with open(r'C:\Users\Yosip Hylla\Desktop\all_iterations_per_measurement.pkl', 'wb') as f:
#     pickle.dump(all_iterations_per_measurement, f)

# with open(r'C:\Users\Yosip Hylla\Desktop\all_iterations_per_measurement.pkl', 'rb') as f:
#     all_iterations_per_measurement = pickle.load(f)


plt.semilogx(f_192k, smoothTarget, label='smooth Target', color='black')
plt.xlabel("Frequency [Hz]")
plt.ylabel("Amplitude [dB SPL]")
plt.xlim(1000, 20000)
plt.ylim(70, 80)
plt.yticks(np.arange(70, 80, 1))
plt.grid(True, which='both', linestyle=':', linewidth=0.5)
plt.title(f"Final Results for First {N_to_use} Measurements")
plt.legend()
plt.tight_layout()
plt.show(block=False)










# ---- After loop: Save as arrays ----
optimized_spl_all = np.array(optimized_spl_all)
np.save("optimized_spl_all.npy", optimized_spl_all)
print("✔ All optimizations completed and saved.")



np.save("optimized_spl_all.npy", optimized_spl_all)
np.save("f_192k.npy", f_192k)  # Save your frequency axis too!


# Optional: Plot overlay or average results

plt.figure(figsize=(12, 6))
for i, result in enumerate(optimized_spl_all[:3]):
    plt.semilogx(f_192k, result, label=f"Measurement {i+4}")
    
plt.semilogx(f_192k, smoothTarget, 'k--', linewidth=2, label='Target (smoothed)')
plt.xlabel("Frequency [Hz]")
plt.ylabel("Amplitude [dB SPL]")
plt.xlim(1000, 20000)
plt.ylim(70, 80)
plt.yticks(np.arange(70, 80, 1))
plt.grid(True, which='both', linestyle=':', linewidth=0.5)
plt.title(f"Final Results for First {N_to_use} Measurements")
plt.legend()
plt.tight_layout()
plt.show(block=False)


for idx in range(6):  # First 3 measurements
    measurement = all_iterations_per_measurement[idx]
    iterations = measurement['iterations']

    plt.figure(figsize=(10, 5))
    
    # Plot smooth target for reference
    plt.semilogx(f_192k, smoothTarget, label='Smooth Target', color='black', linewidth=1.5)

    # 1. Original (before first gain)
    plt.semilogx(f_192k, measurement['originalAmplitude'], label='Original', linestyle='--', color='gray')

    # 2. After first gain
    plt.semilogx(f_192k, measurement['afterFirstGain'], label='After First Gain', linestyle=':', color='blue')

    # 3–5. Iteration results
    for i, iteration in enumerate(iterations):
        plt.semilogx(f_192k, iteration['smoothed'], label=f'Iteration {i+1}', linestyle='-', alpha=0.8)

    # 6. After final gain
    plt.semilogx(f_192k, measurement['afterFinalGain'], label='After Final Gain', linestyle='-', color='red', linewidth=2)

    # Plot styling
    plt.title(f"All Processing Stages – Measurement #{idx+4}")
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Amplitude [dB SPL]")
    plt.xlim(1000, 20000)
    plt.ylim(70, 80)
    plt.yticks(np.arange(70, 81, 1))
    plt.grid(True, which='both', linestyle=':', linewidth=0.5)
    plt.legend(fontsize=8, loc='best')
    plt.tight_layout()
    plt.show(block=False)



diffCalculated_all = []



targetSmooth = smooth_spectrum_db(AmplitudeTarget_on_f_192k, f_192k, 1/3)
num = optimized_spl_all.shape[0]

for i in range(6):
    optimizedSmooth = smooth_spectrum_db(optimized_spl_all[i], f_192k, 1/3)
    

    diffCalculated = optimizedSmooth - targetSmooth
    diffCalculated_all.append(diffCalculated)



# diffSimulatedVsMeasured =[]

# for i in range(3):
#     diffCalcMeasured = diffCalculated_all[i]-diffMeasured_all[i]
#     diffSimulatedVsMeasured.append(diffCalcMeasured)



diffSimulatedVsMeasured = []

for i in range(6):
    # Interpolator for measured data
    interp_func = interp1d(f, diffMeasured_all[i], kind='linear', bounds_error=False, fill_value='extrapolate')
    
    # Evaluate measured difference at the same frequencies as the calculated data
    diffMeasured_interp = interp_func(f_192k)

    # Now shapes match
    diffCalcMeasured = diffCalculated_all[i] - diffMeasured_interp
    diffSimulatedVsMeasured.append(diffCalcMeasured)



colors = plt.get_cmap('tab10').colors[:3]
color_measured = colors[0]   # usually blue
color_simulated = colors[1]  # usually orange
color_target   = colors[2]   # usually green

smoothFernfeldFiltered = np.zeros_like(AmplitudeFernfeldFiltered)


for i in range(AmplitudeFernfeldFiltered.shape[0]):
    plt.figure(figsize=(10,6))
    smoothFernfeldFiltered[i,:] = smooth_spectrum_db(AmplitudeFernfeldFiltered[i,:], f, 1/3)
    #put in smoothFernfeldFiltered for better comparison
    plt.semilogx(f, smoothFernfeldFiltered[i, :], label=f'smoothed optimiert gemessen Sample{i+4}', color=color_measured, linewidth=2)
    plt.semilogx(f_192k, optimized_spl_all[i, :], label=f'smoothed simuliert Sample{i+4}', color=color_simulated, linewidth=2)
    plt.semilogx(f_192k, smoothTarget, label='Target', color=color_target, linestyle='--', linewidth=2)

    plt.title(f'All Measured Samples – Measurement{i+4} ')
    plt.xlabel("Frequency [Hz]")
    plt.ylabel("Amplitude [dB SPL]")
    plt.xlim(1000, 20000)
    plt.ylim(70, 80)
    plt.yticks(np.arange(70, 80, 1))
    plt.grid(True, which='both', linestyle=':', linewidth=1)
    plt.legend(fontsize=8, loc='best')
    plt.tight_layout()
    plt.show(block=False)



plt.figure(figsize=(12, 6))
plt.semilogx(f_192k,diffSimulatedVsMeasured[0], label='diff Sample04')
plt.semilogx(f_192k,diffSimulatedVsMeasured[1], label='diff Sample05')
plt.semilogx(f_192k,diffSimulatedVsMeasured[2], label='diff Sample06')
plt.semilogx(f_192k,diffSimulatedVsMeasured[3], label='diff Sample07')
plt.semilogx(f_192k,diffSimulatedVsMeasured[4], label='diff Sample08')
plt.semilogx(f_192k,diffSimulatedVsMeasured[5], label='diff Sample09')
plt.axhline(0, color='k', linestyle='--', linewidth=1)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Difference (dB)')
plt.title('Difference target and optimized')
plt.grid(True, which='both', linestyle=':')
plt.xlim(3000, 20000)
plt.ylim(-2, 2)
plt.legend()
plt.tight_layout()
plt.show(block=False)



plt.figure(figsize=(12, 6))
plt.semilogx(f_192k,targetSmooth, label='smoothTarget')
plt.semilogx(f_192k,AmplitudeTarget_on_f_192k, label='unsmoothedTarget')
plt.semilogx(f_192k,optimizedSmooth, label='smoothOptimized')
plt.axhline(0, color='k', linestyle='--', linewidth=1)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Difference (dB)')
plt.title('Difference target and optimized')
plt.grid(True, which='both', linestyle=':')
plt.xlim(1000, 20000)
plt.ylim(65, 85)
plt.legend()
plt.tight_layout()
plt.show(block=False)


plt.figure(figsize=(12, 6))
for i in range(6):    
    plt.semilogx(f_192k, diffCalculated_all[i], label=f'Differenz berechnet sample{i+4}')
    plt.semilogx(f, diffMeasured_all[i], label=f'Differenz gemessen {i+4}')
plt.axhline(0, color='k', linestyle='--', linewidth=1)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Difference (dB)')
plt.title('Difference Between Fernfeld.Filtered and Target (Magnitude Spectrum)')
plt.grid(True, which='both', linestyle=':')
plt.xlim(3000, 20000)
plt.ylim(-2, 2)
plt.legend()
plt.tight_layout()
plt.show(block=False)



plt.figure(figsize=(12, 6))
for i in range(6):    
    plt.semilogx(f, diffMeasured_all[i], label=f'Differenz gemessen sample{i+4}')
    #plt.semilogx(f_192k, diffCalculated_all[i], label=f'Different Berechnet{i+1}')
plt.axhline(0, color='k', linestyle='--', linewidth=1)
plt.xlabel('Frequency (Hz)')
plt.ylabel('Difference (dB)')
plt.title('Difference Between Fernfeld.Filtered and Target (Magnitude Spectrum)')
plt.grid(True, which='both', linestyle=':')
plt.xlim(3000, 20000)
plt.ylim(-2, 2)
plt.legend()
plt.tight_layout()
plt.show(block=False)




# ### ======== First Gain ========= ###

# print("Running optimizeGain before iterations...")

# firstGain, adjustedAmplitude, adjustedImpulse = optimizeGain_short(
#     currentAmplitude, currentImpulse, f_192k,
#     **optimizeGainConfigs[0],
#     smoothTarget=smoothTarget
# )


# print("✅ Gain adjustment:", firstGain)


# amp_after_first_gain = smooth_spectrum_db(adjustedAmplitude,f_192k, 1/3)
# adjustedAMP = transformImptoAmpwithFilter(adjustedImpulse, Transfer_192k, p0=p0,n_fft=n_fft)


# plt.figure(figsize=(12, 6))
# plt.semilogx(f_192k, adjustedAMP, label='Reconstructed (with filter)')
# plt.semilogx(f_192k, amp_after_first_gain, label='Smoothed SPL after gain')
# plt.title('First Gain Adjustment: Frequency Response')
# plt.xlabel('Frequency (Hz)')
# plt.ylabel('Amplitude (V/V)')
# plt.legend()
# plt.xlim(1000, 20000)
# plt.ylim(65,90)
# plt.grid(True)
# plt.tight_layout()
# plt.show(block=False)


# optimizedResults = []
# all_impulses = [currentImpulse.copy()]   # Save the original

# currentImpulse = adjustedImpulse





# ### ======== Optimization ========= ###

# for j, config in enumerate(iterationsConfig):
#     print(f"  🔧 Iteration {
#           j+1}: {config['lowerFreq']}–{config['upperFreq']} Hz")
#     params, optimizedAmp, smoothOptimizedAmp, newImpulse = optimizeFilterSimple_DE(
#         lowerFreq=config['lowerFreq'],
#         upperFreq=config['upperFreq'],
#         Transfer=Transfer_192k,           # Only if your function really needs it; else remove
#         firstImpulse=currentImpulse,
#         smoothTarget=smoothTarget,
#         f=f_192k,
#         fs=fs,
#         p0=p0,
#         #initialParams=config['initialParams'],
#         n_fft=n_fft
#     )

#     Q, fc, G = params
#     print(f"    ➤ Filter Parameters for Iteration {j+1}:")
#     print(f"       Q = {Q:.3f}, fc = {fc:.1f} Hz, Gain = {G:.2f} dB")
   

#     # Save results
#     optimizedResults.append({
#         'params': params,
#         'smoothed': smoothOptimizedAmp,
#         'impulse': newImpulse.copy()
#     })
#     all_impulses.append(newImpulse.copy())

#     # Set up for next iteration
#     currentImpulse = newImpulse.copy()


# amp_after_filters = optimizedResults[-1]['smoothed'] 






# fs = 192000  # Sampling frequency
# w, _ = freqz([1], [1], worN=4096, fs=fs)  # Precompute freq axis

# plt.figure(figsize=(10, 5))
# for idx, result in enumerate(optimizedResults):
#     Q, fc, G = result['params']
#     b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
#     w, h = freqz(b, a, worN=4096, fs=fs)
#     plt.semilogx(w, 20 * np.log10(np.abs(h)), label=f'Filter {idx+1}: fc={fc:.0f}Hz, Q={Q:.2f}, G={G:.2f}dB')

# plt.xlabel('Frequency [Hz]')
# plt.ylabel('Magnitude [dB]')
# plt.title('Magnitude Response of Each Optimized Filter')
# plt.grid(True, which='both', ls=':', lw=0.5)
# plt.legend()
# plt.xlim(100, 20000)
# plt.ylim(-2, 5)
# plt.tight_layout()
# plt.show()



# test_filter_Q_accuracy(optimizedResults)







# ### ======== 2nd Gain adjustment ========= ###


# # 10. Final Gain auf letztes Ergebnis
# finalGain, finalResult, lastImpulse = optimizeGain_short(
#     optimizedResults[-1]['smoothed'], currentImpulse, f_192k,
#     **optimizeGainConfigs[1],
#     smoothTarget=smoothTarget
# )
# print(f"✅ Final Gain: {finalGain:.2f} dB")




# # 11. Ergebnisse speichern
# optimized_spl_all.append(finalResult)
# smooth_optimized_spl_all.append(finalResult)
# all_iterations_per_measurement.append(optimizedResults.copy())

# print(f"✅ Optimierung abgeschlossen für Messung #1 | Final Gain: {
#       finalGain:.2f} dB")

# # Nur 2 Iterationen zum Testen

# # 12. Arrays speichern
# optimized_spl_all = np.array(optimized_spl_all)
# np.save("optimized_spl_all.npy", optimized_spl_all)


# print("✔ Alle Optimierungen abgeschlossen und gespeichert.")




# amp_final = finalResult



# # Assemble as a single 2D array for tracking
# all_amplitudes = np.vstack([
#     amp_before,
#     amp_after_first_gain,
#     amp_after_filters,
#     amp_final
# ])

# stage_labels = [
#     "Before gain/filters",
#     "After first gain",
#     "After all filters (pre-final gain)",
#     "After final gain"
# ]




### ======== Plotting ========= ###





# plt.figure(figsize=(12, 6))
# for i, result in enumerate(optimizedResults):
#     # Use plot instead of semilogx for marker/markevery
#     plt.plot(f_192k, result['smoothed'], label=f'Iteration {i+1}')
# plt.semilogx(f_192k, smoothTarget, 'k--', linewidth=2, label='Target (smoothed)')
# #plt.semilogx(f_192k, amp_after_first_gain, linewidth=2, label='after First Gain')
# plt.xscale('log')
# plt.xticks([20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000],
#             ['20', '50', '100', '200', '500', '1k', '2k', '5k', '10k', '20k'])
# plt.xlim(1000, 20000)
# plt.ylim(65, 85)
# plt.grid(True, which='both', linestyle=':', linewidth=0.5)
# plt.legend()
# plt.tight_layout()
# plt.show()




# plt.figure(figsize=(12,6))
# for i, amp in enumerate(all_amplitudes):
#     plt.semilogx(f_192k, amp, label=stage_labels[i])
# plt.semilogx(f_192k, smoothTarget, 'k--', linewidth=2, label='Target (smoothed)')
# plt.legend()
# plt.xlabel("Frequency [Hz]")
# plt.ylabel("Amplitude [dB SPL]")
# plt.xlim(1000, 20000)
# plt.ylim(70, 80)
# plt.grid(True, which='both', linestyle=':', linewidth=0.5)
# plt.title("Frequency Response at Each Main Stage")
# plt.tight_layout()
# plt.show()


# ### ======== Testing IIR Coefficients ========= ###

# fs = 192000

# Q, fc, G = 1.5, 1000, 4  # Put in your optimizer output here
# b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
# w, h = freqz(b, a, worN=4096, fs=fs)

# b2,a2 = calculateIIRCoefficients((Q), fc, G, fs)

# plt.figure()
# plt.semilogx(w, 20*np.log10(abs(h)))
# plt.xlabel('Frequency [Hz]')
# plt.ylabel('dB')
# plt.xlim(20,20000)
# plt.title(f'Peaking EQ: Q={Q}, fc={fc}Hz, G={G}dB, fs={fs}Hz')
# plt.grid()
# plt.show()


def measure_filter_Q(Q, fc, G, fs, verbose=True):
    b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
    if verbose:
        print(f" Filter coefficients:")
        print(f"  b = {b}")
        print(f"  a = {a}")

    #b_online = np.array([1.0411567805572417, -1.85196437729555, 0.8761378262248333])
    #a_online = np.array([1.0, -1.85196437729555, 0.917294606782075])
    
    w, h = freqz(b, a, worN=16384, fs=fs)
    magnitude = 20 * np.log10(np.abs(h))
    peak_db = np.max(magnitude)
    center_idx = np.argmax(magnitude)
    fc_measured = w[center_idx]

    minus3db = peak_db - 3
    idx_lo = np.where(magnitude[:center_idx] <= minus3db)[0]
    if len(idx_lo) == 0:
        if verbose: print("  No -3dB point below center found.")
        return None
    f_lo = w[idx_lo[-1]]

    idx_hi = np.where(magnitude[center_idx:] <= minus3db)[0]
    if len(idx_hi) == 0:
        if verbose: print("  No -3dB point above center found.")
        return None
    f_hi = w[center_idx + idx_hi[0]]
    
    bw = f_hi - f_lo
    #bw_oct = np.log2(f_hi / f_lo)  # <--- Bandwidth in octaves
    #Q_measured = 1 / (2 * np.sinh(np.log(2) / 2 * bw_oct))
    Q_measured = fc_measured / bw

    if verbose:
        print(f"Input: Q={Q:.3f}, fc={fc:.1f} Hz, G={G:.2f} dB")
        print(f"Measured Q: {Q_measured:.3f}, Center: {fc_measured:.1f} Hz, BW (oct): {bw:.3f} Hz")
        print(f"Relative Q error: {100 * abs(Q - Q_measured)/Q:.2f}%")

    return Q_measured



# def measure_filter_Q(Q, fc, G, fs=48000, verbose=True):
#     # Create the filter
#     b, a = calculateIIRCoefficients(Q, fc, G, fs)
#     # Frequency response
#     w, h = freqz(b, a, worN=16384, fs=fs)
#     magnitude = 20 * np.log10(np.abs(h))
#     peak_db = np.max(magnitude)
#     center_idx = np.argmax(magnitude)
#     fc_measured = w[center_idx]

#     # Find -3dB points
#     delta_db = 3
#     minus3db = peak_db - delta_db

#     # Low side
#     idx_lo = np.where(magnitude[:center_idx] <= minus3db)[0]
#     if len(idx_lo) == 0:
#         if verbose: print("  No -3dB point below center found.")
#         return None
#     f_lo = w[idx_lo[-1]]

#     # High side
#     idx_hi = np.where(magnitude[center_idx:] <= minus3db)[0]
#     if len(idx_hi) == 0:
#         if verbose: print("  No -3dB point above center found.")
#         return None
#     f_hi = w[center_idx + idx_hi[0]]

#     bw = f_hi - f_lo
#     #Q_measured = fc_measured / bw
#     Q_measured = 1 / (2 * np.sinh(np.log(2) / 2 * bw))

#     if verbose:
#         print(f"Input: Q={Q:.3f}, fc={fc:.1f} Hz, G={G:.2f} dB")
#         print(f"Measured Q: {Q_measured:.3f}, Center: {fc_measured:.1f} Hz, BW: {bw:.1f} Hz")
#         print(f"Relative Q error: {100 * abs(Q - Q_measured)/Q:.2f}%")

#     return Q_measured

# --- Example usage ---

fs = 192000
Q = 3
fc = 10000
G = 4

measure_filter_Q(Q, fc, G, fs)

fs = 192000
Q, fc, G = 4, 8000, 4
b, a = peaking_eq_biquad_constQ(Q, fc, G, fs)
w, h = freqz(b, a, worN=4096, fs=fs)
import matplotlib.pyplot as plt
plt.figure()
plt.semilogx(w, 20 * np.log10(np.abs(h)))
plt.xlabel('Frequency [Hz]')
plt.ylabel('dB')
plt.xlim(20, 20000)
plt.ylim(0,10)
plt.title(f'Peaking EQ: Q={Q}, fc={fc}Hz, G={G}dB, fs={fs}Hz')
plt.grid()
plt.show(block=False)

# fs = 192000
# fc = 10000    # 10 kHz center
# Q = 2.0
# GdB = 3.0

# b, a = butterworth_bell_biquad(fc, Q, GdB, fs)
# print("b coefficients:", b)
# print("a coefficients:", a)


plt.show()

