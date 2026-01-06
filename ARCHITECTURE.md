# AutomatedEQs Project Architecture

## 1. Project Overview

### Purpose
The AutomatedEQs project is an automated equalization (EQ) optimization system for speaker drivers. It optimizes the frequency response of individual drivers (woofers, mid-range, tweeter) and full speaker systems to achieve target frequency response characteristics.

### Main Goals
- **Individual Driver Optimization**: Optimize gain and/or filters for each driver type (001-004, Tweeter) to match target frequency responses
- **Transfer Function Application**: Convert supplier measurements to in-house installed measurements using transfer functions
- **Database Management**: Store and retrieve optimized filter settings and gain values for production use
- **Full Speaker Integration**: Combine optimized drivers for complete speaker system optimization

### Key Technologies
- **Python 3.x**: Core programming language
- **NumPy**: Numerical computations and array operations
- **SciPy**: Signal processing, optimization algorithms (differential evolution, minimization)
- **pandas**: Data manipulation and Excel file handling
- **openpyxl**: Excel file read/write operations
- **tkinter**: GUI for database search interface
- **matplotlib**: Visualization and plotting

---

## 2. System Architecture Overview

### High-Level Data Flow

```
Supplier Measurements (Excel/TXT)
    ↓
[Optional: Transfer Function Application]
    ↓
Frequency Response Interpolation
    ↓
Target Function Generation
    ↓
Optimization (Gain/Filters)
    ↓
Database Storage (Excel)
    ↓
Search & Retrieval (GUI/CLI)
```

### Three Main Workflows

1. **Supplier Measurement Processing**
   - Read supplier Excel files or Klippel TXT files
   - Extract frequency response data for specific sample numbers
   - Interpolate to high-resolution frequency grids

2. **Transfer Function Calculation**
   - Calculate transfer functions from in-house vs supplier measurements
   - Apply transfer functions to convert supplier measurements to in-house equivalents
   - Store and load transfer functions for reuse

3. **Driver Optimization and Database Storage**
   - Optimize gain (woofers/mid-range) or filters + gain (tweeter)
   - Save optimized settings to Excel database
   - Search and retrieve settings by Driver Type and Serial Number

---

## 3. Core Modules

### 3.1 Shared/Utility Modules

#### `optimizer_shared.py` (1,115 lines)
**Purpose**: Core optimization functions, database operations, and signal processing utilities

**Key Functions**:
- `smooth_spectrum_db()`: Fast fractional-octave smoothing for frequency response
- `peaking_eq_biquad_constQ()`: Calculate biquad filter coefficients for peaking EQ
- `optimizeGain_short()`: Optimize scalar gain to align measurements with target
- `optimizeFilterSimple_DE()`: Optimize peaking EQ filter using differential evolution
- `read_klippel_frequency_response()`: Read Klippel TXT frequency response files
- `read_supplier_excel_spl()`: Read SPL data from supplier Excel files
- `read_supplier_excel_spl_multiple_samples()`: Read multiple samples from Excel
- `interpolate_to_high_resolution()`: Interpolate sparse data to high-res frequency grid
- `save_filter_settings_to_database()`: Save optimized settings to Excel database
- `load_filter_settings_from_database()`: Load settings from database
- `build_unique_sn()`: Generate unique serial number format (PartName_PO-Number_BatchSerialNumber)

**Database Operations**:
- Excel-based storage with one sheet per driver type
- Automatic sheet creation with proper column structure
- Support for both gain-only (woofers/mid) and filter+gain (tweeter) formats
- Unique SN format support for production tracking

#### `driver_configs.py` (210 lines)
**Purpose**: Driver-specific configurations and target function generation

**Key Components**:
- `DRIVER_CONFIGS`: Configuration dictionary for tweeter, mid, and woofer
  - Frequency ranges
  - Filter bounds (Q, G)
  - Optimization bands
  - Gain optimization ranges
  - Target function specifications
- `DRIVER_TARGET_CONFIGS`: Target function configs for each driver code (001-004, Tweeter)
- `get_driver_config()`: Retrieve configuration for a driver type
- `create_target_function()`: Generate target frequency response for a driver code

**Driver Configurations**:
- **Tweeter**: 1-20 kHz range, flat 75 dB target, uses impulse response
- **Mid-Range**: 150-6 kHz range, tilted target (72→68 dB), frequency response only
- **Woofer**: 30-1.5 kHz range, flat 70 dB target, frequency response only

#### `globals_shared.py` (23 lines)
**Purpose**: Shared global variables for tweeter optimization pipeline

**Variables**:
- `f`, `f_192k`: Frequency arrays
- `AmplitudeTarget`, `target_192k`: Target amplitude arrays
- `AmplitudeFernfeld`, `fernfeld_192k`: Fernfeld (far-field) measurements
- `impulseResponse`: Impulse response data
- `Transfer`: Transfer function
- Various intermediate processing arrays

#### `transfer_functions.py` (377 lines)
**Purpose**: Transfer function calculation and application framework

**Key Functions**:
- `calculate_transfer_function()`: Calculate transfer function from pressure arrays
- `calculate_transfer_function_from_frequency_response()`: Calculate from dB SPL data
- `apply_transfer_function()`: Apply transfer function to supplier measurements
- `interpolate_transfer_function()`: Interpolate transfer function to target frequency grid
- `load_transfer_function()`: Load transfer function from file (pickle format)
- `save_transfer_function()`: Save transfer function to file
- `get_transfer_function_path()`: Get standard path for transfer function files

**Transfer Function Concept**:
- Transfer = In-House Installed / Supplier Measurement
- Converts supplier measurements to in-house installed equivalents
- Enables optimization based on actual installed performance

### 3.2 Driver Optimization Modules

#### `Optimization_Woofer.py`
**Purpose**: Woofer optimization (drivers 002, 003, 004) - gain only

**Key Features**:
- Reads Klippel TXT files or supplier Excel files
- Applies transfer function (optional) to convert supplier to in-house measurements
- Optimizes scalar gain to match target frequency response
- Supports multiple driver types: 002 (Type05), 003 (Type07), 004 (Type20)
- Saves gain values to database (gain-only format)
- Generates visualization plots

**Optimization Process**:
1. Load measurements from directory or Excel file
2. Apply transfer function if provided
3. Interpolate to high-resolution frequency grid
4. Generate target function (flat, driver-specific level)
5. Optimize gain using `optimizeGain_short()`
6. Save results to database and output directory

#### `Optimization_Mid.py`
**Purpose**: Mid-range optimization (driver 001) - filters + gain

**Key Features**:
- Similar to woofer but uses 3 parametric EQ filters during optimization
- Only saves final gain to database (not filter parameters)
- Uses tilted target function (72 dB at 150 Hz → 68 dB at 6 kHz)
- Applies transfer function (optional)
- Frequency range: 150-6000 Hz

**Optimization Process**:
1. Load measurements
2. Apply transfer function if provided
3. Interpolate to high-resolution grid
4. Generate tilted target function
5. Optimize 3 peaking EQ filters sequentially
6. Optimize final gain
7. Save gain value to database

#### `Optimization_fasterExecution_V4.py` (1,474 lines)
**Purpose**: Tweeter optimization with filters and gains

**Key Features**:
- Uses impulse response data (not frequency response)
- Optimizes up to 3 peaking EQ filters
- Two-stage gain optimization (pre-filtering and post-filtering)
- Uses `globals_shared` for data sharing
- Saves filters + gains to database (tweeter-specific format)
- High-resolution processing (192 kHz sampling rate)

**Optimization Process**:
1. Load impulse response data
2. Apply transfer function (Fernfeld/Messbox)
3. Optimize first gain (pre-filtering alignment)
4. Optimize 3 filters sequentially using differential evolution
5. Optimize final gain (post-filtering alignment)
6. Save filters and gains to database

**Filter Format**:
- Up to 3 filters: Filter1_Q, Filter1_fc, Filter1_G, Filter2_*, Filter3_*
- Two gain values: Gain_1 (pre-filtering), Gain_2 (post-filtering)

#### `Optimization_FullSpeaker.py`
**Purpose**: Full speaker optimization combining all drivers

**Key Features**:
- Orchestrates optimization of woofer, mid-range, and tweeter
- Combines results from all three drivers
- Generates full speaker frequency response
- Saves combined results and summary

**Current Status**:
- Framework in place
- Tweeter optimization runs separately (uses existing pipeline)
- Woofer and mid-range optimization integrated
- Full integration pending

### 3.3 Data Processing Modules

#### `process_clio_measurements.py` (306 lines)
**Purpose**: Process Clio measurement files

**Key Functions**:
- `read_clio_frequency_response()`: Read Clio measurement files
- `save_formatted_file()`: Save processed measurements in standard format
- Handles Clio-specific file formats and converts to standard frequency response format

#### `calculate_transfer_functions.py`
**Purpose**: Calculate transfer functions from measurement files

**Key Functions**:
- `calculate_woofer_transfer_function_from_files()`: Calculate woofer transfer function
- `calculate_mid_transfer_function_from_files()`: Calculate mid-range transfer function
- Reads in-house installed measurements and supplier measurements
- Computes and saves transfer functions

**Status**: Placeholder structure - to be fully implemented when in-house measurements are available

#### `calculate_transfer_sn505.py` (1,713 lines)
**Purpose**: Transfer function calculation for specific driver (SN505)

**Key Features**:
- Comprehensive transfer function calculation workflow
- Supports both impulse response and Clio measurement methods
- Calculates transfer functions for woofer and tweeter
- Integrates with optimization pipeline
- Handles various measurement file formats

#### `generate_supplier_samples.py` (116 lines)
**Purpose**: Extract random samples from supplier Excel files

**Key Features**:
- Extracts 5 random samples per driver (001-004) from supplier Excel files
- Computes mean SPL as gain metric
- Saves to database with timestamped filename
- Configurable paths (network vs travel laptop)
- Uses `optimizer_shared.read_supplier_excel_spl_multiple_samples()`

**Configuration**:
- `USE_TRAVEL_LAPTOP_PATHS`: Switch between network and local paths
- `SUPPLIER_DIR`: Directory containing supplier Excel files
- `DATA_DIR`: Output database directory

### 3.4 Database & Search Modules

#### `search_database_gui.py` (202 lines)
**Purpose**: GUI for searching database by Driver Type and Serial Number

**Key Features**:
- Tkinter-based graphical interface
- Speaker type selection (Type 05, 07, 20, 30)
- Dynamic SN input fields based on speaker configuration
- Supports unique SN format: `PartName_PO-Number_BatchSerialNumber`
- Displays search results with gain and filter values
- Configurable paths (network vs travel laptop)

**Speaker Configurations**:
- **Type 05**: Woofer (002) + Tweeter
- **Type 07**: Woofer (003) + Tweeter
- **Type 20**: Woofer (004) + Mid (001) + Tweeter
- **Type 30**: WooferA (004) + WooferB (004) + Mid (001) + Tweeter

**Search Process**:
1. User selects speaker type
2. Enters SNs for each driver
3. System searches appropriate database sheet
4. Displays matching entries with all parameters

#### `search_database.py`
**Purpose**: Command-line database search utility

**Key Features**:
- Similar functionality to GUI but command-line interface
- Useful for scripting and automation
- Same search logic as GUI version

#### `inspect_supplier_db.py`
**Purpose**: Database inspection utilities

**Key Features**:
- Inspect database structure
- View database contents
- Debugging and validation tools

#### `run_auto_gain.py`
**Purpose**: Automated gain computation for drivers

**Key Features**:
- Picks random samples from supplier Excel files
- Runs optimizer flow (gain-only)
- Saves gains to shared Excel database
- Supports drivers 001-004
- Configurable number of samples per driver

### 3.5 Visualization & Testing Modules

#### `plot_all_targets.py`
**Purpose**: Plot target functions for all driver types

**Key Features**:
- Visualizes target frequency responses
- Compares different driver target functions
- Useful for validation and documentation

#### `plot_impulse_responses_simple.py`
**Purpose**: Plot impulse responses

**Key Features**:
- Visualizes impulse response data
- Useful for tweeter optimization debugging
- Time-domain analysis

#### `test_plot_exists.py`
**Purpose**: Testing utilities

**Key Features**:
- Test plotting functionality
- Validation scripts
- Development tools

---

## 4. Database Architecture

### Excel-Based Database Structure

**File Format**: Excel (.xlsx) files with timestamped names
- Format: `supplier_samples_database_YYYYMMDD_HHMMSS.xlsx`
- Location: Configurable (network path or local path)

### Sheet Organization

One sheet per driver type:

1. **`Driver_001`**: Mid-range (3-way speaker)
   - Columns: `SN`, `Driver_Type`, `Gain`, `Date_Optimized`, `Notes`
   - Data: Gain only (filters used during optimization but not saved)

2. **`Driver_002`**: Woofer Type05 (5 inch)
   - Columns: `SN`, `Driver_Type`, `Gain`, `Date_Optimized`, `Notes`
   - Data: Gain only

3. **`Driver_003`**: Woofer Type07 (7 inch)
   - Columns: `SN`, `Driver_Type`, `Gain`, `Date_Optimized`, `Notes`
   - Data: Gain only

4. **`Driver_004`**: Woofer Type20 (3-way)
   - Columns: `SN`, `Driver_Type`, `Gain`, `Date_Optimized`, `Notes`
   - Data: Gain only

5. **`Driver_Tweeter`**: Tweeter (internal measurements)
   - Columns: `SN`, `Driver_Type`, `Gain_1`, `Filter1_Q`, `Filter1_fc`, `Filter1_G`, `Filter2_Q`, `Filter2_fc`, `Filter2_G`, `Filter3_Q`, `Filter3_fc`, `Filter3_G`, `Gain_2`, `Date_Optimized`, `Notes`
   - Data: Filters (up to 3) + 2 gain adjustments

### Data Schema Details

#### Woofer/Mid-Range Schema (Gain Only)
```
SN: str                    # Serial number (unique format or numeric)
Driver_Type: str           # '001', '002', '003', or '004'
Gain: float                # Optimized gain in dB
Date_Optimized: datetime   # Timestamp of optimization
Notes: str                 # Optional notes
```

#### Tweeter Schema (Filters + Gains)
```
SN: str                    # Serial number (unique format or numeric)
Driver_Type: str           # 'Tweeter'
Gain_1: float              # Pre-filtering gain in dB
Filter1_Q: float           # Filter 1 Q factor
Filter1_fc: float          # Filter 1 center frequency (Hz)
Filter1_G: float           # Filter 1 gain (dB)
Filter2_Q: float           # Filter 2 Q factor (optional)
Filter2_fc: float          # Filter 2 center frequency (Hz) (optional)
Filter2_G: float           # Filter 2 gain (dB) (optional)
Filter3_Q: float           # Filter 3 Q factor (optional)
Filter3_fc: float          # Filter 3 center frequency (Hz) (optional)
Filter3_G: float           # Filter 3 gain (dB) (optional)
Gain_2: float              # Post-filtering gain in dB
Date_Optimized: datetime   # Timestamp of optimization
Notes: str                 # Optional notes
```

### Path Configuration System

**Network Paths (Default)**:
- Database: `\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data`
- Supplier Files: `\\ds415play\HEDD\Entwicklung\HEDD QM\QM nach Supplier\Zvox\MP 202308`

**Travel Laptop Paths**:
- Database: `F:\CursorData\Data`
- Supplier Files: `F:\CursorData\MP 202308`

**Configuration Flag**: `USE_TRAVEL_LAPTOP_PATHS` (boolean)
- Set to `True` for travel laptop
- Set to `False` for network paths
- Implemented in: `search_database_gui.py`, `generate_supplier_samples.py`

### Unique Serial Number Format

**Format**: `PartName_PO-Number_BatchSerialNumber`

**Example**: `Driver001_PO12345_00123`

**Purpose**: Production tracking with part name, purchase order, and batch serial number

**Implementation**: `optimizer_shared.build_unique_sn(driver_type, sample_number)`

---

## 5. Data Flow

### Main Optimization Workflow

```
1. Input: Supplier Measurements
   ├─ Excel files (supplier format)
   └─ Klippel TXT files
   
2. [Optional] Transfer Function Application
   ├─ Load transfer function
   ├─ Interpolate to measurement frequency grid
   └─ Apply: in_house = supplier * transfer_function
   
3. Frequency Response Processing
   ├─ Interpolate to high-resolution frequency grid
   ├─ Remove NaN values
   └─ Smooth spectrum (fractional-octave)
   
4. Target Function Generation
   ├─ Get driver configuration
   ├─ Generate target (flat or tilted)
   └─ Interpolate to same frequency grid
   
5. Optimization
   ├─ Woofer/Mid: Optimize gain only
   └─ Tweeter: Optimize filters + gains
   
6. Database Storage
   ├─ Format data according to driver type
   ├─ Check for existing SN (update or append)
   └─ Save to Excel database
   
7. Output
   ├─ Database entry
   ├─ Visualization plots
   └─ Results summary
```

### Search and Retrieval Workflow

```
1. User Input
   ├─ Speaker type selection
   └─ Serial number(s) entry
   
2. Database Lookup
   ├─ Determine driver types from speaker config
   ├─ Resolve sheet names (Driver_001, Driver_002, etc.)
   ├─ Load appropriate database file (latest timestamp)
   └─ Search by SN (normalized string comparison)
   
3. Results Display
   ├─ Format gain/filter values
   ├─ Display in GUI or CLI
   └─ Handle "not found" cases
```

### Transfer Function Calculation Workflow

```
1. Input: Two Measurements
   ├─ In-house installed measurement
   └─ Supplier measurement
   
2. Preprocessing
   ├─ Convert dB SPL to linear pressure
   ├─ Find common frequency range
   └─ Interpolate to common frequency grid
   
3. Calculation
   └─ Transfer = in_house_pressure / supplier_pressure
   
4. Storage
   ├─ Save as pickle file
   └─ Store metadata (driver type, date, etc.)
   
5. Application (during optimization)
   ├─ Load transfer function
   ├─ Interpolate to measurement frequency grid
   └─ Apply: in_house = supplier * transfer
```

---

## 6. Driver Types & Configurations

### Driver 001: Mid-Range (3-way speaker)

**Measurement Source**: Supplier (external)
- **Frequency Range**: 150-6000 Hz
- **Target Function**: Tilted (72 dB @ 150 Hz → 68 dB @ 6 kHz)
- **Optimization**: 3 peaking EQ filters + final gain
- **Database Storage**: Gain only (filters not saved)
- **Optimization Script**: `Optimization_Mid.py`
- **Transfer Function**: Optional (supports conversion to in-house measurements)

### Driver 002: Woofer Type05 (5 inch)

**Measurement Source**: Supplier (external)
- **Frequency Range**: 30-1500 Hz
- **Target Function**: Flat 70 dB SPL
- **Optimization**: Gain only
- **Database Storage**: Gain only
- **Optimization Script**: `Optimization_Woofer.py` (with `driver_type='002'`)
- **Transfer Function**: Optional

### Driver 003: Woofer Type07 (7 inch)

**Measurement Source**: Supplier (external)
- **Frequency Range**: 30-1500 Hz
- **Target Function**: Flat 68 dB SPL (slightly lower than Type05)
- **Optimization**: Gain only
- **Database Storage**: Gain only
- **Optimization Script**: `Optimization_Woofer.py` (with `driver_type='003'`)
- **Transfer Function**: Optional

### Driver 004: Woofer Type20 (3-way)

**Measurement Source**: Supplier (external)
- **Frequency Range**: 30-1500 Hz
- **Target Function**: Flat 71 dB SPL (slightly higher for 3-way system)
- **Optimization**: Gain only
- **Database Storage**: Gain only
- **Optimization Script**: `Optimization_Woofer.py` (with `driver_type='004'`)
- **Transfer Function**: Optional

### Driver Tweeter: Tweeter (Internal Measurements)

**Measurement Source**: Internal (not supplier-measured)
- **Frequency Range**: 1000-20000 Hz
- **Target Function**: Flat 75 dB SPL
- **Optimization**: Up to 3 peaking EQ filters + 2 gain adjustments
- **Database Storage**: Filters + Gains (full parameter set)
- **Optimization Script**: `Optimization_fasterExecution_V4.py`
- **Data Format**: Impulse response (not frequency response)
- **Transfer Function**: Uses Fernfeld/Messbox transfer (built into optimization)

### Speaker Configurations

**Type 05** (2-way):
- Woofer: Driver 002
- Tweeter: Driver Tweeter

**Type 07** (2-way):
- Woofer: Driver 003
- Tweeter: Driver Tweeter

**Type 20** (3-way):
- Woofer: Driver 004
- Mid: Driver 001
- Tweeter: Driver Tweeter

**Type 30** (3-way with dual woofers):
- WooferA: Driver 004
- WooferB: Driver 004
- Mid: Driver 001
- Tweeter: Driver Tweeter

---

## 7. Key Algorithms

### Gain Optimization

**Algorithm**: `optimizeGain_short()` in `optimizer_shared.py`

**Process**:
1. Create frequency mask for optimization range
2. Calculate error: `error = ||(measured + G) - target||`
3. Use `scipy.optimize.minimize` with 'L-BFGS-B' method
4. Optimize scalar gain G to minimize error

**Parameters**:
- `Amplitude`: Measured frequency response (dB SPL)
- `freqs`: Frequency axis (Hz)
- `lowerFreq`, `upperFreq`: Optimization frequency range
- `smoothTarget`: Smoothed target function (dB SPL)

**Output**: Optimized gain value (dB)

### Filter Optimization (Peaking EQ Biquad)

**Algorithm**: `optimizeFilterSimple_DE()` in `optimizer_shared.py`

**Process**:
1. Define filter parameter bounds:
   - Q: 0.01 to 3
   - fc: lowerFreq to upperFreq
   - G: -12 to +12 dB
2. Cost function:
   - Design biquad filter from parameters
   - Apply filter to impulse response (time domain)
   - Transform to frequency domain (FFT)
   - Apply transfer function (if applicable)
   - Calculate error vs target in frequency band
3. Use Differential Evolution (global optimizer)
4. Polish result with local optimization

**Filter Design**: `peaking_eq_biquad_constQ()`
- Constant-Q peaking EQ biquad filter
- Calculates biquad coefficients (b0, b1, b2, a0, a1, a2)
- Uses standard biquad formula with constant Q design

**Parameters**:
- `Q`: Quality factor
- `fc`: Center frequency (Hz)
- `G`: Gain (dB)
- `fs`: Sampling frequency (Hz)

**Output**: Optimized filter parameters (Q, fc, G)

### Transfer Function Calculation

**Algorithm**: `calculate_transfer_function_from_frequency_response()`

**Process**:
1. Convert dB SPL to linear pressure: `pressure = p0 * 10^(dB/20)`
2. Find common frequency range between measurements
3. Interpolate both measurements to common frequency grid
4. Calculate transfer: `H = in_house_pressure / supplier_pressure`
5. Handle division by zero (set to NaN)

**Application**: `apply_transfer_function()`
1. Interpolate transfer function to supplier frequency grid
2. Apply: `in_house_pressure = supplier_pressure * transfer`
3. Convert back to dB SPL: `dB = 20*log10(pressure/p0)`

### Frequency Response Smoothing

**Algorithm**: `smooth_spectrum_db()` in `optimizer_shared.py`

**Process**:
1. Fast fractional-octave smoothing (vectorized)
2. For each frequency point:
   - Calculate log-frequency bandwidth: `bandwidth = log(2) * smoothing_fraction`
   - Find frequency window: `[f - bandwidth/2, f + bandwidth/2]`
   - Calculate mean amplitude in window
3. Default smoothing fraction: 1/3 octave

**Purpose**: Reduce measurement noise while preserving frequency response characteristics

---

## 8. Current Implementation Status

### Completed Features

✅ **Core Optimization Pipeline**
- Woofer optimization (gain only) for drivers 002, 003, 004
- Mid-range optimization (filters + gain) for driver 001
- Tweeter optimization (filters + gains) with impulse response
- Database storage and retrieval system
- Transfer function framework (calculation and application)

✅ **Database System**
- Excel-based database with multiple sheets
- Support for gain-only and filter+gain formats
- Unique SN format for production tracking
- Automatic sheet creation and management
- Search functionality (GUI and CLI)

✅ **Configuration System**
- Path switching (network vs travel laptop)
- Driver-specific configurations
- Target function generation
- Flexible parameter settings

✅ **Data Processing**
- Supplier Excel file reading
- Klippel TXT file reading
- Frequency response interpolation
- Clio measurement processing
- Sample extraction from supplier files

✅ **User Interfaces**
- GUI for database search (`search_database_gui.py`)
- Command-line search utility
- Visualization tools

### Configuration System (Path Switching)

**Implemented In**:
- `search_database_gui.py`: Database path configuration
- `generate_supplier_samples.py`: Supplier directory and database path configuration

**Usage**:
```python
USE_TRAVEL_LAPTOP_PATHS = True  # or False
```

**Benefits**:
- Easy switching between network and local paths
- Single flag controls all path assignments
- Clear separation of default and travel laptop paths

### Known Limitations / TODOs

⚠️ **Transfer Function Implementation**
- `calculate_transfer_functions.py` is placeholder structure
- Waiting for in-house measurement data
- Framework is ready for implementation

⚠️ **Full Speaker Optimization**
- `Optimization_FullSpeaker.py` framework exists
- Tweeter integration pending (runs separately)
- Full integration workflow to be completed

⚠️ **Measurement Data Sources**
- Some transfer function calculations require in-house measurements
- Clio measurement processing implemented but may need updates
- Impulse response handling for tweeter is complete

⚠️ **Database Management**
- No automatic database backup system
- Manual cleanup of old database files
- No versioning system for database schema changes

---

## 9. File Organization

### Directory Structure

```
AutomatedEQs/
├── Core Modules/
│   ├── optimizer_shared.py          # Shared optimization functions
│   ├── driver_configs.py            # Driver configurations
│   ├── globals_shared.py            # Shared globals for tweeter
│   └── transfer_functions.py        # Transfer function framework
│
├── Optimization Scripts/
│   ├── Optimization_Woofer.py      # Woofer optimization
│   ├── Optimization_Mid.py          # Mid-range optimization
│   ├── Optimization_fasterExecution_V4.py  # Tweeter optimization
│   └── Optimization_FullSpeaker.py  # Full speaker optimization
│
├── Data Processing/
│   ├── process_clio_measurements.py
│   ├── calculate_transfer_functions.py
│   ├── calculate_transfer_sn505.py
│   └── generate_supplier_samples.py
│
├── Database & Search/
│   ├── search_database_gui.py      # GUI search interface
│   ├── search_database.py           # CLI search utility
│   ├── inspect_supplier_db.py      # Database inspection
│   └── run_auto_gain.py            # Automated gain computation
│
├── Visualization & Testing/
│   ├── plot_all_targets.py
│   ├── plot_impulse_responses_simple.py
│   └── test_plot_exists.py
│
├── Documentation/
│   ├── DRIVER_TYPES_INFO.md         # Driver type documentation
│   ├── measurement_structure.md     # Measurement data structure
│   └── ARCHITECTURE.md              # This file
│
└── Data Files (External)/
    ├── Network Paths/
    │   ├── Database: \\ds415play\...\Data\
    │   └── Supplier: \\ds415play\...\MP 202308\
    └── Travel Laptop Paths/
        ├── Database: F:\CursorData\Data\
        └── Supplier: F:\CursorData\MP 202308\
```

### Configuration Files

**Path Configuration** (in scripts):
- `USE_TRAVEL_LAPTOP_PATHS`: Boolean flag for path switching
- `DEFAULT_DATA_DIR`, `DEFAULT_MP_DIR`: Network paths
- `TRAVEL_DATA_DIR`, `TRAVEL_MP_DIR`: Travel laptop paths

**Driver Configuration** (`driver_configs.py`):
- `DRIVER_CONFIGS`: Driver-specific settings
- `DRIVER_TARGET_CONFIGS`: Target function specifications

### Data File Locations

**Supplier Excel Files**:
- Network: `\\ds415play\HEDD\Entwicklung\HEDD QM\QM nach Supplier\Zvox\MP 202308`
- Travel Laptop: `F:\CursorData\MP 202308`
- Format: Excel files with SPL sheets

**Klippel TXT Files**:
- Various network locations
- Format: Tab-separated frequency response data

**Database Files**:
- Network: `\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data`
- Travel Laptop: `F:\CursorData\Data`
- Format: Excel (.xlsx) with timestamped names

**Transfer Function Files**:
- Stored as pickle files
- Location: Configurable via `get_transfer_function_path()`

---

## 10. Dependencies

### Required Python Packages

**Core Scientific Computing**:
- `numpy`: Numerical computations, array operations
- `scipy`: Signal processing, optimization algorithms
  - `scipy.signal`: Filter design, signal processing
  - `scipy.optimize`: Optimization (differential evolution, minimization)
  - `scipy.interpolate`: Interpolation functions

**Data Handling**:
- `pandas`: Data manipulation, Excel file reading
- `openpyxl`: Excel file read/write operations

**Visualization**:
- `matplotlib`: Plotting and visualization

**GUI**:
- `tkinter`: GUI framework (usually included with Python)

**Standard Library** (no installation needed):
- `os`: File system operations
- `glob`: File pattern matching
- `datetime`: Timestamp handling
- `warnings`: Warning management
- `pickle`: Serialization for transfer functions

### External Data Sources

**Supplier Measurements**:
- Excel files from supplier (Zvox)
- Klippel measurement system output (TXT files)
- Location: Network share or local copy

**In-House Measurements**:
- Clio measurement system files
- Impulse response measurements
- Location: Various network locations

**Database Files**:
- Excel database files (generated by system)
- Location: Configurable (network or local)

### Network Paths (Default)

**Database Directory**:
```
\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data
```

**Supplier Files Directory**:
```
\\ds415play\HEDD\Entwicklung\HEDD QM\QM nach Supplier\Zvox\MP 202308
```

**Measurement Data**:
- Various network locations for Klippel, Clio, and impulse response data
- Paths configured in individual scripts

### Local Paths (Travel Laptop)

**Database Directory**:
```
F:\CursorData\Data
```

**Supplier Files Directory**:
```
F:\CursorData\MP 202308
```

---

## 11. Module Dependencies

### Dependency Graph

```
Optimization Scripts
    ├── optimizer_shared.py (core functions)
    ├── driver_configs.py (configurations)
    └── transfer_functions.py (transfer function application)

Tweeter Optimization
    ├── optimizer_shared.py
    ├── globals_shared.py (shared variables)
    └── automatisierte_filter_onefile_V4.py (legacy integration)

Database Operations
    └── optimizer_shared.py (database functions)

Search & GUI
    ├── optimizer_shared.py (database reading)
    └── pandas, openpyxl (Excel operations)

Data Processing
    ├── optimizer_shared.py (file reading functions)
    └── transfer_functions.py (transfer function calculation)
```

### Key Import Patterns

**Optimization Scripts**:
```python
import optimizer_shared as opt_shared
import driver_configs as drv_cfg
import transfer_functions as tf
```

**Database Operations**:
```python
from optimizer_shared import (
    save_filter_settings_to_database,
    load_filter_settings_from_database,
    build_unique_sn
)
```

**File Reading**:
```python
from optimizer_shared import (
    read_klippel_frequency_response,
    read_supplier_excel_spl,
    read_supplier_excel_spl_multiple_samples
)
```

---

## 12. Summary

The AutomatedEQs project is a comprehensive system for optimizing speaker driver frequency responses. It supports multiple driver types (woofers, mid-range, tweeter) with different optimization strategies, includes a robust database system for storing and retrieving optimized settings, and provides both GUI and CLI interfaces for database search.

**Key Strengths**:
- Modular architecture with shared utilities
- Flexible configuration system
- Support for multiple measurement sources
- Transfer function framework for measurement conversion
- Production-ready database system with unique SN tracking

**Areas for Future Development**:
- Complete transfer function implementation when in-house measurements are available
- Full speaker optimization integration
- Enhanced database management features
- Additional visualization and analysis tools

The system is designed to be maintainable, extensible, and production-ready for speaker driver optimization workflows.

