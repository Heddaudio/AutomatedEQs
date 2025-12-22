# Driver Types Information

## Overview
The database system supports 5 sheets: 4 supplier-measured driver types and 1 internal tweeter sheet.

### Driver 001: Mid-Range (3-way speaker)
- **Measurement Source**: Supplier (external)
- **Database Structure**: Gain only (same as woofers)
- **Columns**: SN, Driver_Type, Gain, Date_Optimized, Notes
- **Optimization Script**: `Optimization_Mid.py`
- **Note**: Mid-range uses filters during optimization but only saves final gain to database (like woofers)

### Driver 002: Woofer Type05 (5 inch)
- **Measurement Source**: Supplier (external)
- **Database Structure**: Gain only
- **Columns**: SN, Driver_Type, Gain, Date_Optimized, Notes
- **Optimization Script**: `Optimization_Woofer.py` (with driver_type='002')

### Driver 003: Woofer Type07 (7 inch)
- **Measurement Source**: Supplier (external)
- **Database Structure**: Gain only
- **Columns**: SN, Driver_Type, Gain, Date_Optimized, Notes
- **Optimization Script**: `Optimization_Woofer.py` (with driver_type='003')

### Driver 004: Woofer Type20 (3-way)
- **Measurement Source**: Supplier (external)
- **Database Structure**: Gain only
- **Columns**: SN, Driver_Type, Gain, Date_Optimized, Notes
- **Optimization Script**: `Optimization_Woofer.py` (with driver_type='004')

### Driver Tweeter: Tweeter (Internal Measurements)
- **Measurement Source**: Internal (not supplier-measured)
- **Database Structure**: Filters (up to 3) + 2 gain adjustments
- **Columns**: SN, Driver_Type, Gain_1, Filter1_Q, Filter1_fc, Filter1_G, Filter2_Q, Filter2_fc, Filter2_G, Filter3_Q, Filter3_fc, Filter3_G, Gain_2, Date_Optimized, Notes
- **Optimization Script**: `Optimization_fasterExecution_V4.py`
- **Sheet Name**: `Driver_Tweeter`
- **Note**: Tweeter is measured internally and has its own sheet with filters and gains

## Database Structure
- **File Format**: Excel (.xlsx)
- **Organization**: One sheet per driver type
  - `Driver_001`: Mid-range (gain only)
  - `Driver_002`: Woofer Type05 (gain only)
  - `Driver_003`: Woofer Type07 (gain only)
  - `Driver_004`: Woofer Type20 (gain only)
  - `Driver_Tweeter`: Tweeter (filters + gains)
- **Location**: Configurable path (default: `filter_settings_database.xlsx`)

