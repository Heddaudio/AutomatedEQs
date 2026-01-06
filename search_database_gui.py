# -*- coding: utf-8 -*-
"""
Complete GUI to search the optimization database by Driver Type and SN.
Provides formatted results, validation, and export functionality for operators.
"""

import os
import glob
import csv
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
from datetime import datetime
import pandas as pd

# ========== PATH CONFIGURATION ==========
# Configuration: Set to True when working on travel laptop
USE_TRAVEL_LAPTOP_PATHS = True  # Change to True for travel laptop

# Default paths (network)
DEFAULT_DATA_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"
DEFAULT_MP_DIR = r"\\ds415play\HEDD\Entwicklung\HEDD QM\QM nach Supplier\Zvox\MP 202308"

# Travel laptop paths
TRAVEL_DATA_DIR = r"F:\CursorData\Data"
TRAVEL_MP_DIR = r"F:\CursorData\MP 202308"

# Select paths based on configuration
DATA_DIR = TRAVEL_DATA_DIR if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_DATA_DIR
MP_DIR = TRAVEL_MP_DIR if USE_TRAVEL_LAPTOP_PATHS else DEFAULT_MP_DIR
VALID_DRIVERS = ["001", "002", "003", "004", "Tweeter"]

# Speaker configurations by speaker model: role label + driver type sheet
# Type05 and Type07 are 2-way; Type20 and Type30 are 3-way
SPEAKER_CONFIGS = {
    "Type 05": [("Woofer", "002"), ("Tweeter", "Tweeter")],
    "Type 07": [("Woofer", "003"), ("Tweeter", "Tweeter")],
    "Type 20": [("Woofer", "004"), ("Mid", "001"), ("Tweeter", "Tweeter")],
    "Type 30": [("WooferA", "004"), ("WooferB", "004"), ("Mid", "001"), ("Tweeter", "Tweeter")],
}


def get_latest_db():
    pattern = os.path.join(DATA_DIR, "supplier_samples_database_*.xlsx")
    files = glob.glob(pattern)
    if not files:
        raise FileNotFoundError(f"No database files found matching {pattern}")
    return max(files, key=os.path.getmtime)


def resolve_sheet(driver: str) -> str:
    if driver.lower() == "tweeter":
        return "Driver_Tweeter"
    try:
        driver_num = f"{int(driver):03d}"
    except Exception:
        driver_num = driver
    return f"Driver_{driver_num}"


def normalize_sn(value) -> str:
    """Normalize SN to string for comparison."""
    if pd.isna(value):
        return ""
    return str(value).strip()


def is_unique_sn_format(sn: str) -> bool:
    """Validate unique SN format PartName_PO-Number_BatchSerialNumber."""
    parts = sn.split("_")
    if len(parts) != 3:
        return False
    part_name, po_number, batch_serial = parts
    if not part_name or not po_number or not batch_serial:
        return False
    return batch_serial.isdigit()


def search(driver: str, sn: str) -> pd.DataFrame:
    sheet = resolve_sheet(driver)
    db_path = get_latest_db()
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")
    try:
        df = pd.read_excel(db_path, sheet_name=sheet, engine="openpyxl")
    except Exception as e:
        raise RuntimeError(f"Failed to read sheet '{sheet}': {e}")

    if "Driver_Type" in df.columns:
        df["Driver_Type"] = df["Driver_Type"].astype(str)
        df["Driver_Type"] = df["Driver_Type"].apply(
            lambda x: f"{int(float(x)):03d}" if x.replace(".", "").isdigit() else x
        )

    sn_norm = normalize_sn(sn)
    df["SN_norm"] = df["SN"].apply(normalize_sn)
    matches = df[df["SN_norm"] == sn_norm]
    return matches


class SearchApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Speaker Filter Database - Operator Interface")
        self.geometry("900x700")  # Larger window for enhanced display
        self.resizable(True, True)
        self.current_results = {}  # Store current search results
        self._build_ui()

    def _build_ui(self):
        pad = {"padx": 10, "pady": 8}

        tk.Label(self, text="Speaker Type:").grid(row=0, column=0, sticky="w", **pad)
        self.speaker_var = tk.StringVar(value=list(SPEAKER_CONFIGS.keys())[0])
        self.speaker_combo = ttk.Combobox(
            self,
            textvariable=self.speaker_var,
            values=list(SPEAKER_CONFIGS.keys()),
            state="readonly",
        )
        self.speaker_combo.grid(row=0, column=1, sticky="we", **pad)
        self.speaker_combo.bind("<<ComboboxSelected>>", lambda _: self._render_sn_fields())

        # Dynamic SN fields container
        self.sn_frame = tk.Frame(self)
        self.sn_frame.grid(row=1, column=0, columnspan=2, sticky="we", **pad)
        self.sn_vars = {}
        self._render_sn_fields()

        btn_frame = tk.Frame(self)
        btn_frame.grid(row=2, column=0, columnspan=2, sticky="e", **pad)
        tk.Button(btn_frame, text="Search", command=self.on_search, width=10).pack(side="left", padx=5)
        tk.Button(btn_frame, text="Clear", command=self.clear_results, width=10).pack(side="left", padx=5)
        self.export_btn = tk.Button(btn_frame, text="Export", command=self.on_export, width=10, state="disabled")
        self.export_btn.pack(side="left", padx=5)

        # Results area with scrollbar
        results_frame = tk.Frame(self)
        results_frame.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=10, pady=(0, 10))
        
        scrollbar = tk.Scrollbar(results_frame)
        scrollbar.pack(side="right", fill="y")
        
        self.text = tk.Text(results_frame, height=20, width=100, wrap="word", yscrollcommand=scrollbar.set)
        self.text.pack(side="left", fill="both", expand=True)
        scrollbar.config(command=self.text.yview)
        
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(3, weight=1)

    def clear_results(self):
        self.text.delete("1.0", tk.END)
        for var in self.sn_vars.values():
            var.set("")
        self.current_results = {}
        self.export_btn.config(state="disabled")

    def _render_sn_fields(self):
        for child in self.sn_frame.winfo_children():
            child.destroy()
        self.sn_vars = {}
        pad = {"padx": 4, "pady": 4}
        speaker = self.speaker_var.get()
        roles = SPEAKER_CONFIGS.get(speaker, [])
        for idx, (label, driver_type) in enumerate(roles):
            tk.Label(
                self.sn_frame,
                text=f"{label} SN ({driver_type}) [PartName_PO-Number_BatchSerialNumber]:",
            ).grid(
                row=idx, column=0, sticky="w", **pad
            )
            var = tk.StringVar()
            tk.Entry(self.sn_frame, textvariable=var, width=30).grid(
                row=idx, column=1, sticky="we", **pad
            )
            self.sn_vars[(label, driver_type)] = var
        self.sn_frame.grid_columnconfigure(1, weight=1)

    def on_search(self):
        entries = [(role, drv, var.get().strip()) for (role, drv), var in self.sn_vars.items()]
        if all(not sn for _, _, sn in entries):
            messagebox.showwarning("Input required", "Please enter at least one SN.")
            return

        self.clear_results()
        self.current_results = {}
        speaker_type = self.speaker_var.get()
        
        # Search all drivers
        for role, driver, sn in entries:
            if not sn:
                continue
            if not sn.isdigit() and not is_unique_sn_format(sn):
                messagebox.showwarning(
                    "Invalid SN format",
                    f"{role} ({driver}) SN should be numeric or PartName_PO-Number_BatchSerialNumber.",
                )
                return
            
            try:
                matches = search(driver, sn)
                if matches.empty:
                    self.current_results[(role, driver, sn)] = {
                        'status': 'missing',
                        'data': None,
                        'role': role,
                        'driver': driver,
                        'sn': sn
                    }
                else:
                    row = matches.iloc[0]  # Get first match
                    self.current_results[(role, driver, sn)] = {
                        'status': 'found',
                        'data': row,
                        'role': role,
                        'driver': driver,
                        'sn': sn
                    }
            except Exception as e:
                self.current_results[(role, driver, sn)] = {
                    'status': 'error',
                    'error': str(e),
                    'role': role,
                    'driver': driver,
                    'sn': sn
                }
        
        # Validate completeness
        validation_result = self._validate_completeness(self.current_results, speaker_type)
        
        # Display results
        self._display_results(self.current_results, speaker_type, validation_result)
        
        # Enable export if we have any results
        if self.current_results:
            self.export_btn.config(state="normal")


    def _get_status_icon(self, status):
        """Get status indicator symbol."""
        icons = {
            'found': '✓',
            'missing': '⚠',
            'error': '✗'
        }
        return icons.get(status, '?')
    
    def _format_filter_parameters(self, row, driver_type):
        """Format filter parameters for display."""
        if driver_type.lower() == 'tweeter':
            filters = []
            for i in range(1, 4):
                q = row.get(f'Filter{i}_Q', None)
                fc = row.get(f'Filter{i}_fc', None)
                g = row.get(f'Filter{i}_G', None)
                
                if pd.notna(q) and pd.notna(fc) and pd.notna(g):
                    q_val = float(q)
                    fc_val = float(fc)
                    g_val = float(g)
                    # Only show non-zero filters
                    if abs(q_val) > 0.001 or abs(fc_val) > 0.001 or abs(g_val) > 0.001:
                        filters.append(f"Filter {i}: Q={q_val:.2f}, fc={fc_val:.1f} Hz, G={g_val:.2f} dB")
            
            if filters:
                return "\n    " + "\n    ".join(filters)
            else:
                return "\n    No active filters"
        return ""
    
    def _format_driver_result(self, result_key, result_data):
        """Format a single driver result for display."""
        role = result_data['role']
        driver = result_data['driver']
        sn = result_data['sn']
        status = result_data['status']
        icon = self._get_status_icon(status)
        
        output = []
        output.append(f"{icon} {role} (Driver {driver}) - SN: {sn}")
        output.append("=" * 80)
        
        if status == 'found':
            row = result_data['data']
            output.append(f"Status: FOUND in {resolve_sheet(driver)}")
            output.append("")
            
            # Display gain values
            if driver.lower() == 'tweeter':
                gain1 = row.get('Gain_1', None)
                gain2 = row.get('Gain_2', None)
                if pd.notna(gain1):
                    output.append(f"Gain 1 (Pre-filtering): {float(gain1):.2f} dB")
                if pd.notna(gain2):
                    output.append(f"Gain 2 (Post-filtering): {float(gain2):.2f} dB")
                
                # Display filters
                filter_str = self._format_filter_parameters(row, driver)
                if filter_str:
                    output.append("Active Filters:")
                    output.append(filter_str)
            else:
                gain = row.get('Gain', None)
                if pd.notna(gain):
                    output.append(f"Gain: {float(gain):.2f} dB")
            
            # Display metadata
            date_opt = row.get('Date_Optimized', None)
            if pd.notna(date_opt):
                output.append(f"Date Optimized: {date_opt}")
            
            notes = row.get('Notes', None)
            if pd.notna(notes) and str(notes).strip():
                output.append(f"Notes: {notes}")
                
        elif status == 'missing':
            output.append(f"Status: NOT FOUND in database")
            output.append("")
            output.append("⚠ WARNING: This driver is not in the database.")
            output.append("   Action required:")
            output.append("   - Verify the serial number format")
            output.append("   - Check if this driver has been optimized")
            output.append("   - Contact engineering if driver needs to be added")
            
        elif status == 'error':
            error = result_data.get('error', 'Unknown error')
            output.append(f"Status: ERROR")
            output.append("")
            output.append(f"Error: {error}")
        
        output.append("")
        return "\n".join(output)
    
    def _validate_completeness(self, results_dict, speaker_type):
        """Validate that all required drivers are found."""
        required_drivers = SPEAKER_CONFIGS.get(speaker_type, [])
        found_drivers = []
        missing_drivers = []
        error_drivers = []
        
        for (role, driver, sn), result_data in results_dict.items():
            if result_data['status'] == 'found':
                found_drivers.append((role, driver))
            elif result_data['status'] == 'missing':
                missing_drivers.append((role, driver, sn))
            elif result_data['status'] == 'error':
                error_drivers.append((role, driver, sn))
        
        # Check if all required drivers were searched
        searched_roles = {role for (role, _, _) in results_dict.keys()}
        required_roles = {role for (role, _) in required_drivers}
        
        completeness = {
            'all_found': len(missing_drivers) == 0 and len(error_drivers) == 0,
            'found_count': len(found_drivers),
            'missing_count': len(missing_drivers),
            'error_count': len(error_drivers),
            'total_required': len(required_drivers),
            'found_drivers': found_drivers,
            'missing_drivers': missing_drivers,
            'error_drivers': error_drivers
        }
        
        return completeness
    
    def _create_summary_table(self, results_dict, speaker_type):
        """Create a summary table of all drivers."""
        table_lines = []
        table_lines.append("=" * 100)
        table_lines.append("COMPLETE SPEAKER CONFIGURATION SUMMARY")
        table_lines.append("=" * 100)
        table_lines.append(f"Speaker Type: {speaker_type}")
        table_lines.append("")
        table_lines.append(f"{'Driver':<20} {'Type':<10} {'Status':<10} {'Gain':<15} {'Filters':<40}")
        table_lines.append("-" * 100)
        
        for (role, driver, sn), result_data in sorted(results_dict.items()):
            status = result_data['status']
            icon = self._get_status_icon(status)
            
            if status == 'found':
                row = result_data['data']
                if driver.lower() == 'tweeter':
                    gain1 = row.get('Gain_1', None)
                    gain2 = row.get('Gain_2', None)
                    gain_str = ""
                    if pd.notna(gain1) and pd.notna(gain2):
                        gain_str = f"G1:{float(gain1):.1f}, G2:{float(gain2):.1f}"
                    elif pd.notna(gain1):
                        gain_str = f"G1:{float(gain1):.1f}"
                    
                    # Count active filters
                    filter_count = 0
                    for i in range(1, 4):
                        q = row.get(f'Filter{i}_Q', None)
                        fc = row.get(f'Filter{i}_fc', None)
                        g = row.get(f'Filter{i}_G', None)
                        if pd.notna(q) and pd.notna(fc) and pd.notna(g):
                            if abs(float(q)) > 0.001 or abs(float(fc)) > 0.001 or abs(float(g)) > 0.001:
                                filter_count += 1
                    filter_str = f"{filter_count} active" if filter_count > 0 else "None"
                else:
                    gain = row.get('Gain', None)
                    gain_str = f"{float(gain):.2f} dB" if pd.notna(gain) else "N/A"
                    filter_str = "N/A (gain only)"
                
                table_lines.append(f"{role:<20} {driver:<10} {icon} Found   {gain_str:<15} {filter_str:<40}")
            elif status == 'missing':
                table_lines.append(f"{role:<20} {driver:<10} {icon} Missing {'N/A':<15} {'N/A':<40}")
            else:
                error = result_data.get('error', 'Error')[:30]
                table_lines.append(f"{role:<20} {driver:<10} {icon} Error   {'N/A':<15} {error:<40}")
        
        table_lines.append("=" * 100)
        return "\n".join(table_lines)
    
    def _display_results(self, results_dict, speaker_type, validation_result):
        """Display formatted results in the text widget."""
        self.text.delete("1.0", tk.END)
        
        # Status summary at top
        self.text.insert(tk.END, "=" * 100 + "\n")
        self.text.insert(tk.END, "SEARCH RESULTS SUMMARY\n")
        self.text.insert(tk.END, "=" * 100 + "\n")
        self.text.insert(tk.END, f"Speaker Type: {speaker_type}\n")
        self.text.insert(tk.END, f"Found: {validation_result['found_count']}/{validation_result['total_required']} drivers\n")
        
        if validation_result['missing_count'] > 0:
            self.text.insert(tk.END, f"⚠ Missing: {validation_result['missing_count']} drivers\n")
        if validation_result['error_count'] > 0:
            self.text.insert(tk.END, f"✗ Errors: {validation_result['error_count']} drivers\n")
        
        if validation_result['all_found']:
            self.text.insert(tk.END, "✓ All required drivers found!\n")
        else:
            self.text.insert(tk.END, "⚠ WARNING: Not all drivers found. See details below.\n")
        
        self.text.insert(tk.END, "=" * 100 + "\n\n")
        
        # Summary table
        summary_table = self._create_summary_table(results_dict, speaker_type)
        self.text.insert(tk.END, summary_table + "\n\n")
        
        # Detailed results per driver
        self.text.insert(tk.END, "=" * 100 + "\n")
        self.text.insert(tk.END, "DETAILED DRIVER INFORMATION\n")
        self.text.insert(tk.END, "=" * 100 + "\n\n")
        
        for (role, driver, sn), result_data in sorted(results_dict.items()):
            formatted = self._format_driver_result((role, driver, sn), result_data)
            self.text.insert(tk.END, formatted + "\n")
        
        # Scroll to top
        self.text.see("1.0")
    
    def _format_complete_speaker_config(self, results_dict, speaker_type):
        """Format complete speaker configuration for export."""
        lines = []
        lines.append("=" * 100)
        lines.append("SPEAKER FILTER CONFIGURATION")
        lines.append("=" * 100)
        lines.append(f"Speaker Type: {speaker_type}")
        lines.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        lines.append("")
        
        validation_result = self._validate_completeness(results_dict, speaker_type)
        
        lines.append("STATUS SUMMARY")
        lines.append("-" * 100)
        lines.append(f"Found: {validation_result['found_count']}/{validation_result['total_required']} drivers")
        if validation_result['missing_count'] > 0:
            lines.append(f"Missing: {validation_result['missing_count']} drivers")
        if validation_result['error_count'] > 0:
            lines.append(f"Errors: {validation_result['error_count']} drivers")
        lines.append("")
        
        for (role, driver, sn), result_data in sorted(results_dict.items()):
            lines.append("=" * 100)
            lines.append(f"{role} - Driver {driver}")
            lines.append("-" * 100)
            
            if result_data['status'] == 'found':
                row = result_data['data']
                lines.append(f"Serial Number: {sn}")
                lines.append(f"Status: FOUND")
                lines.append("")
                
                if driver.lower() == 'tweeter':
                    gain1 = row.get('Gain_1', None)
                    gain2 = row.get('Gain_2', None)
                    if pd.notna(gain1):
                        lines.append(f"Gain 1 (Pre-filtering): {float(gain1):.2f} dB")
                    if pd.notna(gain2):
                        lines.append(f"Gain 2 (Post-filtering): {float(gain2):.2f} dB")
                    lines.append("")
                    
                    # Filters
                    for i in range(1, 4):
                        q = row.get(f'Filter{i}_Q', None)
                        fc = row.get(f'Filter{i}_fc', None)
                        g = row.get(f'Filter{i}_G', None)
                        if pd.notna(q) and pd.notna(fc) and pd.notna(g):
                            q_val = float(q)
                            fc_val = float(fc)
                            g_val = float(g)
                            if abs(q_val) > 0.001 or abs(fc_val) > 0.001 or abs(g_val) > 0.001:
                                lines.append(f"Filter {i}:")
                                lines.append(f"  Q: {q_val:.4f}")
                                lines.append(f"  fc: {fc_val:.2f} Hz")
                                lines.append(f"  G: {g_val:.4f} dB")
                                lines.append("")
                else:
                    gain = row.get('Gain', None)
                    if pd.notna(gain):
                        lines.append(f"Gain: {float(gain):.2f} dB")
                    lines.append("")
                
                date_opt = row.get('Date_Optimized', None)
                if pd.notna(date_opt):
                    lines.append(f"Date Optimized: {date_opt}")
                notes = row.get('Notes', None)
                if pd.notna(notes) and str(notes).strip():
                    lines.append(f"Notes: {notes}")
            elif result_data['status'] == 'missing':
                lines.append(f"Serial Number: {sn}")
                lines.append(f"Status: NOT FOUND")
                lines.append("")
                lines.append("WARNING: This driver is not in the database.")
                lines.append("Action required: Verify SN or contact engineering.")
            else:
                lines.append(f"Serial Number: {sn}")
                lines.append(f"Status: ERROR")
                lines.append(f"Error: {result_data.get('error', 'Unknown error')}")
            
            lines.append("")
        
        return "\n".join(lines)
    
    def _export_to_text(self, results_dict, speaker_type, filename):
        """Export results to text file."""
        content = self._format_complete_speaker_config(results_dict, speaker_type)
        with open(filename, 'w', encoding='utf-8') as f:
            f.write(content)
    
    def _export_to_csv(self, results_dict, speaker_type, filename):
        """Export results to CSV file."""
        with open(filename, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Speaker Type', speaker_type])
            writer.writerow(['Generated', datetime.now().strftime('%Y-%m-%d %H:%M:%S')])
            writer.writerow([])
            
            # Header row
            writer.writerow(['Role', 'Driver Type', 'Serial Number', 'Status', 'Gain', 'Gain_1', 'Gain_2',
                           'Filter1_Q', 'Filter1_fc', 'Filter1_G',
                           'Filter2_Q', 'Filter2_fc', 'Filter2_G',
                           'Filter3_Q', 'Filter3_fc', 'Filter3_G',
                           'Date Optimized', 'Notes'])
            
            for (role, driver, sn), result_data in sorted(results_dict.items()):
                row_data = [role, driver, sn, result_data['status']]
                
                if result_data['status'] == 'found':
                    db_row = result_data['data']
                    gain = db_row.get('Gain', '')
                    gain1 = db_row.get('Gain_1', '')
                    gain2 = db_row.get('Gain_2', '')
                    
                    row_data.extend([
                        f"{float(gain):.4f}" if pd.notna(gain) else '',
                        f"{float(gain1):.4f}" if pd.notna(gain1) else '',
                        f"{float(gain2):.4f}" if pd.notna(gain2) else ''
                    ])
                    
                    # Filter parameters
                    for i in range(1, 4):
                        q = db_row.get(f'Filter{i}_Q', '')
                        fc = db_row.get(f'Filter{i}_fc', '')
                        g = db_row.get(f'Filter{i}_G', '')
                        row_data.extend([
                            f"{float(q):.4f}" if pd.notna(q) else '',
                            f"{float(fc):.2f}" if pd.notna(fc) else '',
                            f"{float(g):.4f}" if pd.notna(g) else ''
                        ])
                    
                    date_opt = db_row.get('Date_Optimized', '')
                    notes = db_row.get('Notes', '')
                    row_data.extend([
                        str(date_opt) if pd.notna(date_opt) else '',
                        str(notes) if pd.notna(notes) else ''
                    ])
                else:
                    # Fill with empty values
                    row_data.extend([''] * 15)
                
                writer.writerow(row_data)
    
    def _export_to_excel(self, results_dict, speaker_type, filename):
        """Export results to Excel file."""
        try:
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                # Summary sheet
                summary_data = {
                    'Field': ['Speaker Type', 'Generated', 'Total Drivers', 'Found', 'Missing', 'Errors'],
                    'Value': [
                        speaker_type,
                        datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        len(results_dict),
                        sum(1 for r in results_dict.values() if r['status'] == 'found'),
                        sum(1 for r in results_dict.values() if r['status'] == 'missing'),
                        sum(1 for r in results_dict.values() if r['status'] == 'error')
                    ]
                }
                pd.DataFrame(summary_data).to_excel(writer, sheet_name='Summary', index=False)
                
                # Detailed data sheet
                rows = []
                for (role, driver, sn), result_data in sorted(results_dict.items()):
                    row = {
                        'Role': role,
                        'Driver_Type': driver,
                        'Serial_Number': sn,
                        'Status': result_data['status']
                    }
                    
                    if result_data['status'] == 'found':
                        db_row = result_data['data']
                        for col in db_row.index:
                            if col not in ['SN_norm']:
                                row[col] = db_row[col]
                    else:
                        if result_data['status'] == 'error':
                            row['Error'] = result_data.get('error', '')
                    
                    rows.append(row)
                
                df = pd.DataFrame(rows)
                df.to_excel(writer, sheet_name='Driver_Details', index=False)
                
        except Exception as e:
            raise RuntimeError(f"Failed to export to Excel: {e}")
    
    def on_export(self):
        """Handle export button click."""
        if not self.current_results:
            messagebox.showwarning("No Data", "No results to export. Please search first.")
            return
        
        # Ask for file format
        file_types = [
            ("Text files", "*.txt"),
            ("CSV files", "*.csv"),
            ("Excel files", "*.xlsx"),
            ("All files", "*.*")
        ]
        
        filename = filedialog.asksaveasfilename(
            defaultextension=".txt",
            filetypes=file_types,
            title="Export Speaker Configuration"
        )
        
        if not filename:
            return
        
        try:
            speaker_type = self.speaker_var.get()
            
            if filename.endswith('.txt'):
                self._export_to_text(self.current_results, speaker_type, filename)
            elif filename.endswith('.csv'):
                self._export_to_csv(self.current_results, speaker_type, filename)
            elif filename.endswith('.xlsx'):
                self._export_to_excel(self.current_results, speaker_type, filename)
            else:
                messagebox.showerror("Error", "Unsupported file format. Use .txt, .csv, or .xlsx")
                return
            
            messagebox.showinfo("Success", f"Configuration exported to:\n{filename}")
        except Exception as e:
            messagebox.showerror("Export Error", f"Failed to export:\n{e}")


if __name__ == "__main__":
    app = SearchApp()
    app.mainloop()

