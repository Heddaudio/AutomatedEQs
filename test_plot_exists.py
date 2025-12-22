# -*- coding: utf-8 -*-
"""
Test script to check if transfer_function_sn505_plot.png exists.
"""

import os

output_dir = r"\\ds415play\HEDD\Entwicklung\HEDD Analysis Simulation\GitHub\Data"
plot_file = os.path.join(output_dir, "transfer_function_sn505_plot.png")

print("=" * 80)
print("Testing if transfer_function_sn505_plot.png exists")
print("=" * 80)
print(f"\nChecking: {plot_file}")

if os.path.exists(plot_file):
    file_size = os.path.getsize(plot_file)
    print(f"✅ SUCCESS: Plot file exists!")
    print(f"   File size: {file_size:,} bytes ({file_size / 1024:.2f} KB)")
    print(f"   Full path: {plot_file}")
    
    # Get file modification time
    import time
    mod_time = os.path.getmtime(plot_file)
    mod_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(mod_time))
    print(f"   Last modified: {mod_time_str}")
    
    print("\n✅ Test PASSED - Plot file exists!")
    exit_code = 0
else:
    print(f"❌ FAILED: Plot file does NOT exist!")
    print(f"   Expected location: {plot_file}")
    
    # Check if directory exists
    if os.path.exists(output_dir):
        print(f"   ✅ Output directory exists: {output_dir}")
        
        # List files in directory
        print(f"\n   Files in output directory:")
        try:
            files = os.listdir(output_dir)
            if files:
                for f in sorted(files)[:10]:  # Show first 10 files
                    file_path = os.path.join(output_dir, f)
                    if os.path.isfile(file_path):
                        size = os.path.getsize(file_path)
                        print(f"      - {f} ({size:,} bytes)")
                if len(files) > 10:
                    print(f"      ... and {len(files) - 10} more files")
            else:
                print("      (directory is empty)")
        except Exception as e:
            print(f"      Error listing files: {e}")
    else:
        print(f"   ❌ Output directory does NOT exist: {output_dir}")
    
    print("\n❌ Test FAILED - Plot file not found!")
    exit_code = 1

print("=" * 80)
exit(exit_code)

