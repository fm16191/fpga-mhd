#!/usr/bin/env python3
import re
import subprocess
import glob
import os
from sys import argv, stderr

def safe_extract(pattern, text, group=1, default="N/A"):
    """Safely extracts a regex group, returns default if not found."""
    match = re.search(pattern, text)
    if match:
        return match.group(group).strip().replace(',', '')
    return default

# --- File Detection ---
folder = os.getcwd()
if len(argv) > 1:
    if os.path.exists(argv[1]):
        folder = argv[1]

os.chdir(folder)

# Check for .aocx, fallback to .fpga conversion
if not glob.glob("*.aocx"):
    aa = glob.glob("*.fpga")
    if len(aa) > 0:
        # Create a temporary aocx from fpga file
        command = ["cp", aa[0], "target.aocx"]
        subprocess.run(command, check=True)
    else:
        if folder == ".": 
            folder = os.path.realpath(folder)
        print(f"Folder {folder} contains neither .fpga nor .aocx file", file=stderr)
        exit(1)

# --- Execution ---
# Using shell expansion for *.aocx requires shell=True or explicit glob expansion in python
# subprocess does not expand wildcards by default without shell=True.
# Safer to find the file explicitly.
aocx_files = glob.glob("*.aocx")
target_file = aocx_files[0] # Take the first one found

command = ["aocl", "binedit", target_file, "print", ".acl.quartus_report"]

try:
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    output, error = process.communicate()
    input_text = output.decode('utf-8')
except Exception as e:
    print(f"Error executing aocl command: {e}", file=stderr)
    exit(1)

# --- Parsing ---

# Simple Integer Fields
aluts = safe_extract(r'ALUTs:\s*([\d,]+)', input_text)
registers = safe_extract(r'Registers:\s*([\d,]+)', input_text)

# Complex Fields: "Value / Max ( Percent % )"
# We define a helper for the pattern repetition
def extract_complex(label, text):
    # Matches: Label: 123,456 / 999,999 ( 50 % )
    pat = rf'{label}:\s*([\d,]+)\s*/\s*[\d,]+\s*\(\s*(\d+)\s*%\s*\)'
    val = safe_extract(pat, text, 1)
    perc = safe_extract(pat, text, 2)
    return val, perc

logic_val, logic_pct = extract_complex("Logic utilization", input_text)
io_val, io_pct = extract_complex("I/O pins", input_text)
dsp_val, dsp_pct = extract_complex("DSP blocks", input_text)
mem_val, mem_pct = extract_complex("Memory bits", input_text)
ram_val, ram_pct = extract_complex("RAM blocks", input_text)

# Frequency Fields (Handle floats and 'Unused')
# Regex allows digits, dots, or the word 'Unused'
clock_freq = safe_extract(r'Actual clock freq:\s*([\d\.A-Za-z]+)', input_text)
clock_fmax_2x = safe_extract(r'2x clock fmax:\s*([\d\.A-Za-z]+)', input_text)

if __name__ == "__main__":
    # print(input_text) # Uncomment for debugging

    # Format output: Value (Percent%) or just Value
    # Using format string to handle N/A cases gracefully
    def fmt_pct(val, pct):
        if val == "N/A": return "N/A"
        return f"{val} ({pct}%)"

    output_parts = [aluts, registers, fmt_pct(logic_val, logic_pct), fmt_pct(io_val, io_pct), fmt_pct(dsp_val, dsp_pct), fmt_pct(mem_val, mem_pct), fmt_pct(ram_val, ram_pct), clock_freq, clock_fmax_2x]

    print("\t".join(output_parts))