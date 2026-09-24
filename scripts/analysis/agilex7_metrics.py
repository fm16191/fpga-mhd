#!/usr/bin/env python3
import os
import re
import sys
import numpy as np

trapezoid = getattr(np, "trapezoid", None) or np.trapz

def extract_agilex_metrics(res_file="ws_500np1_x500_y500_z500.res"):
    if not os.path.exists(res_file):
        raise FileNotFoundError(f"Target .res file missing: {res_file}")
    energy_file = res_file.replace(".res", ".energy")

    metrics = {
        'frequency': 0.0,
        'perf_compute': 0.0,
        'perf_total': 0.0,
        'bw_compute': 0.0,
        'bw_total': 0.0,
        'power_mean': 0.0,
        'power_peak': 0.0
    }

    with open(res_file, 'r') as f:
        content = f.read()
        
        # Match "Performance : 175.184 Mc/s (FPGA compute)"
        m_perf_compute = re.search(r"Performance\s*:\s*([\d\.]+)\s*Mc/s\s*\(FPGA compute\)", content)
        if m_perf_compute: metrics['perf_compute'] = float(m_perf_compute.group(1))

        # Match "Performance : 119.820 Mc/s (all code)"
        m_perf_total = re.search(r"Performance\s*:\s*([\d\.]+)\s*Mc/s\s*\(all code\)", content)
        if m_perf_total: metrics['perf_total'] = float(m_perf_total.group(1))

        # Match "Estimated Throughput : 22.424 GB/s (FPGA compute)"
        m_bw_compute = re.search(r"Estimated Throughput\s*:\s*([\d\.]+)\s*GB/s\s*\(FPGA compute\)", content, re.IGNORECASE)
        if m_bw_compute: metrics['bw_compute'] = float(m_bw_compute.group(1))

        # Match "Estimated Throughput : 22.424 GB/s (FPGA compute)"
        m_bw_total = re.search(r"Estimated Throughput\s*:\s*([\d\.]+)\s*GB/s\s*\(all code\)", content, re.IGNORECASE)
        if m_bw_total: metrics['bw_total'] = float(m_bw_total.group(1))

        frequency = re.search(r"Design frequency\s*:\s*([\d\.]+)\s*MHz", content, re.IGNORECASE)
        if frequency: metrics['frequency'] = float(frequency.group(1))

    if os.path.exists(energy_file):
        readings = {}
        with open(energy_file, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) >= 6 and parts[2] == "Input" and parts[3] == "Power":
                    try:
                        t_val = float(parts[0])
                        p_val = float(parts[4])
                        key = parts[1]
                        if key not in readings: readings[key] = []
                        readings[key].append((t_val, p_val))
                    except ValueError:
                        continue

        total_energy = 0.0
        min_t, max_t = float('inf'), float('-inf')
        peak_pwr = 0.0

        for key, series in readings.items():
            if len(series) < 2: continue
            times = np.array([pt[0] for pt in series])
            powers = np.array([pt[1] for pt in series])

            min_t = min(min_t, times[0])
            max_t = max(max_t, times[-1])
            total_energy += trapezoid(powers, times)
            peak_pwr = max(peak_pwr, np.max(powers))

        duration = max_t - min_t
        if duration > 0:
            metrics['power_mean'] = total_energy / duration
        metrics['power_peak'] = peak_pwr

    return metrics

def generate_latex_macros(metrics):
    latex_output = f"""% Agilex Single Device Metrics
\\newcommand{{\\AgilexFreq}}{{{metrics['frequency']:.0f}}}
\\newcommand{{\\AgilexPerfCompute}}{{{metrics['perf_compute']:.0f}}}
\\newcommand{{\\AgilexPerfTotal}}{{{metrics['perf_total']:.0f}}}
\\newcommand{{\\AgilexBWCompute}}{{{metrics['bw_compute']:.1f}}}
\\newcommand{{\\AgilexBWTotal}}{{{metrics['bw_total']:.1f}}}
\\newcommand{{\\AgilexPowerMean}}{{{metrics['power_mean']:.1f}}}
\\newcommand{{\\AgilexPowerPeak}}{{{metrics['power_peak']:.1f}}}
"""
    print(latex_output)
    with open("agilex_metrics.tex", "w") as f:
        f.write(latex_output)

if __name__ == "__main__":
    target_file = sys.argv[1] if len(sys.argv) > 1 else "ws_500np1_x500_y500_z500.res"
    generate_latex_macros(extract_agilex_metrics(target_file))