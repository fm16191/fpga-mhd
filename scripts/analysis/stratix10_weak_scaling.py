#!/usr/bin/env python3

import os
import sys
import re
import glob
import math
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

def parse_res_file(filepath):
    data = {
        'time': None,
        'perf_all': None,
        'perf_compute': None,
        'pct_compute': 0.0,
        'pct_h2d': 0.0,
        'pct_d2h': 0.0,
        'pct_mpi_ex': 0.0,
        'nx': 250, 'ny': 250, 'nz': 250,
        'mx': 1, 'my': 1, 'mz': 1,
        'nstep': 10000
    }
    with open(filepath, 'r') as f:
        content = f.read()

        # Domain and Topology extraction (Supports both Kokkos and FPGA formats)
        mx_match = re.search(r"mx\.+(\d+)", content)
        my_match = re.search(r"my\.+(\d+)", content)
        mz_match = re.search(r"mz\.+(\d+)", content)
        if mx_match: data['mx'] = int(mx_match.group(1))
        if my_match: data['my'] = int(my_match.group(1))
        if mz_match: data['mz'] = int(mz_match.group(1))

        nx_match = re.search(r"Spatial Points X axis \(nb_x\)\s*:\s*(\d+)|nx\.+(\d+)", content)
        ny_match = re.search(r"Spatial Points Y axis \(nb_y\)\s*:\s*(\d+)|ny\.+(\d+)", content)
        nz_match = re.search(r"Spatial Points Z axis \(nb_z\)\s*:\s*(\d+)|nz\.+(\d+)", content)
        if nx_match: data['nx'] = int(nx_match.group(1) or nx_match.group(2))
        if ny_match: data['ny'] = int(ny_match.group(1) or ny_match.group(2))
        if nz_match: data['nz'] = int(nz_match.group(1) or nz_match.group(2))

        nstep_match = re.search(r"Max iterations \(max_it\)\s*:\s*(\d+)|nStepmax\.+(\d+)|iterations\s*:\s*(\d+)", content, re.IGNORECASE)
        if nstep_match: data['nstep'] = int(nstep_match.group(1) or nstep_match.group(2) or nstep_match.group(3))

        # Total Execution Time
        match_time = re.search(r"Total execution time:\s+([\d\.]+)\s*s", content)
        if match_time: data['time'] = float(match_time.group(1))

        # Throughput Extraction
        match_perf_all = re.search(r"Performance :\s+([\d\.]+)\s*Mc/s\s*\(all code\)", content)
        if match_perf_all: data['perf_all'] = float(match_perf_all.group(1))

        match_perf_compute = re.search(r"Performance :\s+([\d\.]+)\s*Mc/s\s*\(FPGA compute\)", content)
        if match_perf_compute: data['perf_compute'] = float(match_perf_compute.group(1))

        # Timing Breakdown Percentages
        match_pct_compute = re.search(r"^\s*([\d\.]+)\s*%\s*\([\d\.]+\s*s\)\s*Compute", content, re.MULTILINE)
        if match_pct_compute: data['pct_compute'] = float(match_pct_compute.group(1))

        match_pct_h2d = re.search(r"([\d\.]+)\s*%\s*CPU→FPGA", content)
        if match_pct_h2d: data['pct_h2d'] = float(match_pct_h2d.group(1))

        match_pct_d2h = re.search(r"([\d\.]+)\s*%\s*FPGA→CPU", content)
        if match_pct_d2h: data['pct_d2h'] = float(match_pct_d2h.group(1))

        match_pct_mpi_ex = re.search(r"([\d\.]+)\s*%\s*Exchange", content)
        if match_pct_mpi_ex: data['pct_mpi_ex'] = float(match_pct_mpi_ex.group(1))

    return data

def parse_energy_file(filepath, np_val, throughput, threshold=85.0):
    records = []
    with open(filepath, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 6 and "Input" in parts and "Power" in parts:
                try:
                    time_val = float(parts[0])
                    device = f"{parts[1]}_{parts[2]}"
                    power_val = float(parts[5])
                    records.append({'time': time_val, 'device': device, 'power': power_val})
                except ValueError:
                    pass

    if not records:
        return 0.0, 0.0, 0.0, 0.0

    df = pd.DataFrame(records)
    
    # Synchronize misaligned timestamps via interpolation
    df_pivot = df.pivot_table(index='time', columns='device', values='power').interpolate(method='index').ffill().bfill()

    trigger_device = None
    for col in df_pivot.columns:
        if df_pivot[col].max() > threshold:
            trigger_device = col
            break
                
    if not trigger_device:
        return 0.0, 0.0, 0.0, 0.0

    active_mask = df_pivot[trigger_device] > threshold
    active_times = df_pivot.index[active_mask]
    
    if active_times.empty:
        return 0.0, 0.0, 0.0, 0.0
        
    start_time = active_times[0]
    end_time = active_times[-1]
    
    compute_df = df_pivot.loc[start_time:end_time]
    
    # Aggregate only dynamically active devices
    active_fpgas = [col for col in compute_df.columns if compute_df[col].mean() > threshold]
    
    if not active_fpgas:
        return 0.0, 0.0, 0.0, 0.0

    active_sum = compute_df[active_fpgas].sum(axis=1)
    scale = np_val / len(active_fpgas) if np_val > len(active_fpgas) else 1.0
    scaled_power = active_sum * scale

    mean_p = float(scaled_power.mean())
    max_p = float(scaled_power.max())
    std_p = float(scaled_power.std())
    
    std_eff = 0.0
    if throughput > 0 and mean_p > 0:
        energy_series = throughput / scaled_power
        std_eff = float(energy_series.std())

    return mean_p, max_p, std_p, std_eff

def process_data(directory="."):
    res_files = glob.glob(os.path.join(directory, "ws_*np*.res"))
    metrics = []

    for res_file in res_files:
        match_np = re.search(r".*np(\d+)_", os.path.basename(res_file))
        if not match_np: continue

        np_val = int(match_np.group(1))
        res_data = parse_res_file(res_file)

        energy_file = res_file.replace(".res", ".energy")
        if os.path.exists(energy_file):
            mean_p, max_p, std_p, std_eff = parse_energy_file(energy_file, np_val, res_data['perf_all'])
        else:
            mean_p, max_p, std_p, std_eff = 0.0, 0.0, 0.0, 0.0

        eff_mc_s_w = 0.0
        if mean_p > 0 and res_data['perf_all']:
            eff_mc_s_w = res_data['perf_all'] / mean_p

        metrics.append({
            'np': np_val,
            **res_data,
            'power': mean_p,
            'max_power': max_p,
            'std_power': std_p,
            'std_eff': std_eff,
            'energy_eff': eff_mc_s_w
        })

    return sorted(metrics, key=lambda x: x['np'])

def print_timing_breakdown(metrics):
    print("\n--- FPGA Execution Time Breakdown (%) ---")
    print(f"{'Ranks':>5} | {'Compute':>7} | {'Host->Dev':>9} | {'Dev->Host':>9} | {'MPI Exch':>8}")
    print("-" * 49)
    for m in metrics:
        print(f"{m['np']:>5} | {m['pct_compute']:>7.1f} | {m['pct_h2d']:>9.1f} | {m['pct_d2h']:>9.1f} | {m['pct_mpi_ex']:>8.1f}")
    print("-" * 49)

def generate_latex_metrics(metrics):
    if not metrics:
        return

    base = metrics[0]
    max_m = metrics[-1]

    # Helper function for conditional rank metrics
    def get_rank_metrics(n):
        return next((m for m in metrics if m['np'] == n), None)
        
    m2 = get_rank_metrics(2)
    m4 = get_rank_metrics(4)

    vol_per_rank = (base['nx'] * base['ny'] * base['nz']) / base['np']
    sub_edge = int(round(vol_per_rank ** (1/3.0)))

    if base['nx'] == base['ny'] == base['nz']:
        subdomain_str = f"{sub_edge}^3"
    else:
        lx = base['nx'] // base['mx'] if base['mx'] > 1 else base['nx']
        ly = base['ny'] // base['my'] if base['my'] > 1 else base['ny']
        lz = base['nz'] // base['mz'] if base['mz'] > 1 else base['nz']
        subdomain_str = f"{lx}\\times {ly}\\times {lz}"

    latex_output = f"""% --- FPGA Scaling Metrics ---
\\newcommand{{\\WSFPGAMaxRanks}}{{{max_m['np']}}}
\\newcommand{{\\WSFPGASubdomainSize}}{{\\ensuremath{{{subdomain_str}}}}}
\\newcommand{{\\WSFPGAIterations}}{{{base['nstep']:,}}}
\\newcommand{{\\WSFPGAComputeThroughputSingle}}{{{base['perf_compute']:.0f}}} % MC/s
\\newcommand{{\\WSFPGAOverallThroughputSingle}}{{{base['perf_all']:.0f}}} % MC/s
\\newcommand{{\\WSFPGAComputeThroughputMax}}{{{max_m['perf_compute']:.0f}}} % MC/s
\\newcommand{{\\WSFPGAOverallThroughputMax}}{{{max_m['perf_all']:.0f}}} % MC/s
\\newcommand{{\\WSFPGAOverallEff}}{{\\fpeval{{round((\\WSFPGAOverallThroughputMax / (\\WSFPGAOverallThroughputSingle * (\\WSFPGAMaxRanks / 1))) * 100, 0)}}\\%}}

\\newcommand{{\\WSFPGAPowerSingle}}{{{base['power']:.2f}}} % W
\\newcommand{{\\WSFPGAPowerMax}}{{{max_m['power']:.2f}}} % W
\\newcommand{{\\WSFPGAPowerSigma}}{{{max_m['std_power']:.2f}}} % Watts deviation
\\newcommand{{\\WSFPGAEnergySigma}}{{{max_m['std_eff']:.2f}}} % MC/s/W deviation

% Time Breakdowns (Max Ranks)
\\newcommand{{\\WSFPGAComputeTimeRaw}}{{{max_m['pct_compute']:.1f}}}
\\newcommand{{\\WSFPGAPCIeTimeRaw}}{{{max_m['pct_h2d'] + max_m['pct_d2h']:.1f}}}
\\newcommand{{\\WSFPGAMPITimeRaw}}{{{max_m['pct_mpi_ex']:.1f}}}

\\newcommand{{\\WSFPGAComputeTime}}{{\\WSFPGAComputeTimeRaw\\%}}
\\newcommand{{\\WSFPGAPCIeTime}}{{\\WSFPGAPCIeTimeRaw\\%}}
\\newcommand{{\\WSFPGAMPITime}}{{\\WSFPGAMPITimeRaw\\%}}
\\newcommand{{\\WSFPGACommTime}}{{\\fpeval{{100 - \\WSFPGAComputeTimeRaw}}\\%}}
"""

    if m2:
        latex_output += f"""
% Time Breakdowns (2 Ranks)
\\newcommand{{\\WSFPGAComputeTimeRawTwo}}{{{m2['pct_compute']:.1f}}}
\\newcommand{{\\WSFPGAPCIeTimeRawTwo}}{{{m2['pct_h2d'] + m2['pct_d2h']:.1f}}}
\\newcommand{{\\WSFPGAMPITimeRawTwo}}{{{m2['pct_mpi_ex']:.1f}}}

\\newcommand{{\\WSFPGAComputeTimeTwo}}{{\\WSFPGAComputeTimeRawTwo\\%}}
\\newcommand{{\\WSFPGAPCIeTimeTwo}}{{\\WSFPGAPCIeTimeRawTwo\\%}}
\\newcommand{{\\WSFPGAMPITimeTwo}}{{\\WSFPGAMPITimeRawTwo\\%}}
\\newcommand{{\\WSFPGACommTimeTwo}}{{\\fpeval{{100 - \\WSFPGAComputeTimeRawTwo}}\\%}}
"""

    if m4:
        latex_output += f"""
% Time Breakdowns (4 Ranks)
\\newcommand{{\\WSFPGAComputeTimeRawFour}}{{{m4['pct_compute']:.1f}}}
\\newcommand{{\\WSFPGAPCIeTimeRawFour}}{{{m4['pct_h2d'] + m4['pct_d2h']:.1f}}}
\\newcommand{{\\WSFPGAMPITimeRawFour}}{{{m4['pct_mpi_ex']:.1f}}}

\\newcommand{{\\WSFPGAComputeTimeFour}}{{\\WSFPGAComputeTimeRawFour\\%}}
\\newcommand{{\\WSFPGAPCIeTimeFour}}{{\\WSFPGAPCIeTimeRawFour\\%}}
\\newcommand{{\\WSFPGAMPITimeFour}}{{\\WSFPGAMPITimeRawFour\\%}}
\\newcommand{{\\WSFPGACommTimeFour}}{{\\fpeval{{100 - \\WSFPGAComputeTimeRawFour}}\\%}}
"""

    latex_output += f"""
\\newcommand{{\\WSFPGAEnergySingle}}{{\\fpeval{{round(\\WSFPGAOverallThroughputSingle / \\WSFPGAPowerSingle, 2)}}}} % MC/s/W
\\newcommand{{\\WSFPGAEnergyMax}}{{\\fpeval{{round(\\WSFPGAOverallThroughputMax / \\WSFPGAPowerMax, 2)}}}} % MC/s/W
"""

    print("\n--- LaTeX Macros ---")
    print(latex_output)

    with open("fpga_latex_metrics.tex", "w") as f:
        f.write(latex_output)
    print("Metrics written to: fpga_latex_metrics.tex")

def generate_html_plots(metrics):
    if not metrics:
        print("Data extraction failed. Verify files in current directory.")
        return

    nps = [m['np'] for m in metrics]
    nps_labels = [f"N={n}" for n in nps]

    perf_all = [m['perf_all'] for m in metrics]
    perf_compute = [m['perf_compute'] for m in metrics]
    energy_effs = [m['energy_eff'] for m in metrics]

    base_perf_all = perf_all[0]
    base_perf_compute = perf_compute[0]
    base_np = nps[0]

    eff_all = [(p / (base_perf_all * (n / base_np))) * 100 if p else 0 for p, n in zip(perf_all, nps)]
    eff_compute = [(p / (base_perf_compute * (n / base_np))) * 100 if p else 0 for p, n in zip(perf_compute, nps)]

    ideal_perf_all = [base_perf_all * (n / base_np) for n in nps]
    ideal_perf_compute = [base_perf_compute * (n / base_np) for n in nps]

    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Aggregated Throughput (Log Scale)",
            "Weak Scaling Efficiency",
            "Throughput Energy Efficiency",
            "Execution Time Breakdown"
        ),
        vertical_spacing=0.17,
        horizontal_spacing=0.08
    )

    # Increased subplot title size
    for annotation in fig['layout']['annotations']:
        annotation['font'] = dict(size=28)

    c_comp_th  = '#0072B2'
    c_all_th   = '#D55E00'
    c_comp_eff = '#56B4E9'
    c_all_eff  = '#E69F00'
    c_energy   = '#009E73'

    c_bar_comp = '#0072B2'
    c_bar_h2d  = '#CC79A7'
    c_bar_d2h  = '#F0E442'
    c_bar_mpi  = '#000000'

    # Increased line, marker, and annotation sizes
    lw_solid = 6
    lw_dash = 5
    m_size = 16
    anno_size = 24

    # Plot 1
    fig.add_trace(go.Scatter(x=nps_labels, y=perf_compute, mode='lines+markers', line=dict(color=c_comp_th, width=lw_solid), marker=dict(size=m_size), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=nps_labels, y=ideal_perf_compute, mode='lines', line=dict(color=c_comp_th, dash='dot', width=lw_dash), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=nps_labels, y=perf_all, mode='lines+markers', line=dict(color=c_all_th, width=lw_solid), marker=dict(size=m_size), showlegend=False), row=1, col=1)
    fig.add_trace(go.Scatter(x=nps_labels, y=ideal_perf_all, mode='lines', line=dict(color=c_all_th, dash='dot', width=lw_dash), showlegend=False), row=1, col=1)

    fig.add_annotation(x=nps_labels[-1], y=math.log10(perf_compute[-1]) if perf_compute[-1] > 0 else 0, text="FPGA Compute", font=dict(color=c_comp_th, size=anno_size), showarrow=False, xanchor='left', xshift=20, row=1, col=1)
    fig.add_annotation(x=nps_labels[-1], y=math.log10(perf_all[-1]) if perf_all[-1] > 0 else 0, text="Overall", font=dict(color=c_all_th, size=anno_size), showarrow=False, xanchor='left', xshift=20, row=1, col=1)

    # Plot 2
    fig.add_trace(go.Scatter(x=nps_labels, y=eff_compute, mode='lines+markers', line=dict(color=c_comp_eff, width=lw_solid), marker=dict(size=m_size), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=nps_labels, y=eff_all, mode='lines+markers', line=dict(color=c_all_eff, width=lw_solid), marker=dict(size=m_size), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=nps_labels, y=[100]*len(nps), mode='lines', line=dict(color='gray', dash='dash', width=lw_dash), showlegend=False), row=1, col=2)

    fig.add_annotation(x=nps_labels[-1], y=eff_compute[-1], text="Compute Eff", font=dict(color=c_comp_eff, size=anno_size), showarrow=False, xanchor='left', xshift=20, row=1, col=2)
    fig.add_annotation(x=nps_labels[-1], y=eff_all[-1], text="Overall Eff", font=dict(color=c_all_eff, size=anno_size), showarrow=False, xanchor='left', xshift=20, row=1, col=2)

    # Plot 3
    fig.add_trace(go.Scatter(x=nps_labels, y=energy_effs, mode='lines+markers', line=dict(color=c_energy, width=lw_solid), marker=dict(size=m_size), showlegend=False), row=2, col=1)
    fig.add_annotation(x=nps_labels[-1], y=energy_effs[-1], text="MC/s/W", font=dict(color=c_energy, size=anno_size), showarrow=False, xanchor='left', xshift=20, row=2, col=1)

    # Plot 4
    fig.add_trace(go.Bar(x=nps_labels, y=[m['pct_compute'] for m in metrics], name='FPGA Compute', marker_color=c_bar_comp), row=2, col=2)
    fig.add_trace(go.Bar(x=nps_labels, y=[m['pct_h2d'] for m in metrics], name='Host → Device', marker_color=c_bar_h2d), row=2, col=2)
    fig.add_trace(go.Bar(x=nps_labels, y=[m['pct_d2h'] for m in metrics], name='Device → Host', marker_color=c_bar_d2h), row=2, col=2)
    fig.add_trace(go.Bar(x=nps_labels, y=[m['pct_mpi_ex'] for m in metrics], name='MPI BC Exchange', marker_color=c_bar_mpi), row=2, col=2)

    # Increased axis label and tick sizes
    fig.update_xaxes(type='category', title_text="MPI Ranks", title_font=dict(size=26), tickfont=dict(size=20))
    fig.update_yaxes(type="log", title_text="Throughput (MC/s)", title_font=dict(size=26), tickfont=dict(size=20), row=1, col=1)
    fig.update_yaxes(title_text="Efficiency (%)", range=[0, 110], title_font=dict(size=26), tickfont=dict(size=20), row=1, col=2)
    fig.update_yaxes(title_text="Efficiency (MC/s/W)", rangemode="tozero", title_font=dict(size=26), tickfont=dict(size=20), row=2, col=1)
    fig.update_yaxes(title_text="Time Spent (%)", range=[0, 105], title_font=dict(size=26), tickfont=dict(size=20), row=2, col=2)

    # Increased layout dimensions and legend parameters
    fig.update_layout(
        barmode='stack',
        height=1000,
        width=1600,
        font=dict(size=22), 
        margin=dict(r=40, b=90, l=100, t=70), 
        hovermode="x unified",
        template="plotly_white",
        legend=dict(
            # title=dict(text="Execution Time Segments", font=dict(size=20)),
            orientation="h",
            yanchor="top",
            y=-0.12, 
            xanchor="left",
            x=0.47,
            font=dict(size=20)
        )
    )

    output_file = "paper_weak_scaling_v7"
    fig.write_html(f"{output_file}.html")
    try:
        fig.write_image(f"{output_file}.pdf", width=1600, height=1200, scale=3)
        print(f"Metrics rendered: {output_file}.html,pdf")
    except ValueError as e:  # PDF export needs the kaleido package
        print(f"Metrics rendered: {output_file}.html (no PDF: {e})")

if __name__ == "__main__":
    data = process_data(sys.argv[1] if len(sys.argv) > 1 else ".")
    print_timing_breakdown(data)
    generate_html_plots(data)
    generate_latex_metrics(data)