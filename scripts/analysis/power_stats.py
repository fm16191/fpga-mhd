#!/usr/bin/env python3

import argparse
import pandas as pd
import numpy as np
import plotly.graph_objects as go

def process_fpga_data(path):
    records = []
    with open(path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            # Stratix 10: <time> <node> <card> Input Power <W> Watts
            # Agilex 7  : <time> <card> Input Power <W> Watts
            if len(parts) >= 6 and "Input" in parts and parts[-1] == "Watts":
                try:
                    time_val = float(parts[0])
                    device = "_".join(parts[1:parts.index("Input")])
                    power_val = float(parts[-2])
                    records.append({'time': time_val, 'device': device, 'power': power_val})
                except ValueError:
                    pass

    if not records:
        raise ValueError("No valid power measurements found in the specified file.")

    df = pd.DataFrame(records)
    
    # Synchronize misaligned timestamps via interpolation
    df_pivot = df.pivot_table(index='time', columns='device', values='power').interpolate(method='index').ffill().bfill()
    return df_pivot

def calculate_statistics(df):
    stats = df.describe().T
    stats['variance'] = df.var()
    stats['skewness'] = df.skew()
    stats['kurtosis'] = df.kurt()

    columns = ['count', 'mean', 'std', 'variance', 'min', '25%', '50%', '75%', 'max', 'skewness', 'kurtosis']
    return stats[columns]

def generate_visualization(df):
    fig = go.Figure()
    
    for col in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df[col], mode='lines', name=col, opacity=0.8))

    fig.update_layout(
        title="FPGA Power Draw Time-Series Analysis",
        xaxis_title="Time (s)",
        yaxis_title="Power Consumed (W)",
        hovermode="x unified",
        template="plotly_white"
    )
    fig.show()

def extract_compute_phase(df, threshold=85.0):
    trigger_device = None
    for col in df.columns:
        if df[col].max() > threshold:
            trigger_device = col
            break
            
    if not trigger_device:
        raise ValueError(f"No FPGA exceeded the {threshold}W threshold.")

    active_mask = df[trigger_device] > threshold
    active_times = df.index[active_mask]
    
    start_time = active_times[0]
    end_time = active_times[-1]
    
    compute_df = df.loc[start_time:end_time].copy()
    
    print(f"Trigger: {trigger_device}. Truncate below {threshold}W. Time range {start_time:.2f}s to {end_time:.2f}s (Total: {len(compute_df)} timesteps).")
    return compute_df

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Analyze FPGA power draw statistics.")
    parser.add_argument("filepath", type=str, help="Path to the .energy file")
    parser.add_argument("--truncate", "-t", type=float, default=85.0, help="truncate threshold (Watts)")
    args = parser.parse_args()

    df_raw = process_fpga_data(args.filepath)
    
    if args.truncate:
        df_compute = extract_compute_phase(df_raw, threshold=args.truncate)
    else:
        df_compute = df_raw.copy()

    active_fpgas = [col for col in df_raw.columns if df_compute[col].mean() > args.truncate]
    print(f"Active FPGAs detected ({len(active_fpgas)}): {', '.join(active_fpgas)}")

    if active_fpgas:
        df_compute['ACTIVE_TOTAL_SUM'] = df_compute[active_fpgas].sum(axis=1)

    print("\n--- Descriptive Statistical Analysis per FPGA (Watts) ---")
    print(calculate_statistics(df_compute).to_string())
    
    # generate_visualization(df_compute)