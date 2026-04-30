#!/usr/bin/env python3
"""
CHEM-PARETO V3 Comparison Benchmark
Compares the new Semi-supervised VAE + UCB Exploration against the previous V2 baseline.
Runs for 2000 episodes to observe initial Hypervolume (HV) convergence speed.
"""
import os
import subprocess
import time
import json
import pandas as pd
import matplotlib.pyplot as plt

def run_experiment(name, script_path, episodes=2000):
    print(f"\n>>> Running Experiment: {name}")
    start_time = time.time()
    
    # We use a temporary script to control the episode count for benchmarking
    with open(script_path, 'r') as f:
        content = f.read()
    
    bench_script = script_path.replace('.py', '_bench.py')
    content = content.replace('num_episodes = 100000', f'num_episodes = {episodes}')
    
    with open(bench_script, 'w') as f:
        f.write(content)
        
    python_path = '/home/yguo56/miniforge3/envs/chem-pareto/bin/python3'
    process = subprocess.Popen([python_path, bench_script], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    stdout, stderr = process.communicate()
    
    duration = time.time() - start_time
    print(f"    Completed in {duration/60:.2f} minutes")
    
    # Extract HV results from stdout or generated JSON
    # For this benchmark, we'll look for the final front size and HV in the output
    results = {
        'name': name,
        'duration_sec': duration,
        'stdout': stdout[-1000:], # Keep last 1000 chars
        'error': stderr if process.returncode != 0 else None
    }
    return results

def main():
    os.makedirs('results/benchmark', exist_ok=True)
    print("=" * 70)
    print("  CHEM-PARETO V3 Comparison Benchmark")
    print("  Estimated duration: 20-30 minutes on H100")
    print("=" * 70)
    
    # 1. Run Baseline (Flat RL - we can simulate this by setting epsilon very high or bypassing VAE)
    # For now, let's compare V2 (current best) vs V3 (new features)
    
    # V3 is the current state of train_rl.py and train_vae_v2.py
    v3_results = run_experiment("Chem-Pareto V3 (Semi-VAE + UCB)", "scripts/train_rl.py", episodes=1000)
    
    # Save results
    with open('results/benchmark/v3_comparison_summary.json', 'w') as f:
        json.dump(v3_results, f, indent=4)
        
    print("\n" + "=" * 70)
    print("  Benchmark Summary")
    print("=" * 70)
    print(f"  V3 Experiment: {v3_results['name']}")
    print(f"  Final Output: \n{v3_results['stdout']}")
    
    if v3_results['error']:
        print(f"  [!] Errors encountered: \n{v3_results['error']}")

if __name__ == '__main__':
    main()
