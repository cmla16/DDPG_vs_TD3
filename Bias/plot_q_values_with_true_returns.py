
import json
import matplotlib.pyplot as plt
import numpy as np
import glob
import re
import csv
from collections import defaultdict

def plot_q_values():
    """
    Plots the average Q-values for DDPG and TD3 algorithms, and overlays the 
    true returns for both algorithms from CSV files, using consistent colors.
    """
    # Define color palette first to be used by all plots
    colors = {'DDPG': 'C0', 'TD3': 'C1'}

    # --- 1. Find and Group Q-Value Files ---
    all_files = glob.glob('./*_qf*.json')
    ddpg_files = [f for f in all_files if 'ddpg' in f]
    td3_files = [f for f in all_files if 'td3' in f]
    td3_runs = defaultdict(list)
    for f in td3_files:
        match = re.search(r'__(\d+)__\d+_qf', f)
        if match: td3_runs[match.group(1)].append(f)

    # --- 2. Process TD3 Runs (take the min of q1/q2) ---
    td3_processed_runs = []
    for run_id in sorted(td3_runs.keys()):
        files = td3_runs[run_id]
        if len(files) != 2: continue
        q1_file, q2_file = (files[0], files[1]) if 'qf1' in files[0] else (files[1], files[0])
        with open(q1_file, 'r') as f: data1 = json.load(f)
        with open(q2_file, 'r') as f: data2 = json.load(f)
        t1, q1 = np.array([d[1] for d in data1]), np.array([d[2] for d in data1])
        t2, q2 = np.array([d[1] for d in data2]), np.array([d[2] for d in data2])
        common_t = np.linspace(max(t1[0], t2[0]), min(t1[-1], t2[-1]), num=1000)
        q1_interp, q2_interp = np.interp(common_t, t1, q1), np.interp(common_t, t2, q2)
        td3_processed_runs.append({'timesteps': common_t, 'q_values': np.minimum(q1_interp, q2_interp)})

    # --- 3. Process and Plot Q-Value Curves ---
    fig, ax = plt.subplots(figsize=(12, 8))
    all_ddpg_runs = []
    for file_path in ddpg_files:
        with open(file_path, 'r') as f: data = json.load(f)
        all_ddpg_runs.append({'timesteps': [d[1] for d in data], 'q_values': [d[2] for d in data]})
    algo_runs = {'DDPG': all_ddpg_runs, 'TD3': td3_processed_runs}

    for algo_name, runs_data in algo_runs.items():
        if not runs_data: continue
        max_timestep = min([max(run['timesteps']) for run in runs_data])
        master_timesteps = np.linspace(0, max_timestep, num=1000)
        interpolated_q_values = [np.interp(master_timesteps, run['timesteps'], run['q_values']) for run in runs_data]
        mean_q, std_q = np.mean(interpolated_q_values, axis=0), np.std(interpolated_q_values, axis=0)
        ax.plot(master_timesteps, mean_q, label=f'Moyenne Q-Value {algo_name}', color=colors[algo_name])
        ax.fill_between(master_timesteps, mean_q - std_q, mean_q + std_q, alpha=0.2, color=colors[algo_name], label=f'Écart-type {algo_name}')

    # --- 4. Add True Returns for DDPG and TD3 ---
    true_return_files = [
        {'algo': 'DDPG', 'path': './true_returns-DDPG.csv', 'color': colors['DDPG'], 'marker': 'x'},
        {'algo': 'TD3', 'path': './true_returns-TD3.csv', 'color': colors['TD3'], 'marker': '+'}
    ]

    for file_info in true_return_files:
        true_returns_by_timestep = defaultdict(list)
        csv_path = file_info['path']
        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                for row in reader:
                    if not row or len(row) < 3: continue
                    true_returns_by_timestep[int(float(row[0]))].append(float(row[2]))
            
            avg_timesteps = sorted(true_returns_by_timestep.keys())
            avg_returns = [np.mean(true_returns_by_timestep[t]) for t in avg_timesteps]
            ax.plot(avg_timesteps, avg_returns, color=file_info['color'], marker=file_info['marker'], linestyle='--', zorder=5, label=f"{file_info['algo']} True Return")
        except FileNotFoundError:
            print(f"Avertissement : {csv_path} non trouvé. Le tracé des 'true returns' est ignoré.")

    # --- 5. Finalize Plot ---
    ax.set_title("Comparaison des Q-Values Estimées et des Retours Réels", fontsize=16)
    ax.set_xlabel("Timesteps", fontsize=12)
    ax.set_ylabel("Average Q-Value", fontsize=12)
    ax.legend()
    ax.grid(True)

    caption = """
    Figure 4 : Comparaison de la Q-value estimée et des retours réels pour DDPG et TD3.
    Les courbes pleines représentent les Q-values estimées. Les lignes pointillées avec marqueurs
    représentent les retours réels ('true returns') moyens pour chaque algorithme à des pas de temps spécifiques.
    """
    fig.text(0.5, -0.02, "", ha='center', fontsize=12, wrap=True)
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.25)
    
    plt.savefig('./q_values_plot_with_true_returns.png', dpi=300, bbox_inches='tight')
    plt.show()

if __name__ == '__main__':
    plot_q_values()
