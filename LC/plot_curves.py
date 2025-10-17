import json
import matplotlib.pyplot as plt
import numpy as np
import glob
from collections import defaultdict

def moving_average(data, window_size):
    """Calcule la moyenne mobile avec une fenêtre donnée."""
    if window_size <= 1:
        return data  # Pas de lissage nécessaire
    
    # Crée un noyau (kernel) pour la convolution
    window = np.ones(window_size) / window_size
    
    # Applique la convolution (moyenne mobile)
    return np.convolve(data, window, mode='same')

def plot_learning_curves():
    """
    Plots learning curves for DDPG and TD3 algorithms from JSON data files,
    avec lissage des courbes moyennes.
    """
    # Find all JSON files in the current directory
    file_paths = glob.glob('./*.json')
    
    # Group files by algorithm
    algo_data = defaultdict(list)
    for f in file_paths:
        if 'ddpg' in f.lower():
            algo_data['DDPG'].append(f)
        elif 'td3' in f.lower():
            algo_data['TD3'].append(f)

    # Paramètre de lissage: Ajustez cette valeur pour changer l'intensité du lissage
    SMOOTHING_WINDOW = 5 # Exemple de fenêtre de lissage

    plt.style.use('seaborn-v0_8-whitegrid')
    fig, ax = plt.subplots(figsize=(12, 8))

    # Define a color palette
    colors = {'DDPG': 'C0', 'TD3': 'C1'}

    for algo_name, files in algo_data.items():
        all_returns = []
        all_timesteps = []

        for file_path in files:
            with open(file_path, 'r') as f:
                data = json.load(f)
                timesteps = [item[1] for item in data]
                returns = [item[2] for item in data]
                all_timesteps.append(timesteps)
                all_returns.append(returns)

        # Interpolate returns onto a common set of timesteps for averaging
        max_timestep = max([max(ts) for ts in all_timesteps if ts]) if all_timesteps else 0
        common_timesteps = np.linspace(0, max_timestep, num=500)
        
        interpolated_returns = []
        for i in range(len(files)):
            # Triez les données pour l'interpolation
            sorted_indices = np.argsort(all_timesteps[i])
            sorted_timesteps = np.array(all_timesteps[i])[sorted_indices]
            sorted_returns = np.array(all_returns[i])[sorted_indices]
            
            # Gérer les timesteps dupliqués
            unique_timesteps, unique_indices = np.unique(sorted_timesteps, return_index=True)
            unique_returns = sorted_returns[unique_indices]

            interpolated = np.interp(common_timesteps, unique_timesteps, unique_returns)
            interpolated_returns.append(interpolated)

        mean_returns = np.mean(interpolated_returns, axis=0)
        std_returns = np.std(interpolated_returns, axis=0)

        # LISSAGE
        smoothed_mean_returns = moving_average(mean_returns, SMOOTHING_WINDOW)

        # Plotting the smoothed mean learning curve
        label_mean = f'Moyenne lissée {algo_name}'
        # Vous pouvez inclure la taille de la fenêtre dans le label si vous voulez
        # label_mean = f'Moyenne lissée {algo_name} (f={SMOOTHING_WINDOW})' 
        ax.plot(common_timesteps, smoothed_mean_returns, label=label_mean, color=colors[algo_name], linewidth=2)
        
        # Plotting the standard deviation (écart-type) around the smoothed mean
        ax.fill_between(common_timesteps, smoothed_mean_returns - std_returns, smoothed_mean_returns + std_returns, 
                        alpha=0.2, color=colors[algo_name], label=f'Écart-type {algo_name}')

    # --- Figure Customization ---

    # 1. Title (in French)
    ax.set_title("Courbes d'apprentissage LISSÉES : DDPG vs. TD3", fontsize=16)

    # 3. Labels and Scales
    ax.set_xlabel('Timesteps', fontsize=12)
    ax.set_ylabel('Episodic Return', fontsize=12)
    ax.tick_params(axis='both', which='major', labelsize=10)
    # Utilisez 'loc='upper left' ou ajustez la position pour ne pas masquer les courbes
    ax.legend(fontsize=10, loc='upper left') 
    ax.grid(True)
    
    # 2. Caption (in French, position adjusted)
    caption = f"""
    Figure 1 : Comparaison des performances de DDPG et TD3. 
    La ligne pleine représente le retour moyen lissé (fenêtre = {SMOOTHING_WINDOW}), et la zone ombrée l'écart-type.
    """
    fig.text(0.5, 0.02, "", ha='center', fontsize=12, wrap=True)

    # Adjust layout to make room for the caption
    plt.tight_layout()
    plt.subplots_adjust(bottom=0.2)
    
    # Save the figure
    plt.savefig('./learning_curves_lissees.png', dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == '__main__':
    plot_learning_curves()