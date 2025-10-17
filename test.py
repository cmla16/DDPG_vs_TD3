import gymnasium as gym

# Crée l'environnement
env = gym.make("LunarLanderContinuous-v2")  #environnement LunarLander

# Affiche des informations générales
print("Observation space:", env.observation_space)
print("Action space:", env.action_space)

# Vérifie que c'est bien un espace continu
print("Type d'espace d'action :", type(env.action_space))

# Fait une étape aléatoire pour tester
obs, info = env.reset(seed=0)
print("Observation initiale:", obs)

action = env.action_space.sample()
print("Action échantillonnée:", action)

obs, reward, terminated, truncated, info = env.step(action)
print("Nouvelle observation:", obs)
print("Récompense:", reward)
print("Terminé:", terminated, "Tronqué:", truncated)
