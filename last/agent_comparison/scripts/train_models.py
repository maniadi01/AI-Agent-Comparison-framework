import os
import sys
from pathlib import Path
from stable_baselines3 import PPO

# Need to run as module or adjust path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from env.agv_grid_env import AGVGridEnv

def train_ppo(timesteps=10000):
    env = AGVGridEnv(grid_size=10, num_obstacles=15)
    
    # We need to flatten the observation space for MlpPolicy
    from gymnasium.wrappers import FlattenObservation
    env = FlattenObservation(env)
    
    model = PPO("MlpPolicy", env, verbose=1)
    
    print("Training PPO Agent...")
    model.learn(total_timesteps=timesteps)
    
    base_dir = Path(__file__).parent.parent.parent
    model_dir = base_dir / "output" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = model_dir / "ppo_agent.zip"
    model.save(model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_ppo()
