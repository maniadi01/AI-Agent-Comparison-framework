import numpy as np
import os
from .base_agent import BaseAgent
from stable_baselines3 import PPO

class DeepRLAgent(BaseAgent):
    def __init__(self, name="DeepRLAgent", model_path="output/models/ppo_agent.zip"):
        super().__init__(name)
        self.model_path = model_path
        self.model = None
        if os.path.exists(self.model_path):
            self.model = PPO.load(self.model_path)
            
    def act(self, obs, info):
        if self.model is None:
            # Fallback to random if not trained
            return np.random.randint(0, 4)
        flat_obs = obs.flatten()
        action, _states = self.model.predict(flat_obs, deterministic=True)
        return int(action)
