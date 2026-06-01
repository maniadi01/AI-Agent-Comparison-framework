import gymnasium as gym
from gymnasium import spaces
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

class AGVGridEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, grid_size=10, num_obstacles=15):
        super().__init__()
        self.grid_size = grid_size
        self.num_obstacles = num_obstacles
        self.render_mode = render_mode
        
        # Actions: 0: Up, 1: Right, 2: Down, 3: Left
        self.action_space = spaces.Discrete(4)
        
        # Observation space: the grid itself. 0=empty, 1=agent, 2=goal, 3=obstacle
        self.observation_space = spaces.Box(
            low=0, high=3, shape=(grid_size, grid_size), dtype=np.int32
        )
        
        self._action_to_direction = {
            0: np.array([-1, 0]), # Up
            1: np.array([0, 1]),  # Right
            2: np.array([1, 0]),  # Down
            3: np.array([0, -1])  # Left
        }
        
    def _get_obs(self):
        obs = np.zeros((self.grid_size, self.grid_size), dtype=np.int32)
        for obs_pos in self._obstacles:
            obs[obs_pos[0], obs_pos[1]] = 3
        obs[self._target_location[0], self._target_location[1]] = 2
        obs[self._agent_location[0], self._agent_location[1]] = 1
        return obs
        
    def _get_info(self):
        # Calculate complexity score based on distance and obstacle density
        dist = np.linalg.norm(self._agent_location - self._target_location, ord=1)
        return {
            "distance": dist,
            "complexity_score": self.num_obstacles / (self.grid_size * self.grid_size),
            "agent_location": self._agent_location.tolist(),
            "target_location": self._target_location.tolist(),
            "obstacles": [obs.tolist() for obs in self._obstacles]
        }
        
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        self._agent_location = np.array([0, 0])
        self._target_location = np.array([self.grid_size - 1, self.grid_size - 1])
        
        self._obstacles = []
        while len(self._obstacles) < self.num_obstacles:
            pos = np.array([self.np_random.integers(0, self.grid_size), self.np_random.integers(0, self.grid_size)])
            if np.array_equal(pos, self._agent_location) or np.array_equal(pos, self._target_location):
                continue
            if not any(np.array_equal(pos, obs) for obs in self._obstacles):
                self._obstacles.append(pos)
                
        self.current_step = 0
        self.max_steps = 100
        
        return self._get_obs(), self._get_info()

    def step(self, action):
        direction = self._action_to_direction[action]
        new_location = self._agent_location + direction
        
        # Check bounds
        if np.any(new_location < 0) or np.any(new_location >= self.grid_size):
            new_location = self._agent_location
            reward = -5.0 # penalty for hitting wall
        else:
            # Check obstacles
            hit_obstacle = any(np.array_equal(new_location, obs) for obs in self._obstacles)
            if hit_obstacle:
                new_location = self._agent_location
                reward = -5.0 # penalty for hitting obstacle
            else:
                reward = -1.0 # step penalty
                self._agent_location = new_location
                
        self.current_step += 1
        
        terminated = np.array_equal(self._agent_location, self._target_location)
        if terminated:
            reward = 100.0
            
        truncated = self.current_step >= self.max_steps
        
        return self._get_obs(), reward, terminated, truncated, self._get_info()
        
    def render(self):
        if self.render_mode == "human":
            obs = self._get_obs()
            for row in obs:
                row_str = ""
                for cell in row:
                    if cell == 0: row_str += ". "
                    elif cell == 1: row_str += "A "
                    elif cell == 2: row_str += "G "
                    elif cell == 3: row_str += "X "
                print(row_str)
            print("-" * (self.grid_size * 2))

    def render_matplotlib(self):
        obs = self._get_obs()
        fig, ax = plt.subplots(figsize=(5, 5))
        
        # Colors: 0=empty (white), 1=agent (blue), 2=goal (green), 3=obstacle (black)
        cmap = ListedColormap(['white', 'blue', 'green', 'black'])
        ax.imshow(obs, cmap=cmap, vmin=0, vmax=3)
        
        # Grid lines
        ax.set_xticks(np.arange(-.5, self.grid_size, 1), minor=True)
        ax.set_yticks(np.arange(-.5, self.grid_size, 1), minor=True)
        ax.grid(which="minor", color="gray", linestyle='-', linewidth=1)
        ax.tick_params(which="minor", size=0)
        ax.set_xticklabels([])
        ax.set_yticklabels([])
        
        return fig
