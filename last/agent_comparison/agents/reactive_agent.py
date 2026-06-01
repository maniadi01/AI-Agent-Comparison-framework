import numpy as np
import random
from .base_agent import BaseAgent

class ReactiveAgent(BaseAgent):
    def __init__(self, name="ReactiveAgent"):
        super().__init__(name)

    def act(self, obs, info):
        # A simple heuristic: move towards the goal, avoid immediate obstacles
        agent_loc = np.array(info['agent_location'])
        target_loc = np.array(info['target_location'])
        
        # Actions: 0: Up, 1: Right, 2: Down, 3: Left
        dy = target_loc[0] - agent_loc[0]
        dx = target_loc[1] - agent_loc[1]
        
        preferred_actions = []
        if dy > 0: preferred_actions.append(2) # Down
        elif dy < 0: preferred_actions.append(0) # Up
        
        if dx > 0: preferred_actions.append(1) # Right
        elif dx < 0: preferred_actions.append(3) # Left
            
        if not preferred_actions:
            preferred_actions = [0, 1, 2, 3]
            
        # Try preferred actions first, avoiding obstacles
        for action in preferred_actions:
            if self._is_safe(action, agent_loc, obs):
                return action
                
        # If preferred actions are blocked, pick any safe action
        all_actions = [0, 1, 2, 3]
        random.shuffle(all_actions)
        for action in all_actions:
            if self._is_safe(action, agent_loc, obs):
                return action
                
        # If trapped, do random
        return random.choice([0, 1, 2, 3])
        
    def _is_safe(self, action, agent_loc, obs):
        grid_size = obs.shape[0]
        dy, dx = 0, 0
        if action == 0: dy = -1
        elif action == 1: dx = 1
        elif action == 2: dy = 1
        elif action == 3: dx = -1
        
        new_y = agent_loc[0] + dy
        new_x = agent_loc[1] + dx
        
        if new_y < 0 or new_y >= grid_size or new_x < 0 or new_x >= grid_size:
            return False
            
        if obs[new_y, new_x] == 3: # obstacle
            return False
            
        return True

class QLearningReactiveAgent(BaseAgent):
    def __init__(self, name="QLearningReactiveAgent", grid_size=10, alpha=0.1, gamma=0.99, epsilon=0.1):
        super().__init__(name)
        self.q_table = {}
        self.grid_size = grid_size
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        
    def _get_state_key(self, obs, info):
        # Simplify state to relative distance and nearby obstacles for smaller state space
        agent_loc = tuple(info['agent_location'])
        return agent_loc
        
    def act(self, obs, info):
        state_key = self._get_state_key(obs, info)
        if random.uniform(0, 1) < self.epsilon:
            return random.choice([0, 1, 2, 3]) # Explore
            
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(4)
            
        return int(np.argmax(self.q_table[state_key]))
        
    def update(self, obs, info, action, reward, next_obs, next_info):
        state_key = self._get_state_key(obs, info)
        next_state_key = self._get_state_key(next_obs, next_info)
        
        if state_key not in self.q_table:
            self.q_table[state_key] = np.zeros(4)
        if next_state_key not in self.q_table:
            self.q_table[next_state_key] = np.zeros(4)
            
        best_next_action = np.argmax(self.q_table[next_state_key])
        td_target = reward + self.gamma * self.q_table[next_state_key][best_next_action]
        td_error = td_target - self.q_table[state_key][action]
        
        self.q_table[state_key][action] += self.alpha * td_error
