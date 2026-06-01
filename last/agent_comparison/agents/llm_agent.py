import os
import json
import numpy as np
from groq import AsyncGroq
from .base_agent import BaseAgent

class LLMAgent(BaseAgent):
    def __init__(self, name="LLMAgent", model="llama-3.3-70b-versatile"):
        super().__init__(name)
        self.model = model
        self.client = AsyncGroq(api_key=os.environ.get("GROQ_API_KEY", "dummy_key"))

    def _grid_to_string(self, obs):
        grid_str = ""
        for row in obs:
            row_str = ""
            for cell in row:
                if cell == 0: row_str += ". "
                elif cell == 1: row_str += "A "
                elif cell == 2: row_str += "G "
                elif cell == 3: row_str += "X "
            grid_str += row_str.strip() + "\n"
        return grid_str

    async def async_act(self, obs, info):
        grid_str = self._grid_to_string(obs)
        prompt = f"""
You are an AI agent 'A' navigating a grid to reach the goal 'G'. 'X' represents obstacles. '.' represents empty space.
Current grid:
{grid_str}

Respond with only a JSON object containing the key 'action' and a value representing the direction to move: 
0 for Up, 1 for Right, 2 for Down, 3 for Left.
Do not output anything else.
"""
        try:
            chat_completion = await self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            response = json.loads(chat_completion.choices[0].message.content)
            action = int(response.get("action", 0))
            if action not in [0, 1, 2, 3]:
                action = 0
            return action
        except Exception as e:
            print(f"LLM error: {e}")
            return np.random.randint(0, 4)

    def act(self, obs, info):
        raise NotImplementedError("Use async_act for LLMAgent")
        
class EnhancedLLMAgent(LLMAgent):
    def __init__(self, name="EnhancedLLMAgent", model="llama-3.3-70b-versatile"):
        super().__init__(name, model)
        self.memory = []

    async def async_act(self, obs, info):
        grid_str = self._grid_to_string(obs)
        memory_str = "\n".join([f"Step {i}: moved {m}" for i, m in enumerate(self.memory[-5:])])
        
        prompt = f"""
You are an AI agent 'A' navigating a grid to reach the goal 'G'. 'X' represents obstacles. '.' represents empty space.
Current grid:
{grid_str}

Recent memory:
{memory_str}

Use Chain-of-Thought reasoning. First, output a 'reasoning' string explaining your logic to avoid loops and obstacles. 
Then, output an 'action' integer: 0 for Up, 1 for Right, 2 for Down, 3 for Left.
Respond with a JSON object containing 'reasoning' and 'action'.
"""
        try:
            chat_completion = await self.client.chat.completions.create(
                messages=[{"role": "user", "content": prompt}],
                model=self.model,
                temperature=0.0,
                response_format={"type": "json_object"}
            )
            response = json.loads(chat_completion.choices[0].message.content)
            action = int(response.get("action", 0))
            if action not in [0, 1, 2, 3]:
                action = 0
            self.memory.append(action)
            return action
        except Exception as e:
            print(f"LLM error: {e}")
            action = np.random.randint(0, 4)
            self.memory.append(action)
            return action
