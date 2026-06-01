import time
import asyncio
import numpy as np

class SimulationRunner:
    def __init__(self, env, agent):
        self.env = env
        self.agent = agent

    async def run_episode(self, render=False):
        obs, info = self.env.reset()
        if render:
            self.env.render()
            
        total_reward = 0
        steps = 0
        start_time = time.time()
        success = False
        
        terminated, truncated = False, False
        while not (terminated or truncated):
            action = await self.agent.async_act(obs, info)
            
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            steps += 1
            
            if render:
                self.env.render()
                await asyncio.sleep(0.1) # slow down for visual
                
            if terminated:
                success = True
                
        end_time = time.time()
        latency_ms = (end_time - start_time) * 1000 / max(1, steps)
        
        return {
            "agent_name": self.agent.name,
            "success": success,
            "steps": steps,
            "total_reward": total_reward,
            "latency_ms": latency_ms
        }
