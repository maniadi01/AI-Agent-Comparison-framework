from .base_agent import BaseAgent
from .reactive_agent import ReactiveAgent
from .llm_agent import LLMAgent
import numpy as np

class HybridAgent(BaseAgent):
    def __init__(self, name="HybridAgent", model="llama-3.3-70b-versatile"):
        super().__init__(name)
        self.reactive = ReactiveAgent()
        self.llm = LLMAgent(model=model)
        self.memory = []

    async def async_act(self, obs, info):
        # Hybrid logic: try reactive, if it results in oscillating or getting stuck, call LLM
        action = self.reactive.act(obs, info)
        
        # Simple loop detection
        self.memory.append(tuple(info['agent_location']))
        if len(self.memory) > 4:
            self.memory.pop(0)
            if len(set(self.memory)) <= 2:
                # We are stuck oscillating between 2 spaces. Call LLM!
                action = await self.llm.async_act(obs, info)
                self.memory.clear() # clear memory after taking LLM action
                
        return action

    def act(self, obs, info):
        raise NotImplementedError("Use async_act for HybridAgent")

class AdaptiveHybridAgent(BaseAgent):
    def __init__(self, name="AdaptiveHybridAgent", model="llama-3.3-70b-versatile", complexity_threshold=0.12):
        super().__init__(name)
        self.reactive = ReactiveAgent()
        self.llm = LLMAgent(model=model)
        self.complexity_threshold = complexity_threshold

    async def async_act(self, obs, info):
        # Meta-learning approach: look at environment complexity score
        complexity = info.get('complexity_score', 0)
        if complexity > self.complexity_threshold:
            # Complex environment, skip fast reactive and go straight to LLM
            return await self.llm.async_act(obs, info)
        else:
            return self.reactive.act(obs, info)

    def act(self, obs, info):
        raise NotImplementedError("Use async_act for AdaptiveHybridAgent")
