import os
import json
import base64
from io import BytesIO
import matplotlib.pyplot as plt
from groq import AsyncGroq
from .base_agent import BaseAgent
import numpy as np

class VisionMemoryAgent(BaseAgent):
    def __init__(self, name="VisionMemoryAgent", model="llama-3.2-11b-vision-preview"):
        super().__init__(name)
        self.model = model
        self.client = AsyncGroq(api_key=os.environ.get("GROQ_API_KEY", "dummy_key"))

    def _grid_to_image_base64(self, obs):
        fig, ax = plt.subplots(figsize=(3, 3))
        # 0=empty, 1=agent, 2=goal, 3=obstacle
        ax.imshow(obs, cmap='tab20c')
        ax.axis('off')
        buf = BytesIO()
        plt.savefig(buf, format='png', bbox_inches='tight', pad_inches=0)
        plt.close(fig)
        buf.seek(0)
        return base64.b64encode(buf.read()).decode('utf-8')

    async def async_act(self, obs, info):
        img_b64 = self._grid_to_image_base64(obs)
        prompt = """
You are an AI agent navigating a grid. The image shows the grid where you must reach the goal.
Respond with a JSON object containing 'action' mapping to: 0 (Up), 1 (Right), 2 (Down), 3 (Left).
"""
        try:
            chat_completion = await self.client.chat.completions.create(
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_b64}",
                                }
                            }
                        ]
                    }
                ],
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
            print(f"Vision LLM error: {e}")
            return np.random.randint(0, 4)

    def act(self, obs, info):
        raise NotImplementedError("Use async_act for VisionMemoryAgent")
