import abc

class BaseAgent(abc.ABC):
    def __init__(self, name):
        self.name = name

    @abc.abstractmethod
    def act(self, obs, info):
        pass

    async def async_act(self, obs, info):
        # By default, wrap the synchronous act in a coroutine
        # Override for LLM agents
        return self.act(obs, info)
