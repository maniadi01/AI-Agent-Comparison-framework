# AI Agent Comparison Framework

This framework provides an end-to-end, research-grade pipeline that systematically evaluates and benchmarks how different artificial intelligence paradigms handle complex navigation tasks.

## Agents Evaluated
- **Traditional:** `ReactiveAgent`, `QLearningReactiveAgent`
- **Deep RL:** `DeepRLAgent` (PPO)
- **Large Language Models:** `LLMAgent`, `EnhancedLLMAgent` (using Llama 3 via Groq)
- **Hybrid & Multimodal:** `HybridAgent`, `AdaptiveHybridAgent`, `VisionMemoryAgent` (using Llama 3.2 Vision)

## Environment
The system tests agents in a dynamic grid-based environment (AGV Warehouse) featuring obstacles, targets, and complexity scoring.

## Analytics
The core engine runs benchmarks asynchronously, tracks logic latency, calculates API costs vs performance (ROI), and performs rigorous statistical analysis (ANOVA and pairwise t-tests).

## Running the Framework
See `QUICKSTART.md` for full instructions.
