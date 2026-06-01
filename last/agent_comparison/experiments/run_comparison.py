import asyncio
import json
import argparse
from pathlib import Path

# Need to run as module or adjust path
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from env.agv_grid_env import AGVGridEnv
from agents.reactive_agent import ReactiveAgent, QLearningReactiveAgent
from agents.deep_rl_agent import DeepRLAgent
from agents.llm_agent import LLMAgent, EnhancedLLMAgent
from agents.hybrid_agent import HybridAgent, AdaptiveHybridAgent
from agents.vision_agent import VisionMemoryAgent
from core.runner import SimulationRunner
from core.stats import calculate_roi, perform_anova, calculate_cohens_d

async def run_benchmark(episodes=10, render=False):
    env = AGVGridEnv(grid_size=10, num_obstacles=15, render_mode="human" if render else None)
    
    agents = [
        ReactiveAgent(),
        QLearningReactiveAgent(),
        DeepRLAgent(),
        LLMAgent(),
        EnhancedLLMAgent(),
        HybridAgent(),
        AdaptiveHybridAgent(),
        VisionMemoryAgent()
    ]
    
    results = []
    
    for agent in agents:
        print(f"Running benchmark for {agent.name}...")
        runner = SimulationRunner(env, agent)
        agent_results = []
        for e in range(episodes):
            print(f"Episode {e+1}/{episodes}")
            res = await runner.run_episode(render=render)
            agent_results.append(res)
        results.extend(agent_results)
        
    # Process results
    summary = {}
    success_rates = {}
    
    for agent in agents:
        agent_data = [r for r in results if r["agent_name"] == agent.name]
        if not agent_data: continue
        
        success_rate = sum(1 for r in agent_data if r["success"]) / len(agent_data)
        avg_steps = sum(r["steps"] for r in agent_data) / len(agent_data)
        avg_latency = sum(r["latency_ms"] for r in agent_data) / len(agent_data)
        avg_reward = sum(r["total_reward"] for r in agent_data) / len(agent_data)
        
        # Estimate cost (dummy values for API)
        is_llm = "LLM" in agent.name or "Vision" in agent.name or "Hybrid" in agent.name
        cost = 0.5 if is_llm else 0.0
        roi = calculate_roi(success_rate, avg_latency, cost_per_1k_tokens=cost)
        
        summary[agent.name] = {
            "success_rate": success_rate,
            "avg_steps": avg_steps,
            "avg_latency_ms": avg_latency,
            "avg_reward": avg_reward,
            "roi": roi
        }
        
        success_rates[agent.name] = [1.0 if r["success"] else 0.0 for r in agent_data]

    anova_result = perform_anova(success_rates)
    
    final_report = {
        "summary": summary,
        "anova": anova_result,
        "raw_results": results
    }
    
    base_dir = Path(__file__).parent.parent.parent
    log_dir = base_dir / "output" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    
    with open(log_dir / "report.json", "w") as f:
        json.dump(final_report, f, indent=4)
        
    print(f"Benchmark complete. Results saved to {log_dir / 'report.json'}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    
    asyncio.run(run_benchmark(args.episodes, args.render))
