import streamlit as st
import json
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
import os
import sys
import asyncio
import matplotlib.pyplot as plt

base_dir = Path(__file__).parent.parent
sys.path.append(str(base_dir))

from agent_comparison.env.agv_grid_env import AGVGridEnv
from agent_comparison.agents.reactive_agent import ReactiveAgent, QLearningReactiveAgent
from agent_comparison.agents.deep_rl_agent import DeepRLAgent
from agent_comparison.agents.llm_agent import LLMAgent, EnhancedLLMAgent
from agent_comparison.agents.hybrid_agent import HybridAgent, AdaptiveHybridAgent
from agent_comparison.agents.vision_agent import VisionMemoryAgent

st.set_page_config(page_title="AI Agent Comparison Framework", layout="wide")

st.title("🤖 AI Agent Comparison Framework Dashboard")
st.markdown("### Industrial AGV Warehouse Logistics Analytics")
report_path = base_dir / "output" / "logs" / "report.json"

if not report_path.exists():
    st.warning(f"No report data found at {report_path}. Please run the simulation experiments first.")
    st.stop()

with open(report_path, "r") as f:
    report_data = json.load(f)

summary = report_data.get("summary", {})
anova = report_data.get("anova", {})

df = pd.DataFrame.from_dict(summary, orient='index').reset_index()
df.rename(columns={'index': 'Agent'}, inplace=True)

tab1, tab2, tab3, tab4 = st.tabs(["📊 Performance Overview", "🎯 Radar Analysis", "📈 Statistical Validation", "⚔️ Live Showdown"])

with tab1:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Success Rates")
        fig1 = px.bar(df, x='Agent', y='success_rate', color='Agent', title="Task Success Rate by Agent", labels={'success_rate': 'Success Rate'})
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        st.subheader("Return on Intelligence (ROI)")
        fig2 = px.scatter(df, x='avg_latency_ms', y='success_rate', color='Agent', size='roi', hover_name='Agent', title="Efficiency Scatter Plot (Latency vs Success Rate)", labels={'avg_latency_ms': 'Average Latency (ms)', 'success_rate': 'Success Rate'})
        st.plotly_chart(fig2, use_container_width=True)

with tab2:
    st.subheader("Agent Architecture Radar Comparison")
    
    # Normalize for radar
    df_radar = df.copy()
    for col in ['success_rate', 'avg_reward', 'roi']:
        df_radar[col] = df_radar[col] / df_radar[col].max() if df_radar[col].max() > 0 else 0
    
    if df_radar['avg_latency_ms'].max() > 0:
        df_radar['avg_latency_ms'] = 1 - (df_radar['avg_latency_ms'] / df_radar['avg_latency_ms'].max())
    if df_radar['avg_steps'].max() > 0:
        df_radar['avg_steps'] = 1 - (df_radar['avg_steps'] / df_radar['avg_steps'].max())
    
    fig = go.Figure()
    categories = ['Success', 'Reward', 'ROI', 'Speed', 'Path Efficiency']
    
    for i, row in df_radar.iterrows():
        fig.add_trace(go.Scatterpolar(
            r=[row['success_rate'], row['avg_reward'], row['roi'], row['avg_latency_ms'], row['avg_steps']],
            theta=categories,
            fill='toself',
            name=row['Agent']
        ))
    fig.update_layout(polar=dict(radialaxis=dict(visible=True, range=[0, 1])), showlegend=True)
    st.plotly_chart(fig, use_container_width=True)

with tab3:
    st.subheader("Mathematical Validation")
    st.markdown("#### ANOVA Test Results")
    st.write(f"**F-Value**: {anova.get('f_value', 'N/A')}")
    st.write(f"**P-Value**: {anova.get('p_value', 'N/A')}")
    
    p_val = anova.get('p_value', None)
    if p_val is not None:
        if p_val < 0.05:
            st.success("The performance difference between agents is statistically significant (p < 0.05).")
        else:
            st.warning("The performance difference between agents is not statistically significant.")

with tab4:
    st.subheader("Live Agent Showdown")
    
    agent_classes = {
        "ReactiveAgent": ReactiveAgent,
        "QLearningReactiveAgent": QLearningReactiveAgent,
        "DeepRLAgent": DeepRLAgent,
        "LLMAgent": LLMAgent,
        "EnhancedLLMAgent": EnhancedLLMAgent,
        "HybridAgent": HybridAgent,
        "AdaptiveHybridAgent": AdaptiveHybridAgent,
        "VisionMemoryAgent": VisionMemoryAgent
    }
    
    col1, col2 = st.columns(2)
    with col1:
        agent1_name = st.selectbox("Select Agent 1", list(agent_classes.keys()), index=0)
    with col2:
        agent2_name = st.selectbox("Select Agent 2", list(agent_classes.keys()), index=1)
        
    start_sim = st.button("Start Showdown")
    
    if start_sim:
        st.markdown(f"**{agent1_name} vs {agent2_name}**")
        
        env1 = AGVGridEnv(grid_size=10, num_obstacles=15)
        env2 = AGVGridEnv(grid_size=10, num_obstacles=15)
        
        # Ensure identical initial states for a fair showdown
        obs1, info1 = env1.reset(seed=42)
        obs2, info2 = env2.reset(seed=42)
        
        a1 = agent_classes[agent1_name]()
        a2 = agent_classes[agent2_name]()
        
        col_fig1, col_fig2 = st.columns(2)
        placeholder1 = col_fig1.empty()
        placeholder2 = col_fig2.empty()
        
        async def run_showdown():
            term1, trunc1 = False, False
            term2, trunc2 = False, False
            
            o1, i1 = obs1, info1
            o2, i2 = obs2, info2
            
            while not (term1 or trunc1) or not (term2 or trunc2):
                if not (term1 or trunc1):
                    fig1 = env1.render_matplotlib()
                    placeholder1.pyplot(fig1)
                    plt.close(fig1)
                    
                    act1 = await a1.async_act(o1, i1)
                    o1, r1, term1, trunc1, i1 = env1.step(act1)
                    
                if not (term2 or trunc2):
                    fig2 = env2.render_matplotlib()
                    placeholder2.pyplot(fig2)
                    plt.close(fig2)
                    
                    act2 = await a2.async_act(o2, i2)
                    o2, r2, term2, trunc2, i2 = env2.step(act2)
                    
                await asyncio.sleep(0.5)
                
            # Final render
            fig1 = env1.render_matplotlib()
            placeholder1.pyplot(fig1)
            plt.close(fig1)
            
            fig2 = env2.render_matplotlib()
            placeholder2.pyplot(fig2)
            plt.close(fig2)
            
            if term1: col_fig1.success(f"{agent1_name} reached the goal!")
            else: col_fig1.warning(f"{agent1_name} failed.")
            
            if term2: col_fig2.success(f"{agent2_name} reached the goal!")
            else: col_fig2.warning(f"{agent2_name} failed.")
            
        asyncio.run(run_showdown())
