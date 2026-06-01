# Quickstart Guide

## 1. Setup Environment
```bash
# Export your GROQ API key for the LLM and Vision agents
export GROQ_API_KEY="your_groq_api_key_here"
```

## 2. Install Dependencies
```bash
pip install -r requirements.txt
```

## 3. Train Models
To train the PPO Deep Reinforcement Learning Agent:
```bash
python agent_comparison/scripts/train_models.py
```

## 4. Run Benchmarks
Run the multi-agent asynchronous benchmark to generate the raw logs.
```bash
python agent_comparison/experiments/run_comparison.py --episodes 10
```

## 5. View Analytics Dashboard
Generate static graphs or view the live dashboard:
```bash
# Generate static PNGs
python agent_comparison/scripts/generate_graphs.py

# Launch Streamlit dashboard
streamlit run web_dashboards/dashboard.py
```
