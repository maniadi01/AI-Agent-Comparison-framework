import json
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import seaborn as sns

def generate_graphs():
    base_dir = Path(__file__).parent.parent.parent
    report_path = base_dir / "output" / "logs" / "report.json"
    fig_dir = base_dir / "output" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    
    if not report_path.exists():
        print(f"No report data found at {report_path}. Run experiments first.")
        return
        
    with open(report_path, "r") as f:
        report_data = json.load(f)
        
    summary = report_data.get("summary", {})
    df = pd.DataFrame.from_dict(summary, orient='index').reset_index()
    df.rename(columns={'index': 'Agent'}, inplace=True)
    
    if df.empty:
        print("Empty report data.")
        return
        
    # 1. Bar Chart - Success Rates
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x='Agent', y='success_rate')
    plt.title('Agent Success Rates')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(fig_dir / 'performance_comparison_bar.png')
    plt.close()
    
    # 2. Scatter Plot - Efficiency
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df, x='avg_latency_ms', y='success_rate', hue='Agent', size='roi', sizes=(50, 400))
    plt.title('Efficiency Scatter Plot (Latency vs Success Rate)')
    plt.tight_layout()
    plt.savefig(fig_dir / 'efficiency_scatter.png')
    plt.close()
    
    print(f"Graphs generated successfully in {fig_dir}")

if __name__ == "__main__":
    generate_graphs()
