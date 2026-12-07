import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xaj_model import load_params, simulate, dc_coefficient, rmse
import os

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

def run_event(event_name, prm):
    file_path = f"results/{event_name}_processed.csv"
    if not os.path.exists(file_path):
        return None
    df = pd.read_csv(file_path, encoding='utf-8-sig')
    P = df[[c for c in df.columns if '面雨量' in c][0]].values
    EM = df[[c for c in df.columns if '蒸发' in c][0]].values
    Q_obs = df[[c for c in df.columns if '实测流量' in c][0]].values
    
    state0 = {"WU": 20.0, "WL": 1.8, "WD": 0.0, "S": 25.0, "QS": 0.5, "QI": 3.0, "QG": 6.0}
    
    res = simulate(P, EM, prm, state0)
    Q_sim = res['Q']
    
    dc = dc_coefficient(Q_obs, Q_sim)
    rmse_val = rmse(Q_obs, Q_sim)
    
    # 画图
    plt.figure(figsize=(10, 5))
    plt.plot(Q_obs, label='Observed')
    plt.plot(Q_sim, label='Simulated', linestyle='--')
    plt.title(f'{event_name} Calibrated')
    plt.legend()
    plt.savefig(f"results/{event_name}_calibrated.png")
    plt.close()
    
    return {"event": event_name, "DC": dc, "RMSE": rmse_val}

def main():
    prm = load_params('params_initial.csv') # 如果你有一期最终率定的csv，这里改路径
    events = ['event1', 'event2', 'event3', 'event4']
    metrics = []
    for ev in events:
        print(f"开始模拟 {ev}")
        m = run_event(ev, prm)
        if m: metrics.append(m)
        
    df_m = pd.DataFrame(metrics)
    print("\n初始参数模拟评价结果：")
    print(df_m)
    df_m.to_csv("results/initial_metrics.csv", index=False)
    print("模拟完成！")

if __name__ == "__main__":
    main()