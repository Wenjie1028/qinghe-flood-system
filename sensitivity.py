import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from xaj_model import simulate, load_params, dc_coefficient

# 解决图表中文显示问题（针对 Windows 系统）
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False

# 1. 读取数据和参数
prm_base = load_params('params_initial.csv')
df = pd.read_csv('results/event1_processed.csv', encoding='utf-8-sig')

# 自动根据关键词提取列（兼容带单位的列名）
P = df[[c for c in df.columns if '面雨量' in c][0]].values
EM = df[[c for c in df.columns if '蒸发' in c][0]].values
Q_obs = df[[c for c in df.columns if '实测流量' in c][0]].values

# 设定 event1 的初始状态
state0 = {"WU": 20.0, "WL": 1.8, "WD": 0.0, "S": 25.0, "QS": 0.5, "QI": 3.0, "QG": 6.0}

# 2. 设置测试参数和变化幅度 (-20%, -10%, 0, 10%, 20%)
params_to_test = ['SM', 'KI']
percentages = [-0.2, -0.1, 0, 0.1, 0.2]
results = {p: {'percent': [], 'DC': []} for p in params_to_test}

# 3. 循环计算
for p_name in params_to_test:
    base_val = prm_base[p_name]
    for pct in percentages:
        prm_test = prm_base.copy()
        # 改变当前测试参数的值
        prm_test[p_name] = base_val * (1 + pct)
        
        # 运行模型并计算 DC
        res = simulate(P, EM, prm_test, state0)
        dc = dc_coefficient(Q_obs, res['Q'])
        
        results[p_name]['percent'].append(pct * 100)
        results[p_name]['DC'].append(dc)

# 4. 画图并保存
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for i, p_name in enumerate(params_to_test):
    axes[i].plot(results[p_name]['percent'], results[p_name]['DC'], marker='o', linestyle='-', color='b')
    axes[i].set_title(f'参数 {p_name} 敏感性分析')
    axes[i].set_xlabel('参数变化幅度 (%)')
    axes[i].set_ylabel('确定性系数 (DC)')
    axes[i].grid(True)

plt.tight_layout()
# 保存图片到 results 文件夹
plt.savefig('results/sensitivity_analysis.png', dpi=300)
print("✅ 敏感性分析图已成功保存至 results/sensitivity_analysis.png")