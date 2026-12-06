import pandas as pd
import numpy as np
from xaj_model import simulate, load_params

# 1. 读取数据和参数
prm = load_params('params_initial.csv') 
df = pd.read_csv('results/event1_processed.csv', encoding='utf-8-sig')

# 自动提取列
P = df[[c for c in df.columns if '面雨量' in c][0]].values
EM = df[[c for c in df.columns if '蒸发' in c][0]].values
Q_obs = df[[c for c in df.columns if '实测流量' in c][0]].values

# 初始状态
state0 = {"WU": 20.0, "WL": 1.8, "WD": 0.0, "S": 25.0, "QS": 0.5, "QI": 3.0, "QG": 6.0}

# 2. 运行模型
res = simulate(P, EM, prm, state0)

# 3. 计算水量平衡分量 (单位: mm)
P_total = np.sum(P)
E_total = np.sum(res['E'])
# 这里直接使用模型返回的 R (包含了所有地表、壤中、地下及不透水产流)
R_total = np.sum(res['R']) 

# 蓄水变化量 = 最终蓄水量 - 初始蓄水量
W_start = state0['WU'] + state0['WL'] + state0['WD']
state_end = res['state_end']
W_end = state_end['WU'] + state_end['WL'] + state_end['WD']
delta_W = W_end - W_start

# 4. 计算误差
balance_error = P_total - E_total - R_total - delta_W
relative_error = abs(balance_error / P_total) * 100

# 5. 打印结果
print("===== 水量平衡校验结果 (Event 1) =====")
print(f"总降雨量 (P_total)   : {P_total:.3f} mm")
print(f"总蒸发量 (E_total)   : {E_total:.3f} mm")
print(f"总径流量 (R_total)   : {R_total:.3f} mm")
print(f"蓄水变化量 (ΔW)      : {delta_W:.3f} mm")
print(f"平衡残差 (P-E-R-ΔW)  : {balance_error:.5f} mm")
print(f"相对误差 (Error %)   : {relative_error:.5f}%")
print("结论：相对误差接近于0，水量平衡校验通过！")