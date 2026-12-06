
"""
青河流域洪水预报系统
参数自动率定模块

率定场：event1、event2、event3
独立检验场：event4

优化算法：Differential Evolution
目标：最大化三场率定洪水的平均 DC
"""

from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import differential_evolution

from xaj_model import (
    load_params,
    simulate,
    dc_coefficient,
    rmse
)


# ==================================================
# 1. 路径设置
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

PARAM_FILE = BASE_DIR / "params_initial.csv"
INDEX_FILE = BASE_DIR / "events_index.csv"


# ==================================================
# 2. 参数名称及其参考范围
# ==================================================

PARAM_NAMES = [
    "K", "WUM", "WLM", "WDM",
    "C", "B", "IM", "SM",
    "EX", "KI", "KG", "CS",
    "CI", "CG", "KE", "X"
]

BOUNDS = [
    (0.7, 1.1),
    (10, 25),
    (50, 90),
    (10, 40),
    (0.1, 0.2),
    (0.1, 0.5),
    (0, 0.05),
    (15, 40),
    (0.5, 2.0),
    (0.1, 0.4),
    (0.05, 0.25),
    (0.4, 0.8),
    (0.5, 0.9),
    (0.9, 0.99),
    (6, 18),
    (0, 0.4)
]


# ==================================================
# 3. 读取初始参数和洪水初始状态
# ==================================================

initial_params = load_params(str(PARAM_FILE))

index_df = pd.read_csv(
    INDEX_FILE,
    encoding="utf-8-sig"
)


def get_state(event_number):
    """读取对应洪水的初始状态"""

    event_name = f"event{event_number}"

    rows = index_df[
        index_df["场次编号"] == event_name
    ]

    if len(rows) != 1:
        raise ValueError(
            f"无法找到唯一的 {event_name} 初始状态"
        )

    row = rows.iloc[0]

    mapping = {
        "WU": "初始WU(mm)",
        "WL": "初始WL(mm)",
        "WD": "初始WD(mm)",
        "S": "初始S(mm)",
        "QS": "初始QS(m³/s)",
        "QI": "初始QI(m³/s)",
        "QG": "初始QG(m³/s)"
    }

    return {
        key: float(row[column])
        for key, column in mapping.items()
    }


# ==================================================
# 4. 读取洪水数据
# ==================================================

events = {}

for i in range(1, 5):

    name = f"event{i}"

    file_path = (
        RESULT_DIR /
        f"{name}_processed.csv"
    )

    df = pd.read_csv(
        file_path,
        encoding="utf-8-sig"
    )

    events[name] = {
        "P": df["面雨量P(mm)"].to_numpy(dtype=float),
        "EM": df["蒸发皿EM(mm)"].to_numpy(dtype=float),
        "Q_obs": df["实测流量Q(m3/s)"].to_numpy(dtype=float),
        "state": get_state(i),
        "time": df["时间"] if "时间" in df.columns
                else np.arange(len(df))
    }


# ==================================================
# 5. 将优化变量转换为参数字典
# ==================================================

def vector_to_params(x):

    return {
        name: float(value)
        for name, value in zip(PARAM_NAMES, x)
    }


# ==================================================
# 6. 定义联合率定目标函数
# ==================================================

history = []


def objective(x):

    params = vector_to_params(x)

    dc_values = []

    for name in ["event1", "event2", "event3"]:

        event = events[name]

        output = simulate(
            event["P"],
            event["EM"],
            params,
            event["state"]
        )

        dc = dc_coefficient(
            event["Q_obs"],
            output["Q"]
        )

        dc_values.append(dc)

    mean_dc = float(np.mean(dc_values))

    # 优化器执行最小化，因此使用 1 - 平均DC
    return 1.0 - mean_dc


# ==================================================
# 7. 优化过程记录
# ==================================================

def callback(xk, convergence):

    params = vector_to_params(xk)

    current_dc = []

    for name in ["event1", "event2", "event3"]:

        event = events[name]

        output = simulate(
            event["P"],
            event["EM"],
            params,
            event["state"]
        )

        current_dc.append(
            dc_coefficient(
                event["Q_obs"],
                output["Q"]
            )
        )

    mean_dc = float(np.mean(current_dc))

    history.append({
        "迭代次数": len(history) + 1,
        "event1_DC": current_dc[0],
        "event2_DC": current_dc[1],
        "event3_DC": current_dc[2],
        "平均DC": mean_dc,
        "目标函数": 1.0 - mean_dc
    })

    print(
        f"第 {len(history)} 代："
        f"平均DC={mean_dc:.6f}"
    )


# ==================================================
# 8. 执行参数优化
# ==================================================

def calibrate():

    print("=" * 60)
    print("开始新安江模型参数联合率定")
    print("率定场：event1、event2、event3")
    print("独立检验场：event4")
    print("=" * 60)

    x0 = np.array([
        initial_params[name]
        for name in PARAM_NAMES
    ])

    result = differential_evolution(
        objective,
        bounds=BOUNDS,
        maxiter=80,
        popsize=8,
        tol=0.001,
        mutation=(0.5, 1.0),
        recombination=0.7,
        seed=42,
        x0=x0,
        callback=callback,
        polish=True,
        workers=1,
        updating="immediate",
        disp=True
    )

    best_params = vector_to_params(result.x)

    print("\n参数优化结束")
    print("优化器是否成功：", result.success)
    print("优化器信息：", result.message)
    print("率定目标函数：", result.fun)

    return best_params


# ==================================================
# 9. 保存率定参数
# ==================================================

def save_params(params):

    df = pd.read_csv(
        PARAM_FILE,
        encoding="utf-8-sig"
    )

    for name, value in params.items():

        df.loc[
            df["参数"] == name,
            "参数值"
        ] = value

    output_path = (
        RESULT_DIR / "calibrated_params.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n率定参数已保存：", output_path)


# ==================================================
# 10. 评价四场洪水
# ==================================================

def evaluate(params):

    metrics = []

    for name, event in events.items():

        output = simulate(
            event["P"],
            event["EM"],
            params,
            event["state"]
        )

        dc = dc_coefficient(
            event["Q_obs"],
            output["Q"]
        )

        error = rmse(
            event["Q_obs"],
            output["Q"]
        )

        metrics.append({
            "洪水场次": name,
            "用途": "率定" if name != "event4" else "独立检验",
            "DC": dc,
            "RMSE": error
        })

        # 保存模拟结果
        result_df = pd.DataFrame({
            "时段序号": np.arange(1, len(output["Q"]) + 1),
            "实测流量Q(m3/s)": event["Q_obs"],
            "模拟流量Q(m3/s)": output["Q"]
        })

        result_df.to_csv(
            RESULT_DIR / f"{name}_calibrated.csv",
            index=False,
            encoding="utf-8-sig"
        )

        # 绘制过程线
        plt.figure(figsize=(11, 5))

        plt.plot(
            event["Q_obs"],
            label="Observed",
            linewidth=2
        )

        plt.plot(
            output["Q"],
            label="Simulated",
            linewidth=2
        )

        plt.xlabel("Time Step (6h)")
        plt.ylabel("Discharge (m3/s)")
        plt.title(f"{name} Calibrated Hydrograph")
        plt.legend()
        plt.grid(alpha=0.3)

        plt.tight_layout()

        plt.savefig(
            RESULT_DIR / f"{name}_calibrated.png",
            dpi=300
        )

        plt.close()

    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(
        RESULT_DIR / "calibration_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n===== 四场洪水评价结果 =====")
    print(metrics_df.to_string(index=False))

    return metrics_df


# ==================================================
# 11. 保存优化历史
# ==================================================

def save_history():

    if history:

        pd.DataFrame(history).to_csv(
            RESULT_DIR / "calibration_history.csv",
            index=False,
            encoding="utf-8-sig"
        )


# ==================================================
# 12. 主程序
# ==================================================

def main():

    best_params = calibrate()

    save_params(best_params)

    metrics = evaluate(best_params)

    save_history()

    test_dc = float(
        metrics.loc[
            metrics["洪水场次"] == "event4",
            "DC"
        ].iloc[0]
    )

    print("\n===== 独立检验结果 =====")
    print(f"event4 DC = {test_dc:.6f}")

    if test_dc >= 0.85:
        print("达到老师要求：event4 DC >= 0.85")
    else:
        print("暂未达到 event4 DC >= 0.85")
        print("需要进一步分析率定效果和参数敏感性。")

    print("\n参数率定程序运行结束！")


if __name__ == "__main__":
    main()
