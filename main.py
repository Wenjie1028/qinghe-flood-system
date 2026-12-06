
"""
青河流域洪水预报系统
主程序：新安江模型正向模拟
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

from xaj_model import (
    load_params,
    simulate,
    dc_coefficient,
    rmse
)

BASE_DIR = Path(__file__).resolve().parent
RESULT_DIR = BASE_DIR / "results"
PARAM_FILE = BASE_DIR / "params_initial.csv"

RESULT_DIR.mkdir(exist_ok=True)

# 初始参数
params = load_params(str(PARAM_FILE))

# 四场洪水对应的初始状态
# 先读取老师提供的洪水索引，后续从中提取准确状态
index_df = pd.read_csv(
    BASE_DIR / "events_index.csv",
    encoding="utf-8-sig"
)



def get_initial_state(event_number):
    """根据洪水场次读取对应的初始状态"""

    event_name = f"event{event_number}"

    # 根据场次编号查找对应记录
    matched = index_df[
        index_df["场次编号"] == event_name
    ]

    if len(matched) != 1:
        raise ValueError(
            f"无法唯一找到 {event_name} 的初始状态"
        )

    row = matched.iloc[0]

    # 中文数据列名与模型状态变量的对应关系
    state_mapping = {
        "WU": "初始WU(mm)",
        "WL": "初始WL(mm)",
        "WD": "初始WD(mm)",
        "S": "初始S(mm)",
        "QS": "初始QS(m³/s)",
        "QI": "初始QI(m³/s)",
        "QG": "初始QG(m³/s)"
    }

    state0 = {
        key: float(row[column])
        for key, column in state_mapping.items()
    }

    return state0



def run_event(event_number):
    """运行单场洪水模拟"""

    print(f"\n开始模拟 event{event_number}")

    data = pd.read_csv(
        RESULT_DIR / f"event{event_number}_processed.csv",
        encoding="utf-8-sig"
    )

    state0 = get_initial_state(event_number)

    result = simulate(
        data["面雨量P(mm)"],
        data["蒸发皿EM(mm)"],
        params,
        state0
    )

    observed = data["实测流量Q(m3/s)"]
    simulated = result["Q"]

    dc = dc_coefficient(observed, simulated)
    error = rmse(observed, simulated)

    print(f"DC  = {dc:.4f}")
    print(f"RMSE = {error:.4f}")

    # 保存模拟流量
    output = data.copy()
    output["模拟流量Q(m3/s)"] = simulated

    output.to_csv(
        RESULT_DIR / f"event{event_number}_simulation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    # 绘制洪水过程线
    plt.figure(figsize=(10, 5))

    plt.plot(
        range(len(observed)),
        observed,
        label="Observed",
        marker="o"
    )

    plt.plot(
        range(len(simulated)),
        simulated,
        label="Simulated",
        marker="."
    )

    plt.xlabel("Time Step (6h)")
    plt.ylabel("Discharge (m3/s)")
    plt.title(f"Flood Event {event_number}")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        RESULT_DIR / f"event{event_number}_hydrograph.png",
        dpi=300
    )

    plt.close()

    return {
        "event": f"event{event_number}",
        "DC": dc,
        "RMSE": error
    }


def main():

    metrics = []

    for i in range(1, 5):
        metrics.append(run_event(i))

    metrics_df = pd.DataFrame(metrics)

    metrics_df.to_csv(
        RESULT_DIR / "initial_metrics.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n初始参数模拟评价结果：")
    print(metrics_df.to_string(index=False))

    print("\n模拟完成！")


if __name__ == "__main__":
    main()
