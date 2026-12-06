"""
青河流域洪水预报系统
数据预处理模块

功能：
1. 校验四场洪水数据
2. 检查模型输入字段
3. 检查数据类型及数值有效性
4. 保存标准化的预处理数据
"""

from pathlib import Path
import pandas as pd
from data_validator import load_event


# 项目路径
BASE_DIR = Path(__file__).resolve().parent
EVENT_DIR = BASE_DIR / "events"
RESULT_DIR = BASE_DIR / "results"

# 创建结果目录
RESULT_DIR.mkdir(parents=True, exist_ok=True)

# 模型所需字段
REQUIRED_COLUMNS = [
    "面雨量P(mm)",
    "蒸发皿EM(mm)",
    "实测流量Q(m3/s)"
]


def preprocess_event(event_number):
    """处理单场洪水数据"""

    filename = f"event{event_number}.csv"
    input_path = EVENT_DIR / filename

    print(f"\n开始处理：{filename}")

    # 1. 检查文件是否存在
    if not input_path.exists():
        raise FileNotFoundError(f"找不到文件：{input_path}")

    # 2. 调用老师提供的数据校验器
    df, issues = load_event(str(input_path))

    if issues:
        raise ValueError(
            f"{filename} 数据校验失败：\n" +
            "\n".join(issues)
        )

    # 3. 检查必要字段
    missing_columns = [
        col for col in REQUIRED_COLUMNS
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"{filename} 缺少字段：{missing_columns}"
        )

    # 4. 转换模型输入字段为数值类型
    df = df.copy()

    for col in REQUIRED_COLUMNS:
        df[col] = pd.to_numeric(
            df[col], errors="raise"
        )

        if df[col].isna().any():
            raise ValueError(
                f"{filename} 的 {col} 存在缺失值"
            )

        if (df[col] < 0).any():
            raise ValueError(
                f"{filename} 的 {col} 存在负值"
            )

    # 5. 保存预处理结果
    output_path = RESULT_DIR / (
        f"event{event_number}_processed.csv"
    )

    df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"数据行数：{len(df)}")
    print(f"数据列数：{len(df.columns)}")
    print(f"保存位置：{output_path}")
    print("处理成功！")


def main():
    print("=" * 50)
    print("青河流域洪水数据预处理程序")
    print("=" * 50)

    try:
        for i in range(1, 5):
            preprocess_event(i)

        print("\n" + "=" * 50)
        print("四场洪水数据全部预处理完成！")
        print("=" * 50)

    except Exception as e:
        print("\n预处理失败：", e)
        raise


if __name__ == "__main__":
    main()
