import streamlit as st
import requests

st.set_page_config(page_title="青河流域洪水预报工作台", layout="wide")
st.title("🌊 青河流域洪水预报工作台 (二期)")

st.sidebar.header("预报参数设置")
event_name = st.sidebar.selectbox("选择场次", ["event1", "event2", "event3", "event4"])
param_version = st.sidebar.text_input("参数版本", "v1")
api_base = "http://127.0.0.1:8000"

if st.sidebar.button("🚀 运行预报"):
    with st.spinner("模型计算中..."):
        try:
            res = requests.post(f"{api_base}/api/forecast?event_name={event_name}&param_version={param_version}")
            data = res.json()
            
            col1, col2, col3 = st.columns(3)
            col1.metric("确定性系数 (DC)", f"{data['DC']:.4f}")
            col2.metric("洪峰流量 (m³/s)", f"{data['peak_flow']:.2f}")
            col3.metric("预警状态", data.get('warning_status', '正常'))
            
            st.subheader("📈 过程线对比分析")
            plot_url = f"{api_base}/api/results/plot?event_name={event_name}"
            st.image(plot_url, caption=f"{event_name} 模拟与实测对比图")
            
        except Exception as e:
            st.error(f"请求失败，请确保后端已启动: {e}")

st.markdown("---")
st.markdown("© 2026 青河流域洪水预报系统 二期工程化交付")