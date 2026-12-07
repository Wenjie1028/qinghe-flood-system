from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from . import models, xaj_model
from .database import engine, SessionLocal
import pandas as pd
import numpy as np
import os
import io
import matplotlib.pyplot as plt
import smtplib
from email.mime.text import MIMEText
from email.header import Header

# 解决图表中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 自动建表
models.Base.metadata.create_all(bind=engine)
app = FastAPI(title="青河流域洪水预报系统 API", version="2.0 (完全体)")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/")
def read_root():
    return {"message": "欢迎使用青河流域洪水预报系统！已集成 M1-M5 & O1-O3。"}

# ==========================================
# 🔔 选做 O2: 预警推送功能
# ==========================================
def send_warning_email(peak_flow):
    sender = '2426017511@qq.com'
    auth_code = 'kbnncukmpkmkebhg'
    receiver = '2426017511@qq.com'
    
    msg = MIMEText(f"【洪水预警】系统检测到 {peak_flow:.2f} m³/s 的洪峰流量，已超过警戒阈值，请相关部门注意防范！", 'plain', 'utf-8')
    msg['Subject'] = Header('青河流域洪水预警通知', 'utf-8')
    msg['From'] = sender
    msg['To'] = receiver
    
    try:
        server = smtplib.SMTP_SSL('smtp.qq.com', 465)
        server.login(sender, auth_code)
        server.sendmail(sender, [receiver], msg.as_string())
        server.quit()
        print("预警邮件发送成功！")
    except Exception as e:
        print("邮件发送失败:", e)

# ==========================================
# M1: 数据入库与质控
# ==========================================
@app.post("/api/events/init", summary="M1: 将CSV数据入库并质控")
def init_event_data(event_name: str, db: Session = Depends(get_db)):
    file_path = f"results/{event_name}_processed.csv"
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail=f"找不到数据文件: {file_path}")
    
    existing = db.query(models.Event).filter(models.Event.event_name == event_name).first()
    if existing:
        return {"msg": f"{event_name} 数据已存在"}

    df = pd.read_csv(file_path, encoding='utf-8-sig')
    P = df[[c for c in df.columns if '面雨量' in c][0]].tolist()
    EM = df[[c for c in df.columns if '蒸发' in c][0]].tolist()
    Q_obs = df[[c for c in df.columns if '实测流量' in c][0]].tolist()
    
    # 质控
    anomalies = [i for i in range(len(P)) if P[i] < 0 or Q_obs[i] < 0]
    
    new_event = models.Event(event_name=event_name, data_json={"P": P, "EM": EM, "Q_obs": Q_obs})
    db.add(new_event)
    db.commit()
    return {"msg": f"{event_name} 入库成功", "质控结果": f"发现 {len(anomalies)} 处异常"}

# ==========================================
# M4: 方案管理
# ==========================================
@app.post("/api/params", summary="M4: 新增参数方案")
def create_param_set(version_name: str, params: dict, db: Session = Depends(get_db)):
    existing = db.query(models.ParamSet).filter(models.ParamSet.version_name == version_name).first()
    if existing:
        existing.params = params
    else:
        db.add(models.ParamSet(version_name=version_name, params=params))
    db.commit()
    return {"msg": f"方案 {version_name} 保存成功！"}

# ==========================================
# M2 + M5 + O2: 基础预报与留痕、预警
# ==========================================
@app.post("/api/forecast", summary="M2+M5+O2: 运行预报、留痕并自动预警")
def run_forecast(event_name: str, param_version: str, db: Session = Depends(get_db)):
    event = db.query(models.Event).filter(models.Event.event_name == event_name).first()
    param_set = db.query(models.ParamSet).filter(models.ParamSet.version_name == param_version).first()
    if not event or not param_set:
        raise HTTPException(status_code=404, detail="数据或参数不存在")

    P, EM, Q_obs = event.data_json["P"], event.data_json["EM"], event.data_json["Q_obs"]
    state0 = {"WU": 20.0, "WL": 1.8, "WD": 0.0, "S": 25.0, "QS": 0.5, "QI": 3.0, "QG": 6.0}

    res = xaj_model.simulate(P, EM, param_set.params, state0)
    Q_sim = res['Q'].tolist()
    dc = float(xaj_model.dc_coefficient(Q_obs, res['Q']))
    peak_flow = max(Q_sim)
    
    # O2: 判断是否触发预警 (假设 300 为阈值)
    warning_status = "正常"
    if peak_flow > 300:
        warning_status = "触发预警！"
        send_warning_email(peak_flow)

    # M5: 留痕
    record = models.ForecastRecord(
        event_name=event_name, param_version=param_version,
        result_json={"DC": dc, "Q_sim": Q_sim, "peak": peak_flow}
    )
    db.add(record)
    db.commit()

    return {"msg": "预报成功", "DC": dc, "peak_flow": peak_flow, "warning_status": warning_status}

# ==========================================
# M3: 结果管理与基础对比图
# ==========================================
@app.get("/api/results/plot", summary="M3: 生成基础过程线对比图")
def get_forecast_plot(event_name: str, db: Session = Depends(get_db)):
    record = db.query(models.ForecastRecord).filter(models.ForecastRecord.event_name == event_name).order_by(models.ForecastRecord.id.desc()).first()
    event = db.query(models.Event).filter(models.Event.event_name == event_name).first()
    if not record or not event: raise HTTPException(status_code=404, detail="无记录")
    
    plt.figure(figsize=(10, 5))
    plt.plot(event.data_json["Q_obs"], label='Observed', color='blue')
    plt.plot(record.result_json["Q_sim"], label='Simulated', color='orange', linestyle='--')
    plt.title(f'{event_name} Compare')
    plt.legend()
    plt.grid(True)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()
    return StreamingResponse(buf, media_type="image/png")

# ==========================================
# M5: 留痕记录查询
# ==========================================
@app.get("/api/records", summary="M5: 查询所有预报留痕记录")
def get_all_records(db: Session = Depends(get_db)):
    records = db.query(models.ForecastRecord).all()
    return [{"id": r.id, "event": r.event_name, "result": r.result_json} for r in records]

# ==========================================
# 🌟 选做 O1: 实时校正
# ==========================================
@app.get("/api/forecast/corrected", summary="O1: 实时校正预报")
def corrected_forecast(event_name: str, param_version: str, db: Session = Depends(get_db)):
    event = db.query(models.Event).filter(models.Event.event_name == event_name).first()
    param_set = db.query(models.ParamSet).filter(models.ParamSet.version_name == param_version).first()
    if not event or not param_set: raise HTTPException(status_code=404, detail="无数据")
    
    P, EM, Q_obs = event.data_json["P"], event.data_json["EM"], event.data_json["Q_obs"]
    state0 = {"WU": 20.0, "WL": 1.8, "WD": 0.0, "S": 25.0, "QS": 0.5, "QI": 3.0, "QG": 6.0}
    Q_sim = xaj_model.simulate(P, EM, param_set.params, state0)['Q']
    
    Q_corr = np.zeros_like(Q_sim)
    Q_corr[0] = Q_sim[0]
    for t in range(1, len(Q_sim)):
        error = Q_obs[t-1] - Q_sim[t-1]
        Q_corr[t] = Q_sim[t] + 0.8 * error
        
    return {"msg": "校正完成", "Q_obs": Q_obs, "Q_sim_corrected": Q_corr.tolist()}

# ==========================================
# 🌟 选做 O3: 集合预报
# ==========================================
@app.get("/api/forecast/ensemble", summary="O3: 集合预报置信区间图")
def ensemble_forecast(event_name: str, param_version: str, db: Session = Depends(get_db)):
    event = db.query(models.Event).filter(models.Event.event_name == event_name).first()
    param_set = db.query(models.ParamSet).filter(models.ParamSet.version_name == param_version).first()
    if not event or not param_set: raise HTTPException(status_code=404, detail="无数据")
    
    P_base = np.array(event.data_json["P"])
    EM = event.data_json["EM"]
    state0 = {"WU": 20.0, "WL": 1.8, "WD": 0.0, "S": 25.0, "QS": 0.5, "QI": 3.0, "QG": 6.0}
    
    ensemble_results = []
    for i in range(20):
        P_perturbed = P_base * np.random.uniform(0.9, 1.1, size=len(P_base))
        res = xaj_model.simulate(P_perturbed, EM, param_set.params, state0)
        ensemble_results.append(res['Q'])
        
    ensemble_array = np.array(ensemble_results)
    q10 = np.percentile(ensemble_array, 10, axis=0)
    q50 = np.percentile(ensemble_array, 50, axis=0)
    q90 = np.percentile(ensemble_array, 90, axis=0)
    
    plt.figure(figsize=(10, 5))
    t = np.arange(len(P_base))
    plt.fill_between(t, q10, q90, color='lightblue', alpha=0.5, label='80% 置信区间')
    plt.plot(t, q50, color='blue', label='中位数预报')
    plt.title(f'{event_name} 集合预报')
    plt.legend()
    plt.grid(True)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png')
    buf.seek(0)
    plt.close()
    return StreamingResponse(buf, media_type="image/png")