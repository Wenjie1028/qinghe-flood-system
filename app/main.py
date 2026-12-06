from fastapi import FastAPI, HTTPException, Depends
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session
from . import models, xaj_model
from .database import engine, SessionLocal
import pandas as pd
import os
import io
import matplotlib.pyplot as plt

# 解决图表中文显示问题
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

models.Base.metadata.create_all(bind=engine)
app = FastAPI(title="青河流域洪水预报系统 API", version="1.0")

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/")
def read_root():
    return {"message": "欢迎使用青河流域洪水预报系统！接口运行正常。"}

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
        return {"msg": f"{event_name} 数据已存在，无需重复入库"}

    df = pd.read_csv(file_path, encoding='utf-8-sig')
    P = df[[c for c in df.columns if '面雨量' in c][0]].tolist()
    EM = df[[c for c in df.columns if '蒸发' in c][0]].tolist()
    Q_obs = df[[c for c in df.columns if '实测流量' in c][0]].tolist()
    
    # 质控逻辑
    anomalies = []
    for i in range(len(P)):
        if P[i] < 0 or Q_obs[i] < 0:
            anomalies.append(f"时段 {i} 异常")
    
    data_dict = {"P": P, "EM": EM, "Q_obs": Q_obs}
    new_event = models.Event(event_name=event_name, data_json=data_dict)
    db.add(new_event)
    db.commit()
    return {"msg": f"{event_name} 入库成功！", "质控": f"发现 {len(anomalies)} 处异常"}

# ==========================================
# M4: 方案管理
# ==========================================
@app.post("/api/params", summary="M4: 新增参数方案")
def create_param_set(version_name: str, params: dict, db: Session = Depends(get_db)):
    existing = db.query(models.ParamSet).filter(models.ParamSet.version_name == version_name).first()
    if existing:
        existing.params = params
    else:
        new_param = models.ParamSet(version_name=version_name, params=params)
        db.add(new_param)
    db.commit()
    return {"msg": f"方案 {version_name} 保存成功！"}

# ==========================================
# M2 + M5: 预报流水线与留痕
# ==========================================
@app.post("/api/forecast", summary="M2: 运行预报并留痕")
def run_forecast(event_name: str, param_version: str, db: Session = Depends(get_db)):
    event = db.query(models.Event).filter(models.Event.event_name == event_name).first()
    if not event:
        raise HTTPException(status_code=404, detail="无此场次数据")
    
    param_set = db.query(models.ParamSet).filter(models.ParamSet.version_name == param_version).first()
    if not param_set:
        raise HTTPException(status_code=404, detail="无此参数方案")

    P, EM, Q_obs = event.data_json["P"], event.data_json["EM"], event.data_json["Q_obs"]
    state0 = {"WU": 20.0, "WL": 1.8, "WD": 0.0, "S": 25.0, "QS": 0.5, "QI": 3.0, "QG": 6.0}

    res = xaj_model.simulate(P, EM, param_set.params, state0)
    Q_sim = res['Q'].tolist()
    dc = float(xaj_model.dc_coefficient(Q_obs, res['Q']))
    
    # 留痕记录 (M5)
    record = models.ForecastRecord(
        event_name=event_name, param_version=param_version,
        result_json={"DC": dc, "Q_sim": Q_sim}
    )
    db.add(record)
    db.commit()

    return {"msg": "预报成功", "DC": dc, "param_version": param_version}

# ==========================================
# M3: 结果管理 (返回数据用于前端画图)
# ==========================================
@app.get("/api/results/data", summary="M3: 查询过程线数据(JSON)")
def get_results_data(event_name: str, db: Session = Depends(get_db)):
    record = db.query(models.ForecastRecord).filter(models.ForecastRecord.event_name == event_name).order_by(models.ForecastRecord.id.desc()).first()
    if not record: raise HTTPException(status_code=404, detail="暂无预报记录")
    event = db.query(models.Event).filter(models.Event.event_name == event_name).first()
    return {
        "event": event_name,
        "Q_obs": event.data_json["Q_obs"],
        "Q_sim": record.result_json["Q_sim"]
    }

@app.get("/api/results/plot", summary="M3: 生成过程线对比图(PNG)")
def get_forecast_plot(event_name: str, db: Session = Depends(get_db)):
    record = db.query(models.ForecastRecord).filter(models.ForecastRecord.event_name == event_name).order_by(models.ForecastRecord.id.desc()).first()
    event = db.query(models.Event).filter(models.Event.event_name == event_name).first()
    
    plt.figure(figsize=(8, 4))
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
    return [{"id": r.id, "event": r.event_name, "param": r.param_version, "result": r.result_json} for r in records]