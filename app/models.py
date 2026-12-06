from sqlalchemy import Column, Integer, String, JSON
from .database import Base

# M1: 数据入库表
class Event(Base):
    __tablename__ = "events"
    id = Column(Integer, primary_key=True, index=True)
    event_name = Column(String, unique=True, index=True) # 如 event1
    data_json = Column(JSON) # 把一期的 P、EM、Q 数据整体存成 JSON

# M4: 方案管理表（参数版本化）
class ParamSet(Base):
    __tablename__ = "param_sets"
    id = Column(Integer, primary_key=True, index=True)
    version_name = Column(String, unique=True) # 如 "V1默认参数", "V2率定后"
    params = Column(JSON) # 存 16 个参数的字典

# M5: 预报记录留痕表
class ForecastRecord(Base):
    __tablename__ = "forecast_records"
    id = Column(Integer, primary_key=True, index=True)
    event_name = Column(String)
    param_version = Column(String)
    result_json = Column(JSON) # 存算出来的模拟流量过程线数据