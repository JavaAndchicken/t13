from fastapi import FastAPI
from app.database import engine, Base
from app.routers import experiments, comparisons

Base.metadata.create_all(bind=engine)

app = FastAPI(
    title="微生物生长曲线分析服务",
    description="接收时间序列OD数据，使用Logistic/Gompertz模型拟合，返回生长参数、预测数据、拟合优度及对照实验统计分析",
    version="1.1.0",
)

app.include_router(experiments.router)
app.include_router(comparisons.router)


@app.get("/health")
def health_check():
    return {"status": "ok", "service": "growth-curve-analyzer"}
