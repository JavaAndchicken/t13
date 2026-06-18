from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime


class DataPointCreate(BaseModel):
    time_hours: float = Field(..., ge=0, description="时间点（小时）")
    od_value: float = Field(..., ge=0, description="光密度值（OD）")


class DataPointOut(BaseModel):
    id: int
    time_hours: float
    od_value: float

    model_config = {"from_attributes": True}


class ExperimentCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=256, description="实验名称")
    description: Optional[str] = Field(None, max_length=1024, description="实验描述")
    organism: Optional[str] = Field(None, max_length=128, description="微生物名称")
    data_points: List[DataPointCreate] = Field(..., min_length=3, description="时间序列数据点，至少3个")


class ExperimentOut(BaseModel):
    id: int
    name: str
    description: Optional[str]
    organism: Optional[str]
    created_at: datetime
    data_points: List[DataPointOut] = []

    model_config = {"from_attributes": True}


class FittingRequest(BaseModel):
    model_name: str = Field("logistic", pattern="^(logistic|gompertz|both)$", description="拟合模型：logistic / gompertz / both")
    predict_hours: float = Field(4.0, ge=0, le=48, description="预测未来时长（小时）")
    smooth: bool = Field(False, description="是否使用Savitzky-Golay滤波平滑数据")
    smooth_window: int = Field(5, ge=3, le=15, description="SG滤波窗口大小（必须为奇数）")
    smooth_polyorder: int = Field(2, ge=1, le=4, description="SG滤波多项式阶数")
    robust_loss: bool = Field(False, description="是否使用Huber鲁棒损失函数（替代普通最小二乘）")
    huber_delta: float = Field(0.05, gt=0, le=0.5, description="Huber损失阈值，越小对异常值越敏感")


class PredictionPoint(BaseModel):
    time_hours: float
    predicted_od: float


class FittingResultOut(BaseModel):
    id: int
    model_name: str
    max_growth_rate: Optional[float] = None
    lag_time: Optional[float] = None
    asymptote_od: Optional[float] = None
    initial_od: Optional[float] = None
    r_squared: Optional[float] = None
    parameters: Optional[dict] = None
    prediction: Optional[List[PredictionPoint]] = None
    preprocessing: Optional[dict] = None
    created_at: datetime

    model_config = {"from_attributes": True}


class FittingResponse(BaseModel):
    experiment_id: int
    results: List[FittingResultOut]


class ExperimentSummary(BaseModel):
    id: int
    name: str
    organism: Optional[str]
    created_at: datetime
    data_point_count: int
    fitting_count: int

    model_config = {"from_attributes": True}


class GroupDefinition(BaseModel):
    label: str = Field(..., min_length=1, max_length=64, description="组名，如'对照组'/'加药组'")
    experiment_ids: List[int] = Field(..., min_length=2, description="该组包含的实验ID列表，至少2个")


class GroupFittingOptions(BaseModel):
    model_name: str = Field("logistic", pattern="^(logistic|gompertz)$", description="拟合模型")
    smooth: bool = Field(True, description="是否SG平滑")
    smooth_window: int = Field(5, ge=3, le=15)
    smooth_polyorder: int = Field(2, ge=1, le=4)
    robust_loss: bool = Field(True, description="是否Huber损失")
    huber_delta: float = Field(0.02, gt=0, le=0.5)


class ComparisonRequest(BaseModel):
    group_a: GroupDefinition
    group_b: GroupDefinition
    parameter: str = Field("max_growth_rate", pattern="^(max_growth_rate|lag_time|asymptote_od|initial_od)$", description="要比较的生长参数")
    fitting_options: GroupFittingOptions = GroupFittingOptions()
    bootstrap_n: int = Field(2000, ge=500, le=10000, description="Bootstrap重采样次数")
    confidence_level: float = Field(0.95, ge=0.80, le=0.99, description="置信水平")


class BootstrapStats(BaseModel):
    group_label: str
    parameter: str
    n_samples: int
    original_mean: float
    original_std: float
    bootstrap_mean: float
    bootstrap_std: float
    ci_lower: float
    ci_upper: float
    confidence_level: float
    bootstrap_samples: List[float]
    boxplot: dict


class TestResult(BaseModel):
    test_name: str
    test_type: str
    statistic: float
    p_value: float
    significant: bool
    alpha: float
    interpretation: str


class ComparisonResponse(BaseModel):
    comparison_id: int
    parameter: str
    group_a_stats: BootstrapStats
    group_b_stats: BootstrapStats
    tests: List[TestResult]
    boxplot_data: dict
    created_at: datetime
