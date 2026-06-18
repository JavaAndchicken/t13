from sqlalchemy import Column, Integer, String, Float, DateTime, JSON, ForeignKey
from sqlalchemy.orm import relationship
from datetime import datetime, timezone
from app.database import Base


class Experiment(Base):
    __tablename__ = "experiments"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(256), nullable=False)
    description = Column(String(1024), nullable=True)
    organism = Column(String(128), nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    data_points = relationship("DataPoint", back_populates="experiment", cascade="all, delete-orphan")
    fitting_results = relationship("FittingResult", back_populates="experiment", cascade="all, delete-orphan")


class DataPoint(Base):
    __tablename__ = "data_points"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=False)
    time_hours = Column(Float, nullable=False)
    od_value = Column(Float, nullable=False)

    experiment = relationship("Experiment", back_populates="data_points")


class FittingResult(Base):
    __tablename__ = "fitting_results"

    id = Column(Integer, primary_key=True, index=True)
    experiment_id = Column(Integer, ForeignKey("experiments.id"), nullable=False)
    model_name = Column(String(64), nullable=False)
    max_growth_rate = Column(Float, nullable=True)
    lag_time = Column(Float, nullable=True)
    asymptote_od = Column(Float, nullable=True)
    initial_od = Column(Float, nullable=True)
    r_squared = Column(Float, nullable=True)
    parameters = Column(JSON, nullable=True)
    prediction = Column(JSON, nullable=True)
    preprocessing = Column(JSON, nullable=True)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))

    experiment = relationship("Experiment", back_populates="fitting_results")


class Comparison(Base):
    __tablename__ = "comparisons"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(512), nullable=True)
    parameter = Column(String(64), nullable=False)
    group_a_label = Column(String(64), nullable=False)
    group_b_label = Column(String(64), nullable=False)
    group_a_experiment_ids = Column(JSON, nullable=False)
    group_b_experiment_ids = Column(JSON, nullable=False)
    group_a_stats = Column(JSON, nullable=False)
    group_b_stats = Column(JSON, nullable=False)
    tests = Column(JSON, nullable=False)
    boxplot_data = Column(JSON, nullable=False)
    fitting_options = Column(JSON, nullable=True)
    bootstrap_n = Column(Integer, nullable=False)
    confidence_level = Column(Float, nullable=False)
    created_at = Column(DateTime, default=lambda: datetime.now(timezone.utc))
