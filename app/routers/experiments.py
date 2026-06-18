from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app import models, schemas
from app.database import get_db
from app.fitting import fit_logistic, fit_gompertz

router = APIRouter(prefix="/experiments", tags=["experiments"])


@router.post("/", response_model=schemas.ExperimentOut, status_code=201)
def create_experiment(payload: schemas.ExperimentCreate, db: Session = Depends(get_db)):
    experiment = models.Experiment(
        name=payload.name,
        description=payload.description,
        organism=payload.organism,
    )
    db.add(experiment)
    db.commit()
    db.refresh(experiment)

    for dp in payload.data_points:
        point = models.DataPoint(
            experiment_id=experiment.id,
            time_hours=dp.time_hours,
            od_value=dp.od_value,
        )
        db.add(point)

    db.commit()
    db.refresh(experiment)
    return experiment


@router.get("/", response_model=List[schemas.ExperimentSummary])
def list_experiments(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    experiments = db.query(models.Experiment).offset(skip).limit(limit).all()
    result = []
    for exp in experiments:
        result.append(schemas.ExperimentSummary(
            id=exp.id,
            name=exp.name,
            organism=exp.organism,
            created_at=exp.created_at,
            data_point_count=len(exp.data_points),
            fitting_count=len(exp.fitting_results),
        ))
    return result


@router.get("/{experiment_id}", response_model=schemas.ExperimentOut)
def get_experiment(experiment_id: int, db: Session = Depends(get_db)):
    experiment = db.query(models.Experiment).filter(models.Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="实验不存在")
    return experiment


@router.delete("/{experiment_id}", status_code=204)
def delete_experiment(experiment_id: int, db: Session = Depends(get_db)):
    experiment = db.query(models.Experiment).filter(models.Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="实验不存在")
    db.delete(experiment)
    db.commit()


@router.post("/{experiment_id}/fit", response_model=schemas.FittingResponse)
def fit_experiment(experiment_id: int, payload: schemas.FittingRequest, db: Session = Depends(get_db)):
    experiment = db.query(models.Experiment).filter(models.Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="实验不存在")

    data_points = experiment.data_points
    if len(data_points) < 3:
        raise HTTPException(status_code=400, detail="数据点不足，至少需要3个数据点才能拟合")

    sorted_points = sorted(data_points, key=lambda dp: dp.time_hours)
    time_list = [dp.time_hours for dp in sorted_points]
    od_list = [dp.od_value for dp in sorted_points]

    models_to_fit = []
    if payload.model_name == "both":
        models_to_fit = ["logistic", "gompertz"]
    else:
        models_to_fit = [payload.model_name]

    results = []
    for model_name in models_to_fit:
        if model_name == "logistic":
            output = fit_logistic(
                time_list, od_list, payload.predict_hours,
                smooth=payload.smooth,
                smooth_window=payload.smooth_window,
                smooth_polyorder=payload.smooth_polyorder,
                robust_loss=payload.robust_loss,
                huber_delta=payload.huber_delta,
            )
        else:
            output = fit_gompertz(
                time_list, od_list, payload.predict_hours,
                smooth=payload.smooth,
                smooth_window=payload.smooth_window,
                smooth_polyorder=payload.smooth_polyorder,
                robust_loss=payload.robust_loss,
                huber_delta=payload.huber_delta,
            )

        fitting_result = models.FittingResult(
            experiment_id=experiment_id,
            model_name=output.model_name,
            max_growth_rate=output.params.max_growth_rate,
            lag_time=output.params.lag_time,
            asymptote_od=output.params.asymptote_od,
            initial_od=output.params.initial_od,
            r_squared=output.r_squared,
            parameters=output.raw_parameters,
            prediction=output.prediction,
            preprocessing=output.preprocessing,
        )
        db.add(fitting_result)
        db.commit()
        db.refresh(fitting_result)
        results.append(fitting_result)

    return schemas.FittingResponse(experiment_id=experiment_id, results=results)


@router.get("/{experiment_id}/fittings", response_model=List[schemas.FittingResultOut])
def list_fittings(experiment_id: int, db: Session = Depends(get_db)):
    experiment = db.query(models.Experiment).filter(models.Experiment.id == experiment_id).first()
    if not experiment:
        raise HTTPException(status_code=404, detail="实验不存在")
    return experiment.fitting_results


@router.get("/{experiment_id}/fittings/{fitting_id}", response_model=schemas.FittingResultOut)
def get_fitting(experiment_id: int, fitting_id: int, db: Session = Depends(get_db)):
    fitting = (
        db.query(models.FittingResult)
        .filter(models.FittingResult.id == fitting_id, models.FittingResult.experiment_id == experiment_id)
        .first()
    )
    if not fitting:
        raise HTTPException(status_code=404, detail="拟合结果不存在")
    return fitting
