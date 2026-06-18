from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List, Optional
from datetime import datetime
from app import models, schemas
from app.database import get_db
from app.statistics import (
    bootstrap_group,
    compute_boxplot_stats,
    run_t_tests,
    run_mann_whitney,
    run_bootstrap_test,
)

router = APIRouter(prefix="/comparisons", tags=["comparisons"])


def _get_experiment_data(db: Session, exp_id: int):
    exp = db.query(models.Experiment).filter(models.Experiment.id == exp_id).first()
    if not exp:
        raise HTTPException(status_code=404, detail=f"实验ID {exp_id} 不存在")
    if len(exp.data_points) < 3:
        raise HTTPException(status_code=400, detail=f"实验ID {exp_id} 数据点不足")
    sorted_points = sorted(exp.data_points, key=lambda dp: dp.time_hours)
    times = [dp.time_hours for dp in sorted_points]
    ods = [dp.od_value for dp in sorted_points]
    return times, ods


@router.post("/", response_model=schemas.ComparisonResponse, status_code=201)
def create_comparison(payload: schemas.ComparisonRequest, db: Session = Depends(get_db)):
    opt = payload.fitting_options

    group_a_datasets = []
    for eid in payload.group_a.experiment_ids:
        t, o = _get_experiment_data(db, eid)
        group_a_datasets.append((t, o))

    group_b_datasets = []
    for eid in payload.group_b.experiment_ids:
        t, o = _get_experiment_data(db, eid)
        group_b_datasets.append((t, o))

    alpha = 1.0 - payload.confidence_level

    result_a = bootstrap_group(
        group_label=payload.group_a.label,
        parameter=payload.parameter,
        experiment_datasets=group_a_datasets,
        model_name=opt.model_name,
        smooth=opt.smooth,
        smooth_window=opt.smooth_window,
        smooth_polyorder=opt.smooth_polyorder,
        robust_loss=opt.robust_loss,
        huber_delta=opt.huber_delta,
        n_bootstrap=payload.bootstrap_n,
        confidence_level=payload.confidence_level,
        random_state=42,
    )

    result_b = bootstrap_group(
        group_label=payload.group_b.label,
        parameter=payload.parameter,
        experiment_datasets=group_b_datasets,
        model_name=opt.model_name,
        smooth=opt.smooth,
        smooth_window=opt.smooth_window,
        smooth_polyorder=opt.smooth_polyorder,
        robust_loss=opt.robust_loss,
        huber_delta=opt.huber_delta,
        n_bootstrap=payload.bootstrap_n,
        confidence_level=payload.confidence_level,
        random_state=43,
    )

    boxplot_a = compute_boxplot_stats(result_a.original_values, result_a.bootstrap_samples)
    boxplot_b = compute_boxplot_stats(result_b.original_values, result_b.bootstrap_samples)

    tests = []
    tests.extend(run_t_tests(result_a, result_b, alpha=alpha))
    tests.extend(run_mann_whitney(result_a, result_b, alpha=alpha))
    tests.extend(run_bootstrap_test(result_a, result_b, alpha=alpha))

    group_a_stats_dict = {
        "group_label": result_a.group_label,
        "parameter": result_a.parameter,
        "n_samples": result_a.n_samples,
        "original_mean": result_a.original_mean,
        "original_std": result_a.original_std,
        "bootstrap_mean": result_a.bootstrap_mean,
        "bootstrap_std": result_a.bootstrap_std,
        "ci_lower": result_a.ci_lower,
        "ci_upper": result_a.ci_upper,
        "confidence_level": result_a.confidence_level,
        "bootstrap_samples": result_a.bootstrap_samples.tolist(),
        "boxplot": boxplot_a,
        "original_values": result_a.original_values,
    }

    group_b_stats_dict = {
        "group_label": result_b.group_label,
        "parameter": result_b.parameter,
        "n_samples": result_b.n_samples,
        "original_mean": result_b.original_mean,
        "original_std": result_b.original_std,
        "bootstrap_mean": result_b.bootstrap_mean,
        "bootstrap_std": result_b.bootstrap_std,
        "ci_lower": result_b.ci_lower,
        "ci_upper": result_b.ci_upper,
        "confidence_level": result_b.confidence_level,
        "bootstrap_samples": result_b.bootstrap_samples.tolist(),
        "boxplot": boxplot_b,
        "original_values": result_b.original_values,
    }

    boxplot_data = {
        "parameter": payload.parameter,
        "groups": [
            {"label": payload.group_a.label, **boxplot_a},
            {"label": payload.group_b.label, **boxplot_b},
        ],
        "confidence_level": payload.confidence_level,
        "ci_groups": [
            {"label": payload.group_a.label, "mean": result_a.original_mean, "ci_lower": result_a.ci_lower, "ci_upper": result_a.ci_upper},
            {"label": payload.group_b.label, "mean": result_b.original_mean, "ci_lower": result_b.ci_lower, "ci_upper": result_b.ci_upper},
        ],
    }

    fitting_options_dict = {
        "model_name": opt.model_name,
        "smooth": opt.smooth,
        "smooth_window": opt.smooth_window,
        "smooth_polyorder": opt.smooth_polyorder,
        "robust_loss": opt.robust_loss,
        "huber_delta": opt.huber_delta,
    }

    comparison = models.Comparison(
        name=f"{payload.group_a.label} vs {payload.group_b.label} ({payload.parameter})",
        parameter=payload.parameter,
        group_a_label=payload.group_a.label,
        group_b_label=payload.group_b.label,
        group_a_experiment_ids=payload.group_a.experiment_ids,
        group_b_experiment_ids=payload.group_b.experiment_ids,
        group_a_stats=group_a_stats_dict,
        group_b_stats=group_b_stats_dict,
        tests=tests,
        boxplot_data=boxplot_data,
        fitting_options=fitting_options_dict,
        bootstrap_n=payload.bootstrap_n,
        confidence_level=payload.confidence_level,
    )
    db.add(comparison)
    db.commit()
    db.refresh(comparison)

    return schemas.ComparisonResponse(
        comparison_id=comparison.id,
        parameter=payload.parameter,
        group_a_stats=schemas.BootstrapStats(**group_a_stats_dict),
        group_b_stats=schemas.BootstrapStats(**group_b_stats_dict),
        tests=[schemas.TestResult(**t) for t in tests],
        boxplot_data=boxplot_data,
        created_at=comparison.created_at,
    )


@router.get("/")
def list_comparisons(skip: int = 0, limit: int = 50, db: Session = Depends(get_db)):
    rows = db.query(models.Comparison).offset(skip).limit(limit).all()
    result = []
    for r in rows:
        result.append({
            "id": r.id,
            "name": r.name,
            "parameter": r.parameter,
            "group_a_label": r.group_a_label,
            "group_b_label": r.group_b_label,
            "group_a_count": len(r.group_a_experiment_ids),
            "group_b_count": len(r.group_b_experiment_ids),
            "tests": [
                {"test_name": t["test_name"], "p_value": t["p_value"], "significant": t["significant"]}
                for t in r.tests
            ],
            "created_at": r.created_at,
        })
    return result


@router.get("/{comparison_id}", response_model=schemas.ComparisonResponse)
def get_comparison(comparison_id: int, db: Session = Depends(get_db)):
    c = db.query(models.Comparison).filter(models.Comparison.id == comparison_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="对比分析不存在")
    return schemas.ComparisonResponse(
        comparison_id=c.id,
        parameter=c.parameter,
        group_a_stats=schemas.BootstrapStats(**c.group_a_stats),
        group_b_stats=schemas.BootstrapStats(**c.group_b_stats),
        tests=[schemas.TestResult(**t) for t in c.tests],
        boxplot_data=c.boxplot_data,
        created_at=c.created_at,
    )


@router.delete("/{comparison_id}", status_code=204)
def delete_comparison(comparison_id: int, db: Session = Depends(get_db)):
    c = db.query(models.Comparison).filter(models.Comparison.id == comparison_id).first()
    if not c:
        raise HTTPException(status_code=404, detail="对比分析不存在")
    db.delete(c)
    db.commit()
