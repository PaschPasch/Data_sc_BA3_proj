import inspect
import pandas as pd
import re
import warnings

from collections.abc import Callable
from pathlib import Path
from sklearn.base import BaseEstimator, is_classifier
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import (
    ElasticNet,
    ElasticNetCV,
    Lasso,
    LassoCV,
    LinearRegression,
    LogisticRegression,
    LogisticRegressionCV,
    Ridge,
    RidgeCV,
)
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted
from typing import Any

ESTIMATOR_TYPES = (
    DecisionTreeClassifier,
    ElasticNet,
    ElasticNetCV,
    GridSearchCV,
    Lasso,
    LassoCV,
    LinearRegression,
    LogisticRegression,
    LogisticRegressionCV,
    Pipeline,
    Ridge,
    RidgeCV,
    RandomForestClassifier,
    RandomForestRegressor,
)

type Estimator = (
    DecisionTreeClassifier
    | ElasticNet
    | ElasticNetCV
    | GridSearchCV
    | Lasso
    | LassoCV
    | LinearRegression
    | LogisticRegression
    | LogisticRegressionCV
    | Pipeline
    | Ridge
    | RidgeCV
    | RandomForestClassifier
    | RandomForestRegressor
)


def get_base_estimator(estimator):
    if isinstance(estimator, GridSearchCV):
        if not hasattr(estimator, "best_estimator_"):
            raise ValueError("GridSearchCV must be fitted.")
        return get_base_estimator(estimator.best_estimator_)

    if isinstance(estimator, Pipeline):
        return get_base_estimator(estimator.steps[-1][1])

    if isinstance(estimator, TransformedTargetRegressor):
        return get_base_estimator(estimator.regressor_)

    return estimator


def run_with_warning_handling(
    predict: Callable[..., Any],
    *args: Any,
    ignore_feature_names_warning: bool = False,
    **kwargs: Any,
) -> Any:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)

        result = predict(*args, **kwargs)

        for warning in caught:
            is_feature_names_warning = issubclass(
                warning.category, UserWarning
            ) and "X has feature names, but" in str(warning.message)

            if is_feature_names_warning and ignore_feature_names_warning:
                continue

            if is_feature_names_warning:
                print(
                    "⚠️ Make sure this model was trained using the features in exactly the same order "
                    "as in the data provided for this project."
                )
            else:
                warnings.showwarning(
                    warning.message,
                    warning.category,
                    warning.filename,
                    warning.lineno,
                )

    return result


def get_group() -> str:
    frame = inspect.currentframe()

    try:
        frame = frame.f_back if frame is not None else None

        while frame is not None:
            group = frame.f_globals.get("group")

            if isinstance(group, str) and re.fullmatch(r"[A-Z]{1,2}", group):
                return group

            frame = frame.f_back

    finally:
        del frame

    raise RuntimeError(
        "Please define a valid group identifier named 'group' "
        "(one or two uppercase letters)."
    )


def get_data_path(input_name: str) -> Path:
    return Path("data") / f"{input_name}_{get_group()}.csv"


def verify_estimator(
    estimator: Estimator,
) -> None:

    # Validate that a group name is present.
    group = get_group()

    try:
        check_is_fitted(estimator)
    except NotFittedError as e:
        raise ValueError(
            "Your model does not appear to be fitted. "
            "Make sure you call fit() before submitting it."
        ) from e

    if not isinstance(get_base_estimator(estimator), ESTIMATOR_TYPES):
        raise ValueError("Your model type must be one of the types seen in class.")

    if not callable(getattr(estimator, "predict", None)):
        raise ValueError("Your model must implement a predict() method.")

    if isinstance(estimator, GridSearchCV):
        if not hasattr(estimator, "best_estimator_"):
            raise ValueError(
                "Your GridSearchCV must use refit=True to make predictions."
            )

    X: pd.DataFrame = pd.DataFrame(
        [
            [
                4346.144820965892,
                147.6273998915811,
                44.0,
                3059.8889604687115,
                4.827844228451963,
                68.06910370674416,
                4.300187694171532,
                286.6202235992574,
                63.863310238745875,
                64.23279710782307,
                110.0,
                29.840446780752885,
                1.0,
            ]
        ],
        columns=[
            "z01_operating_hours",
            "z02_pump_age",
            "z03_lubricant_condition",
            "z04_rotation_speed",
            "z05_vibration",
            "z06_bearing_temperature",
            "z07_pressure",
            "z08_flow_rate",
            "z09_load_factor",
            "z10_electrical_current",
            "z11_voltage",
            "z12_ambiant_temperature",
            "z13_maintenance_frequency",
        ],
    )

    try:
        run_with_warning_handling(estimator.predict, X)
        if is_classifier(estimator):
            predict_proba = getattr(estimator, "predict_proba", None)
            if not callable(predict_proba):
                raise ValueError(
                    "Classification models must implement predict_proba()."
                )
            run_with_warning_handling(
                predict_proba, X, ignore_feature_names_warning=True
            )
    except Exception as e:
        raise ValueError(
            f"Your model could not make predictions with the supplied data: {e}"
        ) from e

    print("✅ The model can be validated.")
    print("(Note: this does not imply that the model performs well.)")
