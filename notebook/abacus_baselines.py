"""Fixed development baselines; embedded into the portable notebook.

Monthly first-disclosed YoY CPI fractions only. No tuning or test-score selection.
"""
def baseline_design(dataset):
    """Read the actual model dataset, including its full scaled window and aux."""
    import numpy as np
    rows = []
    for i in range(len(dataset)):
        window, _, _, aux = dataset[i]
        rows.append(np.concatenate((window.numpy().ravel(), aux.numpy().ravel())))
    return np.asarray(rows, dtype=np.float32)


def baseline_settings(seed):
    return dict(sarima=dict(order=[1, 0, 0], seasonal_order=[1, 0, 0, 12], trend="n",
                               minimum_consecutive=24),
                    xgboost=dict(objective="reg:squarederror", n_estimators=50, max_depth=2,
                                 learning_rate=.05, subsample=1., colsample_bytree=1.,
                                 reg_lambda=1., tree_method="hist", n_jobs=1, random_state=int(seed)))


def development_baselines(data, fold, spec, datasets, seed):
    import numpy as np
    import pandas as pd
    import warnings
    train, test = datasets["train"], datasets["test"]
    fit, ts = train.ts, test.ts
    cutoff = pd.Timestamp(data["time_index"][fold["val"][0]])
    fit_ids = forecast_ids(data, spec, fit)
    settings = baseline_settings(seed)
    supported = (spec.get("series") in ("sim_cpi", "macro_0", "CPIAUCSL")
                 and spec.get("frequency") == "monthly" and spec.get("units") == "fraction"
                 and spec.get("lead") == 1)
    common = dict(fit_cutoff=str(cutoff), training_ids=fit_ids,
                  training_identity_hash=canonical_hash(fit_ids), units=spec.get("units"),
                  target_series=spec.get("series"), lead=spec.get("lead"),
                  transformation="monthly first-disclosed year-over-year CPI fraction" if supported else None,
                  validation_cutoff=str(data["time_index"][fold["test"][0]]),
                  tuning_policy="fixed defaults; zero search/early stopping; ST-GNN selects epochs on validation",
                  state_policy="SARIMA filters first-disclosed origin-known history with frozen parameters")
    output = {name: dict(status="unsupported", reason="requires monthly YoY CPI fraction, lead 1",
                         config=config, **common) for name, config in settings.items()}
    predictions = {name: np.full(len(ts), np.nan) for name in settings}
    if not supported:
        return predictions, output
    if not fit or not ts:
        for status in output.values():
            status.update(status="unavailable", reason="empty common train/test sample")
        return predictions, output
    if any(pd.Timestamp(spec["known_at"][t]) > cutoff for t in fit):
        raise ValueError("Baseline training label exceeds common cutoff")
    design, test_design = baseline_design(train), baseline_design(test)
    labels = np.asarray(spec["y"])[fit]
    output["xgboost"].update(training_input_hash=canonical_hash(design),
                             prediction_input_hash=canonical_hash(test_design),
                             design_shape=list(design.shape), training_labels_hash=canonical_hash(labels))
    try:
        from xgboost import XGBRegressor
    except (ImportError, OSError):
        output["xgboost"].update(status="dependency_missing", reason="xgboost cannot be imported")
    else:
        try:
            if not np.isfinite(design).all() or not np.isfinite(test_design).all():
                raise ValueError("nonfinite model inputs")
            model = XGBRegressor(**settings["xgboost"])
            model.fit(design, labels)
            prediction = model.predict(test_design)
            if not np.isfinite(prediction).all():
                raise ValueError("nonfinite XGBoost predictions")
            predictions["xgboost"] = prediction
            output["xgboost"].update(status="completed", reason=None)
        except (ValueError, RuntimeError) as exc:
            output["xgboost"].update(status="fit_failed", reason=str(exc))
    def monthly_history(frame):
        ends = pd.DatetimeIndex(frame.period_end)
        starts = pd.DatetimeIndex(frame.period_start)
        months = ends.to_period("M")
        if (not len(months) or not np.all(ends == months.to_timestamp("M"))
                or not np.all(starts == months.to_timestamp())
                or (len(months) > 1 and not np.all(np.diff(months.asi8) == 1))):
            raise ValueError("requires consecutive exact monthly outcomes; no interpolation")
        return months
    status = output["sarima"]
    status.update(training_input_hash=canonical_hash(labels), training_labels_hash=canonical_hash(labels))
    training = pd.DataFrame(dict(period_start=np.asarray(spec["period_start"])[fit],
                                 period_end=np.asarray(spec["period_end"])[fit], value=labels))
    try:
        monthly_history(training)
        if len(training) < settings["sarima"]["minimum_consecutive"]:
            status.update(status="short_sample", reason="requires 24 consecutive common training outcomes")
            return predictions, output
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = SARIMAX(labels, order=tuple(settings["sarima"]["order"]),
                             seasonal_order=tuple(settings["sarima"]["seasonal_order"]),
                             trend=settings["sarima"]["trend"]).fit(disp=False)
        status["parameter_hash"] = canonical_hash(fitted.params)
        status["parameters"] = fitted.params.tolist()
        if not fitted.mle_retvals.get("converged", False):
            status.update(status="nonconvergence", reason="fixed SARIMA fit did not converge")
            return predictions, output
        origin_status = []
        for i, t in enumerate(ts):
            origin = pd.Timestamp(data["time_index"][t])
            history = disclosed_history(spec, origin)
            try:
                months = monthly_history(history)
                target_end = pd.Timestamp(spec["period_end"][t])
                target_start = pd.Timestamp(spec["period_start"][t])
                target = target_end.to_period("M")
                if target_end != target.to_timestamp("M") or target_start != target.to_timestamp():
                    raise ValueError("target is not an exact monthly interval")
                steps = target.ordinal - months[-1].ordinal
                if steps <= 0:
                    raise ValueError("target must follow last disclosed month")
                state = fitted.apply(history.value.to_numpy(), refit=False)
                prediction = np.asarray(state.forecast(steps=steps))[-1]
                if not np.isfinite(prediction):
                    raise ValueError("nonfinite SARIMA prediction")
                predictions["sarima"][i] = prediction
                origin_status.append(dict(origin=str(origin), status="completed", forecast_steps=steps,
                                          last_disclosed_month=str(months[-1]),
                                          state_input_hash=canonical_hash(history.to_dict("records")),
                                          parameter_hash=canonical_hash(state.params)))
            except ValueError as exc:
                origin_status.append(dict(origin=str(origin), status="unsupported_timing", reason=str(exc)))
        status.update(status="completed" if np.isfinite(predictions["sarima"]).all() else "partial",
                      reason=None, origins=origin_status)
    except (ImportError, OSError):
        status.update(status="dependency_missing", reason="statsmodels cannot be imported")
    except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        status.update(status="fit_failed", reason=str(exc))
    return predictions, output
