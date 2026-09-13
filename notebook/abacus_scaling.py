"""Notebook compatibility exports for the shared channel scaler."""
from __future__ import annotations

from abacus_core.scaling import (
    ChannelKind as ChannelKind,
    ChannelPolicy as ChannelPolicy,
    FeatureArray as FeatureArray,
    FittedScaler as FittedScaler,
    ScaledArray as ScaledArray,
    ScalerFitRecord as ScalerFitRecord,
    ScalingError as ScalingError,
    ScalingTreatment as ScalingTreatment,
    TrainingPositions as TrainingPositions,
    __all__ as __all__,
    fit_channel_scaler as fit_channel_scaler,
    fit_scaler as fit_scaler,
    inverse_transform_features as inverse_transform_features,
    transform_features as transform_features,
)
