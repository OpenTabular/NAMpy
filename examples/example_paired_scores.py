"""Compare mean held-out CRPS of two normal location-scale regressions.

A positive neural-minus-GAMLSS difference favors GAMLSS. The 95% interval
uses the same independent observations for both fits. Its uncertainty is
conditional on these two trained models.

GAMLSS fits a constant scale. The neural model can also learn a scale trend
and reserves a fifth of the training rows for early stopping on log loss.
"""

from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from nampy import GAMLSS
from nampy.models import LinRegLSS, compare_distributions
from nampy.neural.configuration import (
    GradientTrainingConfig,
    ObjectiveConfig,
    PreprocessingConfig,
)


def main():
    rng = np.random.default_rng(112)
    X = pd.DataFrame({"x": rng.uniform(-1, 1, 192)})
    y = 0.4 + 1.2 * X.x.to_numpy() + rng.normal(0, 0.3, len(X))
    train = slice(0, 128)
    holdout = slice(128, None)

    statistical = GAMLSS(
        family="normal",
        formula={"mu": "y ~ x", "sigma": "~1"},
        optimize_smoothing=False,
    )
    with TemporaryDirectory(prefix="nampy-paired-scores-") as checkpoints:
        neural = LinRegLSS(
            objective=ObjectiveConfig(family="normal"),
            preprocessing=PreprocessingConfig(
                numerical_preprocessing="standardization"
            ),
            training=GradientTrainingConfig(
                random_state=7,
                max_epochs=400,
                lr=0.025,
                patience=30,
                val_size=0.2,
                monitor="val_loss",
                checkpoint_path=checkpoints,
                trainer_kwargs={
                    "accelerator": "cpu",
                    "devices": 1,
                    "logger": False,
                    "enable_model_summary": False,
                    "enable_progress_bar": False,
                },
            ),
        )
        comparison = compare_distributions(
            {"GAMLSS": statistical, "neural_LSS": neural},
            X.iloc[train],
            y[train],
            X.iloc[holdout],
            y[holdout],
            scores=("crps",),
        )
    table = comparison.score_differences(reference="GAMLSS", score="crps")
    if table.reason.notna().any():
        raise RuntimeError(table[["candidate", "reason"]].to_string(index=False))
    fitted = comparison.models["neural_LSS"]
    if fitted.n_epochs_ == fitted.training.max_epochs:
        print(f"Neural LSS reached its budget of {fitted.n_epochs_} epochs.")
    else:
        print(
            f"Neural LSS stopped after {fitted.n_epochs_} epochs when inner "
            f"validation loss had not improved for {fitted.training.patience} epochs."
        )
    print(
        table[
            [
                "candidate",
                "reference",
                "mean",
                "standard_error",
                "lower",
                "upper",
                "n_rows",
            ]
        ].to_string(index=False, float_format="{:.4f}".format)
    )
    neural_difference = table.loc[table.candidate == "neural_LSS"].iloc[0]
    if neural_difference.lower > 0:
        print("GAMLSS has lower held-out CRPS throughout the 95% interval.")
    elif neural_difference.upper < 0:
        print("The neural LSS has lower held-out CRPS throughout the 95% interval.")
    else:
        print("The 95% interval includes zero: these rows do not resolve a difference.")


if __name__ == "__main__":
    main()
