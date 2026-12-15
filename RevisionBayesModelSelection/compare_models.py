#!/usr/bin/env python3
"""Fit one aging-model specification.

Designed to be called from a SLURM job array, with one model fitted per task.

Example
-------
python compare_models.py \
    --model_name "LGCM+SEGP+Burst" \
    --data_path /path/to/data.parquet \
    --out_dir /path/to/mcmc_results
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import jax
from jax import random
import numpy as np
import numpyro
from numpyro.infer import MCMC, NUTS

# Update this import only if your module has a different name/location.
import ageing_model as am



def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fit one aging-model configuration and save posterior samples."
    )

    parser.add_argument(
        "--model_name",
        required=True,
        help="Model specification to fit.",
    )
    parser.add_argument(
        "--data_path",
        required=True,
        help="Input dataframe. Supported: .csv, .csv.gz, .parquet, .pkl/.pickle, .feather.",
    )
    parser.add_argument(
        "--out_dir",
        required=True,
        help="Directory in which posterior samples and metadata are written.",
    )
    parser.add_argument(
        "--dataset",
        default="auto",
        choices=("auto", "share", "hrs", "share_bottom_90", "hrs_bottom_90"),
        help="Dataset label for bookkeeping. Use 'auto' to infer from data_path.",
    )

    parser.add_argument("--num_warmup", type=int, default=1000)
    parser.add_argument("--num_samples", type=int, default=3000)
    parser.add_argument("--num_chains", type=int, default=1)
    parser.add_argument("--thinning", type=int, default=3)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--target_accept_prob", type=float, default=0.7)
    parser.add_argument("--max_tree_depth", type=int, default=10)

    parser.add_argument("--id_col", default="sub_id")
    parser.add_argument("--age_col", default="age")
    parser.add_argument("--y_col", default="recall_sum")
    parser.add_argument("--birth_year_col", default="birth_year")
    parser.add_argument("--retest_col", default="n_prev_tests")

    parser.add_argument(
        "--progress_bar",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable/disable NumPyro progress bar.",
    )

    return parser.parse_args()


def load_dataframe(path: str):
    """Load a dataframe from a common on-disk format."""
    import pandas as pd

    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise FileNotFoundError(f"Data file does not exist: {p}")

    name = p.name.lower()

    if name.endswith(".csv") or name.endswith(".csv.gz"):
        df = pd.read_csv(p)
    elif name.endswith(".parquet") or name.endswith(".pq"):
        df = pd.read_parquet(p)
    elif name.endswith(".pkl") or name.endswith(".pickle"):
        df = pd.read_pickle(p)
    elif name.endswith(".feather"):
        df = pd.read_feather(p)
    else:
        raise ValueError(
            f"Unsupported data format for {p.name!r}. "
            "Use CSV, Parquet, pickle, or Feather."
        )

    return df, p


def model_config(model_name: str) -> dict:
    """Return the covariance/event components for one model."""
    if model_name == "LGCM":
        return {
            "covariance": am.RandomInterceptSlope(baseline=50.0),
        }

    if model_name == "LGCM+SEGP":
        return {
            "covariance": am.SumCovariance(
                [
                    am.RandomInterceptSlope(baseline=50.0),
                    am.SquaredExponentialGP(min_length=0.5),
                ]
            ),
        }

        
    if model_name == "LGCM+SEGP+Burst":
            return {
                "covariance": am.SumCovariance(
                    [
                        am.RandomInterceptSlope(baseline=50.0),
                        am.SquaredExponentialGP(min_length=2.0),
                    ]
                ),
                "event": am.GombMagnitudeMixtureBurst(
                    magnitudes=(2, 3, 4, 5, 6, 7, 8),
                    magnitude_ratio_prior=(1.0, 1.0),
                    event_window="reference")
            }
   
    if model_name == "LGCM+SEGP+BurstObs":
            return {
                "covariance": am.SumCovariance(
                    [
                        am.RandomInterceptSlope(baseline=50.0),
                        am.SquaredExponentialGP(min_length=2.0),
                    ]
                ),
                "event": am.GombMagnitudeMixtureBurst(
                    magnitudes=(2, 3, 4, 5, 6, 7, 8),
                    magnitude_ratio_prior=(1.0, 1.0),
                    event_window="observed")
            } 
            
    if model_name == "LGCM+GGP":
        return {
            "covariance": am.SumCovariance(
                [
                    am.RandomInterceptSlope(baseline=50.0),
                    am.GibbsGP(min_length=0.5),
                ]
            ),
        }
            
    if model_name == "LGCM+GGP+Burst":
            return {
                "covariance": am.SumCovariance(
                    [
                        am.RandomInterceptSlope(baseline=50.0),
                        am.GibbsGP(min_length=2.0),
                    ]
                ),
                "event": am.GombMagnitudeMixtureBurst(
                    magnitudes=(2, 3, 4, 5, 6, 7, 8),
                    magnitude_ratio_prior=(1.0, 1.0),
                    event_window="reference")
            }
   
    if model_name == "LGCM+GGP+BurstObs":
            return {
                "covariance": am.SumCovariance(
                    [
                        am.RandomInterceptSlope(baseline=50.0),
                        am.GibbsGP(min_length=2.0),
                    ]
                ),
                "event": am.GombMagnitudeMixtureBurst(
                    magnitudes=(2, 3, 4, 5, 6, 7, 8),
                    magnitude_ratio_prior=(1.0, 1.0),
                    event_window="observed")
            } 

    if model_name == "LGCM+GGP+BrokenStickObs":
        return {
            "covariance": am.SumCovariance(
                [
                    am.RandomInterceptSlope(baseline=50.0),
                    am.GibbsGP(min_length=2.0),
                ]
            ),
            "event": am.GombBrokenStickEvent(
                            min_slope_change=0.3,
                            sign=-1.0,
                            ref_range=(50, 90),
                            event_window="observed",
                            slope_scale_prior=0.5,
                    )
        } 
    
    
    if model_name == "LGCM+GGP+BrokenStickObsWide":
        return {
            "covariance": am.SumCovariance(
                [
                    am.RandomInterceptSlope(baseline=50.0),
                    am.GibbsGP(min_length=2.0),
                ]
            ),
            "event": am.GombBrokenStickEvent(
                            min_slope_change=0.1,
                            sign=-1.0,
                            ref_range=(50, 90),
                            event_window="observed",
                            slope_scale_prior=1.0,
                    )
        } 
    
        
    raise ValueError(f"Unknown model_name: {model_name!r}")


def build_model(df, args: argparse.Namespace):
    """Construct the requested AgeingModel."""
    mean = am.AdditiveMean(
        base=am.SplineMean(df=5),
        covariates=[
            am.NaturalSplineCovariate(
                name="birth_year_spline",
                column=args.birth_year_col,
                df=5,
                age_static=True,
            ),
            am.MonotoneSplineCovariate(
                name="retest_effect",
                column=args.retest_col,
                df=4,
                age_static=False,
            ),
        ],
    )

    return am.AgeingModel(
        df,
        id_col=args.id_col,
        age_col=args.age_col,
        y_col=args.y_col,
        mean=mean,
        **model_config(args.model_name),
    )


def safe_filename(model_name: str) -> str:
    return (
        model_name.replace("+", "_plus_")
        .replace("/", "_")
        .replace(" ", "_")
    )


def resolve_dataset_label(dataset: str, data_path: Path) -> str:
    """Resolve a dataset label from the CLI argument and file path."""
    if dataset != "auto":
        return dataset.upper()

    p = str(data_path).lower()
    if "share_bottom_90" in p:
        return "SHARE_BOTTOM_90"
    if "hrs_bottom_90" in p:
        return "HRS_BOTTOM_90"
    if "share" in p:
        return "SHARE"
    if "hrs" in p:
        return "HRS"
    return "UNKNOWN"


def write_metadata(
    path: Path,
    *,
    args: argparse.Namespace,
    dataset_label: str,
    data_path: Path,
    df,
    posterior_samples: dict,
    elapsed_seconds: float,
) -> None:
    metadata = {
        "model_name": args.model_name,
        "dataset": dataset_label,
        "data_path": str(data_path),
        "out_dir": str(Path(args.out_dir).expanduser().resolve()),
        "n_rows": int(len(df)),
        "n_subjects": int(df[args.id_col].nunique()),
        "columns": {
            "id": args.id_col,
            "age": args.age_col,
            "outcome": args.y_col,
            "birth_year": args.birth_year_col,
            "retest": args.retest_col,
        },
        "mcmc": {
            "num_warmup": args.num_warmup,
            "num_samples": args.num_samples,
            "num_chains": args.num_chains,
            "thinning": args.thinning,
            "seed": args.seed,
            "target_accept_prob": args.target_accept_prob,
            "max_tree_depth": args.max_tree_depth,
        },
        "posterior_keys": sorted(posterior_samples.keys()),
        "num_posterior_draws": (
            int(next(iter(posterior_samples.values())).shape[0])
            if posterior_samples
            else 0
        ),
        "elapsed_seconds": elapsed_seconds,
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "jax_version": getattr(jax, "__version__", None),
            "numpyro_version": getattr(numpyro, "__version__", None),
            "jax_backend": jax.default_backend(),
            "jax_devices": [str(x) for x in jax.devices()],
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        },
    }

    with path.open("w") as f:
        json.dump(metadata, f, indent=2)


def main() -> None:
    args = parse_args()

    if args.num_warmup <= 0:
        raise ValueError("--num_warmup must be positive.")
    if args.num_samples <= 0:
        raise ValueError("--num_samples must be positive.")
    if args.num_chains <= 0:
        raise ValueError("--num_chains must be positive.")
    if args.thinning <= 0:
        raise ValueError("--thinning must be positive.")
    if not 0.0 < args.target_accept_prob < 1.0:
        raise ValueError("--target_accept_prob must lie in (0, 1).")

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Dataset:           {args.dataset}")
    print(f"Model:             {args.model_name}")
    print(f"SLURM job:         {os.environ.get('SLURM_JOB_ID', 'not running under SLURM')}")
    print(f"SLURM array task:  {os.environ.get('SLURM_ARRAY_TASK_ID', 'N/A')}")
    print(f"JAX backend:       {jax.default_backend()}")
    print(f"JAX devices:       {jax.devices()}")
    print("=" * 80, flush=True)

    df, data_path = load_dataframe(args.data_path)
    dataset_label = resolve_dataset_label(args.dataset, data_path)

    required_columns = {
        args.id_col,
        args.age_col,
        args.y_col,
        args.birth_year_col,
        args.retest_col,
    }
    missing = sorted(required_columns - set(df.columns))
    if missing:
        raise KeyError(f"Dataframe is missing required columns: {missing}")

    print(
        f"Loaded dataset {dataset_label} with {len(df):,} rows and "
        f"{df[args.id_col].nunique():,} subjects from {data_path}",
        flush=True,
    )

    model = build_model(df, args)

    nuts = NUTS(
        model.model,
        target_accept_prob=args.target_accept_prob,
        max_tree_depth=args.max_tree_depth,
        init_strategy=numpyro.infer.init_to_median(),
    )

    mcmc = MCMC(
        nuts,
        num_warmup=args.num_warmup,
        num_samples=args.num_samples,
        num_chains=args.num_chains,
        thinning=args.thinning,
        progress_bar=args.progress_bar,
    )

    print(f"Starting MCMC for {args.model_name}...", flush=True)
    start = time.time()

    mcmc.run(random.PRNGKey(args.seed))

    # Block until device work has completed before timing/saving.
    jax.block_until_ready(mcmc.get_samples())

    elapsed = time.time() - start

    print(f"\nFinished MCMC in {elapsed / 60.0:.2f} minutes.", flush=True)
    mcmc.print_summary()

    posterior_samples = mcmc.get_samples(group_by_chain=False)

    stem = safe_filename(args.model_name)
    posterior_path = out_dir / f"{stem}_posterior_samples.npz"
    metadata_path = out_dir / f"{stem}_metadata.json"

    # np.savez handles JAX arrays by transferring them to host NumPy arrays here,
    # which is appropriate because this is outside the traced model/inference path.
    np.savez(
        posterior_path,
        **{name: np.asarray(value) for name, value in posterior_samples.items()},
    )

    write_metadata(
        metadata_path,
        args=args,
        dataset_label=dataset_label,
        data_path=data_path,
        df=df,
        posterior_samples=posterior_samples,
        elapsed_seconds=elapsed,
    )

    print(f"\nSaved posterior samples to: {posterior_path}", flush=True)
    print(f"Saved metadata to:          {metadata_path}", flush=True)


if __name__ == "__main__":
    main()
