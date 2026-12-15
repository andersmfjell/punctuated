"""Composable hierarchical ageing model.

Statistical assumptions are implemented as independent, reusable components:

- :class:`MeanComponent` — population trajectory (e.g. :class:`SplineMean`
  or :class:`AdditiveMean` with covariates)
- :class:`CovarianceComponent` — latent subject covariance (e.g.
  :class:`RandomInterceptSlope`, :class:`SquaredExponentialGP`)
- :class:`ObservationModel` — measurement noise (e.g. :class:`GaussianObservation`)
- :class:`EventComponent` — discrete subject-level events (e.g. :class:`GombMagnitudeMixtureBurst`)

The mean function is a composable object that can model age alone or age plus
subject-level covariates. The default is a natural spline in age, but you can
replace it with an additive mean such as::

    mean = AdditiveMean(
        base=SplineMean(df=4),
        covariates=[
            LinearCovariate(name="birth_year", column="birth_year"),
            CategoricalCovariate(name="cohort", column="cohort", categories=["A", "B", "C"]),
            NaturalSplineCovariate(name="birth_year_spline", column="birth_year", df=4),
            MonotoneSplineCovariate(name="birth_year_i", column="birth_year", df=4),
        ],
    )
    model = AgeingModel(
        df,
        mean=mean,
        covariance=SumCovariance([RandomInterceptSlope(), SquaredExponentialGP()]),
        event=GombMagnitudeMixtureBurst(),
    )

Covariates are subject-static by default. To use a longitudinal column whose
value changes with age, set ``age_static=False`` on that term::

    mean = AdditiveMean(
        base=SplineMean(df=4),
        covariates=[
            LinearCovariate(
                name="time_varying_marker",
                column="marker",
                age_static=False,
            ),
        ],
    )

The covariate terms support linear, categorical, natural-spline, and
monotone-I-spline effects on the subject-level mean. This keeps the longitudinal
age trajectory and the subject-level covariates in the same modular API.

Assemble a model from explicit components::

    model = AgeingModel(
        df,
        covariance=SumCovariance([RandomInterceptSlope(), SquaredExponentialGP()]),
        event=GombMagnitudeMixtureBurst(ref_range=(60.0, 90.0)),
    )

Generate synthetic data::

    df = generate_dataset(n_subjects=50, gp=True, burst=True)

Simulation can also be driven directly through :class:`ModelSimulator`.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import matplotlib.pyplot as plt
import jax
import numpy as np
import pandas as pd
from patsy import build_design_matrices, dmatrix
from scipy.integrate import cumulative_trapezoid
from scipy.interpolate import BSpline
from scipy.special import logsumexp

import jax.numpy as jnp
import jax.nn as jnn
from jax.scipy.special import logsumexp as jax_logsumexp
import numpyro
import numpyro.distributions as dist
from numpyro.infer.util import log_likelihood


from jax.scipy.linalg import cho_solve
from jax.scipy.special import ndtr



ArrayLike = Any
ParamDict = dict[str, ArrayLike]


# ---------------------------------------------------------------------------
# Shared mathematical primitives
# ---------------------------------------------------------------------------

def _to_numpy_host(x: ArrayLike, dtype: Any = None) -> np.ndarray:
    """Convert a concrete JAX value to a host NumPy array.

    This helper is intentionally restricted to host-side boundaries such as
    Patsy/SciPy design construction, Matplotlib, NumPy RNG simulation, and
    NumPy-only diagnostics.  It must never be called from ``model()`` or any
    function that can be traced by JAX.
    """
    out = np.asarray(jax.device_get(x))
    if dtype is not None:
        out = out.astype(dtype, copy=False)
    return out


def logistic_step(
    age: ArrayLike,
    amplitude: ArrayLike,
    center: ArrayLike,
    duration: ArrayLike,
    *,
    sign: float = -1.0,
) -> ArrayLike:
    """Smooth logistic step going from 0 to ``sign * amplitude``.

    ``duration`` is approximately the age span over which the logistic moves
    from 10% to 90% of its final magnitude.
    """
    age = jnp.asarray(age)
    amplitude = jnp.asarray(amplitude)
    center = jnp.asarray(center)
    duration = jnp.asarray(duration)
    x = 2.0 * jnp.log(9.0) * (age - center) / duration
    return sign * amplitude * jnn.sigmoid(x)

def broken_stick(age, slope_change, center, *, sign=-1.0):
    """Persistent change in slope beginning at `center`."""
    return sign * jnp.asarray(slope_change) * jnp.maximum(jnp.asarray(age) - jnp.asarray(center), 0.0)


def scaled_event_probability(
    probability_over_reference_window: ArrayLike,
    age_upper: ArrayLike,
    ref_lo: float,
    ref_hi: float,
) -> ArrayLike:
    """Map a reference-window event probability to probability before an age."""
    if not np.isfinite(ref_lo) or not np.isfinite(ref_hi) or ref_hi <= ref_lo:
        raise ValueError("Reference interval must satisfy finite high > low.")
    p = jnp.asarray(probability_over_reference_window)
    age_upper = jnp.asarray(age_upper)
    frac = jnp.clip((age_upper - ref_lo) / (ref_hi - ref_lo), 0.0, 1.0)
    return jnp.clip(p * frac, 0.0, 1.0)


def squared_exponential_kernel(
    a: ArrayLike,
    b: ArrayLike,
    sd: ArrayLike,
    length: ArrayLike,
) -> ArrayLike:
    a, b = jnp.asarray(a), jnp.asarray(b)
    pairwise = a[..., :, None] - b[..., None, :]
    sd = jnp.asarray(sd)
    length = jnp.asarray(length)
    while sd.ndim < pairwise.ndim:
        sd = sd[..., None]
    while length.ndim < pairwise.ndim:
        length = length[..., None]
    return sd**2 * jnp.exp(-0.5 * (pairwise / length) ** 2)


def integrated_wiener_kernel(
    a: ArrayLike,
    b: ArrayLike,
    sd: ArrayLike,
    baseline: float,
) -> ArrayLike:
    a, b = jnp.asarray(a), jnp.asarray(b)
    ta = a - baseline
    tb = b - baseline
    ta_pair = ta[..., :, None]
    tb_pair = tb[..., None, :]
    m = jnp.minimum(ta_pair, tb_pair)
    M = jnp.maximum(ta_pair, tb_pair)
    sd = jnp.asarray(sd)
    while sd.ndim < m.ndim:
        sd = sd[..., None]
    return sd**2 * m**2 * (3.0 * M - m) / 6.0


def random_intercept_slope_kernel(
    a: ArrayLike,
    b: ArrayLike,
    sd_intercept: ArrayLike,
    sd_slope: ArrayLike,
    baseline: ArrayLike | None,
) -> ArrayLike:
    a, b = jnp.asarray(a), jnp.asarray(b)
    if baseline is None:
        # Compute the baseline as the mean of the two age grids.
        center = 0.5 * (a.mean(axis=-1, keepdims=True) + b.mean(axis=-1, keepdims=True))
    else:
        center_base = jnp.asarray(baseline)
        if center_base.ndim == 0:
            center = center_base
        else:
            # Baselines are typically indexed by subject (and possibly other
            # leading batch axes). Place those axes where they can broadcast
            # against a's batch shape, then append singleton age axes.
            n = a.ndim
            m = center_base.ndim
            if m > n:
                raise ValueError(
                    "Baseline rank cannot exceed age-array rank in "
                    "random_intercept_slope_kernel()."
                )

            center = None
            best_size = None
            for start in range(0, n - m + 1):
                shape = (1,) * start + center_base.shape + (1,) * (n - m - start)
                try:
                    result_shape = np.broadcast_shapes(shape, a.shape)
                except ValueError:
                    continue

                # Prefer the placement that yields the smallest broadcasted
                # tensor, which avoids accidentally expanding singleton axes
                # (e.g. the draw axis) into large dimensions.
                size = int(np.prod(result_shape, dtype=np.int64))
                if best_size is None or size < best_size:
                    best_size = size
                    center = jnp.reshape(center_base, shape)

            if center is None:
                raise ValueError(
                    "Could not broadcast baseline to age-array shape in "
                    "random_intercept_slope_kernel()."
                )
    ta = a - center
    tb = b - center
    pair = ta[..., :, None] * tb[..., None, :]

    sd_intercept = jnp.asarray(sd_intercept)
    sd_slope = jnp.asarray(sd_slope)
    while sd_intercept.ndim < pair.ndim:
        sd_intercept = sd_intercept[..., None]
    while sd_slope.ndim < pair.ndim:
        sd_slope = sd_slope[..., None]

    return sd_intercept**2 + sd_slope**2 * pair


def age_dependent_se_kernel(
    a, b, sd_50, log_sd_ratio, length_excess_50, log_length_excess_ratio,
    min_length=5.0, ref_range=(50.0, 90.0)
):
    a, b = jnp.asarray(a), jnp.asarray(b)
    lo, hi = ref_range

    ta = jnp.clip((a - lo) / (hi - lo), 0, 1)
    tb = jnp.clip((b - lo) / (hi - lo), 0, 1)

    sd_50, sr, le_50, lr = map(
        jnp.asarray, (sd_50, log_sd_ratio, length_excess_50, log_length_excess_ratio)
    )

    while sd_50.ndim < a.ndim:
        sd_50, sr, le_50, lr = (
            sd_50[..., None], sr[..., None], le_50[..., None], lr[..., None]
        )

    # Age-dependent marginal SD
    sd_a = sd_50 * jnp.exp(sr * ta)
    sd_b = sd_50 * jnp.exp(sr * tb)

    # Age-dependent length scale, always > min_length
    la = min_length + le_50 * jnp.exp(lr * ta)
    lb = min_length + le_50 * jnp.exp(lr * tb)

    sd_a, sd_b = sd_a[..., :, None], sd_b[..., None, :]
    la, lb = la[..., :, None], lb[..., None, :]
    d = a[..., :, None] - b[..., None, :]

    return (
        sd_a * sd_b
        * jnp.sqrt(2 * la * lb / (la**2 + lb**2))
        * jnp.exp(-d**2 / (la**2 + lb**2))
    )


def batched_mvn_logpdf(y: ArrayLike, mean: ArrayLike, covariance: ArrayLike) -> ArrayLike:
    """Batched MVN log density implemented entirely with JAX operations."""
    y = jnp.asarray(y)
    mean = jnp.asarray(mean)
    covariance = jnp.asarray(covariance)
    L = jnp.linalg.cholesky(covariance)
    residual = y - mean
    q = jnp.linalg.solve(L, residual[..., None])
    n = residual.shape[-1]
    constant = (
        2.0 * jnp.log(jnp.diagonal(L, axis1=-2, axis2=-1)).sum(axis=-1)
        + n * jnp.log(2.0 * jnp.pi)
    )
    return -0.5 * ((q * q).sum(axis=(-2, -1)) + constant)


# ---------------------------------------------------------------------------
# Prepared longitudinal data
# ---------------------------------------------------------------------------

@dataclass
class AgeingData:
    df: pd.DataFrame
    id_col: str
    age_col: str
    y_col: str
    ids: list[Any]
    id_to_i: dict[Any, int]
    rows: list[np.ndarray]
    obs_groups: list[dict[str, Any]]
    age_np: np.ndarray
    z_np: np.ndarray
    age: Any
    z: Any
    y_mean: float
    y_sd: float
    first: np.ndarray
    last: np.ndarray

    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame,
        *,
        id_col: str,
        age_col: str,
        y_col: str,
    ) -> "AgeingData":
        d = (
            df.dropna(subset=[id_col, age_col, y_col])
            .sort_values([id_col, age_col])
            .reset_index(drop=True)
        )
        if d.empty:
            raise ValueError("No complete observations remain after dropping missing values.")

        ids = list(d[id_col].unique())
        rows = [g.index.to_numpy() for _, g in d.groupby(id_col, sort=False)]
        id_to_i = {subject: i for i, subject in enumerate(ids)}

        groups: dict[int, list[int]] = {}
        for subj_i, r in enumerate(rows):
            groups.setdefault(len(r), []).append(subj_i)

        obs_groups: list[dict[str, Any]] = []
        for n_obs, subject_indices in sorted(groups.items()):
            subject_idx = np.asarray(subject_indices, dtype=int)
            row_idx = np.stack([rows[i] for i in subject_idx], axis=0)
            obs_groups.append(
                {
                    "n_obs": int(n_obs),
                    "subject_idx": subject_idx,
                    "row_idx": row_idx,
                    "site_name": f"y_n{int(n_obs)}",
                }
            )

        y_mean = float(d[y_col].mean())
        y_sd = float(d[y_col].std())
        if not np.isfinite(y_sd) or y_sd <= 0:
            raise ValueError("Output must have non-zero variance.")

        age_np = d[age_col].to_numpy(dtype=float)
        z_np = (d[y_col].to_numpy(dtype=float) - y_mean) / y_sd
        first = np.asarray([age_np[r].min() for r in rows], dtype=float)
        last = np.asarray([age_np[r].max() for r in rows], dtype=float)
        age = jnp.asarray(age_np)
        z = jnp.asarray(z_np)

        return cls(
            df=d,
            id_col=id_col,
            age_col=age_col,
            y_col=y_col,
            ids=ids,
            id_to_i=id_to_i,
            rows=rows,
            obs_groups=obs_groups,
            age_np=age_np,
            z_np=z_np,
            age=age,
            z=z,
            y_mean=y_mean,
            y_sd=y_sd,
            first=first,
            last=last,
        )


# ---------------------------------------------------------------------------
# Mean components
# ---------------------------------------------------------------------------

class MeanComponent(ABC):
    """Population mean model on the standardized outcome scale.

    A mean function defines the deterministic part of the model as a function of
    age and, optionally, subject-level covariates. The default implementation is
    a spline in age, but custom mean components can add linear, categorical,
    natural-spline, or monotone-spline covariate effects.
    """

    @abstractmethod
    def prepare(self, ages: np.ndarray) -> None:
        ...

    @abstractmethod
    def design(self, ages: ArrayLike) -> np.ndarray:
        ...

    @abstractmethod
    def sample_parameters(self, data: AgeingData) -> ParamDict:
        ...

    @abstractmethod
    def posterior_parameters(
        self,
        posterior: Mapping[str, ArrayLike],
        draw_idx: Any = slice(None),
    ) -> ParamDict:
        ...

    @abstractmethod
    def effect(
        self,
        age: ArrayLike,
        design: ArrayLike,
        params: Mapping[str, ArrayLike],
        subject_idx: Any = None,
    ) -> ArrayLike:
        ...


@dataclass
class SplineMean(MeanComponent):
    df: int = 4
    lower_bound: float | None = None
    prior_sd: float = 1.0

    design_info: Any = None
    n_coef: int | None = None

    def prepare(self, ages: np.ndarray) -> None:
        ages = _to_numpy_host(ages, dtype=float)
        lo = ages.min()
        if self.lower_bound is not None:
            lo = min(float(self.lower_bound), lo)
        hi = ages.max()
        formula = (
            f"cr(age, df={int(self.df)}, constraints='center', "
            f"lower_bound={float(lo)}, upper_bound={float(hi)})"
        )
        basis = dmatrix(formula, {"age": ages})
        self.design_info = basis.design_info
        self.n_coef = int(basis.shape[1])

    def design(self, ages: ArrayLike) -> np.ndarray:
        if self.design_info is None:
            raise RuntimeError("SplineMean.prepare() must be called before design().")
        ages_host = _to_numpy_host(ages, dtype=float)
        return np.asarray(
            build_design_matrices(
                [self.design_info],
                {"age": ages_host},
            )[0],
            dtype=float,
        )

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        if self.n_coef is None:
            raise RuntimeError("SplineMean has not been prepared.")
        beta = numpyro.sample(
            "beta",
            dist.Normal(0, self.prior_sd).expand([self.n_coef]).to_event(1),
        )
        return {"beta": beta}

    def posterior_parameters(
        self,
        posterior: Mapping[str, ArrayLike],
        draw_idx: Any = slice(None),
    ) -> ParamDict:
        return {"beta": jnp.asarray(posterior["beta"])[draw_idx]}

    def effect(
        self,
        age: ArrayLike,
        design: ArrayLike,
        params: Mapping[str, ArrayLike],
        subject_idx: Any = None,
    ) -> ArrayLike:
        del age, subject_idx
        beta = jnp.asarray(params["beta"])
        X = jnp.asarray(design)
        if beta.ndim == 1:
            return jnp.einsum("...p,p->...", X, beta)
        return jnp.einsum("...p,sp->s...", X, beta)


class CovariateTerm(ABC):
    """Mean effect for a static or age-varying covariate.

    Parameters
    ----------
    age_static:
        If ``True`` (default), one covariate value is used per subject, matching
        the previous behaviour.  The first value in each subject's longitudinal
        record is used when preparing the model.

        If ``False``, the covariate is treated as time-varying.  Its design
        values are prepared at every observed age for every subject.  During
        model evaluation and subject prediction, those prepared design values
        are evaluated at the requested ages without calling NumPy/Patsy/SciPy
        inside the JAX-traced path.  Continuous terms use linear interpolation;
        categorical terms override this with stepwise interpolation.

    Notes
    -----
    Basis construction remains a host-side preparation step.  The resulting
    numeric design matrices and age grids are stored as JAX arrays so NumPyro
    evaluation only performs JAX indexing/interpolation and linear algebra.
    """

    def __init__(
        self,
        name: str,
        column: str,
        *,
        prior_sd: float = 1.0,
        df: int = 3,
        categories: Sequence[Any] | None = None,
        age_static: bool = True,
    ) -> None:
        self.name = name
        self.column = column
        self.prior_sd = float(prior_sd)
        self.df = int(df)
        self.categories = None if categories is None else tuple(categories)
        self.age_static = bool(age_static)

        # Host copy retained only for inspection/convenience.
        self.values: np.ndarray | None = None

        # Static terms: shape (subjects, features).
        self.n_features: int | None = None

    def prepare(self, data: AgeingData) -> None:
        if self.column not in data.df.columns:
            raise KeyError(f"Covariate '{self.column}' not found in data columns.")

        if self.age_static:
            subj = data.df.groupby(data.id_col, sort=False)[self.column].first()
            values = subj.reindex(data.ids).to_numpy()
            self.prepare_from_values(values)
            return

        # Age-varying covariates are defined observation-by-observation.  Build
        # their basis once on the host, then arrange it into padded per-subject
        # arrays that can be interpolated safely under JAX tracing.
        values_host = data.df[self.column].to_numpy()
        if pd.isna(values_host).any():
            raise ValueError(
                f"Age-varying covariate {self.column!r} contains missing values. "
                "Impute/drop them before constructing the model."
            )

        design_host = np.asarray(self.design(values_host), dtype=float)
        if design_host.ndim == 1:
            design_host = design_host[..., None]
        if design_host.shape[0] != len(data.df):
            raise ValueError(
                f"Covariate design for {self.name!r} returned {design_host.shape[0]} rows; "
                f"expected {len(data.df)}."
            )

        max_obs = max(len(r) for r in data.rows)
        n_features = int(design_host.shape[-1])
        age_pad = np.empty((len(data.ids), max_obs), dtype=float)
        design_pad = np.empty((len(data.ids), max_obs, n_features), dtype=float)

        for i, r in enumerate(data.rows):
            ages_i = np.asarray(data.age_np[r], dtype=float)
            design_i = design_host[r]
            n_i = len(r)
            if n_i > 1 and np.any(np.diff(ages_i) <= 0):
                raise ValueError(
                    f"Age-varying covariate {self.name!r} requires strictly "
                    f"increasing ages within subject {data.ids[i]!r}."
                )

            age_pad[i, :n_i] = ages_i
            design_pad[i, :n_i] = design_i

            # Pad with strictly increasing ages but repeat the final design row.
            # This makes interpolation well-defined even for subjects with only
            # one observation and naturally clamps predictions beyond the last
            # observed covariate value.
            if n_i < max_obs:
                scale = max(1.0, abs(float(ages_i[-1])))
                # Use float32 spacing because JAX commonly runs with x64 disabled;
                # machine-epsilon padding at float64 precision could collapse to
                # duplicate ages after conversion to a JAX float32 array.
                eps = np.finfo(np.float32).eps * scale * 16.0
                age_pad[i, n_i:] = ages_i[-1] + eps * np.arange(1, max_obs - n_i + 1)
                design_pad[i, n_i:] = design_i[-1]

        self.values = values_host
        self.prepared_ages = jnp.asarray(age_pad, dtype=float)
        self.prepared_design = jnp.asarray(design_pad, dtype=float)
        self.n_features = n_features

    def prepare_from_values(self, values: ArrayLike) -> None:
        """Prepare a subject-static covariate from explicit values.

        ``prepare_from_values`` remains a convenience method for static terms.
        Age-varying terms need both values and subject age trajectories and
        therefore should be prepared through :meth:`prepare` with ``AgeingData``.
        """
        if not self.age_static:
            raise ValueError(
                "prepare_from_values() is only defined for age_static=True; "
                "age-varying covariates require longitudinal ages from AgeingData."
            )

        values_host = _to_numpy_host(values)
        if pd.isna(values_host).any():
            raise ValueError(
                f"Covariate {self.column!r} contains missing values. "
                "Impute/drop them before constructing the model."
            )
        design_host = np.asarray(self.design(values_host), dtype=float)
        if design_host.ndim == 1:
            design_host = design_host[..., None]
        self.values = values_host
        self.prepared_design = jnp.asarray(design_host, dtype=float)
        self.prepared_ages = None
        self.n_features = int(design_host.shape[-1])

    @abstractmethod
    def design(self, values: ArrayLike) -> np.ndarray:
        """Build a numeric design matrix on the host; never called while tracing."""
        ...

    @abstractmethod
    def sample_parameters(self, data: AgeingData) -> ParamDict:
        ...

    def posterior_parameters(
        self,
        posterior: Mapping[str, ArrayLike],
        draw_idx: Any = slice(None),
    ) -> ParamDict:
        return {self.name: jnp.asarray(posterior[self.name])[draw_idx]}

    def _effect_from_design(
        self,
        design: ArrayLike,
        params: Mapping[str, ArrayLike],
    ) -> ArrayLike:
        X = jnp.asarray(design)
        beta = jnp.asarray(params[self.name])
        if beta.ndim == 0:
            return X * beta
        if beta.ndim == 1:
            return jnp.einsum("...p,p->...", X, beta)
        return jnp.einsum("...p,dp->d...", X, beta)

    def _interpolate_one_design(
        self,
        query_age: ArrayLike,
        observed_age: ArrayLike,
        observed_design: ArrayLike,
    ) -> ArrayLike:
        """Interpolate one subject's prepared design matrix over age."""
        query_age = jnp.asarray(query_age)
        observed_age = jnp.asarray(observed_age)
        observed_design = jnp.asarray(observed_design)

        # Interpolate each design column independently.  This stays entirely in
        # JAX and therefore works inside NumPyro tracing/JIT.
        return jax.vmap(
            lambda col: jnp.interp(query_age, observed_age, col),
            in_axes=1,
            out_axes=-1,
        )(observed_design)

    def prepared_effect(
        self,
        subject_idx: Any,
        params: Mapping[str, ArrayLike],
        age: ArrayLike | None = None,
    ) -> ArrayLike:
        if self.prepared_design is None:
            raise RuntimeError(f"Covariate term {self.name!r} has not been prepared.")

        idx = jnp.asarray(subject_idx)

        if self.age_static:
            X = jnp.take(self.prepared_design, idx, axis=0)
            return self._effect_from_design(X, params)

        if age is None:
            raise ValueError(
                f"Age-varying covariate {self.name!r} requires the evaluation ages."
            )
        if self.prepared_ages is None:
            raise RuntimeError(
                f"Age-varying covariate term {self.name!r} has no prepared age grid."
            )

        query_age = jnp.asarray(age)
        age_grid = jnp.take(self.prepared_ages, idx, axis=0)
        design_grid = jnp.take(self.prepared_design, idx, axis=0)

        if idx.ndim == 0:
            X = self._interpolate_one_design(query_age, age_grid, design_grid)
        else:
            # In the model, subject_idx is normally (G,) and age is (G, N).
            # If a common 1-D age grid is supplied for several subjects, expand
            # it so each subject is evaluated on that same grid.
            if query_age.ndim == 1:
                query_age = jnp.broadcast_to(query_age, (idx.shape[0], query_age.shape[0]))
            X = jax.vmap(self._interpolate_one_design)(
                query_age, age_grid, design_grid
            )

        return self._effect_from_design(X, params)

    def effect(
        self,
        values: ArrayLike,
        params: Mapping[str, ArrayLike],
    ) -> ArrayLike:
        """Host-side convenience evaluation for explicit covariate values."""
        return self._effect_from_design(self.design(_to_numpy_host(values)), params)


@dataclass
class LinearCovariate(CovariateTerm):
    name: str = "linear_covariate"
    column: str = "covariate"
    prior_sd: float = 1.0
    age_static: bool = True

    def __init__(
        self,
        name: str,
        column: str,
        *,
        prior_sd: float = 1.0,
        age_static: bool = True,
    ):
        super().__init__(
            name=name,
            column=column,
            prior_sd=prior_sd,
            df=1,
            age_static=age_static,
        )

    def design(self, values: ArrayLike) -> np.ndarray:
        vals = np.asarray(values, dtype=float)
        return vals[..., None]

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        del data
        n_features = self.n_features if self.n_features is not None else 1
        return {
            self.name: numpyro.sample(
                self.name,
                dist.Normal(0, self.prior_sd).expand([n_features]).to_event(1),
            )
        }


@dataclass
class CategoricalCovariate(CovariateTerm):
    name: str = "categorical_covariate"
    column: str = "covariate"
    categories: tuple[Any, ...] | None = None
    prior_sd: float = 1.0
    age_static: bool = True

    def __init__(
        self,
        name: str,
        column: str,
        *,
        categories: Sequence[Any] | None = None,
        prior_sd: float = 1.0,
        age_static: bool = True,
    ):
        super().__init__(
            name=name,
            column=column,
            prior_sd=prior_sd,
            df=1,
            categories=None if categories is None else tuple(categories),
            age_static=age_static,
        )

    def design(self, values: ArrayLike) -> np.ndarray:
        vals = np.asarray(values, dtype=object)
        cats = self.categories
        if cats is None:
            cats = tuple(pd.unique(vals))
            self.categories = cats
        encoding = {c: i for i, c in enumerate(cats)}
        out = np.zeros((len(vals), len(cats)), dtype=float)
        for i, value in enumerate(vals):
            if value not in encoding:
                raise ValueError(
                    f"Unknown category {value!r} for covariate {self.name!r}."
                )
            out[i, encoding[value]] = 1.0
        return out

    def _interpolate_one_design(
        self,
        query_age: ArrayLike,
        observed_age: ArrayLike,
        observed_design: ArrayLike,
    ) -> ArrayLike:
        """Use the most recently observed category at each requested age."""
        query_age = jnp.asarray(query_age)
        observed_age = jnp.asarray(observed_age)
        observed_design = jnp.asarray(observed_design)
        pos = jnp.searchsorted(observed_age, query_age, side="right") - 1
        pos = jnp.clip(pos, 0, observed_age.shape[0] - 1)
        return jnp.take(observed_design, pos, axis=0)

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        del data
        if self.n_features is None:
            raise RuntimeError(f"Covariate term {self.name!r} has not been prepared.")
        return {
            self.name: numpyro.sample(
                self.name,
                dist.Normal(0, self.prior_sd).expand([self.n_features]).to_event(1),
            )
        }


@dataclass
class NaturalSplineCovariate(CovariateTerm):
    name: str = "natural_spline_covariate"
    column: str = "covariate"
    df: int = 5
    prior_sd: float = 1.0
    age_static: bool = True

    def __init__(
        self,
        name: str,
        column: str,
        *,
        df: int = 5,
        prior_sd: float = 1.0,
        age_static: bool = True,
    ):
        super().__init__(
            name=name,
            column=column,
            prior_sd=prior_sd,
            df=int(df),
            age_static=age_static,
        )

    def design(self, values: ArrayLike) -> np.ndarray:
        vals = np.asarray(values, dtype=float)
        if vals.size == 0:
            return np.empty((0, 0), dtype=float)
        if np.unique(vals).size <= 1:
            return np.ones((len(vals), 1), dtype=float)
        formula = f"0 + cr(x, df={int(self.df)}, constraints='center')"
        basis = dmatrix(formula, {"x": vals})
        return np.asarray(basis, dtype=float)

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        del data
        if self.n_features is None:
            raise RuntimeError(f"Covariate term {self.name!r} has not been prepared.")
        return {
            self.name: numpyro.sample(
                self.name,
                dist.Normal(0, self.prior_sd).expand([self.n_features]).to_event(1),
            )
        }


@dataclass
class MonotoneSplineCovariate(CovariateTerm):
    """Monotone covariate effect built from a host-precomputed I-spline-like basis."""

    name: str = "monotone_spline_covariate"
    column: str = "covariate"
    df: int = 5
    prior_sd: float = 1.0
    age_static: bool = True

    def __init__(
        self,
        name: str,
        column: str,
        *,
        df: int = 5,
        prior_sd: float = 1.0,
        age_static: bool = True,
    ):
        super().__init__(
            name=name,
            column=column,
            prior_sd=prior_sd,
            df=int(df),
            age_static=age_static,
        )

    def design(self, values: ArrayLike) -> np.ndarray:
        vals = np.asarray(values, dtype=float)
        if vals.size == 0:
            return np.empty((0, 0), dtype=float)
        if np.unique(vals).size <= 1:
            return np.ones((len(vals), 1), dtype=float)

        # The integration requires covariate values in increasing order.  Build
        # on sorted values and then restore the original subject order.
        order = np.argsort(vals)
        inverse = np.empty_like(order)
        inverse[order] = np.arange(len(order))
        sorted_vals = vals[order]
        vmin, vmax = float(sorted_vals[0]), float(sorted_vals[-1])
        if np.isclose(vmin, vmax):
            return np.ones((len(vals), 1), dtype=float)

        n_basis = max(1, int(self.df))
        degree = min(2, max(1, n_basis - 1))
        knots = np.linspace(vmin, vmax, n_basis + degree + 1)
        basis = BSpline.design_matrix(
            sorted_vals, knots, k=degree, extrapolate=True
        )
        basis = basis.toarray() if hasattr(basis, "toarray") else np.asarray(basis)
        basis = np.clip(basis, 0.0, None)
        integral = cumulative_trapezoid(
            basis, sorted_vals, axis=0, initial=0.0
        )
        return np.asarray(integral, dtype=float)[inverse]

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        del data
        if self.n_features is None:
            raise RuntimeError(f"Covariate term {self.name!r} has not been prepared.")
        return {
            self.name: numpyro.sample(
                self.name,
                dist.HalfNormal(self.prior_sd).expand([self.n_features]).to_event(1),
            )
        }


@dataclass
class AdditiveMean(MeanComponent):
    """Mean function composed of a base age effect plus additive covariate terms.

    This is the main entry point for mixed age-and-covariate mean models. The
    base component can be a spline in age, while the covariate components can be
    any combination of linear, categorical, natural-spline, or monotone-spline
    effects defined on either subject-level static covariates (``age_static=True``)
    or longitudinal covariates that vary with age (``age_static=False``).
    """

    base: MeanComponent
    covariates: Sequence[CovariateTerm] = ()
    _data: AgeingData | None = None

    def attach_data(self, data: AgeingData) -> None:
        self._data = data

    def prepare(self, ages: np.ndarray) -> None:
        self.base.prepare(ages)
        if self._data is not None:
            for term in self.covariates:
                term.prepare(self._data)

    def design(self, ages: ArrayLike) -> np.ndarray:
        return self.base.design(ages)

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        params: ParamDict = {"base": self.base.sample_parameters(data)}
        for term in self.covariates:
            params[term.name] = term.sample_parameters(data)
        return params

    def posterior_parameters(
        self,
        posterior: Mapping[str, ArrayLike],
        draw_idx: Any = slice(None),
    ) -> ParamDict:
        params: ParamDict = {"base": self.base.posterior_parameters(posterior, draw_idx)}
        for term in self.covariates:
            params[term.name] = term.posterior_parameters(posterior, draw_idx)
        return params

    def covariate_effect(
        self,
        name: str,
        age: ArrayLike,
        params: Mapping[str, ArrayLike],
        subject_idx: Any,
    ) -> ArrayLike:
        """Return one named covariate contribution to the standardized mean.

        This is intentionally separate from :meth:`effect` so downstream
        diagnostics and counterfactual plots can subtract a fitted covariate
        contribution explicitly, rather than reconstructing the mean with
        selected terms omitted.
        """
        terms = {term.name: term for term in self.covariates}
        if name not in terms:
            raise ValueError(
                f"Unknown covariate name {name!r}. "
                f"Available covariates: {sorted(terms)}"
            )
        if subject_idx is None:
            raise ValueError(
                "A subject index is required to evaluate a subject-level covariate."
            )
        term = terms[name]
        if term.prepared_design is None:
            raise RuntimeError(f"Covariate term {name!r} has not been prepared.")
        return term.prepared_effect(
            jnp.asarray(subject_idx),
            params[name],
            age=age,
        )

    def effect(
        self,
        age: ArrayLike,
        design: ArrayLike,
        params: Mapping[str, ArrayLike],
        subject_idx: Any = None,
        *,
        exclude_covariates: Sequence[str] | None = None,
    ) -> ArrayLike:
        """Evaluate the additive mean.

        ``exclude_covariates`` is intended for counterfactual/display-time
        evaluation.  It omits the named covariate terms from the returned mean
        without changing the fitted model or posterior parameters.  Normal
        model evaluation leaves this as ``None``.
        """
        mu = self.base.effect(age, design, params["base"], subject_idx)

        excluded = frozenset(exclude_covariates or ())
        if excluded:
            available = {term.name for term in self.covariates}
            unknown = excluded - available
            if unknown:
                raise ValueError(
                    "Unknown covariate name(s) in exclude_covariates: "
                    f"{sorted(unknown)}. Available covariates: {sorted(available)}"
                )

        # Subject-level covariates require an identified subject.  For population
        # curves with subject_idx=None, return the age-only base trajectory.
        if subject_idx is None:
            return mu

        idx = jnp.asarray(subject_idx)
        for term in self.covariates:
            if term.name in excluded or term.prepared_design is None:
                continue
            cov_effect = term.prepared_effect(
                idx,
                params[term.name],
                age=age,
            )

            # Static covariates have no age axis and need broadcasting across
            # the trajectory. Age-varying covariates already match the age axes.
            while cov_effect.ndim < mu.ndim:
                cov_effect = cov_effect[..., None]
            mu = mu + cov_effect
        return mu


# ---------------------------------------------------------------------------
# Covariance components
# ---------------------------------------------------------------------------

class CovarianceComponent(ABC):
    """Latent subject-trajectory covariance component."""

    @staticmethod
    def _over_age(x, age):
        """Broadcast parameter batch dimensions over age dimensions."""
        age = jnp.asarray(age)
        x = jnp.asarray(x)
        return x[(...,) + (None,) * age.ndim]

    @abstractmethod
    def sample_parameters(self, data: AgeingData) -> ParamDict:
        ...

    @abstractmethod
    def posterior_parameters(self, posterior: Mapping[str, ArrayLike], draw_idx: Any = slice(None)) -> ParamDict:
        ...

    @abstractmethod
    def kernel(self, a: ArrayLike, b: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        ...

    @abstractmethod
    def variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        """Marginal latent variance Var[f(age)]."""
        ...

    @abstractmethod
    def derivative_variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        """Marginal latent derivative variance Var[f'(age)]."""
        ...


@dataclass(frozen=True)
class RandomInterceptSlope(CovarianceComponent):
    baseline: float = None
    intercept_prior_sd: float = 1.0
    slope_prior_sd: float = 0.1
    subject_baseline: ArrayLike | None = None

    def prepare_subject_baseline(self, data: AgeingData) -> None:
        """Cache each subject's observed mean age for stable centering."""
        if self.baseline is not None or self.subject_baseline is not None:
            return
        baseline = np.asarray([data.age_np[r].mean() for r in data.rows], dtype=float)
        object.__setattr__(self, "subject_baseline", jnp.asarray(baseline))

    def _baseline(self, subject_idx=None):
        baseline = self.baseline
        if baseline is None and self.subject_baseline is not None:
            if subject_idx is None:
                baseline = jnp.mean(jnp.asarray(self.subject_baseline))
            else:
                baseline = jnp.take(jnp.asarray(self.subject_baseline), jnp.asarray(subject_idx), axis=0)
        return baseline

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        self.prepare_subject_baseline(data)
        return {
            "sd_intercept": numpyro.sample("sd_intercept", dist.HalfNormal(self.intercept_prior_sd)),
            "sd_slope": numpyro.sample("sd_slope", dist.HalfNormal(self.slope_prior_sd)),
        }

    def posterior_parameters(self, posterior: Mapping[str, ArrayLike], draw_idx: Any = slice(None)) -> ParamDict:
        return {
            "sd_intercept": jnp.asarray(posterior["sd_intercept"])[draw_idx],
            "sd_slope": jnp.asarray(posterior["sd_slope"])[draw_idx],
        }

    def kernel(self, a: ArrayLike, b: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        return random_intercept_slope_kernel(a, b, params["sd_intercept"], params["sd_slope"], self._baseline(subject_idx))

    def variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        age = jnp.asarray(age)
        baseline = jnp.asarray(self._baseline(subject_idx))

        while baseline.ndim < age.ndim:
            baseline = baseline[..., None]

        sd_i = self._over_age(params["sd_intercept"], age)
        sd_s = self._over_age(params["sd_slope"], age)
        t = age - baseline

        return sd_i**2 + sd_s**2 * t**2

    def derivative_variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        age = jnp.asarray(age)
        sd_s = self._over_age(params["sd_slope"], age)
        return sd_s**2 * jnp.ones_like(age)


@dataclass(frozen=True)
class SquaredExponentialGP(CovarianceComponent):
    min_length: float = 5.0
    sd_prior: float = 0.5
    length_excess_prior: float = 5.0

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        del data
        sd_gp = numpyro.sample("sd_gp", dist.HalfNormal(self.sd_prior))
        excess = numpyro.sample("gp_length_excess", dist.HalfNormal(self.length_excess_prior))
        length = self.min_length + excess
        numpyro.deterministic("gp_length", length)
        return {"sd_gp": sd_gp, "gp_length": length}

    def posterior_parameters(self, posterior: Mapping[str, ArrayLike], draw_idx: Any = slice(None)) -> ParamDict:
        return {
            "sd_gp": jnp.asarray(posterior["sd_gp"])[draw_idx],
            "gp_length": self.min_length + jnp.asarray(posterior["gp_length_excess"])[draw_idx],
        }

    def kernel(self, a: ArrayLike, b: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        return squared_exponential_kernel(a, b, params["sd_gp"], params["gp_length"])

    def variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        age = jnp.asarray(age)
        sd = self._over_age(params["sd_gp"], age)
        return sd**2 * jnp.ones_like(age)

    def derivative_variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        age = jnp.asarray(age)
        sd = self._over_age(params["sd_gp"], age)
        length = self._over_age(params["gp_length"], age)
        return (sd / length)**2 * jnp.ones_like(age)


@dataclass(frozen=True)
class GibbsGP(CovarianceComponent):
    ref_range: tuple[float, float] = (50.0, 90.0)
    min_length: float = 5.0

    sd_prior: float = 0.5
    length_excess_prior: float = 5.0

    log_sd_ratio_prior: float = 0.5
    log_length_excess_ratio_prior: float = 0.5

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        del data

        sd_50 = numpyro.sample("sd_gp_50", dist.HalfNormal(self.sd_prior))
        log_sd_ratio = numpyro.sample("gp_log_sd_ratio", dist.Normal(0, self.log_sd_ratio_prior))
        length_excess_50 = numpyro.sample("gp_length_excess_50", dist.HalfNormal(self.length_excess_prior))
        log_length_ratio = numpyro.sample("gp_log_length_excess_ratio", dist.Normal(0, self.log_length_excess_ratio_prior))

        sd_90 = sd_50 * jnp.exp(log_sd_ratio)
        length_50 = self.min_length + length_excess_50
        length_90 = self.min_length + length_excess_50 * jnp.exp(log_length_ratio)

        numpyro.deterministic("sd_gp_90", sd_90)
        numpyro.deterministic("gp_length_50", length_50)
        numpyro.deterministic("gp_length_90", length_90)

        return {
            "sd_gp_50": sd_50,
            "gp_log_sd_ratio": log_sd_ratio,
            "gp_length_excess_50": length_excess_50,
            "gp_log_length_excess_ratio": log_length_ratio,
        }

    def posterior_parameters(self, posterior: Mapping[str, ArrayLike], draw_idx: Any = slice(None)) -> ParamDict:
        get = lambda name: jnp.asarray(posterior[name])[draw_idx]
        return {
            "sd_gp_50": get("sd_gp_50"),
            "gp_log_sd_ratio": get("gp_log_sd_ratio"),
            "gp_length_excess_50": get("gp_length_excess_50"),
            "gp_log_length_excess_ratio": get("gp_log_length_excess_ratio"),
        }

    def kernel(self, a: ArrayLike, b: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        return age_dependent_se_kernel(a, b, params["sd_gp_50"], params["gp_log_sd_ratio"], params["gp_length_excess_50"], params["gp_log_length_excess_ratio"], min_length=self.min_length, ref_range=self.ref_range)

    def sd_and_length(self, age: ArrayLike, params: Mapping[str, ArrayLike]):
        age = jnp.asarray(age)
        lo, hi = self.ref_range
        t = jnp.clip((age - lo) / (hi - lo), 0.0, 1.0)

        sd = self._over_age(params["sd_gp_50"], age)
        sr = self._over_age(params["gp_log_sd_ratio"], age)
        le = self._over_age(params["gp_length_excess_50"], age)
        lr = self._over_age(params["gp_log_length_excess_ratio"], age)

        gp_sd = sd * jnp.exp(sr * t)
        gp_length = self.min_length + le * jnp.exp(lr * t)

        return gp_sd, gp_length

    def variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        sd, _ = self.sd_and_length(age, params)
        return sd**2

    def derivative_variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        age = jnp.asarray(age)

        lo, hi = self.ref_range
        width = hi - lo

        sd, length = self.sd_and_length(age, params)

        sr = self._over_age(params["gp_log_sd_ratio"], age)
        lr = self._over_age(params["gp_log_length_excess_ratio"], age)

        active = ((age > lo) & (age < hi)).astype(age.dtype)

        d_sd = sd * sr / width * active
        length_excess = length - self.min_length
        d_length = length_excess * lr / width * active

        return d_sd**2 + (sd / length)**2 * (1.0 + 0.5 * d_length**2)


@dataclass(frozen=True)
class IntegratedWienerGP(CovarianceComponent):
    baseline: float = 60.0
    sd_prior: float = 0.5

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        del data
        return {"sd_gp": numpyro.sample("sd_gp", dist.HalfNormal(self.sd_prior))}

    def posterior_parameters(self, posterior: Mapping[str, ArrayLike], draw_idx: Any = slice(None)) -> ParamDict:
        return {"sd_gp": jnp.asarray(posterior["sd_gp"])[draw_idx]}

    def kernel(self, a: ArrayLike, b: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        return integrated_wiener_kernel(a, b, params["sd_gp"], baseline=self.baseline)

    def variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        age = jnp.asarray(age)
        t = age - self.baseline
        sd = self._over_age(params["sd_gp"], age)
        return sd**2 * t**3 / 3.0

    def derivative_variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        age = jnp.asarray(age)
        t = age - self.baseline
        sd = self._over_age(params["sd_gp"], age)
        return sd**2 * t


@dataclass(frozen=True)
class DampedSecondOrderGP(CovarianceComponent):
    """Stationary GP from a damped stochastic second-order system.

    x1_dot = x2
    x2_dot = -omega0**2 * x1 - 2*zeta*omega0*x2 + q

    sd_gp is the stationary marginal SD of x1.
    """

    sd_prior: float = 0.5
    omega0_prior: float = 0.2
    min_damping_ratio: float = 1.0
    damping_prior: float = 0.5
    critical_tol: float = 1e-4

    @staticmethod
    def time_constant(omega0, zeta):
        """Time constant of the slowest decaying mode."""
        omega0, zeta = jnp.asarray(omega0), jnp.asarray(zeta)
        s = jnp.sqrt(jnp.maximum(zeta**2 - 1.0, 0.0))
        return jnp.where(zeta <= 1.0, 1.0 / (zeta * omega0), (zeta + s) / omega0)

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        del data

        sd_gp = numpyro.sample("sd_gp", dist.HalfNormal(self.sd_prior))
        omega0 = numpyro.sample("gp_omega0", dist.HalfNormal(self.omega0_prior))
        zeta = self.min_damping_ratio + numpyro.sample("gp_damping_excess", dist.HalfNormal(self.damping_prior))

        numpyro.deterministic("gp_damping_ratio", zeta)
        numpyro.deterministic("gp_time_constant", self.time_constant(omega0, zeta))
        numpyro.deterministic("gp_a1", -omega0**2)
        numpyro.deterministic("gp_a2", -2.0 * zeta * omega0)

        return {
            "sd_gp": sd_gp,
            "gp_omega0": omega0,
            "gp_damping_ratio": zeta,
        }

    def posterior_parameters(self, posterior: Mapping[str, ArrayLike], draw_idx: Any = slice(None)) -> ParamDict:
        return {
            "sd_gp": jnp.asarray(posterior["sd_gp"])[draw_idx],
            "gp_omega0": jnp.asarray(posterior["gp_omega0"])[draw_idx],
            "gp_damping_ratio": self.min_damping_ratio + jnp.asarray(posterior["gp_damping_excess"])[draw_idx],
        }

    def kernel(self, a: ArrayLike, b: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        """Stationary covariance of x1."""
        del subject_idx

        a, b = jnp.asarray(a), jnp.asarray(b)
        tau = jnp.abs(a[..., :, None] - b[..., None, :])

        sd = jnp.asarray(params["sd_gp"])
        w = jnp.asarray(params["gp_omega0"])
        z = jnp.asarray(params["gp_damping_ratio"])

        while sd.ndim < tau.ndim:
            sd = sd[..., None]
        while w.ndim < tau.ndim:
            w = w[..., None]
        while z.ndim < tau.ndim:
            z = z[..., None]

        # Underdamped: zeta < 1
        su = jnp.sqrt(jnp.maximum(1.0 - z**2, self.critical_tol**2))
        xu = w * su * tau
        rho_under = jnp.exp(-z * w * tau) * (jnp.cos(xu) + z / su * jnp.sin(xu))

        # Critically damped: zeta = 1
        # Equivalent to a Matern-3/2 covariance.
        x = w * tau
        rho_critical = (1.0 + x) * jnp.exp(-x)

        # Overdamped: zeta > 1
        so = jnp.sqrt(jnp.maximum(z**2 - 1.0, self.critical_tol**2))
        r_slow = w * (z - so)
        r_fast = w * (z + so)
        rho_over = 0.5 * ((1.0 + z / so) * jnp.exp(-r_slow * tau) + (1.0 - z / so) * jnp.exp(-r_fast * tau))

        rho = jnp.where(z < 1.0 - self.critical_tol, rho_under, jnp.where(z > 1.0 + self.critical_tol, rho_over, rho_critical))

        return sd**2 * rho

    def variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        age = jnp.asarray(age)
        sd = self._over_age(params["sd_gp"], age)
        return sd**2 * jnp.ones_like(age)

    def derivative_variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        del subject_idx
        age = jnp.asarray(age)
        sd = self._over_age(params["sd_gp"], age)
        omega0 = self._over_age(params["gp_omega0"], age)
        return (sd * omega0)**2 * jnp.ones_like(age)


@dataclass
class SumCovariance(CovarianceComponent):
    components: Sequence[CovarianceComponent]

    def __post_init__(self) -> None:
        if not self.components:
            raise ValueError("SumCovariance requires at least one component.")

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        out: ParamDict = {}

        for component in self.components:
            new = component.sample_parameters(data)
            overlap = out.keys() & new.keys()

            if overlap:
                raise ValueError(f"Covariance components use duplicate parameter names: {sorted(overlap)}")

            out.update(new)

        return out

    def posterior_parameters(self, posterior: Mapping[str, ArrayLike], draw_idx: Any = slice(None)) -> ParamDict:
        out: ParamDict = {}

        for component in self.components:
            new = component.posterior_parameters(posterior, draw_idx)
            overlap = out.keys() & new.keys()

            if overlap:
                raise ValueError(f"Covariance components use duplicate parameter names: {sorted(overlap)}")

            out.update(new)

        return out

    def kernel(self, a: ArrayLike, b: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        total = None

        for component in self.components:
            K = component.kernel(a, b, params, subject_idx=subject_idx)
            total = K if total is None else total + K

        return total

    def variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        total = None

        for component in self.components:
            var = component.variance(age, params, subject_idx=subject_idx)
            total = var if total is None else total + var

        return total

    def derivative_variance(self, age: ArrayLike, params: Mapping[str, ArrayLike], subject_idx: Any = None) -> ArrayLike:
        total = None

        for component in self.components:
            var = component.derivative_variance(age, params, subject_idx=subject_idx)
            total = var if total is None else total + var

        return total

# ---------------------------------------------------------------------------
# Observation model
# ---------------------------------------------------------------------------

class ObservationModel(ABC):
    @abstractmethod
    def sample_parameters(self, data: AgeingData) -> ParamDict:
        ...

    @abstractmethod
    def posterior_parameters(
        self,
        posterior: Mapping[str, ArrayLike],
        draw_idx: Any = slice(None),
    ) -> ParamDict:
        ...

    @abstractmethod
    def add_noise(
        self,
        covariance: ArrayLike,
        params: Mapping[str, ArrayLike],
    ) -> ArrayLike:
        ...


@dataclass(frozen=True)
class GaussianObservation(ObservationModel):
    prior_sd: float = 0.5
    jitter: float = 1e-6

    def sample_parameters(self, data: AgeingData) -> ParamDict:
        del data
        return {"sd_noise": numpyro.sample("sd_noise", dist.HalfNormal(self.prior_sd))}

    def posterior_parameters(
        self,
        posterior: Mapping[str, ArrayLike],
        draw_idx: Any = slice(None),
    ) -> ParamDict:
        return {"sd_noise": jnp.asarray(posterior["sd_noise"])[draw_idx]}

    def add_noise(
        self,
        covariance: ArrayLike,
        params: Mapping[str, ArrayLike],
    ) -> ArrayLike:
        K = jnp.asarray(covariance)
        sd = jnp.asarray(params["sd_noise"])
        while sd.ndim < K.ndim:
            sd = sd[..., None]
        eye = jnp.eye(K.shape[-1], dtype=K.dtype)
        return K + (sd**2 + self.jitter) * eye


# ---------------------------------------------------------------------------
# Event / step component
# ---------------------------------------------------------------------------

class EventComponent(ABC):
    """Subject-level event component.

    Binary event components can use the default two-state interface
    ``[no event, event]``. Finite-mixture components can override
    ``state_probabilities``, ``state_effects`` and ``event_state_weights``.
    """

    @abstractmethod
    def sample_parameters(self, data: AgeingData) -> ParamDict: ...

    @abstractmethod
    def posterior_parameters(self, posterior: Mapping[str, ArrayLike], data: AgeingData,
                             draw_idx: Any = slice(None)) -> ParamDict: ...

    @abstractmethod
    def prior_probability(self, params: Mapping[str, ArrayLike],
                          age_upper: ArrayLike) -> ArrayLike: ...

    @abstractmethod
    def effect(self, age: ArrayLike, params: Mapping[str, ArrayLike],
               subject_idx: Any) -> ArrayLike: ...

    @abstractmethod
    def sample_prior_effects(self, key: ArrayLike, age: ArrayLike,
                             params: Mapping[str, ArrayLike], subject_idx: ArrayLike,
                             n_mc: int, data: AgeingData) -> ArrayLike:
        """Draw event curves from the population distribution for marginalization."""
        ...

    @abstractmethod
    def sample_new_subject(self, rng: np.random.Generator, ages: np.ndarray,
                           params: Mapping[str, ArrayLike], *,
                           y_sd: float) -> tuple[bool, np.ndarray, dict[str, float]]: ...

    def subject_probability(self, params, data, subject_idx=None):
        last = jnp.asarray(data.last)
        if subject_idx is not None:
            last = jnp.take(last, subject_idx)
        return self.prior_probability(params, last)

    def state_probabilities(self, params, data, subject_idx=None):
        """Prior probabilities for all states, including no event first."""
        p = self.subject_probability(params, data, subject_idx)
        return jnp.stack([1 - p, p], axis=-1)

    def state_effects(self, age, params, subject_idx):
        """Effects for all states, including the zero no-event effect first."""
        effect = self.effect(age, params, subject_idx)
        return jnp.stack([jnp.zeros_like(effect), effect], axis=-2)

    def event_state_weights(self, params):
        """P(event state | any event); binary events have one event state."""
        p = jnp.asarray(params["burst_prob"])
        return jnp.ones(p.shape + (1,))

    def sample_prior_state_effects(self, key, age, params, subject_idx, n_mc, data):
        """Event-state effects excluding the no-event state."""
        return self.sample_prior_effects(key, age, params, subject_idx, n_mc, data)[..., None, :]

@dataclass(frozen=True)
class GombBrokenStickEvent(EventComponent):
    """Gompertz-timed persistent change in slope.

    The event effect is

        sign * slope_change * max(age - center, 0)

    so `slope_change` is the absolute change in slope in outcome units/year.
    Conditional on the population parameters, the excess above
    `min_slope_change` follows a log-normal distribution.
    """

    min_slope_change: float = 0.1
    sign: float = -1.0
    ref_range: tuple[float, float] = (50.0, 90.0)
    event_window: str = "observed"

    slope_scale_prior: float = 0.5
    slope_log_sd_prior: float = 0.5
    event_prob_prior: tuple[float, float] = (1.0, 1.0)
    hazard_doubling_median: float = 10.0
    hazard_doubling_log_sd: float = 0.5

    def __post_init__(self):
        if self.min_slope_change < 0:
            raise ValueError("min_slope_change must be >= 0.")
        if self.event_window not in {"reference", "observed"}:
            raise ValueError("event_window must be 'reference' or 'observed'.")

    @property
    def ref_lo(self): return float(self.ref_range[0])

    @property
    def ref_hi(self): return float(self.ref_range[1])

    def _dist(self, p, doubling_time):
        rate = jnp.log(2) / doubling_time
        concentration = -jnp.log1p(-jnp.clip(p, 1e-8, 1 - 1e-8)) / jnp.expm1(
            rate * (self.ref_hi - self.ref_lo))
        return dist.Gompertz(concentration, rate)

    def _t(self, age):
        return jnp.clip(jnp.asarray(age) - self.ref_lo, 0, self.ref_hi - self.ref_lo)

    def _window(self, data, subject_idx=None):
        lo = (jnp.asarray(data.first) if self.event_window == "observed"
              else jnp.full_like(jnp.asarray(data.last), self.ref_lo))
        hi = jnp.asarray(data.last)
        lo, hi = jnp.clip(lo, self.ref_lo, self.ref_hi), jnp.clip(hi, self.ref_lo, self.ref_hi)
        if subject_idx is not None:
            lo, hi = jnp.take(lo, subject_idx), jnp.take(hi, subject_idx)
        return lo, hi

    def _center(self, u, p, d, lo, hi):
        g = self._dist(p, d)
        q0, q1 = g.cdf(self._t(lo)), g.cdf(self._t(hi))
        return self.ref_lo + g.icdf(jnp.clip(q0 + u * (q1 - q0), 1e-8, 1 - 1e-8))

    def _interval_probability(self, params, lo, hi):
        lo, hi = jnp.asarray(lo), jnp.asarray(hi)
        p, d = jnp.asarray(params["event_prob"]), jnp.asarray(params["hazard_doubling_time"])
        ndim = max(lo.ndim, hi.ndim)
        p, d = p.reshape(p.shape + (1,) * ndim), d.reshape(d.shape + (1,) * ndim)
        g = self._dist(p, d)
        return jnp.clip(g.cdf(self._t(hi)) - g.cdf(self._t(lo)), 0, 1)

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def sample_parameters(self, data):
        n = len(data.ids)

        p = numpyro.sample("event_prob", dist.Beta(*self.event_prob_prior))
        d = numpyro.sample(
            "hazard_doubling_time",
            dist.LogNormal(jnp.log(self.hazard_doubling_median), self.hazard_doubling_log_sd)
        )

        # Population median excess slope change, in ORIGINAL outcome units/year.
        scale = numpyro.sample("event_slope_scale", dist.HalfNormal(self.slope_scale_prior))
        log_sd = numpyro.sample("event_slope_log_sd", dist.HalfNormal(self.slope_log_sd_prior))
        z = numpyro.sample("event_slope_z", dist.Normal(0, 1).expand([n]).to_event(1))

        # Shifted log-normal distribution:
        # slope_original >= min_slope_change, in outcome units/year.
        slope_original = self.min_slope_change + scale * jnp.exp(log_sd * z)
        slope = slope_original / data.y_sd

        lo, hi = self._window(data)
        u = numpyro.sample("event_center_u", dist.Uniform(0, 1).expand([n]).to_event(1))
        center = self._center(u, p, d, lo, hi)

        numpyro.deterministic("event_center", center)
        numpyro.deterministic("event_slope_change", slope_original)

        return dict(
            event_prob=p, hazard_doubling_time=d,
            slope_scale=scale, slope_log_sd=log_sd,
            slope_change=slope, slope_change_original=slope_original,
            center=center
        )

    def posterior_parameters(self, posterior, data, draw_idx=slice(None)):
        get = lambda name: jnp.asarray(posterior[name])[draw_idx]

        p, d = get("event_prob"), get("hazard_doubling_time")
        scale, log_sd = get("event_slope_scale"), get("event_slope_log_sd")
        slope_original = self.min_slope_change + scale[..., None] * jnp.exp(
            log_sd[..., None] * get("event_slope_z"))
        slope = slope_original / data.y_sd

        lo, hi = self._window(data)
        center = self._center(get("event_center_u"), p[..., None], d[..., None], lo, hi)

        return dict(
            event_prob=p, hazard_doubling_time=d,
            slope_scale=scale, slope_log_sd=log_sd,
            slope_change=slope, slope_change_original=slope_original,
            center=center
        )

    # ------------------------------------------------------------------
    # Timing
    # ------------------------------------------------------------------

    def prior_probability(self, params, age_upper):
        return self._interval_probability(params, self.ref_lo, age_upper)

    def subject_probability(self, params, data, subject_idx=None):
        lo, hi = self._window(data, subject_idx)
        return self._interval_probability(params, lo, hi)

    def hazard(self, params, age):
        age = jnp.asarray(age)
        p, d = jnp.asarray(params["event_prob"]), jnp.asarray(params["hazard_doubling_time"])
        p, d = p.reshape(p.shape + (1,) * age.ndim), d.reshape(d.shape + (1,) * age.ndim)
        g, t = self._dist(p, d), self._t(age)
        h = jnp.exp(g.log_prob(t) - jnp.log1p(-g.cdf(t)))
        return jnp.where((age >= self.ref_lo) & (age <= self.ref_hi), h, 0)

    # ------------------------------------------------------------------
    # Broken-stick effect
    # ------------------------------------------------------------------

    def effect(self, age, params, subject_idx):
        take = lambda x: jnp.take(jnp.asarray(x), subject_idx, axis=-1)[..., None]
        return broken_stick(
            age, take(params["slope_change"]), take(params["center"]), sign=self.sign
        )

    # Binary event, so conditional on an event there is one state.
    def event_state_weights(self, params):
        p = jnp.asarray(params["event_prob"])
        return jnp.ones(p.shape + (1,))

    # ------------------------------------------------------------------
    # WAIC: marginalize new-subject slope and center
    # ------------------------------------------------------------------

    def sample_prior_effects(self, key, age, params, subject_idx, n_mc, data):
        scale = jnp.atleast_1d(params["slope_scale"])
        log_sd = jnp.atleast_1d(params["slope_log_sd"])
        p = jnp.atleast_1d(params["event_prob"])
        d = jnp.atleast_1d(params["hazard_doubling_time"])

        shape = (len(p), n_mc, len(subject_idx))
        ks, kc = jax.random.split(key)

        slope_original = (
            self.min_slope_change
            + scale[:, None, None]
            * jnp.exp(log_sd[:, None, None] * jax.random.normal(ks, shape))
        )
        slope = slope_original / data.y_sd

        lo, hi = self._window(data, subject_idx)
        center = self._center(
            jax.random.uniform(kc, shape),
            p[:, None, None], d[:, None, None],
            lo[None, None, :], hi[None, None, :]
        )

        return broken_stick(
            age[None, None, :, :],
            slope[..., None],
            center[..., None],
            sign=self.sign
        )

    # ------------------------------------------------------------------
    # Simulation
    # ------------------------------------------------------------------

    def sample_new_subject(self, rng, ages, params, *, y_sd):
        ages = np.asarray(ages, float)
        lo = ages.min() if self.event_window == "observed" else self.ref_lo
        hi = ages.max()

        p_event = float(jax.device_get(self._interval_probability(params, lo, hi)))
        has_event = rng.random() < p_event

        # burst_* aliases retain compatibility with the current simulator /
        # plotting code that still uses those historical names.
        meta = dict(
            event_has_event=float(has_event),
            event_slope_change=np.nan,
            event_center=np.nan,
            burst_has_event=float(has_event),
            burst_amp=np.nan,
            burst_center=np.nan,
            burst_duration=np.nan,
        )

        if not has_event:
            return False, np.zeros_like(ages), meta

        scale = float(jax.device_get(params["slope_scale"]))
        log_sd = float(jax.device_get(params["slope_log_sd"]))
        p = float(jax.device_get(params["event_prob"]))
        d = float(jax.device_get(params["hazard_doubling_time"]))

        slope_original = self.min_slope_change + scale * np.exp(log_sd * rng.normal())
        slope = slope_original / y_sd
        center = float(jax.device_get(self._center(rng.random(), p, d, lo, hi)))

        effect = np.asarray(jax.device_get(
            broken_stick(ages, slope, center, sign=self.sign)
        ))

        meta.update(
            event_slope_change=slope_original,
            event_center=center,
            burst_center=center,
        )

        return True, effect, meta


@dataclass(frozen=True)
class GombLogisticBurst(EventComponent):
    duration_range: tuple[float, float] = (0.5, 5.0)
    min_magnitude: float = 0.0
    sign: float = -1.0
    ref_range: tuple[float, float] = (50.0, 90.0)
    event_window: str = "reference"   # "reference" or "observed"

    burst_scale_prior: float = 1.0
    burst_prob_prior: tuple[float, float] = (1.0, 1.0)
    hazard_doubling_median: float = 10.0
    hazard_doubling_log_sd: float = 0.5

    @property
    def ref_lo(self): return float(self.ref_range[0])

    @property
    def ref_hi(self): return float(self.ref_range[1])

    def _dist(self, p, doubling_time):
        rate = jnp.log(2) / doubling_time
        concentration = -jnp.log1p(-jnp.clip(p, 1e-8, 1-1e-8)) / jnp.expm1(rate * (self.ref_hi-self.ref_lo))
        return dist.Gompertz(concentration, rate)

    def _t(self, age):
        return jnp.clip(jnp.asarray(age)-self.ref_lo, 0, self.ref_hi-self.ref_lo)

    def _window(self, data, subject_idx=None):
        lo = jnp.asarray(data.first) if self.event_window == "observed" else jnp.full_like(jnp.asarray(data.last), self.ref_lo)
        hi = jnp.asarray(data.last)
        lo, hi = jnp.clip(lo, self.ref_lo, self.ref_hi), jnp.clip(hi, self.ref_lo, self.ref_hi)
        if subject_idx is not None:
            lo, hi = jnp.take(lo, subject_idx), jnp.take(hi, subject_idx)
        return lo, hi

    def _center(self, u, p, d, lo, hi):
        g = self._dist(p, d)
        q = g.cdf(self._t(lo)) + u * (g.cdf(self._t(hi)) - g.cdf(self._t(lo)))
        return self.ref_lo + g.icdf(jnp.clip(q, 1e-8, 1-1e-8))

    def _interval_probability(self, params, lo, hi):
        lo, hi = jnp.asarray(lo), jnp.asarray(hi)
        p, d = jnp.asarray(params["burst_prob"]), jnp.asarray(params["hazard_doubling_time"])
        ndim = max(lo.ndim, hi.ndim)
        p, d = p.reshape(p.shape + (1,)*ndim), d.reshape(d.shape + (1,)*ndim)
        g = self._dist(p, d)
        return jnp.clip(g.cdf(self._t(hi)) - g.cdf(self._t(lo)), 0, 1)

    def sample_parameters(self, data):
        n = len(data.ids)
        p = numpyro.sample("burst_prob", dist.Beta(*self.burst_prob_prior))
        d = numpyro.sample("hazard_doubling_time", dist.LogNormal(jnp.log(self.hazard_doubling_median), self.hazard_doubling_log_sd))
        scale = numpyro.sample("burst_scale", dist.HalfNormal(self.burst_scale_prior))
        log_sd = numpyro.sample("burst_log_amp_sd", dist.HalfNormal(0.3))
        z = numpyro.sample("burst_amp_z", dist.Normal(0, 1).expand([n]).to_event(1))

        amplitude = self.min_magnitude/data.y_sd + scale*jnp.exp(log_sd*z)
        lo, hi = self._window(data)
        u = numpyro.sample("burst_center_u", dist.Uniform(0, 1).expand([n]).to_event(1))
        center = self._center(u, p, d, lo, hi)
        duration = numpyro.sample("burst_duration", dist.Uniform(*self.duration_range).expand([n]).to_event(1))

        numpyro.deterministic("burst_center", center)
        numpyro.deterministic("burst_amplitude", amplitude)
        return dict(burst_prob=p, hazard_doubling_time=d, burst_scale=scale,
                    burst_log_amp_sd=log_sd, amplitude=amplitude,
                    center=center, duration=duration)

    def posterior_parameters(self, posterior, data, draw_idx=slice(None)):
        get = lambda name: jnp.asarray(posterior[name])[draw_idx]
        p, d, scale, log_sd = get("burst_prob"), get("hazard_doubling_time"), get("burst_scale"), get("burst_log_amp_sd")
        amplitude = self.min_magnitude/data.y_sd + scale[..., None]*jnp.exp(log_sd[..., None]*get("burst_amp_z"))
        lo, hi = self._window(data)
        center = self._center(get("burst_center_u"), p[..., None], d[..., None], lo, hi)
        return dict(burst_prob=p, hazard_doubling_time=d, burst_scale=scale,
                    burst_log_amp_sd=log_sd, amplitude=amplitude,
                    center=center, duration=get("burst_duration"))

    def prior_probability(self, params, age_upper):
        return self._interval_probability(params, self.ref_lo, age_upper)

    def subject_probability(self, params, data, subject_idx=None):
        lo, hi = self._window(data, subject_idx)
        return self._interval_probability(params, lo, hi)

    def hazard(self, params, age):
        age = jnp.asarray(age)
        p, d = jnp.asarray(params["burst_prob"]), jnp.asarray(params["hazard_doubling_time"])
        p, d = p.reshape(p.shape+(1,)*age.ndim), d.reshape(d.shape+(1,)*age.ndim)
        g, t = self._dist(p, d), self._t(age)
        h = jnp.exp(g.log_prob(t) - jnp.log1p(-g.cdf(t)))
        return jnp.where((age >= self.ref_lo) & (age <= self.ref_hi), h, 0)

    def effect(self, age, params, subject_idx):
        take = lambda x: jnp.take(jnp.asarray(x), subject_idx, axis=-1)[..., None]
        return logistic_step(age, take(params["amplitude"]), take(params["center"]),
                             take(params["duration"]), sign=self.sign)

    def sample_prior_effects(self, key, age, params, subject_idx, n_mc, data):
        scale, log_sd = jnp.atleast_1d(params["burst_scale"]), jnp.atleast_1d(params["burst_log_amp_sd"])
        p, d = jnp.atleast_1d(params["burst_prob"]), jnp.atleast_1d(params["hazard_doubling_time"])
        shape = (len(scale), n_mc, len(subject_idx))
        ka, kc, kd = jax.random.split(key, 3)

        amp = self.min_magnitude/data.y_sd + scale[:, None, None]*jnp.exp(log_sd[:, None, None]*jax.random.normal(ka, shape))
        lo, hi = self._window(data, subject_idx)
        center = self._center(jax.random.uniform(kc, shape), p[:, None, None], d[:, None, None],
                              lo[None, None, :], hi[None, None, :])
        d0, d1 = self.duration_range
        duration = d0 + (d1-d0)*jax.random.uniform(kd, shape)

        return logistic_step(age[None, None, :, :], amp[..., None], center[..., None],
                             duration[..., None], sign=self.sign)

    def sample_new_subject(self, rng, ages, params, *, y_sd):
        ages = np.asarray(ages, float)
        lo = ages.min() if self.event_window == "observed" else self.ref_lo
        hi = ages.max()
        p_event = float(jax.device_get(self._interval_probability(params, lo, hi)))
        has_event = rng.random() < p_event

        meta = dict(burst_has_event=float(has_event), burst_amp=np.nan,
                    burst_center=np.nan, burst_duration=np.nan)
        if not has_event:
            return False, np.zeros_like(ages), meta

        scale = float(jax.device_get(params["burst_scale"]))
        log_sd = float(jax.device_get(params["burst_log_amp_sd"]))
        p = float(jax.device_get(params["burst_prob"]))
        d = float(jax.device_get(params["hazard_doubling_time"]))

        amp = self.min_magnitude/y_sd + scale*np.exp(log_sd*rng.normal())
        center = float(jax.device_get(self._center(rng.random(), p, d, lo, hi)))
        duration = rng.uniform(*self.duration_range)
        effect = np.asarray(jax.device_get(logistic_step(ages, amp, center, duration, sign=self.sign)))

        meta.update(burst_amp=amp, burst_center=center, burst_duration=duration)
        return True, effect, meta


@dataclass(frozen=True)
class GombMagnitudeMixtureBurst(EventComponent):
    """Gompertz burst timing with magnitude marginalized over finite states.

    ``magnitudes=(2, 3, 4, 5)`` means that, conditional on a burst, its
    magnitude is one of those values. ``q[k]`` is the probability by ``ref_hi``
    of a burst with magnitude at least ``magnitudes[k]``. Thus q[0] is the
    probability of any burst and the exact state masses are successive
    differences of q.
    """

    magnitudes: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0)
    duration_range: tuple[float, float] = (0.5, 2.0)
    sign: float = -1.0
    ref_range: tuple[float, float] = (50.0, 90.0)
    event_window: str = "observed"  # "reference" or "observed"

    burst_prob_prior: tuple[float, float] = (1.0, 1.0)
    magnitude_ratio_prior: tuple[float, float] = (1.0, 1.0)
    hazard_doubling_median: float = 10.0
    hazard_doubling_log_sd: float = 0.5

    def __post_init__(self):
        m = np.asarray(self.magnitudes, float)
        if len(m) < 1 or np.any(np.diff(m) <= 0):
            raise ValueError("magnitudes must be strictly increasing.")
        if self.event_window not in {"reference", "observed"}:
            raise ValueError("event_window must be 'reference' or 'observed'.")

    @property
    def ref_lo(self): return float(self.ref_range[0])

    @property
    def ref_hi(self): return float(self.ref_range[1])

    def _dist(self, p, doubling_time):
        rate = jnp.log(2) / doubling_time
        concentration = -jnp.log1p(-jnp.clip(p, 1e-8, 1 - 1e-8)) / jnp.expm1(
            rate * (self.ref_hi - self.ref_lo))
        return dist.Gompertz(concentration, rate)

    def _t(self, age):
        return jnp.clip(jnp.asarray(age) - self.ref_lo, 0, self.ref_hi - self.ref_lo)

    def _window(self, data, subject_idx=None):
        lo = (jnp.asarray(data.first) if self.event_window == "observed"
              else jnp.full_like(jnp.asarray(data.last), self.ref_lo))
        hi = jnp.asarray(data.last)
        lo, hi = jnp.clip(lo, self.ref_lo, self.ref_hi), jnp.clip(hi, self.ref_lo, self.ref_hi)
        if subject_idx is not None:
            lo, hi = jnp.take(lo, subject_idx), jnp.take(hi, subject_idx)
        return lo, hi

    def _center(self, u, p, d, lo, hi):
        g = self._dist(p, d)
        q0, q1 = g.cdf(self._t(lo)), g.cdf(self._t(hi))
        return self.ref_lo + g.icdf(jnp.clip(q0 + u * (q1 - q0), 1e-8, 1 - 1e-8))

    def _interval_probability(self, params, lo, hi):
        lo, hi = jnp.asarray(lo), jnp.asarray(hi)
        p, d = jnp.asarray(params["burst_prob"]), jnp.asarray(params["hazard_doubling_time"])
        ndim = max(lo.ndim, hi.ndim)
        p, d = p.reshape(p.shape + (1,) * ndim), d.reshape(d.shape + (1,) * ndim)
        g = self._dist(p, d)
        return jnp.clip(g.cdf(self._t(hi)) - g.cdf(self._t(lo)), 0, 1)

    def _q(self, p, ratios):
        """q[..., k] = P(A >= magnitudes[k], T <= ref_hi)."""
        return jnp.concatenate([p[..., None], p[..., None] * jnp.cumprod(ratios, axis=-1)], axis=-1)

    def _magnitude_weights(self, q):
        """P(exact magnitude state | any burst)."""
        mass = jnp.concatenate([q[..., :-1] - q[..., 1:], q[..., -1:]], axis=-1)
        return mass / jnp.clip(q[..., :1], 1e-8)

    def sample_parameters(self, data):
        n, k = len(data.ids), len(self.magnitudes)
        p = numpyro.sample("burst_prob", dist.Beta(*self.burst_prob_prior))
        d = numpyro.sample("hazard_doubling_time", dist.LogNormal(
            jnp.log(self.hazard_doubling_median), self.hazard_doubling_log_sd))
        ratios = numpyro.sample("burst_mag_ratio", dist.Beta(*self.magnitude_ratio_prior)
                                .expand([k - 1]).to_event(1))
        q = self._q(p, ratios)
        weights = self._magnitude_weights(q)

        lo, hi = self._window(data)
        u = numpyro.sample("burst_center_u", dist.Uniform(0, 1).expand([n]).to_event(1))
        center = self._center(u, p, d, lo, hi)
        duration = numpyro.sample("burst_duration",
                                  dist.Uniform(*self.duration_range).expand([n]).to_event(1))

        numpyro.deterministic("burst_q", q)
        numpyro.deterministic("burst_mag_prob", weights)
        numpyro.deterministic("burst_center", center)
        return dict(burst_prob=p, hazard_doubling_time=d, magnitude_ratio=ratios, q=q,
                    magnitude_prob=weights, amplitudes=jnp.asarray(self.magnitudes) / data.y_sd,
                    center=center, duration=duration)

    def posterior_parameters(self, posterior, data, draw_idx=slice(None)):
        get = lambda name: jnp.asarray(posterior[name])[draw_idx]
        p, d, ratios = get("burst_prob"), get("hazard_doubling_time"), get("burst_mag_ratio")
        q = self._q(p, ratios)
        lo, hi = self._window(data)
        center = self._center(get("burst_center_u"), p[..., None], d[..., None], lo, hi)
        return dict(burst_prob=p, hazard_doubling_time=d, magnitude_ratio=ratios, q=q,
                    magnitude_prob=self._magnitude_weights(q),
                    amplitudes=jnp.asarray(self.magnitudes) / data.y_sd,
                    center=center, duration=get("burst_duration"))

    def prior_probability(self, params, age_upper):
        return self._interval_probability(params, self.ref_lo, age_upper)

    def subject_probability(self, params, data, subject_idx=None):
        lo, hi = self._window(data, subject_idx)
        return self._interval_probability(params, lo, hi)

    def hazard(self, params, age):
        age = jnp.asarray(age)
        p, d = jnp.asarray(params["burst_prob"]), jnp.asarray(params["hazard_doubling_time"])
        p, d = p.reshape(p.shape + (1,) * age.ndim), d.reshape(d.shape + (1,) * age.ndim)
        g, t = self._dist(p, d), self._t(age)
        h = jnp.exp(g.log_prob(t) - jnp.log1p(-g.cdf(t)))
        return jnp.where((age >= self.ref_lo) & (age <= self.ref_hi), h, 0)

    def magnitude_probability(self, params, age):
        """P(A >= each magnitude, T <= age). Shape (..., magnitude, age)."""
        age = jnp.asarray(age)
        q = jnp.asarray(params["q"])
        conditional = q / jnp.clip(q[..., :1], 1e-8)
        p_age = self.prior_probability(params, age)
        if age.ndim == 0:
            return p_age[..., None] * conditional
        return p_age[..., None, :] * conditional[..., :, None]

    def state_probabilities(self, params, data, subject_idx=None):
        """Prior probabilities [no burst, magnitude_1, ..., magnitude_K]."""
        pi = self.subject_probability(params, data, subject_idx)
        w = jnp.asarray(params["magnitude_prob"])
        event_p = pi[..., None] * w if pi.ndim == w.ndim - 1 else pi[..., None] * w[..., None, :]
        return jnp.concatenate([1 - event_p.sum(axis=-1, keepdims=True), event_p], axis=-1)

    def effect(self, age, params, subject_idx):
        """Effects for burst magnitude states only: (..., subject, magnitude, age)."""
        age = jnp.asarray(age)
        center = jnp.take(jnp.asarray(params["center"]), subject_idx, axis=-1)
        duration = jnp.take(jnp.asarray(params["duration"]), subject_idx, axis=-1)
        while age.ndim < center.ndim + 1:
            age = age[None, ...]
        amp = jnp.asarray(params["amplitudes"]).reshape((1,) * center.ndim + (len(self.magnitudes), 1))
        return logistic_step(age[..., None, :], amp, center[..., None, None],
                             duration[..., None, None], sign=self.sign)

    def state_effects(self, age, params, subject_idx):
        effects = self.effect(age, params, subject_idx)
        return jnp.concatenate([jnp.zeros_like(effects[..., :1, :]), effects], axis=-2)

    def event_state_weights(self, params):
        return jnp.asarray(params["magnitude_prob"])

    def sample_prior_state_effects(self, key, age, params, subject_idx, n_mc, data):
        p, d = jnp.atleast_1d(params["burst_prob"]), jnp.atleast_1d(params["hazard_doubling_time"])
        shape = (len(p), n_mc, len(subject_idx))
        kc, kd = jax.random.split(key)
        lo, hi = self._window(data, subject_idx)
        center = self._center(jax.random.uniform(kc, shape), p[:, None, None], d[:, None, None],
                              lo[None, None, :], hi[None, None, :])
        d0, d1 = self.duration_range
        duration = d0 + (d1 - d0) * jax.random.uniform(kd, shape)
        amplitude = jnp.asarray(self.magnitudes) / data.y_sd
        return logistic_step(age[None, None, :, None, :],
                             amplitude[None, None, None, :, None],
                             center[..., None, None], duration[..., None, None], sign=self.sign)

    def sample_prior_effects(self, key, age, params, subject_idx, n_mc, data):
        return self.sample_prior_state_effects(key, age, params, subject_idx, n_mc, data)

    def sample_new_subject(self, rng, ages, params, *, y_sd):
        ages = np.asarray(ages, float)
        lo = ages.min() if self.event_window == "observed" else self.ref_lo
        hi = ages.max()
        p_event = float(jax.device_get(self._interval_probability(params, lo, hi)))
        has_event = rng.random() < p_event
        meta = dict(burst_has_event=float(has_event), burst_amp=np.nan, burst_magnitude=np.nan,
                    burst_center=np.nan, burst_duration=np.nan)
        if not has_event:
            return False, np.zeros_like(ages), meta

        weights = np.asarray(jax.device_get(params["magnitude_prob"]), float)
        magnitude = float(rng.choice(np.asarray(self.magnitudes), p=weights))
        p, d = float(jax.device_get(params["burst_prob"])), float(jax.device_get(params["hazard_doubling_time"]))
        center = float(jax.device_get(self._center(rng.random(), p, d, lo, hi)))
        duration = rng.uniform(*self.duration_range)
        amplitude = magnitude / y_sd
        effect = np.asarray(jax.device_get(
            logistic_step(ages, amplitude, center, duration, sign=self.sign)))
        meta.update(burst_amp=amplitude, burst_magnitude=magnitude,
                    burst_center=center, burst_duration=duration)
        return True, effect, meta




# ---------------------------------------------------------------------------
# Normalized parameter container
# ---------------------------------------------------------------------------

@jax.tree_util.register_dataclass
@dataclass
class ModelParams:
    mean: ParamDict
    covariance: ParamDict
    observation: ParamDict
    event: ParamDict | None = None

    @property
    def has_draw_axis(self) -> bool:
        """Posterior slices have a leading draw axis; NumPyro model samples do not."""
        sd = self.observation.get("sd_noise")
        return getattr(sd, "ndim", 0) > 0


# ---------------------------------------------------------------------------
# Main model
# ---------------------------------------------------------------------------

class AgeingModel:
    """Hierarchical ageing model assembled from reusable statistical components.

    Parameters
    ----------
    df:
        Longitudinal data frame with one row per observation.
    id_col, age_col, y_col:
        Column names for subject identifier, age, and outcome.
    mean, covariance, event, observation:
        Explicit component objects. Pass these to control component
        parameters directly. If omitted, defaults are
        :class:`SplineMean`, :class:`SumCovariance` with
        :class:`RandomInterceptSlope`, no event, and
        :class:`GaussianObservation`.

    Examples
    --------
    Quick setup with default components::

        model = AgeingModel(df)

    Custom component parameters::

        model = AgeingModel(
            df,
            covariance=SumCovariance([
                RandomInterceptSlope(baseline=55.0),
                SquaredExponentialGP(min_length=3.0),
            ]),
            event=GombMagnitudeMixtureBurst(ref_range=(55.0, 85.0)),
        )
    """

    def __init__(
        self,
        df: pd.DataFrame,
        id_col: str = "id",
        age_col: str = "age",
        y_col: str = "output",
        *,
        mean: MeanComponent | None = None,
        covariance: CovarianceComponent | None = None,
        event: EventComponent | None = None,
        observation: ObservationModel | None = None,
    ):
        self.id_col, self.age_col, self.y_col = id_col, age_col, y_col

        self.data = AgeingData.from_frame(
            df,
            id_col=id_col,
            age_col=age_col,
            y_col=y_col,
        )

        self.min_age = float(self.data.age_np.min())
        self.max_age = float(self.data.age_np.max())
        
        if mean is None:
            mean = SplineMean()
        self.mean = mean
        if hasattr(self.mean, "attach_data"):
            self.mean.attach_data(self.data)
        self.mean.prepare(self.data.age_np)

        if covariance is None:
            covariance = SumCovariance([RandomInterceptSlope()])
        self.covariance = covariance
        self._prepare_covariance_components(self.covariance)

        self.event = event
        self.observation = observation or GaussianObservation()

        self.X_np = self.mean.design(self.data.age_np)
        self.X = jnp.asarray(self.X_np)


    # ---- parameter handling -------------------------------------------------

    def _prepare_covariance_components(self, covariance: CovarianceComponent) -> None:
        if isinstance(covariance, RandomInterceptSlope):
            covariance.prepare_subject_baseline(self.data)
            return
        if isinstance(covariance, SumCovariance):
            for component in covariance.components:
                self._prepare_covariance_components(component)

    def _sample_parameters(self) -> ModelParams:
        return ModelParams(
            mean=self.mean.sample_parameters(self.data),
            covariance=self.covariance.sample_parameters(self.data),
            observation=self.observation.sample_parameters(self.data),
            event=(
                self.event.sample_parameters(self.data)
                if self.event is not None
                else None
            ),
        )

    def params_from_posterior(
        self,
        posterior: Mapping[str, ArrayLike],
        draw_idx: Any = slice(None),
    ) -> ModelParams:
        """Assemble a :class:`ModelParams` from a posterior sample dict.

        Parameters
        ----------
        posterior:
            Dict of parameter arrays as returned by
            ``mcmc.get_samples(group_by_chain=False)``.
        draw_idx:
            Index or slice selecting a subset of draws. Defaults to all draws.
        """
        return ModelParams(
            mean=self.mean.posterior_parameters(posterior, draw_idx),
            covariance=self.covariance.posterior_parameters(posterior, draw_idx),
            observation=self.observation.posterior_parameters(posterior, draw_idx),
            event=(
                self.event.posterior_parameters(posterior, self.data, draw_idx)
                if self.event is not None
                else None
            ),
        )

    def mean_effect(
        self,
        age: ArrayLike,
        X: ArrayLike,
        mean_params: Mapping[str, ArrayLike],
        subject_idx: Any = None,
        *,
        exclude_covariates: Sequence[str] | None = None,
    ) -> ArrayLike:
        """Evaluate the fitted mean, optionally omitting additive covariates.

        ``exclude_covariates`` is a display/counterfactual convenience and does
        not alter the model used for fitting.  It is supported when the mean is
        an :class:`AdditiveMean`.
        """
        if exclude_covariates:
            if not isinstance(self.mean, AdditiveMean):
                raise ValueError(
                    "exclude_covariates requires an AdditiveMean; the current "
                    f"mean is {type(self.mean).__name__}."
                )
            return self.mean.effect(
                age,
                X,
                mean_params,
                subject_idx,
                exclude_covariates=exclude_covariates,
            )
        return self.mean.effect(age, X, mean_params, subject_idx)

    # ---- common covariance and likelihood operations -----------------------

    def _covariance_ages(
        self,
        a: ArrayLike,
        b: ArrayLike,
        params: ModelParams,
    ) -> tuple[ArrayLike, ArrayLike]:
        if params.has_draw_axis:
            return jnp.asarray(a)[None, ...], jnp.asarray(b)[None, ...]
        return a, b

    def latent_covariance(
        self,
        a: ArrayLike,
        b: ArrayLike,
        params: ModelParams,
        subject_idx: Any = None,
    ) -> ArrayLike:
        """Evaluate the latent (noise-free) covariance matrix between age arrays ``a`` and ``b``.

        Broadcasting follows the draw dimension in ``params``: when
        ``params.has_draw_axis`` is ``True``, a leading draw axis is prepended
        to both ``a`` and ``b`` before passing to the kernel.
        """
        aa, bb = self._covariance_ages(a, b, params)
        return self.covariance.kernel(
            aa,
            bb,
            params.covariance,
            subject_idx=subject_idx,
        )

    def observed_covariance(
        self,
        age: ArrayLike,
        params: ModelParams,
        subject_idx: Any = None,
    ) -> ArrayLike:
        """Latent covariance plus observation noise on the diagonal."""
        K = self.latent_covariance(age, age, params, subject_idx=subject_idx)
        return self.observation.add_noise(K, params.observation)

    def subject_loglik_components(self, params: ModelParams, subject: Any) -> dict[str, ArrayLike]:
        """Per-subject state likelihoods and posterior event probabilities."""
        i = self.data.id_to_i[subject] if subject in self.data.id_to_i else int(subject)
        r = self.data.rows[i]
        a, y, X = jnp.asarray(self.data.age_np[r]), jnp.asarray(self.data.z_np[r]), jnp.asarray(self.X_np[r])
        mu = self.mean_effect(a, X, params.mean, i)
        K = self.observed_covariance(a, params, subject_idx=i)
        lp0 = batched_mvn_logpdf(y, mu, K)

        out = dict(subject_idx=jnp.asarray(i), age=a, y=y, mean=mu,
                   covariance=K, logp_no_event=lp0)
        if self.event is None:
            return out

        assert params.event is not None
        steps = self.event.state_effects(a, params.event, i)
        probs = jnp.clip(self.event.state_probabilities(params.event, self.data, i), 1e-12, 1.0)
        lp = jnp.stack([batched_mvn_logpdf(y, mu + steps[..., k, :], K)
                        for k in range(steps.shape[-2])], axis=-1)
        post_state = jax.nn.softmax(jnp.log(probs) + lp, axis=-1)
        out.update(event_state_probability=post_state,
                   event_posterior_probability=1 - post_state[..., 0],
                   logp_event_states=lp[..., 1:])
        return out

    # ---- NumPyro model ------------------------------------------------------

    def model(self):
        params = self._sample_parameters()

        for grp in self.data.obs_groups:
            subj_idx, row_idx = jnp.asarray(grp["subject_idx"]), jnp.asarray(grp["row_idx"])
            a, y, X = self.data.age[row_idx], self.data.z[row_idx], self.X[row_idx]
            mu = self.mean_effect(a, X, params.mean, subj_idx)
            K = self.observed_covariance(a, params, subject_idx=subj_idx)

            if self.event is None:
                obs_dist = dist.MultivariateNormal(mu, covariance_matrix=K)
            else:
                assert params.event is not None
                probs = self.event.state_probabilities(params.event, self.data, subj_idx)
                steps = self.event.state_effects(a, params.event, subj_idx)
                components = [dist.MultivariateNormal(mu + steps[..., k, :], covariance_matrix=K)
                              for k in range(steps.shape[-2])]
                obs_dist = dist.MixtureGeneral(dist.Categorical(probs=probs), components)

            numpyro.sample(grp["site_name"], obs_dist, obs=y)

    # ---- model comparison ---------------------------------------------------
    @staticmethod
    def _waic(n, lse, M2):
        lppd_i = lse - jnp.log(n)
        p_i = M2 / n
        elpd_i = lppd_i - p_i

        out = {
            "elpd_waic": elpd_i.sum(),
            "p_waic": p_i.sum(),
            "waic": -2 * elpd_i.sum(),
            "se_elpd": jnp.sqrt(len(elpd_i) * elpd_i.var(ddof=1)),
            "pointwise": elpd_i,
        }
        return jax.device_get(out)  # only GPU -> CPU transfer

    def waic(self, mcmc, mc_event=128, chunk_size=32, event_chunk_size=16,
             seed=0, verbose=False):
        """Participant-level WAIC, marginalizing new-subject event states."""
        post = mcmc if isinstance(mcmc, dict) else mcmc.get_samples(group_by_chain=False)
        n_draws, n_subjects = len(post["sd_noise"]), len(self.data.ids)
        dtype = jnp.float64 if jax.config.x64_enabled else jnp.float32
        groups = [(g["site_name"], jnp.asarray(g["subject_idx"], jnp.int32),
                   jnp.asarray(g["row_idx"], jnp.int32)) for g in self.data.obs_groups]

        state = (jnp.zeros(n_subjects, jnp.int32), jnp.zeros(n_subjects, dtype),
                 jnp.zeros(n_subjects, dtype), jnp.full(n_subjects, -jnp.inf, dtype))

        @jax.jit
        def add(state, idx, x):
            n, mean, M2, lse = state
            x = x.astype(mean.dtype)
            m, old_n = x.shape[0], n[idx]
            new_n = old_n + m
            x_mean = x.mean(axis=0)
            delta = x_mean - mean[idx]
            x_M2 = ((x - x_mean) ** 2).sum(axis=0)
            return (
                n.at[idx].set(new_n),
                mean.at[idx].set(mean[idx] + delta * m / new_n),
                M2.at[idx].set(M2[idx] + x_M2 + delta**2 * old_n * m / new_n),
                lse.at[idx].set(jnp.logaddexp(lse[idx], jax_logsumexp(x, axis=0))),
            )

        key = jax.random.key(seed)

        for s0 in range(0, n_draws, chunk_size):
            s1 = min(s0 + chunk_size, n_draws)
            if verbose:
                print(f"Processing posterior draws {s0}:{s1} / {n_draws}")

            if self.event is None:
                ll = log_likelihood(self.model, {k: v[s0:s1] for k, v in post.items()})
                for site_name, subj_idx, _ in groups:
                    x = ll[site_name]
                    if x.ndim == 3:
                        x = x.sum(axis=-1)
                    state = add(state, subj_idx, x)
                continue

            params = self.params_from_posterior(post, slice(s0, s1))
            assert params.event is not None
            log_w = jnp.log(jnp.clip(self.event.event_state_weights(params.event), 1e-12, 1.0))

            for _, subj_idx, row_idx in groups:
                a, y, X = self.data.age[row_idx], self.data.z[row_idx], self.X[row_idx]
                mu = self.mean_effect(a, X, params.mean, subj_idx)
                K = self.observed_covariance(a, params, subject_idx=subj_idx)
                lp0 = batched_mvn_logpdf(y, mu, K)

                # MC over center/duration; exact sum over conditional event states.
                event_lse = None
                for e0 in range(0, mc_event, event_chunk_size):
                    m = min(event_chunk_size, mc_event - e0)
                    key, subkey = jax.random.split(key)
                    steps = self.event.sample_prior_state_effects(
                        subkey, a, params.event, subj_idx, m, self.data)
                    lp_state = batched_mvn_logpdf(
                        y[None, None, :, None, :],
                        mu[:, None, :, None, :] + steps,
                        K[:, None, :, None, :, :])
                    lp_event = jax_logsumexp(lp_state + log_w[:, None, None, :], axis=-1)
                    block = jax_logsumexp(lp_event, axis=1)
                    event_lse = block if event_lse is None else jnp.logaddexp(event_lse, block)

                lp1 = event_lse - jnp.log(mc_event)
                pi = jnp.clip(self.event.subject_probability(params.event, self.data, subj_idx),
                              1e-9, 1 - 1e-9)
                loglik = jnp.logaddexp(jnp.log1p(-pi) + lp0, jnp.log(pi) + lp1)
                state = add(state, subj_idx, loglik)

        n, _, M2, lse = state
        return self._waic(n, lse, M2)

    def _event_posterior_state_probability_batch(self, params: ModelParams,
                                                 subject_idx: ArrayLike,
                                                 row_idx: ArrayLike) -> ArrayLike:
        """Posterior probabilities for all event states in an equal-length subject batch."""
        if self.event is None or params.event is None:
            raise ValueError("This model has no event component.")

        subject_idx = jnp.asarray(subject_idx, dtype=jnp.int32)
        row_idx = jnp.asarray(row_idx, dtype=jnp.int32)
        a, y, X = self.data.age[row_idx], self.data.z[row_idx], self.X[row_idx]
        mu = self.mean_effect(a, X, params.mean, subject_idx)
        K = self.observed_covariance(a, params, subject_idx=subject_idx)

        steps = self.event.state_effects(a, params.event, subject_idx)
        probs = jnp.clip(self.event.state_probabilities(params.event, self.data, subject_idx), 1e-12, 1.0)
        lp = batched_mvn_logpdf(y[None, :, None, :],
                                mu[..., None, :] + steps,
                                K[..., None, :, :])
        return jax.nn.softmax(jnp.log(probs) + lp, axis=-1)

    def _event_posterior_probability_batch(self, params: ModelParams,
                                           subject_idx: ArrayLike,
                                           row_idx: ArrayLike) -> ArrayLike:
        """Posterior probability of any event for an equal-length subject batch."""
        state_prob = self._event_posterior_state_probability_batch(params, subject_idx, row_idx)
        return 1 - state_prob[..., 0]

    
    
    def event_probabilities(
        self,
        mcmc,
        subjects=None,
        *,
        draw_chunk_size=64,
        subject_batch_size=1024,
        return_dataframe=True,
    ):
        if self.event is None:
            raise ValueError("This model has no event component.")

        if not isinstance(mcmc, dict):
            post = mcmc.get_samples(group_by_chain=False)
        else:
            post = mcmc
        n_draws = post["sd_noise"].shape[0]

        if subjects is None:
            requested_ids = list(self.data.ids)
        else:
            requested_ids = list(subjects)
            missing = [s for s in requested_ids if s not in self.data.id_to_i]
            if missing:
                raise KeyError(f"Unknown subject ID(s): {missing[:5]}")

        requested_idx = [self.data.id_to_i[s] for s in requested_ids]
        wanted = set(requested_idx)

        # Filter groups once on the CPU as metadata, then keep indices on device.
        groups = []
        for grp in self.data.obs_groups:
            positions = [
                i for i, s in enumerate(grp["subject_idx"])
                if int(s) in wanted
            ]
            if not positions:
                continue

            pos = jnp.asarray(positions)
            groups.append((
                jnp.asarray(grp["subject_idx"], dtype=jnp.int32)[pos],
                jnp.asarray(grp["row_idx"], dtype=jnp.int32)[pos],
            ))

        # Accumulator stays on GPU.
        probability_sum = jnp.zeros(len(self.data.ids))
        total_samples = 0

        for s0 in range(0, n_draws, draw_chunk_size):
            s1 = min(s0 + draw_chunk_size, n_draws)
            params = self.params_from_posterior(post, slice(s0, s1))
            chunk_samples = None

            for grp_subjects, grp_rows in groups:
                for g0 in range(0, len(grp_subjects), subject_batch_size):
                    g1 = min(g0 + subject_batch_size, len(grp_subjects))

                    subjects_i = grp_subjects[g0:g1]
                    rows_i = grp_rows[g0:g1]

                    q = self._event_posterior_probability_batch(
                        params,
                        subjects_i,
                        rows_i,
                    )

                    # Posterior containers loaded from disk can carry more
                    # than one leading sample axis (e.g. chain, draw). Collapse
                    # all sample axes so the subject axis is always last.
                    q_flat = q.reshape((-1, q.shape[-1]))
                    if chunk_samples is None:
                        chunk_samples = int(q_flat.shape[0])

                    probability_sum = probability_sum.at[subjects_i].add(
                        q_flat.sum(axis=0)
                    )

            if chunk_samples is None:
                continue
            total_samples += chunk_samples

        # One transfer, after all posterior computations.
        if total_samples <= 0:
            raise ValueError("No subjects matched the requested subject set.")
        probabilities = jax.device_get(
            probability_sum[jnp.asarray(requested_idx)] / total_samples
        )

        if return_dataframe:
            return pd.DataFrame({
                self.id_col: requested_ids,
                "event_probability": probabilities,
            })

        return probabilities

    def event_probability(self, mcmc, subject: Any) -> float:
        """Estimate the posterior probability that ``subject`` experienced an event.

        This remains as the convenient single-subject API.  For many subjects,
        use :meth:`event_probabilities`, which vectorizes the expensive linear
        algebra over subjects and avoids rebuilding posterior parameters for
        every call.
        """
        if self.event is None:
            raise ValueError("This model has no event component.")
        if isinstance(mcmc, dict):
            post = mcmc
        else:
            post = mcmc.get_samples(group_by_chain=False)
        params = self.params_from_posterior(post)
        pieces = self.subject_loglik_components(params, subject)
        return float(jax.device_get(jnp.mean(pieces["event_posterior_probability"])))

    # ---- plotting -----------------------------------------------------------

    @staticmethod
    def _stable_cholesky(
        cov: np.ndarray,
        base_jitter: float = 1e-9,
        max_tries: int = 8,
    ) -> np.ndarray:
        """Cholesky decomposition with adaptive jitter for near-singular matrices.

        Tries ``np.linalg.cholesky`` up to ``max_tries`` times, multiplying the
        diagonal regularisation by 10 on each failure.  Raises
        ``LinAlgError`` only if all attempts fail.
        """
        cov = np.asarray(cov)
        eye = np.eye(cov.shape[-1], dtype=cov.dtype)
        for k in range(max_tries):
            try:
                return np.linalg.cholesky(cov + base_jitter * (10.0**k) * eye)
            except np.linalg.LinAlgError:
                pass
        raise np.linalg.LinAlgError(
            "Matrix is not positive definite even after adding jitter."
        )

    def positive_trend_probabilities(
        self,
        mcmc,
        ages,
        horizons=(1, 2, 5, 10),
        trend_threshold=0.0,
        exclude_covariates=None,
        draw_chunk_size=256,
        subject_batch_size=512,
        ci=0.95,
        verbose=False
    ):
        """Population P[f(age + h) > f(age) | subject data]."""
        return self._positive_trend_probabilities(
            mcmc, ages, horizons, trend_threshold, exclude_covariates,
            draw_chunk_size, subject_batch_size, ci,
            condition_on_subjects=True,
            verbose=verbose
        )


    def positive_trend_probabilities_model(
        self,
        mcmc,
        ages,
        horizons=(1, 2, 5, 10),
        trend_threshold=0.0,
        exclude_covariates=None,
        draw_chunk_size=256,
        subject_batch_size=512,
        ci=0.95,
        verbose=False,
    ):
        """
        Population probability that latent change exceeds `trend_threshold`:

            P[L(age + h) - L(age) > trend_threshold]

        `trend_threshold` is specified in the original outcome units.
        """
        return self._positive_trend_probabilities(
            mcmc, ages, horizons, trend_threshold, exclude_covariates,
            draw_chunk_size, subject_batch_size, ci,
            condition_on_subjects=False,
            verbose=verbose
        )

    def positive_trend_probabilities_subjects(
        self,
        mcmc,
        subjects,
        trend_threshold=0.0,
        exclude_covariates=None,
        draw_chunk_size=256,
        subject_batch_size=512,
        ci=0.95,
        condition_on_subjects=True,
        verbose=False,
    ):
        """Single positive-trend probability over a selected subject set.

        Parameters
        ----------
        subjects:
            Iterable of subject IDs as stored in ``self.data.ids``.
        condition_on_subjects:
            If ``True`` (default), compute
            ``P[f(age+h) - f(age) > threshold | selected subject data]``.
            If ``False``, compute model-level
            ``P[L(age+h) - L(age) > threshold]`` and average only over
            selected subjects.

        Returns
        -------
        dict[str, float]
            Scalar summary with keys ``probability``, ``ci_low``, ``ci_high``,
            ``mean_age``, and ``mean_horizon``. Each subject contributes one
            finite-difference pair using that subject's observed first and
            last age.
        """
        requested_ids = list(subjects)
        if len(requested_ids) == 0:
            raise ValueError("subjects must contain at least one subject ID.")

        missing = [s for s in requested_ids if s not in self.data.id_to_i]
        if missing:
            raise KeyError(f"Unknown subject ID(s): {missing[:5]}")

        selected_idx = {self.data.id_to_i[s] for s in requested_ids}

        return self._positive_trend_probabilities_subjects(
            mcmc,
            selected_idx,
            trend_threshold,
            exclude_covariates,
            draw_chunk_size,
            subject_batch_size,
            ci,
            condition_on_subjects=condition_on_subjects,
            verbose=verbose,
        )


    def _positive_trend_batch_probability(
        self,
        a0,
        a1,
        threshold_z,
        exclude_covariates,
        condition_on_subjects,
    ):
        n_pairs = len(a0)
        X0_template = jnp.asarray(self.mean.design(a0))
        X1_template = jnp.asarray(self.mean.design(a1))

        def batch_probability(params, subj, row):
            B = len(subj)

            ao, zo, Xo = self.data.age[row], self.data.z[row], self.X[row]
            g0 = jnp.broadcast_to(a0, (B, n_pairs))
            g1 = jnp.broadcast_to(a1, (B, n_pairs))
            X0 = jnp.broadcast_to(X0_template[None, ...], (B,) + X0_template.shape)
            X1 = jnp.broadcast_to(X1_template[None, ...], (B,) + X1_template.shape)

            m0 = self.mean_effect(g0, X0, params.mean, subj)
            m1 = self.mean_effect(g1, X1, params.mean, subj)
            delta_mean = m1 - m0

            if exclude_covariates:
                for name in exclude_covariates:
                    e0 = self.mean.covariate_effect(name, g0, params.mean, subj)
                    e1 = self.mean.covariate_effect(name, g1, params.mean, subj)

                    while e0.ndim < delta_mean.ndim:
                        e0, e1 = e0[..., None], e1[..., None]

                    delta_mean -= e1 - e0

            def cov_pair(x, y):
                return self.latent_covariance(
                    x[..., None], y[..., None], params, subject_idx=subj
                )[..., 0, 0]

            k00 = cov_pair(g0, g0)
            k11 = cov_pair(g1, g1)
            k10 = cov_pair(g1, g0)
            prior_var = jnp.maximum(k11 + k00 - 2 * k10, 1e-12)

            if not condition_on_subjects:
                sd = jnp.sqrt(prior_var)

                if self.event is None:
                    return ndtr((delta_mean - threshold_z) / sd)

                assert params.event is not None

                s0 = self.event.state_effects(g0, params.event, subj)
                s1 = self.event.state_effects(g1, params.event, subj)

                p_state = ndtr(
                    (delta_mean[..., None, :] + s1 - s0 - threshold_z)
                    / sd[..., None, :]
                )
                state_prob = self.event.state_probabilities(
                    params.event, self.data, subj
                )

                return jnp.sum(
                    state_prob[..., :, None] * p_state,
                    axis=-2,
                )

            mo = self.mean_effect(ao, Xo, params.mean, subj)

            Ko = self.latent_covariance(ao, ao, params, subject_idx=subj)
            V = self.observation.add_noise(Ko, params.observation)

            kd = (
                self.latent_covariance(g1, ao, params, subject_idx=subj)
                - self.latent_covariance(g0, ao, params, subject_idx=subj)
            )

            L = jnp.linalg.cholesky(V)

            Vinv_kd = cho_solve((L, True), jnp.swapaxes(kd, -1, -2))
            correction = jnp.sum(
                kd * jnp.swapaxes(Vinv_kd, -1, -2),
                axis=-1,
            )

            cond_var = jnp.maximum(prior_var - correction, 1e-12)
            cond_sd = jnp.sqrt(cond_var)

            if self.event is None:
                residual = zo[None, ...] - mo
                alpha = cho_solve((L, True), residual[..., None])[..., 0]

                latent_delta = jnp.einsum(
                    "dbpn,dbn->dbp",
                    kd,
                    alpha,
                )

                return ndtr(
                    (delta_mean + latent_delta - threshold_z)
                    / cond_sd
                )

            assert params.event is not None

            so = self.event.state_effects(ao, params.event, subj)
            sg0 = self.event.state_effects(g0, params.event, subj)
            sg1 = self.event.state_effects(g1, params.event, subj)

            residual = zo[None, :, None, :] - mo[..., None, :] - so

            alpha = cho_solve(
                (L, True),
                jnp.swapaxes(residual, -1, -2),
            )
            alpha = jnp.swapaxes(alpha, -1, -2)

            latent_delta = jnp.einsum(
                "dbpn,dbsn->dbsp",
                kd,
                alpha,
            )

            delta_state = (
                delta_mean[..., None, :]
                + sg1 - sg0
                + latent_delta
            )

            p_state = ndtr(
                (delta_state - threshold_z)
                / cond_sd[..., None, :]
            )

            quad = jnp.sum(residual * alpha, axis=-1)

            prior_state_prob = jnp.clip(
                self.event.state_probabilities(
                    params.event, self.data, subj
                ),
                1e-12,
                1.0,
            )

            log_joint = jnp.log(prior_state_prob) - 0.5 * quad
            posterior_state_prob = jax.nn.softmax(log_joint, axis=-1)

            return jnp.sum(
                posterior_state_prob[..., :, None] * p_state,
                axis=-2,
            )

        return jax.jit(batch_probability)


    def _positive_trend_probabilities(
        self,
        mcmc,
        ages,
        horizons,
        trend_threshold,
        exclude_covariates,
        draw_chunk_size,
        subject_batch_size,
        ci,
        condition_on_subjects,
        verbose=False,
    ):
        post = mcmc if isinstance(mcmc, dict) else mcmc.get_samples(group_by_chain=False)
        n_draws = post["sd_noise"].shape[0]
        ages, horizons = jnp.asarray(ages), jnp.asarray(horizons)

        a0 = jnp.repeat(ages, len(horizons))
        h = jnp.tile(horizons, len(ages))
        a1 = a0 + h
        n_pairs = len(a0)

        # trend_threshold is in outcome units / year.
        # Convert it to the total change threshold for each horizon,
        # then to the standardized scale used internally by the model.
        threshold_z = trend_threshold * h / self.data.y_sd

        batches = []
        n_subjects = jnp.zeros(n_pairs, dtype=jnp.int32)

        for grp in self.data.obs_groups:
            subjects = jnp.asarray(grp["subject_idx"], dtype=jnp.int32)
            rows = jnp.asarray(grp["row_idx"], dtype=jnp.int32)

            for g0 in range(0, len(subjects), subject_batch_size):
                subj = subjects[g0:g0 + subject_batch_size]
                row = rows[g0:g0 + subject_batch_size]
                ao = self.data.age[row]

                valid = (
                    (a0[None, :] >= ao.min(axis=1)[:, None])
                    & (a1[None, :] <= ao.max(axis=1)[:, None])
                )

                batches.append((subj, row, valid))
                n_subjects += valid.sum(axis=0)
        population_sum = jnp.zeros((n_draws, n_pairs))
        batch_probability = self._positive_trend_batch_probability(
            a0,
            a1,
            threshold_z,
            exclude_covariates,
            condition_on_subjects,
        )

        for s0 in range(0, n_draws, draw_chunk_size):
            s1 = min(s0 + draw_chunk_size, n_draws)

            if verbose:
                print(f"Processing posterior draws {s0}:{s1} / {n_draws}")

            params = self.params_from_posterior(post, slice(s0, s1))
            draw_sum = jnp.zeros((s1 - s0, n_pairs))

            for subj, row, valid in batches:
                p = batch_probability(params, subj, row)
                draw_sum += jnp.sum(
                    jnp.where(valid[None, :, :], p, 0.0),
                    axis=1,
                )

            population_sum = population_sum.at[s0:s1].set(draw_sum)

        population_draws = jnp.where(
            n_subjects[None, :] > 0,
            population_sum / n_subjects[None, :],
            jnp.nan,
        )

        alpha = (1 - ci) / 2

        result = {
            "age": a0,
            "horizon": h,
            "end_age": a1,
            "trend_threshold": jnp.full_like(a0, trend_threshold, dtype=float),
            "n_subjects": n_subjects,
            "probability": jnp.mean(population_draws, axis=0),
            "ci_low": jnp.quantile(population_draws, alpha, axis=0),
            "ci_high": jnp.quantile(population_draws, 1 - alpha, axis=0),
        }

        return pd.DataFrame(jax.device_get(result))

    def _positive_trend_probabilities_subjects(
        self,
        mcmc,
        selected_idx,
        trend_threshold,
        exclude_covariates,
        draw_chunk_size,
        subject_batch_size,
        ci,
        condition_on_subjects,
        verbose=False,
    ):
        post = mcmc if isinstance(mcmc, dict) else mcmc.get_samples(group_by_chain=False)
        n_draws = post["sd_noise"].shape[0]

        selected_subject_idx = jnp.asarray(sorted(selected_idx), dtype=jnp.int32)
        if selected_subject_idx.size == 0:
            raise ValueError("subjects must contain at least one subject ID.")

        a0 = jnp.take(jnp.asarray(self.data.first), selected_subject_idx)
        a1 = jnp.take(jnp.asarray(self.data.last), selected_subject_idx)
        h = a1 - a0
        n_pairs = len(a0)

        threshold_z = trend_threshold * h / self.data.y_sd
        mean_age = jnp.mean(a0)
        mean_horizon = jnp.mean(h)

        pair_positions = {
            int(s): i for i, s in enumerate(jax.device_get(selected_subject_idx))
        }

        batches = []
        for grp in self.data.obs_groups:
            positions = [
                i
                for i, s in enumerate(grp["subject_idx"])
                if int(s) in pair_positions
            ]
            if not positions:
                continue

            pos = jnp.asarray(positions)
            subjects = jnp.asarray(grp["subject_idx"], dtype=jnp.int32)[pos]
            rows = jnp.asarray(grp["row_idx"], dtype=jnp.int32)[pos]

            for g0 in range(0, len(subjects), subject_batch_size):
                subj = subjects[g0:g0 + subject_batch_size]
                row = rows[g0:g0 + subject_batch_size]

                valid = jnp.zeros((len(subj), n_pairs), dtype=bool)
                for bi, s in enumerate(jax.device_get(subj)):
                    valid = valid.at[bi, pair_positions[int(s)]].set(True)

                batches.append((subj, row, valid))

        if not batches:
            raise ValueError("No subjects matched the requested subject set.")

        population_sum_scalar = jnp.zeros((n_draws,))
        batch_probability = self._positive_trend_batch_probability(
            a0,
            a1,
            threshold_z,
            exclude_covariates,
            condition_on_subjects,
        )

        for s0 in range(0, n_draws, draw_chunk_size):
            s1 = min(s0 + draw_chunk_size, n_draws)

            if verbose:
                print(f"Processing posterior draws {s0}:{s1} / {n_draws}")

            params = self.params_from_posterior(post, slice(s0, s1))
            draw_sum_scalar = jnp.zeros((s1 - s0,))

            for subj, row, valid in batches:
                p = batch_probability(params, subj, row)
                draw_sum_scalar += jnp.sum(
                    jnp.where(valid[None, :, :], p, 0.0),
                    axis=(1, 2),
                )

            population_sum_scalar = population_sum_scalar.at[s0:s1].set(draw_sum_scalar)

        alpha = (1 - ci) / 2
        scalar_draws = population_sum_scalar / len(selected_subject_idx)
        return {
            "probability": float(jax.device_get(jnp.mean(scalar_draws))),
            "ci_low": float(jax.device_get(jnp.quantile(scalar_draws, alpha))),
            "ci_high": float(jax.device_get(jnp.quantile(scalar_draws, 1 - alpha))),
            "mean_age": float(jax.device_get(mean_age)),
            "mean_horizon": float(jax.device_get(mean_horizon)),
        }

    def plot_subject(self, mcmc, subject: Any, n_draws: int = 200, ci: float = 0.9,
                     ax=None, seed: int = 0, show_observed: bool = True,
                     title: str | None = None, full_age_range: bool = False,
                     exclude_covariates: Sequence[str] | None = None,
                     model_color: str | None = None, data_color: str | None = None):
        """Plot posterior predictive latent trajectories for one subject."""
        i = self.data.id_to_i[subject]
        r = self.data.rows[i]
        post = mcmc if isinstance(mcmc, dict) else mcmc.get_samples(group_by_chain=False)
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(post["sd_noise"]), min(n_draws, len(post["sd_noise"])), replace=False)
        params = self.params_from_posterior(post, sel)

        ao, zo, Xo = self.data.age_np[r], self.data.z_np[r], self.X_np[r]
        ag = np.linspace(self.min_age, self.max_age, 120) if full_age_range else np.linspace(ao.min(), ao.max(), 120)
        Xg = self.mean.design(ag)

        Ko = _to_numpy_host(self.latent_covariance(ao, ao, params, subject_idx=i))
        Kg = _to_numpy_host(self.latent_covariance(ag, ag, params, subject_idx=i))
        Kgo = _to_numpy_host(self.latent_covariance(ag, ao, params, subject_idx=i))
        V = _to_numpy_host(self.observation.add_noise(Ko, params.observation))
        mo = _to_numpy_host(self.mean_effect(ao, Xo, params.mean, i))
        mg_full = _to_numpy_host(self.mean_effect(ag, Xg, params.mean, i))

        excluded_effect_g = np.zeros_like(mg_full)
        if exclude_covariates:
            if not isinstance(self.mean, AdditiveMean):
                raise ValueError(f"exclude_covariates requires AdditiveMean, got {type(self.mean).__name__}.")
            for name in exclude_covariates:
                contribution = _to_numpy_host(self.mean.covariate_effect(name, ag, params.mean, i))
                while contribution.ndim < mg_full.ndim:
                    contribution = contribution[..., None]
                excluded_effect_g += contribution

        bo, bg = np.zeros_like(mo), np.zeros_like(mg_full)
        if self.event is not None:
            assert params.event is not None
            so = _to_numpy_host(self.event.state_effects(ao, params.event, i))
            sg = _to_numpy_host(self.event.state_effects(ag, params.event, i))
            state_prob = _to_numpy_host(self.subject_loglik_components(params, subject)["event_state_probability"])
            state_prob = state_prob.reshape((len(sel), -1))
            chosen = np.asarray([rng.choice(state_prob.shape[1], p=p / p.sum()) for p in state_prob])
            draw = np.arange(len(sel))
            bo, bg = so[draw, chosen], sg[draw, chosen]

        rhs = (zo[None, :] - mo - bo)[..., None]
        solve_rhs = np.linalg.solve(V, rhs)[..., 0]
        A = np.linalg.solve(V, np.swapaxes(Kgo, -1, -2))
        conditional_mean = (mg_full + bg + np.einsum("dgn,dn->dg", Kgo, solve_rhs)
                            - excluded_effect_g)
        conditional_cov = Kg - np.matmul(Kgo, A) + 1e-7 * np.eye(len(ag))
        conditional_cov = (conditional_cov + np.swapaxes(conditional_cov, -1, -2)) / 2

        L = self._stable_cholesky(conditional_cov)
        eps = rng.normal(size=(len(sel), len(ag)))
        curves = self.data.y_mean + self.data.y_sd * (
            conditional_mean + np.einsum("dgn,dn->dg", L, eps))
        lo, med, hi = np.quantile(curves, [(1 - ci) / 2, 0.5, 1 - (1 - ci) / 2], axis=0)

        ax = ax or plt.subplots()[1]
        if show_observed:
            ax.scatter(ao, self.data.df.loc[r, self.y_col], s=18, zorder=3, color=data_color or "C0", alpha=0.5, edgecolors="none")
        ax.fill_between(ag, lo, hi, alpha=0.2, color=model_color or "C0", edgecolor="none", linewidth=0)
        ax.plot(ag, med, color=model_color or "C0")
        ax.set(xlabel="Age", ylabel=self.y_col,
               title=f"Subject {subject}" if title is None else title)
        return ax

    def plot_generated(
        self,
        mcmc,
        n: int = 20,
        ages: ArrayLike | None = None,
        observed: bool = False,
        ax=None,
        seed: int = 1,
    ):
        """Plot ``n`` trajectories sampled from the posterior predictive.

        Each trajectory is drawn from the population prior given a single
        posterior draw of the global parameters.  No conditioning on observed
        data is performed — these are prior-predictive samples at the
        population level, useful for prior/posterior predictive checks.

        Parameters
        ----------
        mcmc:
            A fitted NumPyro ``MCMC`` object.
        n:
            Number of trajectories to plot.
        ages:
            Age grid for the trajectories. Defaults to 120 evenly spaced
            points spanning the observed age range.
        observed:
            If ``True``, add observation noise to each trajectory.
        ax:
            Matplotlib axes. A new figure is created when ``None``.

        Returns
        -------
        matplotlib ``Axes``.
        """
        post = mcmc.get_samples(group_by_chain=False)
        rng = np.random.default_rng(seed)
        ages = np.asarray(
            ages
            if ages is not None
            else np.linspace(self.data.age_np.min(), self.data.age_np.max(), 120)
        )
        X = self.mean.design(ages)
        curves = []

        for draw_idx in rng.integers(len(post["sd_noise"]), size=n):
            params = self.params_from_posterior(post, int(draw_idx))
            mu = _to_numpy_host(self.mean_effect(ages, X, params.mean))
            K = _to_numpy_host(self.latent_covariance(ages, ages, params))
            K = K + 1e-7 * np.eye(len(ages))
            z = rng.multivariate_normal(mu, K)

            if self.event is not None:
                assert params.event is not None
                _, step, _ = self.event.sample_new_subject(
                    rng,
                    ages,
                    params.event,
                    y_sd=self.data.y_sd,
                )
                z += step

            if observed:
                sd_noise = float(jax.device_get(params.observation["sd_noise"]))
                z += rng.normal(0.0, sd_noise, len(ages))

            curves.append(self.data.y_mean + self.data.y_sd * z)

        ax = ax or plt.subplots()[1]
        ax.plot(ages, np.asarray(curves).T, alpha=0.35)
        ax.set(
            xlabel="Age",
            ylabel=self.y_col,
            title="Posterior-generated subjects",
        )
        return ax

    def plot_random_subjects_grid(
        self,
        mcmc,
        n_subjects: int = 25,
        n_draws: int = 50,
        ci: float = 0.9,
        seed: int = 0,
        true_latent: bool = True,
        figsize: tuple[float, float] = (15, 15),
        layout: tuple[int, int] = (5, 5),
        full_age_range: bool = False,
        exclude_covariates: Sequence[str] | None = None,
    ):
        """Plot posterior predictive trajectories for a random subset of subjects.

        Calls :meth:`plot_subject` for each selected subject and arranges the
        panels in a grid.  When ``burst_has_event`` is present in the data,
        the true event indicator is shown in each panel title alongside the
        posterior event probability.

        Parameters
        ----------
        mcmc:
            A fitted NumPyro ``MCMC`` object.
        n_subjects:
            Number of randomly selected subjects to include.
        n_draws:
            Posterior draws passed to each :meth:`plot_subject` call.
        ci:
            Credible interval width.
        true_latent:
            If ``True`` and ``y_latent`` is in the data, overlay the true
            latent trajectory in red.
        figsize:
            Figure size in inches ``(width, height)``.
        layout:
            Grid dimensions ``(n_rows, n_cols)``.
        full_age_range:
            Forward to :meth:`plot_subject`; when ``True`` the prediction grid
            spans the full observed model age range.
        exclude_covariates:
            Covariate term names to omit from every displayed subject trajectory.
            The full fitted mean is still used for conditioning on observations.

        Returns
        -------
        ``(fig, axes)`` where ``axes`` is a 2-D NumPy array of ``Axes``.
        """
        if n_subjects <= 0:
            raise ValueError("n_subjects must be positive.")

        rng = np.random.default_rng(seed)
        chosen = rng.choice(
            list(self.data.ids),
            size=min(n_subjects, len(self.data.ids)),
            replace=False,
        )

        true_event: dict[Any, bool] = {}
        if self.event is not None and "burst_has_event" in self.data.df.columns:
            true_event = (
                self.data.df.groupby(self.id_col, sort=False)["burst_has_event"]
                .any()
                .to_dict()
            )

        n_rows, n_cols = layout
        fig, axes = plt.subplots(
            n_rows,
            n_cols,
            figsize=figsize,
            sharex=True,
            sharey=True,
        )
        axes = np.asarray(axes, dtype=object).reshape(n_rows, n_cols)

        for ax, subject in zip(axes.ravel(), chosen):
            self.plot_subject(
                mcmc,
                subject,
                n_draws=n_draws,
                ci=ci,
                ax=ax,
                seed=int(rng.integers(0, 2**31 - 1)),
                show_observed=True,
                title="",
                full_age_range=full_age_range,
                exclude_covariates=exclude_covariates,
            )

            subj_df = self.data.df[self.data.df[self.id_col] == subject]
            if true_latent and "y_latent" in self.data.df.columns:
                ax.plot(
                    subj_df[self.age_col].to_numpy(),
                    subj_df["y_latent"].to_numpy(),
                    color="C3",
                    lw=2,
                )
            else:
                ax.plot(
                    subj_df[self.age_col].to_numpy(),
                    subj_df[self.y_col].to_numpy(),
                    "o",
                    color="C3",
                    ms=3,
                )

            if self.event is not None:
                p_event = self.event_probability(mcmc, subject)
                truth = bool(true_event.get(subject, False))
                ax.set_title(
                    f"P(event)={p_event:.2f},\ntruth={int(truth)}",
                    fontsize=9,
                )
            else:
                ax.set_title(str(subject), fontsize=9)
            ax.grid(False)

        for ax in axes.ravel()[len(chosen):]:
            ax.axis("off")

        fig.supxlabel(self.age_col, fontsize=11)
        fig.supylabel(self.y_col, fontsize=11)
        fig.tight_layout()
        return fig, axes


# ---------------------------------------------------------------------------
# Simulation using the same components
# ---------------------------------------------------------------------------

class ModelSimulator:
    """Generate synthetic longitudinal data from the same reusable components."""

    def __init__(
        self,
        mean: MeanComponent,
        covariance: CovarianceComponent,
        event: EventComponent | None = None,
    ):
        self.mean = mean
        self.covariance = covariance
        self.event = event

    def generate(
        self,
        *,
        n_subjects: int,
        ages_per_subject: int | tuple[int, int],
        age_range: tuple[float, float],
        mean_params: Mapping[str, ArrayLike],
        covariance_params: Mapping[str, ArrayLike],
        event_params: Mapping[str, ArrayLike] | None = None,
        sd_noise: float = 0.12,
        y_mean: float = 0.0,
        y_sd: float = 1.0,
        observed: bool = True,
        include_latent: bool = False,
        id_col: str = "id",
        age_col: str = "age",
        y_col: str = "output",
        seed: int = 0,
    ) -> pd.DataFrame:
        rng = np.random.default_rng(seed)

        if n_subjects <= 0:
            raise ValueError("n_subjects must be positive.")
        age_lo, age_hi = map(float, age_range)
        if not np.isfinite(age_lo) or not np.isfinite(age_hi) or age_hi <= age_lo:
            raise ValueError("age_range must satisfy finite bounds with high > low.")
        if not np.isfinite(y_sd) or y_sd <= 0:
            raise ValueError("y_sd must be a finite positive value.")
        if sd_noise < 0:
            raise ValueError("sd_noise must be non-negative.")

        if isinstance(ages_per_subject, tuple):
            lo_n, hi_n = map(int, ages_per_subject)
            if lo_n <= 0 or hi_n < lo_n:
                raise ValueError(
                    "ages_per_subject range must satisfy 0 < low <= high."
                )

            def draw_n_obs() -> int:
                return int(rng.integers(lo_n, hi_n + 1))
        else:
            n_fixed = int(ages_per_subject)
            if n_fixed <= 0:
                raise ValueError("ages_per_subject must be positive.")

            def draw_n_obs() -> int:
                return n_fixed

        rows: list[dict[str, Any]] = []
        for i in range(int(n_subjects)):
            n_obs = draw_n_obs()
            ages = np.sort(rng.uniform(age_lo, age_hi, size=n_obs))
            X = self.mean.design(ages)
            mu = _to_numpy_host(self.mean.effect(ages, X, mean_params))

            K = _to_numpy_host(
                self.covariance.kernel(
                    ages,
                    ages,
                    covariance_params,
                )
            )
            K = (K + K.T) / 2.0 + 1e-7 * np.eye(n_obs)
            z_latent = rng.multivariate_normal(mu, K)

            event_meta: dict[str, float] = {}
            if self.event is not None:
                if event_params is None:
                    raise ValueError(
                        "event_params must be supplied when an event component is used."
                    )
                _, step, event_meta = self.event.sample_new_subject(
                    rng,
                    ages,
                    event_params,
                    y_sd=y_sd,
                )
                z_latent = z_latent + step

            z_obs = (
                z_latent + rng.normal(0.0, sd_noise, size=n_obs)
                if observed
                else z_latent.copy()
            )
            y_obs = y_mean + y_sd * z_obs
            subject_id = f"sim_{i}"

            for j in range(n_obs):
                row = {
                    id_col: subject_id,
                    age_col: float(ages[j]),
                    y_col: float(y_obs[j]),
                }
                if include_latent:
                    row["z_latent"] = float(z_latent[j])
                    row["y_latent"] = float(y_mean + y_sd * z_latent[j])
                    row["z_observed"] = float(z_obs[j])
                    if self.event is not None:
                        row["burst_has_event"] = bool(event_meta.get("burst_has_event", 0.0))
                        row["burst_amp"] = event_meta.get("burst_amp", np.nan)
                        row["burst_magnitude"] = event_meta.get("burst_magnitude", np.nan)
                        row["burst_center"] = event_meta.get("burst_center", np.nan)
                        row["burst_duration"] = event_meta.get("burst_duration", np.nan)
                rows.append(row)

        return (
            pd.DataFrame(rows)
            .sort_values([id_col, age_col])
            .reset_index(drop=True)
        )


def generate_dataset(
    n_subjects: int = 20,
    ages_per_subject: int | tuple[int, int] = 6,
    age_range: tuple[float, float] = (50.0, 90.0),
    id_col: str = "id",
    age_col: str = "age",
    y_col: str = "output",
    spline_df: int = 4,
    baseline: float = 60.0,
    gp: bool = False,
    burst: bool = False,
    gp_min_length: float = 5.0,
    burst_duration: tuple[float, float] = (0.5, 5.0),
    burst_min: float = 0.0,
    burst_sign: float = -1.0,
    burst_ref_range: tuple[float, float] = (50.0, 90.0),
    burst_event_window: str = "reference",
    burst_model: str = "mixture",
    burst_magnitudes: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0),
    burst_mag_ratios: ArrayLike | None = None,
    burst_hazard_doubling_time: float = 10.0,
    y_mean: float = 0.0,
    y_sd: float = 1.0,
    observed: bool = True,
    include_latent: bool = False,
    seed: int = 0,
    beta: ArrayLike | None = None,
    sd_intercept: float = 0.6,
    sd_slope: float = 0.15,
    sd_noise: float = 0.12,
    sd_gp: float = 0.4,
    gp_length: float | None = None,
    burst_prob: float = 0.25,
    burst_sd: float = 1.25,
    gp_kernel: str = "se",
) -> pd.DataFrame:
    """Simulate data from the reusable mean/covariance/event components.

    ``burst_model="mixture"`` uses :class:`GombMagnitudeMixtureBurst`;
    ``"continuous"`` uses :class:`GombLogisticBurst`.
    """
    age_lo, age_hi = map(float, age_range)

    mean = SplineMean(df=spline_df, lower_bound=baseline)
    mean.prepare(np.linspace(age_lo, age_hi, max(int(spline_df) + 2, 8)))
    if mean.n_coef is None:
        raise RuntimeError("Failed to prepare spline basis.")
    beta = np.linspace(0.3, -0.3, mean.n_coef) if beta is None else np.asarray(beta, float)
    if np.shape(beta) != (mean.n_coef,):
        raise ValueError(f"beta must have shape ({mean.n_coef},), got {np.shape(beta)}.")
    mean_params = {"beta": np.asarray(beta, float)}

    if min(sd_intercept, sd_slope, sd_noise) < 0:
        raise ValueError("sd_intercept, sd_slope and sd_noise must be non-negative.")

    covariance_components: list[CovarianceComponent] = [RandomInterceptSlope(baseline=baseline)]
    covariance_params: ParamDict = {"sd_intercept": float(sd_intercept), "sd_slope": float(sd_slope)}

    if gp:
        if sd_gp < 0:
            raise ValueError("sd_gp must be non-negative.")
        if gp_kernel == "se":
            gp_length = gp_min_length + 4.0 if gp_length is None else float(gp_length)
            covariance_components.append(SquaredExponentialGP(min_length=gp_min_length))
            covariance_params.update(sd_gp=float(sd_gp), gp_length=float(gp_length))
        elif gp_kernel == "iw":
            covariance_components.append(IntegratedWienerGP(baseline=baseline))
            covariance_params["sd_gp"] = float(sd_gp)
        elif gp_kernel == "dso":
            covariance_components.append(DampedSecondOrderGP())
            covariance_params.update(sd_gp=float(sd_gp), gp_omega0=0.2, gp_damping_ratio=1.2)
        else:
            raise ValueError("gp_kernel must be 'se', 'iw', or 'dso'.")

    event_component: EventComponent | None = None
    event_params: ParamDict | None = None
    if burst:
        if not 0 <= burst_prob <= 1:
            raise ValueError("burst_prob must lie in [0, 1].")

        if burst_model == "mixture":
            event_component = GombMagnitudeMixtureBurst(
                magnitudes=tuple(map(float, burst_magnitudes)), duration_range=burst_duration,
                sign=burst_sign, ref_range=burst_ref_range, event_window=burst_event_window)
            k = len(event_component.magnitudes)
            ratios = np.full(k - 1, 0.6) if burst_mag_ratios is None else np.asarray(burst_mag_ratios, float)
            if ratios.shape != (k - 1,) or np.any((ratios <= 0) | (ratios >= 1)):
                raise ValueError(f"burst_mag_ratios must have shape ({k - 1},) with values in (0, 1).")
            q = event_component._q(jnp.asarray(burst_prob), jnp.asarray(ratios))
            event_params = {
                "burst_prob": float(burst_prob),
                "hazard_doubling_time": float(burst_hazard_doubling_time),
                "magnitude_ratio": jnp.asarray(ratios),
                "q": q,
                "magnitude_prob": event_component._magnitude_weights(q),
                "amplitudes": jnp.asarray(event_component.magnitudes) / y_sd,
            }
        elif burst_model == "continuous":
            if burst_sd < 0:
                raise ValueError("burst_sd must be non-negative.")
            event_component = GombLogisticBurst(
                duration_range=burst_duration, min_magnitude=burst_min, sign=burst_sign,
                ref_range=burst_ref_range, event_window=burst_event_window)
            event_params = {
                "burst_prob": float(burst_prob),
                "hazard_doubling_time": float(burst_hazard_doubling_time),
                "burst_scale": float(burst_sd),
                "burst_log_amp_sd": 0.3,
            }
        else:
            raise ValueError("burst_model must be 'mixture' or 'continuous'.")

    simulator = ModelSimulator(mean=mean, covariance=SumCovariance(covariance_components),
                               event=event_component)
    return simulator.generate(
        n_subjects=n_subjects, ages_per_subject=ages_per_subject, age_range=age_range,
        mean_params=mean_params, covariance_params=covariance_params, event_params=event_params,
        sd_noise=sd_noise, y_mean=y_mean, y_sd=y_sd, observed=observed,
        include_latent=include_latent, id_col=id_col, age_col=age_col, y_col=y_col, seed=seed)
