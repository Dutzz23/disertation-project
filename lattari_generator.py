"""Lattari et al. (2022) synthetic InSAR time-series generator (trimmed version).

Only the parts used by the notebooks in this folder are kept
(generated_data.ipynb, using_analysis_cps.ipynb). The full version, with
estimate_properties, simulate_dataset, the save / plot helpers and so on, is in
Disertation/lattari_generator.py.

Contents
--------
* Algorithm 1 (generate_simulated_time_series) and Algorithm 2 (add_trend_changes)
* the significance tests for a CP (check_step, check_velocity, _determine_std_post_change)
* the CP location std used as label (cp_location_std)
* global offset/slope augmentation and outliers
* step / velocity samplers (make_step_sampler, make_velocity_sampler)

Randomness
----------
Every function that draws random numbers takes an ``rng`` argument
(a ``numpy.random.Generator``), e.g. ``rng = np.random.default_rng(2312)``.

Labels
------
A change point (CP) is stored as ``(index, type, posterior_std_days)`` with
type in {"step", "vel", "step+vel"}.
"""
import numpy as np

K_SIGMA = 3.0                # how many std the change must exceed; the paper gives none

CP_COLORS = {"step": "r", 
             "vel": "b", 
             "step+vel": "purple"
             }   # colour of each CP type in plots


# ---------------------------------------------------------------------------
# Significance tests for a change point (used by Algorithm 2)
# ---------------------------------------------------------------------------


def _segment_around(change_point_indices, current_cp_index, n):
    """Indices between the previous and the next CP (or the series ends)."""
    previous_change_point = max([c for c in change_point_indices if c < current_cp_index], default=0)
    next_change_point = min([c for c in change_point_indices if c > current_cp_index], default=n)
    return np.arange(previous_change_point, next_change_point)


# measures how much the step and velocity coefficients can change at a CP, given the data and the neighbouring CPs
def _determine_std_post_change(bt, d, change_point_indices, current_cp_index):
    """Posterior std of the step (S, mm) and velocity (V, mm/yr) coefficients at CP i.

    Model on the segment between the neighbouring CPs:
    y = c0 + c1*t + S*h + V*h*(t - t_cp) + noise, with h = 0 before the CP and 1 after.
    The (t - t_cp) term makes the velocity change start from zero at the CP, so it does
    not create a discontinuity.
    """
    segment_indices = _segment_around(change_point_indices, current_cp_index, len(d))
    t, y = bt[segment_indices] / 365, d[segment_indices]
    step_indicator = (segment_indices >= current_cp_index).astype(float)   # 0 before i, 1 after

    X = np.column_stack([np.ones_like(t), t, step_indicator,
                         step_indicator * (t - bt[current_cp_index] / 365)])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    dof = max(len(y) - X.shape[1], 1)
    s2 = np.sum((y - X @ coef) ** 2) / dof                   # noise variance
    cov = s2 * np.linalg.pinv(X.T @ X)                       # posterior covariance (flat prior)
    # cov[2, 2] = var of step, cov[3, 3] = var of velocity
    return np.sqrt(cov[2, 2]), np.sqrt(cov[3, 3])


def check_step(bt, d, change_point_indices, current_cp_index, dS, k_sigma=K_SIGMA):
    """True if a step of dS mm is at least k_sigma posterior std at this CP."""
    std_S, _ = _determine_std_post_change(bt, d, change_point_indices, current_cp_index)
    return abs(dS) >= k_sigma * std_S


def check_velocity(bt, d, change_point_indices, current_cp_index, dV, k_sigma=K_SIGMA):
    """True if a velocity change of dV mm/yr is at least k_sigma posterior std at this CP."""
    _, std_V = _determine_std_post_change(bt, d, change_point_indices, current_cp_index)
    return abs(dV) >= k_sigma * std_V


def cp_location_std(bt, d, change_point_indices, current_cp_index, cp_type):
    """Posterior std (days) of the CP location, Lattari's Gaussian-target width.

    Profile likelihood over candidate positions tau between the neighbouring CPs:
    p(tau | d) ~ exp(-RSS(tau) / (2 s^2)), flat prior on tau (the prior cancels out
    after normalisation).
    """
    segment_indices = _segment_around(change_point_indices, current_cp_index, len(d))
    t, y = bt[segment_indices] / 365, d[segment_indices]

    taus = segment_indices[3:-3]   # value 3 can cause problems if the segment is too short (handleled below)

    if len(taus) == 0:
        # segment too short to scan candidate positions: assume the CP can be
        # anywhere in the segment with equal probability -> std of a uniform distribution
        
        # mean: L / 2 (L = segment length)
        # mean of x^2: L^2 / 3
        # var = E[x^2] - E[x]^2 = L^2 / 3 - (L/2)^2 = L^2 / 12
        # std = L / sqrt(12)
        return float((bt[segment_indices[-1]] - bt[segment_indices[0]]) / np.sqrt(12)) 
    
    rss = []                       # residual sum of squares for each candidate tau
    for tau in taus:
        step_indicator = (segment_indices >= tau).astype(float)
        cols = [np.ones_like(t), t]
        if "step" in cp_type:
            cols.append(step_indicator)
        if "vel" in cp_type:
            cols.append(step_indicator * (t - bt[tau] / 365))
        X = np.column_stack(cols)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        rss.append(np.sum((y - X @ coef) ** 2))
    rss = np.array(rss)

    s2 = rss.min() / max(len(y) - 4, 1)        # noise variance at the best fit (4 coefficients)
    p = np.exp(-(rss - rss.min()) / (2 * s2))  # likelihood, flat prior on tau
    p /= p.sum()                               # probability distribution over taus
    mu = np.sum(p * bt[taus])                  # posterior mean of tau (days)
    return float(np.sqrt(np.sum(p * (bt[taus] - mu) ** 2)))   # posterior std (days)


# ---------------------------------------------------------------------------
# Algorithm 2: add trend changes
# ---------------------------------------------------------------------------

def add_trend_changes(bt, d, change_point_indices, p_step, p_vel, rng, k_sigma=K_SIGMA):
    """Lattari Algorithm 2.

    p_step() returns a step size (mm), p_vel() a velocity change (mm/yr); the sign is
    chosen here. A CP is kept only if at least one change passes its significance test.
    Returns d, kept indices, and the type that was actually applied at each.
    """
    d = d.copy()
    kept, types = [], []
    for i in list(change_point_indices):
        bt_r, d_r = bt[i:], d[i:].copy()                            # lines 2-3
        d_l = d[:i]                                                 # line 4
        cp_type = rng.choice(["step", "vel", "step+vel"])           # line 5
        step_applied = vel_applied = False
        if cp_type in ("step", "step+vel"):                         # line 8
            dS = p_step()
            if check_step(bt, d, change_point_indices, i, dS, k_sigma):
                if rng.random() < 0.5:                              # inverted
                    dS = -dS
                d_r = d_r + dS                                      # line 16
                step_applied = True
        if cp_type in ("vel", "step+vel"):                          # line 19
            dV = p_vel()                                            # per year
            if check_velocity(bt, d, change_point_indices, i, dV, k_sigma):
                if rng.random() < 0.5:
                    dV = -dV
                d_r = d_r + (bt_r - bt_r[0]) * dV / 365             # line 27
                vel_applied = True
        if step_applied or vel_applied:                             # line 30
            d = np.concatenate([d_l, d_r])
            kept.append(i)
            types.append("step+vel" if step_applied and vel_applied
                         else "step" if step_applied else "vel")
        # else: change point dropped (line 33)
    return d, kept, types


# ---------------------------------------------------------------------------
# Parts of Lattari's generation outside Algorithms 1-2
# ---------------------------------------------------------------------------

def add_offset_and_slope(bt, d, offset_range, slope_range, rng):
    """Global augmentation (Lattari: U[-20, 20] mm and U[-20, 20] mm/yr; here the
    ranges are the p1-p99 of the real first values and real velocities)."""
    off = rng.uniform(*offset_range)
    slope = rng.uniform(*slope_range)                               # mm/yr
    return d + off + slope * bt / 365, off, slope


def add_outliers(d, rate, out_sig, sigma_w, rng):
    """Random spikes; the rate per series and the sizes (x sigma_w) are bootstrapped
    from the real data (out_sig = pooled real outlier sizes)."""
    d = d.copy()
    idx = np.arange(len(d))
    n_out = rng.binomial(len(idx), rate)
    if n_out == 0 or len(out_sig) == 0:
        return d, 0
    pos = rng.choice(idx, n_out, replace=False)
    d[pos] += rng.choice([-1, 1], n_out) * rng.choice(out_sig, n_out) * sigma_w
    return d, int(n_out)


# ---------------------------------------------------------------------------
# Algorithm 1: generate simulated time series
# ---------------------------------------------------------------------------

def generate_simulated_time_series(dataset, p_s, p_tc, cp_min_dis,
                                   a_min, a_max, n_max, p_step, p_vel, out_sig, rng,
                                   offset_range=(-20, 20), slope_range=(-20, 20),
                                   max_tries=1000, k_sigma=K_SIGMA):
    """Lattari Algorithm 1.

    dataset      : list of (bt, d, noise_info), noise_info = dict(sigma_w, out_rate, coh)
    p_s, p_tc    : probability of adding seasonality / trend changes
    cp_min_dis   : minimum distance (samples) between CPs
    a_min, a_max : range of the seasonal amplitude (mm)
    n_max        : maximum number of CPs per series
    p_step, p_vel: callables returning step size (mm) and velocity change (mm/yr)
    out_sig      : real outlier sizes in units of sigma_w (props["out_sig"])

    Returns dataset_sim = [(bt, d), ...], labels[r] = [(index, type, std_days), ...]
    and info[r] = dict(offset, slope, n_outliers, coherence).
    """
    dataset_sim, labels, info = [], [], []
    for bt, d, nz in dataset:                                       # lines 2-3
        bt = np.asarray(bt, float)
        d = np.asarray(d, float).copy()
        len_ts = len(d)                                             # line 4
        d, off, slope = add_offset_and_slope(bt, d, offset_range, slope_range, rng)
        if rng.random() < p_s:                                      # add_seasonality
            A = rng.uniform(a_min, a_max) # amplitude (mm) of the seasonal sine wave
            phi = rng.uniform(-np.pi, np.pi) # phase of the seasonal sine wave
            d = d + A * np.sin(2 * np.pi * bt / 365 + phi)          # line 9
        typed = []
        if rng.random() < p_tc:                                     # add_trend_changes
            n_cp = rng.integers(1, n_max + 1)                       # line 13
            i_cp, tries = [], 0
            while len(i_cp) < n_cp and tries < max_tries:           # lines 15-22
                tries += 1
                i_sampled = rng.integers(1, len_ts)
                if all(abs(i_sampled - i) >= cp_min_dis for i in i_cp):
                    i_cp.append(int(i_sampled))
            i_cp.sort()
            d, kept, types = add_trend_changes(bt, d, i_cp, p_step, p_vel, rng, k_sigma)
            stds = [cp_location_std(bt, d, kept, i, ty) for i, ty in zip(kept, types)]
            typed = list(zip(kept, types, stds))
        d, n_out = add_outliers(d, nz["out_rate"], out_sig, nz["sigma_w"], rng)
        dataset_sim.append((bt, d))                                 # line 25
        labels.append(typed)
        info.append(dict(offset=off, slope=slope, n_outliers=n_out, coherence=nz["coh"]))
    return dataset_sim, labels, info


# ---------------------------------------------------------------------------
# Step / velocity distributions
# ---------------------------------------------------------------------------

def make_step_sampler(rng, scale=3.0, minimum=3.0):
    """p_step(): Rayleigh(scale) step in mm, at least `minimum` (BEAST jumps on
    Slanic give ~3.1 mm). The sign is chosen inside Algorithm 2."""
    return lambda: max(rng.rayleigh(scale), minimum)


def make_velocity_sampler(rng, scale=10.0, minimum=8.0):
    """p_vel(): Rayleigh(scale) velocity change in mm/yr, at least `minimum`.
    With K_SIGMA=3 short segments (std_V ~7 mm/yr) reject smaller changes."""
    return lambda: max(rng.rayleigh(scale), minimum)
