"""Lattari Algorithm 1, with the change points (CPs) drawn from the properties of the
real BEAST CPs instead of generic distributions.

Same inputs and outputs as ``lattari_generator.generate_simulated_time_series``, so the
rest of the pipeline (plots, gaussian labels, saving) works unchanged. What changes:

    property (from the BEAST CPs)        original Lattari            here
    -----------------------------        ----------------            ----
    number of CPs per series             uniform 1..n_max            drawn from the real counts
    distance between CPs                 >= cp_min_dis               >= the real minimum gap
    distance from the series edges       none                        >= the real edge margin
    up/down "bounce" pairs (13%)         none                        added as pairs, real gaps
                                                                     and size ratios
    step size |dS|                       p_step()                    drawn from the real |dS|
    sign of dS                           50/50                       real share of dS > 0
    velocity after a CP                  current + p_vel()           drawn from the real segment
                                                                     velocities (dV = new - current)
    CP type                              1/3 each                    type_probs (real shares)

The CPs still have to pass Lattari's validity test (lg.check_step / lg.check_velocity
with k_sigma), so the labels only contain changes that are visible in the noise.

Usage (in the notebook, after `kept` and `n_kept` are computed):

    import lattari_generator_cp as lgc
    cp_props = lgc.cp_properties(kept, n_kept, n_timestamps)
    lgc.print_cp_properties(cp_props)
    sim, labels, info = lgc.generate_series_with_cp_properties(dataset, cp_props, ...)
"""
import numpy as np
import pandas as pd

import lattari_generator as lg

__all__ = ["cp_properties", "print_cp_properties", "sample_cp_positions",
           "generate_series_with_cp_properties"]

# CP types of the K=3 Lattari test on the real BEAST CPs (beast_cp_statistics.ipynb,
# section 13: step 48%, vel 5%, step+vel 18%, 30% not significant), without the
# not-significant ones
REAL_TYPE_PROBS = {"step": 0.48 / 0.71, "vel": 0.05 / 0.71, "step+vel": 0.18 / 0.71}


# ---------------------------------------------------------------------------
# 1. Properties of the real CPs
# ---------------------------------------------------------------------------
def cp_properties(kept, n_kept, n_timestamps, dt_days=6, bounce_days=36, bounce_ratio=2.0,
                  type_probs=None, vel_percentiles=(1, 99)):
    """Collects the CP properties the generator needs.

    kept         : one row per BEAST CP we trust (columns id, index, dS, vel_after),
                   as in my_own_analysis_cps.ipynb
    n_kept       : number of kept CPs of every series (including the series with 0)
    n_timestamps : samples per series
    bounce_days, bounce_ratio : bounce pair = two consecutive CPs at most bounce_days
                   apart, opposite dS, sizes within a factor bounce_ratio
    type_probs   : share of step / vel / step+vel (default REAL_TYPE_PROBS)
    """
    k = kept.sort_values(["id", "index"])
    idx = k["index"].to_numpy() # the indices of the CPs in the series (t - t0)
    same_series = k["id"].to_numpy()[1:] == k["id"].to_numpy()[:-1] # False values mark the first CP of each series

    # distance (samples) between consecutive CPs of the same series
    gaps = np.diff(idx)[same_series]

    # distance of each CP to the closest edge of the series (samples)
    edge = np.minimum(idx, n_timestamps - 1 - idx)

    # bounce pairs: (previous CP, this CP) close, opposite and of similar size
    dS = k["dS"].to_numpy()
    prev, this = dS[:-1][same_series], dS[1:][same_series]
    ratio = np.abs(this) / np.maximum(np.abs(prev), 1e-9)
    is_bounce = ((np.sign(prev) != np.sign(this)) & (gaps * dt_days <= bounce_days)
                  #  if 1st CP is bigger           if second CP is bigger
                 & (ratio >= 1 / bounce_ratio) & (ratio <= bounce_ratio)) #  the bigger jump can be at most bounce_ratio times the smaller one.
    # share of CPs that belong to a bounce pair -> probability that a new "event" is a
    # pair instead of a single CP: share = 2q / (1 + q)  ->  q = share / (2 - share)       where q is the probability that an event is a pair,
    #                                                                                      1-q that it is a single CP. The factor 2 is because each bounce pair has two CPs.
    #                                                                                      all CPs: (1 − q)N + 2qN = N − qN + 2qN = (1 + q)N
    share_in_bounce = min(2 * is_bounce.sum() / len(k), 0.99)
    p_bounce = share_in_bounce / (2 - share_in_bounce)

    # velocity of the segment after each CP, weighted by the segment length:
    # short BEAST segments have extreme velocities
    seg_len = np.r_[np.diff(idx), 0].astype(float)
    last = np.r_[~same_series, True] # last CP of its series
    seg_len[last] = n_timestamps - 1 - idx[last] # for each CP that is the last of its series, set its segment length to the distance to the end of the series
    vel_after = k["vel_after"].to_numpy(float)
    ok = np.isfinite(vel_after) & (seg_len > 0) 
    vel_after, seg_len = vel_after[ok], seg_len[ok]
    vel_range = _weighted_percentiles(vel_after, seg_len, vel_percentiles) # the 1st and 99th percentile of the velocities, with each velocity weighted by its segment length
    inside = (vel_after >= vel_range[0]) & (vel_after <= vel_range[1]) # mask of the velocities inside that range (vel_range)

    # sign of the jumps outside the bounce pairs
    in_pair = np.zeros(len(k), bool)
    pair_end = np.where(same_series)[0][is_bounce] + 1
    in_pair[pair_end] = in_pair[pair_end - 1] = True

    return dict(
        n_cp=np.asarray(n_kept, int),                    # CPs per series
        min_gap=int(gaps.min()) if len(gaps) else 1,     # samples
        edge=int(np.percentile(edge, 1)),                # samples, 99% of the CPs are further from either end
        abs_dS=np.abs(dS),                               # mm
        sign_up=float((dS[~in_pair] > 0).mean()),        # P(dS > 0) outside bounce pairs
        vel_after=vel_after[inside],                     # mm/yr, segment velocity after a CP
        vel_weight=seg_len[inside] / seg_len[inside].sum(),
        p_bounce=float(p_bounce),
        bounce_gaps=gaps[is_bounce],                     # samples
        bounce_ratios=ratio[is_bounce],                  # |dS second| / |dS first|
        type_probs=dict(REAL_TYPE_PROBS if type_probs is None else type_probs),
        spacing=gaps,                                    # samples, for the comparison plots
    )


def _weighted_percentiles(v, w, q):
    o = np.argsort(v)
    cw = np.cumsum(w[o]) / w.sum()
    return tuple(float(v[o][min(np.searchsorted(cw, p / 100), len(v) - 1)]) for p in q)


def print_cp_properties(p, dt_days=6):
    q = lambda x: np.round(np.percentile(x, [5, 50, 95]), 2)
    print("CPs per series p5/50/95:", q(p["n_cp"]), f" mean {p['n_cp'].mean():.2f}")
    print(f"min gap: {p['min_gap']} samples ({p['min_gap'] * dt_days} days),"
          f"  edge margin: {p['edge']} samples ({p['edge'] * dt_days} days)")
    print("|dS| p5/50/95 (mm):", q(p["abs_dS"]), f"  P(dS > 0) = {p['sign_up']:.2f}")
    print("velocity after a CP p5/50/95 (mm/yr):", q(p["vel_after"]))
    print(f"P(new event is a bounce pair) = {p['p_bounce']:.3f};  bounce gap p5/50/95 (days):",
          q(p["bounce_gaps"] * dt_days), " size ratio p5/50/95:", q(p["bounce_ratios"]))
    print("type shares:", {t: round(v, 2) for t, v in p["type_probs"].items()})


# ---------------------------------------------------------------------------
# 2. Positions of the CPs
# ---------------------------------------------------------------------------
def sample_cp_positions(n_cp, len_ts, p, rng, max_tries=1000):
    """Places n_cp CPs at uniform positions (the real spacing is close to random beyond
    ~2 months), at least p["min_gap"] apart and p["edge"] from both ends.
    With probability p["p_bounce"] a new CP gets a partner a real bounce gap later.

    Returns a sorted list of (index, role), role = "cp", "bounce1" or "bounce2"
    (first / second CP of a bounce pair)."""
    lo, hi = p["edge"], len_ts - 1 - p["edge"]
    taken = []
    out = []

    def free(i):
        return lo <= i <= hi and all(abs(i - j) >= p["min_gap"] for j in taken)

    tries = 0
    while len(out) < n_cp and tries < max_tries:
        tries += 1
        i = int(rng.integers(lo, hi + 1))
        if not free(i):
            continue
        if n_cp - len(out) >= 2 and rng.random() < p["p_bounce"]:
            j = i + int(rng.choice(p["bounce_gaps"]))
            taken.append(i)
            if free(j):
                taken.append(j)
                out += [(i, "bounce1"), (j, "bounce2")]
                continue
            taken.pop()
            continue                                   # no room for the pair, try again
        taken.append(i)
        out.append((i, "cp"))
    return sorted(out)


# ---------------------------------------------------------------------------
# 3. Algorithm 1 with the real CP properties
# ---------------------------------------------------------------------------
def generate_series_with_cp_properties(dataset, cp_props, p_s, a_min, a_max, out_sig, rng,
                                       p_tc=1.0, offset_range=(-20, 20),
                                       slope_range=(-20, 20), k_sigma=lg.K_SIGMA,
                                       label_bounces=True):
    """Like lg.generate_simulated_time_series, with the CPs from cp_properties().

    dataset       : list of (bt, d, noise_info), noise_info = dict(sigma_w, out_rate, coh)
    cp_props      : output of cp_properties
    p_s, a_min, a_max, out_sig, offset_range, slope_range : as in the original
    p_tc          : probability that a series gets CPs (the real share is ~1)
    k_sigma       : Lattari validity test threshold; lower it to keep more small CPs
    label_bounces : True  -> bounce pairs are CPs like the others (tested and labelled)
                    False -> bounce pairs are added as artefacts: always applied,
                             not labelled (the network should learn to ignore them)

    Returns dataset_sim = [(bt, d), ...], labels[r] = [(index, type, std_days), ...]
    and info[r] = dict(offset, slope, n_outliers, coherence, n_proposed, n_bounces).
    """
    p = cp_props
    types = list(p["type_probs"])
    type_p = np.array([p["type_probs"][t] for t in types])
    type_p = type_p / type_p.sum()

    dataset_sim, labels, info = [], [], []
    for bt, d, nz in dataset:
        bt = np.asarray(bt, float)
        d = np.asarray(d, float).copy()
        len_ts = len(d)

        # offset, velocity and seasonality: as in the original
        d, off, slope = lg.add_offset_and_slope(bt, d, offset_range, slope_range, rng)
        if rng.random() < p_s:
            A = rng.uniform(a_min, a_max) # amplitude (mm) of the seasonal sine wave
            phi = rng.uniform(-np.pi, np.pi) # phase of the seasonal sine wave
            d = d + A * np.sin(2 * np.pi * bt / 365 + phi)

        typed, n_cp, n_bounces = [], 0, 0
        if rng.random() < p_tc:
            n_cp = int(rng.choice(p["n_cp"]))
            positions = sample_cp_positions(n_cp, len_ts, p, rng)
            # the CPs the validity test sees (bounces only when they are labelled)
            test_idx = [i for i, role in positions if label_bounces or role == "cp"]

            current_vel = slope           # velocity of the current segment (mm/yr)
            bounce_dS = 0.0               # applied jump of the first half of a bounce pair
            kept, kept_types = [], []
            for i, role in positions:
                # --- proposal: type, dS, dV ---
                if role == "cp":
                    cp_type = types[rng.choice(len(types), p=type_p)]
                    dS = rng.choice(p["abs_dS"]) * (1 if rng.random() < p["sign_up"] else -1)
                    v_new = rng.choice(p["vel_after"], p=p["vel_weight"])
                    dV = v_new - current_vel
                elif role == "bounce1":
                    cp_type = "step"
                    dS = rng.choice(p["abs_dS"]) * rng.choice([-1, 1])
                    dV = 0.0
                else:                     # bounce2: back in the other direction
                    cp_type = "step"
                    dS = -bounce_dS * rng.choice(p["bounce_ratios"])
                    dV = 0.0

                # --- bounce pairs as unlabelled artefacts ---
                if role != "cp" and not label_bounces:
                    d[i:] += dS
                    bounce_dS = dS
                    continue

                # --- validity test (Lattari), then apply ---
                if role == "bounce2" and bounce_dS == 0:
                    continue              # its first half was not applied
                step_ok = "step" in cp_type and lg.check_step(bt, d, test_idx, i, dS, k_sigma)
                vel_ok = "vel" in cp_type and lg.check_velocity(bt, d, test_idx, i, dV, k_sigma)
                if step_ok:
                    d[i:] += dS
                if vel_ok:
                    d[i:] += (bt[i:] - bt[i]) * dV / 365
                    current_vel += dV
                if role == "bounce1":
                    bounce_dS = dS if step_ok else 0.0
                if step_ok or vel_ok:
                    kept.append(i)
                    kept_types.append("step+vel" if step_ok and vel_ok else "step" if step_ok else "vel")
                    n_bounces += role == "bounce1" and step_ok

            stds = [_cp_std(bt, d, kept, i, ty) for i, ty in zip(kept, kept_types)]
            typed = list(zip(kept, kept_types, stds))
            if not label_bounces:
                n_bounces = sum(role == "bounce1" for _, role in positions)

        d, n_out = lg.add_outliers(d, nz["out_rate"], out_sig, nz["sigma_w"], rng)
        dataset_sim.append((bt, d))
        labels.append(typed)
        info.append(dict(offset=off, slope=slope, n_outliers=n_out, coherence=nz["coh"],
                         n_proposed=n_cp, n_bounces=int(n_bounces)))
    return dataset_sim, labels, info


def _cp_std(bt, d, kept, i, cp_type):
    """lg.cp_location_std, or one grid step when the segment around the CP is too short
    for its profile likelihood (bounce pairs are only 3-6 samples apart)."""
    try:
        return lg.cp_location_std(bt, d, kept, i, cp_type)
    except ValueError:
        return 6.0   # one grid step (days)
