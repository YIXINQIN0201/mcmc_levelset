# -*- coding: utf-8 -*-
"""
Trans-dimensional MCMC Geometry Inversion
==========================================
Approximates subsurface target geometry with a variable number of ellipsoids.

Each ellipsoid is controlled by:
  - center     : (x, y, z)  –  X east, Y north, Z positive upward
  - axes       : (a, b, c)  –  semi-axes in metres
  - angles_deg : (roll, pitch, yaw)  –  Euler angles, XYZ convention

The number of ellipsoids is itself a variable perturbed via RJMCMC moves:
  birth, death, center, axes, orientation.

All arithmetic is carried out in negative log-likelihood (phi) space.
Figures are saved to the /plots folder.
"""

import os
import numpy as np
from copy import deepcopy
from scipy.spatial.transform import Rotation as R
import matplotlib.pyplot as plt
from discretize import TensorMesh

os.makedirs("plots", exist_ok=True)


# ============================================================
# Ellipsoid geometry
# ============================================================

def cells_in_ellipsoid(points, center, axes, angles_deg):
    """
    Boolean mask of grid cells whose centres lie inside an ellipsoid.

    Parameters
    ----------
    points : ndarray of shape (N, 3)
        Cell centres.
    center : array_like of shape (3,)
        Ellipsoid centroid (x, y, z).
    axes : array_like of shape (3,)
        Semi-axes (a, b, c).
    angles_deg : array_like of shape (3,)
        Euler angles in degrees (roll, pitch, yaw), XYZ convention.

    Returns
    -------
    ndarray of bool, shape (N,)
        True where the cell centre lies inside the ellipsoid.
    """
    rot   = R.from_euler("xyz", angles_deg, degrees=True).as_matrix()
    diff  = points - np.asarray(center)
    local = diff @ rot
    val   = np.sum((local / np.asarray(axes)) ** 2, axis=1)
    return val <= 1.0


def ellipsoids_to_mask(ellipsoids, cell_centers):
    """
    Convert a list of ellipsoids to a binary occupancy mask on the mesh.

    Returns
    -------
    ndarray of float64, shape (N,)
        Binary occupancy field: 1 inside the union of ellipsoids, 0 outside.
    """
    if len(ellipsoids) == 0:
        return np.zeros(len(cell_centers), dtype=float)
    mask = np.zeros(len(cell_centers), dtype=bool)
    for ell in ellipsoids:
        mask |= cells_in_ellipsoid(
            cell_centers, ell["center"], ell["axes"], ell["angles_deg"]
        )
    return mask.astype(float)


def model_to_field(ellipsoids, cell_centers, susceptibility):
    """
    Convert a list of ellipsoids to a susceptibility model on the mesh.

    Cells inside any ellipsoid (union) are assigned *susceptibility*; all
    other cells are 0.0.
    """
    return ellipsoids_to_mask(ellipsoids, cell_centers) * susceptibility


# ============================================================
# Forward model
# ============================================================

def forward(m, G):
    """
    Linear forward operator: d_pred = G @ m.

    Parameters
    ----------
    m : ndarray of shape (n_cells,)
        Model vector (binary occupancy field).
    G : ndarray of shape (n_obs, n_cells)
        Sensitivity matrix.

    Returns
    -------
    ndarray of shape (n_obs,)
        Predicted data.
    """
    return G @ m


# ============================================================
# Likelihood in negative log space
# ============================================================

def neg_log_likelihood(ellipsoids, d_obs, d_std, G, cell_centers, susceptibility):
    """
    Negative log-likelihood (L2 data misfit).

    phi = 0.5 * sum( (d_obs - d_pred)^2 / d_std^2 )

    A single fixed susceptibility value is applied uniformly to all occupied
    cells for the full inversion run.

    Lower phi is better; phi approaches 0 for a perfect fit.
    All computations remain in negative log space.

    Parameters
    ----------
    ellipsoids : list of dict
        Current model (list of ellipsoid parameter dicts).
    d_obs : ndarray of shape (n_obs,)
        Observed data.
    d_std : ndarray of shape (n_obs,)
        Per-datum standard deviation.
    G : ndarray of shape (n_obs, n_cells)
        Sensitivity matrix.
    cell_centers : ndarray of shape (n_cells, 3)
        Mesh cell centres.
    susceptibility : float
        Fixed susceptibility value (SI) assigned to occupied cells.

    Returns
    -------
    float
        Non-negative data misfit scalar.
    """
    m = model_to_field(ellipsoids, cell_centers, susceptibility)
    d_pred = forward(m, G)
    res = (d_obs - d_pred) / d_std
    return 0.5 * np.dot(res, res)


# ============================================================
# RJMCMC proposals
# ============================================================

def _uniform_logpdf_scalar(x, lo, hi):
    """Log-density of Uniform(lo, hi) for scalar x within support."""
    if lo >= hi:
        raise ValueError("Uniform bounds require lo < hi")
    if x < lo or x > hi:
        return -np.inf
    return -np.log(hi - lo)


def _ellipsoid_prior_logpdf(ellipsoid, bounds):
    """Log-prior density for one ellipsoid under the birth generator."""
    logp = 0.0
    logp += _uniform_logpdf_scalar(float(ellipsoid["center"][0]), *bounds["x"])
    logp += _uniform_logpdf_scalar(float(ellipsoid["center"][1]), *bounds["y"])
    logp += _uniform_logpdf_scalar(float(ellipsoid["center"][2]), *bounds["z"])
    for a in np.asarray(ellipsoid["axes"], dtype=float):
        logp += _uniform_logpdf_scalar(float(a), *bounds["axes"])
    for ang in np.asarray(ellipsoid["angles_deg"], dtype=float):
        logp += _uniform_logpdf_scalar(float(np.mod(ang, 360.0)), 0.0, 360.0)
    return logp


def draw_random_ellipsoid(bounds):
    """Sample one ellipsoid from the prior / birth generator."""
    return {
        "center": np.array([
            np.random.uniform(*bounds["x"]),
            np.random.uniform(*bounds["y"]),
            np.random.uniform(*bounds["z"]),
        ], dtype=float),
        "axes": np.random.uniform(*bounds["axes"], size=3).astype(float),
        "angles_deg": np.random.uniform(0, 360, size=3).astype(float),
    }


def _n_ellipsoids_logprior(n, bounds, lam=1.0):
    """
    Truncated Poisson log-prior on the number of ellipsoids.

    Parameters
    ----------
    n : int
        Number of ellipsoids.
    bounds : dict
        Must contain bounds["n_ellipsoids"] = (n_min, n_max).
    lam : float
        Poisson rate before truncation.

    Returns
    -------
    float
        Log-prior for n under a Poisson(lam) truncated to [n_min, n_max].
    """
    n_min, n_max = bounds["n_ellipsoids"]
    if n < n_min or n > n_max:
        return -np.inf
    support = np.arange(n_min, n_max + 1)
    log_w = support * np.log(lam) - np.array([np.sum(np.log(np.arange(1, k + 1))) if k > 0 else 0.0 for k in support], dtype=float)
    max_log_w = np.max(log_w)
    log_norm = max_log_w + np.log(np.sum(np.exp(log_w - max_log_w)))
    log_p_n = n * np.log(lam) - (np.sum(np.log(np.arange(1, n + 1))) if n > 0 else 0.0)
    return float(log_p_n - log_norm)


def _move_probabilities(
    n, bounds,
    p_birth, p_death, p_center, p_axes, p_orientation,
):
    """State-dependent normalized move probabilities."""
    n_min, n_max = bounds["n_ellipsoids"]
    probs = np.array([
        p_birth if n < n_max else 0.0,
        p_death if n > n_min else 0.0,
        p_center if n > 0 else 0.0,
        p_axes if n > 0 else 0.0,
        p_orientation if n > 0 else 0.0,
    ], dtype=float)
    if probs.sum() <= 0:
        raise ValueError("All proposal probabilities are zero for the current state.")
    probs /= probs.sum()
    names = ["birth", "death", "center", "axes", "orientation"]
    return {k: float(v) for k, v in zip(names, probs)}


def _reflect_scalar(x, lo, hi):
    """Reflect a scalar proposal back into [lo, hi]."""
    if lo >= hi:
        raise ValueError("Require lo < hi for reflection.")
    width = hi - lo
    y = (x - lo) % (2.0 * width)
    if y <= width:
        return lo + y
    return hi - (y - width)


def _reflect_vector(x, lo, hi):
    """Reflect every entry of a vector back into [lo, hi]."""
    x = np.asarray(x, dtype=float)
    return np.array([_reflect_scalar(v, lo, hi) for v in x], dtype=float)


def propose(ellipsoids, bounds,
            p_birth=0.4, p_death=0.4,
            p_center=0.1, p_axes=0.1, p_orientation=0.01,
            step_center=50, step_axes=50, step_angles=90):
    """
    Draw one reversible-jump proposal and return the associated MH correction.

    The Markov state is now just ``ellipsoids``. Susceptibility is fixed for
    the entire run and is not part of the chain.

    Returns
    -------
    new_ellipsoids : list of dict
        Proposed geometry.
    info : dict
        Proposal metadata with keys:
        ``move``                chosen move type
        ``log_q_forward``       log q(x' | x)
        ``log_q_reverse``       log q(x | x')
        ``log_proposal_ratio``  log q(x | x') - log q(x' | x)
    """
    n = len(ellipsoids)

    if step_center is None:
        step_center = 0.02 * max(
            bounds["x"][1] - bounds["x"][0],
            bounds["y"][1] - bounds["y"][0],
            abs(bounds["z"][1] - bounds["z"][0]),
        )
    if step_axes is None:
        step_axes = 0.05 * (bounds["axes"][1] - bounds["axes"][0])

    move_probs = _move_probabilities(
        n, bounds, p_birth, p_death, p_center, p_axes, p_orientation
    )
    move_names = list(move_probs.keys())
    move_pvals = np.array(list(move_probs.values()), dtype=float)
    move = np.random.choice(move_names, p=move_pvals)

    new_ells = deepcopy(ellipsoids)

    if move == "birth":
        newborn = draw_random_ellipsoid(bounds)
        new_ells.append(newborn)
        reverse_probs = _move_probabilities(
            n + 1, bounds, p_birth, p_death, p_center, p_axes, p_orientation
        )
        log_q_forward = np.log(move_probs["birth"])
        log_q_reverse = np.log(reverse_probs["death"]) - np.log(n + 1)

    elif move == "death":
        idx = np.random.randint(n)
        removed = deepcopy(ellipsoids[idx])
        new_ells = [deepcopy(e) for i, e in enumerate(ellipsoids) if i != idx]
        reverse_probs = _move_probabilities(
            n - 1, bounds, p_birth, p_death, p_center, p_axes, p_orientation
        )
        log_q_forward = np.log(move_probs["death"]) - np.log(n)
        log_q_reverse = np.log(reverse_probs["birth"])

    elif move == "center":
        idx = np.random.randint(n)
        new_ells[idx]["center"] = new_ells[idx]["center"] + np.random.randn(3) * step_center
        new_ells[idx]["center"][0] = _reflect_scalar(new_ells[idx]["center"][0], *bounds["x"])
        new_ells[idx]["center"][1] = _reflect_scalar(new_ells[idx]["center"][1], *bounds["y"])
        new_ells[idx]["center"][2] = _reflect_scalar(new_ells[idx]["center"][2], *bounds["z"])
        log_q_forward = np.log(move_probs["center"]) - np.log(n)
        log_q_reverse = log_q_forward

    elif move == "axes":
        idx = np.random.randint(n)
        new_ells[idx]["axes"] = _reflect_vector(
            new_ells[idx]["axes"] + np.random.randn(3) * step_axes,
            *bounds["axes"],
        )
        log_q_forward = np.log(move_probs["axes"]) - np.log(n)
        log_q_reverse = log_q_forward

    else:  # orientation
        idx = np.random.randint(n)
        new_ells[idx]["angles_deg"] = np.mod(
            new_ells[idx]["angles_deg"] + np.random.randn(3) * step_angles,
            360.0,
        )
        log_q_forward = np.log(move_probs["orientation"]) - np.log(n)
        log_q_reverse = log_q_forward

    info = {
        "move": move,
        "log_q_forward": float(log_q_forward),
        "log_q_reverse": float(log_q_reverse),
        "log_proposal_ratio": float(log_q_reverse - log_q_forward),
    }
    return new_ells, info


# ============================================================
# Trans-dimensional MCMC sampler
# ============================================================

def run_mcmc(d_obs, d_std, G, cell_centers, bounds,
             susceptibility,
             initial_ellipsoids=None,
             n_iter=10000, n_burn=2000,
             seed=42,
             verbose_every=1000,
             lambda_n_ell=1.0):
    """
    Trans-dimensional reversible-jump Metropolis-Hastings sampler.

    The Markov state is just ``ellipsoids``. Susceptibility is fixed and used
    in every likelihood evaluation.

    The acceptance test uses

        log_alpha = -(phi_prop - phi_cur)
                    + [log p(n_prop) - log p(n_cur)]
                    + log_q_reverse - log_q_forward

    The continuous ellipsoid prior is still used as the birth generator, so
    the prior density of the newborn geometry cancels with the birth density.
    A separate discrete prior is applied to the model dimension n.

    Returns
    -------
    samples : list of tuple (ellipsoids, phi)
        Post-burn-in states.
    phi_trace : ndarray of shape (n_iter,)
        Neg-log-likelihood at every iteration.
    n_ell_trace : ndarray of shape (n_iter,) of int
        Number of ellipsoids at every iteration.
    stats : dict
        Move attempt/accept diagnostics.
    """
    np.random.seed(seed)

    if initial_ellipsoids is not None:
        current = deepcopy(initial_ellipsoids)
    else:
        current = [draw_random_ellipsoid(bounds) for _ in range(bounds["n_ellipsoids"][0])]

    current_phi = neg_log_likelihood(
        current, d_obs, d_std, G, cell_centers, susceptibility
    )
    current_log_prior_n = _n_ellipsoids_logprior(
        len(current), bounds, lam=lambda_n_ell
    )

    samples = []
    phi_trace = np.zeros(n_iter)
    n_ell_trace = np.zeros(n_iter, dtype=int)
    n_accepted = 0
    move_names = ["birth", "death", "center", "axes", "orientation"]
    move_attempt = {k: 0 for k in move_names}
    move_accept = {k: 0 for k in move_names}

    for it in range(n_iter):
        proposed, info = propose(current, bounds)
        proposed_phi = neg_log_likelihood(
            proposed, d_obs, d_std, G, cell_centers, susceptibility
        )
        proposed_log_prior_n = _n_ellipsoids_logprior(
            len(proposed), bounds, lam=lambda_n_ell
        )
        log_alpha = (
            -(proposed_phi - current_phi)
            + (proposed_log_prior_n - current_log_prior_n)
            + info["log_proposal_ratio"]
        )
        move_attempt[info["move"]] += 1

        if np.log(np.random.rand() + 1e-300) < min(0.0, log_alpha):
            current = proposed
            current_phi = proposed_phi
            current_log_prior_n = proposed_log_prior_n
            n_accepted += 1
            move_accept[info["move"]] += 1

        phi_trace[it] = current_phi
        n_ell_trace[it] = len(current)

        if it >= n_burn:
            samples.append((deepcopy(current), float(current_phi)))

        if verbose_every and (it + 1) % verbose_every == 0:
            msg = (
                f"  iter {it+1:6d}/{n_iter}  phi={current_phi:.3f}  "
                f"n_ell={len(current)}  "
                f"acc={n_accepted/(it+1):.1%}  "
                f"birth={move_accept['birth']}/{move_attempt['birth']}  "
                f"death={move_accept['death']}/{move_attempt['death']}"
            )
            print(msg)

    stats = {
        "acceptance_rate": n_accepted / max(n_iter, 1),
        "move_attempt": move_attempt,
        "move_accept": move_accept,
        "fixed_susceptibility": float(susceptibility),
        "lambda_n_ell": float(lambda_n_ell),
    }
    print(f"Final acceptance rate: {stats['acceptance_rate']:.1%}")
    for move in move_attempt:
        att = move_attempt[move]
        acc = move_accept[move]
        rate = acc / att if att else 0.0
        print(f"  {move:11s}: {acc:6d}/{att:6d} = {rate:6.1%}")
    print(f"Fixed susceptibility: {susceptibility:.6g}")
    print(f"Dimension prior lambda: {lambda_n_ell:.6g}")
    return samples, phi_trace, n_ell_trace, stats


# ============================================================
# Slice plotting helpers
# ============================================================

def _nearest_slice_mask(cell_centers, axis, value):
    """
    Boolean mask for the slice nearest to *value* along *axis* (0=X,1=Y,2=Z).

    Parameters
    ----------
    cell_centers : ndarray of shape (N, 3)
    axis : int
        0 for X, 1 for Y, 2 for Z.
    value : float
        Target coordinate value.

    Returns
    -------
    mask : ndarray of bool, shape (N,)
    actual : float
        The actual coordinate of the selected slice.
    """
    levels  = np.unique(cell_centers[:, axis])
    actual  = levels[np.argmin(np.abs(levels - value))]
    return cell_centers[:, axis] == actual, actual


def _scatter_slice(ax, cell_centers, field, axis, value,
                   cmap="jet", vmin=0, vmax=0.1, title=""):
    """
    Scatter-plot a 2D slice of a scalar field defined on cell centres.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
    cell_centers : ndarray of shape (N, 3)
    field : ndarray of shape (N,)
        Scalar values to colour.
    axis : int
        Slice direction (0=X, 1=Y, 2=Z).
    value : float
        Target coordinate for the slice.
    cmap : str
    vmin, vmax : float
    title : str

    Returns
    -------
    sc : matplotlib.collections.PathCollection
        Scatter handle (for adding a colorbar).
    """
    mask, actual = _nearest_slice_mask(cell_centers, axis, value)
    ix, iy = {0: (1, 2), 1: (0, 2), 2: (0, 1)}[axis]
    xlabels = {0: ("Y", "Z"), 1: ("X", "Z"), 2: ("X", "Y")}
    xlabel, ylabel = xlabels[axis]

    sc = ax.scatter(
        cell_centers[mask, ix], cell_centers[mask, iy],
        c=field[mask], cmap=cmap, vmin=vmin, vmax=vmax,
        s=6, linewidths=0,
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal")
    ax.set_title(title or f"{['X','Y','Z'][axis]} = {actual:.1f}")
    return sc


# ============================================================
# Output figures (all saved to /plots)
# ============================================================

def plot_traces(phi_trace, n_ell_trace, n_burn, save_dir="plots"):
    """
    Plot and save MCMC diagnostic traces.

    Parameters
    ----------
    phi_trace : ndarray of shape (n_iter,)
        Neg-log-likelihood at every iteration.
    n_ell_trace : ndarray of shape (n_iter,) of int
        Number of ellipsoids at every iteration.
    n_burn : int
        Burn-in length (marked with a vertical line).
    save_dir : str
        Output directory.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(phi_trace, lw=0.6, color="steelblue")
    axes[0].axvline(n_burn, color="crimson", ls="--", lw=1.2, label="end burn-in")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("phi  (neg. log-likelihood)")
    axes[0].set_title("Misfit trace")
    axes[0].legend(fontsize=8)

    axes[1].plot(n_ell_trace, lw=0.6, color="darkorange")
    axes[1].axvline(n_burn, color="crimson", ls="--", lw=1.2)
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("# ellipsoids")
    axes[1].set_title("# ellipsoids trace")
    axes[1].yaxis.get_major_locator().set_params(integer=True)

    plt.tight_layout()
    path = os.path.join(save_dir, "trace.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_mean_model(samples, cell_centers, susceptibility, save_dir="plots"):
    """
    Plot and save posterior mean occupancy probability and mean susceptibility.

    The occupancy probability is computed from binary masks, so it is not
    scaled by the fixed susceptibility value.
    """
    occ_fields = np.array([ellipsoids_to_mask(s[0], cell_centers) for s in samples])
    mean_occ = occ_fields.mean(axis=0)
    mean_susc = mean_occ * susceptibility

    cx = np.median(cell_centers[:, 0])
    cy = np.median(cell_centers[:, 1])
    cz = np.median(cell_centers[:, 2])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Posterior mean occupancy and susceptibility", fontsize=12, fontweight="bold")

    slice_axes = [2, 1, 0]
    slice_vals = [cz, cy, cx]
    slice_titles = ["XY (plan)", "XZ (E-W section)", "YZ (N-S section)"]

    for j, (axis, val, title) in enumerate(zip(slice_axes, slice_vals, slice_titles)):
        sc = _scatter_slice(
            axes[0, j], cell_centers, mean_occ, axis, val,
            cmap="jet", vmin=0.0, vmax=1.0, title=f"Occupancy prob. | {title}"
        )
        plt.colorbar(sc, ax=axes[0, j], fraction=0.046, label="probability")

        sc = _scatter_slice(
            axes[1, j], cell_centers, mean_susc, axis, val,
            cmap="jet", vmin=0.0, vmax=susceptibility, title=f"Mean susceptibility | {title}"
        )
        plt.colorbar(sc, ax=axes[1, j], fraction=0.046, label="susceptibility (SI)")

    plt.tight_layout()
    path = os.path.join(save_dir, "mean_model.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_std_model(samples, cell_centers, susceptibility, save_dir="plots"):
    """
    Plot and save posterior occupancy std and susceptibility std.

    The occupancy standard deviation is computed from binary masks and equals
    sqrt(p * (1 - p)) at each cell.
    """
    occ_fields = np.array([ellipsoids_to_mask(s[0], cell_centers) for s in samples])
    std_occ = occ_fields.std(axis=0)
    std_susc = std_occ * susceptibility

    cx = np.median(cell_centers[:, 0])
    cy = np.median(cell_centers[:, 1])
    cz = np.median(cell_centers[:, 2])

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle("Posterior standard deviation", fontsize=12, fontweight="bold")

    slice_axes = [2, 1, 0]
    slice_vals = [cz, cy, cx]
    slice_titles = ["XY (plan)", "XZ (E-W section)", "YZ (N-S section)"]

    for j, (axis, val, title) in enumerate(zip(slice_axes, slice_vals, slice_titles)):
        sc = _scatter_slice(
            axes[0, j], cell_centers, std_occ, axis, val,
            cmap="jet", vmin=0.0, vmax=0.5, title=f"Occupancy std | {title}"
        )
        plt.colorbar(sc, ax=axes[0, j], fraction=0.046, label="std(probability)")

        sc = _scatter_slice(
            axes[1, j], cell_centers, std_susc, axis, val,
            cmap="jet", vmin=0.0, vmax=0.5 * susceptibility, title=f"Susceptibility std | {title}"
        )
        plt.colorbar(sc, ax=axes[1, j], fraction=0.046, label="std(susceptibility)")

    plt.tight_layout()
    path = os.path.join(save_dir, "std_model.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_realizations(samples, cell_centers, susceptibility, n_real=6, save_dir="plots"):
    """
    Plot and save a panel of posterior model realizations (XY plan view).

    Realizations are drawn at equal spacing from the post-burn-in chain.

    Parameters
    ----------
    samples : list of tuple (ellipsoids, phi)
        Post-burn-in MCMC samples.
    cell_centers : ndarray of shape (n_cells, 3)
        Mesh cell centres.
    susceptibility : float
        Fixed susceptibility used for visualization.
    n_real : int
        Number of realizations to display (should be even).
    save_dir : str
        Output directory.
    """
    indices = np.linspace(0, len(samples) - 1, n_real, dtype=int)
    cz      = np.median(cell_centers[:, 2])

    ncols = n_real // 2
    fig, axes = plt.subplots(2, ncols, figsize=(4 * ncols, 8))
    fig.suptitle("Posterior realizations (XY plan view)", fontsize=12, fontweight="bold")

    for ax, idx in zip(axes.ravel(), indices):
        ells, phi = samples[idx]
        field = model_to_field(ells, cell_centers, susceptibility)
        sc = _scatter_slice(ax, cell_centers, field, axis=2, value=cz,
                            cmap="jet", 
                            title=f"sample {idx}  n_ell={len(ells)}")
        plt.colorbar(sc, ax=ax, fraction=0.046)

    plt.tight_layout()
    path = os.path.join(save_dir, "realizations.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


def plot_data_fit(samples, d_obs, d_std, G, cell_centers, susceptibility, save_dir="plots"):
    """
    Plot and save observed vs predicted data from the MAP (minimum phi) sample.

    Parameters
    ----------
    samples : list of tuple (ellipsoids, phi)
        Post-burn-in MCMC samples.
    d_obs : ndarray of shape (n_obs,)
        Observed data.
    d_std : ndarray of shape (n_obs,)
        Per-datum standard deviation.
    G : ndarray of shape (n_obs, n_cells)
        Sensitivity matrix.
    cell_centers : ndarray of shape (n_cells, 3)
        Mesh cell centres.
    susceptibility : float
        Fixed susceptibility used for prediction.
    save_dir : str
        Output directory.
    """
    map_ells, map_phi = min(samples, key=lambda s: s[1])
    d_pred = forward(model_to_field(map_ells, cell_centers, susceptibility), G)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.errorbar(d_obs, d_pred, xerr=d_std,
                fmt="o", ms=4, color="teal", alpha=0.7,
                ecolor="lightgray", elinewidth=0.8, capsize=2,
                label="MAP prediction")
    lims = [min(d_obs.min(), d_pred.min()), max(d_obs.max(), d_pred.max())]
    ax.plot(lims, lims, "k--", lw=1, label="1:1")
    ax.set_xlabel("Observed")
    ax.set_ylabel("Predicted (MAP)")
    ax.set_title(f"Data fit  phi_MAP = {map_phi:.3f}, susc = {susceptibility:.4g}")
    ax.legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(save_dir, "data_fit.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {path}")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":

    import pandas as pd

    # -- Load mesh ----------------------------------------------------------
    mesh         = TensorMesh._readUBC_3DMesh("mesh_0.txt")
    cell_centers = mesh.cell_centers          # (N, 3), X east / Y north / Z up

    # Derive spatial bounds from the mesh
    bounds = {
        "x":            (cell_centers[:, 0].min()+100, cell_centers[:, 0].max()-100),
        "y":            (cell_centers[:, 1].min()+100, cell_centers[:, 1].max()-100),
        "z":            (cell_centers[:, 2].min()+50,  cell_centers[:, 2].max()-50),
        "axes":         (5.0, 20.0),
        # fixed susceptibility is set separately below
        "n_ellipsoids": (2, 8),   # <-- set your own (min, max) here
    }

    # -- Load sensitivity matrix --------------------------------------------
    print("Loading sensitivity matrix...")
    G = np.loadtxt("G.txt")                   # (n_obs, n_cells)

    # -- Load observed data -------------------------------------------------
    df_obs = pd.read_csv("ground_magnetic.csv")
    d_obs  = df_obs["tmi"].to_numpy()          # total magnetic intensity
    d_std  = np.full(len(d_obs), 0.5)

    # -- Fixed susceptibility -----------------------------------------------
    fixed_susceptibility = 0.10  # SI
    lambda_n_ell = 5.0          # truncated-Poisson prior mean for n_ellipsoids

    # -- Run MCMC -----------------------------------------------------------
    n_iter = 10000
    n_burn = 9500

    print("Running Trans-D MCMC with fixed susceptibility...")
    samples, phi_trace, n_ell_trace, stats = run_mcmc(
        d_obs, d_std, G, cell_centers, bounds,
        susceptibility=fixed_susceptibility,
        n_iter=n_iter, n_burn=n_burn,
        seed=0,
        lambda_n_ell=lambda_n_ell,
    )
    print(f"Collected {len(samples)} post-burn-in samples.")

    # -- Save figures -------------------------------------------------------
    plot_traces(phi_trace, n_ell_trace, n_burn)
    plot_mean_model(samples, cell_centers, fixed_susceptibility)
    plot_std_model(samples, cell_centers, fixed_susceptibility)
    plot_realizations(samples, cell_centers, fixed_susceptibility, n_real=6)
    plot_data_fit(samples, d_obs, d_std, G, cell_centers, fixed_susceptibility)
