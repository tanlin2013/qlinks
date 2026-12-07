"""Logical information diagnostics on common-output error images."""

from __future__ import annotations

import numpy as np

TOLERANCE = 1e-10


def _norms(matrices):
    k = matrices.shape[-1]
    delta = matrices - (matrices.trace(axis1=-2, axis2=-1) / k)[:, None, None] * np.eye(k)
    return (
        np.linalg.norm(delta, ord=2, axis=(-2, -1)),
        np.linalg.norm(delta, axis=(-2, -1)),
        np.max(np.abs(delta.diagonal(axis1=-2, axis2=-1)), axis=-1),
        np.max(np.abs(delta * (1 - np.eye(k))), axis=(-2, -1)),
    )


def record_kl(out, gram, labels, **kw):
    """Record all ordered products, along with the worst pair for each norm."""
    g = np.asarray(gram)
    if g.ndim != 4 or g.shape[0] != len(labels) or not len(labels):
        raise ValueError("Expected labels for all errors")
    k = g.shape[-1]
    if g.shape[-2] != k or g.shape[0] != g.shape[1]:
        raise ValueError("Expected square logical blocks and complete error pairs")
    blocks = g.reshape(-1, k, k)
    if not np.isfinite(blocks).all():
        raise ValueError("Non-finite KL product")
    spectral, frob, spread, offdiag = _norms(blocks)

    def pair(i):
        a, b = divmod(int(i), len(labels))
        return labels[a], labels[b]

    # A fixed complex change of logical basis, independent of the code construction.
    u = np.fft.fft(np.eye(k), norm="ortho") * np.exp(1j * np.arange(k))
    spec2, frob2, _, _ = _norms(u.conj().T @ blocks @ u)
    drift = max(np.max(abs(spectral - spec2)), np.max(abs(frob - frob2)))
    if drift > TOLERANCE:
        raise ArithmeticError(f"Logical rotation changed a KL norm by {drift:g}")
    out.row(
        "kl_summary",
        group=out.pair_block(labels, spectral, frob, spread, offdiag),
        **kw,
        pair_count=len(blocks),
        max_spectral=spectral.max(),
        max_frobenius=frob.max(),
        worst_spectral_pair=pair(spectral.argmax()),
        worst_frobenius_pair=pair(frob.argmax()),
        diagonal_spread=spread.max(),
        max_offdiagonal=offdiag.max(),
        rotation_drift=drift,
        kl_tolerance=TOLERANCE,
        kl_pass=bool(max(spectral.max(), frob.max()) < TOLERANCE),
    )
    return float(spectral.max())


def record_channel(out, gram, **kw):
    """Check TP and bound the diamond norm versus replacement by N^c(I/2).

    For G_ab,ij=<E_a i|E_b j>, N^c(|i><j|)_ab=G_ba,ji. The Choi trace
    norm divided by two and the largest pure-input deviation are lower
    bounds. The unnormalized Choi trace norm is an upper bound.
    """
    g = np.asarray(gram)
    if g.ndim != 4 or g.shape[0] != g.shape[1] or g.shape[2:] != (2, 2):
        raise ValueError("Expected a complete Kraus Gram matrix on a qubit")
    if not np.isfinite(g).all():
        raise ValueError("Non-finite channel")
    tp = np.linalg.norm(g.trace(axis1=0, axis2=1) - np.eye(2), ord=2)
    if tp > TOLERANCE:
        raise ValueError(f"Channel is not trace-preserving on the code: {tp:g}")
    env = g.transpose(3, 2, 1, 0)
    n = g.shape[0]
    choi = env.transpose(0, 2, 1, 3).reshape(2 * n, 2 * n)
    if np.max(abs(choi - choi.conj().T)) > TOLERANCE or np.linalg.eigvalsh(choi)[0] < -TOLERANCE:
        raise ValueError("Invalid complementary Choi matrix")
    dist = np.linalg.norm(env[0, 0] - env[1, 1], ord="nuc") / 2
    deviation = choi - np.kron(np.eye(2), (env[0, 0] + env[1, 1]) / 2)
    norm = np.linalg.norm(deviation, ord="nuc")
    key = f"environment_{len(out.rows['kl_channels']):04d}"
    out.array(key, env)
    out.row(
        "kl_channels",
        **kw,
        kraus_count=n,
        tp_residual=tp,
        environment_key=key,
        environment_trace_distance=dist,
        coherence_trace_norm=np.linalg.norm(env[0, 1], ord="nuc"),
        diamond_lower=max(norm / 2, dist),
        diamond_upper=min(2.0, norm),
        comparison="replacement by complementary output on I/2, full diamond norm",
    )
    return float(dist)
