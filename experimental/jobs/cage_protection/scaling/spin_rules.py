"""Check every translation of each dimensionless spin rule in the full charge sector."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from ..results import array_hash
from ..spin_deformation_central import Ring
from ..spin_deformation_central_recovery import full_jumps
from ..spin_deformation_model import JUMP_NAMES
from ..spin_dynamics import ANISOTROPY, TOL, _bond_operators


def _exteriors(configs, powers, codes, support, local, op):
    """Count distinct active exteriors and verify their complete local action.

    Each nonzero local matrix entry requires one output for every source
    with its input pattern. Count these independently of the sparse embedding,
    then verify the matrix element and exterior on every actual transition.
    """
    digits = configs[:, support]
    pattern = (digits + 1) @ (3 ** np.arange(len(support) - 1, -1, -1))
    exterior = codes - digits @ powers[list(support)]
    count = np.bincount(pattern, minlength=len(local)) @ np.count_nonzero(local, axis=0)
    row, col = op.nonzero()
    if len(row) != count or np.any(exterior[row] != exterior[col]):
        raise ArithmeticError(f"Missing output or changed exterior on sites {support}")
    if count:
        expected = local[pattern[row], pattern[col]]
        actual = np.asarray(op[row, col]).ravel()
        if np.any(expected == 0) or np.max(abs(actual - expected)) > TOL:
            raise ArithmeticError(f"Incorrect local action on sites {support}")
    return len(np.unique(exterior[col]))


def record_rules(out, case, sector, *, monitor_rate=8.0):
    """Audit a single rung, also when it is one component of an encoded input."""
    length = case.length
    cfg, psi = sector.configs, sector.target
    if isinstance(sector, Ring):
        n, h = length // 2, sector.h
        jumps = full_jumps(sector)
        sites = tuple(sparse.diags_array((s == 0).astype(float), format="csr") for s in cfg.T)
        bonds = tuple((i, (i + 1) % length) for i in range(length))
        # Large-ring bounds use only the sum of the two projector families.
        difference = sector.count - sum(jumps[1::4] + sites)
        if np.max(abs(difference.data), initial=0) > TOL:
            raise ArithmeticError("Summed monitor disagrees with the translated checks")
    else:
        n, h = sector.n, sector.hamiltonian
        jumps, sites, bonds = sector.preparation, sector.site_monitors, sector.bonds
        for bright, monitor in zip(jumps[1::4], sector.bond_monitors, strict=True):
            if np.max(abs((bright - monitor).data), initial=0) > TOL:
                raise ArithmeticError("Bright monitor differs from preparation projector")
    eigen_error = np.linalg.norm(h @ psi - ANISOTROPY * length * psi)
    if max(eigen_error, abs(np.linalg.norm(psi) - 1)) > TOL:
        raise ArithmeticError("Invalid spin target")
    powers = 3 ** np.arange(length - 1, -1, -1)
    codes = cfg @ powers
    p = n * (length - n) / (length * (length - 1))
    sources = {}
    if p:
        for label, probe in sector.probes.items():
            source = probe @ psi / np.sqrt(2 * p)
            if max(abs(np.linalg.norm(source) - 1), abs(np.vdot(psi, source))) > TOL:
                raise ArithmeticError(f"Invalid {label} error image")
            sources[label] = source
    patterns, matrices = _bond_operators()
    incidence = np.zeros(length)
    incidence[0], incidence[1] = 1, -1
    for k, name in enumerate((*JUMP_NAMES, "zero_site")):
        on_site = name == "zero_site"
        local = np.diag([0.0, 1.0, 0.0]) if on_site else matrices[k]
        supports = tuple((i,) for i in range(length)) if on_site else bonds
        translated = sites if on_site else jumps[k::4]
        exteriors, darkness, inflow = [], [], []
        response = {key: [] for key in sources}
        for support, op in zip(supports, translated, strict=True):
            exteriors.append(_exteriors(cfg, powers, codes, support, local, op))
            darkness.append(float(np.linalg.norm(op @ psi)))
            # Tr(P J J^dagger) measures squared direct inflow, independent of darkness.
            inflow.append(float(np.linalg.norm(op.conj().T @ psi) ** 2))
            for label, source in sources.items():
                response[label].append(float(np.linalg.norm(op @ source) ** 2))
        expected = {"bond_pump": 2 * p, "remove": p}.get(name, 0.0)
        np.testing.assert_allclose(inflow, expected, atol=TOL, rtol=0)
        if max(darkness) > TOL:
            raise ArithmeticError(f"Non-dark translated spin operator {name}")
        if sources and name in ("bright", "zero_site"):
            # The gradient changes the relative sign of neighboring parents.
            # The two-zero image is invisible to all bright projectors.
            gradient = 0 if on_site else [(incidence[i] - incidence[j]) ** 2 / 4 for i, j in bonds]
            defect = abs(incidence) if on_site else 0
            np.testing.assert_allclose(response["kinetic"], gradient, atol=TOL, rtol=0)
            np.testing.assert_allclose(response["potential"], defect, atol=TOL, rtol=0)
        signature = dict(
            support="site" if on_site else "oriented nearest neighbor",
            local_patterns=((-1,), (0,), (1,)) if on_site else patterns,
            local_coefficients=local,
            norm=np.linalg.norm(local, ord=2),
            rate_per_check=0.0 if on_site else 1.0,
            kappa=monitor_rate if on_site or name == "bright" else 0.0,
        )
        out.row(
            "size_rules",
            **case.fields,
            rule_id=name,
            method="translated_matrix_elements",
            rule_signature=signature,
            n=n,
            total_sz=2 * n - length,
            boundary="periodic" if isinstance(sector, Ring) else sector.boundary,
            sector_dimension=len(psi),
            basis_hash=array_hash(cfg),
            tolerance=TOL,
            scope="magnetization_sector",
            target_dimension=1,
            target_hash=array_hash(psi),
            eigen_residual=eigen_error,
            support=supports,
            translated_checks=len(translated),
            **{key: value for key, value in signature.items() if key != "support"},
            exteriors=exteriors,
            allowed_outputs=True,
            darkness=max(darkness),
            direct_inflow=np.sqrt(inflow[0]),
            direct_inflow_by_translation=np.sqrt(inflow),
            monitor_response={key: np.sqrt(2 * p * v[0]) for key, v in response.items()}
            if name in ("bright", "zero_site")
            else None,
            activity_gradient=response.get("kinetic"),
            activity_shell_defect=response.get("potential"),
        )
