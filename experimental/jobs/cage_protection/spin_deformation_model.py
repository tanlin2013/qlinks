"""Fixed spin-one preparation controls, probe sources and oriented exchange deformations."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from itertools import product
from math import comb

import numpy as np
import scipy.sparse as sp

from qlinks.basis import Basis
from qlinks.local_structure.embedding import embed_local_pattern_operator
from qlinks.models.spin_one_xy import SpinOneXYChainModel, spin_one_xy_fixed_magnetization_dimension

from .results import array_hash
from .spin_dynamics import ANISOTROPY, TOL, SpinSector
from .spin_dynamics import build_sector as build_baseline_sector

JUMP_NAMES = ("bond_pump", "bright", "remove", "transport")


def _max_abs(matrix):
    return float(np.max(np.abs(matrix.data), initial=0))


def _residual(error, name):
    if not np.isfinite(error) or error > TOL:
        raise ArithmeticError(f"{name}: residual {error} exceeds {TOL}")
    return float(error)


@dataclass(frozen=True)
class DeformationSector(SpinSector):
    probes: dict
    sources: dict
    reset_jumps: dict

    @property
    def test_bond(self):
        return self.bonds[0]

    @property
    def bond_monitors(self):
        return self.monitors[: len(self.bonds)]

    @property
    def site_monitors(self):
        return self.monitors[len(self.bonds) :]

    @property
    def kinetic_jumps(self):
        return tuple(j for index, j in enumerate(self.preparation) if index % 4 < 2)

    @property
    def shell_jumps(self):
        return tuple(j for index, j in enumerate(self.preparation) if index % 4 >= 2)

    @cached_property
    def zero_count(self):
        return sum(self.site_monitors).tocsr()

    @cached_property
    def fixed_hashes(self):
        return _fixed_hashes(self)


def _fixed_hashes(sector):
    return dict(
        basis=array_hash(sector.configs),
        target=array_hash(sector.target),
        ordered_jump_names=JUMP_NAMES,
        jumps=[array_hash(j) for j in sector.preparation],
        monitors=[array_hash(q) for q in sector.monitors],
        probes={name: array_hash(w) for name, w in sector.probes.items()},
        preparation_rates=array_hash(np.ones(len(sector.preparation))),
        calibration_jumps={
            name: {destination: array_hash(jump) for destination, jump in jumps.items()}
            for name, jumps in sector.reset_jumps.items()
        },
    )


@dataclass(frozen=True)
class Arm:
    name: str
    hamiltonian: sp.csr_array
    energy: float
    compatible: bool
    metadata: dict


def build_sector(length: int, n: int, boundary: str) -> DeformationSector:
    """Reuse the native, charge-pruned DFS and the original ordered controls.

    TotalValueSector bounds each partial assignment; the DFS only stores
    complete fixed-M configurations. The L=16,n=1 sector has 136 rows.
    """
    if boundary not in ("open", "periodic"):
        raise ValueError("Expected open or periodic boundary")
    base = build_baseline_sector(length, n, boundary)
    expected_bonds = tuple((i, (i + 1) % length) for i in range(length - (boundary == "open")))
    if base.bonds != expected_bonds:
        raise ArithmeticError("Native orientations differ from j -> j+1")
    patterns = tuple(product((-1, 0, 1), repeat=2))
    kets = dict(zip(patterns, np.eye(9), strict=True))
    left, right, zeros = kets[1, -1], kets[-1, 1], kets[0, 0]
    bright, dark = (left + right) / np.sqrt(2), (left - right) / np.sqrt(2)

    def embed(op):
        return embed_local_pattern_operator(
            basis_configs=base.configs,
            variable_indices=base.bonds[0],
            local_patterns=patterns,
            local_operator=op,
        )

    from_zeros = embed(np.outer(dark, zeros))
    probes = {"kinetic": base.gradient, "potential": (from_zeros + from_zeros.T.conj()).tocsr()}
    resets = {
        "kinetic": {"dark": base.preparation[0], "product": embed(np.outer(left, bright))},
        "potential": {"dark": from_zeros, "product": base.preparation[2]},
    }
    source_norm = np.sqrt(2 * n * (length - n) / (length * (length - 1)))
    sources = (
        {name: op @ base.target / source_norm for name, op in probes.items()} if source_norm else {}
    )
    return DeformationSector(**vars(base), probes=probes, sources=sources, reset_jumps=resets)


def arm_names(sector):
    names = ["baseline", "inhom_plus", "inhom_minus"]
    if sector.length >= (4 if sector.boundary == "open" else 6):
        names.extend(("extra_plus", "extra_minus"))
    if 0 < sector.n < sector.length:
        names.append("incompatible")
    return tuple(names)


def _ladder_matrix(configs, couplings, diagonal):
    """Reference in ordered product coordinates. Raising site i contributes t_ij.

    All spin-one ladder products have amplitude 2, canceling the factor 1/2.
    Search in the complete sorted sector. Missing rows fail the comparison.
    """
    length = configs.shape[1]
    radix = 3 ** np.arange(length - 1, -1, -1, dtype=np.int64)
    ids = (configs + 1) @ radix
    if np.any(np.diff(ids) <= 0):
        raise ArithmeticError("Expected a complete lexicographically sorted sector")
    rows, cols, values = [], [], []
    for i, j, t in couplings:
        source = np.flatnonzero((configs[:, i] < 1) & (configs[:, j] > -1))
        dest_ids = ids[source] + radix[i] - radix[j]
        dest = np.searchsorted(ids, dest_ids)
        if np.any(dest == len(ids)) or not np.array_equal(ids[dest], dest_ids):
            raise ArithmeticError("Exchange has a missing sector output")
        rows.extend((dest, source))
        cols.extend((source, dest))
        values.extend((np.full(source.size, t), np.full(source.size, np.conj(t))))
    reference = sp.diags_array(diagonal, format="csr")
    if rows:
        reference = reference + sp.csr_array(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
            shape=reference.shape,
        )
    return reference


def build_arm(sector: DeformationSector, name: str) -> Arm:
    if name not in (*arm_names(sector), "h_off", "d_zero"):
        raise ValueError(f"Arm {name!r} unavailable for {sector.labels}")
    length = sector.length
    base = 0.0 if name == "h_off" else 1.0
    a = {"inhom_minus": -0.25, "inhom_plus": 0.25, "extra_plus": 0.25, "extra_minus": 0.25}.get(
        name, 0.0
    )
    nearest = [(i, j, base + a * ((i + 1) % 3 - 1)) for i, j in sector.bonds]
    extra = []
    if name.startswith("extra_"):
        phase = 0.2j if name == "extra_plus" else -0.2j
        pairs = [
            (j, (j + 2) % length) for j in range(length - (2 if sector.boundary == "open" else 0))
        ]
        if len(set(tuple(sorted(e)) for e in pairs)) != len(pairs):
            raise ArithmeticError("Repeated distance-two exchange")
        extra = [(i, j, phase) for i, j in pairs]
    couplings = nearest + extra
    scalar_d = 0.0 if name in ("h_off", "d_zero") else ANISOTROPY
    ds = scalar_d + (a / 2) * (-1.0) ** np.arange(length)
    field = np.zeros(length)
    if name == "incompatible":
        i, j = sector.test_bond
        field[i], field[j] = 0.1, -0.1
    increments = [(i, j, t - base) for i, j, t in nearest if t != base]
    model = SpinOneXYChainModel(
        length,
        boundary_condition=sector.boundary,
        total_sz=sector.labels["total_sz"],
        j_xy=base,
        d_z_by_site=tuple(ds),
        h_z_by_site=tuple(field),
        extra_xy_couplings=tuple(increments + extra),
    )
    if name == "baseline":
        h = sector.hamiltonian
    elif name == "h_off":
        h = sp.csr_array(sector.hamiltonian.shape, dtype=complex)
    else:
        basis = Basis.from_states(model.layout, sector.configs)
        h = sp.csr_array(model.build(basis=basis, on_missing="raise").hamiltonian)
    expected = _ladder_matrix(
        sector.configs, couplings, sector.configs**2 @ ds + sector.configs @ field
    )
    matrix_error = _residual(_max_abs(h - expected), "full oriented ladder matrix")
    phase_error = max(abs(t.conjugate() * (-1) ** i + t * (-1) ** j) for i, j, t in couplings)
    _residual(phase_error, "bond exchange phases")
    hpsi = h @ sector.target
    energy = float(np.vdot(sector.target, hpsi).real)
    leakage = float(np.linalg.norm(hpsi - energy * sector.target))
    energy_error = _residual(abs(energy - ds.sum()), "tower energy expectation")
    compatible = name != "incompatible"
    if compatible:
        _residual(leakage, "tower eigenstate")
    else:
        # Only the persistent gradient field takes the target off its ray.
        expected_leak = np.linalg.norm(0.2 * sector.probes["kinetic"] @ sector.target)
        _residual(abs(leakage - expected_leak), "field-induced leakage")
        if leakage <= TOL:
            raise ArithmeticError("Expected nonzero incompatible-field leakage")
    actual_charge = sector.configs.sum(axis=1)
    entries = h.tocoo()
    charge_error = _residual(
        np.max(abs(actual_charge[entries.row] - actual_charge[entries.col]), initial=0),
        "Hamiltonian charge",
    )
    metadata = dict(
        arm=name,
        compatible=compatible,
        target_energy=energy,
        expected_energy=float(ds.sum()),
        energy_expectation_error=energy_error,
        target_leakage=leakage,
        eigen_residual=leakage,
        spectrum_label="eigenvalue" if compatible else "expectation",
        hermiticity_error=_residual(_max_abs(h - h.conj().T), "Hamiltonian hermiticity"),
        charge_error=charge_error,
        matrix_validation_error=matrix_error,
        phase_error=float(phase_error),
        oriented_couplings=[
            (int(i), int(j), float(complex(t).real), float(complex(t).imag))
            for i, j, t in couplings
        ],
        coupling_columns=["i", "j", "real_t", "imag_t"],
        d_z_by_site=ds.tolist(),
        field=field.tolist(),
        hamiltonian_hash=array_hash(h),
    )
    return Arm(name, h, energy, compatible, metadata)


def record_sector(out, sector):
    """Check every embedded operator and retain the physical basis and error images."""
    cfg, psi = sector.configs, sector.target
    labels = sector.labels
    prefix = f"fixed_{sector.boundary}_L{sector.length}_n{sector.n}"
    dim = spin_one_xy_fixed_magnetization_dimension(sector.length, labels["total_sz"])
    if dim != len(cfg):
        raise ArithmeticError("Sector dimension differs from the trinomial coefficient")
    target = np.zeros(len(cfg))
    binary = np.all(cfg != 0, axis=1)
    target[binary] = (-1.0) ** ((cfg[binary] == 1) @ np.arange(sector.length)) / np.sqrt(
        comb(sector.length, sector.n)
    )
    charges = cfg.sum(axis=1)
    sector_checks = dict(
        target_formula_error=_residual(
            np.linalg.norm(psi - target), "independent staggered target"
        ),
        normalization_error=_residual(abs(np.vdot(psi, psi) - 1), "target norm"),
        charge_error=_residual(np.max(abs(charges - labels["total_sz"])), "basis charge"),
    )
    out.witness(prefix + "_basis", cfg)
    out.witness(prefix + "_target", psi)

    def row(category, **kw):
        out.row("spin_control_checks", category=category, **labels, **kw)

    row("sector", operator="tower", coefficient_dimension=dim, **sector_checks)
    darkness = {}
    for b, (i, j) in enumerate(sector.bonds):
        for idx, name in enumerate(JUMP_NAMES):
            jump = sector.preparation[4 * b + idx]
            key = f"{name}_{i}_{j}"
            coo = jump.tocoo()
            darkness[key] = _residual(np.linalg.norm(jump @ psi), key)
            row(
                "jump",
                operator=key,
                rate=1.0,
                darkness=darkness[key],
                charge_error=_residual(
                    np.max(abs(charges[coo.row] - charges[coo.col]), initial=0), key
                ),
            )
    for q, name in zip(
        sector.monitors,
        [f"P_b_{i}_{j}" for i, j in sector.bonds] + [f"P0_{j}" for j in range(sector.length)],
        strict=True,
    ):
        darkness[name] = _residual(np.linalg.norm(q @ psi), name)
        row(
            "monitor",
            operator=name,
            darkness=darkness[name],
            hermiticity_error=_residual(_max_abs(q - q.conj().T), name),
            projector_error=_residual(_max_abs(q @ q - q), name),
        )
    identity = sp.eye_array(dim, format="csr")
    matched = sum(sector.site_monitors[i] for i, _ in sector.bonds)
    total = sum(j.conj().T @ j for j in sector.preparation)
    left_effect_error = _residual(
        _max_abs(sum(j.conj().T @ j for j in sector.shell_jumps) - matched), "left endpoints"
    )
    row(
        "schedule",
        operator="shell count",
        sites=[i for i, _ in sector.bonds],
        matched_effect_error=left_effect_error,
        all_site_difference=_max_abs(sector.zero_count - matched),
    )
    row(
        "schedule",
        operator="full preparation count",
        matched_effect_error=_residual(
            _max_abs(total - matched - 2 * sum(sector.bond_monitors)), "full counting effect"
        ),
    )
    for b, (i, j) in enumerate(sector.bonds):
        r, t = sector.preparation[4 * b + 2 : 4 * b + 4]
        zero_i, zero_j = sector.site_monitors[i], sector.site_monitors[j]
        y = sp.diags_array(cfg[:, i] ** 2 - 1.0, format="csr")
        differences = dict(
            y_equals_minus_p0=y + zero_i,
            y_square=y @ y - zero_i,
            r_source=r + r @ y,
            t_source=t + t @ y,
            r_effect=r.conj().T @ r - zero_i @ zero_j,
            t_effect=t.conj().T @ t - zero_i @ (identity - zero_j),
        )
        row(
            "shifted_potential",
            operator=f"R,T_{i}_{j}",
            **{k: _residual(_max_abs(v), k) for k, v in differences.items()},
        )
    source_checks = {}
    i, j = sector.test_bond
    incidence = np.zeros(sector.length)
    incidence[i], incidence[j] = 1.0, -1.0
    p = sector.n * (sector.length - sector.n) / (sector.length * (sector.length - 1))
    for name, probe in sector.probes.items():
        coo = probe.tocoo()
        image = probe @ psi
        stats = dict(
            source_norm_squared=float(np.vdot(image, image).real),
            expected_norm_squared=2 * p,
            hermiticity_error=_residual(_max_abs(probe - probe.conj().T), name),
            charge_error=_residual(
                np.max(abs(charges[coo.row] - charges[coo.col]), initial=0), name
            ),
            overlap_abs=_residual(abs(np.vdot(psi, image)), name),
        )
        _residual(abs(stats["source_norm_squared"] - 2 * p), name)
        if p:
            source = sector.sources[name]
            _residual(abs(np.vdot(source, source) - 1), name)
            sites = np.array([np.linalg.norm(q @ source) ** 2 for q in sector.site_monitors])
            bright = np.array([np.linalg.norm(q @ source) ** 2 for q in sector.bond_monitors])
            expected_sites = np.zeros(sector.length)
            expected_bright = np.zeros(len(sector.bonds))
            if name == "potential":
                expected_sites[[i, j]] = 1
            else:
                expected_bright = np.array(
                    [(incidence[u] - incidence[v]) ** 2 / 4 for u, v in sector.bonds]
                )
            _residual(np.linalg.norm(sites - expected_sites), name + " site activity")
            _residual(np.linalg.norm(bright - expected_bright), name + " bright activity")
            stats.update(
                site_activity=sites.tolist(),
                bright_activity=bright.tolist(),
                normalization_error=float(abs(np.vdot(source, source) - 1)),
            )
            out.witness(prefix + f"_{name}_source", source)
        stats["source_status"] = "normalized" if p else "zero_source"
        row("probe", operator=name, **stats)
        source_checks[name] = stats
    return dict(
        **labels,
        coefficient_dimension=dim,
        **sector_checks,
        preparation_rate_per_jump=1.0,
        ordered_bonds=sector.bonds,
        test_bond=sector.test_bond,
        target_dimension=1,
        witness_prefix=prefix,
        basis_order="lexicographically sorted spin strings (-1,0,+1), site zero on left",
        fixed_hashes=sector.fixed_hashes,
        operator_darkness=darkness,
        source_checks=source_checks,
    )


def record_arm(out, sector, arm):
    """Hash the live controls and check their equality against the sector baseline."""
    hashes = _fixed_hashes(sector)
    if hashes != sector.fixed_hashes:
        raise ArithmeticError(f"Controls changed in {arm.name} for {sector.labels}")
    out.row(
        "spin_control_checks",
        category="hamiltonian",
        **sector.labels,
        arm=arm.name,
        matched_fixed_hashes=True,
        **{
            key: arm.metadata[key]
            for key in (
                "compatible",
                "hermiticity_error",
                "charge_error",
                "target_energy",
                "target_leakage",
                "matrix_validation_error",
                "phase_error",
            )
        },
    )
    return dict(**sector.labels, **arm.metadata, fixed_hashes=hashes)
