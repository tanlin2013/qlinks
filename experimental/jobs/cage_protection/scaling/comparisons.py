"""Matched changes at fixed physical times, including interval-only runs."""

from __future__ import annotations

from collections import defaultdict


def _difference(on, off, field):
    """The free reference is deterministic, including for sampled pump-on runs."""
    key = field.split("_")[0]
    left, right = f"{key}_lower", f"{key}_upper"
    if on.get(field) is not None:
        return {f"{key}_gain": on[field] - off[field]}
    ref_lo = off[left] if off.get(field) is None else off[field]
    ref_hi = off[right] if off.get(field) is None else off[field]
    return {f"{key}_gain_lower": on[left] - ref_hi, f"{key}_gain_upper": on[right] - ref_lo}


def record_effects(out, case):
    """Pair controls by physical input and time, keeping density benchmarks separate."""
    pairs = defaultdict(dict)
    for row in out.rows.get("size_curves", ()):
        # Small dimer runs emit a second copy of each trace for the sparse enclosure.
        key = (row["experiment"], row["probe"], row["time"], row["method"] == "first_click_bound")
        protocol = row["protocol"]
        if protocol in pairs[key]:
            raise ValueError(f"Duplicate {case.key} {key} {protocol}")
        pairs[key][protocol] = row

    for (experiment, probe, time, _), group in pairs.items():
        if experiment == "preparation":
            reference, main = "off", "full"
        elif experiment == "monitoring":
            reference, main = "monitor_off", "monitor_on"
        else:
            reference, main = "pump_off", "pump_on"
        if reference not in group or main not in group:
            raise ValueError(f"Unmatched control at {case.key} {experiment} {probe} {time}")
        endpoint = 20 if case.sequence.startswith("spin") and experiment != "monitoring" else 1
        if time != endpoint:
            continue
        off = group.pop(reference)
        for arm, on in group.items():
            delta = _difference(on, off, "target_population")
            if experiment == "logical":
                for field in ("code_probability", "bell_overlap"):
                    delta.update(_difference(on, off, field))
            if experiment == "monitoring":
                if on["epsilon"] != off["epsilon"]:
                    raise ValueError("Different drive strengths in a matched pair")
                free = off.get("loss")
                if free is None:
                    if abs(off["loss_upper"] - off["loss_lower"]) > 1e-10:
                        raise ArithmeticError("A unitary control has a nonzero interval width")
                    free = off["loss_upper"]
                delta["unmonitored_loss"] = free
                if free > 1e-12:
                    if on.get("loss") is not None:
                        delta["loss_ratio"] = on["loss"] / free
                    else:
                        delta["loss_ratio_lower"] = on["loss_lower"] / free
                        delta["loss_ratio_upper"] = on["loss_upper"] / free
            out.row(
                "size_effects",
                **case.fields,
                experiment=experiment,
                probe=probe,
                time=time,
                protocol=arm,
                reference=reference,
                method=on["method"],
                reference_method=off["method"],
                ci95_half_width=on.get("ci95_half_width"),
                **delta,
            )
