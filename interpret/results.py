"""Pure result serialization. Never derive entropy or Vergence here."""

from dataclasses import asdict
import csv
import json
import math
from pathlib import Path

from .contracts import SCHEMA_VERSION, AggregateResult, PerSampleResult, is_statistic


def to_records(result: PerSampleResult | AggregateResult) -> list[dict]:
    if not isinstance(result, (PerSampleResult, AggregateResult)):
        raise TypeError("Only per-sample and aggregate results may be serialized")
    header = {
        "site": asdict(result.site), "provenance": asdict(result.provenance),
        "reduction": asdict(result.reduction),
    }
    header["provenance"]["renyi_orders"] = [
        "inf" if math.isinf(order) else order for order in result.provenance.renyi_orders
    ]
    rows = []
    if isinstance(result, AggregateResult):
        rows.append({**header, "grain": "aggregate", "n_samples": result.n_samples,
                     "sample_ids": list(result.sample_ids), "metrics": dict(result.metrics),
                     "diagnostics": dict(result.diagnostics)})
    else:
        for index, sample_id in enumerate(result.sample_ids):
            rows.append({**header, "grain": "per_sample", "sample_id": sample_id,
                         "metrics": {key: float(value[index].item()) for key, value in result.metrics.items()},
                         "diagnostics": {key: float(value[index].item()) for key, value in result.diagnostics.items()}})
    for row in rows:
        if any(not math.isfinite(value) for family in ("metrics", "diagnostics") for value in row[family].values()):
            raise ValueError("Cannot serialize non-finite measurements")
    return rows


def write_json(result: PerSampleResult | AggregateResult, path: str | Path) -> None:
    encoded = json.dumps(to_records(result), allow_nan=False, sort_keys=True, indent=2)
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def write_strategy_manifest(selections, path: str | Path) -> None:
    """Record resolved choices once; never replace a different existing record."""
    payload = {name: asdict(selection) for name, selection in selections.items()}
    target = Path(path)
    if target.exists():
        if json.loads(target.read_text(encoding="utf-8")) != payload:
            raise ValueError("Resolved accumulation strategies changed in an existing output directory")
        return
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True, indent=2)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def write_measurement_results(samples, aggregate, path, *, metadata=None):
    if not isinstance(samples, PerSampleResult) or not isinstance(aggregate, AggregateResult):
        raise TypeError("Measurement delivery requires sample and aggregate results")
    if (samples.sample_ids != aggregate.sample_ids or samples.site != aggregate.site
            or samples.provenance != aggregate.provenance or samples.reduction != aggregate.reduction):
        raise ValueError("Measurement stages are not aligned")
    if set(samples.metrics) != set(aggregate.metrics) or set(samples.diagnostics) != set(aggregate.diagnostics):
        raise ValueError("Measurement stages have different fields")
    payload = {"schema_version": samples.provenance.schema_version,
               "measurement": dict(metadata or {}),
               "per_sample": to_records(samples), "aggregate": to_records(aggregate)}
    encoded = json.dumps(payload, allow_nan=False, sort_keys=True, indent=2)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("x", encoding="utf-8") as stream:
        stream.write(encoded + "\n")
    return target


def read_measurement_samples(path):
    """Versioned active-schema reader, not a historical-field alias decoder."""
    import torch
    from .contracts import SCHEMA_VERSION, SiteIdentity, Provenance, ReductionPolicy
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported measurement schema")
    rows = payload["per_sample"]
    if not rows or any(row["grain"] != "per_sample" for row in rows):
        raise ValueError("Measurement has no sample records")
    first = rows[0]
    if first["provenance"].get("schema_version") != payload["schema_version"]:
        raise ValueError("Measurement header and provenance schemas disagree")
    for row in rows:
        if any(row[key] != first[key] for key in ("site", "provenance", "reduction")):
            raise ValueError("Measurement sample identities disagree")
        if any(set(row[key]) != set(first[key]) for key in ("metrics", "diagnostics")):
            raise ValueError("Measurement sample fields disagree")
    p = dict(first["provenance"])
    p["renyi_orders"] = tuple(float(x) for x in p["renyi_orders"])
    r = dict(first["reduction"])
    r["constituent_sites"] = tuple(r["constituent_sites"])
    samples = PerSampleResult(
        SiteIdentity(**first["site"]), Provenance(**p), ReductionPolicy(**r),
        tuple(row["sample_id"] for row in rows),
        {key: torch.tensor([row["metrics"][key] for row in rows], dtype=torch.float64) for key in first["metrics"]},
        {key: torch.tensor([row["diagnostics"][key] for row in rows], dtype=torch.float64) for key in first["diagnostics"]},
    )
    aggregates = payload["aggregate"]
    if len(aggregates) != 1 or aggregates[0]["grain"] != "aggregate":
        raise ValueError("Measurement requires one aggregate record")
    aggregate = aggregates[0]
    if (aggregate["sample_ids"] != list(samples.sample_ids)
            or aggregate["n_samples"] != len(samples.sample_ids)
            or any(aggregate[key] != first[key] for key in ("site", "provenance", "reduction"))
            or any(set(aggregate[key]) != set(first[key]) for key in ("metrics", "diagnostics"))):
        raise ValueError("Measurement aggregate and sample stages disagree")
    if any(not math.isfinite(value) for family in ("metrics", "diagnostics")
           for value in aggregate[family].values()):
        raise ValueError("Non-finite aggregate measurement")
    return samples, payload["measurement"]


def append_aggregate_csv(rows, path):
    """Append active-schema dense records under a single-writer contract."""
    if not rows:
        return
    identity = ("step", "sample_size", "module", "layer", "token_scope")
    protocol = ("schema_version", "provenance_json", "reduction_json")
    required = {*identity, *protocol, "sample_prefix_hash"}
    # Transition audits exist only for dynamic sites and the unpartitioned scope.
    # Missing audit columns stay empty; they are not numerical zero observations.
    fields = list(dict.fromkeys(key for row in rows for key in row))
    if any(not required.issubset(row) for row in rows):
        raise ValueError("Missing dense record identity or protocol")
    encoded = []
    for row in rows:
        if row["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Dense record schema mismatch")
        for value in row.values():
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Non-finite dense measurement")
        encoded.append({key: str(row[key]) if key in row else "" for key in fields})
    target = Path(path)
    existing = []
    if target.exists():
        with target.open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != fields:
                raise ValueError("Dense record schema changed")
            existing = list(reader)
    seen, contracts = set(), {}
    for row in [*existing, *encoded]:
        if row["schema_version"] != SCHEMA_VERSION:
            raise ValueError("Dense record schema mismatch")
        try:
            provenance = json.loads(row["provenance_json"])
            reduction = json.loads(row["reduction_json"])
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid dense measurement protocol JSON") from error
        if (not isinstance(provenance, dict) or provenance.get("schema_version") != SCHEMA_VERSION
                or not isinstance(reduction, dict)
                or reduction.get("mode") not in {"post_l1", "post_signed_abs", "uniform"}):
            raise ValueError("Invalid dense measurement protocol")
        for name, value in row.items():
            if is_statistic(name) or name in {"signed_attribution_mass", "output_importance"}:
                try:
                    finite = math.isfinite(float(value))
                except (TypeError, ValueError):
                    finite = False
                if not finite:
                    raise ValueError("Non-finite dense measurement")
        key = tuple(row[name] for name in identity)
        if key in seen:
            raise ValueError(f"Duplicate dense measurement: {key}")
        seen.add(key)
        site = tuple(row[name] for name in ("sample_size", "module", "layer", "token_scope"))
        signature = tuple(row[name] for name in (*protocol, "sample_prefix_hash"))
        if site in contracts and contracts[site] != signature:
            raise ValueError("Dense measurement protocol or sample prefix changed")
        contracts[site] = signature
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a" if target.exists() else "x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if not existing:
            writer.writeheader()
        writer.writerows(rows)
