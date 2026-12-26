"""One mass per job; scan arbitrary lifetime/production laws without event files.

Run `python -m eventcalc.scan_sensitivity --help` and see SENSITIVITY.md for the card format.
"""

import argparse
from dataclasses import asdict, replace
import hashlib
import importlib
import json
from pathlib import Path
import time
import numpy as np
from eventcalc.decay_runtime import DEFAULT_INVISIBLE_PDGS
from eventcalc.sensitivity import (
    DecayBatch,
    Geometry,
    Selection,
    ship_selections,
    scan_replicas,
    threshold_intervals,
)


def resolve_experiment(card):
    """Keep legacy SHiP defaults, but never silently discard user cuts."""
    from eventcalc.experiments.ship import ShipResponse

    spec = card.get("experiment", {"name": "ship"})
    if not isinstance(spec, dict) or not isinstance(spec.get("name"), str):
        raise ValueError("experiment must be an object with a name")
    name = spec["name"].lower()
    legacy = {"geometry", "selections"}
    if name == "ship":
        if set(spec) - legacy - {"name"} or (legacy & spec.keys() & card.keys()):
            raise ValueError("Specify SHiP geometry and selections once, nested or top-level")
        settings = {**card, **spec}
        geometry = Geometry(**settings["geometry"]) if "geometry" in settings else Geometry.ship()
        selected = settings.get("selections")
        return ShipResponse(
            geometry,
            tuple(Selection(**x) for x in selected) if selected is not None else ship_selections(),
        )
    if legacy & card.keys() or set(spec) - {"name", "config"}:
        raise ValueError("Use experiment.config for non-SHiP cuts")
    config = spec.get("config", {})
    if name == "na62":
        from eventcalc.experiments.na62 import NA62Response, NA62Config

        return NA62Response(NA62Config(**config))
    if name == "bebc":
        from eventcalc.experiments.bebc import BEBCResponse, BEBCConfig

        return BEBCResponse(BEBCConfig(**config))
    if name == "charm":
        from eventcalc.experiments.charm import CHARMResponse, CHARMConfig

        return CHARMResponse(CHARMConfig(**config))
    raise ValueError("experiment.name must be ship, na62, bebc or charm")


def run(card, *, base=Path(".")):
    parameters = np.asarray(card["parameters"], float)
    ctaus = np.asarray(card["ctau_m"], float)
    scales = np.asarray(card["production_scales"], float)
    if (
        parameters.shape != ctaus.shape
        or parameters.ndim != 1
        or len(parameters) < 2
        or np.any(~np.isfinite(parameters))
        or np.any(parameters <= 0)
        or np.any(np.diff(parameters) <= 0)
    ):
        raise ValueError("parameters must be a strictly increasing positive grid matching ctau_m")
    experiment_card = card.get("experiment", {"name": "ship"})
    experiment = resolve_experiment(card)
    experiment_name = experiment_card["name"].lower()
    geometry, selections = experiment.geometry, experiment.selections
    input_hashes = {}
    source_records = []
    replica_seeds = []
    offset = None
    source = card["source"]
    if source["kind"] in ("external_spectrum", "external_parents"):
        from eventcalc.production.external import ExternalProduction
        from eventcalc.decay_runtime import RuntimeDecayAdapter
        from funcs.simulation_config import config_from_mapping, load_card

        paths = source.get("replicas")
        count = card.get("replicas", 2)
        if not isinstance(count, int) or isinstance(count, bool) or count < 2:
            raise ValueError("At least two independent replicas required")
        if paths is None:
            if source["kind"] == "external_parents":
                raise ValueError(
                    "Sampled parents need one independently sampled manifest per replica"
                )
            paths = [source["manifest"]] * count
        if not isinstance(paths, (list, tuple)) or len(paths) != count:
            raise ValueError("Provide one manifest per replica")
        expected = "spectrum" if source["kind"] == "external_spectrum" else "parents"
        seen_samples = set()
        decay_path = (base / source["decay_card"]).resolve()
        input_hashes[str(decay_path)] = hashlib.sha256(decay_path.read_bytes()).hexdigest()
        config = config_from_mapping(
            load_card(decay_path),
            project_root=Path(__file__).resolve().parents[1],
            check_files=False,
        )

        def factory(i):
            # Load one replica at a time. Duplicate archives can differ in compression.
            sample = ExternalProduction(base / paths[i], mass=float(card["mass_GeV"]))
            if sample.metadata["kind"] != expected:
                raise ValueError("External manifest kind does not match scan source kind")
            if (
                source_records
                and sample.metadata["coordinate_frame"] != source_records[0]["coordinate_frame"]
            ):
                raise ValueError("Replicas must share one coordinate frame")
            if expected == "parents":
                if sample.sample_hash in seen_samples:
                    raise ValueError(
                        "Parent replicas must contain distinct independently sampled arrays"
                    )
                seen_samples.add(sample.sample_hash)
            input_hashes.update(sample.hashes)
            source_records.append(sample.metadata)
            seed = int(source.get("seed", 1)) + i
            replica_seeds.append(seed)
            adapter = RuntimeDecayAdapter(
                config,
                mass=float(source.get("decay_mass_GeV", card["mass_GeV"])),
                seed=seed,
                invisible_pdgs=source.get("invisible_pdgs", DEFAULT_INVISIBLE_PDGS),
            )
            input_hashes.update(adapter.input_hashes)
            return adapter.batches(
                sample.batches(
                    events=source.get("events", 131072),
                    seed=seed,
                    chunk_size=source.get("chunk_size", 4096),
                )
            )
    elif source["kind"] == "provider":
        # A provider is ordinary user-supplied Python, just like a simulation
        # script. It must return independently normalized DecayBatch streams.
        module, name = source["callable"].split(":")
        provider = getattr(importlib.import_module(module), name)
        factory = lambda i: provider(replica=i, **source.get("kwargs", {}))
    elif source["kind"] == "runtime":
        if not Path(__file__).with_name("runtime_generator.py").exists():
            raise ValueError(
                "This historical EventCalc copy has no RuntimeModelScan; use the provider/npz source or model_sensitivity.py."
            )
        from funcs.simulation_config import config_from_mapping, load_card
        from eventcalc.runtime_generator import RuntimeModelScan
        from eventcalc.sensitivity_runtime import runtime_batches

        path = (base / source["card"]).resolve()
        input_hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        config = config_from_mapping(
            load_card(path), project_root=Path(__file__).resolve().parents[1]
        )
        scan = RuntimeModelScan(config)
        # Bundled production uses target-relative coordinates. Only runtime
        # sources need conversion to NA62's absolute beamline frame.
        if experiment_name == "na62":
            from eventcalc.experiments.na62 import ORIGIN

            offset = ORIGIN

        def factory(i):
            seed = int(source.get("seed", 1)) + i
            replica_seeds.append(seed)
            for batch in runtime_batches(
                scan,
                float(card["mass_GeV"]),
                events=int(source.get("events", 131072)),
                seed=seed,
                chunk_size=int(source.get("chunk_size", 4096)),
                invisible_pdgs=source.get("invisible_pdgs", DEFAULT_INVISIBLE_PDGS),
                yield_per_incident=source.get("yield_per_incident"),
            ):
                if offset is not None:
                    origins = (
                        np.broadcast_to(offset, (len(batch.weights), 3))
                        if batch.origins is None
                        else batch.origins + offset
                    )
                    batch = replace(batch, origins=origins)
                yield batch

    elif source["kind"] == "npz":
        files = [(base / f).resolve() for f in source["replicas"]]
        if len(files) != int(card.get("replicas", 2)) or len(set(files)) != len(files):
            raise ValueError("Provide one distinct, independently sampled NPZ file per replica")
        input_hashes.update({str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})

        def factory(i):
            with np.load(files[i], allow_pickle=False) as archive:
                # Decompress each array once, not once per processing chunk.
                z = {k: archive[k] for k in archive.files}
                n = len(z["mother"])
                chunk = int(source.get("chunk_size", 4096))
                if chunk <= 0:
                    raise ValueError("chunk_size must be positive")
                for start in range(0, n, chunk):
                    sl = slice(start, start + chunk)
                    yield DecayBatch(
                        z["mother"][sl],
                        z["daughters"][sl],
                        z["visible"][sl],
                        z["weights"][sl],
                        float(z["mass"]),
                        z["origins"][sl] if "origins" in z else None,
                        str(z["frame"]) if "frame" in z else "lab",
                        charges=z["charges"][sl] if "charges" in z else None,
                        pdg_ids=z["pdg_ids"][sl] if "pdg_ids" in z else None,
                    )
    else:
        raise ValueError(
            "Unknown source.kind; use runtime, provider, npz, external_spectrum or external_parents"
        )
    start = time.perf_counter()
    events, error = scan_replicas(
        factory,
        ctaus,
        replicas=card.get("replicas", 2),
        experiment=experiment,
        exposure=float(card["exposure"]),
        production_scales=scales,
        response_nodes=card.get("response_nodes", 8192),
    )
    threshold = float(card.get("event_threshold", 2.3))
    intervals = {
        s.name: threshold_intervals(parameters, events[:, j], threshold)
        for j, s in enumerate(selections)
    }
    metadata = dict(
        schema_version=3,
        response_nodes=card.get("response_nodes", 8192),
        card=card,
        seconds=time.perf_counter() - start,
        experiment=experiment_card,
        external_sources=source_records,
        input_sha256=input_hashes,
        geometry=asdict(geometry) if geometry is not None else None,
        selections=[asdict(s) for s in selections],
        threshold_intervals=intervals,
        reconstruction_efficiency=getattr(getattr(experiment, "config", None), "efficiency", 1.0),
        error_scope="Standard error across independent integration replicas; excludes model and finite source-pool uncertainties.",
        units={"mass": "GeV", "ctau": "m", "energy": "GeV", "events": "expected count"},
        code_sha256={
            p: hashlib.sha256(Path(__file__).with_name(p).read_bytes()).hexdigest()
            for p in ("sensitivity.py", "sensitivity_runtime.py", "scan_sensitivity.py")
        },
    )
    metadata["replica_seeds"] = replica_seeds
    if source["kind"] in ("runtime", "external_spectrum", "external_parents"):
        metadata["invisible_pdgs"] = list(source.get("invisible_pdgs", DEFAULT_INVISIBLE_PDGS))
    if source["kind"] == "runtime" and offset is not None:
        metadata["runtime_origin_offset_m"] = offset.tolist()
    if experiment_name == "na62":
        metadata["resolved_experiment_config"] = asdict(experiment.config)
        metadata["response_scope"] = (
            "Frozen truth-level lepton response and ideal-response hadronic projection; not full detector validation or an observed exclusion."
        )
    if experiment_name in ("bebc", "charm"):
        metadata["resolved_experiment_config"] = asdict(experiment.config)
        metadata["response_scope"] = (
            "Phenomenological two-track lepton acceptance with explicit geometry and efficiency assumptions; not a full historical detector response or observed-limit construction."
        )
    package = Path(__file__).resolve().parent
    metadata["code_sha256"].update(
        {
            str(p.relative_to(package.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                *package.joinpath("experiments").rglob("*.py"),
                *package.joinpath("experiments/data").glob("*.json"),
                package / "production/external.py",
                package / "decay_runtime.py",
                package / "runtime_generator.py",
                package / "transport.py",
                *(
                    package.parent / "funcs" / p
                    for p in ("decay_tables.py", "initLLP.py", "HNLmerging.py", "inelastic_llp.py")
                ),
                package.parent / "simulate.py",
            ]
            if p.is_file()
        }
    )
    return dict(
        parameters=parameters,
        ctau_m=ctaus,
        production_scales=scales,
        events=events,
        integration_error_events=error,
    ), metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("card", type=Path)
    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="New directory for compact grids and metadata; never overwritten",
    )
    args = parser.parse_args()
    card = json.loads(args.card.read_text())
    if args.output.exists():
        parser.error("output directory already exists")
    arrays, metadata = run(card, base=args.card.parent)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "events.npz", **arrays)
    metadata["events_sha256"] = hashlib.sha256(
        (args.output / "events.npz").read_bytes()
    ).hexdigest()
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "seconds": metadata["seconds"],
                "max_events": float(arrays["events"].max()),
            }
        )
    )


if __name__ == "__main__":
    main()
