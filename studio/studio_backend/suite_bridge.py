"""The one place the Studio backend imports ai_cae4all.

Every launcher-derived fact (registry, specs, preflight, diagnostics,
interpreter settings) flows through this module so the rest of the backend
never needs to know ai_cae4all's import path or handle its absence twice.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from studio_backend.paths import CONFIG_RUNTIME, RUNTIME_ROOT, SKIP_DIRS, SUITE_ROOT, relative, safe_repo_path, walk_files
from studio_backend.system_info import PORTABLE_INFERENCE_MODELS

GEOMETRY_EXPLORER_RUNTIME = RUNTIME_ROOT / "geometry_explorer"

if str(SUITE_ROOT) not in sys.path:
    sys.path.insert(0, str(SUITE_ROOT))

try:
    from ai_cae4all.config_parser import parse_config
    from ai_cae4all.diagnostics import Severity
    from ai_cae4all.path_checks import resolve_native_path
    from ai_cae4all.preflight import PreflightOptions, run_preflight
    from ai_cae4all.registry import MethodRegistry
    from ai_cae4all.settings import LocalSettings
except Exception as import_error:  # pragma: no cover - exposed through /api/health
    SUITE_IMPORT_ERROR: Exception | None = import_error
    parse_config = None  # type: ignore[assignment]
    Severity = None  # type: ignore[assignment]
    resolve_native_path = None  # type: ignore[assignment]
    PreflightOptions = None  # type: ignore[assignment]
    run_preflight = None  # type: ignore[assignment]
    MethodRegistry = None  # type: ignore[assignment]
    LocalSettings = None  # type: ignore[assignment]
else:
    SUITE_IMPORT_ERROR = None

__all__ = [
    "parse_config",
    "Severity",
    "resolve_native_path",
    "PreflightOptions",
    "run_preflight",
    "MethodRegistry",
    "LocalSettings",
    "SUITE_IMPORT_ERROR",
    "config_catalog",
    "documentation_catalog",
    "file_catalog",
    "benchmark_roster",
    "checkpoint_metadata",
    "STANDALONE_INFERENCE_MODELS",
    "PORTABLE_INFERENCE_MODELS",
]


def config_catalog(model_filter: str = "") -> dict[str, Any]:
    roots = (SUITE_ROOT / "configs",)
    result = walk_files(roots, {".txt"}, "config")
    items: list[dict[str, Any]] = []
    for record in result["items"]:
        path = safe_repo_path(record["path"], roots)
        try:
            parsed = parse_config(path) if SUITE_IMPORT_ERROR is None else None
            model = str(parsed.values.get("model", "")) if parsed else ""
            mode = str(parsed.values.get("mode", "")) if parsed else ""
        except Exception:
            model, mode = "", ""
        if model_filter and model.lower() != model_filter.lower():
            continue
        items.append({**record, "model": model, "mode": mode})
    return {**result, "items": items}


def documentation_catalog() -> dict[str, Any]:
    result = walk_files((SUITE_ROOT,), {".md"}, "document")
    items = [
        item
        for item in result["items"]
        if not any(part in SKIP_DIRS for part in Path(item["path"]).parts)
    ]
    return {**result, "items": items}


def file_catalog(kind: str) -> dict[str, Any]:
    if kind == "geometry":
        return walk_files(
            (RUNTIME_ROOT, SUITE_ROOT / "dataset", SUITE_ROOT / "output", SUITE_ROOT / "outputs"),
            {".stl", ".step", ".stp", ".iges", ".igs", ".brep", ".obj", ".ply", ".off", ".msh", ".vtk", ".vtu", ".vtp"},
            kind,
        )
    if kind == "dataset":
        return walk_files(
            (RUNTIME_ROOT, SUITE_ROOT / "dataset"),
            {".h5", ".hdf5", ".csv", ".json", ".stl", ".step", ".stp", ".iges", ".igs", ".brep", ".obj", ".ply", ".off", ".vtk", ".vtu", ".vtp", ".msh"},
            kind,
        )
    if kind == "checkpoint":
        return walk_files(
            (RUNTIME_ROOT, SUITE_ROOT / "output", SUITE_ROOT / "outputs"),
            {".pth", ".pt", ".ckpt"},
            kind,
        )
    if kind == "csv":
        # The CSV pickers (Optimization, Compare) used to filter the capped
        # artifact listing client-side, so a candidate table older than the
        # newest FILE_LIMIT PNGs/STLs/logs vanished from the select.
        return walk_files(
            (RUNTIME_ROOT, SUITE_ROOT / "output", SUITE_ROOT / "outputs"),
            {".csv"},
            kind,
            exclude=(CONFIG_RUNTIME, GEOMETRY_EXPLORER_RUNTIME),
        )
    return walk_files(
        (RUNTIME_ROOT, SUITE_ROOT / "output", SUITE_ROOT / "outputs"),
        {".h5", ".hdf5", ".csv", ".json", ".html", ".png", ".jpg", ".jpeg", ".stl", ".ply", ".obj", ".off", ".vtk", ".vtu", ".vtp", ".msh", ".pth", ".pt", ".txt", ".log", ".md"},
        "artifact",
        # Every config save and every preflight writes a .txt here, so this one
        # directory outnumbers all real artifacts by an order of magnitude and,
        # being always the newest, would sit at the top of every picker. It is
        # Studio scratch, not a user artifact.
        # The Geometry Explorer writes a job directory per slider frame; those
        # drafts are superseded scratch, not artifacts.
        exclude=(CONFIG_RUNTIME, GEOMETRY_EXPLORER_RUNTIME),
    )


def benchmark_roster() -> dict[str, Any]:
    """The checked-in benchmark campaign, read from its manifest.

    The campaign is `configs/campaigns/dataset_matrix/`: its manifest.json
    lists every (example, method) pair with a train and an infer config that
    live under each method's own `configs/<Method>/...` tree. Filtering the
    config catalog by path cannot recover that set, and the previous source
    (`configs/campaigns/benchmarks_all/roster.tsv`) was deleted, which left the
    Benchmarks workspace reporting "0 roster entries" for a 78-pair campaign.

    Returns manifest order, one row per config (train, then infer), flagging
    configs that are missing rather than dropping them -- a manifest pointing at
    a deleted config is exactly what someone needs to see.
    """
    manifest = SUITE_ROOT / "configs" / "campaigns" / "dataset_matrix" / "manifest.json"
    if not manifest.is_file():
        return {"items": [], "roster": None}
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"items": [], "roster": relative(manifest)}
    rows: list[dict[str, Any]] = []
    for pair in data.get("pairs", []) if isinstance(data, dict) else []:
        if not isinstance(pair, dict):
            continue
        example = str(pair.get("example", "")).strip()
        method = str(pair.get("method", "")).strip()
        for role in ("train", "infer"):
            config = str(pair.get(role) or "").strip()
            if not config:
                continue
            path = SUITE_ROOT / config
            # The manifest's `method` is an arm name (himgn, lsh_vae,
            # transolver3), not a registry ID; the Load action needs the
            # config's own `model` line.
            model, mode = "", ""
            if path.is_file() and SUITE_IMPORT_ERROR is None:
                try:
                    parsed = parse_config(path)
                    model = str(parsed.values.get("model", ""))
                    mode = str(parsed.values.get("mode", ""))
                except Exception:
                    pass
            rows.append(
                {
                    "label": f"{example}/{method} · {role}",
                    "path": config,
                    "ex_slot": example,
                    "category": str(pair.get("category", "")).strip(),
                    "method": method,
                    "model": model,
                    "mode": mode,
                    "role": role,
                    "exists": path.is_file(),
                    "size": path.stat().st_size if path.is_file() else 0,
                }
            )
    return {"items": rows, "roster": relative(manifest)}


# The checkpoint families the Studio can build a standalone inference config for.
# SimulGen-VAE and SDFFlow are excluded on purpose: their non-training modes need
# a dozen architecture keys (latent_dim_end, lc_filter, num_filter_enc, ...) that
# their checkpoints do not carry, so those still require the model block.
STANDALONE_INFERENCE_MODELS = (
    "meshgraphnets",
    "meshgraphnets-v",
    "transolver",
    "ab_upt",
    "fno",
    "deeponet",
    "point_deeponet",
    "mlp",
)

CHECKPOINT_PROBE_TIMEOUT = 120

# Repository directory name -> model id, for checkpoints whose own metadata does
# not name the family. Every method writes under its own repo or under
# output/<model>/, so the path is a reliable second source.
_REPOSITORY_MODEL_HINTS = {
    "meshgraphnets": "meshgraphnets",
    "meshgraphnets - variational": "meshgraphnets-v",
    "meshgraphnets-v": "meshgraphnets-v",
    "hi_meshgraphnets": "meshgraphnets",
    "geometry_generation": "sdfflow",
    "simulgenvae": "simulgenvae",
    "transolver": "transolver",
    "ab_upt": "ab_upt",
    "mlp": "mlp",
    "fno": "fno",
    "deeponet": "deeponet",
    "point_deeponet": "point_deeponet",
    "sar": "sar",
    "ldgn": "ldgn",
}


def _model_from_path(path: Path) -> str:
    """Guess the model family from where the checkpoint sits."""
    parts = [part.lower() for part in path.parts]
    for part in reversed(parts):
        hint = _REPOSITORY_MODEL_HINTS.get(part)
        if hint:
            return hint
    return ""


def _model_from_architecture(model_config: dict[str, Any]) -> str:
    """Guess the model family from architecture keys only that family writes."""
    keys = set(model_config)
    # A checkpoint of the retired flow-prior route carries the whole HI-MGN
    # backbone plus these flow keys. No live route can load it (MeshGraphNets-V
    # `latent_type local` is a different architecture), so it is left
    # unidentified rather than silently classified as deterministic MGN below.
    if {"flow_time_freqs", "flow_t_sampling", "flow_solver"} & keys:
        return ""
    if {"slice_num", "attention_kernel"} & keys:
        return "transolver"
    if {"anchor_nodes", "geometry_supernodes"} & keys:
        return "ab_upt"
    if {"fno_modes", "fno_hidden_channels"} & keys:
        return "fno"
    if {"point_sensor_count", "point_feature_dim"} & keys:
        return "point_deeponet"
    if {"deeponet_basis_dim", "deeponet_sensor_resolution"} & keys:
        return "deeponet"
    if {"hidden_layers", "output_activation"} & keys:
        return "mlp"
    if {"edge_var", "message_passing_num"} & keys:
        # The variational tree adds its own keys on top of the vanilla set.
        return "meshgraphnets-v" if {"vae_latent_dim", "inference_samples", "prior_type", "latent_type"} & keys else "meshgraphnets"
    return ""


def checkpoint_metadata(path: Path, registry: Any, settings: Any) -> dict[str, Any]:
    """Read a .pth's recorded architecture through the launcher's own probe.

    This is what makes an Inference block runnable without the model block that
    trained it on the canvas: every native inference path overrides the config
    file with the checkpoint's `model_config`, so the checkpoint -- not a config
    the user no longer has -- is the honest source for `input_var`, `edge_var`
    and friends.

    The probe needs torch, so it runs under a method interpreter. Which method
    is what we are trying to find out, so the family is resolved from the path
    first and the probe output is allowed to correct it afterwards.
    """
    import subprocess

    if SUITE_IMPORT_ERROR is not None:
        return {"ok": False, "error": f"ai_cae4all is unavailable: {SUITE_IMPORT_ERROR}"}
    if not path.is_file():
        return {"ok": False, "error": f"No such checkpoint: {relative(path)}"}

    hinted = _model_from_path(path)
    python = Path(sys.executable)
    repository = SUITE_ROOT
    if hinted and registry is not None and settings is not None:
        try:
            resolved = registry.resolve(hinted, type(registry.validate_installations())())
        except Exception:
            resolved = None
        if resolved is not None:
            python = settings.resolve_python(resolved.model_id, resolved.spec.spec_id)
            repository = resolved.repository_root

    script = SUITE_ROOT / "ai_cae4all" / "checkpoint_probe.py"
    try:
        completed = subprocess.run(
            [str(python), str(script), str(path)],
            cwd=str(repository),
            capture_output=True,
            text=True,
            timeout=CHECKPOINT_PROBE_TIMEOUT,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"Checkpoint probe could not run: {exc}"}

    import json as _json

    try:
        payload = _json.loads(completed.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        detail = completed.stderr.strip().splitlines()[-1] if completed.stderr.strip() else "no output"
        return {"ok": False, "error": f"Checkpoint probe returned no result ({detail})"}
    if not payload.get("ok", False):
        return {"ok": False, "error": str(payload.get("error", "unknown probe error")), "path": relative(path)}

    model_config = payload.get("model_config") or {}
    schema_version = str(payload.get("schema_version") or "").strip().lower()
    model_id = str(
        payload.get("selected_model")
        or payload.get("model_config_model")
        or ("sdfflow" if schema_version == "sdfflow_infer_v1" else "")
        or _model_from_architecture(model_config)
        or hinted
        or ""
    ).strip().lower()
    known = set(registry.model_ids) if registry is not None else set()
    if known and model_id not in known:
        model_id = ""
    return {
        "ok": True,
        "path": relative(path),
        "model": model_id,
        "model_source": (
            "checkpoint metadata" if payload.get("selected_model") or payload.get("model_config_model")
            else "checkpoint schema" if schema_version == "sdfflow_infer_v1"
            else "architecture keys" if _model_from_architecture(model_config)
            else "checkpoint location" if hinted
            else ""
        ),
        "standalone_inference": model_id in STANDALONE_INFERENCE_MODELS,
        "portable_inference": model_id in PORTABLE_INFERENCE_MODELS,
        "schema_version": payload.get("schema_version"),
        "model_config": model_config,
        "data_config": payload.get("data_config") or {},
        "epoch": payload.get("epoch"),
        "valid_loss": payload.get("valid_loss"),
        "has_normalization": payload.get("has_normalization", False),
        "has_ema": payload.get("has_ema", False),
        "stage": payload.get("stage"),
    }
