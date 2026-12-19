"""Local review UI and API for normalized synthetic inspection fixtures."""

from __future__ import annotations

import io
import json
import threading
import uuid
import zipfile
from collections import OrderedDict
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image

from .inspection import classical_scores, component_report, dimensions, quality_gate, segment, validate_image
from .learning import configure, learned_scores, load_model
from .phantoms import DEMO_CASES, Scan, render
from .projection_ct import render_projection
from .projection_protocol import DEMO_PROJECTIONS
from .qualification import qualified_scores

STATIC = Path(__file__).parent / "static"
AXES = {"axial": 0, "coronal": 1, "sagittal": 2}
METHODS = {
    "unet": "2.5D U-Net",
    "classical": "Classical baseline at validation FP cap",
    "classical-recall": "Classical baseline at maximum validation recall",
}
FIXTURE_NAMES = {"defective": "Defect indications", "healthy": "Healthy reference",
                 "poor": "Poor acquisition", "projection": "FBP projection fixture",
                 "projection-poor": "FBP low-dose acquisition hold"}
UPLOAD_LIMIT = 16 * 1024 * 1024


def _read_array(archive: zipfile.ZipFile, name: str, dimensions: int, count: int) -> np.ndarray:
    member = archive.getinfo(name)
    if member.file_size > count * 8 + 10_000:
        raise ValueError("Uncompressed array exceeds demo budget")
    with archive.open(member) as stream:
        version = np.lib.format.read_magic(stream)
        if version == (1, 0):
            shape, is_fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        elif version == (2, 0):
            shape, is_fortran, dtype = np.lib.format.read_array_header_2_0(stream)
        else:
            raise ValueError("Unsupported NPY version")
        if (len(shape) != dimensions or not all(1 <= axis <= 192 for axis in shape)
                or np.prod(shape) > count or dtype.kind != "f" or dtype.itemsize not in (4, 8)):
            raise ValueError(f"Unexpected shape or float type for {name}")
        needed = int(np.prod(shape)) * dtype.itemsize
        raw = stream.read(needed + 1)
        if len(raw) != needed:
            raise ValueError(f"Truncated or malformed array {name}")
        return np.frombuffer(raw, dtype=dtype).reshape(shape, order="F" if is_fortran else "C")


def decode_volume(data: bytes) -> Scan:
    """Read only expected numeric arrays with size checks before allocation."""
    if len(data) > UPLOAD_LIMIT:
        raise ValueError("Compressed fixture exceeds the 16 MiB limit")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        if sorted(archive.namelist()) != ["image.npy", "spacing.npy"]:
            raise ValueError("NPZ must contain only image and spacing arrays")
        image = _read_array(archive, "image.npy", 3, 2_000_000).astype(np.float32)
        spacing = tuple(float(x) for x in _read_array(archive, "spacing.npy", 1, 3))
        validate_image(image, spacing)
    return Scan(image, np.zeros(0, dtype=np.uint8), spacing, {})


def slice_png(scan: Scan, prediction: np.ndarray, axis: int, index: int, layer: str) -> bytes:
    plane = np.take(scan.image, index, axis=axis)
    scaled = np.clip((plane + 0.075) / 1.34, 0, 1)
    gray = np.round(scaled * 251).astype(np.uint8)
    rgb = np.repeat(gray[:, :, None], 3, axis=2)
    if layer != "scan":
        data = prediction if layer == "prediction" else scan.labels
        if data.ndim == 3:
            overlay = np.take(data, index, axis=axis) > 0
            tint = np.array((96, 246, 203) if layer == "prediction" else (253, 183, 94))
            rgb[overlay] = np.round(0.25 * rgb[overlay] + 0.75 * tint).astype(np.uint8)
    dy, dx = [value for i, value in enumerate(scan.spacing) if i != axis]
    height, width = plane.shape
    scale = 512 / max(height * dy, width * dx)
    image = Image.fromarray(rgb).resize((round(width * dx * scale), round(height * dy * scale)),
                                        Image.Resampling.NEAREST)
    output = io.BytesIO()
    image.save(output, format="PNG")
    return output.getvalue()


def create_app(run: Path, threads: int = 2, legacy_run: Path = Path("evidence/study")) -> FastAPI:
    configure(seed=0, threads=threads)
    model = load_model(run / "model.pt")
    calibration = json.loads((run / "calibration.json").read_text())
    settings = calibration["operating_points"]
    fixtures = {key: render(spec) for key, spec in DEMO_CASES.items()}
    is_projection_study = "legacy-unet" in settings
    methods = METHODS
    original = None
    if is_projection_study:
        fixtures = {**{key: render_projection(spec) for key, spec in DEMO_PROJECTIONS.items()}, **fixtures}
        original = load_model(legacy_run / "model.pt")
        methods = {"unet": "Mixed-acquisition U-Net", "legacy-unet": "Frozen first-release U-Net"}
    uploaded: OrderedDict[str, Scan] = OrderedDict()
    results: OrderedDict[tuple[str, str], tuple[dict, np.ndarray]] = OrderedDict()
    lock = threading.RLock()
    app = FastAPI(title="Cell CT Inspector", description="Synthetic CT-like inspection. Local demo.")
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def get_case(case: str) -> Scan:
        scan = fixtures.get(case, uploaded.get(case))
        if scan is None:
            raise HTTPException(status_code=404, detail="Unknown or expired fixture")
        return scan

    def inspect(key: str, method: str) -> tuple[dict, np.ndarray]:
        if method not in methods:
            raise HTTPException(status_code=404, detail="Unknown detector")
        with lock:
            scan = get_case(key)
            cache_key = (key, method)
            if cache_key in results:
                results.move_to_end(cache_key)
                return results[cache_key]
            quality = quality_gate(scan.image)
            setting = settings[method]
            if quality["status"] == "pass":
                if method == "unet":
                    scores = qualified_scores(model, scan) if is_projection_study else (
                        learned_scores(model, scan.image, scan.spacing)
                    )
                elif method == "legacy-unet" and original is not None:
                    scores = learned_scores(original, scan.image, scan.spacing)
                else:
                    scores = classical_scores(scan.image, scan.spacing)
                prediction = segment(scores, scan.spacing, setting["threshold"], setting["min_volume_mm3"])
                measured = dimensions(scan.image, scan.spacing)
                components = component_report(prediction, scan.spacing)
            else:
                prediction = np.zeros(scan.image.shape, dtype=np.int32)
                measured, components = None, []
            default = max(components, key=lambda item: item["voxel_count"])["slice"] if components else (
                scan.image.shape[0] // 2
            )
            acquisition = scan.truth.get("artifact", {"model": "imported fixture"})
            domain = "fbp" if acquisition["model"] == "beer-lambert-poisson-parallel-beam-fbp" else "image"
            intervals = (calibration.get("metrology_intervals", {}).get(domain)
                         if measured and scan.truth else None)
            overview = {
                "name": FIXTURE_NAMES.get(key, "Imported fixture"),
                "shape": list(scan.image.shape),
                "spacing_zyx_mm": scan.spacing,
                "quality": quality,
                "decision": (
                    "Review acquisition" if quality["status"] == "review" else
                    "Defect indications" if components else "No indications"
                ),
                "dimensions": measured,
                "indications": components,
                "truth_available": bool(scan.truth),
                "truth_count": len(scan.truth.get("lesions", [])) if scan.truth else None,
                "method": methods[method],
                "acquisition": acquisition,
                "metrology_calibration_intervals": intervals,
                "threshold": setting["threshold"],
                "min_volume_mm3": setting["min_volume_mm3"],
                "default_slice": default,
            }
            results[cache_key] = (overview, prediction)
            if len(results) > 10:
                results.popitem(last=False)
            return overview, prediction

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/api/fixtures")
    def fixture_index() -> list[dict]:
        return [{"id": key, "name": FIXTURE_NAMES[key]} for key in fixtures]

    @app.get("/api/methods")
    def method_index() -> list[dict]:
        return [{"id": key, "name": name} for key, name in methods.items()]

    @app.get("/api/cases/{case}/overview")
    def overview(case: str, method: str = "unet") -> dict:
        return inspect(case, method)[0]

    @app.get("/api/cases/{case}/slice/{axis}/{index}")
    def slice_image(case: str, axis: str, index: int, layer: str = "scan",
                    method: str = "unet") -> Response:
        if axis not in AXES or layer not in {"scan", "prediction", "truth"}:
            raise HTTPException(status_code=400, detail="Unknown plane or overlay")
        with lock:
            scan = get_case(case)
            if not 0 <= index < scan.image.shape[AXES[axis]]:
                raise HTTPException(status_code=400, detail="Slice outside the selected axis")
            prediction = inspect(case, method)[1]
            return Response(slice_png(scan, prediction, AXES[axis], index, layer), media_type="image/png")

    @app.post("/api/inspect")
    def import_fixture(file: UploadFile = File(...)) -> dict:
        raw = file.file.read(UPLOAD_LIMIT + 1)
        try:
            scan = decode_volume(raw)
        except (KeyError, ValueError, EOFError, NotImplementedError, zipfile.BadZipFile) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        key = "upload-" + uuid.uuid4().hex[:12]
        with lock:
            uploaded[key] = scan
            if len(uploaded) > 4:
                expired, _ = uploaded.popitem(last=False)
                for cached in [item for item in results if item[0] == expired]:
                    del results[cached]
        return {"id": key, "name": "Imported fixture"}

    return app
