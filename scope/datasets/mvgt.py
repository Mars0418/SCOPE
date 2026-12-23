"""Read scene-specific camera calibration and MVGT fold assignments."""

import json
from pathlib import Path

import numpy as np


def calibration(folder, filename):
    directory = folder / "Calibration"
    if not (directory / "extri.yml").exists():
        frame = int(Path(filename).stem)
        matches = []
        for candidate in folder.glob("Calib*_*to*"):
            lo, hi = map(int, candidate.name.split("_")[-1].split("to"))
            if lo <= frame <= hi:
                matches.append(candidate)
        if len(matches) != 1:
            raise ValueError(f"No unique calibration for {folder.name}/{filename}: {matches}")
        directory = matches[0]
    return directory


def read_cameras(directory, names, scale):
    import cv2

    intr = cv2.FileStorage(str(directory / "intri.yml"), cv2.FILE_STORAGE_READ)
    ext = cv2.FileStorage(str(directory / "extri.yml"), cv2.FILE_STORAGE_READ)
    result = {}
    try:
        for name in names:
            K = intr.getNode(f"K_{name}").mat()
            rvec, tvec = ext.getNode(f"R_{name}").mat(), ext.getNode(f"T_{name}").mat()
            if K is None or rvec is None or tvec is None:
                raise ValueError(f"Missing calibration node for {name}")
            if rvec.shape == (3, 3):
                R = rvec
            elif rvec.size == 3:
                R = cv2.Rodrigues(rvec.reshape(3, 1))[0]
            else:
                raise ValueError(f"Unknown rotation shape {rvec.shape} for {name}")
            if not np.allclose(R @ R.T, np.eye(3), atol=1e-5) or np.linalg.det(R) < 0.99:
                raise ValueError(f"Invalid camera rotation for {name}")
            RT = np.c_[R, tvec.reshape(3) * scale]
            distortion = intr.getNode(f"dist_{name}").mat()
            result[name] = {
                "K": K.tolist(),
                "RT": RT.tolist(),
                "distortion": [] if distortion is None else distortion.reshape(-1).tolist(),
            }
    finally:
        intr.release()
        ext.release()
    return result


def records(root, fold, split, config):
    """Yield raw lens geometry, head boxes and evaluation labels in camera order."""
    annotations = root / "Annotations"
    for path in sorted(annotations.glob("*/*.json")):
        scene, subject = path.parent.name, path.stem
        sequence = f"{scene}/{subject}"
        group = (
            "test"
            if scene == fold
            else ("val" if sequence in config["validation_sequences"] else "train")
        )
        if group != split:
            continue
        folder = root / "Data" / sequence
        tri = json.loads((path.parent / "triangulate_3d" / path.name).read_text())
        targets = {Path(str(r["filename"])).stem: r for r in tri}
        for row in json.loads(path.read_text()):
            filename = row["filename"]
            stem = Path(filename).stem
            sid = f"{sequence}/{stem}"
            if sid in config["excluded_from_training"]:
                continue
            names = sorted(k for k in row if k.startswith("Cam"))
            if sum(len(row[name].get("head", [])) == 4 for name in names) < 2:
                continue
            cameras = read_cameras(calibration(folder, filename), names, 1.0)
            views, evaluation = [], []
            for name in names:
                annotation = row[name]
                box = annotation.get("head", [])
                if len(box) == 4:
                    x, y, w, h = box
                    box = [x, y, x + w, y + h]
                else:
                    box = None
                image = folder / "Images" / name / filename
                size = (4000, 3000)
                views.append(
                    dict(
                        rgb=str(image.relative_to(root)),
                        head_bbox_xyxy=box,
                        width=size[0],
                        height=size[1],
                        **cameras[name],
                    )
                )
                visibility = str(annotation["visibility"]).lower()
                pixel = annotation.get("coordinate", [])
                uv = (np.asarray(pixel) / size).tolist() if len(pixel) == 2 else None
                evaluation.append(
                    dict(
                        name=name,
                        image_wh=size,
                        target_uv=uv,
                        visible=visibility == "true" and uv is not None,
                        inout=int(visibility != "false"),
                        **cameras[name],
                    )
                )
            truth = targets.get(stem, {})
            xyz = truth.get("target", [])
            valid = bool(
                len(xyz) == 3 and np.isfinite(xyz).all() and truth.get("target_err", np.inf) <= 35
            )
            labels = dict(
                target_xyz=xyz if valid else [0.0, 0.0, 0.0],
                target_valid=valid,
                common_localization=valid,
                eval_views=evaluation,
                inout=[c["inout"] for c in evaluation],
                inout_valid=[True] * len(views),
            )
            yield dict(
                sample_id=sid,
                views=views,
                labels=labels,
                r0=config["r0"],
                sigma_deg=config["sigma_deg"],
            )
