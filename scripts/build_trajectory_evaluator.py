#!/usr/bin/env python3
"""Build a portable source evaluator kit; never bundle model weights or install dependencies.

Use a clean checkout at --source-sha, or a manifest supplied by an exact-source
materialization. The archive contains runnable source, qualification scripts and
a per-file SHA-256 manifest. It requires an existing compatible Windows runtime.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("ui/index.html", "ui/easydiffusion/trajectory_program.py",
            "ui/easydiffusion/trajectory_engine.py", "ui/easydiffusion/trajectory_execution.py",
            "ui/easydiffusion/sampler_adapters.py", "ui/plugins/ui/trajectory-program.plugin.js",
            "scripts/trajectory_lab_campaign.py", "scripts/trajectory_lab_windows.ps1")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def safe_path(root, text):
    if not isinstance(text, str) or "\\" in text or ":" in text:
        raise ValueError("Source paths must be portable relative paths")
    value = PurePosixPath(text)
    if value.is_absolute() or ".." in value.parts or not value.parts:
        raise ValueError("Unsafe source path")
    unresolved = root / Path(*value.parts)
    if unresolved.is_symlink():
        raise ValueError("Source manifest cannot contain symbolic links")
    path = unresolved.resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Source path escaped root")
    return path


def gather(root, source_sha, source_manifest=None):
    if not re.fullmatch("[0-9a-f]{40}", source_sha):
        raise ValueError("Use a full commit SHA")
    expected = {}
    if source_manifest:
        manifest = json.loads(Path(source_manifest).read_text(encoding="utf-8"))
        if manifest.get("schema") != "flexdiffusion-source-manifest/v1" or manifest.get("source_sha") != source_sha:
            raise ValueError("Materialization manifest differs from requested source")
        for entry in manifest.get("files", []):
            if entry["path"] in expected:
                raise ValueError("Duplicate manifest entry")
            expected[entry["path"]] = entry
        if not expected:
            raise ValueError("Empty materialization manifest")
        paths = sorted(expected)
        binding = "verified materialization manifest"
    else:
        head = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
        if head != source_sha:
            raise ValueError("Checkout HEAD differs from requested source")
        if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"], text=True).strip():
            raise ValueError("Tracked source has local modifications")
        raw = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"])
        paths = sorted(path.decode("utf-8") for path in raw.split(b"\0") if path)
        binding = "clean tracked Git checkout"
    if not set(REQUIRED).issubset(paths):
        raise ValueError("Missing required evaluator source files: " + ", ".join(sorted(set(REQUIRED) - set(paths))))
    files = {}
    for name in paths:
        path = safe_path(root, name)
        if path.is_symlink() or not path.is_file():
            raise ValueError("Source must contain ordinary files: " + name)
        # Normal model files belong in the installed app, never in this kit.
        if Path(name).suffix.lower() in (".ckpt", ".safetensors", ".pt", ".pth"):
            raise ValueError("Model weights are not permitted in the source evaluator kit")
        data = path.read_bytes()
        if name in expected and (len(data) != expected[name]["size"] or sha256(data) != expected[name]["sha256"]):
            raise ValueError("Source differs from materialization manifest: " + name)
        files[name] = data
    return files, binding


def build(root, output, source_sha, source_manifest=None):
    root, output = Path(root).resolve(), Path(output).resolve()
    if output.exists() or output.with_suffix(output.suffix + ".sha256").exists() or output.with_name(output.name + ".partial").exists():
        raise FileExistsError("Refusing to replace an existing evaluator archive")
    files, binding = gather(root, source_sha, source_manifest)
    readme = """# FlexDiffusion trajectory laboratory evaluator

Experimental / Draft / HOLD. This source evaluator requires an existing
compatible Easy Diffusion classic runtime and a separately supplied SD1.x
checkpoint. It does not include Python, CUDA, model weights or a GPU-qualified
image gallery. Extract to a short local path, for example C:/FlexLab.

Source: SOURCE_SHA
Disposition: software evaluation candidate; physical Windows/Firefox/TITAN
acceptance remains pending.

Start with docs/trajectory-lab/TITAN_RTX_TRAJECTORY_CAMPAIGN.md.
scripts/trajectory_lab_windows.ps1 provides Verify, Qualify, Plan, Launch and Run
actions. Verify and Plan never start inference. Launch/Run require an explicit
recent GPU-ownership record; the launcher uses an installed runtime without
running installers or update scripts.

The normal Generate workspace remains ordinary generation. Open Sampler Lab
and explicitly enable trajectory authoring for the new experimental path.

This kit is source-bound through SOURCE-MANIFEST.json. Run verification before
launch and retain the source SHA in every report. The campaign also compares
the four active trajectory module digests emitted by the running server.
"""
    files["EVALUATOR-START-HERE.md"] = readme.replace("SOURCE_SHA", source_sha).encode("utf-8")
    manifest = {"schema": "flexdiffusion-source-manifest/v1", "source_sha": source_sha, "source_binding": binding,
                "qualification": "source-only; hardware acceptance pending",
                "generated_files": ["EVALUATOR-START-HERE.md"],
                "files": [{"path": name, "size": len(data), "sha256": sha256(data)} for name, data in sorted(files.items())]}
    files["SOURCE-MANIFEST.json"] = (json.dumps(manifest, indent=2) + "\n").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    prefix = "flexdiffusion-trajectory-lab-" + source_sha[:12] + "/"
    partial = output.with_name(output.name + ".partial")
    try:
        with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            for name, data in sorted(files.items()):
                info = zipfile.ZipInfo(prefix + name, date_time=(2026, 12, 8, 0, 0, 0))
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o100644 << 16
                archive.writestr(info, data)
        partial.replace(output)
    except BaseException:
        partial.unlink(missing_ok=True)
        raise
    digest = sha256(output.read_bytes())
    output.with_suffix(output.suffix + ".sha256").write_text(digest + "  " + output.name + "\n", encoding="ascii")
    return {"archive": str(output), "sha256": digest, "source_sha": source_sha, "file_count": len(files)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=ROOT)
    parser.add_argument("--source-sha", required=True)
    parser.add_argument("--source-manifest", type=Path, help="Optional exact-source materialization manifest")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    print(json.dumps(build(args.source_root, args.output, args.source_sha, args.source_manifest), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
