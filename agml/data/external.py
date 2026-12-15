# Copyright 2021 UC Davis Plant AI and Biophysics Lab
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Lightweight, license-aware loader for externally hosted datasets indexed by AgML.

Instead of mirroring non-CV or restricted-license datasets onto Hugging Face or
maintaining per-dataset adapters, this module resolves a small set of public
scientific repository APIs (Zenodo, Figshare, Mendeley Data, Dryad, OSF, and
GitHub Releases) directly from the author's original DOI/URL::

    from agml.data import load_external_dataset

    # Inspect remote files, total size, and license without downloading:
    info = load_external_dataset("potato_leaf_hyperspectral", dry_run=True)

    # Download and cache locally with license attribution:
    ds = load_external_dataset("potato_leaf_hyperspectral")
    print(ds.summary())
"""

from __future__ import annotations

import csv
import html
import json
import os
import re
import tarfile
import urllib.parse
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

USER_AGENT = "agml-python-client/1.0 (https://project-agml.github.io)"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".gif"}
TABLE_EXTS = {".csv", ".tsv", ".parquet", ".xlsx", ".xls", ".json", ".geojson"}
RASTER_EXTS = {".tif", ".tiff", ".geotiff", ".nc", ".hdr", ".bil", ".bsq", ".bip", ".h5", ".hdf5"}
POINT_CLOUD_EXTS = {".las", ".laz", ".ply", ".pcd", ".xyz", ".obj", ".e57"}
ARCHIVE_EXTS = {".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z", ".rar"}


def _http_json(url: str, timeout: int = 30) -> Any:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _resolve_redirect(url: str, timeout: int = 20) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT}, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.geturl()
    except Exception:
        req_get = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(req_get, timeout=timeout) as resp:
            return resp.geturl()


def resolve_repository_files(url: str) -> Dict[str, Any]:
    """Resolve a dataset repository URL/DOI into downloadable file records and metadata.

    Returns a dict with keys: ``host``, ``resolved_url``, ``files`` (list of
    ``{"name", "size", "download_url"}``), ``total_bytes``, ``license``, and
    ``description``.
    """
    if not url:
        raise ValueError("Dataset has no external data_link or documentation URL.")

    resolved = url
    if "doi.org/" in url.lower() and not any(
        k in url.lower() for k in ("zenodo.", "figshare.", "10.17632/", "dryad.")
    ):
        try:
            resolved = _resolve_redirect(url)
        except Exception:
            resolved = url

    low = resolved.lower()

    # 1. Zenodo (10.5281/zenodo.<id> or zenodo.org/records/<id>)
    m = re.search(r"zenodo\.(\d+)|zenodo\.org/(?:records?|deposit)/(\d+)", low)
    if m:
        rec_id = m.group(1) or m.group(2)
        rec = _http_json(f"https://zenodo.org/api/records/{rec_id}")
        files = []
        for f in rec.get("files") or []:
            dl = (f.get("links") or {}).get("self") or (f.get("links") or {}).get("download")
            if dl:
                files.append({"name": f.get("key") or Path(dl).name, "size": int(f.get("size") or 0), "download_url": dl})
        meta = rec.get("metadata") or {}
        lic = (meta.get("license") or {}).get("id")
        desc = html.unescape(re.sub(r"<[^>]+>", " ", meta.get("description") or ""))
        desc = " ".join(desc.split())
        return {
            "host": "zenodo",
            "resolved_url": resolved,
            "files": files,
            "total_bytes": sum(f["size"] for f in files),
            "license": lic,
            "description": desc,
        }

    # 2. Figshare (10.6084/m9.figshare.<id> or figshare.com/.../<id>)
    m = re.search(r"figshare\.(\d+)|figshare\.com/articles/[^/]+/[^/]+/(\d+)", low)
    if m:
        art_id = m.group(1) or m.group(2)
        art = _http_json(f"https://api.figshare.com/v2/articles/{art_id}")
        files = []
        for f in art.get("files") or []:
            dl = f.get("download_url")
            if dl:
                files.append({"name": f.get("name") or f"file_{f.get('id')}", "size": int(f.get("size") or 0), "download_url": dl})
        lic = (art.get("license") or {}).get("name")
        desc = html.unescape(re.sub(r"<[^>]+>", " ", art.get("description") or ""))
        desc = " ".join(desc.split())
        return {
            "host": "figshare",
            "resolved_url": resolved,
            "files": files,
            "total_bytes": sum(f["size"] for f in files),
            "license": lic,
            "description": desc,
        }

    # 3. Mendeley Data (10.17632/<id>.<ver> or data.mendeley.com/datasets/<id>)
    m = re.search(r"10\.17632/([a-z0-9]+)(?:\.(\d+))?|mendeley\.com/datasets/([a-z0-9]+)(?:/(\d+))?", low)
    if m:
        ds_id = m.group(1) or m.group(3)
        ver = m.group(2) or m.group(4) or "1"
        rec = _http_json(f"https://data.mendeley.com/public-api/datasets/{ds_id}?version={ver}")
        files = []
        for f in rec.get("files") or []:
            cd = f.get("content_details") or {}
            dl = cd.get("download_url")
            if dl:
                files.append({"name": f.get("filename") or Path(dl).name, "size": int(cd.get("size") or 0), "download_url": dl})
        lic = (rec.get("license") or {}).get("short_name") or (rec.get("license") or {}).get("name")
        desc = " ".join(str(rec.get("description") or "").split())
        return {
            "host": "mendeley",
            "resolved_url": resolved,
            "files": files,
            "total_bytes": sum(f["size"] for f in files),
            "license": lic,
            "description": desc,
        }

    # 4. Dryad (10.5061/dryad.<id>)
    m = re.search(r"(10\.5061/dryad\.[a-z0-9]+)", low)
    if m:
        doi = f"doi:{m.group(1)}"
        enc = urllib.parse.quote(doi, safe="")
        rec = _http_json(f"https://datadryad.org/api/v2/datasets/{enc}")
        files = []
        ver_href = ((rec.get("_links") or {}).get("stash:version") or {}).get("href")
        if ver_href:
            f_resp = _http_json(f"https://datadryad.org{ver_href}/files")
            for f in (f_resp.get("_embedded") or {}).get("stash:files") or []:
                dl_href = ((f.get("_links") or {}).get("stash:download") or {}).get("href")
                if dl_href:
                    files.append({
                        "name": f.get("path") or Path(dl_href).name,
                        "size": int(f.get("size") or 0),
                        "download_url": f"https://datadryad.org{dl_href}",
                    })
        return {
            "host": "dryad",
            "resolved_url": resolved,
            "files": files,
            "total_bytes": sum(f["size"] for f in files),
            "license": rec.get("license"),
            "description": " ".join(str(rec.get("abstract") or "").split()),
        }

    # 5. OSF (osf.io/<node_id>)
    m = re.search(r"osf\.io/([a-z0-9]{5,})", low)
    if m:
        node_id = m.group(1)
        f_resp = _http_json(f"https://api.osf.io/v2/nodes/{node_id}/files/osfstorage/")
        files = []
        for item in f_resp.get("data") or []:
            attrs = item.get("attributes") or {}
            dl = (item.get("links") or {}).get("download")
            if attrs.get("kind") == "file" and dl:
                files.append({"name": attrs.get("name") or "file", "size": int(attrs.get("size") or 0), "download_url": dl})
        return {
            "host": "osf",
            "resolved_url": resolved,
            "files": files,
            "total_bytes": sum(f["size"] for f in files),
            "license": None,
            "description": "",
        }

    # 6. GitHub Releases
    m = re.search(r"github\.com/([^/]+/[^/]+)/releases/tag/([^/?#]+)", resolved, re.I)
    if m:
        repo, tag = m.group(1), m.group(2)
        rel = _http_json(f"https://api.github.com/repos/{repo}/releases/tags/{tag}")
        files = [
            {"name": a["name"], "size": int(a.get("size") or 0), "download_url": a["browser_download_url"]}
            for a in (rel.get("assets") or [])
            if a.get("browser_download_url")
        ]
        return {
            "host": "github_release",
            "resolved_url": resolved,
            "files": files,
            "total_bytes": sum(f["size"] for f in files),
            "license": None,
            "description": " ".join(str(rel.get("body") or "").split()),
        }

    raise ValueError(
        f"Unsupported external repository host for URL {resolved!r}. "
        "Please download directly from the dataset's data_link."
    )


def _check_license_compliance(
    license_id: Optional[str],
    *,
    allow_noncommercial: bool = False,
    allow_unknown_license: bool = False,
) -> None:
    lic = (license_id or "unknown").strip().lower()
    if lic in ("", "unknown", "other"):
        if not allow_unknown_license:
            raise PermissionError(
                f"Dataset license is '{license_id or 'unknown'}'. Review the original source terms "
                "and pass allow_unknown_license=True to proceed."
            )
        warnings.warn(f"Proceeding with dataset under '{license_id or 'unknown'}' license.", RuntimeWarning, stacklevel=3)
    elif "-nc" in lic or "noncommercial" in lic or "non-commercial" in lic:
        if not allow_noncommercial:
            raise PermissionError(
                f"Dataset is licensed under '{license_id}' (non-commercial). "
                "Pass allow_noncommercial=True to confirm non-commercial use."
            )
    if "-nd" in lic:
        warnings.warn(
            f"Dataset is licensed under '{license_id}' (NoDerivatives): do not redistribute modified copies.",
            RuntimeWarning,
            stacklevel=3,
        )


class ExternalDatasetHandle:
    """Handle to a locally cached external dataset downloaded via :func:`load_external_dataset`."""

    def __init__(
        self,
        name: str,
        path: Path,
        metadata: Dict[str, Any],
        manifest: Dict[str, Any],
    ):
        self.name = name
        self.path = path
        self.metadata = metadata
        self.manifest = manifest

    @property
    def license(self) -> Optional[str]:
        return self.metadata.get("license") or self.manifest.get("license")

    @property
    def citation(self) -> Optional[str]:
        return self.metadata.get("bibtex") or self.metadata.get("citation")

    @property
    def data_link(self) -> Optional[str]:
        return self.metadata.get("data_link") or self.metadata.get("documentation")

    @property
    def files(self) -> List[Path]:
        if not self.path.exists():
            return []
        return sorted(p for p in self.path.rglob("*") if p.is_file())

    def by_type(self) -> Dict[str, List[Path]]:
        grouped: Dict[str, List[Path]] = {
            "images": [],
            "tables": [],
            "rasters": [],
            "point_clouds": [],
            "archives": [],
            "other": [],
        }
        for p in self.files:
            ext = p.suffix.lower()
            if ext in IMAGE_EXTS:
                grouped["images"].append(p)
            elif ext in TABLE_EXTS:
                grouped["tables"].append(p)
            elif ext in RASTER_EXTS:
                grouped["rasters"].append(p)
            elif ext in POINT_CLOUD_EXTS:
                grouped["point_clouds"].append(p)
            elif ext in ARCHIVE_EXTS:
                grouped["archives"].append(p)
            else:
                grouped["other"].append(p)
        return grouped

    def load_tables(self) -> Dict[str, Any]:
        """Load CSV/TSV/Parquet tables in the dataset directory (uses pandas if available)."""
        tables: Dict[str, Any] = {}
        try:
            import pandas as pd  # type: ignore
        except ImportError:
            pd = None

        for p in self.by_type()["tables"]:
            ext = p.suffix.lower()
            if pd is not None:
                if ext == ".csv":
                    tables[p.name] = pd.read_csv(p)
                elif ext == ".tsv":
                    tables[p.name] = pd.read_csv(p, sep="\t")
                elif ext == ".parquet":
                    tables[p.name] = pd.read_parquet(p)
            elif ext == ".csv":
                with p.open("r", encoding="utf-8", errors="replace") as f:
                    tables[p.name] = list(csv.DictReader(f))
        return tables

    def summary(self) -> str:
        grouped = self.by_type()
        counts = ", ".join(f"{k}={len(v)}" for k, v in grouped.items() if v) or "no local files (dry_run)"
        return (
            f"ExternalDatasetHandle(name={self.name!r}, host={self.manifest.get('host')!r}, "
            f"license={self.license!r}, path={str(self.path)!r}, files=[{counts}])"
        )

    def __repr__(self) -> str:
        return self.summary()


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def _extract_archive(archive_path: Path, dest_dir: Path) -> None:
    low = archive_path.name.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(dest_dir)
    elif low.endswith((".tar", ".tar.gz", ".tgz", ".tar.bz2", ".tar.xz")):
        with tarfile.open(archive_path, "r:*") as tf:
            tf.extractall(dest_dir)


def load_external_dataset(
    name: str,
    *,
    dest_dir: Optional[Union[str, Path]] = None,
    extract: bool = True,
    dry_run: bool = False,
    allow_noncommercial: bool = False,
    allow_unknown_license: bool = False,
    catalog_dir: Optional[Union[str, Path]] = None,
    catalog_url: Optional[str] = None,
) -> ExternalDatasetHandle:
    """Download and cache an externally hosted dataset indexed in AgML.

    Respects original dataset licenses by downloading directly from the
    author's repository (Zenodo, Figshare, Mendeley Data, Dryad, OSF, or GitHub
    Releases) without mirroring restricted data.
    """
    from agml.data.collection import _load_catalog_json

    hf_entries = _load_catalog_json("hf_datasets.json", catalog_dir=catalog_dir, catalog_url=catalog_url)
    clean_name = name.removeprefix("Project-AgML/")
    meta = next((d for d in hf_entries if d.get("name") == clean_name), None)
    if meta is None:
        raise KeyError(f"Dataset {name!r} not found in the AgML catalog.")

    url = meta.get("data_link") or meta.get("documentation")
    manifest = resolve_repository_files(url)

    license_id = meta.get("license") or manifest.get("license")
    _check_license_compliance(
        license_id,
        allow_noncommercial=allow_noncommercial,
        allow_unknown_license=allow_unknown_license,
    )

    root = Path(dest_dir) if dest_dir else (Path.home() / ".agml" / "external" / clean_name)
    if dry_run:
        return ExternalDatasetHandle(name=clean_name, path=root, metadata=meta, manifest=manifest)

    root.mkdir(parents=True, exist_ok=True)
    for f in manifest["files"]:
        target = root / Path(f["name"]).name
        if not target.exists() or (f["size"] > 0 and target.stat().st_size != f["size"]):
            _download_file(f["download_url"], target)
        if extract and target.suffix.lower() in (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz"):
            marker = target.with_suffix(target.suffix + ".extracted")
            if not marker.exists():
                _extract_archive(target, root)
                marker.touch()

    return ExternalDatasetHandle(name=clean_name, path=root, metadata=meta, manifest=manifest)
