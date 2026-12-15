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

"""Query and load collections of AgML datasets by taxonomy and criteria.

Enables workflows such as loading all RGB image-classification datasets in a
botanical family (e.g. ``Solanaceae``) or crop group (e.g. ``cereals``) in a
single call::

    from agml.data import load_dataset_collection

    collection = load_dataset_collection(
        family="Solanaceae",
        ml_task="image_classification",
        sensor_modality="rgb",
    )
    for name, loader in collection.items():
        ...
"""

from __future__ import annotations

import json
import os
import time
import urllib.request
import warnings
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple, Union

DEFAULT_CATALOG_URL = "https://project-agml.github.io/data"
DEFAULT_CACHE_TTL_SECONDS = 24 * 60 * 60


def _cache_dir() -> Path:
    base = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return Path(base) / "agml" / "catalog"


def _load_catalog_json(
    rel_path: str,
    *,
    catalog_dir: Optional[Union[str, Path]] = None,
    catalog_url: Optional[str] = None,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
) -> Any:
    """Load a catalog JSON file from a local checkout or cached remote URL."""
    local_root = catalog_dir or os.environ.get("AGML_WEBSITE_DATA_DIR")
    if local_root:
        local_path = Path(local_root) / rel_path
        with local_path.open("r", encoding="utf-8") as f:
            return json.load(f)

    cache_file = _cache_dir() / rel_path
    if cache_file.exists() and (time.time() - cache_file.stat().st_mtime) < ttl_seconds:
        with cache_file.open("r", encoding="utf-8") as f:
            return json.load(f)

    base_url = (catalog_url or os.environ.get("AGML_WEBSITE_URL") or DEFAULT_CATALOG_URL).rstrip("/")
    url = f"{base_url}/{rel_path.lstrip('/')}"
    req = urllib.request.Request(url, headers={"User-Agent": "agml-python-client"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with cache_file.open("w", encoding="utf-8") as f:
            json.dump(data, f)
    except OSError:
        pass
    return data


def _as_lower_list(value: Any) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v.strip().lower() for v in value.split(",") if v.strip()]
    if isinstance(value, (list, tuple, set)):
        out: List[str] = []
        for item in value:
            if isinstance(item, str) and item.strip():
                out.append(item.strip().lower())
        return out
    return []


def _normalize_ag_focus(agricultural_task: Any) -> List[str]:
    """Map raw agricultural_task strings into orthogonal domain focus keys."""
    raw_list = (
        agricultural_task
        if isinstance(agricultural_task, list)
        else [agricultural_task] if isinstance(agricultural_task, str) else []
    )
    foci = set()
    for raw in raw_list:
        if not isinstance(raw, str):
            continue
        t = raw.strip().lower().replace(" ", "_")
        if not t:
            continue
        if "weed" in t:
            foci.add("weeds")
        if "disease" in t or "stress" in t:
            foci.add("disease_and_stress")
        if "pest" in t or "damage" in t:
            foci.add("pest_and_damage")
        if "variety" in t:
            foci.add("variety_and_cultivar")
        if "maturity" in t or "growth_stage" in t:
            foci.add("maturity_and_ripeness")
        if "quality" in t:
            foci.add("quality_and_grading")
        if any(k in t for k in ("phenotyp", "organ", "root", "leaf_", "trait", "germination")):
            foci.add("phenotyping_and_traits")
        if any(k in t for k in ("fruit", "yield", "counting")):
            foci.add("fruit_and_yield")
        if "tree" in t or "forest" in t:
            foci.add("trees_and_forestry")
        if "land_use" in t:
            foci.add("land_use_and_mapping")
        if t in {
            "crop_detection",
            "crop_classification",
            "crop_segmentation",
            "crop_monitoring",
            "crop_and_weed_segmentation",
            "plant_classification",
            "plant_segmentation",
        }:
            foci.add("crop_and_plant_id")
    return sorted(foci)


def _dataset_taxonomy_facets(dataset: Dict[str, Any], taxonomy: Dict[str, Any]) -> Dict[str, set]:
    """Resolve families, genera, species, roles, groups, and labels for a dataset."""
    labels_map = taxonomy.get("labels", {})
    taxa_map = taxonomy.get("taxa", {})
    families: set = set()
    genera: set = set()
    species: set = set()
    roles: set = set()
    groups: set = set()
    crops: set = set()

    for raw_label in _as_lower_list(dataset.get("crop_types")):
        crops.add(raw_label)
        entry = labels_map.get(raw_label)
        if not entry:
            continue
        if entry.get("role"):
            roles.add(str(entry["role"]).lower())
        for g in entry.get("groups") or []:
            groups.add(str(g).lower())
        taxon_name = entry.get("taxon")
        if taxon_name:
            taxon = taxa_map.get(taxon_name, {})
            t_lower = taxon_name.lower()
            species.add(t_lower)
            parts = taxon_name.split()
            if parts:
                genera.add(parts[0].lower())
            if taxon.get("common"):
                crops.add(str(taxon["common"]).lower())
            if taxon.get("family"):
                families.add(str(taxon["family"]).lower())
            if not entry.get("role") and taxon.get("role"):
                roles.add(str(taxon["role"]).lower())
            if not entry.get("groups"):
                for g in taxon.get("groups") or []:
                    groups.add(str(g).lower())

    return {
        "family": families,
        "genus": genera,
        "species": species,
        "role": roles,
        "group": groups,
        "crop": crops,
    }


def _is_external(dataset: Dict[str, Any]) -> bool:
    src = str(dataset.get("source") or "agml").lower()
    return src not in ("agml", "huggingface")


def _is_unlabeled(dataset: Dict[str, Any]) -> bool:
    return "unlabeled" in str(dataset.get("machine_learning_task") or "").lower()


def query_datasets(
    *,
    family: Optional[Union[str, Sequence[str]]] = None,
    genus: Optional[Union[str, Sequence[str]]] = None,
    species: Optional[Union[str, Sequence[str]]] = None,
    role: Optional[Union[str, Sequence[str]]] = None,
    group: Optional[Union[str, Sequence[str]]] = None,
    crop: Optional[Union[str, Sequence[str]]] = None,
    ml_task: Optional[Union[str, Sequence[str]]] = None,
    ag_focus: Optional[Union[str, Sequence[str]]] = None,
    sensor_modality: Optional[Union[str, Sequence[str]]] = None,
    platform: Optional[Union[str, Sequence[str]]] = None,
    country: Optional[Union[str, Sequence[str]]] = None,
    environment: Optional[Union[str, Sequence[str]]] = None,
    source: Optional[Union[str, Sequence[str]]] = None,
    exclude_unlabeled: bool = False,
    exclude_external: bool = True,
    limit: Optional[int] = None,
    catalog_dir: Optional[Union[str, Path]] = None,
    catalog_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Query the AgML catalog + plant taxonomy and return matching dataset records.

    Parameters
    ----------
    family, genus, species, role, group, crop : str or sequence of str, optional
        Taxonomy filters (case-insensitive). For example ``family="Solanaceae"``,
        ``role="weed"``, ``group="cereals"``, or ``crop="tomato"``.
    ml_task : str or sequence of str, optional
        CV task filter, e.g. ``"image_classification"``, ``"object_detection"``,
        ``"semantic_segmentation"``.
    ag_focus : str or sequence of str, optional
        Orthogonal agricultural focus, e.g. ``"disease_and_stress"``, ``"weeds"``,
        ``"phenotyping_and_traits"``.
    sensor_modality : str or sequence of str, optional
        Sensor modality, e.g. ``"rgb"``, ``"multispectral"``, ``"point_cloud"``.
    platform : str or sequence of str, optional
        Capture platform, e.g. ``"ground"``, ``"uav"``, ``"satellite"``.
    country : str or sequence of str, optional
        Country / location name, e.g. ``"Italy"``, ``"India"``.
    environment : str or sequence of str, optional
        Collection environment, e.g. ``"field"``, ``"greenhouse"``, ``"lab"``.
    source : str or sequence of str, optional
        Restrict to ``"huggingface"`` or ``"agml"``.
    exclude_unlabeled : bool, default False
        If True, exclude unlabeled datasets.
    exclude_external : bool, default True
        If True, exclude externally hosted (DOI-only) datasets that cannot be
        loaded directly by AgML.
    limit : int, optional
        Maximum number of matching datasets to return.
    catalog_dir : str or Path, optional
        Path to a local ``project-agml.github.io/static/data`` directory (useful
        for offline use or testing).
    catalog_url : str, optional
        Base URL of the deployed AgML data directory.

    Returns
    -------
    list of dict
        Matching top-level dataset metadata dictionaries sorted by name.
    """
    hf_entries = _load_catalog_json("hf_datasets.json", catalog_dir=catalog_dir, catalog_url=catalog_url)
    agml_entries = _load_catalog_json("datasets.json", catalog_dir=catalog_dir, catalog_url=catalog_url)

    # Merge top-level datasets by name (HF entries take precedence where present).
    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in agml_entries:
        if entry.get("parent_dataset") or not entry.get("name"):
            continue
        by_name[entry["name"]] = entry
    for entry in hf_entries:
        if entry.get("parent_dataset") or not entry.get("name"):
            continue
        by_name[entry["name"]] = entry

    needs_taxonomy = any(x is not None for x in (family, genus, species, role, group, crop))
    taxonomy = (
        _load_catalog_json("taxonomy/crop_taxonomy.json", catalog_dir=catalog_dir, catalog_url=catalog_url)
        if needs_taxonomy
        else {}
    )

    tax_filters = {
        "family": set(_as_lower_list(family)),
        "genus": set(_as_lower_list(genus)),
        "species": set(_as_lower_list(species)),
        "role": set(_as_lower_list(role)),
        "group": set(_as_lower_list(group)),
        "crop": set(_as_lower_list(crop)),
    }
    ml_tasks = set(_as_lower_list(ml_task))
    ag_foci = set(_as_lower_list(ag_focus))
    modalities = set(_as_lower_list(sensor_modality))
    platforms = set(_as_lower_list(platform))
    countries = set(_as_lower_list(country))
    environments = set(_as_lower_list(environment))
    sources = set(_as_lower_list(source))

    results: List[Dict[str, Any]] = []
    for name in sorted(by_name.keys()):
        ds = by_name[name]
        if exclude_external and _is_external(ds):
            continue
        if exclude_unlabeled and _is_unlabeled(ds):
            continue
        if sources and str(ds.get("source") or "agml").lower() not in sources:
            continue
        if ml_tasks and str(ds.get("machine_learning_task") or "").lower() not in ml_tasks:
            continue
        if ag_foci and not (ag_foci & set(_normalize_ag_focus(ds.get("agricultural_task")))):
            continue
        if modalities and not (modalities & set(_as_lower_list(ds.get("sensor_modality")))):
            continue
        if platforms and not (platforms & set(_as_lower_list(ds.get("platform")))):
            continue
        if countries:
            ds_locs = set(_as_lower_list(ds.get("country"))) | set(_as_lower_list(ds.get("location")))
            if not (countries & ds_locs):
                continue
        if environments and str(ds.get("environment") or "").lower() not in environments:
            continue
        if needs_taxonomy:
            facets = _dataset_taxonomy_facets(ds, taxonomy)
            if any(req and not (req & facets[k]) for k, req in tax_filters.items()):
                continue
        results.append(ds)
        if limit is not None and len(results) >= limit:
            break

    return results


class DatasetCollection:
    """Container of loaded AgML datasets returned by :func:`load_dataset_collection`."""

    def __init__(
        self,
        loaders: Dict[str, Any],
        metadata: Optional[Dict[str, Dict[str, Any]]] = None,
        failed: Optional[Dict[str, str]] = None,
    ):
        self.loaders: Dict[str, Any] = loaders
        self.metadata: Dict[str, Dict[str, Any]] = metadata or {}
        self.failed: Dict[str, str] = failed or {}

    @property
    def names(self) -> List[str]:
        return list(self.loaders.keys())

    def __len__(self) -> int:
        return len(self.loaders)

    def __contains__(self, name: str) -> bool:
        return name in self.loaders

    def __getitem__(self, name: str) -> Any:
        return self.loaders[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.loaders)

    def items(self) -> Iterable[Tuple[str, Any]]:
        return self.loaders.items()

    def values(self) -> Iterable[Any]:
        return self.loaders.values()

    def summary(self) -> str:
        lines = [f"DatasetCollection({len(self.loaders)} loaded, {len(self.failed)} failed)"]
        for name in self.names:
            meta = self.metadata.get(name, {})
            task = meta.get("machine_learning_task") or "unknown"
            n_img = meta.get("num_images")
            size_str = f", {n_img} images" if n_img is not None else ""
            lines.append(f"  - {name} [{task}{size_str}]")
        for name, err in self.failed.items():
            lines.append(f"  ! {name} (failed: {err})")
        return "\n".join(lines)

    def __repr__(self) -> str:
        return f"DatasetCollection(loaded={len(self.loaders)}, failed={len(self.failed)})"


def _load_single_dataset(
    name: str,
    meta: Optional[Dict[str, Any]] = None,
    *,
    cache_dir: Optional[str] = None,
    allow_noncommercial: bool = False,
    allow_unknown_license: bool = False,
    catalog_dir: Optional[Union[str, Path]] = None,
    catalog_url: Optional[str] = None,
) -> Any:
    """Instantiate the appropriate AgML loader for a single dataset entry."""
    meta = meta or {}
    if _is_external(meta):
        from agml.data.external import load_external_dataset

        return load_external_dataset(
            name,
            allow_noncommercial=allow_noncommercial,
            allow_unknown_license=allow_unknown_license,
            catalog_dir=catalog_dir,
            catalog_url=catalog_url,
        )

    source = str(meta.get("source") or "").lower()
    is_hf = source == "huggingface" or name.startswith("Project-AgML/") or "/" in name
    repo_id = name if "/" in name else f"Project-AgML/{name}"

    if is_hf:
        ml_task = str(meta.get("machine_learning_task") or "").lower()
        if ml_task == "image_text_to_text" or meta.get("dataset_type") == "vlm":
            from agml.data.image_text_to_text_loader import loadImageTextToTextDataset

            configs = meta.get("hf_configs") or []
            config = configs[0] if configs else "default"
            return loadImageTextToTextDataset(repo_id, config=config)

        modality = str(meta.get("sensor_modality") or "").lower()
        if "multispectral" in modality:
            from agml.data.multispectral_hf_loader import MultispectralDataLoader

            return MultispectralDataLoader(repo_id, cache_dir=cache_dir)

        from agml.data.hf_loader import HuggingFaceDataLoader

        return HuggingFaceDataLoader(repo_id, cache_dir=cache_dir)

    from agml.data.loader import AgMLDataLoader

    return AgMLDataLoader(name)


def load_dataset_collection(
    names: Optional[Sequence[str]] = None,
    *,
    family: Optional[Union[str, Sequence[str]]] = None,
    genus: Optional[Union[str, Sequence[str]]] = None,
    species: Optional[Union[str, Sequence[str]]] = None,
    role: Optional[Union[str, Sequence[str]]] = None,
    group: Optional[Union[str, Sequence[str]]] = None,
    crop: Optional[Union[str, Sequence[str]]] = None,
    ml_task: Optional[Union[str, Sequence[str]]] = None,
    ag_focus: Optional[Union[str, Sequence[str]]] = None,
    sensor_modality: Optional[Union[str, Sequence[str]]] = None,
    platform: Optional[Union[str, Sequence[str]]] = None,
    country: Optional[Union[str, Sequence[str]]] = None,
    environment: Optional[Union[str, Sequence[str]]] = None,
    source: Optional[Union[str, Sequence[str]]] = None,
    exclude_unlabeled: bool = True,
    include_external: bool = False,
    allow_noncommercial: bool = False,
    allow_unknown_license: bool = False,
    limit: Optional[int] = None,
    cache_dir: Optional[str] = None,
    on_error: str = "warn",
    catalog_dir: Optional[Union[str, Path]] = None,
    catalog_url: Optional[str] = None,
) -> DatasetCollection:
    """Load multiple AgML datasets by explicit names or by taxonomy/criteria query.

    Parameters
    ----------
    names : sequence of str, optional
        Explicit dataset names or Hugging Face repo IDs (e.g.
        ``["Project-AgML/PlantDoc_classification", ...]``). If omitted, datasets
        are resolved via :func:`query_datasets` using the keyword filters below.
    on_error : {"warn", "raise", "skip"}, default "warn"
        How to handle an individual dataset failing to load.
    cache_dir : str, optional
        Local cache directory passed to Hugging Face loaders.

    Returns
    -------
    DatasetCollection
        Collection mapping each loaded dataset name to its loader instance.
    """
    if on_error not in ("warn", "raise", "skip"):
        raise ValueError(f"on_error must be 'warn', 'raise', or 'skip'; got {on_error!r}")

    records: List[Tuple[str, Dict[str, Any]]] = []
    if names is not None:
        for n in names:
            records.append((n, {}))
    else:
        matched = query_datasets(
            family=family,
            genus=genus,
            species=species,
            role=role,
            group=group,
            crop=crop,
            ml_task=ml_task,
            ag_focus=ag_focus,
            sensor_modality=sensor_modality,
            platform=platform,
            country=country,
            environment=environment,
            source=source,
            exclude_unlabeled=exclude_unlabeled,
            exclude_external=not include_external,
            limit=limit,
            catalog_dir=catalog_dir,
            catalog_url=catalog_url,
        )
        for ds in matched:
            records.append((ds["name"], ds))

    loaders: Dict[str, Any] = {}
    metadata: Dict[str, Dict[str, Any]] = {}
    failed: Dict[str, str] = {}

    for ds_name, meta in records:
        try:
            loaders[ds_name] = _load_single_dataset(
                ds_name,
                meta,
                cache_dir=cache_dir,
                allow_noncommercial=allow_noncommercial,
                allow_unknown_license=allow_unknown_license,
                catalog_dir=catalog_dir,
                catalog_url=catalog_url,
            )
            metadata[ds_name] = meta
        except Exception as exc:
            if on_error == "raise":
                raise
            failed[ds_name] = str(exc)
            if on_error == "warn":
                warnings.warn(f"Failed to load dataset '{ds_name}': {exc}", RuntimeWarning, stacklevel=2)

    return DatasetCollection(loaders=loaders, metadata=metadata, failed=failed)
