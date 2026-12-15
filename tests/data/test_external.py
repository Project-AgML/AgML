import unittest
from pathlib import Path
from unittest import mock

from agml.data.external import (
    ExternalDatasetHandle,
    _check_license_compliance,
    load_external_dataset,
    resolve_repository_files,
)

CATALOG_DIR = Path(__file__).resolve().parents[3] / "project-agml.github.io" / "static" / "data"


class TestExternalLoader(unittest.TestCase):
    def test_license_gates(self):
        # Permissive licenses pass silently
        _check_license_compliance("cc-by-4.0")
        _check_license_compliance("cc0-1.0")
        _check_license_compliance("mit")

        # Non-commercial requires opt-in
        with self.assertRaises(PermissionError):
            _check_license_compliance("cc-by-nc-4.0")
        _check_license_compliance("cc-by-nc-4.0", allow_noncommercial=True)

        # Unknown requires opt-in
        with self.assertRaises(PermissionError):
            _check_license_compliance("unknown")
        with self.assertWarns(RuntimeWarning):
            _check_license_compliance("unknown", allow_unknown_license=True)

    def test_resolve_zenodo_manifest(self):
        fake_rec = {
            "files": [
                {"key": "images.zip", "size": 12345, "links": {"self": "https://zenodo.org/api/files/1/images.zip"}},
                {"key": "labels.csv", "size": 500, "links": {"self": "https://zenodo.org/api/files/1/labels.csv"}},
            ],
            "metadata": {"license": {"id": "cc-by-4.0"}, "description": "<p>Test dataset</p>"},
        }
        with mock.patch("agml.data.external._http_json", return_value=fake_rec):
            manifest = resolve_repository_files("https://doi.org/10.5281/zenodo.15307612")
            self.assertEqual(manifest["host"], "zenodo")
            self.assertEqual(manifest["total_bytes"], 12845)
            self.assertEqual(len(manifest["files"]), 2)
            self.assertEqual(manifest["license"], "cc-by-4.0")

    @unittest.skipUnless(CATALOG_DIR.exists(), "Local website catalog data not present")
    def test_dry_run_from_catalog(self):
        fake_manifest = {
            "host": "zenodo",
            "resolved_url": "https://doi.org/10.5281/zenodo.12345",
            "files": [{"name": "data.csv", "size": 100, "download_url": "https://example.org/data.csv"}],
            "total_bytes": 100,
            "license": "cc-by-4.0",
            "description": "Demo",
        }
        with mock.patch("agml.data.external.resolve_repository_files", return_value=fake_manifest):
            handle = load_external_dataset(
                "potato_leaf_hyperspectral",
                dry_run=True,
                catalog_dir=CATALOG_DIR,
            )
            self.assertIsInstance(handle, ExternalDatasetHandle)
            self.assertEqual(handle.name, "potato_leaf_hyperspectral")
            self.assertEqual(handle.manifest["total_bytes"], 100)


if __name__ == "__main__":
    unittest.main()
