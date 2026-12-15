import unittest
from pathlib import Path
from unittest import mock

from agml.data.collection import DatasetCollection, load_dataset_collection, query_datasets


CATALOG_DIR = Path(__file__).resolve().parents[3] / "project-agml.github.io" / "static" / "data"


@unittest.skipUnless(CATALOG_DIR.exists(), "Local website catalog data not present")
class TestDatasetCollection(unittest.TestCase):
    def test_query_by_family_and_task(self):
        sol_cls = query_datasets(
            family="Solanaceae",
            ml_task="image_classification",
            sensor_modality="rgb",
            catalog_dir=CATALOG_DIR,
        )
        self.assertGreater(len(sol_cls), 5)
        for ds in sol_cls:
            self.assertEqual(ds["machine_learning_task"], "image_classification")
            self.assertIn("rgb", str(ds.get("sensor_modality", "")).lower())

    def test_query_by_role_and_ag_focus(self):
        weeds = query_datasets(
            role="weed",
            ag_focus="weeds",
            ml_task="object_detection",
            catalog_dir=CATALOG_DIR,
        )
        self.assertGreater(len(weeds), 0)
        for ds in weeds:
            self.assertEqual(ds["machine_learning_task"], "object_detection")

    def test_query_by_use_group_and_limit(self):
        cereals = query_datasets(
            group="cereals",
            limit=3,
            catalog_dir=CATALOG_DIR,
        )
        self.assertEqual(len(cereals), 3)

    def test_load_dataset_collection_with_mock_loader(self):
        with mock.patch("agml.data.collection._load_single_dataset", side_effect=lambda name, meta=None, **kw: f"MOCK:{name}"):
            col = load_dataset_collection(
                family="Solanaceae",
                ml_task="object_detection",
                limit=4,
                catalog_dir=CATALOG_DIR,
            )
            self.assertIsInstance(col, DatasetCollection)
            self.assertGreater(len(col), 0)
            self.assertLessEqual(len(col), 4)
            for name, loader in col.items():
                self.assertEqual(loader, f"MOCK:{name}")
            self.assertIn("DatasetCollection(", col.summary())

    def test_load_explicit_names_on_error_skip(self):
        def fake_load(name, meta=None, **kw):
            if "bad" in name:
                raise RuntimeError("boom")
            return f"OK:{name}"

        with mock.patch("agml.data.collection._load_single_dataset", side_effect=fake_load):
            col = load_dataset_collection(
                ["Project-AgML/good_ds", "Project-AgML/bad_ds"],
                on_error="skip",
            )
            self.assertEqual(col.names, ["Project-AgML/good_ds"])
            self.assertIn("Project-AgML/bad_ds", col.failed)


if __name__ == "__main__":
    unittest.main()
