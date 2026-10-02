from pathlib import Path
import unittest
import pandas as pd

class PublicFixtureTests(unittest.TestCase):
    def test_fixture_is_explicitly_synthetic(self):
        p = Path(__file__).resolve().parents[1] / "synthetic_data" / "synthetic_trip_fixture.csv"
        df = pd.read_csv(p)
        self.assertGreater(len(df), 0)
        self.assertTrue(df["trip_id"].astype(str).str.startswith("SYN_TRIP_").all())
        self.assertTrue(df["vehicle_id"].astype(str).str.startswith("SYN_VEH_").all())
        self.assertTrue(df["route_id"].astype(str).str.startswith("SYN_ROUTE_").all())
        self.assertFalse(df.duplicated(["trip_id"]).any())

if __name__ == "__main__":
    unittest.main()
