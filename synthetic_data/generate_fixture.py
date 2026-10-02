"""Generate wholly synthetic inputs without reading operational files."""
from pathlib import Path
import numpy as np
import pandas as pd


def make_fixture(profile="small", seed=20351001):
    rng = np.random.default_rng(seed)
    if profile == "small":
        counts = [32] * 16
    elif profile == "policy":
        counts = [212] * 9 + [213] * 23 + [212] * 75
    else:
        raise ValueError("profile must be small or policy")
    rainfall = rng.gamma(1.5, 7.0, size=len(counts) + 3)
    rows = []
    counter = 0
    for d, count in enumerate(counts):
        day = (pd.Timestamp("2035-01-01") + pd.Timedelta(days=d)).date().isoformat()
        for j in range(count):
            counter += 1
            route = j % 2
            direction = (j // 2) % 2
            weather = [float(rainfall[d + 3 - lag]) for lag in range(4)]
            duration = 1.4 + 0.2 * route + 0.1 * direction + 0.008 * weather[1] + rng.lognormal(-1.3, 0.65)
            rows.append({
                "trip_id": f"SYN_TRIP_{counter:06d}", "local_day": day,
                "route_id": f"SYN_ROUTE_{route}", "route_direction": f"SYN_DIR_{direction}",
                "trip_drive_h": float(duration), "vehicle_id": f"SYN_VEH_{j % 8:02d}",
                "business_flow_type": f"SYN_FLOW_{int(rng.integers(0, 2))}",
                "container_size": f"SYN_SIZE_{int(rng.integers(0, 2))}",
                "MASS_BURDEN_T": float(rng.uniform(10, 30)),
                "W_t": weather[0], "W_t_minus_1": weather[1],
                "W_t_minus_2": weather[2], "W_t_minus_3": weather[3],
            })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    make_fixture().to_csv(Path(__file__).resolve().parent / "synthetic_trip_fixture.csv", index=False)
