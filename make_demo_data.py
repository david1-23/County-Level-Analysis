import argparse
import os

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

COUNTIES = [
    "Mombasa", "Kwale", "Kilifi", "Tana River", "Lamu", "Taita Taveta", "Garissa", "Wajir",
    "Mandera", "Marsabit", "Isiolo", "Meru", "Tharaka Nithi", "Embu", "Kitui", "Machakos",
    "Makueni", "Nyandarua", "Nyeri", "Kirinyaga", "Murang'a", "Kiambu", "Turkana", "West Pokot",
    "Samburu", "Trans Nzoia", "Uasin Gishu", "Elgeyo Marakwet", "Nandi", "Baringo", "Laikipia",
    "Nakuru", "Narok", "Kajiado", "Kericho", "Bomet", "Kakamega", "Vihiga", "Bungoma", "Busia",
    "Siaya", "Kisumu", "Homa Bay", "Migori", "Kisii", "Nyamira", "Nairobi",
]
assert len(COUNTIES) == 47


def make(seed=7):
    rng = np.random.default_rng(seed)
    n = len(COUNTIES)
    poverty = rng.uniform(15, 80, n)
    skilled = (95 - 0.5 * poverty + rng.normal(0, 8, n)).clip(20, 99)
    facilities = rng.uniform(1, 8, n)
    stunting = (12 + 0.2 * poverty - 0.08 * skilled + rng.normal(0, 2.5, n)).clip(2, 45)
    return pd.DataFrame({
        "county": COUNTIES,
        "stunting_pct": stunting.round(1),
        "poverty_pct": poverty.round(1),
        "skilled_birth_pct": skilled.round(1),
        "facility_density": facilities.round(2),
        "data_source": "DEMO_INVENTED",
    })


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(BASE_DIR, "data", "county_data.csv"))
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    make().to_csv(a.out, index=False)
    print(f"Wrote DEMO (invented) data to {a.out}")
