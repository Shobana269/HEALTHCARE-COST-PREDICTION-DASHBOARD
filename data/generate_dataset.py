from pathlib import Path
import numpy as np
import pandas as pd
SCOPES_AND_REGIONS = [
    ("india", "south_india", 220.0),
    ("india", "north_india", 340.0),
    ("india", "west_india", 420.0),
    ("india", "east_india", 120.0),
    ("india", "northeast_india", 80.0),
    ("india", "central_india", 0.0),
    ("worldwide", "global_average", 550.0),
]

def generate_healthcare_dataset(rows: int = 1500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    # Core demographic & risk columns matching medical-cost schemas
    age = rng.integers(18, 66, size=rows)
    sex = rng.choice(["female", "male"], size=rows, p=[0.5, 0.5])
    bmi = np.clip(rng.normal(loc=30.2, scale=6.1, size=rows), 16.0, 52.0).round(2)
    children = rng.choice([0, 1, 2, 3, 4, 5], size=rows, p=[0.42, 0.25, 0.18, 0.10, 0.03, 0.02])
    smoker = rng.choice(["no", "yes"], size=rows, p=[0.79, 0.21])
    picks = rng.integers(0, len(SCOPES_AND_REGIONS), size=rows)
    scope = np.array([SCOPES_AND_REGIONS[i][0] for i in picks])
    region = np.array([SCOPES_AND_REGIONS[i][1] for i in picks])
    region_offset = np.array([SCOPES_AND_REGIONS[i][2] for i in picks])
    smoker_flag = (smoker == "yes").astype(float)

    # Realistic non-linear expenditure drivers + interaction effect
    base_cost = 1800.0
    age_effect = age * 245.0
    children_effect = children * 510.0
    bmi_effect = np.maximum(bmi - 24.0, 0.0) * 180.0
    smoker_effect = smoker_flag * 16500.0
    smoker_bmi_interaction = smoker_flag * np.maximum(bmi - 25.0, 0.0) * 780.0
    noise = rng.normal(loc=0.0, scale=1450.0, size=rows)

    charges = np.clip(
        base_cost
        + age_effect
        + children_effect
        + bmi_effect
        + smoker_effect
        + smoker_bmi_interaction
        + region_offset
        + noise,
        1100.0,
        None,
    ).round(2)

    df = pd.DataFrame({
    "age": age,
    "sex": sex,
    "bmi": bmi,
    "children": children,
    "smoker": smoker,
    "scope": scope,
    "region": region,
    "charges": charges.round(2),
})

    # Inject controlled duplicates & missing values so Phase 3 cleaning is genuinely tested
    dup_rows = df.sample(n=15, random_state=seed)
    df = pd.concat([df, dup_rows], ignore_index=True)
    missing_idx = rng.choice(df.index, size=12, replace=False)
    df.loc[missing_idx[:6], "bmi"] = np.nan
    df.loc[missing_idx[6:], "region"] = np.nan

    return df


if __name__ == "__main__":
    out_path = Path("data/insurance_synthetic.csv")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    dataset = generate_healthcare_dataset()
    dataset.to_csv(out_path, index=False)
    print(f"Generated {len(dataset)} rows at {out_path}")