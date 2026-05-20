"""
Synthetic Telecom Customer Churn Dataset Generator.
Generates a realistic, imbalanced dataset mimicking real-world churn patterns.
"""

import numpy as np
import pandas as pd
from pathlib import Path


def generate_churn_dataset(n_samples: int = 5000, random_state: int = 42) -> pd.DataFrame:
    """
    Generate a synthetic telecom customer churn dataset.

    Features engineered to reflect real business logic:
    - Higher tenure → less likely to churn
    - High monthly charges + low support calls → more likely to churn
    - Month-to-month contracts → much higher churn rate
    - Senior citizens → marginally higher churn
    """
    np.random.seed(random_state)

    # --- Demographics ---
    gender = np.random.choice(["Male", "Female"], size=n_samples)
    senior_citizen = np.random.choice([0, 1], size=n_samples, p=[0.84, 0.16])
    partner = np.random.choice(["Yes", "No"], size=n_samples, p=[0.48, 0.52])
    dependents = np.random.choice(["Yes", "No"], size=n_samples, p=[0.30, 0.70])

    # --- Account Info ---
    tenure = np.random.randint(1, 73, size=n_samples)  # months
    contract = np.random.choice(
        ["Month-to-month", "One year", "Two year"],
        size=n_samples,
        p=[0.55, 0.24, 0.21],
    )
    paperless_billing = np.random.choice(["Yes", "No"], size=n_samples, p=[0.59, 0.41])
    payment_method = np.random.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n_samples,
        p=[0.34, 0.23, 0.22, 0.21],
    )

    # --- Services ---
    phone_service = np.random.choice(["Yes", "No"], size=n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == "Yes",
        np.random.choice(["Yes", "No"], size=n_samples, p=[0.42, 0.58]),
        "No phone service",
    )
    internet_service = np.random.choice(
        ["DSL", "Fiber optic", "No"], size=n_samples, p=[0.34, 0.44, 0.22]
    )
    online_security = np.where(
        internet_service != "No",
        np.random.choice(["Yes", "No"], size=n_samples, p=[0.29, 0.71]),
        "No internet service",
    )
    online_backup = np.where(
        internet_service != "No",
        np.random.choice(["Yes", "No"], size=n_samples, p=[0.34, 0.66]),
        "No internet service",
    )
    device_protection = np.where(
        internet_service != "No",
        np.random.choice(["Yes", "No"], size=n_samples, p=[0.34, 0.66]),
        "No internet service",
    )
    tech_support = np.where(
        internet_service != "No",
        np.random.choice(["Yes", "No"], size=n_samples, p=[0.29, 0.71]),
        "No internet service",
    )
    streaming_tv = np.where(
        internet_service != "No",
        np.random.choice(["Yes", "No"], size=n_samples, p=[0.38, 0.62]),
        "No internet service",
    )
    streaming_movies = np.where(
        internet_service != "No",
        np.random.choice(["Yes", "No"], size=n_samples, p=[0.39, 0.61]),
        "No internet service",
    )

    # --- Financials ---
    monthly_charges = np.round(np.random.uniform(18, 120, size=n_samples), 2)
    total_charges = np.round(monthly_charges * tenure + np.random.normal(0, 50, n_samples), 2)
    total_charges = np.clip(total_charges, 18, None)

    # --- Support Interactions ---
    num_support_calls = np.random.poisson(lam=1.5, size=n_samples)

    # --- Churn Label (engineered with business logic) ---
    churn_prob = np.zeros(n_samples)
    churn_prob += np.where(contract == "Month-to-month", 0.25, 0.0)
    churn_prob += np.where(contract == "One year", 0.05, 0.0)
    churn_prob += np.where(internet_service == "Fiber optic", 0.10, 0.0)
    churn_prob += np.where(online_security == "No", 0.08, 0.0)
    churn_prob += np.where(tech_support == "No", 0.06, 0.0)
    churn_prob += np.where(payment_method == "Electronic check", 0.07, 0.0)
    churn_prob += np.where(senior_citizen == 1, 0.05, 0.0)
    churn_prob -= tenure * 0.003  # longer tenure → less churn
    churn_prob += (monthly_charges - 65) * 0.001  # higher charges → more churn
    churn_prob = np.clip(churn_prob, 0.02, 0.90)
    churn = np.random.binomial(1, churn_prob).astype(str)
    churn = np.where(churn == "1", "Yes", "No")

    df = pd.DataFrame(
        {
            "customer_id": [f"CUST-{i:05d}" for i in range(1, n_samples + 1)],
            "gender": gender,
            "senior_citizen": senior_citizen,
            "partner": partner,
            "dependents": dependents,
            "tenure": tenure,
            "phone_service": phone_service,
            "multiple_lines": multiple_lines,
            "internet_service": internet_service,
            "online_security": online_security,
            "online_backup": online_backup,
            "device_protection": device_protection,
            "tech_support": tech_support,
            "streaming_tv": streaming_tv,
            "streaming_movies": streaming_movies,
            "contract": contract,
            "paperless_billing": paperless_billing,
            "payment_method": payment_method,
            "monthly_charges": monthly_charges,
            "total_charges": total_charges,
            "num_support_calls": num_support_calls,
            "churn": churn,
        }
    )

    return df


if __name__ == "__main__":
    output_path = Path(__file__).parent.parent.parent / "data" / "raw"
    output_path.mkdir(parents=True, exist_ok=True)
    df = generate_churn_dataset(n_samples=5000)
    df.to_csv(output_path / "churn_raw.csv", index=False)
    print(f"✅ Dataset generated: {len(df)} rows | Churn rate: {(df['churn']=='Yes').mean():.1%}")
    print(df.head())
