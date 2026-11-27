"""
Synthetic data generator for the case study:

  "Does enrolling in an after-school tuition program causally raise
   students' final exam scores?"  (Intermediate / FSc students, Rawalpindi-Islamabad)

The data come from a structural causal model (SCM) that WE write down, so the
true causal effect is known. That lets us check which estimators recover it and
which ones are fooled by confounding, bad controls or a hidden variable.

Causal graph (see dag.png):
  urban        -> parent_edu, log_income, distance_km
  parent_edu   -> log_income, motivation, prior_score, final_score
  log_income   -> prior_score, tuition, final_score
  motivation   -> prior_score, tuition, study_hours, final_score   (hard to measure)
  prior_score  -> tuition, final_score (and modifies the effect size)
  distance_km  -> tuition                                         (instrument)
  female       -> final_score
  tuition      -> study_hours -> final_score                      (mediator)
  tuition      -> final_score                                     (direct effect)
  tuition, final_score -> merit_certificate                       (collider)

Outputs:
  students_observed.csv  - what an analyst would actually see
  students_oracle.csv    - same rows plus both potential outcomes Y(0), Y(1)
                           and the individual effect (never observable in real life)
"""
import numpy as np
import pandas as pd

SEED = 2553
N = 5000


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def simulate(n=N, seed=SEED):
    rng = np.random.default_rng(seed)

    # ---- exogenous background --------------------------------------------
    urban = rng.binomial(1, 0.6, n)
    female = rng.binomial(1, 0.5, n)

    parent_edu = np.clip(np.round(rng.normal(9 + 2.5 * urban, 3)), 0, 18)
    pe_c = parent_edu - 10                      # centred

    log_income = rng.normal(np.log(60) + 0.06 * pe_c + 0.30 * urban, 0.5)
    income_k = np.exp(log_income)               # monthly household income, PKR '000
    li_c = log_income - np.log(60)

    motivation = rng.normal(0.15 * pe_c / 3, 1.0)   # standardised, latent trait

    prior_score = np.clip(
        55 + 5 * motivation + 0.8 * pe_c + 3 * li_c + rng.normal(0, 8, n), 20, 100
    )

    # instrument: distance to the nearest tuition academy (depends only on urban)
    distance_km = np.where(urban == 1, rng.gamma(2, 1.5, n), rng.gamma(2, 4.0, n))

    # ---- treatment assignment (self-selection) ----------------------------
    logit = (
        -0.2
        + 0.8 * motivation
        + 0.9 * li_c
        + 0.04 * pe_c
        - 0.02 * (prior_score - 55)   # weaker students seek help a bit more
        - 0.18 * distance_km
    )
    p_tuition = sigmoid(logit)
    tuition = rng.binomial(1, p_tuition)

    # ---- mediator: weekly self-study hours, both potential values ---------
    e_h = rng.normal(0, 2, n)
    hours0 = np.clip(6 + 1.5 * motivation + e_h, 0, None)
    hours1 = np.clip(6 + 3 + 1.5 * motivation + e_h, 0, None)
    study_hours = np.where(tuition == 1, hours1, hours0)

    # ---- outcome: both potential outcomes ----------------------------------
    tau_direct = 4 + 0.10 * (60 - prior_score)   # weaker students gain more
    e_y = rng.normal(0, 6, n)
    base = (
        10 + 0.65 * prior_score + 4 * motivation + 0.5 * pe_c
        + 1.5 * li_c + 1.0 * female + e_y
    )
    y0 = np.clip(base + 0.7 * hours0, 0, 100)
    y1 = np.clip(base + 0.7 * hours1 + tau_direct, 0, 100)
    final_score = np.where(tuition == 1, y1, y0)

    # ---- collider: academy awards a merit certificate ----------------------
    merit_certificate = rng.binomial(
        1, sigmoid(-3 + 1.5 * tuition + 0.12 * (final_score - 60))
    )

    observed = pd.DataFrame({
        "student_id": np.arange(1, n + 1),
        "urban": urban,
        "female": female,
        "parent_edu_years": parent_edu.astype(int),
        "family_income_k": income_k.round(1),
        "motivation_score": motivation.round(3),
        "prior_score": prior_score.round(1),
        "distance_km": distance_km.round(2),
        "tuition": tuition,
        "study_hours": study_hours.round(1),
        "final_score": final_score.round(1),
        "merit_certificate": merit_certificate,
    })

    oracle = observed.copy()
    oracle["propensity_true"] = p_tuition.round(4)
    oracle["Y0"] = y0.round(2)
    oracle["Y1"] = y1.round(2)
    oracle["individual_effect"] = (y1 - y0).round(2)
    oracle["direct_effect"] = np.clip(tau_direct, None, None).round(2)
    return observed, oracle


if __name__ == "__main__":
    obs, orc = simulate()
    obs.to_csv("students_observed.csv", index=False)
    orc.to_csv("students_oracle.csv", index=False)
    ite = orc["Y1"] - orc["Y0"]
    print(f"rows: {len(obs)}   enrolled: {obs.tuition.mean():.1%}")
    print(f"true ATE = {ite.mean():.2f}   true ATT = {ite[obs.tuition == 1].mean():.2f}")
    print(f"naive difference = "
          f"{obs.final_score[obs.tuition == 1].mean() - obs.final_score[obs.tuition == 0].mean():.2f}")
    print(obs.describe().T.round(2))
