# %% [markdown]
# # Does after-school tuition raise exam scores? A causal inference case study
#
# **Course:** Advanced Statistics  **Data:** synthetic, generated from a known causal model (`generate_data.py`)
#
# The four papers we read apply the same idea in different fields:
#
# | Paper | Treatment → outcome | Main problem | Tools used |
# |---|---|---|---|
# | Rossi, *Causal Inference in Marketing* | advertising / price → sales | targeted ads are confounded with demand | experiments, IV, propensity scores, panel data, RD |
# | Sitokonstantinou et al., *Causal ML for Sustainable Agriculture* | farm practice → yield | weather, soil, farmer choice confound | causal graph, ATE/CATE, DML, refutation tests |
# | Chadbourne & Eisty, *Causality in Software Engineering* | code change → failure | mostly informal causal graphs for root-cause localisation | causal graphs, interventions |
# | Luo et al., *Causal Inference for Recommendation* | exposure → click/rating | popularity & selection bias | backdoor adjustment, IPS, doubly robust, IV, mediation |
#
# We apply the same workflow to **education**:
#
# > **Causal question:** What is the average effect of enrolling in an after-school tuition program on a student's final exam score (out of 100)?
#
# Why this is a real causal problem and not a prediction problem: students *choose* tuition.
# Motivated students from richer, more educated families enrol more often, and those same
# students would score higher anyway. A simple comparison of tuition vs no-tuition students
# mixes the program's effect with who chose it (the same selection problem Rossi describes for
# Heckman's job-training studies).
#
# Because we generated the data ourselves, we know the true answer and can grade each method.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingRegressor, GradientBoostingClassifier
from sklearn.model_selection import KFold
from linearmodels.iv import IV2SLS

BLUE, ORANGE, AQUA, YELLOW, RED, GREY = "#257de0", "#f47230", "#00b894", "#f2a600", "#ec4647", "#666666"
plt.rcParams.update({
    "figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#999999", "axes.labelcolor": "#191919", "xtick.color": GREY,
    "ytick.color": GREY, "axes.grid": True, "grid.color": "#ececec", "font.size": 10,
})

df = pd.read_csv("students_observed.csv")
oracle = pd.read_csv("students_oracle.csv")
df["log_income"] = np.log(df.family_income_k)

TRUE_ATE = (oracle.Y1 - oracle.Y0).mean()
TRUE_DIRECT = oracle.direct_effect.mean()
print(f"n = {len(df)}, enrolled in tuition: {df.tuition.mean():.1%}")
print(f"TRUE average treatment effect (ATE): {TRUE_ATE:.2f} marks")
df.head()

# %% [markdown]
# ## 1. The causal graph (DAG)
#
# ![DAG](dag.png)
#
# | Role | Variable | What to do with it |
# |---|---|---|
# | Treatment *T* | `tuition` (0/1) | — |
# | Outcome *Y* | `final_score` | — |
# | Confounders | `parent_edu_years`, `log_income`, `prior_score`, `motivation_score` | **adjust** (they open backdoor paths T ← X → Y) |
# | Instrument | `distance_km` | affects tuition only; usable when a confounder is hidden |
# | Mediator | `study_hours` | **don't adjust** if you want the total effect |
# | Collider | `merit_certificate` | **never adjust**, it opens a spurious path |
# | Outcome-only cause | `female` | optional, reduces noise |
#
# **Backdoor criterion** (Luo et al., Definition 2): the set {parent education, income, prior score, motivation}
# blocks every backdoor path from tuition to final score, and contains no descendant of tuition.
# So E[Y | do(T)] = Σ_x E[Y | T, x] P(x).
#
# **Assumptions:** (1) the DAG is correct, (2) no other unmeasured confounders,
# (3) overlap: every type of student has some chance of both enrolling and not enrolling,
# (4) SUTVA: one student's tuition doesn't change another's score.

# %% [markdown]
# ## 2. Exploring the data: why the naive comparison is wrong

# %%
conf = ["parent_edu_years", "log_income", "prior_score", "motivation_score"]
tab = df.groupby("tuition")[conf + ["study_hours", "final_score"]].mean().T
tab.columns = ["No tuition", "Tuition"]
tab["Std. mean diff"] = [
    (df.loc[df.tuition == 1, c].mean() - df.loc[df.tuition == 0, c].mean()) / df[c].std()
    for c in tab.index
]
tab.round(2)

# %% [markdown]
# Tuition students start out ahead on every confounder: more motivated, richer, more educated parents.
# The naive gap in final scores therefore overstates the program's effect.

# %% [markdown]
# ## 3. Estimating the effect, six ways
#
# Each estimator corresponds to a method from the readings.

# %%
results = []
def add(name, est, se, note):
    results.append({"method": name, "estimate": est, "se": se,
                    "lo": est - 1.96 * se, "hi": est + 1.96 * se, "note": note})

# (a) Naive difference in means
m = smf.ols("final_score ~ tuition", df).fit(cov_type="HC1")
add("Naive difference", m.params.tuition, m.bse.tuition, "ignores confounding")

# (b) Regression adjustment, backdoor set (Lin estimator: interactions with centred covariates -> ATE)
d = df.copy()
for c in conf:
    d[c + "_c"] = d[c] - d[c].mean()
rhs = " + ".join(f"{c}_c" for c in conf)
inter = " + ".join(f"tuition:{c}_c" for c in conf)
m = smf.ols(f"final_score ~ tuition + {rhs} + {inter} + female", d).fit(cov_type="HC1")
add("Regression adjustment (backdoor set)", m.params.tuition, m.bse.tuition, "correct adjustment set")

# (c) Bad control: mediator
m = smf.ols(f"final_score ~ tuition + {' + '.join(conf)} + female + study_hours", df).fit(cov_type="HC1")
add("Adjusting for study hours (mediator)", m.params.tuition, m.bse.tuition, "estimates direct effect only")

# (d) Bad control: collider
m = smf.ols(f"final_score ~ tuition + {' + '.join(conf)} + female + merit_certificate", df).fit(cov_type="HC1")
add("Adjusting for merit certificate (collider)", m.params.tuition, m.bse.tuition, "collider bias")

# %% [markdown]
# ### Propensity score and inverse probability weighting (IPW)
# The propensity score e(x) = P(T=1 | x). Weighting tuition students by 1/e(x) and others by 1/(1−e(x))
# builds a pseudo-population in which tuition is unrelated to the confounders (the same IPS idea
# recommender systems use for exposure bias).

# %%
X = df[conf + ["female"]].values
ps_model = LogisticRegression(max_iter=1000).fit(X, df.tuition)
df["ps"] = ps_model.predict_proba(X)[:, 1]
T, Y, e = df.tuition.values, df.final_score.values, df.ps.values

def ipw(T, Y, e):
    w1, w0 = T / e, (1 - T) / (1 - e)
    return (w1 * Y).sum() / w1.sum() - (w0 * Y).sum() / w0.sum()

rng = np.random.default_rng(0)
def bootstrap(fn, B=300):
    n = len(df); out = []
    for _ in range(B):
        i = rng.integers(0, n, n)
        out.append(fn(i))
    return np.std(out)

def ipw_boot(i):
    sub = df.iloc[i]
    p = LogisticRegression(max_iter=1000).fit(sub[conf + ["female"]].values, sub.tuition).predict_proba(sub[conf + ["female"]].values)[:, 1]
    return ipw(sub.tuition.values, sub.final_score.values, p)

add("Inverse probability weighting", ipw(T, Y, e), bootstrap(ipw_boot), "propensity score")

# %%
fig, ax = plt.subplots(figsize=(7, 3.2))
bins = np.linspace(0, 1, 41)
ax.hist(df.ps[df.tuition == 0], bins, color=BLUE, alpha=0.75, label="No tuition", edgecolor="white", linewidth=0.5)
ax.hist(df.ps[df.tuition == 1], bins, color=ORANGE, alpha=0.75, label="Tuition", edgecolor="white", linewidth=0.5)
ax.set_xlabel("Estimated propensity score P(tuition | X)"); ax.set_ylabel("Students")
ax.set_title("Overlap check: both groups cover the same range of propensity scores", loc="left", fontsize=10)
ax.legend(frameon=False)
plt.tight_layout(); plt.savefig("fig_overlap.png", dpi=160); plt.show()

# %%
# Covariate balance before / after weighting (standardised mean differences)
w = np.where(T == 1, 1 / e, 1 / (1 - e))
def smd(col, weights=None):
    x = df[col].values
    wt = np.ones_like(x) if weights is None else weights
    m1 = np.average(x[T == 1], weights=wt[T == 1]); m0 = np.average(x[T == 0], weights=wt[T == 0])
    return (m1 - m0) / x.std()
bal = pd.DataFrame({"before": [smd(c) for c in conf], "after IPW": [smd(c, w) for c in conf]}, index=conf)
fig, ax = plt.subplots(figsize=(7, 3.3))
ypos = np.arange(len(conf))
ax.scatter(bal.before, ypos, s=60, color=ORANGE, label="Before weighting", zorder=3)
ax.scatter(bal["after IPW"], ypos, s=60, color=BLUE, label="After IPW", zorder=3)
ax.axvline(0.1, color=GREY, ls=":", lw=1); ax.axvline(-0.1, color=GREY, ls=":", lw=1); ax.axvline(0, color="#999", lw=1)
ax.set_yticks(ypos); ax.set_yticklabels(["Parent education", "log income", "Prior score", "Motivation"])
ax.set_xlabel("Standardised mean difference (tuition − no tuition)")
ax.set_title("Balance: |SMD| < 0.1 after weighting means groups are comparable", loc="left", fontsize=10)
ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.55, -0.28))
plt.tight_layout(); plt.savefig("fig_balance.png", dpi=160); plt.show()
bal.round(3)

# %% [markdown]
# ### Doubly robust estimation with machine learning (AIPW / double ML)
# Fits an outcome model *and* a propensity model with gradient boosting, using 5-fold cross-fitting.
# The estimate is consistent if either model is right (Luo et al., doubly robust; Sitokonstantinou et al., DML).

# %%
def aipw(data, covs, seed=1):
    Xa = data[covs].values; Ta = data.tuition.values; Ya = data.final_score.values
    mu0 = np.zeros(len(data)); mu1 = np.zeros(len(data)); ea = np.zeros(len(data))
    for tr, te in KFold(5, shuffle=True, random_state=seed).split(Xa):
        g = GradientBoostingRegressor(max_depth=3, n_estimators=200, learning_rate=0.05, random_state=seed)
        g.fit(np.c_[Xa[tr], Ta[tr]], Ya[tr])
        mu0[te] = g.predict(np.c_[Xa[te], np.zeros(len(te))])
        mu1[te] = g.predict(np.c_[Xa[te], np.ones(len(te))])
        c = GradientBoostingClassifier(max_depth=2, n_estimators=200, learning_rate=0.05, random_state=seed)
        c.fit(Xa[tr], Ta[tr]); ea[te] = c.predict_proba(Xa[te])[:, 1]
    ea = np.clip(ea, 0.02, 0.98)
    psi = mu1 - mu0 + Ta * (Ya - mu1) / ea - (1 - Ta) * (Ya - mu0) / (1 - ea)
    return psi.mean(), psi.std() / np.sqrt(len(psi)), psi

est, se, psi = aipw(df, conf + ["female"])
add("Doubly robust ML (AIPW, cross-fitted)", est, se, "ML + propensity")

# %% [markdown]
# ## 4. When a confounder is hidden: instrumental variables
#
# In real life, `motivation` is rarely measured. Drop it and see what happens. Adjustment methods
# can no longer block the path tuition ← motivation → score.
#
# **Instrument:** distance to the nearest academy. It is valid if (i) it changes enrolment (relevance),
# (ii) it affects scores only through enrolment (exclusion), and (iii) it is independent of
# motivation given urban/rural (Rossi, Section 5). We control for `urban` because urban students
# live closer *and* have richer families.

# %%
obs_conf = ["parent_edu_years", "log_income", "prior_score"]
m = smf.ols(f"final_score ~ tuition + {' + '.join(obs_conf)} + female + urban", df).fit(cov_type="HC1")
add("Regression, motivation hidden", m.params.tuition, m.bse.tuition, "omitted confounder")
est_h, se_h, _ = aipw(df, obs_conf + ["female", "urban"])
add("Doubly robust ML, motivation hidden", est_h, se_h, "omitted confounder")

fs = smf.ols(f"tuition ~ distance_km + {' + '.join(obs_conf)} + female + urban", df).fit(cov_type="HC1")
print(f"First stage: each extra km lowers enrolment probability by {-fs.params.distance_km*100:.1f} points, "
      f"F = {fs.tvalues.distance_km**2:.0f} (rule of thumb: > 10 = strong instrument)")

iv = IV2SLS.from_formula(
    f"final_score ~ 1 + {' + '.join(obs_conf)} + female + urban + [tuition ~ distance_km]", df
).fit(cov_type="robust")
add("Instrumental variable (2SLS), motivation hidden", iv.params.tuition, iv.std_errors.tuition, "distance as instrument")
print(iv.summary.tables[1])

# %% [markdown]
# ## 5. Results: which methods recover the truth?

# %%
res = pd.DataFrame(results)
res["bias"] = res.estimate - TRUE_ATE
display_res = res[["method", "estimate", "se", "lo", "hi", "bias", "note"]].round(2)
display_res

# %%
fig, ax = plt.subplots(figsize=(8.5, 4.6))
ok = res.lo.le(TRUE_ATE) & res.hi.ge(TRUE_ATE)
yy = np.arange(len(res))[::-1]
for y, (_, r), good in zip(yy, res.iterrows(), ok):
    col = BLUE if good else ORANGE
    ax.plot([r.lo, r.hi], [y, y], color=col, lw=2, solid_capstyle="round")
    ax.scatter(r.estimate, y, s=55, color=col, zorder=3, edgecolor="white", linewidth=1.5)
    ax.text(r.hi + 0.25, y, f"{r.estimate:.1f}", va="center", fontsize=9, color="#191919", zorder=4,
            bbox=dict(facecolor="white", edgecolor="none", pad=1))
ax.axvline(TRUE_ATE, color="#191919", lw=1.2, ls="--")
ax.text(TRUE_ATE, len(res) - 0.35, f" true ATE = {TRUE_ATE:.1f}", fontsize=9, va="bottom")
ax.set_yticks(yy); ax.set_yticklabels(res.method)
ax.set_xlabel("Estimated effect of tuition on final score (marks, 95% CI)")
ax.scatter([], [], color=BLUE, label="CI covers the truth"); ax.scatter([], [], color=ORANGE, label="Misses the truth")
ax.legend(frameon=False, loc="lower right"); ax.grid(axis="y", visible=False)
ax.set_ylim(-0.7, len(res) + 0.2)
plt.tight_layout(); plt.savefig("fig_estimates.png", dpi=160); plt.show()

# %% [markdown]
# **Reading the chart**
# * The naive comparison roughly doubles the true effect: selection bias.
# * Regression adjustment, IPW and doubly robust ML all land near the truth once the full backdoor set is included.
# * Controlling for **study hours** removes the part of the effect that works through extra studying, so it gives
#   the *direct* effect (true value ≈ 4.4), not the total.
# * Controlling for the **merit certificate** (a collider) biases the estimate even though it "looks like" a useful control.
# * With motivation hidden, regression and ML are biased upward again; IV with distance gets back near the truth,
#   at the cost of a much wider confidence interval (the usual IV price that Rossi warns about).
#   Strictly, IV estimates the effect for *compliers* (students whose enrolment depends on distance), a LATE,
#   which need not equal the ATE when effects differ across students.

# %% [markdown]
# ## 6. Who benefits most? Heterogeneous effects (CATE)
# Like the agriculture paper's question "how does the effect vary across regions", we ask how the effect varies
# with a student's prior score. Regressing the doubly-robust pseudo-outcomes on prior-score bands gives the CATE.

# %%
df["psi"] = psi
df["prior_band"] = pd.cut(df.prior_score, [0, 40, 45, 50, 55, 60, 65, 70, 100])
oracle["prior_band"] = df.prior_band
cate = df.groupby("prior_band", observed=True).agg(est=("psi", "mean"), se=("psi", lambda s: s.std() / np.sqrt(len(s))), n=("psi", "size"))
cate["truth"] = oracle.assign(ite=oracle.Y1 - oracle.Y0).groupby("prior_band", observed=True).ite.mean()
mid = [b.mid for b in cate.index]
labels = ["<40", "40–45", "45–50", "50–55", "55–60", "60–65", "65–70", "70+"]

fig, ax = plt.subplots(figsize=(7.5, 3.6))
ax.fill_between(mid, cate.est - 1.96 * cate.se, cate.est + 1.96 * cate.se, color=BLUE, alpha=0.15, lw=0)
ax.plot(mid, cate.est, color=BLUE, lw=2, marker="o", ms=6, label="Estimated (doubly robust)")
ax.plot(mid, cate.truth, color="#191919", lw=1.5, ls="--", marker="s", ms=5, label="True effect")
ax.set_xticks(mid); ax.set_xticklabels(labels)
ax.set_xlabel("Prior score band"); ax.set_ylabel("Effect of tuition (marks)")
ax.set_title("Weaker students gain more from tuition", loc="left", fontsize=10)
ax.legend(frameon=False)
plt.tight_layout(); plt.savefig("fig_cate.png", dpi=160); plt.show()
cate.round(2)

# %% [markdown]
# ## 7. Robustness / refutation tests
# The agriculture paper recommends stress-testing the estimate:
# * **Placebo treatment**: shuffle the tuition column. The "effect" should vanish.
# * **Random common cause**: add a pure-noise covariate. The estimate should not move.
# * **Placebo outcome**: use a pre-treatment variable (prior score) as the outcome. Tuition cannot cause the past, so the effect should be ≈ 0.

# %%
base_est = res.loc[res.method.str.startswith("Doubly robust ML (AIPW"), "estimate"].item()
d1 = df.copy(); d1["tuition"] = np.random.default_rng(7).permutation(d1.tuition)
pl, pl_se, _ = aipw(d1, conf + ["female"])
d2 = df.copy(); d2["noise"] = np.random.default_rng(8).normal(size=len(d2))
rc, rc_se, _ = aipw(d2, conf + ["female", "noise"])
po = smf.ols("prior_score ~ tuition + parent_edu_years + log_income + motivation_score + female", df).fit(cov_type="HC1")
pd.DataFrame({
    "test": ["Original estimate", "Placebo treatment (shuffled)", "Add random common cause", "Placebo outcome: prior score"],
    "estimate": [base_est, pl, rc, po.params.tuition],
    "expected": ["≈ %.1f" % TRUE_ATE, "≈ 0", "≈ unchanged", "≈ 0 only if model is right*"],
}).round(2)

# %% [markdown]
# \*The placebo-outcome test is not zero here, and that is informative: in our DAG tuition *depends on* prior score,
# so regressing prior score on tuition picks up selection, not causation. It is a reminder that every
# test needs to be read against the graph.

# %% [markdown]
# ## 8. Conclusions
# 1. Students who take tuition score about 13 marks higher, but only about half of that gap is caused by tuition.
#    The rest is selection: more motivated, better-off students enrol.
# 2. With the correct adjustment set (from the DAG), regression, IPW and doubly robust ML all recover the true effect.
# 3. Choosing controls by the graph matters: adjusting for a mediator or a collider gives wrong answers.
# 4. If a key confounder is unmeasured, adjustment fails; a credible instrument (distance) can rescue the estimate,
#    with less precision.
# 5. The effect is larger for weaker students, which would matter for targeting scholarships.
#
# **Limitations.** The data are simulated, so the DAG is correct by construction. With real data the DAG
# is an assumption and should be defended with domain knowledge, tested with refutation checks, and, where
# possible, compared with a randomised pilot (e.g. randomly offering fee waivers, which would itself be a strong instrument).
