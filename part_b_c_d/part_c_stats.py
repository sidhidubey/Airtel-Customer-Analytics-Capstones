
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "clean"
OUT = ROOT / "outputs"
OUT.mkdir(exist_ok=True)

tickets = pd.read_csv(DATA / "tickets.csv")
agents = pd.read_csv(DATA / "agents.csv")
closed = tickets.loc[tickets["resolution_hours"].notna()].copy()
values = closed["resolution_hours"].to_numpy(dtype=float)
population_mean = float(values.mean())
population_sd = float(values.std(ddof=0))

# Descriptive statistics
desc = {
    "n": len(values),
    "mean": population_mean,
    "median": float(np.median(values)),
    "std_sample": float(values.std(ddof=1)),
    "std_population": population_sd,
    "skew": float(pd.Series(values).skew()),
    "q1": float(np.quantile(values, 0.25)),
    "q3": float(np.quantile(values, 0.75)),
}
pd.DataFrame([{"metric": k, "value": v} for k, v in desc.items()]).to_csv(OUT/"descriptives.csv", index=False)

q1, q3 = np.quantile(values, [0.25, 0.75])
iqr = q3-q1
outlier_rows = [
    {"method":"IQR", "parameter":1.0, "count":int((values > q3+1.0*iqr).sum())},
    {"method":"IQR", "parameter":1.5, "count":int((values > q3+1.5*iqr).sum())},
    {"method":"IQR", "parameter":3.0, "count":int((values > q3+3.0*iqr).sum())},
    {"method":"z-score", "parameter":3, "count":int((np.abs((values-population_mean)/population_sd)>3).sum())},
]
pd.DataFrame(outlier_rows).to_csv(OUT/"outliers.csv", index=False)

# Sampling designs
population_city = closed["city"].value_counts(normalize=True)
srs = closed.sample(400, random_state=7)
strat = closed.groupby("city", group_keys=False).sample(frac=400/len(closed), random_state=7)
convenience = closed.sort_values(["city", "ticket_id"]).head(400)
sampling_rows = []
for name, sample in [("srs",srs),("stratified",strat),("convenience",convenience)]:
    sample_city = sample["city"].value_counts(normalize=True)
    city_tvd = 0.5 * sum(abs(float(sample_city.get(c,0))-float(population_city.get(c,0))) for c in set(population_city.index)|set(sample_city.index))
    sampling_rows.append({"method":name,"n":len(sample),"mean_error":abs(float(sample.resolution_hours.mean())-population_mean),"city_tvd":city_tvd})
pd.DataFrame(sampling_rows).to_csv(OUT/"sampling.csv", index=False)

# CLT simulation
rng = np.random.default_rng(42)
means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
emp_sd = float(means.std(ddof=1))
theoretical_se = population_sd / np.sqrt(50)
clt = {
    "empirical_sd_of_means": emp_sd,
    "theoretical_se": float(theoretical_se),
    "ratio": float(emp_sd/theoretical_se),
    "skew_of_means": float(pd.Series(means).skew()),
    "skew_of_population": float(pd.Series(values).skew()),
}
(OUT/"clt.json").write_text(json.dumps(clt, indent=2)+"\n")

# Hypothesis tests
def one_sample_t(x, mu):
    n=len(x); mean=float(np.mean(x)); sd=float(np.std(x, ddof=1))
    return (mean-mu)/(sd/np.sqrt(n)), n-1
def two_sample_equal_df_t(x, y):
    n1,n2=len(x),len(y)
    s1=np.var(x,ddof=1); s2=np.var(y,ddof=1)
    return (np.mean(x)-np.mean(y))/np.sqrt(s1/n1+s2/n2), n1+n2-2

t1,df1=one_sample_t(values,24)
p1=2*stats.t.sf(abs(t1),df1)

created = pd.to_datetime(closed["created_at"])
weekday = closed.loc[created.dt.day_of_week < 5, "resolution_hours"].to_numpy(float)
weekend = closed.loc[created.dt.day_of_week >= 5, "resolution_hours"].to_numpy(float)
t2,df2=two_sample_equal_df_t(weekday,weekend)
p2=2*stats.t.sf(abs(t2),df2)

diff=(agents["hours_before"]-agents["hours_after"]).to_numpy(float)
t3,df3=one_sample_t(diff,0)
p3=2*stats.t.sf(abs(t3),df3)

metros=["Bengaluru","Delhi","Hyderabad","Mumbai"]
groups=[closed.loc[closed.city==c,"resolution_hours"].to_numpy(float) for c in metros]
f4,p4=stats.f_oneway(*groups)
df4=len(groups)-1

cont=pd.crosstab(closed.loc[closed.city.isin(metros),"city"], closed.loc[closed.city.isin(metros),"channel"]).reindex(metros, fill_value=0)
chi5,p5,df5,_=stats.chi2_contingency(cont, correction=False)

tests=[
    {"test_id":"T1","description":"One-sample t-test: mean closed-ticket resolution time vs 24 hours","statistic":t1,"df":df1,"p_value":p1},
    {"test_id":"T2","description":"Independent two-sample t-test: weekday vs weekend mean resolution time","statistic":t2,"df":df2,"p_value":p2},
    {"test_id":"T3","description":"Paired t-test: agent hours_before minus hours_after","statistic":t3,"df":df3,"p_value":p3},
    {"test_id":"T4","description":"One-way ANOVA: four metro-city mean resolution times","statistic":f4,"df":df4,"p_value":p4},
    {"test_id":"T5","description":"Chi-square independence: metro city and support channel","statistic":chi5,"df":df5,"p_value":p5},
]
for row in tests:
    row["decision"]="reject_H0" if row["p_value"] < 0.05 else "fail_to_reject_H0"
pd.DataFrame(tests, columns=["test_id","description","statistic","df","p_value","decision"]).to_csv(OUT/"hypothesis_tests.csv",index=False)

# Confidence intervals
ci_rows=[]
for city in metros:
    x=closed.loc[closed.city==city,"resolution_hours"].to_numpy(float)
    n=len(x); m=float(x.mean()); se=float(x.std(ddof=1)/np.sqrt(n))
    crit=stats.t.ppf(0.975,n-1)
    ci_rows.append({"city":city,"n":n,"mean":m,"ci_low":m-crit*se,"ci_high":m+crit*se})
pd.DataFrame(ci_rows).to_csv(OUT/"confidence_intervals.csv",index=False)

# Simulated Type I error and power
err_rows=[]
for true_mean, n in [(24,40),(28,40),(24,160),(28,160)]:
    rng=np.random.default_rng(11)
    shifted=values+(true_mean-population_mean)
    crit=stats.t.ppf(0.975,n-1)
    rejects=0
    for _ in range(2000):
        sample=rng.choice(shifted,size=n,replace=True)
        t=(sample.mean()-24)/(sample.std(ddof=1)/np.sqrt(n))
        rejects += abs(t)>crit
    err_rows.append({"true_mean":true_mean,"sample_size":n,"rejection_rate":rejects/2000})
pd.DataFrame(err_rows).to_csv(OUT/"error_rates.csv",index=False)
