"""Customer churn model: reproducible script. Run: python churn_model.py"""
import pandas as pd, numpy as np, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score, roc_curve, confusion_matrix, accuracy_score

SEED = 42
df = pd.read_csv("customer_churn_model_v2.csv")
y = (df.Churn == "Yes").astype(int)
X = df.drop(columns=["CustomerID", "Churn"])
cat = ["Region", "SubscriptionType", "ContractType", "PaymentMethod", "AutoPay"]
num = [c for c in X.columns if c not in cat]

# Step 2: stratified 80/20 split (before any fitting, so no leakage)
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

# Step 1: One-Hot + MinMax, fitted on training data only (inside the pipeline)
prep = lambda: ColumnTransformer([("oh", OneHotEncoder(drop="first"), cat), ("mm", MinMaxScaler(), num)])
models = {
    "Logistic Regression": Pipeline([("p", prep()), ("m", LogisticRegression(max_iter=1000, random_state=SEED))]),
    "Random Forest": Pipeline([("p", prep()), ("m", RandomForestClassifier(n_estimators=300, min_samples_leaf=5, random_state=SEED))]),
}
res, probs = {}, {}
plt.figure(figsize=(5, 4))
for n, m in models.items():
    m.fit(Xtr, ytr); p = m.predict_proba(Xte)[:, 1]; pr = (p >= .5).astype(int); probs[n] = p
    res[n] = dict(accuracy=accuracy_score(yte, pr), precision=precision_score(yte, pr), recall=recall_score(yte, pr),
                  f1=f1_score(yte, pr), roc_auc=roc_auc_score(yte, p), confusion=confusion_matrix(yte, pr).tolist())
    f, t, _ = roc_curve(yte, p); plt.plot(f, t, label=f"{n} (AUC={res[n]['roc_auc']:.3f})")
plt.plot([0, 1], [0, 1], "k--", lw=.8); plt.xlabel("False positive rate"); plt.ylabel("True positive rate")
plt.title("ROC curves (20% test set)"); plt.legend(loc="lower right"); plt.tight_layout(); plt.savefig("roc_curve.png", dpi=150)

best = max(res, key=lambda k: res[k]["roc_auc"])
# Feature importance / coefficients for the report
names = models[best].named_steps["p"].get_feature_names_out()
est = models[best].named_steps["m"]
imp = est.coef_[0] if best == "Logistic Regression" else est.feature_importances_
top = sorted(zip(names, imp), key=lambda x: -abs(x[1]))[:8]

# Step 5: churn risk scores for every customer (split column shows which were held out)
allp = models[best].predict_proba(X)[:, 1]
out = pd.DataFrame({"CustomerID": df.CustomerID, "ChurnRiskScore": allp.round(4),
                    "RiskBand": pd.cut(allp, [-1, .33, .66, 2], labels=["Low", "Medium", "High"]),
                    "PredictedChurn": (allp >= .5).astype(int), "ActualChurn": y, "Split": np.where(df.index.isin(Xte.index), "test", "train")})
out.sort_values("ChurnRiskScore", ascending=False).to_csv("churn_risk_scores.csv", index=False)
json.dump(dict(best=best, results=res, top=[(a, float(b)) for a, b in top], n_train=len(Xtr), n_test=len(Xte), base=float(y.mean())), open("metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1)); print("best:", best, top)
