"""Compare ten Hibiscus configurations and emit a Kaggle submission CSV."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.svm import SVC
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["Age", "Fare", "FamilySize"]
CAT = ["Sex", "Pclass", "Embarked", "Title"]

def features(df):
    x = df[["Age", "Fare", "Sex", "Pclass", "Embarked"]].copy()
    x["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    title = df["Name"].str.extract(r",\s*([^.]*)\.", expand=False).str.strip()
    x["Title"] = title.where(title.isin(["Mr", "Mrs", "Miss", "Master"]), "Other")
    return x

def candidates():
    for c in (0.3, 1.0, 3.0):
        yield f"logistic/C={c}", LogisticRegression(C=c, max_iter=1000)
    for depth in (4, 6, 8):
        yield f"random-forest/depth={depth}", RandomForestClassifier(
            n_estimators=250, max_depth=depth, min_samples_leaf=3, random_state=42)
    for depth in (5, 8):
        yield f"extra-trees/depth={depth}", ExtraTreesClassifier(
            n_estimators=250, max_depth=depth, min_samples_leaf=3, random_state=42)
    yield "gradient-boosting/depth=2", GradientBoostingClassifier(
        n_estimators=120, max_depth=2, learning_rate=0.05, random_state=42)
    yield "rbf-svm/C=2", SVC(C=2.0)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("titanic-submission.csv"))
    args = parser.parse_args()
    train = pd.read_csv(args.data / "train.csv")
    test = pd.read_csv(args.data / "test.csv")
    assert len(train) == 891 and train["PassengerId"].is_unique
    assert sorted(test["PassengerId"]) == list(range(892, 1310))
    assert "Survived" not in test and set(train["Survived"]) == {0, 1}

    transform = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUM),
        ("cat", make_pipeline(SimpleImputer(strategy="most_frequent"),
                              OneHotEncoder(handle_unknown="ignore")), CAT),
    ])
    x, y = features(train), train["Survived"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for i, (label, classifier) in enumerate(candidates(), start=1):
        pipeline = make_pipeline(transform, classifier)
        scores = cross_val_score(pipeline, x, y, cv=cv, scoring="accuracy")
        mean = float(scores.mean())
        rows.append((mean, label, pipeline))
        print(f"{i:02d} | {label:28s} | {mean:.4%} | "
              + ", ".join(f"{value:.2%}" for value in scores), flush=True)
    assert len(rows) == 10
    mean, label, model = max(rows, key=lambda row: row[0])
    print(f"Selected: {label} ({mean:.4%} exploratory CV)")
    model.fit(x, y)
    result = pd.DataFrame({"PassengerId": test["PassengerId"],
                           "Survived": model.predict(features(test)).astype(int)})
    assert list(result) == ["PassengerId", "Survived"]
    assert len(result) == 418 and result["PassengerId"].is_unique
    assert result["PassengerId"].equals(test["PassengerId"])
    assert result["Survived"].isin([0, 1]).all()
    result.to_csv(args.out, index=False)
    print(f"{len(result)} predictions written to {args.out}")

if __name__ == "__main__":
    main()
