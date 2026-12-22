"""Fit a small Titanic model and emit a Kaggle submission CSV."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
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
    model = make_pipeline(transform, LogisticRegression(max_iter=1000))
    x, y = features(train), train["Survived"]
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(model, x, y, cv=cv, scoring="accuracy")
    print("Local CV:", ", ".join(f"{s:.2%}" for s in scores), f"| mean {scores.mean():.2%}")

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
