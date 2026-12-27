"""Estimate a top-four finish using only the table after eleven games."""
import argparse
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

FEATURES = ["Points", "GoalDifference", "Goals_For"]


def prepare(frame):
    df = frame.copy()
    df["Season"] = df.Season.astype(str)
    df["Team"] = df.Team.str.strip()
    for season, table in df.groupby("Season"):
        if (len(table) != 18 or table.Team.nunique() != 18
                or not table.Played.eq(11).all()
                or any(set(table[c]) != set(range(1, 19))
                       for c in ["Position", "Final_Position"])):
            raise ValueError(f"Check clubs, games and ranks in {season}")
    df["GoalDifference"] = df.Goals_For - df.Goals_Against
    df["qualified"] = df.Final_Position.le(4).astype(int)
    return df.sort_values(["Season", "Position"])


def evaluate(frame, warmup=5):
    """Expand training by one season after each held-out prediction."""
    df = prepare(frame)
    seasons = sorted(df.Season.unique())
    if not 1 <= warmup < len(seasons):
        raise ValueError("Reserve at least one season for testing")
    scores = []
    for season in seasons[warmup:]:
        train = df[df.Season < season]
        test = df[df.Season == season].copy()
        model = make_pipeline(StandardScaler(), LogisticRegression())
        model.fit(train[FEATURES], train.qualified)
        p = model.predict_proba(test[FEATURES])[:, 1]
        test["probability"] = p
        y = test.qualified
        scores.append(dict(
            season=season, training_seasons=train.Season.nunique(),
            standings_hits=y.iloc[:4].sum(),
            model_hits=test.nlargest(4, "probability").qualified.sum(),
            brier=brier_score_loss(y, p),
            prior_brier=brier_score_loss(y, [4 / 18] * len(y)),
            auc=roc_auc_score(y, p)))
    return pd.DataFrame(scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv")
    parser.add_argument("--out")
    args = parser.parse_args()
    result = evaluate(pd.read_csv(args.csv))
    print(result.round(4).to_string(index=False))
    print(result.mean(numeric_only=True).round(4))
    if args.out:
        result.to_csv(args.out, index=False, float_format="%.6f")
