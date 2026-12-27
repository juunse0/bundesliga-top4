"""Run python test_forecast.py for an entirely synthetic demonstration."""
import random
import unittest

import pandas as pd

from forecast import evaluate, prepare


def example():
    rng = random.Random(23)
    records = []
    for season in range(2016, 2026):
        order = sorted(range(1, 19), key=lambda rank: rank + rng.gauss(0, 4))
        for rank in range(1, 19):
            records.append(dict(Team=f"Club {rank}", Season=str(season),
                                Position=rank, Played=11, Points=27-rank,
                                Goals_For=rng.randint(12, 32)-rank//2,
                                Goals_Against=rng.randint(5, 15)+rank//2,
                                Final_Position=order.index(rank)+1))
    return pd.DataFrame(records)


class ForecastTests(unittest.TestCase):
    def test_missing_club(self):
        with self.assertRaises(ValueError):
            prepare(example().iloc[1:])

    def test_future_results(self):
        data = example()
        original = evaluate(data)
        self.assertEqual(original.training_seasons.tolist(), [5, 6, 7, 8, 9])
        last = data.Season == "2025"
        data.loc[last, "Final_Position"] = 19 - data.loc[last, "Final_Position"]
        pd.testing.assert_frame_equal(original.iloc[:-1], evaluate(data).iloc[:-1])

    def test_shuffled_rows(self):
        data = example()
        pd.testing.assert_frame_equal(evaluate(data), evaluate(data.sample(frac=1, random_state=4)))


if __name__ == "__main__":
    print("Synthetic demo only")
    print(evaluate(example()).round(3).to_string(index=False))
    unittest.main()
