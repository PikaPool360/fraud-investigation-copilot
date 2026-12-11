"""Run the whole offline pipeline: data -> features -> model -> cases.

Usage:  python -m src.pipeline
"""
import sqlite3
import time

from . import config as cfg
from .detect import build_cases, save, train_and_score
from .features import build_features
from .generate_data import generate


def main():
    t0 = time.time()
    print("1/4 Generating synthetic banking data ...")
    print("    ", generate())

    with sqlite3.connect(cfg.DB_PATH) as conn:
        print("2/4 Building features with SQL window functions ...")
        df = build_features(conn)

        print("3/4 Training model and scoring payments ...")
        scored, metrics = train_and_score(df)
        print(f"     PR-AUC on unseen test month: {metrics['pr_auc']}")
        for name, m in metrics["comparison"].items():
            print(f"     {name:42s} precision={m['precision']:.2f} recall={m['recall']:.2f} alerts={m['alerts']}")

        print("4/4 Grouping alerts into cases ...")
        cases, alerts = build_cases(scored, metrics["threshold"])
        save(conn, scored, cases, alerts)
        print(f"     {len(cases)} cases ({int(cases.ground_truth_fraud.sum())} truly fraud) "
              f"from {len(alerts)} flagged payments")

    print(f"Done in {time.time() - t0:.0f}s. Start the app with:  streamlit run app.py")


if __name__ == "__main__":
    main()
