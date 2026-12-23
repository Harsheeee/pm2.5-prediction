"""Write a two-column CSV to stdout from an hourly Bihar history file."""
import argparse
import sys

import pandas as pd

from forecast import forecast
from neural import nowcast


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", help="Local IST timestamps and 468 station columns")
    parser.add_argument("issue", type=pd.Timestamp, help="11:00 for today or 12:00 for tomorrow")
    args = parser.parse_args()
    if args.issue.tzinfo is not None or args.issue.hour not in (11, 12):
        parser.error("Use local IST without a timezone offset at 11:00 or 12:00")
    if args.issue < pd.Timestamp("2024-11-30 12:00"):
        parser.error("The shipped models were trained through November 30 noon")
    data = pd.read_csv(args.history, index_col="timestamp", parse_dates=True)
    if not data.index.is_unique or not data.index.is_monotonic_increasing:
        parser.error("Expected unique, sorted hourly timestamps")
    fn = nowcast if args.issue.hour == 11 else forecast
    prediction = fn(data.loc[:args.issue], args.issue)
    prediction.rename_axis("sensor_id").rename("pm25").to_csv(sys.stdout)


if __name__ == "__main__":
    main()
