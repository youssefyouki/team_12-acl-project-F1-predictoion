"""
Download the Kaggle F1 dataset and copy the CSVs the project reads into data/.

    python scripts/download_data.py            # needs: pip install kagglehub

The repository already contains the CSVs the code needs (everything except the
17 MB lap_times.csv, which nothing reads), so a fresh clone works without this.
Run it only to refresh the data. Source:
https://www.kaggle.com/datasets/rohanrao/formula-1-world-championship-1950-2020
"""
import os
import shutil

NEEDED = ["circuits", "constructor_standings", "constructors", "driver_standings", "drivers",
          "qualifying", "races", "results", "sprint_results", "status", "seasons",
          "pit_stops", "constructor_results"]


def main():
    import kagglehub
    src = kagglehub.dataset_download("rohanrao/formula-1-world-championship-1950-2020")
    dst = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
    os.makedirs(dst, exist_ok=True)
    for name in NEEDED:
        shutil.copy(os.path.join(src, name + ".csv"), os.path.join(dst, name + ".csv"))
        print("copied", name + ".csv")


if __name__ == "__main__":
    main()
