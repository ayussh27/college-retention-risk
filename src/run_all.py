"""Run the whole pipeline in order:  python -m src.run_all  [--skip-clean] [--fast]

clean -> data dictionary -> baselines -> M1 models -> experiments E1-E5 -> final model and
test set -> figures. The first step needs the raw CSV in Dataset/; pass --skip-clean to reuse
the committed data/processed/cohort.csv. --fast shrinks the grids and repeats (for CI).
"""
import sys

from src import baselines, clean, data_dictionary, experiments, figures, final, models


def main() -> None:
    fast = "--fast" in sys.argv
    steps = [("clean", clean.main), ("data dictionary", data_dictionary.main),
             ("baselines", baselines.main), ("M1 model comparison", lambda: models.main(fast)),
             ("experiments E1-E5", lambda: experiments.main(fast)),
             ("final model and test set", final.main), ("figures", figures.main)]
    if "--skip-clean" in sys.argv:
        steps = steps[1:]
    for name, step in steps:
        print(f"\n=== {name} ===", flush=True)
        step()


if __name__ == "__main__":
    main()
