"""Resume the held-out benchmark, verify live paths and regenerate its summaries."""

from experiments import run_heldout, summarize_heldout, time_heldout


if __name__ == "__main__":
    run_heldout.run(workers=8)
    time_heldout.run()
    summarize_heldout.run()
