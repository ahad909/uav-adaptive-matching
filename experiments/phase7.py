"""Resume the five live ablations and regenerate all exploratory comparisons."""

from experiments import summarize_ablation, time_ablation


if __name__ == "__main__":
    time_ablation.run()
    summarize_ablation.run()
