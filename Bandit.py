

from abc import ABC, abstractmethod
from pathlib import Path
import logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


try:
    from loguru import logger  # type: ignore
except Exception:  # pragma: no cover
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
    logger = logging.getLogger(__name__)


class Bandit(ABC):
    """Abstract base class for bandit algorithms."""

    @abstractmethod
    def __init__(self, p):
        pass

    @abstractmethod
    def __repr__(self):
        pass

    @abstractmethod
    def pull(self):
        pass

    @abstractmethod
    def update(self):
        pass

    @abstractmethod
    def experiment(self):
        pass

    @abstractmethod
    def report(self):
        pass


class EpsilonGreedy(Bandit):
    """Epsilon-Greedy bandit with decaying epsilon = 1/t."""

    def __init__(self, p, n_trials=20000, seed=42):
        self.p = np.array(p, dtype=float)
        self.n_bandits = len(p)
        self.n_trials = n_trials
        self.algorithm_name = "EpsilonGreedy"
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.counts = np.zeros(self.n_bandits, dtype=int)
        self.estimates = np.zeros(self.n_bandits, dtype=float)

        self.instant_rewards = []
        self.cumulative_rewards = []
        self.cumulative_regret = []
        self.bandit_history = []
        self.best_arm_history = []

        self.total_reward = 0.0
        self.total_regret = 0.0
        self.best_true_reward = float(np.max(self.p))

    def __repr__(self):
        return (
            f"{self.algorithm_name}(bandits={self.p.tolist()}, "
            f"trials={self.n_trials}, seed={self.seed})"
        )

    def pull(self, bandit_index):
        """Sample reward from selected bandit using Gaussian rewards."""
        return self.rng.normal(loc=self.p[bandit_index], scale=1.0)

    def update(self, bandit_index, reward):
        """Update empirical estimate and tracking histories."""
        self.counts[bandit_index] += 1
        n = self.counts[bandit_index]
        self.estimates[bandit_index] += (reward - self.estimates[bandit_index]) / n

        self.total_reward += reward
        self.total_regret += self.best_true_reward - self.p[bandit_index]

        self.instant_rewards.append(reward)
        self.cumulative_rewards.append(self.total_reward)
        self.cumulative_regret.append(self.total_regret)
        self.bandit_history.append(int(bandit_index))
        self.best_arm_history.append(int(np.argmax(self.estimates)))

    def experiment(self):
        """Run Epsilon-Greedy for n_trials."""
        for t in range(1, self.n_trials + 1):
            epsilon = 1 / t

            if self.rng.random() < epsilon:
                bandit_index = self.rng.integers(self.n_bandits)
            else:
                bandit_index = int(np.argmax(self.estimates))

            reward = self.pull(bandit_index)
            self.update(bandit_index, reward)

    def get_results_df(self):
        """Return experiment rewards in required CSV format."""
        return pd.DataFrame(
            {
                "Bandit": self.bandit_history,
                "Reward": self.instant_rewards,
                "Algorithm": [self.algorithm_name] * len(self.bandit_history),
            }
        )

    def report(self):
        """Log cumulative reward and regret."""
        logger.info(f"{self.algorithm_name} cumulative reward: {self.total_reward:.2f}")
        logger.info(f"{self.algorithm_name} cumulative regret: {self.total_regret:.2f}")
        logger.info(f"{self.algorithm_name} final estimated values: {np.round(self.estimates, 4)}")
        logger.info(f"{self.algorithm_name} bandit pulls: {self.counts.tolist()}")


class ThompsonSampling(Bandit):
    """Thompson Sampling for Gaussian rewards with known precision."""

    def __init__(self, p, n_trials=20000, precision=1.0, prior_mean=0.0, prior_precision=1.0, seed=42):
        self.p = np.array(p, dtype=float)
        self.n_bandits = len(p)
        self.n_trials = n_trials
        self.algorithm_name = "ThompsonSampling"
        self.precision = float(precision)
        self.prior_mean = float(prior_mean)
        self.prior_precision = float(prior_precision)
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.posterior_mean = np.full(self.n_bandits, self.prior_mean, dtype=float)
        self.posterior_precision = np.full(self.n_bandits, self.prior_precision, dtype=float)
        self.counts = np.zeros(self.n_bandits, dtype=int)

        self.instant_rewards = []
        self.cumulative_rewards = []
        self.cumulative_regret = []
        self.bandit_history = []
        self.best_arm_history = []

        self.total_reward = 0.0
        self.total_regret = 0.0
        self.best_true_reward = float(np.max(self.p))

    def __repr__(self):
        return (
            f"{self.algorithm_name}(bandits={self.p.tolist()}, trials={self.n_trials}, "
            f"precision={self.precision}, prior_mean={self.prior_mean}, "
            f"prior_precision={self.prior_precision}, seed={self.seed})"
        )

    def pull(self, bandit_index):
        """Sample reward from selected bandit using Gaussian rewards."""
        return self.rng.normal(loc=self.p[bandit_index], scale=1.0)

    def update(self, bandit_index, reward):
        """Update Gaussian posterior under known precision."""
        old_precision = self.posterior_precision[bandit_index]
        old_mean = self.posterior_mean[bandit_index]

        new_precision = old_precision + self.precision
        new_mean = (old_precision * old_mean + self.precision * reward) / new_precision

        self.posterior_precision[bandit_index] = new_precision
        self.posterior_mean[bandit_index] = new_mean
        self.counts[bandit_index] += 1

        self.total_reward += reward
        self.total_regret += self.best_true_reward - self.p[bandit_index]

        self.instant_rewards.append(reward)
        self.cumulative_rewards.append(self.total_reward)
        self.cumulative_regret.append(self.total_regret)
        self.bandit_history.append(int(bandit_index))
        self.best_arm_history.append(int(np.argmax(self.posterior_mean)))

    def experiment(self):
        """Run Thompson Sampling for n_trials."""
        for _ in range(self.n_trials):
            sampled_means = self.rng.normal(
                loc=self.posterior_mean,
                scale=1 / np.sqrt(self.posterior_precision),
            )
            bandit_index = int(np.argmax(sampled_means))
            reward = self.pull(bandit_index)
            self.update(bandit_index, reward)

    def get_results_df(self):
        """Return experiment rewards in required CSV format."""
        return pd.DataFrame(
            {
                "Bandit": self.bandit_history,
                "Reward": self.instant_rewards,
                "Algorithm": [self.algorithm_name] * len(self.bandit_history),
            }
        )

    def report(self):
        """Log cumulative reward and regret."""
        logger.info(f"{self.algorithm_name} cumulative reward: {self.total_reward:.2f}")
        logger.info(f"{self.algorithm_name} cumulative regret: {self.total_regret:.2f}")
        logger.info(f"{self.algorithm_name} posterior means: {np.round(self.posterior_mean, 4)}")
        logger.info(f"{self.algorithm_name} bandit pulls: {self.counts.tolist()}")


class Visualization:
    """Create all required plots for the experiment."""

    @staticmethod
    def _running_best_arm_rate(best_arm_history, optimal_arm, window=500):
        best_choices = (np.array(best_arm_history) == optimal_arm).astype(float)
        return pd.Series(best_choices).rolling(window=window, min_periods=1).mean().to_numpy()

    def plot1(self, algorithm, save_dir="outputs"):
        """Visualize learning process for one algorithm.

        The learning process is shown as the rolling probability that the algorithm
        believes/selects the optimal arm.
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        optimal_arm = int(np.argmax(algorithm.p))
        running_rate = self._running_best_arm_rate(algorithm.best_arm_history, optimal_arm)

        plt.figure(figsize=(10, 5))
        plt.plot(running_rate)
        plt.xlabel("Trials")
        plt.ylabel("Rolling optimal-arm belief rate")
        plt.title(f"Learning Process - {algorithm.algorithm_name}")
        plt.tight_layout()
        plt.savefig(save_dir / f"learning_process_{algorithm.algorithm_name}.png", dpi=300)
        plt.close()

    def plot_cumulative_rewards(self, eg, ts, save_dir="outputs"):
        """Visualize cumulative reward comparison."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(10, 5))
        plt.plot(eg.cumulative_rewards, label="Epsilon Greedy")
        plt.plot(ts.cumulative_rewards, label="Thompson Sampling")
        plt.xlabel("Trials")
        plt.ylabel("Cumulative Reward")
        plt.title("Cumulative Reward Comparison")
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_dir / "cumulative_rewards_comparison.png", dpi=300)
        plt.close()

    def plot_cumulative_regret(self, eg, ts, save_dir="outputs"):
        """Visualize cumulative regret comparison."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        plt.figure(figsize=(10, 5))
        plt.plot(eg.cumulative_regret, label="Epsilon Greedy")
        plt.plot(ts.cumulative_regret, label="Thompson Sampling")
        plt.xlabel("Trials")
        plt.ylabel("Cumulative Regret")
        plt.title("Cumulative Regret Comparison")
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_dir / "cumulative_regret_comparison.png", dpi=300)
        plt.close()


def save_combined_rewards_csv(eg, ts, filename="rewards.csv"):
    """Store rewards from both algorithms in a single CSV file."""
    combined_df = pd.concat([eg.get_results_df(), ts.get_results_df()], ignore_index=True)
    combined_df.to_csv(filename, index=False)
    logger.info(f"Saved rewards to {filename}")
    return combined_df


if __name__ == "__main__":
    bandit_rewards = [1, 2, 3, 4]
    n_trials = 20000

    eg = EpsilonGreedy(p=bandit_rewards, n_trials=n_trials, seed=42)
    eg.experiment()
    eg.report()

    ts = ThompsonSampling(
        p=bandit_rewards,
        n_trials=n_trials,
        precision=1.0,
        prior_mean=0.0,
        prior_precision=1.0,
        seed=42,
    )
    ts.experiment()
    ts.report()

    save_combined_rewards_csv(eg, ts, filename="rewards.csv")

    vis = Visualization()
    vis.plot1(eg)
    vis.plot1(ts)
    vis.plot_cumulative_rewards(eg, ts)
    vis.plot_cumulative_regret(eg, ts)

    logger.info("Experiment completed successfully.")
