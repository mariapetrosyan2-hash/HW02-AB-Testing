A/B Testing with Epsilon-Greedy and Thompson Sampling

In this project, I worked with a simple A/B testing setup where there are four advertisement options (bandits), each with a different average reward. The goal is to understand how different algorithms learn to pick the best option over time.

The true rewards of the bandits are: [1, 2, 3, 4] and each algorithm runs for 20,000 trials.


I implemented two approaches:
1. Epsilon-Greedy
Uses a decaying exploration rate: 
ϵ=1/t
At the beginning, it explores more
Over time, it mostly chooses the best-known option

2. Thompson Sampling
    1. Assumes rewards follow a Gaussian distribution
    2. Uses a known precision
    3. Samples from posterior distributions to decide which bandit to pull

Both classes inherit from the abstract Bandit class (as required).

The code:
1. Runs both algorithms on the same bandit setup
2. Tracks rewards and regret over time

Saves all rewards into a CSV file:
Bandit, Reward, Algorithm

Plots:
1. learning process for each algorithm
2. cumulative reward comparison
3. cumulative regret comparison
4. Prints total reward and regret using logging


How to run
1. Install dependencies:
pip install -r requirements.txt

2. Run:
python bandit_ab_testing.py
Output

3. After running the script:

rewards.csv — contains all collected rewards
outputs/ folder with plots:
learning curves
reward comparison
regret comparison
Observations

In this setup, Thompson Sampling performs better than Epsilon-Greedy.
It finds the best bandit (reward = 4) faster and avoids wasting too many trials on weaker options.

Epsilon-Greedy improves over time, but its exploration strategy is less efficient.

Possible improvements (Bonus)
If I were to extend this project, I would:
1. run multiple simulations and average results
2. separate plotting into another file
3. add command-line arguments for flexibility
4. reuse common logic inside the base class
5. add other tests

