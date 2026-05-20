# Assignment 1: RL Fundamentals

**Due:** End of Day 2  
**Points:** 100  
**Estimated Time:** 4-6 hours

## Overview

This assignment will help you solidify your understanding of core RL concepts by implementing them from scratch on simple problems.

## Part 1: GridWorld with Value Iteration (30 points)

### Problem Description

Implement value iteration to solve a 5x5 GridWorld environment.

**Environment Setup:**
- Grid: 5x5
- Start state: (0, 0)
- Goal state: (4, 4) [reward: +10]
- Obstacle states: [(2, 2), (3, 2)] [reward: -10]
- Actions: Up, Down, Left, Right
- Transition: Deterministic (you always move where you intend)
- Discount factor γ = 0.9

### Tasks

1. **Implement the GridWorld environment** (10 points)
   ```python
   class GridWorld:
       def __init__(self, size=5):
           # TODO: Initialize grid
           pass
       
       def step(self, state, action):
           # TODO: Return next_state, reward, done
           pass
       
       def get_possible_actions(self, state):
           # TODO: Return valid actions
           pass
   ```

2. **Implement Value Iteration** (15 points)
   ```python
   def value_iteration(env, gamma=0.9, theta=1e-6):
       """
       Args:
           env: GridWorld environment
           gamma: Discount factor
           theta: Convergence threshold
       
       Returns:
           V: Value function (dict mapping state -> value)
           policy: Optimal policy (dict mapping state -> action)
       """
       # TODO: Implement value iteration algorithm
       pass
   ```

3. **Visualize Results** (5 points)
   - Plot the value function as a heatmap
   - Visualize the optimal policy with arrows
   - Print the number of iterations to convergence

### Expected Output

```
Iteration 1: Max delta = 10.0
Iteration 2: Max delta = 9.0
...
Converged after 42 iterations

Value Function:
[[ 5.31  5.90  6.56  7.29  8.10]
 [ 5.90  6.56  7.29  8.10  9.00]
 [ 6.56  7.29  0.00  0.00  10.00]
 [ 7.29  8.10  9.00  10.00  10.00]
 [ 8.10  9.00  10.00  10.00  10.00]]
```

## Part 2: Policy Gradient on CartPole (40 points)

### Problem Description

Implement the REINFORCE algorithm (vanilla policy gradient) to solve CartPole-v1.

### Tasks

1. **Implement Policy Network** (10 points)
   ```python
   import torch
   import torch.nn as nn
   
   class PolicyNetwork(nn.Module):
       def __init__(self, state_dim, action_dim, hidden_dim=128):
           super().__init__()
           # TODO: Define network architecture
           # Suggested: 2-3 layer MLP
           pass
       
       def forward(self, state):
           # TODO: Return action probabilities
           pass
       
       def sample_action(self, state):
           # TODO: Sample action from policy
           pass
   ```

2. **Implement REINFORCE Algorithm** (20 points)
   ```python
   def reinforce(env, policy_net, optimizer, num_episodes=1000):
       """
       Train policy using REINFORCE algorithm.
       
       Args:
           env: Gymnasium environment
           policy_net: Policy network
           optimizer: PyTorch optimizer
           num_episodes: Number of training episodes
       """
       returns = []
       
       for episode in range(num_episodes):
           # TODO: Collect trajectory
           states, actions, rewards = [], [], []
           
           # TODO: Compute returns (discounted cumulative rewards)
           
           # TODO: Compute policy gradient loss
           
           # TODO: Update policy
           
           returns.append(sum(rewards))
       
       return returns
   ```

3. **Training & Analysis** (10 points)
   - Train for 1000 episodes
   - Plot learning curve (returns vs episodes)
   - Report final average performance over 100 episodes
   - Experiment with baseline subtraction (returns - mean)

### Expected Performance

Your agent should achieve:
- Average return > 400 over last 100 episodes
- Convergence within 1000 episodes

## Part 3: Exploration Strategies (30 points)

### Problem Description

Compare different exploration strategies on a multi-armed bandit problem.

**Setup:**
- 10-armed bandit
- True rewards drawn from N(0, 1)
- 2000 timesteps
- Average over 100 runs

### Tasks

1. **Implement Bandit Environment** (5 points)
   ```python
   class MultiArmedBandit:
       def __init__(self, n_arms=10):
           self.n_arms = n_arms
           self.true_values = np.random.randn(n_arms)
       
       def pull(self, arm):
           # Return reward from pulling arm
           return np.random.randn() + self.true_values[arm]
   ```

2. **Implement Strategies** (15 points)
   
   a) ε-greedy (ε = 0.1)
   b) ε-greedy with decay (ε starts at 1.0, decays to 0.01)
   c) UCB (Upper Confidence Bound)
   d) Thompson Sampling (optional bonus: +5 points)

3. **Compare & Analyze** (10 points)
   - Plot average reward vs timestep for each strategy
   - Plot percentage of optimal action selected
   - Discuss which strategy works best and why
   - Analyze exploration vs exploitation tradeoff

### Deliverable Format

```python
# Your comparison should produce plots showing:
# 1. Average reward over time
# 2. % optimal action selected
# 3. Confidence intervals (shaded regions)
```

## Submission Guidelines

### What to Submit

1. **Code:**
   - `assignment1_part1.py` - GridWorld and Value Iteration
   - `assignment1_part2.py` - REINFORCE on CartPole
   - `assignment1_part3.py` - Exploration strategies
   - `requirements.txt` - Dependencies

2. **Report (assignment1_report.pdf):**
   - Results for each part
   - Plots and visualizations
   - Analysis and discussion
   - Answers to discussion questions (see below)

3. **Plots:**
   - Save all plots as PNG/PDF in `plots/` folder

### Code Quality Requirements

- Clean, readable code with comments
- Proper variable names
- Type hints where appropriate
- No hardcoded paths
- Reproducible (set random seeds)

### Grading Rubric

| Component | Points |
|-----------|--------|
| Part 1: Value Iteration | 30 |
| Part 2: REINFORCE | 40 |
| Part 3: Exploration | 30 |
| Code Quality | 10 (bonus) |
| Report Quality | 10 (bonus) |
| **Total** | **100** |

## Discussion Questions

Answer these in your report (1-2 paragraphs each):

1. **Value Iteration:**
   - How does the discount factor γ affect the optimal policy?
   - What happens if you use γ = 0? γ = 1?

2. **Policy Gradients:**
   - Why do we multiply the log probability by the return?
   - What is the variance problem in REINFORCE? How can baselines help?

3. **Exploration:**
   - When would you prefer ε-greedy over UCB?
   - How does the exploration-exploitation tradeoff change in non-stationary environments?

4. **General:**
   - What are the key differences between value-based and policy-based methods?
   - When would you use one over the other?

## Hints & Tips

### Part 1 Hints
- Start by drawing the GridWorld on paper
- Double-check your state transitions
- Value iteration typically converges in < 100 iterations

### Part 2 Hints
- Normalize your returns for stable training
- Use `torch.distributions.Categorical` for action sampling
- If training is unstable, try a smaller learning rate (1e-3)
- Add entropy bonus to encourage exploration

### Part 3 Hints
- UCB formula: `Q(a) + c * sqrt(log(t) / N(a))`
- Try c = 2 for UCB
- Run multiple seeds for reliable results

## Common Pitfalls

1. ❌ Forgetting to zero gradients in PyTorch
2. ❌ Not computing returns correctly (should be discounted cumulative)
3. ❌ Using rewards instead of returns for policy gradient
4. ❌ Not properly normalizing states for neural networks
5. ❌ Mixing up state-values V(s) and action-values Q(s,a)

## Testing Your Implementation

### Value Iteration Test
```python
# The optimal policy for GridWorld should:
# - Always move towards goal
# - Avoid obstacles
# - Value should increase monotonically towards goal
```

### REINFORCE Test
```python
# Quick sanity checks:
# 1. Policy should output valid probability distribution (sums to 1)
# 2. Returns should be computed correctly (discounted sum)
# 3. Loss should be: -log_prob * return
```

## Resources

- [Sutton & Barto Chapter 4](http://incompleteideas.net/book/the-book-2nd.html) - Dynamic Programming
- [Sutton & Barto Chapter 13](http://incompleteideas.net/book/the-book-2nd.html) - Policy Gradient
- [Spinning Up - Policy Gradients](https://spinningup.openai.com/en/latest/spinningup/rl_intro3.html)

## Getting Help

- Review lecture videos if concepts are unclear
- Check `solutions/` folder for reference implementations (after attempting!)
- Ask on discussion forum
- Office hours: [Schedule with mentor]

---

**Good luck! Start early and have fun implementing these fundamental algorithms.**

Next: [Assignment 2 - PPO Implementation](assignment2_ppo.md)
