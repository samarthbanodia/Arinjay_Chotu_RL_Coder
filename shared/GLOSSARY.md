# Glossary of Terms

A comprehensive reference of key terms, concepts, and abbreviations used throughout the project.

---

## 🔤 A

**Actor-Critic**
- A hybrid RL architecture combining policy-based (actor) and value-based (critic) methods
- Actor: learns policy π(a|s)
- Critic: learns value function V(s) or Q(s,a)

**Advantage Function** (A(s,a))
- Measures how much better action a is compared to average: A(s,a) = Q(s,a) - V(s)
- Used to reduce variance in policy gradients

**Agent**
- The learner and decision maker in RL
- Interacts with environment, receives observations, takes actions

**A3C** (Asynchronous Advantage Actor-Critic)
- Parallel training algorithm using multiple workers
- Each worker has own copy of environment

---

## B

**Baseline**
- Reference value subtracted from returns to reduce variance
- Common choice: value function V(s)

**Batch**
- Collection of experiences used for one training update
- Batch size affects training stability and speed

**Bellman Equation**
- Recursive relationship for value functions
- V(s) = E[r + γV(s')]
- Q(s,a) = E[r + γ max Q(s',a')]

**Bias-Variance Tradeoff**
- Bias: systematic error in estimates
- Variance: sensitivity to training data
- TD(λ) and GAE balance this tradeoff

---

## C

**Changepoint Detection**
- Methods for detecting when data distribution changes
- Used for regime detection
- Examples: PELT, BOCD, CUSUM

**Clipping**
- Limiting value to a range
- PPO clips probability ratios to [1-ε, 1+ε]
- Gradient clipping prevents exploding gradients

**Credit Assignment**
- Problem of determining which actions led to rewards
- Harder with delayed rewards and long episodes
- Even harder in multi-agent settings

**CTDE** (Centralized Training, Decentralized Execution)
- Training paradigm in multi-agent RL
- Centralized: agents share information during training
- Decentralized: agents act independently at execution

---

## D

**Deterministic Policy**
- Policy that always selects same action: a = π(s)
- Used in DDPG, TD3

**Discount Factor** (γ, gamma)
- Weight on future rewards: G_t = Σ γ^k r_{t+k}
- γ = 0: only immediate rewards matter
- γ = 1: all future rewards equally important
- Typical values: 0.95-0.99

**DQN** (Deep Q-Network)
- Uses neural network to approximate Q-function
- Key innovations: experience replay, target networks

---

## E

**Emergent Behavior**
- Complex behaviors arising from simple rules
- Not explicitly programmed, emerges from learning
- Common in multi-agent systems

**Entropy**
- Measure of policy randomness: H = -Σ π(a|s) log π(a|s)
- High entropy: more exploration
- Low entropy: more exploitation
- Entropy bonus encourages exploration

**Episode**
- One complete trajectory from start to terminal state
- Length varies by environment
- Episode return: sum of all rewards in episode

**Experience Replay**
- Store and reuse past experiences
- Breaks temporal correlation in data
- Improves sample efficiency

**Exploration**
- Trying new actions to discover better strategies
- Balances with exploitation
- Methods: ε-greedy, entropy bonus, curiosity

**Exploitation**
- Using current knowledge to maximize reward
- Balances with exploration

---

## F

**GAE** (Generalized Advantage Estimation)
- Method for computing advantages with bias-variance tradeoff
- Uses λ parameter: λ=0 (low variance, high bias) to λ=1 (high variance, low bias)
- Formula: A^GAE = Σ (γλ)^k δ_{t+k}

---

## G

**Gradient Descent**
- Optimization method: θ ← θ - α∇L
- SGD: stochastic gradient descent (mini-batches)
- Adam: adaptive learning rates

---

## H

**HMM** (Hidden Markov Model)
- Statistical model with hidden states and observations
- Used for regime detection
- Inference: Forward-backward, Viterbi algorithms

**Horizon**
- Time steps into future considered
- Finite horizon: fixed episode length
- Infinite horizon: discounted rewards

**Hyperparameters**
- Parameters not learned, set by designer
- Examples: learning rate, batch size, network architecture
- Require tuning for good performance

---

## I

**IQL** (Independent Q-Learning)
- Each agent learns Q-function independently
- Simple but faces non-stationarity
- Baseline for multi-agent methods

**Imitation Learning**
- Learning from expert demonstrations
- Behavioral cloning: supervised learning of policy
- Inverse RL: recover reward function

---

## K

**KL Divergence** (Kullback-Leibler)
- Measure of difference between two distributions
- KL(p||q) = Σ p(x) log(p(x)/q(x))
- Used in TRPO to constrain policy updates

---

## L

**Learning Rate** (α or lr)
- Step size in gradient descent
- Too high: unstable training
- Too low: slow convergence
- Typical values: 1e-5 to 1e-3

**LOB** (Limit Order Book)
- Record of all buy/sell orders at different prices
- Core data structure in financial markets
- Used as environment in this project

---

## M

**MADDPG** (Multi-Agent DDPG)
- Extends DDPG to multi-agent settings
- Centralized critic, decentralized actors
- Each agent has own actor-critic pair

**MAML** (Model-Agnostic Meta-Learning)
- Meta-learning algorithm for fast adaptation
- Learns initialization that adapts quickly
- Requires second-order gradients

**MARL** (Multi-Agent Reinforcement Learning)
- RL with multiple interacting agents
- Challenges: non-stationarity, credit assignment, scalability

**MDP** (Markov Decision Process)
- Mathematical framework for RL
- Components: states S, actions A, transitions P, rewards R
- Markov property: future depends only on present

**Meta-Learning**
- "Learning to learn"
- Train on multiple tasks to adapt quickly to new tasks
- Methods: MAML, RL²

---

## N

**Neural Network**
- Function approximator used in deep RL
- MLP: multi-layer perceptron (fully connected)
- CNN: convolutional neural network (images)
- LSTM/GRU: recurrent networks (sequences)

**Non-Stationarity**
- Environment dynamics change over time
- In MARL: caused by other agents learning
- Makes learning harder

---

## O

**Off-Policy**
- Learn from data generated by different policy
- Allows experience replay
- Examples: DQN, SAC, DDPG

**On-Policy**
- Learn only from data generated by current policy
- Cannot use old data after policy update
- Examples: PPO, A3C, TRPO

**Observation**
- Information agent receives from environment
- May be partial (POMDP) or full (MDP)

---

## P

**POMDP** (Partially Observable MDP)
- Agent doesn't see full state
- Must maintain belief over states
- More realistic than MDP

**Policy** (π)
- Mapping from states to actions
- Stochastic: π(a|s) gives probability distribution
- Deterministic: π(s) gives single action

**Policy Gradient**
- Directly optimize policy by gradient ascent
- ∇θ J = E[∇θ log π(a|s) A(s,a)]
- Basis for REINFORCE, PPO, TRPO

**PPO** (Proximal Policy Optimization)
- Popular on-policy algorithm
- Clips probability ratio to prevent large updates
- Balances performance and simplicity

---

## Q

**Q-Function** (Q(s,a))
- Expected return from taking action a in state s
- Action-value function
- Used in Q-learning, DQN, MADDPG critics

**Q-Learning**
- Off-policy TD learning algorithm
- Update: Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
- Converges to optimal Q* under conditions

---

## R

**Regime**
- Persistent pattern of environment behavior
- Examples: market regimes (bull/bear), volatility levels
- Agents should adapt strategies to regime

**REINFORCE**
- Monte Carlo policy gradient algorithm
- Uses full episode returns
- High variance, needs baseline

**Replay Buffer**
- Stores past experiences for reuse
- Circular buffer with fixed capacity
- Key component of off-policy algorithms

**Return** (G_t)
- Cumulative discounted reward: G_t = Σ γ^k r_{t+k}
- What agent tries to maximize

**Reward**
- Scalar feedback from environment
- Defines agent's objective
- Reward shaping: modify rewards to speed learning

**RL** (Reinforcement Learning)
- Learning by trial and error
- Agent interacts with environment to maximize reward

---

## S

**SAC** (Soft Actor-Critic)
- Off-policy actor-critic algorithm
- Maximum entropy framework
- Good for continuous control

**Self-Play**
- Agent trains against copies of itself
- Used to improve in competitive games
- Can lead to emergent strategies

**Sharpe Ratio**
- Measure of risk-adjusted return
- Sharpe = (mean return - risk-free rate) / std return
- Higher is better

**State** (s)
- Current situation of environment
- Agent observes state and chooses action
- State space: set of all possible states

**Stochastic Policy**
- Outputs probability distribution over actions
- Allows exploration naturally
- π(a|s) = P(action = a | state = s)

---

## T

**Target Network**
- Copy of network with delayed updates
- Stabilizes training in Q-learning
- Updated every N steps or with soft updates

**TD** (Temporal Difference)
- Learning method using bootstrapping
- Update uses estimated future value
- TD error: δ = r + γV(s') - V(s)

**TD(λ)**
- Family of TD methods with eligibility traces
- λ=0: one-step TD
- λ=1: Monte Carlo
- Intermediate λ balances bias and variance

**Trajectory** (τ)
- Sequence of states, actions, rewards
- One episode of interaction
- Used for policy gradient updates

**Transfer Learning**
- Applying knowledge from one task to another
- Speeds learning on new tasks
- Challenge: when does transfer help vs hurt?

**TRPO** (Trust Region Policy Optimization)
- Constrains policy updates using KL divergence
- Guarantees monotonic improvement
- More complex than PPO, similar performance

---

## V

**Value Function** (V(s))
- Expected return from state s
- V^π(s) = E[G_t | S_t = s, π]
- Critic estimates this in actor-critic

**Variance Reduction**
- Techniques to reduce gradient variance
- Methods: baselines, GAE, control variates
- Lower variance → more stable learning

**Viterbi Algorithm**
- Finds most likely sequence of hidden states
- Used in HMM inference
- Dynamic programming algorithm

---

## W

**Weights & Biases** (wandb)
- Tool for tracking experiments
- Logs metrics, visualizations, hyperparameters
- Helps compare runs

---

## Abbreviations

| Abbr | Full Name |
|------|-----------|
| A3C | Asynchronous Advantage Actor-Critic |
| BOCD | Bayesian Online Changepoint Detection |
| CTDE | Centralized Training Decentralized Execution |
| DDPG | Deep Deterministic Policy Gradient |
| DQN | Deep Q-Network |
| GAE | Generalized Advantage Estimation |
| HFT | High-Frequency Trading |
| HMM | Hidden Markov Model |
| IQL | Independent Q-Learning |
| KL | Kullback-Leibler |
| LOB | Limit Order Book |
| LSTM | Long Short-Term Memory |
| MADDPG | Multi-Agent Deep Deterministic Policy Gradient |
| MAML | Model-Agnostic Meta-Learning |
| MARL | Multi-Agent Reinforcement Learning |
| MDP | Markov Decision Process |
| MLP | Multi-Layer Perceptron |
| POMDP | Partially Observable MDP |
| PPO | Proximal Policy Optimization |
| RL | Reinforcement Learning |
| SAC | Soft Actor-Critic |
| SGD | Stochastic Gradient Descent |
| TD | Temporal Difference |
| TRPO | Trust Region Policy Optimization |

---

## Mathematical Notation

| Symbol | Meaning |
|--------|---------|
| s, s' | State, next state |
| a | Action |
| r | Reward |
| π | Policy |
| V(s) | State-value function |
| Q(s,a) | Action-value function |
| A(s,a) | Advantage function |
| γ | Discount factor |
| α | Learning rate |
| λ | GAE lambda parameter |
| ε | Epsilon (exploration or clipping) |
| θ | Network parameters |
| τ | Trajectory |
| G_t | Return from time t |
| δ | TD error |
| ∇ | Gradient |
| E[·] | Expected value |
| P(·) | Probability |

---

## Common Environment Terms

**Trading/Market Terms:**

- **Ask:** Lowest price seller willing to accept
- **Bid:** Highest price buyer willing to pay
- **Spread:** Difference between ask and bid
- **Market Order:** Execute immediately at best available price
- **Limit Order:** Execute only at specified price or better
- **Position:** Current holdings (long/short)
- **P&L:** Profit and Loss
- **Slippage:** Difference between expected and actual execution price
- **Volatility:** Measure of price fluctuations
- **Liquidity:** Ease of buying/selling without affecting price

---

## Quick Reference: When to Use What

**On-Policy vs Off-Policy:**
- On-policy (PPO): Sample efficient in sample generation, stable
- Off-policy (SAC): Sample efficient in reuse, handles continuous actions

**Discrete vs Continuous Actions:**
- Discrete: PPO with Categorical distribution
- Continuous: PPO with Gaussian, SAC, DDPG

**Single vs Multi-Agent:**
- Single agent: PPO, SAC
- Multi-agent cooperative: PPO with shared policy
- Multi-agent competitive: MADDPG

**Regime Detection:**
- Known number of regimes: HMM
- Unknown changepoints: BOCD, PELT
- Complex patterns: LSTM-based

---

This glossary will be updated as you progress through the project. Refer back often!

**Tip:** Use Ctrl+F / Cmd+F to quickly find terms.
