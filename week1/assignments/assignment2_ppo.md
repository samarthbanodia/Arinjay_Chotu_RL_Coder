# Assignment 2: Implementing PPO from Scratch

**Due:** End of Day 5  
**Points:** 100  
**Estimated Time:** 8-12 hours

## Overview

Implement Proximal Policy Optimization (PPO) from the original paper. This is a core algorithm you'll use throughout the project.

## Learning Objectives

- Understand the PPO algorithm deeply
- Implement clipped surrogate objective
- Handle continuous and discrete action spaces
- Debug deep RL implementations
- Analyze algorithm performance

## Background Reading

**Required:**
- [PPO Paper](https://arxiv.org/abs/1707.06347) - Schulman et al., 2017
- [Spinning Up - PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)

## Part 1: Core PPO Implementation (60 points)

### Task 1.1: Actor-Critic Networks (15 points)

Implement policy and value networks.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical, Normal

class ActorCritic(nn.Module):
    """
    Combined actor-critic network for PPO.
    """
    def __init__(self, state_dim, action_dim, hidden_dim=64, continuous=False):
        super().__init__()
        self.continuous = continuous
        
        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh()
        )
        
        # Actor head
        if continuous:
            # TODO: Implement for continuous actions
            # Output: mean and log_std for Gaussian policy
            self.actor_mean = None  # Your code here
            self.actor_logstd = None  # Your code here
        else:
            # TODO: Implement for discrete actions
            self.actor = None  # Your code here
        
        # Critic head
        # TODO: Implement value function
        self.critic = None  # Your code here
    
    def forward(self, state):
        # TODO: Implement forward pass
        # Return: action_distribution, value
        pass
    
    def get_action(self, state, deterministic=False):
        """
        Sample action from policy.
        
        Returns:
            action: Selected action
            log_prob: Log probability of action
            value: State value estimate
        """
        # TODO: Implement action sampling
        pass
    
    def evaluate_actions(self, states, actions):
        """
        Evaluate log probabilities and entropy for given state-action pairs.
        Used during training.
        
        Returns:
            log_probs: Log probabilities of actions
            values: State values
            entropy: Policy entropy
        """
        # TODO: Implement action evaluation
        pass
```

### Task 1.2: Rollout Buffer (10 points)

Implement a buffer to store trajectories.

```python
class RolloutBuffer:
    """
    Buffer for storing trajectories during training.
    """
    def __init__(self):
        self.states = []
        self.actions = []
        self.rewards = []
        self.dones = []
        self.log_probs = []
        self.values = []
    
    def add(self, state, action, reward, done, log_prob, value):
        """Add a single transition."""
        # TODO: Implement
        pass
    
    def compute_returns_and_advantages(self, last_value, gamma=0.99, gae_lambda=0.95):
        """
        Compute returns and GAE advantages.
        
        Args:
            last_value: Value estimate for last state (for bootstrapping)
            gamma: Discount factor
            gae_lambda: GAE lambda parameter
        
        Returns:
            returns: Discounted returns
            advantages: GAE advantages
        """
        # TODO: Implement GAE computation
        # Hint: Use the Generalized Advantage Estimation formula
        pass
    
    def get(self):
        """Return all stored data as tensors."""
        # TODO: Convert lists to tensors and return
        pass
    
    def clear(self):
        """Clear the buffer."""
        # TODO: Reset all lists
        pass
```

### Task 1.3: PPO Agent (35 points)

Implement the main PPO training logic.

```python
class PPOAgent:
    """
    Proximal Policy Optimization agent.
    """
    def __init__(
        self,
        state_dim,
        action_dim,
        continuous=False,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        value_coef=0.5,
        entropy_coef=0.01,
        max_grad_norm=0.5,
        n_epochs=10,
        batch_size=64
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        
        # Initialize network and optimizer
        self.actor_critic = ActorCritic(state_dim, action_dim, continuous=continuous)
        self.optimizer = torch.optim.Adam(self.actor_critic.parameters(), lr=lr)
        
        self.buffer = RolloutBuffer()
    
    def select_action(self, state):
        """Select action using current policy."""
        # TODO: Implement
        pass
    
    def compute_ppo_loss(self, states, actions, old_log_probs, returns, advantages):
        """
        Compute PPO loss with clipped objective.
        
        Returns:
            total_loss: Combined loss
            policy_loss: Policy loss component
            value_loss: Value loss component  
            entropy: Policy entropy
        """
        # Evaluate actions with current policy
        new_log_probs, values, entropy = self.actor_critic.evaluate_actions(states, actions)
        
        # TODO: Compute ratio = exp(new_log_probs - old_log_probs)
        ratio = None  # Your code here
        
        # TODO: Compute surrogate losses
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
        
        # TODO: Policy loss (negative because we want to maximize)
        policy_loss = None  # Your code here
        
        # TODO: Value loss (MSE between predicted values and returns)
        value_loss = None  # Your code here
        
        # TODO: Total loss
        total_loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy
        
        return total_loss, policy_loss, value_loss, entropy
    
    def update(self):
        """
        Update policy using collected trajectories.
        """
        # Get data from buffer
        states, actions, old_log_probs, returns, advantages = self.buffer.get()
        
        # Normalize advantages
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        
        # TODO: Perform multiple epochs of updates
        for epoch in range(self.n_epochs):
            # TODO: Create mini-batches
            # TODO: Compute loss
            # TODO: Backpropagate
            # TODO: Clip gradients
            # TODO: Update parameters
            pass
        
        # Clear buffer
        self.buffer.clear()
```

## Part 2: Testing on Standard Environments (25 points)

### Task 2.1: CartPole-v1 (Discrete Actions) (10 points)

Train PPO on CartPole and achieve good performance.

**Requirements:**
- Average reward > 400 over 100 episodes
- Convergence within 500k steps
- Plot learning curves

```python
import gymnasium as gym

def train_cartpole():
    env = gym.make("CartPole-v1")
    agent = PPOAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        continuous=False
    )
    
    # TODO: Implement training loop
    # - Collect trajectories
    # - Compute returns and advantages
    # - Update policy
    # - Log metrics
    
    return agent
```

### Task 2.2: Pendulum-v1 (Continuous Actions) (15 points)

Train PPO on Pendulum with continuous actions.

**Requirements:**
- Average reward > -200 over 100 episodes
- Convergence within 200k steps
- Compare with different hyperparameters

```python
def train_pendulum():
    env = gym.make("Pendulum-v1")
    agent = PPOAgent(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.shape[0],
        continuous=True
    )
    
    # TODO: Implement training loop
    
    return agent
```

## Part 3: Analysis & Experiments (15 points)

### Task 3.1: Hyperparameter Sensitivity (10 points)

Experiment with key hyperparameters and analyze their effects.

**Experiments to run:**

1. **Clip Epsilon** (ε): Try [0.1, 0.2, 0.3]
2. **Learning Rate**: Try [1e-4, 3e-4, 1e-3]
3. **Number of Epochs**: Try [5, 10, 20]
4. **GAE Lambda** (λ): Try [0.9, 0.95, 0.99]

**Deliverables:**
- Plot learning curves for each experiment
- Create a table summarizing results
- Discuss which hyperparameters are most sensitive

### Task 3.2: Ablation Study (5 points)

Remove components and measure impact:

1. **No clipping** (vanilla policy gradient)
2. **No GAE** (use simple returns)
3. **No entropy bonus**
4. **No value function** (REINFORCE)

**Questions to answer:**
- Which component contributes most to performance?
- How does training stability change?
- What happens to sample efficiency?

## Submission Requirements

### Code Files

```
week1/assignments/assignment2/
├── ppo.py                      # PPO implementation
├── networks.py                 # Actor-Critic networks
├── buffer.py                   # Rollout buffer
├── train_cartpole.py          # CartPole training script
├── train_pendulum.py          # Pendulum training script
├── experiments.py             # Hyperparameter experiments
├── utils.py                   # Helper functions
└── requirements.txt           # Dependencies
```

### Report (assignment2_report.pdf)

Include:
1. **Implementation Details** (1 page)
   - Architecture choices
   - Key implementation decisions
   - Challenges faced

2. **Results** (2-3 pages)
   - Learning curves for both environments
   - Hyperparameter sensitivity plots
   - Ablation study results

3. **Analysis** (1-2 pages)
   - Discussion of results
   - Comparison with published results
   - Insights gained

4. **Answers to Discussion Questions** (see below)

### Plots Required

- Training curves (episode return vs steps)
- Loss curves (policy loss, value loss, total loss)
- Hyperparameter comparison plots
- Ablation study comparisons
- Action distribution histograms

## Grading Rubric

| Component | Points |
|-----------|--------|
| Actor-Critic Implementation | 15 |
| Rollout Buffer & GAE | 10 |
| PPO Agent & Training Loop | 35 |
| CartPole Results | 10 |
| Pendulum Results | 15 |
| Hyperparameter Analysis | 10 |
| Ablation Study | 5 |
| Code Quality | 5 (bonus) |
| Report Quality | 5 (bonus) |
| **Total** | **100** |

## Discussion Questions

Answer in your report:

1. **PPO Objective:**
   - Why does PPO clip the probability ratio?
   - What problem does this solve compared to vanilla policy gradient?
   - What happens if clip_epsilon is too small? Too large?

2. **GAE (Generalized Advantage Estimation):**
   - What is the bias-variance tradeoff in advantage estimation?
   - How does λ affect this tradeoff?
   - When would you use λ=0 vs λ=1?

3. **Value Function:**
   - Why do we train a value function in actor-critic methods?
   - How does the value coefficient affect training?
   - What happens if value loss dominates the total loss?

4. **Practical Considerations:**
   - How do you know if your PPO implementation is correct?
   - What are common bugs in PPO implementations?
   - How would you debug a non-converging PPO agent?

## Implementation Tips

### Critical Implementation Details

1. **Advantage Normalization:** Always normalize advantages
   ```python
   advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
   ```

2. **Value Function Target:** Don't use old value estimates
   ```python
   value_loss = F.mse_loss(values, returns)  # returns, not advantages
   ```

3. **Log Probability Computation:** Be careful with continuous actions
   ```python
   # For Gaussian: N(μ, σ)
   log_prob = dist.log_prob(action).sum(dim=-1)  # Sum over action dimensions
   ```

4. **Gradient Clipping:** Prevent gradient explosion
   ```python
   torch.nn.utils.clip_grad_norm_(parameters, max_grad_norm)
   ```

### Common Bugs

1. ❌ Using old value estimates as targets
2. ❌ Not detaching old log probabilities
3. ❌ Wrong sign for policy loss
4. ❌ Not normalizing observations
5. ❌ Incorrect GAE computation
6. ❌ Not handling terminal states properly

### Debugging Checklist

- [ ] Policy outputs valid probability distributions
- [ ] Value function predictions are reasonable
- [ ] Advantages sum to approximately zero (after normalization)
- [ ] Returns are computed correctly
- [ ] Gradient norms are not exploding
- [ ] Learning rate is appropriate
- [ ] Batch size is reasonable

## Testing Your Implementation

### Unit Tests

```python
def test_actor_critic():
    """Test network forward pass."""
    ac = ActorCritic(state_dim=4, action_dim=2)
    state = torch.randn(10, 4)
    dist, value = ac(state)
    assert dist.probs.sum(dim=1).allclose(torch.ones(10))
    assert value.shape == (10, 1)

def test_gae_computation():
    """Test GAE calculation."""
    rewards = [1, 1, 1, 0]
    values = [0.5, 0.6, 0.7, 0]
    dones = [False, False, False, True]
    # Compute GAE and check values
    # ...

def test_ppo_loss():
    """Test loss computation."""
    # Create dummy data
    # Compute loss
    # Check shapes and ranges
    # ...
```

### Sanity Checks

**Before full training:**

1. **Overfit a single batch** - Agent should memorize it
2. **Random policy** - Should get ~random performance
3. **Expert policy** - Should get near-optimal performance
4. **Loss decreases** - At least initially

## Performance Benchmarks

Your implementation should achieve:

| Environment | Steps to Solve | Final Performance |
|-------------|----------------|-------------------|
| CartPole-v1 | < 500k | > 450 avg reward |
| Pendulum-v1 | < 200k | > -150 avg reward |

Compare with Stable-Baselines3 PPO as reference.

## Resources

### Code References
- [CleanRL PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py)
- [Stable-Baselines3 PPO](https://github.com/DLR-RM/stable-baselines3/blob/master/stable_baselines3/ppo/ppo.py)
- [OpenAI Spinning Up PPO](https://github.com/openai/spinningup/tree/master/spinup/algos/pytorch/ppo)

### Papers
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [GAE Paper](https://arxiv.org/abs/1506.02438)

### Tutorials
- [Hugging Face Deep RL Course - PPO](https://huggingface.co/learn/deep-rl-course/unit8/introduction)
- [PPO Explained](https://huggingface.co/blog/deep-rl-ppo)

## Getting Help

- **Implementation stuck?** Compare with reference implementations
- **Not converging?** Check the debugging checklist
- **Weird behavior?** Add logging and visualizations
- **Still stuck?** Post on discussion forum or ask mentor

---

**This is a challenging but rewarding assignment. Take your time, debug systematically, and don't hesitate to ask for help!**

Next: [Assignment 3 - Environment Setup](assignment3_environment.md)
