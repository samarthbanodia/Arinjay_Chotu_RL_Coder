# Beginner's Tutorial: Your First RL Agent

**Goal:** Train your first reinforcement learning agent to solve CartPole in 1-2 hours.

**What you'll learn:**
- How RL training works
- How to use Gymnasium environments
- How to implement a simple policy gradient agent
- How to visualize learning

---

## Part 1: Understanding the Problem (15 min)

### What is CartPole?

CartPole is a classic RL problem:
- A pole is attached to a cart
- Goal: Balance the pole by moving the cart left or right
- Episode ends if pole falls too far or cart goes off screen

**Let's see it in action!**

```python
import gymnasium as gym

# Create the environment
env = gym.make("CartPole-v1", render_mode="human")

# Reset to get initial observation
observation, info = env.reset()
print(f"Initial observation: {observation}")
# observation = [cart position, cart velocity, pole angle, pole angular velocity]

# Try random actions
total_reward = 0
for step in range(200):
    # Random action: 0=left, 1=right
    action = env.action_space.sample()

    # Take action in environment
    observation, reward, terminated, truncated, info = env.step(action)
    total_reward += reward

    # Episode done?
    if terminated or truncated:
        print(f"Episode ended after {step+1} steps")
        print(f"Total reward: {total_reward}")
        break

env.close()
```

**Run this code!** You'll see the cart moving randomly. 

**Typical random performance:** 10-30 steps before pole falls.  
**Goal:** Train agent to balance for 500 steps!

---

## Part 2: Simple Policy Network (20 min)

**What's a policy?**  
A policy (π) decides which action to take given an observation.

**Neural network policy:**
- Input: Observation (4 numbers)
- Output: Probability for each action (2 numbers)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class SimplePolicy(nn.Module):
    """
    Simple neural network policy.
    Maps observations to action probabilities.
    """
    def __init__(self, obs_size=4, action_size=2, hidden_size=32):
        super().__init__()
        self.fc1 = nn.Linear(obs_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, action_size)

    def forward(self, obs):
        """
        Forward pass: observation -> action probabilities
        
        Args:
            obs: Observation tensor, shape (batch_size, 4) or (4,)
        
        Returns:
            Action probabilities, shape (batch_size, 2) or (2,)
        """
        # Hidden layer with ReLU activation
        x = F.relu(self.fc1(obs))

        # Output layer - raw scores (logits)
        logits = self.fc2(x)

        # Convert to probabilities using softmax
        probs = F.softmax(logits, dim=-1)

        return probs

# Test the network
policy = SimplePolicy()
dummy_obs = torch.randn(4)  # Random observation
action_probs = policy(dummy_obs)
print(f"Action probabilities: {action_probs}")  # Should sum to 1.0
print(f"Sum: {action_probs.sum()}")  # Verify = 1.0
```

**Understanding the code:**
- `fc1`, `fc2`: Linear layers (fully connected)
- `ReLU`: Activation function (introduces non-linearity)
- `softmax`: Converts scores to probabilities (0-1, sum=1)

**Try it:** Change `hidden_size` to 64 or 128. Does network size matter?

---

## Part 3: Sampling Actions (10 min)

**How do we use probabilities to choose actions?**

```python
def select_action(policy, obs):
    """
    Select action from policy.
    
    Args:
        policy: Our neural network
        obs: Current observation (numpy array)
    
    Returns:
        action: Selected action (0 or 1)
        log_prob: Log probability of action (for training)
    """
    # Convert observation to tensor
    obs_tensor = torch.FloatTensor(obs)

    # Get action probabilities
    with torch.no_grad():  # Don't track gradients during action selection
        probs = policy(obs_tensor)

    # Sample action from probability distribution
    # Categorical distribution for discrete actions
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()

    # Log probability (needed for training)
    log_prob = dist.log_prob(action)

    return action.item(), log_prob

# Test it
env = gym.make("CartPole-v1")
obs, _ = env.reset()
action, log_prob = select_action(policy, obs)
print(f"Selected action: {action}")
print(f"Log probability: {log_prob}")
```

**Key concept:** We **sample** from probabilities (not just take max). This allows exploration!

---

## Part 4: Collecting Experience (15 min)

**Before training, we need data!** Let's collect one episode.

```python
def collect_episode(policy, env):
    """
    Collect one episode of experience.
    
    Returns:
        observations: List of observations
        actions: List of actions taken
        rewards: List of rewards received
        log_probs: List of log probabilities
    """
    observations = []
    actions = []
    rewards = []
    log_probs = []

    obs, _ = env.reset()

    done = False
    while not done:
        # Select action
        action, log_prob = select_action(policy, obs)

        # Store current step
        observations.append(obs)
        actions.append(action)
        log_probs.append(log_prob)

        # Take action in environment
        next_obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)

        # Check if done
        done = terminated or truncated
        obs = next_obs

    return observations, actions, rewards, log_probs

# Try it!
env = gym.make("CartPole-v1")
policy = SimplePolicy()
obs_list, act_list, rew_list, lp_list = collect_episode(policy, env)

print(f"Episode length: {len(rewards)}")
print(f"Total reward: {sum(rew_list)}")
```

**What's happening:**
1. Agent selects action based on current observation
2. Environment returns next observation and reward
3. Repeat until episode ends
4. Store everything for training

---

## Part 5: Computing Returns (10 min)

**Key RL concept: Returns**

Return = Sum of future rewards (discounted)

```python
def compute_returns(rewards, gamma=0.99):
    """
    Compute discounted returns for each step.
    
    Args:
        rewards: List of rewards [r1, r2, r3, ...]
        gamma: Discount factor (how much we care about future)
    
    Returns:
        returns: Discounted cumulative rewards
    """
    returns = []
    R = 0  # Running return

    # Go backwards through rewards
    for reward in reversed(rewards):
        R = reward + gamma * R
        returns.insert(0, R)

    return returns

# Example
rewards = [1, 1, 1, 10]  # Get reward of 10 at end
returns = compute_returns(rewards, gamma=0.99)
print(f"Rewards: {rewards}")
print(f"Returns: {[f'{r:.2f}' for r in returns]}")
# First step gets credit for future rewards!
```

**Why discount (gamma)?**
- gamma = 1.0: All future rewards equally important
- gamma = 0.0: Only immediate reward matters
- gamma = 0.99: Balance (typical value)

**Key insight:** Early actions get credit for later rewards!

---

## Part 6: Training with REINFORCE (20 min)

**REINFORCE algorithm:**  
Increase probability of actions that led to high returns.

```python
def train_one_episode(policy, optimizer, env, gamma=0.99):
    """
    Collect episode and update policy.
    
    Returns:
        total_reward: Episode total reward
    """
    # Collect episode
    observations, actions, rewards, log_probs = collect_episode(policy, env)

    # Compute returns
    returns = compute_returns(rewards, gamma)

    # Convert to tensors
    returns = torch.FloatTensor(returns)
    log_probs = torch.stack(log_probs)

    # Normalize returns (reduces variance)
    returns = (returns - returns.mean()) / (returns.std() + 1e-8)

    # Compute loss
    # Loss = -log_prob * return
    # Negative because we want to maximize (but optimizer minimizes)
    loss = -(log_probs * returns).mean()

    # Update policy
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return sum(rewards), loss.item()

# Initialize
env = gym.make("CartPole-v1")
policy = SimplePolicy()
optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)

# Train one episode
total_reward, loss = train_one_episode(policy, optimizer, env, gamma=0.99)
print(f"Reward: {total_reward}, Loss: {loss:.4f}")
```

**What's happening:**
1. Collect episode with current policy
2. Compute returns (how good was each action?)
3. Compute loss: `-log_prob * return`
   - High return → decrease loss → increase probability
   - Low return → increase loss → decrease probability
4. Backpropagate and update policy

**The magic:** Gradient descent automatically adjusts the policy to increase probabilities of good actions!

---

## Part 7: Full Training Loop (20 min)

**Now train for many episodes!**

```python
import matplotlib.pyplot as plt

def train(num_episodes=1000):
    """
    Full training loop.
    """
    env = gym.make("CartPole-v1")
    policy = SimplePolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)

    episode_rewards = []
    episode_losses = []

    for episode in range(num_episodes):
        # Train one episode
        total_reward, loss = train_one_episode(policy, optimizer, env, gamma=0.99)

        episode_rewards.append(total_reward)
        episode_losses.append(loss)

        # Print progress
        if episode % 50 == 0:
            avg_reward = sum(episode_rewards[-50:]) / min(50, len(episode_rewards))
            print(f"Episode {episode}, Avg Reward (last 50): {avg_reward:.2f}")

    env.close()
    return policy, episode_rewards, episode_losses

# Train!
print("Training agent...")
trained_policy, rewards, losses = train(num_episodes=500)

# Plot results
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.plot(rewards)
plt.xlabel('Episode')
plt.ylabel('Total Reward')
plt.title('Learning Curve')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(losses)
plt.xlabel('Episode')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.grid(True)

plt.tight_layout()
plt.savefig('training_results.png')
print("Saved plot to training_results.png")
plt.show()
```

**Expected results:**
- First 100-200 episodes: Random performance (20-50 reward)
- After 200-300 episodes: Starts improving
- After 400-500 episodes: Consistently high (200-500 reward)

**Congratulations! You just trained your first RL agent! 🎉**

---

## Part 8: Testing Your Trained Agent (10 min)

**Let's watch our agent perform!**

```python
def test_agent(policy, num_episodes=5, render=True):
    """
    Test trained agent.
    """
    env = gym.make("CartPole-v1", render_mode="human" if render else None)

    for episode in range(num_episodes):
        obs, _ = env.reset()
        total_reward = 0
        steps = 0

        done = False
        while not done:
            # Use policy (deterministically for testing)
            obs_tensor = torch.FloatTensor(obs)
            with torch.no_grad():
                probs = policy(obs_tensor)

            # Take most likely action (no sampling)
            action = torch.argmax(probs).item()

            obs, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
            steps += 1
            done = terminated or truncated

        print(f"Test Episode {episode+1}: {steps} steps, {total_reward} reward")

    env.close()

# Test your trained agent!
print("\nTesting trained agent:")
test_agent(trained_policy, num_episodes=5, render=True)
```

**Watch it balance the pole! Much better than random!**

---

## 🎓 What You've Learned

Congratulations! You now understand:

✅ **RL basics:** Agent, environment, observation, action, reward  
✅ **Policy networks:** Neural networks for decision making  
✅ **Experience collection:** Interacting with environment  
✅ **Returns:** Credit assignment over time  
✅ **REINFORCE:** Basic policy gradient algorithm  
✅ **Training loop:** Collect data → compute loss → update policy  

## 🚀 Next Steps

1. **Experiment:**
   - Try different learning rates (0.001, 0.01, 0.1)
   - Try different network sizes (16, 32, 64, 128)
   - Try different discount factors (0.9, 0.95, 0.99)

2. **Improve:**
   - Add a baseline (value function) to reduce variance
   - Implement PPO (more stable than REINFORCE)
   - Try other environments (Pendulum, Acrobot)

3. **Move to assignments:**
   - Complete [Assignment 1](../assignments/assignment1_fundamentals.md)
   - Start [Assignment 2 (PPO)](../assignments/assignment2_ppo.md)

## 💡 Key Takeaways

**REINFORCE intuition:**
- Actions that led to high returns → increase probability
- Actions that led to low returns → decrease probability
- Gradually, policy learns good actions!

**Why RL is hard:**
- High variance (different episodes give different signals)
- Credit assignment (which action caused the reward?)
- Exploration vs exploitation

**Why RL is cool:**
- Learns from experience, no labels needed!
- Solves problems we can't manually program
- Can discover novel strategies

---

## 📚 Full Code

Here's the complete working code:

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import gymnasium as gym
import matplotlib.pyplot as plt

class SimplePolicy(nn.Module):
    def __init__(self, obs_size=4, action_size=2, hidden_size=32):
        super().__init__()
        self.fc1 = nn.Linear(obs_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, action_size)

    def forward(self, obs):
        x = F.relu(self.fc1(obs))
        logits = self.fc2(x)
        probs = F.softmax(logits, dim=-1)
        return probs

def select_action(policy, obs):
    obs_tensor = torch.FloatTensor(obs)
    with torch.no_grad():
        probs = policy(obs_tensor)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()
    log_prob = dist.log_prob(action)
    return action.item(), log_prob

def collect_episode(policy, env):
    observations, actions, rewards, log_probs = [], [], [], []
    obs, _ = env.reset()
    done = False

    while not done:
        action, log_prob = select_action(policy, obs)
        observations.append(obs)
        actions.append(action)
        log_probs.append(log_prob)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        rewards.append(reward)
        done = terminated or truncated
        obs = next_obs

    return observations, actions, rewards, log_probs

def compute_returns(rewards, gamma=0.99):
    returns = []
    R = 0
    for reward in reversed(rewards):
        R = reward + gamma * R
        returns.insert(0, R)
    return returns

def train_one_episode(policy, optimizer, env, gamma=0.99):
    observations, actions, rewards, log_probs = collect_episode(policy, env)
    returns = torch.FloatTensor(compute_returns(rewards, gamma))
    log_probs = torch.stack(log_probs)

    returns = (returns - returns.mean()) / (returns.std() + 1e-8)
    loss = -(log_probs * returns).mean()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    return sum(rewards), loss.item()

def train(num_episodes=500):
    env = gym.make("CartPole-v1")
    policy = SimplePolicy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.01)

    episode_rewards = []
    episode_losses = []

    for episode in range(num_episodes):
        total_reward, loss = train_one_episode(policy, optimizer, env, gamma=0.99)
        episode_rewards.append(total_reward)
        episode_losses.append(loss)

        if episode % 50 == 0:
            avg_reward = sum(episode_rewards[-50:]) / min(50, len(episode_rewards))
            print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}")

    env.close()
    return policy, episode_rewards, episode_losses

# Run training
trained_policy, rewards, losses = train(num_episodes=500)

# Plot
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(rewards)
plt.xlabel('Episode')
plt.ylabel('Reward')
plt.title('Learning Curve')
plt.grid(True)

plt.subplot(1, 2, 2)
plt.plot(losses)
plt.xlabel('Episode')
plt.ylabel('Loss')
plt.title('Training Loss')
plt.grid(True)

plt.tight_layout()
plt.savefig('results.png')
plt.show()
```

**Save this as `first_agent.py` and run it!**

---

**Congratulations on training your first RL agent!** 🎉🚀

Now you're ready for the assignments!
