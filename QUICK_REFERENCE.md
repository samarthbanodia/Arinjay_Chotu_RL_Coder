# Quick Reference Guide

A cheat sheet for common tasks, commands, and concepts. Bookmark this page!

## 🚀 Setup Commands

```bash
# Create environment
conda create -n marl-env python=3.10
conda activate marl-env

# Install dependencies
pip install -r setup/requirements.txt

# Verify setup
python setup/verify_setup.py

# Activate environment (when you return)
conda activate marl-env
```

## 📂 Where to Find Things

| What | Where |
|------|-------|
| **Setup help** | `setup/setup_guide.md` |
| **Beginner tutorial** | `week1/resources/beginner_tutorial.md` |
| **Assignments** | `week1/assignments/`, `week2/assignments/`, etc. |
| **Paper list** | `papers/core_papers.md` |
| **Glossary** | `shared/GLOSSARY.md` |
| **FAQ** | `shared/FAQ.md` |
| **Code templates** | `week*/code/` |

## 💻 Common Code Snippets

### Test Environment

```python
import gymnasium as gym

env = gym.make("CartPole-v1", render_mode="human")
obs, _ = env.reset()

for _ in range(200):
    action = env.action_space.sample()
    obs, reward, done, truncated, _ = env.step(action)
    if done or truncated:
        break

env.close()
```

### Simple Policy Network

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class Policy(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(state_dim, 64)
        self.fc2 = nn.Linear(64, action_dim)
    
    def forward(self, x):
        x = F.relu(self.fc1(x))
        return F.softmax(self.fc2(x), dim=-1)
```

### Select Action

```python
def select_action(policy, obs):
    obs = torch.FloatTensor(obs)
    with torch.no_grad():
        probs = policy(obs)
    dist = torch.distributions.Categorical(probs)
    action = dist.sample()
    return action.item(), dist.log_prob(action)
```

### Compute Returns

```python
def compute_returns(rewards, gamma=0.99):
    returns = []
    R = 0
    for r in reversed(rewards):
        R = r + gamma * R
        returns.insert(0, R)
    return returns
```

### Training Loop Structure

```python
for episode in range(num_episodes):
    # Collect episode
    states, actions, rewards = [], [], []
    obs, _ = env.reset()
    done = False
    
    while not done:
        action = select_action(policy, obs)
        obs, reward, done, truncated, _ = env.step(action)
        states.append(obs)
        actions.append(action)
        rewards.append(reward)
        done = done or truncated
    
    # Compute returns
    returns = compute_returns(rewards)
    
    # Update policy
    loss = compute_loss(states, actions, returns)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

### Save/Load Models

```python
# Save
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
}, 'checkpoint.pt')

# Load
checkpoint = torch.load('checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
```

### Plot Learning Curve

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.plot(episode_rewards)
plt.xlabel('Episode')
plt.ylabel('Return')
plt.title('Learning Curve')
plt.grid(True)
plt.savefig('learning_curve.png', dpi=300)
plt.show()
```

## 🐛 Debugging Checklist

When your agent isn't learning:

```python
# 1. Check environment
obs, _ = env.reset()
print(f"Observation shape: {obs.shape}")
print(f"Action space: {env.action_space}")

# 2. Check random performance
total = 0
for _ in range(100):
    obs, _ = env.reset()
    while True:
        obs, r, done, truncated, _ = env.step(env.action_space.sample())
        total += r
        if done or truncated: break
print(f"Random policy: {total/100}")

# 3. Check network output
model = YourPolicy()
out = model(torch.randn(state_dim))
print(f"Output shape: {out.shape}")
print(f"Output sum: {out.sum()}")  # Should be 1.0 for softmax

# 4. Check gradients
loss.backward()
for name, param in model.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad={param.grad.abs().mean():.4f}")

# 5. Check loss decreases
losses = []
for episode in range(100):
    loss = train_one_episode()
    losses.append(loss)
plt.plot(losses[:20])  # Should decrease initially
```

## 📊 Hyperparameter Defaults

| Algorithm | Learning Rate | Batch Size | Gamma | Other |
|-----------|--------------|------------|-------|-------|
| **REINFORCE** | 0.01 | - | 0.99 | - |
| **PPO** | 3e-4 | 64 | 0.99 | clip=0.2, epochs=10 |
| **SAC** | 3e-4 | 256 | 0.99 | tau=0.005 |
| **MADDPG** | 1e-2 (actor), 1e-2 (critic) | 1024 | 0.95 | tau=0.01 |

## 🎯 Performance Benchmarks

| Environment | Random | Good | Solved |
|-------------|--------|------|--------|
| **CartPole-v1** | ~20 | 200+ | 475+ |
| **Pendulum-v1** | -1500 | -500 | -200 |
| **LunarLander-v2** | -200 | 100+ | 200+ |

## 📚 Essential Equations

### Policy Gradient
```
∇J(θ) = E[∇log π(a|s) * R]
```

### Advantage
```
A(s,a) = Q(s,a) - V(s)
```

### GAE
```
A^GAE = Σ(γλ)^k * δ_t+k
where δ_t = r_t + γV(s_t+1) - V(s_t)
```

### PPO Objective
```
L = min(r_t(θ) * A_t, clip(r_t(θ), 1-ε, 1+ε) * A_t)
where r_t(θ) = π_θ(a|s) / π_θ_old(a|s)
```

## 🔧 Common Fixes

### Training is slow
```python
# Use vectorized environments
from stable_baselines3.common.vec_env import SubprocVecEnv
envs = SubprocVecEnv([make_env for _ in range(8)])
```

### Loss is NaN
```python
# Clip gradients
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)

# Normalize inputs
obs = (obs - obs_mean) / (obs_std + 1e-8)

# Check for division by zero
std = returns.std()
normalized = (returns - returns.mean()) / (std + 1e-8)
```

### Not exploring enough
```python
# Add entropy bonus
entropy = dist.entropy().mean()
loss = policy_loss + value_loss - 0.01 * entropy
```

### GPU not being used
```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
obs = torch.FloatTensor(obs).to(device)
```

## 📖 Reading Order

### Week 1
1. David Silver Lecture 1 (video)
2. Spinning Up - RL Intro
3. PPO Paper (Sections 1-3)
4. Beginner tutorial (hands-on)

### Week 2
1. MADDPG Paper
2. Multi-Agent RL Survey (Sections 1-3)
3. PettingZoo Documentation

### Week 3
1. HMM Tutorial
2. Bayesian Changepoint Detection Paper
3. MAML Paper (optional, if time)

### Week 4
1. Implementation Matters Paper
2. Deep RL that Matters Paper

## 🆘 Quick Help

| Problem | Solution |
|---------|----------|
| **Import error** | Check environment activated, reinstall package |
| **CUDA error** | Check PyTorch installed with correct CUDA version |
| **Out of memory** | Reduce batch size, use smaller network |
| **Not converging** | Check hyperparameters, visualize learning |
| **Code not running** | Read error message, check FAQ, Google it |
| **Don't understand** | Watch video, read blog, ask for help |

## 💬 Getting Help

### Before asking:
1. ✅ Read the error message
2. ✅ Check FAQ.md
3. ✅ Google the error
4. ✅ Check reference implementations

### When asking:
- Provide full error message
- Share minimal code that reproduces issue
- Say what you've tried
- Mention your environment (OS, Python version, etc.)

### Where to ask:
- 💬 Discussion forum
- 👨‍🏫 Mentor office hours
- 💻 GitHub issues
- 📚 Stack Overflow (for general questions)

## 🎓 Key Concepts

| Term | Simple Explanation |
|------|-------------------|
| **Policy** | How agent decides actions |
| **Value** | Expected future reward |
| **Return** | Total discounted reward |
| **Advantage** | How much better than average |
| **On-policy** | Learn from current policy's data |
| **Off-policy** | Learn from any data |
| **Exploration** | Try new things |
| **Exploitation** | Use what you know |

## ⌨️ Keyboard Shortcuts

### Jupyter Notebook
- `Shift + Enter`: Run cell
- `Ctrl + Enter`: Run cell, stay on it
- `A`: Insert cell above
- `B`: Insert cell below
- `DD`: Delete cell
- `M`: Convert to markdown
- `Y`: Convert to code

### VS Code
- `Ctrl + ``: Open terminal
- `Ctrl + B`: Toggle sidebar
- `F5`: Run with debugger
- `Ctrl + /`: Comment line
- `Ctrl + K, Ctrl + C`: Comment block
- `Ctrl + K, Ctrl + U`: Uncomment block

## 📊 Week-by-Week Checklist

### Week 1
- [ ] Setup complete
- [ ] First REINFORCE agent working
- [ ] PPO implemented
- [ ] CartPole solved
- [ ] Trading env created
- [ ] Assignments submitted

### Week 2
- [ ] MADDPG implemented
- [ ] Multi-agent env working
- [ ] Emergent behaviors observed
- [ ] Comparison study done
- [ ] Assignments submitted

### Week 3
- [ ] Regime detection working
- [ ] Context-conditioned policy implemented
- [ ] Market regimes identified
- [ ] Adaptive agent trained
- [ ] Assignments submitted

### Week 4
- [ ] Experiments completed
- [ ] Ablations done
- [ ] Report written
- [ ] Presentation ready
- [ ] Code documented

## 🎯 Daily Goals

Set small goals:
- "Today I'll implement the policy network"
- "Today I'll get one episode of training working"
- "Today I'll fix that bug in the loss computation"

Celebrate when you achieve them! 🎉

---

## 💡 Remember

- **RL is hard** - everyone struggles
- **Start simple** - get basic version working first
- **Debug systematically** - don't guess
- **Visualize everything** - plots reveal problems
- **Ask for help** - that's what mentors are for
- **Take breaks** - your brain needs rest
- **Have fun!** - you're learning cutting-edge AI 🚀

---

**Bookmark this page!** You'll refer to it constantly.

**Good luck with your project!** 🎓
