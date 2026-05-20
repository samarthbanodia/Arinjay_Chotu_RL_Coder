# Frequently Asked Questions (FAQ)

Common questions and troubleshooting tips for the Multi-Agent RL project.

---

## 🚀 Getting Started

### Q: What are the minimum hardware requirements?

**A:** 
- **CPU:** Modern multi-core processor (4+ cores recommended)
- **RAM:** 8GB minimum, 16GB+ recommended
- **GPU:** Optional but highly recommended (NVIDIA with CUDA support)
- **Storage:** 10GB+ free space for code, data, and models

Without GPU, training will be significantly slower but still possible.

---

### Q: Do I need a GPU?

**A:** Not strictly necessary but highly recommended:
- **With GPU:** Training takes hours
- **Without GPU:** Training takes days

If no GPU available:
- Use smaller networks
- Reduce batch sizes
- Train on simpler environments first
- Consider cloud GPU (Colab, AWS, Google Cloud)

---

### Q: Which Python version should I use?

**A:** Python 3.9 or 3.10 recommended. Python 3.11+ may have compatibility issues with some libraries.

```bash
python --version  # Check your version
```

---

### Q: Conda or pip/venv?

**A:** 
- **Conda:** Recommended. Better at handling dependencies, especially PyTorch with CUDA
- **pip/venv:** Works fine, but you'll need to manually install PyTorch correctly

---

## 🐛 Installation Issues

### Q: PyTorch not detecting my GPU

**A:** Common causes:

1. **Wrong PyTorch version:** CUDA version mismatch
   ```bash
   # Check CUDA version
   nvidia-smi
   
   # Install matching PyTorch
   # Visit: https://pytorch.org/get-started/locally/
   ```

2. **CUDA not installed:** Install CUDA toolkit from NVIDIA

3. **Driver issues:** Update NVIDIA drivers

**Test GPU:**
```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

---

### Q: "ModuleNotFoundError" when importing

**A:** 
```bash
# Ensure environment is activated
conda activate marl-env

# Reinstall the missing package
pip install <package-name>

# Or reinstall all requirements
pip install -r setup/requirements.txt
```

---

### Q: Gymnasium vs Gym?

**A:** Use **Gymnasium** (the maintained fork):
```python
# Old (deprecated):
import gym
env = gym.make("CartPole-v1")

# New (correct):
import gymnasium as gym
env = gym.make("CartPole-v1")
```

---

## 💻 Code & Implementation

### Q: My agent isn't learning. What should I check?

**A:** Systematic debugging checklist:

1. **Verify environment rewards**
   ```python
   # Random policy should get some reward
   obs, _ = env.reset()
   for _ in range(1000):
       action = env.action_space.sample()
       obs, reward, done, truncated, info = env.step(action)
       if done or truncated:
           break
   # Should accumulate non-zero reward
   ```

2. **Check gradient flow**
   ```python
   # After loss.backward()
   for name, param in model.named_parameters():
       if param.grad is not None:
           print(f"{name}: {param.grad.abs().mean()}")
   # Should see non-zero gradients
   ```

3. **Verify loss decreases** (at least initially)

4. **Check action distribution**
   - Not collapsed to single action
   - Entropy not zero

5. **Review hyperparameters**
   - Learning rate too high/low?
   - Proper normalization?

---

### Q: How do I know if my PPO implementation is correct?

**A:** Run these sanity checks:

1. **Overfit a single batch** → Should memorize it
2. **CartPole-v1** → Should solve (>450 reward) in <500k steps
3. **Compare with Stable-Baselines3** → Similar performance

Reference implementation:
```python
from stable_baselines3 import PPO
model = PPO("MlpPolicy", "CartPole-v1")
model.learn(total_timesteps=100000)
```

---

### Q: My training is unstable / diverging

**A:** Common fixes:

1. **Lower learning rate**
   ```python
   lr = 3e-4  # Try 1e-4 or 1e-5
   ```

2. **Clip gradients**
   ```python
   torch.nn.utils.clip_grad_norm_(parameters, max_norm=0.5)
   ```

3. **Normalize observations**
   ```python
   obs = (obs - obs_mean) / (obs_std + 1e-8)
   ```

4. **Normalize advantages**
   ```python
   advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
   ```

5. **Reduce clip_epsilon** in PPO (try 0.1 instead of 0.2)

---

### Q: What's a good learning rate?

**A:** Typical ranges:
- **PPO:** 1e-4 to 3e-4
- **SAC:** 3e-4
- **MADDPG:** 1e-3 to 1e-2

Start with 3e-4 and adjust:
- Too high → unstable, oscillating
- Too low → slow convergence

---

### Q: How many training steps do I need?

**A:** Rough estimates:

| Environment | Steps | Episodes |
|-------------|-------|----------|
| CartPole-v1 | 100k-500k | 500-2000 |
| Pendulum-v1 | 100k-200k | 500-1000 |
| Simple trading | 500k-1M | 2000-5000 |
| Complex MARL | 1M-10M | 5000-50000 |

Monitor convergence, don't just train for fixed time.

---

### Q: How do I save and load models?

**A:** 
```python
# Save
torch.save({
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'episode': episode,
    'hyperparameters': hyperparams
}, 'checkpoint.pt')

# Load
checkpoint = torch.load('checkpoint.pt')
model.load_state_dict(checkpoint['model_state_dict'])
optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
episode = checkpoint['episode']
```

---

## 🤖 Multi-Agent RL

### Q: What's the difference between IQL and MADDPG?

**A:** 

**IQL (Independent Q-Learning):**
- Each agent has own Q-function
- Learns independently
- Simple but unstable (non-stationary environment)

**MADDPG:**
- Centralized critic (sees all agents' actions during training)
- Decentralized actors (only see own observations at execution)
- More stable, better performance

---

### Q: When should I use shared vs independent policies?

**A:** 

**Shared Policy:** (all agents use same policy)
- ✅ Agents are symmetric/homogeneous
- ✅ Want faster learning (more data per update)
- ✅ Limited compute
- ❌ Reduces diversity

**Independent Policies:**
- ✅ Agents have different roles
- ✅ Want specialization
- ✅ Asymmetric environments
- ❌ Requires more computation

---

### Q: How many agents should I use?

**A:** Start small:
- **2 agents:** Easiest to debug, understand interactions
- **3-5 agents:** Good complexity for experiments
- **10+ agents:** Scalability challenges, advanced

More agents ≠ better learning. Start with 2-3.

---

## 🔄 Regime Detection

### Q: How do I choose the number of regimes?

**A:** Several approaches:

1. **Domain knowledge:** Market has bull/bear/sideways = 3 regimes

2. **BIC/AIC criterion:** Train HMMs with different K, choose best
   ```python
   from hmmlearn import hmm
   bic_scores = []
   for n_regimes in range(2, 10):
       model = hmm.GaussianHMM(n_components=n_regimes)
       model.fit(data)
       bic_scores.append(model.bic(data))
   best_k = np.argmin(bic_scores) + 2
   ```

3. **Visual inspection:** Plot detected regimes, see if makes sense

---

### Q: My regime detection is too noisy

**A:** Smoothing techniques:

1. **Increase HMM transition cost**
   ```python
   # Favor staying in same regime
   transition_prior = np.eye(n_regimes) * 10
   ```

2. **Moving average of regime probabilities**
   ```python
   smoothed_probs = pd.Series(probs).rolling(window=10).mean()
   ```

3. **Require N consecutive detections before switching**

4. **Use higher changepoint detection threshold**

---

### Q: HMM vs Changepoint detection - which to use?

**A:** 

**HMM:**
- ✅ Known number of regimes
- ✅ Regimes can repeat/cycle
- ✅ Probabilistic regime membership
- ❌ Needs to specify K (number of regimes)

**Changepoint Detection:**
- ✅ Unknown number of regimes
- ✅ Detects when distribution changes
- ✅ No K parameter
- ❌ Each regime is unique (doesn't model recurrence)

For financial markets with recurring patterns → HMM  
For detecting unexpected changes → Changepoint

---

## 📊 Training & Experiments

### Q: How do I log experiments effectively?

**A:** Use Weights & Biases or TensorBoard:

```python
import wandb

wandb.init(project="marl-trading", config={
    "learning_rate": 3e-4,
    "batch_size": 64,
    "n_agents": 3
})

# During training
wandb.log({
    "episode_return": episode_return,
    "policy_loss": policy_loss,
    "value_loss": value_loss
})
```

Log:
- Training metrics (returns, losses)
- Evaluation metrics (test performance)
- Hyperparameters
- System metrics (GPU usage, time)

---

### Q: How many random seeds should I use?

**A:** 
- **Minimum:** 3 seeds
- **Recommended:** 5-10 seeds
- **Publication-quality:** 10+ seeds

RL is stochastic! Single run is not reliable.

```python
for seed in [0, 1, 2, 3, 4]:
    set_seed(seed)
    train_agent()
```

---

### Q: My experiments take too long. How to speed up?

**A:** 

1. **Parallelize environments**
   ```python
   from stable_baselines3.common.vec_env import SubprocVecEnv
   envs = SubprocVecEnv([make_env for _ in range(8)])
   ```

2. **Use GPU efficiently**
   - Batch operations
   - Avoid CPU↔GPU transfers

3. **Reduce network size** (during development)

4. **Profile code** to find bottlenecks
   ```python
   import cProfile
   cProfile.run('train_agent()')
   ```

5. **Use cloud compute** (AWS, GCP, Colab)

---

## 🐞 Debugging

### Q: Training is very slow

**A:** Check:

1. **Environment is the bottleneck?**
   ```python
   import time
   start = time.time()
   for _ in range(1000):
       env.step(env.action_space.sample())
   print(f"Time: {time.time() - start}")
   ```

2. **GPU not being used?**
   ```python
   # Ensure tensors on GPU
   device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
   tensor = tensor.to(device)
   ```

3. **Too much logging?** Log less frequently

4. **Large replay buffer?** Reduce size

---

### Q: Getting NaN losses

**A:** Common causes:

1. **Exploding gradients** → Clip gradients
2. **Division by zero** → Add epsilon (1e-8)
3. **Log of negative/zero** → Ensure positive inputs
4. **Learning rate too high** → Reduce by 10x

Debug:
```python
# Check for NaN
assert not torch.isnan(loss).any(), "NaN in loss!"

# Check all tensors
for name, param in model.named_parameters():
    if torch.isnan(param).any():
        print(f"NaN in {name}")
```

---

### Q: Actions are always the same

**A:** Policy collapsed. Causes:

1. **No exploration** → Add entropy bonus
   ```python
   loss -= entropy_coef * entropy
   ```

2. **Learning rate too high** → Reduced to premature convergence

3. **Reward too sparse** → Reward shaping

4. **Initialization issue** → Try different weight initialization

Check:
```python
with torch.no_grad():
    for _ in range(100):
        action = agent.get_action(state)
        print(action)
# Should see variety in actions
```

---

## 💰 Financial Markets

### Q: How do I model a limit order book?

**A:** Simplified LOB components:

```python
class SimpleLOB:
    def __init__(self):
        self.bids = {}  # price -> quantity
        self.asks = {}  # price -> quantity
    
    def add_order(self, side, price, quantity):
        # Add buy/sell order
        
    def match_orders(self):
        # Match bids with asks
        
    def get_mid_price(self):
        best_bid = max(self.bids.keys())
        best_ask = min(self.asks.keys())
        return (best_bid + best_ask) / 2
```

See `week1/code/environments/lob_env.py` for full implementation.

---

### Q: What should my trading reward function be?

**A:** Options:

1. **P&L (Profit & Loss)**
   ```python
   reward = position * (price_change)
   ```

2. **Sharpe Ratio**
   ```python
   reward = returns_mean / (returns_std + 1e-8)
   ```

3. **Shaped reward:**
   ```python
   reward = pnl - inventory_penalty - spread_penalty
   ```

Start simple (P&L), add shaping if needed.

---

### Q: How do I model market impact?

**A:** Simple linear impact:

```python
def execute_trade(quantity, side):
    # Price moves proportional to trade size
    impact = impact_coef * abs(quantity)
    if side == 'buy':
        execution_price = mid_price + impact
    else:
        execution_price = mid_price - impact
    return execution_price
```

More realistic: square-root impact, temporary + permanent.

---

## 📈 Results & Analysis

### Q: How do I know if my results are statistically significant?

**A:** Use t-tests:

```python
from scipy.stats import ttest_ind

# Compare two methods
method_A_returns = [...]  # 10 seeds
method_B_returns = [...]  # 10 seeds

t_stat, p_value = ttest_ind(method_A_returns, method_B_returns)

if p_value < 0.05:
    print("Statistically significant difference!")
else:
    print("No significant difference")
```

Always report:
- Mean ± Std
- p-value
- Effect size

---

### Q: What makes a good learning curve plot?

**A:** Include:

1. **Mean line** across seeds
2. **Shaded region** (±1 std or confidence interval)
3. **Clear labels** (axes, title, legend)
4. **Proper scale** (smoothing if needed)
5. **Baselines** for comparison

```python
import matplotlib.pyplot as plt

plt.figure(figsize=(10, 6))
plt.plot(episodes, mean_returns, label='MADDPG')
plt.fill_between(episodes, 
                 mean_returns - std_returns,
                 mean_returns + std_returns,
                 alpha=0.3)
plt.xlabel('Episodes')
plt.ylabel('Return')
plt.title('Learning Curve')
plt.legend()
plt.grid(True)
plt.savefig('learning_curve.png', dpi=300)
```

---

## 🎓 Conceptual Questions

### Q: What's the difference between model-free and model-based RL?

**A:** 
- **Model-free:** Learn policy/value directly from experience (PPO, SAC)
- **Model-based:** Learn environment model, use for planning

This project focuses on model-free methods.

---

### Q: On-policy vs off-policy - which is better?

**A:** Tradeoffs:

**On-policy (PPO):**
- ✅ More stable
- ✅ Better final performance often
- ❌ Less sample efficient (can't reuse old data)

**Off-policy (SAC, MADDPG):**
- ✅ More sample efficient (experience replay)
- ✅ Good for continuous control
- ❌ Can be less stable

Choose based on problem. Both work well when tuned.

---

### Q: When should I use meta-learning?

**A:** When:
- Multiple related tasks/regimes
- Need fast adaptation to new situations
- Have compute budget for meta-training

Not needed if:
- Single stationary environment
- Enough time to train from scratch
- Limited computational resources

---

## 🆘 Still Stuck?

### Q: Where can I get more help?

**A:** 

1. **Check solutions folder** (after attempting yourself)
2. **Review reference implementations:**
   - Stable-Baselines3
   - CleanRL
   - OpenAI Spinning Up

3. **Ask on forums:**
   - Reddit: r/reinforcementlearning
   - Stack Overflow: [reinforcement-learning] tag
   - GitHub issues on related repos

4. **Talk to your mentor** (schedule office hours)

5. **Debug systematically:**
   - Isolate the problem
   - Create minimal reproducible example
   - Check each component separately

---

## 📚 Additional Resources

- **Debugging RL:** https://andyljones.com/posts/rl-debugging.html
- **RL Tips:** https://github.com/williamFalcon/DeepRLHacks
- **Common Pitfalls:** https://spinningup.openai.com/en/latest/spinningup/spinningup.html

---

**Can't find your question?** 

Open an issue on GitHub or ask your mentor. We'll add it to this FAQ!

**Remember:** Everyone struggles with RL. It's hard! Keep debugging, stay curious, and ask for help when stuck.

Good luck! 🚀
