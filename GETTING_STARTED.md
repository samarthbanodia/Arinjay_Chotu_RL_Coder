# 🚀 Getting Started - Your First Steps

**Welcome!** This guide will help you get started with the Multi-Agent RL project, especially if you're new to reinforcement learning or deep learning projects.

## 📋 Before You Begin

### Do I have the prerequisites?

✅ **You should be comfortable with:**
- Python basics (functions, classes, loops)
- NumPy arrays and basic operations
- Basic machine learning concepts (training, loss, gradients)

❓ **Not sure about RL concepts?** → That's okay! Week 1 starts with a refresher.

❓ **New to PyTorch?** → We provide starter code and examples.

## 🎯 Your First Week - Start Here

### Day 0: Setup (2-3 hours)

**Goal:** Get everything installed and working.

1. **Install Python environment**
   ```bash
   # Create environment
   conda create -n marl-env python=3.10
   conda activate marl-env
   
   # Install PyTorch (CPU version for now)
   pip install torch torchvision torchaudio
   
   # Install other requirements
   cd setup
   pip install -r requirements.txt
   ```

2. **Test your setup**
   ```bash
   python setup/verify_setup.py
   ```
   
   You should see: ✅ All core libraries installed successfully!

3. **✋ Stop here if anything fails!** 
   - Check the [Setup Guide](setup/setup_guide.md)
   - Look at [FAQ](shared/FAQ.md)
   - Ask for help

### Day 1: Understand RL Basics (4 hours)

**Goal:** Refresh/learn core RL concepts.

📺 **Watch these videos first (2 hours):**
1. [David Silver Lecture 1 - Introduction to RL](https://www.youtube.com/watch?v=2pWv7GOvuf0) (1.5 hours)
2. [CartPole with Policy Gradients](https://www.youtube.com/watch?v=MEt6rrxH8W4) (30 min)

📖 **Then read (1 hour):**
- [Spinning Up - RL Intro Part 1](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)
- Skim chapters 1-2 of Sutton & Barto (link in [papers](papers/core_papers.md))

✍️ **Practice (1 hour):**
- Do [Week 1 Assignment 1 - Part 1](week1/assignments/assignment1_fundamentals.md) (GridWorld)
- It's okay to look at hints!

**Key concepts to understand:**
- What is an agent, environment, state, action, reward?
- What is a policy? (π)
- What is a value function? (V, Q)
- What does "learning" mean in RL?

### Day 2-3: First Implementation (8 hours)

**Goal:** Get CartPole working with REINFORCE.

**Follow this tutorial step-by-step:**

1. **Understand the problem** (30 min)
   ```python
   import gymnasium as gym
   
   # Create environment
   env = gym.make("CartPole-v1", render_mode="human")
   obs, _ = env.reset()
   
   # Try random actions
   for _ in range(200):
       action = env.action_space.sample()  # Random action
       obs, reward, done, truncated, info = env.step(action)
       if done or truncated:
           break
   
   env.close()
   # This shows what the problem looks like!
   ```

2. **Implement simple policy** (2 hours)
   - Start with [Week 1 Assignment 1 - Part 2](week1/assignments/assignment1_fundamentals.md)
   - Copy the skeleton code
   - Fill in the TODOs one by one
   - Test after each step!

3. **Train your first agent** (2 hours)
   - Run your REINFORCE implementation
   - It should learn to balance the pole!
   - Don't worry if it takes many attempts to get right

4. **Debug and improve** (3-4 hours)
   - Compare with reference implementations
   - Experiment with hyperparameters
   - Celebrate when it works! 🎉

**🎓 Learning tip:** It's normal to get stuck. Debugging is part of learning!

### Day 4-5: Learn PPO (8-10 hours)

**Goal:** Understand and implement PPO (your main algorithm).

**This is the big one! Take it slow.**

1. **Understand PPO conceptually** (2-3 hours)
   - 📺 Watch: [PPO Explained](https://www.youtube.com/watch?v=5P7I-xPq8u8)
   - 📖 Read: [Spinning Up - PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
   - 📄 Skim the [PPO Paper](https://arxiv.org/abs/1707.06347) - focus on Sections 1-3

   **Key questions to answer:**
   - Why do we "clip" in PPO?
   - What is the advantage function?
   - Why is PPO better than basic policy gradient?

2. **Study reference code** (2 hours)
   - Look at [CleanRL PPO](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py)
   - Don't understand everything - just get the big picture
   - Trace through the main training loop

3. **Implement PPO step-by-step** (4-6 hours)
   - Follow [Week 1 Assignment 2](week1/assignments/assignment2_ppo.md)
   - Start with the networks (Actor-Critic)
   - Then the buffer
   - Then the training loop
   - Test each component separately!

**💡 Pro tip:** Copy working code first, understand it, then modify it.

### Day 6-7: Build Trading Environment (8 hours)

**Goal:** Create a simple trading environment.

**Start simple! Don't build a full market simulator.**

1. **Simplest version** (2 hours)
   ```python
   # Your first trading env - just buy/sell/hold
   class SimpleTradingEnv:
       def __init__(self):
           self.position = 0  # -1 (short), 0 (neutral), 1 (long)
           self.price = 100
           
       def step(self, action):
           # action: 0=sell, 1=hold, 2=buy
           old_position = self.position
           
           # Update position
           if action == 0:
               self.position = -1
           elif action == 2:
               self.position = 1
           
           # Price changes randomly (for now)
           price_change = np.random.randn()
           self.price += price_change
           
           # Reward = profit from position
           reward = old_position * price_change
           
           return obs, reward, done, truncated, info
   ```

2. **Test it with your PPO agent** (3 hours)
   - Can your agent learn to trade in this simple environment?
   - Try different reward functions

3. **Add complexity gradually** (3 hours)
   - Add order book features
   - Add transaction costs
   - Make price changes more realistic

**Don't try to be perfect!** Start simple, add complexity later.

## 🆘 When You Get Stuck

### "My code doesn't run!"

1. ✅ Read the error message carefully
2. ✅ Google the error
3. ✅ Check the [FAQ](shared/FAQ.md)
4. ✅ Look at reference implementations
5. ✅ Ask for help (that's what mentors are for!)

### "My agent isn't learning!"

This is **super common**. Debug checklist:

```python
# 1. Is the environment working?
env = gym.make("CartPole-v1")
obs, _ = env.reset()
print(f"Observation: {obs}")  # Should be 4 numbers

# 2. Can I get rewards?
total_reward = 0
for _ in range(100):
    action = env.action_space.sample()
    obs, reward, done, truncated, _ = env.step(action)
    total_reward += reward
    if done or truncated:
        break
print(f"Random policy reward: {total_reward}")  # Should be > 0

# 3. Is my network predicting something?
import torch
model = MyPolicyNetwork()
obs_tensor = torch.FloatTensor(obs)
output = model(obs_tensor)
print(f"Network output: {output}")  # Should be reasonable numbers

# 4. Is loss decreasing?
# Plot your loss curves - should decrease initially at least
```

### "I don't understand the math!"

**That's okay!** You can still implement algorithms.

**Strategy:**
1. Understand the **intuition** (videos help!)
2. Follow the **code** (reference implementations)
3. Come back to the **math** later (when curious)

**Example:** Don't worry about deriving PPO's objective. Just understand:
- "We want to improve the policy"
- "But not change it too much"
- "Clipping prevents big changes"

## 📚 Learning Resources by Type

### If you learn by watching:
- 📺 [David Silver's course](https://www.youtube.com/watch?v=2pWv7GOvuf0&list=PLqYmG7hTraZDM-OYHWgPebj2MfCFzFObQ)
- 📺 [Arxiv Insights - RL playlist](https://www.youtube.com/c/ArxivInsights)

### If you learn by reading:
- 📖 [Spinning Up in Deep RL](https://spinningup.openai.com/en/latest/)
- 📖 [Lil'Log blog](https://lilianweng.github.io/posts/2018-02-19-rl-overview/)

### If you learn by doing:
- 💻 [CleanRL implementations](https://github.com/vwxyzjn/cleanrl)
- 💻 [HuggingFace Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit0/introduction)

### If you like interactive:
- 🎮 [Karpathy's REINFORCEjs](https://cs.stanford.edu/people/karpathy/reinforcejs/)
- 🎮 [OpenAI Gym environments](https://gymnasium.farama.org/)

## ✅ Week 1 Success Criteria

**By end of Week 1, you should have:**

✅ Working Python environment  
✅ Trained agent on CartPole (>400 reward)  
✅ Implemented PPO (even if buggy)  
✅ Basic trading environment (even if simple)  
✅ Learning curves plotted  
✅ Understanding of core RL concepts  

**It's OK if:**
- ❌ You don't understand all the math
- ❌ Your PPO isn't perfectly optimized
- ❌ Your trading env is super simple
- ❌ You looked at solutions for help

**Not OK if:**
- ❌ You just copied code without understanding anything
- ❌ You didn't actually run any experiments
- ❌ You can't explain what your agent is doing

## 💪 Mindset Tips

**RL is hard!** Even for experts. You will:
- Get frustrated (normal!)
- Have bugs (everyone does!)
- Spend hours debugging (that's learning!)
- Feel stuck sometimes (ask for help!)

**But you will also:**
- See your agent learn (amazing feeling!)
- Understand powerful algorithms (valuable skill!)
- Build cool projects (portfolio material!)
- Join a great community (welcoming people!)

## 📅 Pacing Yourself

**Don't rush!** This is a 4-week intensive project.

**Suggested pace:**
- **Week 1:** 30-40 hours (includes learning time)
- **Week 2:** 25-35 hours (less learning, more implementing)
- **Week 3:** 25-35 hours
- **Week 4:** 20-30 hours (experiments + writing)

**Total: ~100-140 hours over 4 weeks**

This is **intensive** but doable!

**⚠️ Important:** Take breaks! Your brain needs rest to learn.

## 🎯 Next Steps

**Ready to start?**

1. ✅ Read this entire document
2. ✅ Set up your environment ([Setup Guide](setup/setup_guide.md))
3. ✅ Head to [Week 1](week1/README.md)
4. ✅ Join discussion forum / contact mentor
5. ✅ Start learning!

**Questions before starting?**
- Check the [FAQ](shared/FAQ.md)
- Ask your mentor
- Post on discussion board

---

## 🎉 You've Got This!

Thousands of students have learned RL. You can too!

**Remember:**
- Start simple
- Build incrementally
- Debug systematically
- Ask for help
- Celebrate small wins
- Have fun! 🚀

**Now go to [Week 1](week1/README.md) and let's start learning!**
