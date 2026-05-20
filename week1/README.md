# Week 1: Single-Agent RL Foundations

Welcome to Week 1! This week focuses on building a solid foundation in reinforcement learning and implementing a single-agent baseline.

## 🎯 Learning Objectives

By the end of this week, you will:
- Master the fundamentals of RL (MDPs, value functions, policy gradients)
- Set up a simulation environment for financial markets
- Implement PPO or SAC from scratch
- Train and evaluate a single-agent baseline
- Understand the basics of limit order books

## 📚 Theory & Resources

### Day 1-2: RL Fundamentals Refresher

#### Core Concepts
1. **Markov Decision Processes (MDPs)**
2. **Value Functions & Bellman Equations**
3. **Policy Gradients**
4. **Actor-Critic Methods**

#### 📖 Reading Materials

**Essential Papers:**
- [Sutton & Barto - Reinforcement Learning: An Introduction (Chapters 1-4, 13)](http://incompleteideas.net/book/the-book-2nd.html)
- [Spinning Up in Deep RL - Introduction](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)

**Blog Posts:**
- [Lil'Log - Policy Gradient Algorithms](https://lilianweng.github.io/posts/2018-04-08-policy-gradient/)
- [The 37 Implementation Details of PPO](https://iclr-blog-track.github.io/2022/03/25/ppo-implementation-details/)
- [OpenAI Spinning Up - Key Papers](https://spinningup.openai.com/en/latest/spinningup/keypapers.html)

#### 🎥 Video Lectures

1. **David Silver's RL Course (DeepMind)**
   - [Lecture 1: Introduction to RL](https://www.youtube.com/watch?v=2pWv7GOvuf0)
   - [Lecture 2: MDPs](https://www.youtube.com/watch?v=lfHX2hHRMVQ)
   - [Lecture 7: Policy Gradient Methods](https://www.youtube.com/watch?v=KHZVXao4qXs)

2. **Stanford CS234: Reinforcement Learning**
   - [Full Playlist](https://www.youtube.com/playlist?list=PLoROMvodv4rOSOPzutgyCTapiGlY2Nd8u)
   - Watch Lectures 1-4

3. **Practical Implementation**
   - [PyTorch PPO Tutorial](https://www.youtube.com/watch?v=MEt6rrxH8W4)
   - [Understanding PPO](https://www.youtube.com/watch?v=5P7I-xPq8u8)

### Day 3-4: PPO/SAC Deep Dive

#### PPO (Proximal Policy Optimization)

**Papers:**
- [Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347) - Schulman et al., 2017
- Read: [resources/ppo_explained.md](resources/ppo_explained.md)

**Key Resources:**
- [Spinning Up - PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html)
- [PPO Implementation Guide](https://costa.sh/blog-the-32-implementation-details-of-ppo.html)

#### SAC (Soft Actor-Critic)

**Papers:**
- [Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL](https://arxiv.org/abs/1801.01290) - Haarnoja et al., 2018
- Read: [resources/sac_explained.md](resources/sac_explained.md)

**Key Resources:**
- [Spinning Up - SAC](https://spinningup.openai.com/en/latest/algorithms/sac.html)
- [SAC Tutorial Blog](https://towardsdatascience.com/soft-actor-critic-demystified-b8427df61665)

### Day 5-7: Financial Markets & Implementation

#### Limit Order Books

**Understanding Market Microstructure:**
- [Introduction to Market Microstructure](https://www.quantstart.com/articles/introduction-to-market-microstructure/)
- [Order Book Dynamics](https://github.com/claudio-ICL/LOB)

**Videos:**
- [How Order Books Work](https://www.youtube.com/watch?v=KEkUOi_fxoY)
- [Market Making Explained](https://www.youtube.com/watch?v=g7n1X8pKmCE)

**Blog Posts:**
- [Building a Limit Order Book](https://web.archive.org/web/20110219163448/http://howtohft.wordpress.com/2011/02/15/how-to-build-a-fast-limit-order-book/)
- Read: [resources/lob_primer.md](resources/lob_primer.md)

## 💻 Assignments

### Assignment 1: RL Fundamentals (Due: Day 2)
**Location:** `assignments/assignment1_fundamentals.md`

Implement basic RL concepts from scratch:
- Value iteration on GridWorld
- Policy gradients on CartPole
- Compare different exploration strategies

### Assignment 2: PPO Implementation (Due: Day 5)
**Location:** `assignments/assignment2_ppo.md`

Implement PPO algorithm:
- Build the PPO agent
- Train on simple environments (CartPole, Pendulum)
- Visualize learning curves
- Experiment with hyperparameters

### Assignment 3: Environment Setup (Due: Day 6)
**Location:** `assignments/assignment3_environment.md`

Create the trading environment:
- Implement a simple limit order book simulator
- Define state space (prices, volumes, positions)
- Define action space (buy/sell/hold with quantities)
- Design reward function

### Assignment 4: Single-Agent Baseline (Due: Day 7)
**Location:** `assignments/assignment4_baseline.md`

Train your first trading agent:
- Apply PPO/SAC to the LOB environment
- Train for sufficient episodes
- Evaluate performance metrics
- Create baseline results for comparison

## 🔨 Code Structure

```
week1/code/
├── environments/
│   ├── __init__.py
│   ├── gridworld.py           # Simple env for learning
│   ├── lob_env.py             # Limit order book environment
│   └── wrappers.py            # Environment wrappers
├── agents/
│   ├── __init__.py
│   ├── ppo_agent.py           # PPO implementation
│   ├── sac_agent.py           # SAC implementation
│   └── base_agent.py          # Base agent class
├── models/
│   ├── __init__.py
│   ├── policy_networks.py     # Policy network architectures
│   └── value_networks.py      # Value network architectures
├── utils/
│   ├── __init__.py
│   ├── replay_buffer.py       # Experience replay
│   ├── logger.py              # Training logger
│   └── plotting.py            # Visualization tools
└── train.py                   # Main training script
```

## 📊 Evaluation Metrics

Track these metrics for your baseline:
- **Training Metrics:**
  - Episode returns
  - Policy loss
  - Value loss
  - KL divergence (for PPO)
  - Entropy
  
- **Trading Metrics:**
  - Cumulative P&L
  - Sharpe ratio
  - Maximum drawdown
  - Win rate
  - Average trade duration

## 🎓 Learning Checkpoints

By end of week, you should be able to:

- ✅ Explain MDPs, value functions, and policy gradients
- ✅ Implement PPO or SAC from research papers
- ✅ Design an RL environment following Gymnasium API
- ✅ Train agents and visualize learning curves
- ✅ Understand basic market microstructure
- ✅ Evaluate trading agent performance

## 📝 Deliverables

1. **Code Submission:**
   - All assignments completed
   - PPO/SAC implementation working
   - LOB environment functional
   - Baseline agent trained

2. **Written Report (1-2 pages):**
   - Environment design choices
   - Algorithm selection rationale
   - Training results and observations
   - Challenges encountered

3. **Presentation (5-10 min):**
   - Demo your trained agent
   - Show learning curves
   - Discuss design decisions

## 🤔 Discussion Questions

Think about these as you work:

1. Why is the credit assignment problem hard in RL?
2. What are the tradeoffs between on-policy (PPO) and off-policy (SAC) methods?
3. How does the choice of reward function affect learning?
4. What makes financial markets challenging for RL?
5. How would you detect if your agent is overfitting?

## 📌 Pro Tips

1. **Start Simple:** Get CartPole working before moving to complex environments
2. **Debug Systematically:** Use simple environments to isolate issues
3. **Log Everything:** Use TensorBoard or Weights & Biases
4. **Visualize Often:** Plot learning curves, episode rollouts, actions
5. **Read the Code:** Stable-Baselines3 is excellent reference code
6. **Hyperparameters Matter:** PPO is sensitive to learning rate and clip epsilon
7. **Normalize Inputs:** Scale observations to reasonable ranges

## 🆘 Getting Help

- **Stuck on theory?** Review the video lectures
- **Code not working?** Check `solutions/` for reference implementations
- **Environment issues?** See `shared/FAQ.md`
- **Need clarification?** Ask your mentor

## 📚 Additional Resources

### Code References
- [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3)
- [CleanRL](https://github.com/vwxyzjn/cleanrl)
- [Spinning Up implementations](https://github.com/openai/spinningup)

### Books
- Sutton & Barto - Reinforcement Learning: An Introduction (2nd ed)
- Maxim Lapan - Deep Reinforcement Learning Hands-On

### Communities
- r/reinforcementlearning
- RL Discord servers
- Stack Overflow [reinforcement-learning] tag

---

## ⏭️ Next Week Preview

In Week 2, we'll extend to multi-agent settings where multiple agents learn simultaneously. Get ready for:
- Independent learners vs. centralized training
- Non-stationarity challenges
- MADDPG algorithm
- Emergent behaviors

**Ready to begin?** Start with [Assignment 1](assignments/assignment1_fundamentals.md)!
