# Week 2: Multi-Agent Reinforcement Learning

Welcome to Week 2! This week we transition from single-agent to multi-agent settings, where multiple learning agents interact simultaneously.

## 🎯 Learning Objectives

- Understand the challenges of multi-agent learning
- Implement independent learners and centralized training
- Handle non-stationarity in learning environments
- Implement MADDPG algorithm
- Analyze emergent behaviors

## 📚 Core Concepts

### The Multi-Agent Challenge

In multi-agent RL:
- **Non-stationarity**: Other agents are learning, changing the environment dynamics
- **Credit Assignment**: Which agent contributed to the outcome?
- **Scalability**: Exponential growth in joint action space
- **Coordination**: How do agents cooperate or compete?

## 📖 Essential Reading

### Papers (Must Read)

1. **[Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments (MADDPG)](https://arxiv.org/abs/1706.02275)**
   - Lowe et al., 2017
   - Core algorithm for this week

2. **[Opponent Modeling in Deep Reinforcement Learning](https://arxiv.org/abs/1609.05559)**
   - He et al., 2016
   - Understanding other agents' strategies

3. **[The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games](https://arxiv.org/abs/2103.01955)**
   - Yu et al., 2021
   - When simple methods work well

### Background Reading

4. **[Multi-Agent Reinforcement Learning: A Selective Overview](https://arxiv.org/abs/1911.10635)**
   - Survey paper covering key concepts

5. **[Emergent Complexity via Multi-Agent Competition](https://arxiv.org/abs/1710.03748)**
   - OpenAI paper on emergent behaviors

### Blog Posts & Tutorials

- [Lil'Log - Multi-Agent RL](https://lilianweng.github.io/posts/2021-05-27-cooperative-marl/)
- [Spinning Up - Multi-Agent RL Intro](https://spinningup.openai.com/en/latest/spinningup/rl_intro.html)
- [PettingZoo Documentation](https://pettingzoo.farama.org/)

## 🎥 Video Resources

1. **CS285 - Multi-Agent RL Lecture**
   - [Berkeley Deep RL - Multi-Agent](https://www.youtube.com/watch?v=Ywc4NJVkLHE)

2. **DeepMind Lectures**
   - [Multi-Agent Systems](https://www.youtube.com/watch?v=pYJ4GHs_KJg)

3. **Practical Tutorials**
   - [PettingZoo Tutorial](https://www.youtube.com/watch?v=4F3W-CrjhVw)
   - [MADDPG Implementation Guide](https://www.youtube.com/watch?v=v3D3f5bR0YU)

## 💻 Week Structure

### Days 1-2: Multi-Agent Foundations

**Topics:**
- Independent learners (IQL)
- Centralized training, decentralized execution (CTDE)
- Communication between agents
- Shared vs independent policies

**Activities:**
- Read MADDPG paper
- Set up PettingZoo environments
- Implement independent Q-learners

### Days 3-4: MADDPG Implementation

**Topics:**
- Centralized critic with decentralized actors
- Experience replay for multi-agent
- Handling variable number of agents

**Activities:**
- Implement MADDPG from scratch
- Train on simple multi-agent environments
- Compare with independent learners

### Days 5-7: Financial Markets Application

**Topics:**
- Multiple trading agents in same market
- Market impact and agent interactions
- Adversarial training scenarios

**Activities:**
- Extend LOB environment to multi-agent
- Train competing agents
- Analyze emergent market behaviors

## 📝 Assignments

### Assignment 1: Independent Learners
**Location:** `assignments/assignment1_independent.md`
- Implement IQL (Independent Q-Learning)
- Train on multi-agent particle environments
- Analyze convergence issues

### Assignment 2: MADDPG Implementation
**Location:** `assignments/assignment2_maddpg.md`
- Implement MADDPG algorithm
- Centralized critic architecture
- Train on cooperative and competitive tasks

### Assignment 3: Multi-Agent Trading
**Location:** `assignments/assignment3_trading.md`
- Extend LOB to multiple agents
- Implement market impact model
- Train competing market makers

### Assignment 4: Emergent Behaviors
**Location:** `assignments/assignment4_emergence.md`
- Analyze learned strategies
- Visualize agent interactions
- Document emergent phenomena

## 🗂️ Code Structure

```
week2/code/
├── environments/
│   ├── multi_agent_lob.py     # Multi-agent market env
│   ├── wrappers.py            # MA environment wrappers
│   └── test_envs.py           # Test environments
├── agents/
│   ├── independent_learner.py  # IQL implementation
│   ├── maddpg_agent.py        # MADDPG implementation
│   └── shared_policy.py       # Shared policy agent
├── models/
│   ├── centralized_critic.py  # Centralized critic network
│   └── actor_networks.py      # Decentralized actors
├── utils/
│   ├── replay_buffer_ma.py    # Multi-agent replay buffer
│   ├── opponent_modeling.py   # Model other agents
│   └── visualization.py       # MA visualizations
└── train_maddpg.py            # Main training script
```

## 🎓 Key Algorithms

### Independent Q-Learning (IQL)

Each agent learns independently:
```
For each agent i:
    Q_i(s, a_i) ← Q_i(s, a_i) + α[r_i + γ max Q_i(s', a'_i) - Q_i(s, a_i)]
```

**Pros:** Simple, scalable  
**Cons:** Non-stationary environment (other agents are learning)

### MADDPG

Centralized training, decentralized execution:
```
Critic: Q_i(s, a_1, ..., a_N)  # Has access to all actions during training
Actor: π_i(a_i | o_i)          # Only uses local observations at execution
```

**Pros:** Stable training, handles partial observability  
**Cons:** Requires communication during training

## 📊 Evaluation Metrics

Track these metrics:

**Training Metrics:**
- Individual agent returns
- Collective reward
- Policy divergence
- Critic loss per agent

**Behavioral Metrics:**
- Agent specialization
- Cooperation score
- Competition intensity
- Market share (for trading)

**Emergent Behavior:**
- Strategy diversity
- Adaptation to opponents
- Equilibrium convergence

## 🎯 Learning Checkpoints

By end of week, you should:

- ✅ Understand non-stationarity challenges
- ✅ Implement MADDPG algorithm
- ✅ Train agents in competitive environments
- ✅ Handle multi-agent observations and actions
- ✅ Analyze emergent behaviors
- ✅ Apply MARL to trading scenarios

## 💡 Key Insights to Discover

1. **Non-stationarity is hard:** Environment changes as agents learn
2. **CTDE helps:** Centralized critic stabilizes training
3. **Emergence happens:** Complex behaviors from simple rules
4. **Hyperparameters matter more:** MA training is more sensitive
5. **Evaluation is tricky:** Need to test against diverse opponents

## 🤔 Discussion Questions

1. Why is multi-agent learning harder than single-agent?
2. When would you use independent learners vs MADDPG?
3. How do you ensure fair credit assignment?
4. What causes emergent behaviors in MA systems?
5. How do financial markets relate to MA games?

## 📌 Pro Tips

1. **Start with 2 agents:** Easier to debug than many agents
2. **Use symmetric rewards first:** Simplifies learning
3. **Log agent-specific metrics:** Track each agent separately
4. **Visualize interactions:** Videos reveal emergent behaviors
5. **Test against fixed policies:** Evaluate robustness
6. **Curriculum learning:** Start with simpler opponents
7. **Population-based training:** Maintain diverse strategies

## 🆘 Common Issues

### Training Instability
- **Symptom:** Policies diverge or oscillate
- **Solutions:** Reduce learning rate, increase replay buffer, use target networks

### Mode Collapse
- **Symptom:** All agents learn same policy
- **Solutions:** Add noise, use different initializations, reward diversity

### Non-Convergence
- **Symptom:** Performance doesn't improve
- **Solutions:** Check reward design, verify gradient flow, tune hyperparameters

## 📚 Additional Resources

### Code Examples
- [PettingZoo Multi-Agent Environments](https://github.com/Farama-Foundation/PettingZoo)
- [MADDPG PyTorch Implementation](https://github.com/shariqiqbal2810/maddpg-pytorch)
- [RLlib Multi-Agent](https://docs.ray.io/en/latest/rllib/rllib-concepts.html#multi-agent-and-hierarchical)

### Environments to Try
- Simple Spread (cooperative)
- Simple Adversary (competitive)  
- Simple Crypto (mixed)
- SMAC (StarCraft)

### Further Reading
- [Multiagent Systems Book](http://www.masfoundations.org/)
- [Game Theory and Machine Learning](https://arxiv.org/abs/1806.02643)

## 📝 Deliverables

1. **Code:**
   - IQL and MADDPG implementations
   - Multi-agent LOB environment
   - Training scripts and configs

2. **Report (3-4 pages):**
   - Comparison: IQL vs MADDPG
   - Training stability analysis
   - Emergent behaviors observed
   - Trading strategy analysis

3. **Presentation (10-15 min):**
   - Demo trained agents interacting
   - Show learning curves
   - Discuss insights and challenges

---

## ⏭️ Next Week Preview

Week 3: Regime-Aware Adaptation
- Detecting environment changes
- HMMs and change-point detection
- Context-aware policies
- Meta-learning approaches

**Ready?** Start with [Assignment 1](assignments/assignment1_independent.md)!
