# Core Research Papers

This document contains essential papers for the Multi-Agent RL with Regime Adaptation project. Papers are organized by topic.

## 📚 Foundational RL Papers

### Must Read

1. **Proximal Policy Optimization Algorithms**
   - Authors: Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O.
   - Year: 2017
   - Link: https://arxiv.org/abs/1707.06347
   - **Why read:** Core algorithm for Week 1
   - **Key takeaways:** Clipped surrogate objective, stable policy updates

2. **Soft Actor-Critic: Off-Policy Maximum Entropy Deep RL**
   - Authors: Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S.
   - Year: 2018
   - Link: https://arxiv.org/abs/1801.01290
   - **Why read:** Alternative to PPO, handles continuous actions well
   - **Key takeaways:** Maximum entropy framework, off-policy learning

3. **High-Dimensional Continuous Control Using Generalized Advantage Estimation**
   - Authors: Schulman, J., Moritz, P., Levine, S., Jordan, M., & Abbeel, P.
   - Year: 2016
   - Link: https://arxiv.org/abs/1506.02438
   - **Why read:** Foundation for variance reduction in policy gradients
   - **Key takeaways:** GAE algorithm, bias-variance tradeoff

### Background Reading

4. **Trust Region Policy Optimization**
   - Authors: Schulman, J., Levine, S., Abbeel, P., Jordan, M., & Moritz, P.
   - Year: 2015
   - Link: https://arxiv.org/abs/1502.05477
   - **Context:** Predecessor to PPO

5. **Asynchronous Methods for Deep Reinforcement Learning (A3C)**
   - Authors: Mnih, V., et al.
   - Year: 2016
   - Link: https://arxiv.org/abs/1602.01783
   - **Context:** Parallelization in RL

---

## 🤝 Multi-Agent RL Papers

### Must Read

6. **Multi-Agent Actor-Critic for Mixed Cooperative-Competitive Environments**
   - Authors: Lowe, R., Wu, Y., Tamar, A., Harb, J., Abbeel, P., & Mordatch, I.
   - Year: 2017
   - Link: https://arxiv.org/abs/1706.02275
   - **Why read:** MADDPG algorithm - core for Week 2
   - **Key takeaways:** Centralized training, decentralized execution (CTDE)

7. **The Surprising Effectiveness of PPO in Cooperative Multi-Agent Games**
   - Authors: Yu, C., Velu, A., Vinitsky, E., Wang, Y., Bayen, A., & Wu, Y.
   - Year: 2021
   - Link: https://arxiv.org/abs/2103.01955
   - **Why read:** When to use simple methods in MARL
   - **Key takeaways:** PPO can work well in multi-agent settings

8. **Emergent Complexity via Multi-Agent Competition**
   - Authors: Bansal, T., Pachocki, J., Sidor, S., Sutskever, I., & Mordatch, I.
   - Year: 2017
   - Link: https://arxiv.org/abs/1710.03748
   - **Why read:** Understanding emergent behaviors
   - **Key takeaways:** Self-play, curriculum learning

### Deep Dives

9. **Multi-Agent Reinforcement Learning: A Selective Overview**
   - Authors: Zhang, K., Yang, Z., & Başar, T.
   - Year: 2019
   - Link: https://arxiv.org/abs/1911.10635
   - **Type:** Survey paper
   - **Coverage:** Comprehensive overview of MARL field

10. **Opponent Modeling in Deep Reinforcement Learning**
    - Authors: He, H., Boyd-Graber, J., Kwok, K., & Daumé III, H.
    - Year: 2016
    - Link: https://arxiv.org/abs/1609.05559
    - **Why read:** Modeling other agents' strategies

11. **QMIX: Monotonic Value Function Factorisation for Decentralised Multi-Agent RL**
    - Authors: Rashid, T., Samvelyan, M., Schroeder, C., Farquhar, G., Foerster, J., & Whiteson, S.
    - Year: 2018
    - Link: https://arxiv.org/abs/1803.11485
    - **Why read:** Value factorization approach to MARL

12. **Counterfactual Multi-Agent Policy Gradients**
    - Authors: Foerster, J., Farquhar, G., Afouras, T., Nardelli, N., & Whiteson, S.
    - Year: 2018
    - Link: https://arxiv.org/abs/1705.08926
    - **Why read:** Credit assignment in MARL

---

## 🔄 Regime Detection & Adaptation

### Must Read

13. **Bayesian Online Changepoint Detection**
    - Authors: Adams, R. P., & MacKay, D. J.
    - Year: 2007
    - Link: https://arxiv.org/abs/0710.3742
    - **Why read:** Real-time regime detection algorithm
    - **Key takeaways:** Online inference, no hyperparameters

14. **Learning to Adapt in Dynamic, Real-World Environments Through Meta-RL**
    - Authors: Nagabandi, A., Clavera, I., Liu, S., Fearing, R. S., Abbeel, P., Levine, S., & Finn, C.
    - Year: 2019
    - Link: https://arxiv.org/abs/1803.11347
    - **Why read:** Adaptation to changing environments
    - **Key takeaways:** Meta-learning for adaptation

15. **Model-Agnostic Meta-Learning for Fast Adaptation (MAML)**
    - Authors: Finn, C., Abbeel, P., & Levine, S.
    - Year: 2017
    - Link: https://arxiv.org/abs/1703.03400
    - **Why read:** Foundation of meta-learning
    - **Key takeaways:** Learning to learn, fast adaptation

### Context-Aware Policies

16. **Universal Value Function Approximators**
    - Authors: Schaul, T., Horgan, D., Gregor, K., & Silver, D.
    - Year: 2015
    - Link: https://arxiv.org/abs/1507.04755
    - **Why read:** Context-conditioned value functions
    - **Key takeaways:** Goal-conditioned policies

17. **Context-Conditional Policy Search**
    - Authors: Kupcsik, A., Deisenroth, M. P., Peters, J., & Neumann, G.
    - Year: 2013
    - Link: https://papers.nips.cc/paper/5178-data-efficient-generalization-of-robot-skills-with-contextual-policy-search
    - **Why read:** Incorporating context into policies

### Change Detection

18. **A Survey of Methods for Time Series Change Point Detection**
    - Authors: Aminikhanghahi, S., & Cook, D. J.
    - Year: 2017
    - Link: https://link.springer.com/article/10.1007/s10115-016-0987-z
    - **Type:** Survey
    - **Coverage:** Comprehensive overview of change detection methods

---

## 💰 Financial Markets & Trading

### Market Microstructure

19. **High-Frequency Trading in a Limit Order Book**
    - Authors: Avellaneda, M., & Stoikov, S.
    - Year: 2008
    - Link: https://www.math.nyu.edu/faculty/avellane/HighFrequencyTrading.pdf
    - **Why read:** Foundation for market making
    - **Key takeaways:** Optimal execution, inventory management

20. **The High-Frequency Trading Arms Race**
    - Authors: Budish, E., Cramton, P., & Shim, J.
    - Year: 2015
    - Link: https://faculty.chicagobooth.edu/eric.budish/research/HFT-FrequentBatchAuctions.pdf
    - **Why read:** Understanding HFT dynamics

### RL for Trading

21. **Deep Reinforcement Learning for Trading**
    - Authors: Deng, Y., Bao, F., Kong, Y., Ren, Z., & Dai, Q.
    - Year: 2017
    - Link: https://arxiv.org/abs/1710.05355
    - **Why read:** Direct application of RL to trading

22. **Multi-Agent Deep RL for Liquidation Strategy**
    - Authors: Ning, B., Wongchai, P., & Warachka, M.
    - Year: 2020
    - Link: https://arxiv.org/abs/2003.06621
    - **Why read:** MARL specifically for trading

### Market Regimes

23. **Regime Switching Models**
    - Authors: Hamilton, J. D.
    - Year: 1989
    - **Classic paper:** Foundation of regime switching in economics
    - Link: https://www.jstor.org/stable/1912559

24. **Machine Learning for Market Microstructure**
    - Authors: Dixon, M. F., Halperin, I., & Bilokon, P.
    - Year: 2020
    - **Type:** Book chapter
    - **Coverage:** Modern ML approaches to markets

---

## 🧠 Meta-Learning & Transfer

25. **Meta-Learning: A Survey**
    - Authors: Hospedales, T., Antoniou, A., Micaelli, P., & Storkey, A.
    - Year: 2020
    - Link: https://arxiv.org/abs/1810.03548
    - **Type:** Survey
    - **Coverage:** Comprehensive meta-learning overview

26. **RL²: Fast Reinforcement Learning via Slow Reinforcement Learning**
    - Authors: Duan, Y., Schulman, J., Chen, X., Bartlett, P. L., Sutskever, I., & Abbeel, P.
    - Year: 2016
    - Link: https://arxiv.org/abs/1611.02779
    - **Why read:** Learning to learn in RL

27. **Model-Agnostic Meta-Learning for Fast Adaptation of Deep Networks**
    - Authors: Finn, C., Abbeel, P., & Levine, S.
    - Year: 2017
    - Link: https://arxiv.org/abs/1703.03400
    - **Why read:** MAML algorithm

---

## 🛠️ Implementation & Practical

28. **Implementation Matters in Deep RL**
    - Authors: Andrychowicz, M., et al.
    - Year: 2020
    - Link: https://arxiv.org/abs/2005.12729
    - **Why read:** Practical tips for implementing deep RL
    - **Key takeaways:** Details that matter

29. **Deep Reinforcement Learning that Matters**
    - Authors: Henderson, P., Islam, R., Bachman, P., Pineau, J., Precup, D., & Meger, D.
    - Year: 2018
    - Link: https://arxiv.org/abs/1709.06560
    - **Why read:** Reproducibility and evaluation in deep RL
    - **Key takeaways:** Statistical testing, hyperparameter sensitivity

30. **What Matters in On-Policy RL: A Large-Scale Study**
    - Authors: Andrychowicz, M., et al.
    - Year: 2020
    - Link: https://arxiv.org/abs/2006.05990
    - **Why read:** Comprehensive ablation of PPO components

---

## 📖 Books & Textbooks

### Core Textbooks

1. **Reinforcement Learning: An Introduction (2nd Edition)**
   - Authors: Sutton, R. S., & Barto, A. G.
   - Year: 2018
   - Link: http://incompleteideas.net/book/the-book-2nd.html
   - **Status:** Free online
   - **Must read chapters:** 1-4, 13

2. **Multi-Agent Systems**
   - Authors: Wooldridge, M.
   - Year: 2009
   - **Coverage:** Theoretical foundations

3. **Algorithms for Reinforcement Learning**
   - Authors: Szepesvári, C.
   - Year: 2010
   - Link: https://sites.ualberta.ca/~szepesva/RLBook.html
   - **Status:** Free PDF available

### Practical Books

4. **Deep Reinforcement Learning Hands-On (2nd Edition)**
   - Authors: Lapan, M.
   - Year: 2020
   - **Why read:** Practical PyTorch implementations

5. **Foundations of Multi-Agent Learning**
   - Authors: Shoham, Y., & Leyton-Brown, K.
   - **Coverage:** Game theory and MARL

---

## 📑 Reading Schedule

### Week 1
- [ ] PPO paper (Schulman et al., 2017)
- [ ] GAE paper (Schulman et al., 2016)
- [ ] Sutton & Barto: Chapters 1-4, 13

### Week 2
- [ ] MADDPG paper (Lowe et al., 2017)
- [ ] Multi-Agent RL Survey (Zhang et al., 2019)
- [ ] Emergent Complexity (Bansal et al., 2017)

### Week 3
- [ ] Bayesian Changepoint Detection (Adams & MacKay, 2007)
- [ ] MAML paper (Finn et al., 2017)
- [ ] Change Detection Survey (Aminikhanghahi & Cook, 2017)

### Week 4
- [ ] Implementation Matters (Andrychowicz et al., 2020)
- [ ] Deep RL that Matters (Henderson et al., 2018)
- [ ] Market-specific papers based on experiments

---

## 🔍 How to Read Papers

### First Pass (5-10 minutes)
1. Read title, abstract, introduction
2. Look at figures and captions
3. Skim conclusion
4. **Decide:** Worth reading in detail?

### Second Pass (1 hour)
1. Read carefully, but skip proofs
2. Note key points and main ideas
3. Understand the problem and approach
4. Look at experimental results

### Third Pass (3-4 hours)
1. Read everything in detail
2. Work through math and proofs
3. Question assumptions
4. Think about extensions
5. **Goal:** Could you re-implement this?

### Taking Notes

For each paper, document:
- **Main contribution:** What's new?
- **Key ideas:** Core concepts
- **Strengths:** What works well
- **Weaknesses:** Limitations
- **Relevance:** How does it apply to your project?
- **Questions:** What's unclear?

---

## 📌 Paper Implementation Tips

When implementing from papers:

1. **Start with pseudocode:** Papers often have algorithmic summaries
2. **Check reference implementations:** Look for official code
3. **Read appendices:** Critical details often hidden there
4. **Compare results:** Verify you can reproduce paper's results
5. **Ask for help:** Implementations are tricky

### Useful Code Repositories

- **CleanRL:** https://github.com/vwxyzjn/cleanrl
  - Clean, single-file implementations

- **Stable-Baselines3:** https://github.com/DLR-RM/stable-baselines3
  - Production-quality implementations

- **OpenAI Spinning Up:** https://github.com/openai/spinningup
  - Educational implementations with documentation

---

## 🌐 Additional Resources

### Online Courses
- **Spinning Up in Deep RL** (OpenAI)
- **CS285: Deep RL** (UC Berkeley)
- **David Silver's RL Course** (DeepMind/UCL)

### Blogs to Follow
- [Lil'Log](https://lilianweng.github.io/)
- [OpenAI Blog](https://openai.com/blog/)
- [DeepMind Blog](https://deepmind.com/blog)
- [BAIR Blog](https://bair.berkeley.edu/blog/)

### Communities
- r/reinforcementlearning
- r/MachineLearning
- RL Discord servers
- Twitter #RL community

---

This reading list should provide a comprehensive foundation for your project. Focus on the "Must Read" papers first, then explore others based on your interests and needs.

**Happy reading! 📖**
