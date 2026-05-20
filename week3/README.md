# Week 3: Regime-Aware Policy Adaptation

Welcome to Week 3! This week focuses on building systems that detect and adapt to different environmental regimes.

## 🎯 Learning Objectives

- Understand regime detection techniques
- Implement Hidden Markov Models for regime inference
- Build change-point detection systems
- Integrate regime awareness into RL policies
- Apply to financial market regimes

## 📚 Core Concepts

### What is a Regime?

A **regime** is a persistent pattern or mode of environment behavior:
- **Market regimes:** Bull market, bear market, high volatility, low volatility
- **Opponent regimes:** Aggressive, defensive, cooperative
- **Environment regimes:** Different dynamics, reward structures, or constraints

### Why Regime-Aware RL?

1. **Non-stationarity:** Real environments change over time
2. **Transfer learning:** Policies learned in one regime may fail in another
3. **Adaptation:** Quick adaptation to regime changes improves performance
4. **Interpretability:** Understanding regimes aids decision-making

## 📖 Essential Reading

### Papers (Must Read)

1. **[Hidden Markov Models for Time Series](https://www.amazon.com/Hidden-Markov-Models-Time-Monographs/dp/1584885734)**
   - Zucchini & MacDonald
   - Foundation for regime detection

2. **[Bayesian Online Changepoint Detection](https://arxiv.org/abs/0710.3742)**
   - Adams & MacKay, 2007
   - Real-time regime change detection

3. **[Context-Dependent Policy Search](https://arxiv.org/abs/1906.00231)**
   - Teh et al., 2019
   - Integrating context into policies

4. **[Learning to Adapt in Dynamic, Real-World Environments](https://arxiv.org/abs/1803.11347)**
   - OpenAI, 2018
   - Adaptive RL agents

### Financial Markets Specific

5. **[Regime Switching Models in Finance](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3448065)**
   - Market regime detection literature

6. **[Deep Learning for Market Regime Detection](https://arxiv.org/abs/1801.03018)**
   - Modern approaches to regime classification

### Background Reading

- [Change Point Detection Review](https://arxiv.org/abs/1801.00718)
- [Meta-Learning: A Survey](https://arxiv.org/abs/1810.03548)

## 🎥 Video Resources

1. **Hidden Markov Models**
   - [HMM Tutorial - Stanford](https://www.youtube.com/watch?v=TPRoLreU9lA)
   - [HMM for Sequence Modeling](https://www.youtube.com/watch?v=jY2E6ExLxaw)

2. **Change Point Detection**
   - [Bayesian Changepoint Detection](https://www.youtube.com/watch?v=7n9c2gH8w6w)
   - [Ruptures Library Tutorial](https://www.youtube.com/watch?v=4F3W-CrjhVw)

3. **Meta-Learning**
   - [Chelsea Finn - Meta-Learning](https://www.youtube.com/watch?v=0rZtSwNOTQo)
   - [MAML Explained](https://www.youtube.com/watch?v=vT1okz5dN-M)

## 💻 Week Structure

### Days 1-2: Regime Detection Foundations

**Topics:**
- Hidden Markov Models (HMMs)
- Change-point detection algorithms
- LSTM-based sequence models
- Feature engineering for regime detection

**Activities:**
- Implement HMM from scratch
- Test on synthetic regime-switching data
- Compare detection methods

### Days 3-4: Integration with RL

**Topics:**
- Context-conditioned policies
- Modular policy architectures
- Online regime detection during training
- Curriculum learning across regimes

**Activities:**
- Build regime-conditioned policy networks
- Implement online HMM inference
- Train policies with regime labels

### Days 5-7: Financial Market Application

**Topics:**
- Market regime identification
- Volatility regimes
- Trend vs mean-reversion regimes
- Adaptive trading strategies

**Activities:**
- Detect regimes in market data
- Train regime-specific policies
- Build adaptive agent that switches policies
- Evaluate across regime transitions

## 📝 Assignments

### Assignment 1: Regime Detection Methods
**Location:** `assignments/assignment1_detection.md`
- Implement HMM for regime detection
- Implement change-point detection (PELT, BOCD)
- Compare methods on synthetic data
- Apply to real market data

### Assignment 2: Context-Conditioned Policies
**Location:** `assignments/assignment2_context.md`
- Build regime-aware policy architecture
- Train with regime labels
- Implement online regime inference
- Test adaptation speed

### Assignment 3: Adaptive Trading Agent
**Location:** `assignments/assignment3_adaptive.md`
- Detect market regimes
- Train regime-specific policies
- Build meta-controller for regime switching
- Evaluate on historical data

### Assignment 4: Ablation & Analysis
**Location:** `assignments/assignment4_analysis.md`
- Compare: regime-aware vs regime-agnostic
- Analyze adaptation dynamics
- Test on regime transitions
- Document findings

## 🗂️ Code Structure

```
week3/code/
├── regime_detection/
│   ├── hmm.py                  # HMM implementation
│   ├── changepoint.py          # Change-point detection
│   ├── lstm_detector.py        # LSTM-based detector
│   └── feature_extraction.py  # Features for detection
├── agents/
│   ├── context_policy.py       # Context-conditioned policy
│   ├── modular_agent.py        # Modular policy architecture
│   ├── meta_controller.py      # Regime switching logic
│   └── adaptive_agent.py       # Combined adaptive agent
├── models/
│   ├── regime_encoder.py       # Encode regime into latent
│   ├── policy_bank.py          # Multiple policies per regime
│   └── regime_predictor.py     # Predict regime from history
├── environments/
│   ├── regime_switching_env.py # Env with regime switches
│   ├── market_regimes.py       # Market regime simulator
│   └── regime_generators.py    # Synthetic regime data
├── utils/
│   ├── regime_metrics.py       # Detection accuracy metrics
│   ├── visualization.py        # Regime visualizations
│   └── data_loader.py          # Load market data
└── train_adaptive.py           # Main training script
```

## 🧮 Key Algorithms

### Hidden Markov Model (HMM)

**Model:**
```
States: S = {s_1, ..., s_K}  (latent regimes)
Observations: O = {o_1, ..., o_T}
Transition: P(s_t | s_{t-1})
Emission: P(o_t | s_t)
```

**Inference:**
- Forward-backward algorithm (offline)
- Viterbi algorithm (most likely sequence)
- Online filtering (real-time)

### Bayesian Online Changepoint Detection (BOCD)

**Idea:** Maintain distribution over "run length" (time since last changepoint)

**Update:**
```
P(r_t | o_{1:t}) ∝ P(o_t | r_t, o_{1:t-1}) * P(r_t | o_{1:t-1})
```

**Advantage:** Online, probabilistic, no hyperparameters

### Context-Conditioned Policy

**Architecture:**
```
Policy: π(a | s, c)
where:
  s = current state
  c = regime context (detected or given)
```

**Training approaches:**
1. **Supervised:** Train with regime labels
2. **Unsupervised:** Learn regime representation jointly
3. **Meta-learning:** MAML-style adaptation

## 📊 Evaluation Metrics

### Regime Detection
- **Accuracy:** Correct regime identification
- **Precision/Recall:** Per-regime performance
- **Detection delay:** Time to detect regime change
- **False alarm rate:** Incorrect change detections

### Policy Performance
- **Return per regime:** Performance in each regime
- **Adaptation speed:** Episodes to adapt after regime change
- **Transfer:** Performance in new regimes
- **Robustness:** Performance during transitions

### Trading-Specific
- **Sharpe ratio per regime**
- **Drawdown during transitions**
- **Regime-switch timing accuracy**

## 🎓 Learning Checkpoints

By end of week, you should:

- ✅ Implement HMMs and change-point detection
- ✅ Build regime-aware policy architectures
- ✅ Detect regimes in financial data
- ✅ Train adaptive agents
- ✅ Evaluate regime adaptation
- ✅ Understand meta-learning basics

## 💡 Key Insights

1. **Detection accuracy matters:** Poor detection → poor adaptation
2. **Tradeoff: sensitivity vs stability:** Fast detection vs false alarms
3. **Regime representation:** How to encode regime as input?
4. **Exploration in new regimes:** Need to explore to adapt
5. **Curriculum across regimes:** Progressive difficulty helps

## 🤔 Discussion Questions

1. How do you choose the number of regimes in HMM?
2. When would you use HMM vs change-point detection?
3. How quickly should an agent adapt to regime changes?
4. What features are most informative for regime detection?
5. How do you handle rare regimes with limited data?

## 📌 Pro Tips

1. **Start with oracle regimes:** Test with known regimes first
2. **Visualize regime sequences:** Plot detected vs true regimes
3. **Synthetic data helps:** Test detection on controlled data
4. **Feature engineering matters:** Choose informative features
5. **Smoothing helps:** Don't react to every noisy signal
6. **Ensemble methods:** Combine multiple detectors
7. **Online learning:** Update models with new data

## 🆘 Common Issues

### Detection Problems
- **Too sensitive:** Use smoothing, increase threshold
- **Too slow:** Use more informative features, reduce lookback
- **Poor accuracy:** Need better features or more training data

### Adaptation Problems  
- **Slow adaptation:** Increase learning rate, reduce replay buffer
- **Catastrophic forgetting:** Use experience replay, regularization
- **Overfitting to regimes:** Need more diverse training regimes

## 📚 Additional Resources

### Libraries
- [hmmlearn](https://hmmlearn.readthedocs.io/) - HMM implementation
- [ruptures](https://centre-borelli.github.io/ruptures-docs/) - Change-point detection
- [statsmodels](https://www.statsmodels.org/) - Regime switching models

### Datasets
- [Yahoo Finance](https://finance.yahoo.com/) - Historical market data
- [Crypto data](https://www.cryptodatadownload.com/) - Cryptocurrency markets
- [LOBSTER](https://lobsterdata.com/) - Limit order book data

### Code Examples
- [HMM Examples](https://github.com/hmmlearn/hmmlearn/tree/main/examples)
- [Ruptures Tutorial](https://github.com/deepcharles/ruptures)
- [Market Regime Detection](https://github.com/hudson-and-thames/mlfinlab)

## 📝 Deliverables

1. **Code:**
   - HMM and change-point implementations
   - Regime-aware agent
   - Market regime detector
   - Evaluation scripts

2. **Report (4-5 pages):**
   - Detection method comparison
   - Regime identification in market data
   - Adaptive agent performance analysis
   - Ablation study results

3. **Presentation (15 min):**
   - Demo regime detection on real data
   - Show adaptive agent in action
   - Visualize regime transitions
   - Discuss insights and challenges

4. **Regime Analysis Document:**
   - Identified market regimes
   - Characteristics of each regime
   - Strategy recommendations per regime

---

## ⏭️ Next Week Preview

Week 4: Final Experiments & Analysis
- Comprehensive evaluation
- Ablation studies
- Documentation and presentation
- Final report writing

**Ready?** Start with [Assignment 1](assignments/assignment1_detection.md)!
