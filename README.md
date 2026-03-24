# 📈 NVDA Stock Prediction with Cross-Asset Attention + XGBoost

This project explores a hybrid machine learning architecture for predicting short-term stock returns using:

- Cross-asset attention (market context)
- Multi head self attention (sequence modeling)
- Gradient boosting (XGBoost)
- Ensemble learning

---

## 🧠 Overview

The model predicts **5-day forward returns** for NVDA and converts them into trading signals:

- 🟢 BUY → return > +2%  
- 🟡 HOLD → within ±2%  
- 🔴 SELL → return < -2%  

---

## 🏗️ Architecture

<p align="center">
  <img src="assets/cross_asset_transformer_arch.svg" width="900"/>
</p>

---

## 🔍 Model Breakdown

### 1. Inputs (Multi-Asset Features)

Each asset provides ~28 features/day:
- NVDA (target)
- SPY (market)
- QQQ (tech index)
- SOXX (semiconductors)

---

### 2. Cross-Asset Attention (Stage 1)

- Each asset is projected into a shared embedding space (64-dim)
- Multi-head attention allows assets to interact:
  - NVDA attends to SPY, QQQ, SOXX
  - Captures **market influence & correlations**

---

### 3. Temporal Attention (Stage 2)

- 20-day rolling window per asset
- Learns:
  - Trends
  - Momentum shifts
  - Volatility patterns

---

### 4. Feature Aggregation

- Attention pooling → 64-dim per asset  
- Concatenation → 256-dim vector  

---

### 5. Dual Prediction Heads

#### 🔹 Transformer Head
- Outputs logits for:
  - SELL / HOLD / BUY

#### 🔹 XGBoost Head
- Trained on engineered features
- Outputs probability distribution

---

### 6. Weighted Ensemble

Final prediction:
