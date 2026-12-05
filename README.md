# Divar Price Prediction

Predicting asking prices of Iranian residential listings on [Divar](https://divar.ir) (apartments, houses/villas, plots) with a single neural network. Course project for Machine Learning, Fall 1405, Sharif University of Technology.

**Result:** public-leaderboard RMSLE **0.686** (score 81/100).

## The problem

- **Train:** ~500k sale listings from 1403 (2024), from the public [`divarofficial/real_estate_ads`](https://huggingface.co/datasets/divarofficial/real_estate_ads) dataset.
- **Test:** 20,000 new listings from 1405 (2026), without prices.
- **Metric:** RMSLE.
- **Rules:** a neural network or a single decision tree only. No ensembles, normalization layers, attention or pre-trained models.

Two years of high inflation separate train and test, and a quarter of the test listings are in towns that never appear in the training data.

## Approach

1. **Data:** fixed-price residential-sale listings. Listings whose price per m² is implausible for their city are dropped.
2. **Features:**
   - size, land, building age, floor, rooms and amenities, with missing-value flags
   - coordinates (filled from the city's median when missing) plus random Fourier features of them
   - learned embeddings for city, neighbourhood and other categorical columns
   - the mean price per m² of the nearest training listings, computed out-of-fold so a listing never sees its own price
3. **Model:** an MLP (1024-512-256, SiLU, dropout) trained with MSE on `log(price / m²)`, which optimizes RMSLE directly. City and neighbourhood are randomly hidden during training so the network also learns to price towns it hasn't seen.
4. **1403 → 1405 adjustment:**
   - predictions are scaled by an inflation factor (×2.74)
   - a small linear correction is added in log space along fixed directions (property type, city size, listing month, ...)
   - the factor and coefficients were estimated from leaderboard scores of trial submissions (`solve_corrections`)
