# Environment

## Python Version
- Python 3.11.3

## Key Libraries
- pandas 2.2.1
- numpy 1.26.4
- scikit-learn 1.4.2
- statsmodels 0.14.1
- scipy 1.11.4
- sentence-transformers 2.4.0
- matplotlib 3.8.2
- seaborn 0.13.2

## Additional Notes
- Stage 2 sentiment analysis requires NLTK resources: `vader_lexicon`, `stopwords`, `punkt`.
- `sentence-transformers` downloads model weights on first run (used in `src/analyse_stability_check.py`).
