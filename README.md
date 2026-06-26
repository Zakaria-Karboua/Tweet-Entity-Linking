# Tweet Entity Linking System (TELS)

## About This Project
**Context**: This repository was built as the capstone project for the **Data Mining II** course. It is intended as a hands-on, educational exploration of Entity Linking (EL) techniques rather than a production system.

TELS is a complete Entity Linking pipeline tailored to short, noisy text such as tweets. Given a piece of text, it detects mentions of real-world entities and maps them to the corresponding Wikipedia pages, while explicitly accounting for Twitter-specific quirks like hashtags and casual, ungrammatical phrasing.

## How It Works

A raw tweet first goes through **preprocessing**, where URLs, @mentions, and special characters are stripped away. The key step here is breaking CamelCase hashtags into their constituent words — turning something like `#TheForceAwakens` into "The Force Awakens" — since this is what makes meaningful n-gram generation and dictionary matching possible in the first place.

From the cleaned text, the system moves into **candidate generation**. N-grams are built across the full span of the tweet, and each one is checked against a dictionary-based lookup backed by an LMDB inverted index to surface possible matching entities. At the same time, additional context for each candidate — PageRank, PageViews, category tags — is pulled from a fast key-value store, drawing on a small internal knowledge base of entity information.

Each mention-entity pair is then passed through **feature extraction**, where a rich feature vector is computed: Commonness (CMNS), capturing how often a given anchor text has historically pointed to that page; Contextual Overlap, the Jaccard similarity between the tweet's tokens and the entity's associated text; Graph Metrics like PageRank and PageViews as a proxy for general popularity; and Coherence, measuring how semantically related the mention is to the candidate entity.

These features finally feed into the **ranking stage**, where three models compete to score and select the correct entity link: a custom PyTorch **DNN** with residual blocks, batch normalization, and dropout, built for strong generalization; **XGBoost**, a gradient-boosted tree model that performs especially well on data close to the training distribution; and an **SVM** with a polynomial kernel, included as a simpler linear baseline. The output of this stage is the final set of linked entities for the tweet.

## Why It's Built This Way

### Handling Noisy Text
Tweets are notoriously informal, which makes preprocessing a critical part of the pipeline. Most standard tokenizers treat hashtags as opaque, unsplittable tokens. By decomposing CamelCase hashtags back into readable phrases (e.g., turning a hashtag into "The Force Awakens"), the system can recover their semantic meaning and correctly link them to entities.

### Choosing the Models
*   **XGBoost** handles non-linear interactions between features well and is a strong performer on structured/tabular data.
*   **DNN** was added to test whether deep learning could extract latent patterns and generalize better to unseen data (evaluated on NEEL-Dev).
*   **SVM** acts as a sanity-check baseline, confirming that the more complex models genuinely outperform a simpler approach.

## Getting Started

### Requirements
*   Python 3.10+
*   PyTorch, Scikit-learn, XGBoost, LMDB

### Setup
Clone the repo and install the dependencies:
```bash
pip install -r requirements.txt
```

### Running Inference
To extract and link entities from a single tweet:
```bash
python infer.py --tweet "Obama visited the White House today" --model xgboost
```

### Running Evaluation
To benchmark the system across all available datasets:
```bash
python run_evaluation.py
```

## Results
TELS was benchmarked against three standard datasets (NEEL2016, Mena, Meij):
- **TagMe API**: F1 ≈ 0.85 — the established state-of-the-art baseline.
- **TELS (XGBoost/DNN)**: F1 ≈ 0.60–0.78 — solid local performance, achieved without relying on an external API or its associated latency.
