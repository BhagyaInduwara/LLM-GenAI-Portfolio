# Lab 01 — Machine Learning: Sentiment Analysis with Traditional ML

## Laboratory session

**Lab 01:** Sentiment analysis with traditional machine learning · **Module:** PUSL3205 — Large Language Models and Generative AI · **Week 1:** NLP Foundations

## Objective

Build a sentiment classifier *without* deep learning: clean review text, turn it into Bag-of-Words vectors, and train
a Logistic Regression model to label reviews as positive or negative. This is the classical NLP pipeline from the
Week 1 lecture, and the baseline that later labs (Transformers, LLMs) improve on.

## Tasks and implementation

Notebook: [notebook/sentiment_analysis_traditional_ml.ipynb](notebook/sentiment_analysis_traditional_ml.ipynb). It covers all 8 lab-sheet steps:

| Step | What I did | Code |
|---|---|---|
| 1. Load data | Downloaded the UCI [Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences) dataset: 2,748 one-sentence reviews from Amazon, IMDb and Yelp, labelled 1 (positive) or 0 (negative) | `urllib`, `pandas.read_csv` |
| 2. Clean text | Lowercase, remove punctuation and digits, collapse whitespace | `clean_text()` with `re` |
| 3. Explore | Example reviews, class balance, most frequent words per class (stop words removed) | `Counter`, NLTK stop words, `seaborn` |
| 4. Split | 80/20 train/test, stratified so both sets keep the same positive/negative ratio | `train_test_split(stratify=…)` |
| 5. Bag-of-Words | One column per vocabulary word, counting how often it appears in each review | `CountVectorizer` |
| 6. Train | Logistic Regression | `LogisticRegression(max_iter=1000)` |
| 7. Evaluate | Accuracy, precision, recall, F1, confusion matrix | `classification_report`, `confusion_matrix` |
| 8. New sentences | Classified 3 sentences that are not in the dataset | `vectorizer.transform` → `model.predict` |

No starter code was provided for this lab.

## Results and evidence

- **Dataset:** 2,748 reviews, almost perfectly balanced (1,386 positive, 1,362 negative). Train 2,198 / test 550.
- **Vocabulary:** 4,610 distinct words, so each review becomes a 4,610-dimensional (mostly zero) vector.

**Test-set performance**

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Negative | 0.80 | 0.83 | 0.82 |
| Positive | 0.83 | 0.79 | 0.81 |
| **Accuracy** | | | **0.81** (447 of 550 correct) |

![Confusion matrix](screenshots/confusion_matrix.png)

**Most frequent words** (stop words removed)
- Positive: great (190), good (172), phone, movie, film, one, really, food, best, like
- Negative: movie (93), **bad (92)**, phone, one, film, dont, like, food, time, place, **good (56)**

**New sentences**

| Sentence | Prediction |
|---|---|
| This product completely exceeded my expectations, I love it! | positive ✅ |
| Terrible service and the food was cold, never coming back. | negative ✅ |
| It was okay, nothing special but not bad either. | negative ❌ (this is neutral-to-mildly-positive) |

Charts: [label distribution](screenshots/label_distribution.png), [confusion matrix](screenshots/confusion_matrix.png). All outputs are saved in the notebook.

## Observations

1. **81% accuracy from simple word counts** is a solid baseline for such a small model and dataset, and the errors are
   balanced (46 false positives, 57 false negatives).
2. **Bag-of-Words ignores word order and context.** "Good" appears 56 times in *negative* reviews ("not good", "good
   but…"), and "not bad either" was classified negative, because "bad" counts as a negative word whatever comes before
   it. These are the limits of BoW from the Week 1 slides, and the reason for embeddings and Transformers.
3. **The model only knows two classes.** There is no "neutral" label, so a lukewarm sentence has to be forced into
   positive or negative.
4. **A preprocessing bug:** removing punctuation without adding a space merged words. "45 minutes.MAJOR PROBLEMS" became
   "minutesmajor problems", turning two useful words into one unknown token. Replacing punctuation with a space
   would fix this.
5. **Domain words dominate both classes** ("phone", "movie", "food", "place"), because the reviews come from three
   domains. They carry no sentiment, but the model still has to learn to ignore them.

## Learning outcomes

- The classical NLP pipeline end to end: cleaning → tokenisation → vectorisation → classifier → evaluation.
- How Bag-of-Words represents text, and why it loses negation and context.
- Why a stratified train/test split matters, and how to read precision, recall, F1 and a confusion matrix.
- A concrete baseline (81%) to compare against the neural and LLM-based approaches in later labs.

## Resources (from lecturer)

- [Week 1.pdf](../Course-Notes/week-01-nlp-foundations/resources/Week%201.pdf) — Lesson 1 slides: NLP tasks, text preprocessing, text representation (one-hot, BoW, N-grams, Word2Vec, BERT), and neural architectures (RNN, LSTM, CNN, Transformer).
- [Lab sheet 1.pdf](../Course-Notes/week-01-nlp-foundations/resources/Lab%20sheet%201.pdf) — Lab sheet: sentiment analysis with traditional ML.

## Notes and reflection

- [notes.md](../Course-Notes/week-01-nlp-foundations/notes.md) · [reflection.md](../Course-Notes/week-01-nlp-foundations/reflection.md)

## AI use declaration

The code and documentation in this lab were written with help from Claude (Anthropic), an AI assistant. This must be
declared in the Generative AI Declaration submitted with the portfolio.
