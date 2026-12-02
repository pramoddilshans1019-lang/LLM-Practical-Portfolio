# Lab 01: Sentiment Analysis Using Traditional Machine Learning

## Session
Week 1 practical: Text preprocessing, Bag-of-Words / TF-IDF and classical machine learning.  
Notebook: [`notebook/Lab-01-Machine-Learning.ipynb`](notebook/Lab-01-Machine-Learning.ipynb), run on Google Colab.

## Objective
Practise basic NLP tasks by building a complete sentiment classifier: clean raw review text, explore it, turn it into numerical features with Bag-of-Words, train classical machine learning models, evaluate them, and test them on new sentences.

## Tasks & Implementation
1. **Dataset:** downloaded the [UCI Sentiment Labelled Sentences](https://archive.ics.uci.edu/dataset/331/sentiment%2Blabelled%2Bsentences) dataset (Amazon, IMDb and Yelp reviews, 1,000 each, labelled 1 = positive, 0 = negative). Each line was split on its **last** tab, because some IMDb sentences contain quotation marks that break a normal CSV parser.
2. **Preprocessing:** converted text to lowercase, removed numbers, punctuation and symbols, removed extra whitespace, and stored the result in a `clean_text` column. Compared original and cleaned text side by side, then removed empty and duplicate rows.
3. **Exploration:** displayed positive and negative examples, plotted class balance and sentence length, and plotted the most frequent words for each class. English stop words were removed, but **negation words** ("not", "no", "dont", "never") were kept because they carry sentiment.
4. **Split:** stratified 80/20 train/test split (test set of 594 sentences, 297 per class).
5. **Bag-of-Words:** `CountVectorizer` with unigrams and **bigrams** (so phrases like "not good" become features), `min_df=2`. The vectoriser was fitted on the training data only, to avoid data leakage.
6. **Models:** Logistic Regression and Linear SVM. As an extra, Logistic Regression was also trained on **TF-IDF** features for comparison.
7. **Evaluation:** accuracy, precision, recall and F1, a classification report per class, a confusion matrix, and the most influential positive and negative features.
8. **New sentences:** tested the model on five new sentences, including negation and mixed sentiment.

## Results & Evidence

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression (BoW) | 0.803 | 0.815 | 0.785 | 0.799 |
| Linear SVM (BoW) | 0.810 | 0.813 | 0.805 | 0.809 |
| **Logistic Regression (TF-IDF)** | **0.825** | **0.832** | **0.815** | **0.823** |

**Most influential features (Logistic Regression, BoW):**
- Negative: bad, poor, not, terrible, worst, *not good*, disappointing, awful, sucked, disappointment, wasnt, dont, slow, horrible
- Positive: great, good, nice, excellent, love, awesome, amazing, works, delicious, best, perfect, fantastic, loved, wonderful

**New sentences:**

| Sentence | Prediction | P(positive) | Correct? |
|---|---|---|---|
| This phone is absolutely amazing, the battery lasts all day! | POSITIVE | 0.79 | Yes |
| Worst service ever. I will never come back. | NEGATIVE | 0.06 | Yes |
| The movie was not good at all. | NEGATIVE | 0.03 | Yes |
| Not bad, actually quite enjoyable. | NEGATIVE | 0.16 | **No** |
| The food was okay but the waiter was rude. | NEGATIVE | 0.04 | Reasonable (mixed) |

**Screenshots**

*Classification reports and results table*

![Classification reports and results table](screenshots/results.png)

*Most influential features and predictions on new sentences*

![Most influential features and predictions on new sentences](screenshots/features_new_sentences.png)

## Observations
- **Performance:** all three models reached about **80–82% accuracy**. TF-IDF with Logistic Regression was best (F1 **0.823**), because it down-weights words that appear everywhere and gives more weight to distinctive ones. The improvement over raw counts is small because the sentences are short, so most words appear only once anyway.
- **The models learned sensible features:** the strongest negative features include the bigram "not good", which shows that adding bigrams helped capture simple negation.
- **Key failure:** "Not bad, actually quite enjoyable" was classified as **negative** (P(positive) = 0.16). Bag-of-Words sees "not" and "bad", which are both strong negative features, and has no understanding that together they express a positive opinion. It also ignores word order, so it cannot handle sentences where sentiment depends on context.
- **Word frequencies:** product and topic words such as "phone", "movie" and "food" appeared in both classes, so they reflect the source of the review rather than its sentiment.
- **Challenges:** some IMDb lines broke the default CSV parser, so I read the files line by line and split on the last tab.

## Learning Outcomes
- Built a full classical NLP pipeline: cleaning → vectorisation → classifier → evaluation.
- Learned why the vectoriser must be fitted only on training data, and why negation words should not be removed as stop words.
- Learned to compare models with accuracy, precision, recall and F1 rather than accuracy alone.
- Saw the main limitation that motivates Transformers and LLMs: Bag-of-Words and TF-IDF have no notion of context or word order.
