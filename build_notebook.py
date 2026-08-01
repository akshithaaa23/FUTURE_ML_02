import nbformat as nbf

nb = nbf.v4.new_notebook()
cells = []

def md(text):
    cells.append(nbf.v4.new_markdown_cell(text))

def code(text):
    cells.append(nbf.v4.new_code_cell(text))

md("""# Support Ticket Classification & Prioritization
### An ML system for automatically categorizing and prioritizing customer support tickets

This notebook walks through the full pipeline end-to-end:
1. Load ticket data
2. Explore the dataset
3. Clean & preprocess text
4. Extract TF-IDF features
5. Train & compare classification models for **category** and **priority**
6. Evaluate with accuracy / precision / recall / F1 / confusion matrices
7. Run live predictions on new, unseen tickets

**Business framing:** this notebook is meant to be something you could walk
a support manager, SaaS founder, or client through directly — every step
explains *why*, not just *how*.
""")

code("""import sys, os
sys.path.append(os.path.abspath('../src'))
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from text_cleaning import clean_text

pd.set_option('display.max_colwidth', 120)
%matplotlib inline
""")

md("## 1. Load the data\n\nEach row is one ticket: raw text, a category label, and a priority label.")

code("""df = pd.read_csv('../data/tickets.csv')
print(df.shape)
df.head()""")

md("## 2. Explore the dataset\n\nBefore modeling anything, look at the class balance for both targets.")

code("""fig, axes = plt.subplots(1, 2, figsize=(12, 4))
df['category'].value_counts().plot(kind='bar', ax=axes[0], title='Ticket Category Distribution')
df['priority'].value_counts().plot(kind='bar', ax=axes[1], color='orange', title='Priority Distribution')
plt.tight_layout()
plt.show()""")

code("""# A quick look at ticket length -- longer tickets often correlate with complexity
df['text_length'] = df['ticket_text'].str.split().apply(len)
df.groupby('category')['text_length'].mean()""")

md("""## 3. Clean & preprocess the text

Cleaning steps (see `src/text_cleaning.py`):
- Lowercase everything
- Strip URLs / emails
- Normalize dollar amounts to a placeholder token
- Remove punctuation & digits
- Tokenize
- Remove stopwords (while keeping a few urgency-relevant words like *not*, *asap*, *immediately*)
- Lemmatize (e.g. "crashing" -> "crash")
""")

code("""df['clean_text'] = df['ticket_text'].apply(clean_text)
df[['ticket_text', 'clean_text']].head(5)""")

md("""## 4. Feature extraction: TF-IDF

We convert cleaned text into numeric vectors using **TF-IDF** (Term
Frequency-Inverse Document Frequency) with unigrams + bigrams. TF-IDF
up-weights words that are distinctive to a document and down-weights
words that appear everywhere (like "please" or "help"), which works
well for short, templated ticket text.
""")

code("""from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

vectorizer_demo = TfidfVectorizer(max_features=20, ngram_range=(1,2), min_df=2)
demo_matrix = vectorizer_demo.fit_transform(df['clean_text'])
print("Sample TF-IDF vocabulary:", vectorizer_demo.get_feature_names_out())""")

md("""## 5. Train & compare models

We train the **same pipeline** (TF-IDF -> classifier) twice:
- Once to predict **category** (Billing / Technical Issue / Account / General Query)
- Once to predict **priority** (High / Medium / Low)

For each task we compare 4 classifiers:
- Logistic Regression
- Linear SVM
- Multinomial Naive Bayes
- Random Forest

and keep whichever wins on **weighted F1-score** (a balance of precision and recall
across all classes, weighted by how common each class is).

> The full, reusable version of this logic lives in `src/train_and_evaluate.py` —
> run `python3 src/train_and_evaluate.py` from the project root to regenerate
> models and evaluation artifacts from scratch.
""")

code("""import sys
sys.path.append(os.path.abspath('../src'))
from train_and_evaluate import run_task, load_data

df_full = load_data()
category_metrics = run_task(df_full, 'category', 'Category Classification', 'category')""")

code("""priority_metrics = run_task(df_full, 'priority', 'Priority Prediction', 'priority')""")

md("""## 6. Evaluation artifacts

Confusion matrices and model-comparison charts were saved to `../outputs/`:
- `confusion_matrix_category.png`
- `confusion_matrix_priority.png`
- `model_comparison_category.png`
- `model_comparison_priority.png`
- `metrics_category.json`, `metrics_priority.json` (raw numbers)

Let's display them inline.
""")

code("""from PIL import Image
Image.open('../outputs/confusion_matrix_category.png')""")

code("""Image.open('../outputs/confusion_matrix_priority.png')""")

code("""Image.open('../outputs/model_comparison_priority.png')""")

md("""## 7. Try it on brand-new tickets

This is what a real integration would call: raw ticket text in, category +
priority out.
""")

code("""from predict import classify_ticket

new_tickets = [
    "The dashboard has been throwing 500 errors for our whole team since this morning, we can't work at all.",
    "Hi, just wondering if you support Zapier integrations on the Pro plan.",
    "I was billed twice for my subscription this month, please refund the duplicate charge as soon as possible.",
]

for t in new_tickets:
    result = classify_ticket(t)
    print(f"TICKET   : {t}")
    print(f"CATEGORY : {result['predicted_category']}")
    print(f"PRIORITY : {result['predicted_priority']}")
    print("-" * 80)""")

md("""## 8. Key takeaways for the business

- **Category classification is highly reliable** on this data (~99-100% F1),
  because each category has fairly distinct vocabulary (billing/refund vs.
  crash/error vs. password/login vs. feature/discount language). In a real
  deployment, expect category accuracy to be strong but slightly lower on
  messier real-world text with typos, mixed languages, or tickets that touch
  multiple topics at once.
- **Priority prediction is the harder problem** (~70-74% F1). This mirrors
  reality: two human agents often disagree on whether something is "High" or
  "Medium" priority too. The model picks up genuine signals (words like
  *urgent*, *ASAP*, *production down*, *unauthorized*) but will always need a
  human-in-the-loop safety net for edge cases.
- **Recommended rollout:** use the model to *auto-tag and pre-sort* the queue
  (category + a suggested priority), but let agents override priority with one
  click. This still removes the manual sorting bottleneck while keeping a human
  check on the highest-stakes decisions.
- **What would improve this further:** more real (not synthetic) historical
  tickets, agent-assigned ground-truth priority labels, and possibly a
  transformer-based embedding model (e.g. sentence-transformers) in place of
  TF-IDF once enough labeled data is available.
""")

nb['cells'] = cells
with open('/home/claude/ticket-classifier/notebooks/ticket_classification.ipynb', 'w') as f:
    nbf.write(nb, f)

print("Notebook written.")
