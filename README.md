# Support Ticket Classification & Prioritization

Future Interns - Machine Learning Task 2 (2026)

## Objective
Automatically classify IT support tickets into categories and assign a
priority level (High / Medium / Low) so support teams can respond faster.

## Dataset
IT Service Ticket Classification Dataset (Kaggle, adisongoh):
47,837 tickets, 8 categories (Hardware, HR Support, Access, Miscellaneous,
Storage, Purchase, Internal Project, Administrative rights).
Class distribution is imbalanced (Hardware is about 28%).

## Method
1. Text cleaning: lowercasing, punctuation and number removal, stopword
   removal, lemmatization (NLTK)
2. Feature extraction: TF-IDF with unigrams and bigrams
3. Models compared: Logistic Regression, Linear SVM, Naive Bayes
4. Tuning: GridSearchCV with 3-fold cross-validation on training data only
5. Priority: rule-based logic (see below)

## Results
| Model | Test accuracy |
|---|---|
| Majority-class baseline | 28.5% |
| Naive Bayes | 76.9% |
| Logistic Regression | 85.3% |
| Linear SVM | 85.4% |
| Linear SVM (tuned) | **85.8%** |

Cross-validation score (0.853) matches the test score (0.858), so the
model is stable. Macro f1-score: 0.86.

![Confusion Matrix](images/confusion_matrix.png)

## How priority is decided
- High: urgent or blocking language (e.g. "urgent", "cannot", "failed",
  "outage"), or any problem in the Access / Administrative rights categories
- Medium: a problem or request is mentioned
- Low: everything else

## How this helps support operations
Tickets are routed to the right team automatically and urgent ones are
flagged first, reducing sorting time and backlog.

## Limitations
- Priority is rule-based because the dataset has no priority labels, so
  its accuracy was not measured.
- Categories such as Hardware, HR Support and Miscellaneous overlap, which
  limits accuracy to about 86%.
- Short one-line tickets are harder to classify than the long email-style
  tickets used for training.
- Future work: try transformer models (e.g. BERT) and real priority labels.

## How to run
pip install -r requirements.txt
Open ticket_classification_final.ipynb and run all cells.
Dataset: download from the Kaggle link above (not included in this repo).