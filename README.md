# SMS Spam Classifier (TF-IDF + Linear Models)

## Run
    pip install -r requirements.txt
    python src/download_data.py
    python src/preprocess.py
    python src/train.py
    python src/top_words.py
    python src/error_analysis.py

## Method
Clean text, remove stop words, TF-IDF, then compare Multinomial Naive Bayes,
Logistic Regression and Linear SVM on a stratified 80/20 split.

## Results 
| Model | Spam precision | Spam recall | Spam F1 |
|---|---|---|---|
| Naive Bayes | 0.99 | 0.75 | 0.85 |
| Logistic Regression | 0.89 | 0.89 | 0.89 |
| Linear SVM | 0.94 | 0.89 | 0.92 |

Linear SVM had the best spam F1 (0.92). Naive Bayes had the highest
precision (0.99) but missed about a quarter of the spam (recall 0.75).
Logistic Regression and Linear SVM used balanced class weights;
Naive Bayes did not.

## Most informative words
- Spam: claim, prize, won, txt, www, 150p, mobile. These point to
  offers, charges and calls to action.
- Ham: ok, home, later, come, i'll, lor, da. These are everyday
  chat and informal slang.
- "lt" and "gt" are likely leftovers of HTML codes (&lt; &gt;),
  showing that the text needs more cleaning.
- Linear SVM also picked specific numbers (07090201529), which may
  not generalise to new spam.


## Error analysis
Linear SVM made the fewest errors (21), then Logistic Regression (29)
and Naive Bayes (34). Naive Bayes missed 33 spam messages but flagged
only 1 ham message as spam.

Examples that Naive Bayes got wrong:
- "Burger King - Wanna play footy at a top stadium?..." (spam as ham):
  a promotion written in everyday language.
- "Xmas & New Years Eve tickets are now on sale..." (spam as ham):
  all words were known, but it reads like a normal announcement.
- "Nokia phone is lovly.." (ham as spam): very short, and "nokia"
  is a strong spam word.

## Limits of bag-of-words
Word order and context are ignored, so polite or natural-sounding
adverts can pass as ham. A single strong word can mislead the model
on short messages. New words and spellings are unknown to it.


data/
outputs/
__pycache__/