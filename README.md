# Next Word Prediction with Word2Vec and RNN (Smart Keyboard)

A next-word prediction system that suggests the 3 most likely next words while the user types, similar to a smartphone keyboard's suggestion bar.

## Summary

This project builds a language model that predicts the next word of an English sentence, using two core NLP techniques: **Word2Vec** for representing words as vectors and a **Recurrent Neural Network (LSTM)** for learning word sequences.

The model is trained from scratch on the WikiText-2 dataset. After preprocessing, each word in a 15,000-word vocabulary is converted into a 100-dimensional vector with a Skip-gram Word2Vec model, so that words used in similar contexts get similar vectors. These vectors initialize the embedding layer of a 2-layer LSTM, which reads the previous 5 words and outputs a probability for every word in the vocabulary. The 3 most probable words are shown as suggestions.

The model is evaluated on the unseen test set with top-1, top-3 and top-5 accuracy and perplexity, and compared with a simple frequency baseline that always suggests the most common words, and with the same LSTM trained without Word2Vec (random embeddings) to show what the pretrained vectors add. Top-3 accuracy is the main metric, because a keyboard shows 3 suggestions at once and a sentence can often be continued with several correct words.

The trained model is saved together with its vocabulary and settings, so that a mini demo application can load it and give live suggestions without retraining.

**Technologies:** Python, PyTorch, Gensim, Hugging Face Datasets, Matplotlib, Google Colab (GPU), Tkinter (demo app)

## Pipeline

1. **Dataset:** WikiText-2 (~2M words from Wikipedia articles, with train / validation / test splits)
2. **Preprocessing:** lowercasing, removing headings, converting accented letters to plain ASCII (`Senjō` → `senjo`), re-joining split contractions (`game 's` → `game's`), keeping dotted abbreviations as one word (`U.S.` → `u.s`), replacing numbers (`1985`, `19th`, `1990s`, `1,000`) with a `<num>` token, splitting paragraphs into sentences, removing punctuation, tokenization
3. **Vocabulary:** the 15,000 most frequent words; rare words are mapped to `<unk>`. `<num>` is used as input context but is never suggested
4. **Word2Vec:** 100-dimensional Skip-gram embeddings trained from scratch with Gensim
5. **Model:** Embedding layer (initialized with Word2Vec) → 2-layer LSTM (256 hidden units) → Linear + Softmax
6. **Training:** the model reads the previous 5 words and predicts the next one (cross-entropy loss, Adam optimizer, learning rate halved when validation loss stops improving; the best epoch on the validation set is kept)
7. **Evaluation:** top-1 / top-3 / top-5 accuracy and perplexity on the test set, compared with a frequency baseline and with the same LSTM trained from randomly initialized embeddings (to measure what Word2Vec adds)
8. **Saving:** trained weights (on CPU), vocabulary, model settings, the tokenizer pattern and special-token indices are saved to `models/model.pt` for use in the GUI

## Project Structure

```
notebooks/   next_word_prediction.ipynb  (all code, with Colab outputs)
app/         app.py                      (demo application, Tkinter)
             predictor.py                (loads model.pt, text processing, suggestions)
models/      model.pt                    (trained weights, vocabulary, settings; ~25 MB)
results/     results.txt                 (test results and example predictions)
             egitim_grafikleri.png       (training curves)
report/      report.pdf
```

## How to Run

1. Open `notebooks/next_word_prediction.ipynb` in Google Colab.
2. Runtime → Change runtime type → **T4 GPU**.
3. Run all cells from top to bottom.

The last cell saves the trained model to `model.pt`. Download it and place it in `models/`.

## Demo App

A small desktop app that shows next-word suggestions while you type, like a phone keyboard's suggestion bar. It uses the trained `models/model.pt` on the CPU and needs only Python, PyTorch and Tkinter (included with Python).

```bash
pip install torch
python3 app/app.py
```

- **Suggestions:** the top 3 (or 5) words appear under the text box and update on every key press. Click one to add it to the text.
- **Word completion:** while you are in the middle of a word (e.g. `in the fi`), the same model's predictions are filtered to words that start with those letters (*first*, *final*, *fifth*).
- **3 / 5:** chooses how many suggestions are shown.
- **Debug:** shows each suggestion's probability under the word and opens a panel that shows what happens behind the scenes for the current text: the tokens, the mode (next word or completion), the 5-token context window with vocabulary ids (`<pad>` for empty positions, unknown words marked as `<unk>`), the top 8 candidates with their probabilities (and their share among words with the typed prefix), the total probability of the shown suggestions and the inference time.

The app processes text exactly like the notebook (`<num>` for numbers, ASCII letters, contractions) and uses only the current sentence as context, because the model was trained on single sentences. `<pad>`, `<unk>` and `<num>` are never suggested.

All numbers below come from the second Colab run, with preprocessing v2 (numbers replaced by `<num>`, accented letters converted to ASCII, dotted abbreviations kept as one word). The first run (v1) is summarised under *Preprocessing v1 vs v2*.

## Data

| Split | Sentences | Words | Training examples | Skipped (`<unk>` / `<num>` target) |
|---|---|---|---|---|
| Train | 76,071 | 1,708,847 | 1,478,719 | 154,057 (9.4%) |
| Validation | 7,990 | 179,236 | 150,956 | 20,290 (11.8%) |
| Test | 9,288 | 201,638 | 167,532 | 24,818 (12.9%) |

The 15,000-word vocabulary covers 93.8% of the training text, and `<num>` appears 53,014 times. 14,998 of the 15,000 words received a Word2Vec vector. Nearest neighbours show that the vectors learned meaningful relations, e.g. *king → emperor, ruler, henry, edward* and *war → outbreak, ii, civil, soviet*.

## Training

Trained on a Colab T4 GPU: 6 epochs, about 46 seconds per epoch, 6.2M parameters.

![Training curves](results/egitim_grafikleri.png)

| Epoch | Train loss | Val loss | Val perplexity | Val top-1 | Val top-3 |
|---|---|---|---|---|---|
| 1 | 6.447 | 5.813 | 335 | 18.0% | 27.6% |
| 2 | 5.734 | 5.572 | 263 | 19.5% | 29.7% |
| 3 | 5.458 | 5.483 | 241 | 20.1% | 30.5% |
| 4 | 5.289 | 5.440 | 230 | 20.5% | 31.0% |
| 5 | 5.168 | 5.427 | 228 | 20.6% | 31.2% |
| 6 | 5.074 | 5.419 | 226 | 20.7% | 31.4% |

*(Word2Vec + LSTM. The learning rate stayed at 2e-3 because validation loss improved every epoch; the epoch-6 weights were saved.)*

## Results

Test set (167,532 examples, never seen during training):

| Method | Top-1 | Top-3 | Top-5 | Perplexity |
|---|---|---|---|---|
| Frequency baseline | 8.5% | 15.9% | 21.5% | 1066 |
| Random embeddings + LSTM | 20.8% | 31.7% | 36.8% | 227 |
| **Word2Vec + LSTM** | **21.1%** | **32.2%** | **37.4%** | **216** |

Test examples whose target is `<unk>` or `<num>` (12.9% of the test set) are excluded. Because punctuation is removed, the vocabulary is 15,000 words and the context is 5 words, perplexity is not directly comparable with published WikiText-2 results.

## Example Predictions

| Input | Suggestions (probability) |
|---|---|
| the united states of | the (38.4%), ireland (3.0%), australia (1.9%) |
| he was born in | the (19.3%), a (3.3%), london (1.9%) |
| the game was released | in (26.3%), on (25.6%), as (11.9%) |
| she is one of the | most (12.8%), best (7.8%), few (4.0%) |
| in the first half of the | season (19.3%), year (7.5%), war (5.1%) |
| the city is located in the | town (5.7%), city (4.3%), village (3.2%) |
| the band released their first | album (8.4%), week (5.1%), single (4.6%) |
| the war ended in | the (26.0%), october (3.9%), a (3.4%) |
| he scored goals in the | first (14.3%), final (11.1%), quarter (8.0%) |

Sentence completion, always choosing the most likely word (greedy):

- *the history of the* → book of the book of the book of
- *after the war the* → british government had been destroyed by the british
- *the album was* → released on september on september and the storm

## Preprocessing v1 vs v2

| | v1 (numbers deleted) | v2 (`<num>` token) |
|---|---|---|
| Word2Vec + LSTM, test top-1 / top-3 / top-5 | 20.7% / 31.8% / 36.9% | 21.1% / 32.2% / 37.4% |
| Word2Vec + LSTM, test perplexity | 226 | 216 |
| Random embeddings + LSTM, test top-3 / perplexity | 31.5% / 233 | 31.7% / 227 |
| Best validation loss | 5.453 | 5.419 |
| Count of leftover pieces `s` / `th` / `st` / `u` in training text | 2,487 / – / – / – (`th` was in the vocabulary and suggested) | 606 / 2 / 443 / 246 |
| *first half of the* | season, **th**, year | season, year, war |

v2 is better on every metric. The two runs are not measured on exactly the same test examples (v2 also skips `<num>` targets), so the small differences in accuracy should be read as "at least as good", while the cleaner vocabulary and suggestions are a clear improvement.

## Evaluation

**The model clearly learned the language.** Top-3 accuracy is about twice the frequency baseline (32.2% vs 15.9%) and perplexity drops from 1066 to 216. Roughly one in three times the correct next word is among the 3 suggestions, and one in five times it is the first suggestion. Predictions fit the context: *released → in / on*, *one of the → most / best / few*, *scored goals in the → first / final / quarter*, *band released their first → album / single*.

**Word2Vec helps, but only a little.** The Word2Vec model is better than random embeddings on every metric: +0.5 points top-3 and perplexity 216 vs 227 (−5%). The gap is largest early in training (val top-3 after epoch 1: 27.6% vs 26.8%) and stays in favour of Word2Vec in every epoch, so pretrained vectors mainly speed up learning and give a small lasting gain. With ~1.5M training examples the embedding layer can learn good vectors on its own, which limits what Word2Vec can add. Both models were trained once with the same seed, so the size of the gap should be confirmed with several seeds.

**Training is close to its limit.** Validation loss improves very little in the last epochs (5.427 → 5.419), while training loss keeps falling (5.074). The model is starting to overfit, so more epochs with the same settings would bring little gain. The main limits are the 5-word context and the model size.

**Remaining weaknesses:**
- **Frequent function words dominate:** *the united states of → the* (38%), *he was born in → the*, *the war ended in → the*. They are often correct in Wikipedia text (e.g. "born in the town of"), but they are not very useful keyboard suggestions, and the expected word (*america*, a year → `<num>`) is either rare or never suggested.
- **Some leftover pieces remain:** `st` (mostly *St.* as in *St. Louis*), `s`, `t`, `u`. They are much rarer than in v1 and were not seen in the example suggestions.
- **Some odd suggestions:** *their first → week* (from phrases like "their first week of sales").
- **Greedy generation repeats itself** (*book of the book of the …*), a known weakness of always picking the most likely word; sampling or beam search would reduce this.

**Possible improvements:** use a longer context (e.g. 10–20 words); train a larger model or on more data (e.g. WikiText-103); lower the weight of very frequent words when ranking suggestions; run several seeds for the Word2Vec vs. random comparison.

## Roadmap

- [x] Project structure
- [x] Notebook: preprocessing, Word2Vec, LSTM, training, evaluation, model saving
- [x] Train the model in Colab and download `model.pt` to `models/`
- [x] Fill in the results and example predictions above
- [x] Improve preprocessing (v2): `<num>` token, ASCII letters, dotted abbreviations
- [x] Re-train with preprocessing v2 and update the results
- [x] Mini demo app (`app/`): loads `models/model.pt`, shows the top 3 / 5 next-word suggestions while typing, word completion, probability toggle, debug panel
- [ ] Report (`report/report.pdf`)
