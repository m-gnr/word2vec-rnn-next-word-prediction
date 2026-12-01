"""Loads the trained model (models/model.pt) and turns typed text into suggestions.

The text processing here must stay identical to the notebook (preprocessing v2),
otherwise the model sees different tokens than it was trained on.
"""
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn

DEFAULT_MODEL = Path(__file__).resolve().parent.parent / "models" / "model.pt"

# --- Text processing (same as the notebook) -----------------------------------
TOKEN_RE = re.compile(r"\d[\d,.]*[a-z]*|[a-z](?:\.[a-z])+|[a-z]+(?:'[a-z]+)?")
NUM_TOKEN = "<num>"

# A sentence ends at . ! ? followed by a space or the end of the text,
# but not after an abbreviation like "U.S." (training data was split into sentences too).
SENT_END_RE = re.compile(r"(?<![A-Za-z]\.[A-Za-z])[.!?](?=\s|$)")
# The user is in the middle of a word when the text ends with one of these characters.
PARTIAL_WORD_RE = re.compile(r"[A-Za-z0-9'.]+$")


def tokenize(text):
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    text = text.lower()
    text = re.sub(r" @([,.])@ ", r"\1", text)
    text = re.sub(r" n't\b", "n't", text)
    text = re.sub(r" '(s|t|re|ve|ll|d|m)\b", r"'\1", text)
    tokens = []
    for t in TOKEN_RE.findall(text):
        if t[0].isdigit():
            if tokens and tokens[-1] == NUM_TOKEN:
                continue
            t = NUM_TOKEN
        tokens.append(t)
    return tokens


# --- Model (same architecture as the notebook) ---------------------------------
class NextWordRNN(nn.Module):
    def __init__(self, vocab_size, emb_dim, hidden, layers, rnn_type, pad_idx):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=pad_idx)
        rnn_cls = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[rnn_type]
        self.rnn = rnn_cls(emb_dim, hidden, num_layers=layers, batch_first=True,
                           dropout=0.3 if layers > 1 else 0)
        self.drop = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden, vocab_size)

    def forward(self, x):
        out, _ = self.rnn(self.emb(x))
        return self.fc(self.drop(out[:, -1]))


@dataclass
class Prediction:
    suggestions: list          # [(word, prob)] shown in the bar; prob is 0..1 over the whole vocabulary
    mode: str                  # "next" or "complete"
    prefix: str                # letters typed so far in "complete" mode
    tokens: list               # all tokens of the current sentence
    window: list               # [(token, id, is_unknown)] fed to the model
    ranking: list = field(default_factory=list)  # [(word, id, prob, share_within_prefix)] for debug
    candidates: int = 0        # words matching the prefix
    prefix_mass: float = 1.0   # total probability of the matching words
    ms: float = 0.0            # inference time


class Predictor:
    def __init__(self, model_path=DEFAULT_MODEL):
        ck = torch.load(model_path, map_location="cpu", weights_only=False)
        cfg = ck["config"]
        if cfg.get("preprocess_version") != 2:
            raise ValueError("model.pt was trained with an older preprocessing; re-run the notebook.")
        self.cfg = cfg
        self.itos = ck["itos"]
        self.stoi = {w: i for i, w in enumerate(self.itos)}
        self.seq_len = cfg["seq_len"]
        self.pad, self.unk = cfg["pad_idx"], cfg["unk_idx"]
        self.no_suggest = cfg["no_suggest"]
        self.model = NextWordRNN(len(self.itos), cfg["emb_dim"], cfg["hidden"],
                                 cfg["layers"], cfg["rnn_type"], self.pad)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        # Suggestions are real words only: no special tokens.
        self.suggestable = torch.ones(len(self.itos), dtype=torch.bool)
        self.suggestable[self.no_suggest] = False

    @property
    def vocab_size(self):
        return len(self.itos)

    def split(self, text):
        """Returns (context tokens, prefix). prefix is '' when a new word starts."""
        ends = [m.end() for m in SENT_END_RE.finditer(text)]
        sentence = text[ends[-1]:] if ends else text
        partial = PARTIAL_WORD_RE.search(sentence)
        if partial and partial.group().strip("."):
            prefix_tokens = tokenize(partial.group())
            prefix = prefix_tokens[-1] if prefix_tokens else ""
            context = tokenize(sentence[:partial.start()])
        else:
            prefix, context = "", tokenize(sentence)
        return context, prefix

    @torch.no_grad()
    def predict(self, text, k=3, debug_rows=8):
        t0 = time.perf_counter()
        context, prefix = self.split(text)

        ids = [self.stoi.get(w, self.unk) for w in context][-self.seq_len:]
        ids = [self.pad] * (self.seq_len - len(ids)) + ids
        probs = torch.softmax(self.model(torch.tensor([ids]))[0], -1)
        probs = probs * self.suggestable  # special tokens are never suggested

        if prefix and prefix != NUM_TOKEN:
            mask = torch.tensor([w.startswith(prefix) and w != prefix for w in self.itos])
            allowed = probs * mask
            mode = "complete"
        elif prefix == NUM_TOKEN:  # typing a number: nothing sensible to complete
            allowed = torch.zeros_like(probs)
            mode = "complete"
        else:
            allowed = probs
            mode = "next"

        mass = allowed.sum().item()
        candidates = int((allowed > 0).sum().item())
        n = min(max(k, debug_rows), candidates)
        top_p, top_i = allowed.topk(n) if n else (torch.tensor([]), torch.tensor([], dtype=torch.long))
        ranking = [(self.itos[i], i, p, p / mass if mass else 0.0)
                   for i, p in zip(top_i.tolist(), top_p.tolist())]
        ms = (time.perf_counter() - t0) * 1000

        shown = context[-self.seq_len:]
        offset = self.seq_len - len(shown)
        window = []
        for pos, i in enumerate(ids):
            if pos < offset:
                window.append(("<pad>", i, False))
            else:
                word = shown[pos - offset]
                window.append((word, i, i == self.unk and word != "<unk>"))

        return Prediction(
            suggestions=[(w, p) for w, _, p, _ in ranking[:k]],
            mode=mode, prefix=prefix if mode == "complete" else "",
            tokens=context + ([prefix] if prefix else []),
            window=window, ranking=ranking[:debug_rows],
            candidates=candidates, prefix_mass=mass, ms=ms,
        )


def apply_suggestion(text, word, mode):
    """Inserts the chosen word into the text and adds a space after it."""
    if mode == "complete":
        m = PARTIAL_WORD_RE.search(text)
        text = text[:m.start()] if m else text
    elif text and not text[-1].isspace():
        text += " "
    return text + word + " "


if __name__ == "__main__":
    p = Predictor()
    for s in ["he scored goals in the ", "he scored goals in the fi", "The war ended in 1945. After the ",
              "the united states of ", "she is one of the ", ""]:
        r = p.predict(s)
        print(f"{s!r:<38} {r.mode:<8} {r.prefix!r:<6} {[(w, round(q * 100, 1)) for w, q in r.suggestions]}  "
              f"window={[w for w, _, _ in r.window]}  {r.ms:.1f} ms")
