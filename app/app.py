"""Next word prediction demo (smart keyboard).

Run from the project folder:
    python3 app/app.py
"""
import argparse
import sys
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont

sys.path.insert(0, str(Path(__file__).resolve().parent))
from predictor import DEFAULT_MODEL, Predictor, apply_suggestion  # noqa: E402

# Light, quiet palette
BG = "#F5F6F8"        # window background
SURFACE = "#FFFFFF"   # cards
PANEL = "#FAFBFC"     # suggestion bar and debug panel
BORDER = "#E3E6EA"
TEXT = "#1F2328"
MUTED = "#8A9099"
SECONDARY = "#5B6169"
ACCENT = "#2F6FDE"
TINT = "#EAF1FD"      # selected controls and top suggestion
CHIP = "#F0F1F3"
WARN_BG, WARN_FG = "#FFF4D6", "#8A6100"
BAR_EMPTY = "#E6ECF7"


class FlatButton(tk.Frame):
    """A label that behaves like a button. tk.Button ignores colours on macOS, and
    highlight borders are drawn unreliably there, so the 1px border is the frame itself."""

    def __init__(self, master, text, command, selected=False, font=None):
        super().__init__(master, padx=1, pady=1, cursor="hand2")
        self.label = tk.Label(self, text=text, font=font, padx=10, pady=3, cursor="hand2")
        self.label.pack()
        self.set_selected(selected)
        for w in (self, self.label):
            w.bind("<Button-1>", lambda e: command())

    def set_selected(self, on):
        self.configure(bg=ACCENT if on else BORDER)
        self.label.configure(bg=TINT if on else SURFACE, fg=ACCENT if on else SECONDARY)


class App:
    def __init__(self, root, predictor):
        self.root, self.p = root, predictor
        self.k, self.show_debug = 3, False   # probabilities are shown only in debug mode
        self.placeholder_on = False
        self.current = None

        base = tkfont.nametofont("TkDefaultFont").actual("family")
        self.f_title = (base, 14, "bold")
        self.f_ui = (base, 12)
        self.f_small = (base, 11)
        self.f_text = (base, 16)
        self.f_word = (base, 15)
        mono = "Menlo" if "Menlo" in tkfont.families() else "Courier"
        self.f_mono = (mono, 11)

        root.title("Next word prediction")
        root.configure(bg=BG)
        root.minsize(660, 320)

        card = tk.Frame(root, bg=SURFACE, highlightthickness=1, highlightbackground=BORDER)
        card.pack(fill="both", expand=True, padx=16, pady=16)

        self._build_header(card)
        tk.Frame(card, bg=BORDER, height=1).pack(fill="x")

        self.text = tk.Text(card, height=6, wrap="word", bd=0, highlightthickness=0, padx=14, pady=12,
                            font=self.f_text, bg=SURFACE, fg=TEXT, insertbackground=TEXT)
        self.text.pack(fill="both", expand=True)
        self.text.tag_configure("placeholder", foreground=MUTED)
        self.text.bind("<<Modified>>", self._on_modified)
        self.text.bind("<KeyPress>", self._on_key)
        self.text.bind("<ButtonRelease-1>", lambda e: self._keep_cursor_at_start())

        tk.Frame(card, bg=BORDER, height=1).pack(fill="x")
        bar_area = tk.Frame(card, bg=PANEL, padx=14, pady=10)
        bar_area.pack(fill="x")
        self.mode_label = tk.Label(bar_area, font=self.f_small, bg=PANEL, fg=MUTED, anchor="w")
        self.mode_label.pack(fill="x", pady=(0, 6))
        self.bar = tk.Frame(bar_area, bg=PANEL)
        self.bar.pack(fill="x")

        self.debug_sep = tk.Frame(card, bg=BORDER, height=1)
        self.debug = tk.Frame(card, bg=PANEL, padx=14, pady=4)

        self.refresh()
        self.text.focus_set()

    # --- Header --------------------------------------------------------------
    def _build_header(self, card):
        head = tk.Frame(card, bg=SURFACE, padx=14, pady=10)
        head.pack(fill="x")
        tk.Label(head, text="⌨  Next word prediction", font=self.f_title, bg=SURFACE, fg=TEXT).pack(side="left")

        self.btn_debug = FlatButton(head, "Debug", self.toggle_debug, font=self.f_ui)
        self.btn_debug.pack(side="right")
        seg = tk.Frame(head, bg=SURFACE)
        seg.pack(side="right", padx=(0, 12))
        self.btn_k = {}
        for k in (3, 5):
            b = FlatButton(seg, str(k), lambda k=k: self.set_k(k), selected=(k == self.k), font=self.f_ui)
            b.pack(side="left", padx=(0, 4))
            self.btn_k[k] = b
        tk.Label(head, text="Suggestions", font=self.f_ui, bg=SURFACE, fg=SECONDARY).pack(side="right", padx=(0, 8))

    # --- Controls --------------------------------------------------------------
    def set_k(self, k):
        self.k = k
        for kk, b in self.btn_k.items():
            b.set_selected(kk == k)
        self.refresh()

    def toggle_debug(self):
        self.show_debug = not self.show_debug
        self.btn_debug.set_selected(self.show_debug)
        if self.show_debug:
            self.height_before_debug = self.root.winfo_height()
            self.debug_sep.pack(fill="x")
            self.debug.pack(fill="x")
        else:
            self.debug_sep.pack_forget()
            self.debug.pack_forget()
        self.refresh()
        # Grow the window downwards so the debug panel fits, and shrink it back afterwards.
        self.root.update_idletasks()
        width = self.root.winfo_width()
        if self.show_debug:
            fit = self.root.winfo_reqheight() + 20
            height = min(max(self.height_before_debug, fit), self.root.winfo_screenheight() - 80)
        else:
            height = self.height_before_debug
        self.root.geometry(f"{width}x{height}")

    def _on_modified(self, _event):
        if self.text.edit_modified():
            self.text.edit_modified(False)
            self.refresh()

    # --- Placeholder: grey text inside the box, aligned exactly with typed text ----
    PLACEHOLDER = "Start typing in English"

    def _show_placeholder(self):
        self.placeholder_on = True
        self.text.insert("1.0", self.PLACEHOLDER, "placeholder")
        self.text.mark_set("insert", "1.0")

    def _hide_placeholder(self):
        self.placeholder_on = False
        self.text.delete("1.0", "end")

    def _keep_cursor_at_start(self):
        if self.placeholder_on:
            self.text.mark_set("insert", "1.0")

    def _on_key(self, event):
        if not self.placeholder_on:
            return None
        if event.keysym in ("BackSpace", "Delete"):
            return "break"
        if event.char and event.char.isprintable():
            self._hide_placeholder()
        else:
            self._keep_cursor_at_start()
        return None

    def get_text(self):
        return "" if self.placeholder_on else self.text.get("1.0", "end-1c")

    def choose(self, word):
        new = apply_suggestion(self.get_text(), word, self.current.mode)
        self.placeholder_on = False
        self.text.delete("1.0", "end")
        self.text.insert("1.0", new)
        self.text.mark_set("insert", "end")
        self.text.see("end")
        self.text.focus_set()

    # --- Rendering -------------------------------------------------------------
    def refresh(self):
        text = self.get_text()
        if not text and not self.placeholder_on:
            self._show_placeholder()

        r = self.current = self.p.predict(text, k=self.k)
        if r.mode == "complete":
            mode = "Typing a number" if r.prefix == "<num>" else f'Completing "{r.prefix}…"'
        else:
            mode = "Next word"
        self.mode_label.configure(text=mode)

        for w in self.bar.winfo_children():
            w.destroy()
        if not r.suggestions:
            tk.Label(self.bar, text="No suggestions", font=self.f_ui, bg=PANEL, fg=MUTED, pady=12).pack(side="left")
        for i, (word, prob) in enumerate(r.suggestions):
            self._suggestion(word, prob, top=(i == 0))
        if self.show_debug:
            self._render_debug(r)

    def _suggestion(self, word, prob, top):
        bg = TINT if top else SURFACE
        cell = tk.Frame(self.bar, bg=bg, highlightthickness=1, highlightbackground=ACCENT if top else BORDER,
                        cursor="hand2", pady=6)
        cell.pack(side="left", fill="x", expand=True, padx=(0, 8))
        parts = [tk.Label(cell, text=word, font=self.f_word, bg=bg, fg=TEXT)]
        if self.show_debug:
            parts.append(tk.Label(cell, text=f"{prob * 100:.1f}%", font=self.f_small, bg=bg, fg=MUTED))
        for w in parts:
            w.pack()
        for w in [cell, *parts]:
            w.bind("<Button-1>", lambda e, word=word: self.choose(word))
            w.bind("<Enter>", lambda e, c=cell, ps=parts: self._hover(c, ps, True))
            w.bind("<Leave>", lambda e, c=cell, ps=parts, b=bg: self._hover(c, ps, False, b))

    @staticmethod
    def _hover(cell, parts, on, bg=SURFACE):
        color = TINT if on else bg
        for w in [cell, *parts]:
            w.configure(bg=color)

    # --- Debug panel -------------------------------------------------------------
    def _section(self, title):
        tk.Label(self.debug, text=title, font=self.f_small, bg=PANEL, fg=MUTED, anchor="w").pack(fill="x", pady=(10, 4))

    def _chips(self, items):
        row = tk.Frame(self.debug, bg=PANEL)
        row.pack(fill="x")
        width, line = 0, tk.Frame(row, bg=PANEL)
        line.pack(fill="x", anchor="w")
        limit = max(self.root.winfo_width() - 90, 500)
        for text, bg, fg in items:
            chip = tk.Label(line, text=text, font=self.f_mono, bg=bg, fg=fg, padx=6, pady=2)
            w = chip.winfo_reqwidth() + 4
            if width + w > limit and width:
                chip.destroy()
                line = tk.Frame(row, bg=PANEL)
                line.pack(fill="x", anchor="w", pady=(4, 0))
                chip = tk.Label(line, text=text, font=self.f_mono, bg=bg, fg=fg, padx=6, pady=2)
                width = 0
            chip.pack(side="left", padx=(0, 4))
            width += w

    def _render_debug(self, r):
        for w in self.debug.winfo_children():
            w.destroy()

        self._section(f"1. Input → tokens ({len(r.tokens)}, current sentence)")
        self._chips([(t, CHIP, TEXT) for t in r.tokens] or [("(empty)", CHIP, MUTED)])

        self._section("2. Mode")
        self._chips([(f'completion · prefix "{r.prefix}"' if r.mode == "complete" else "next word", CHIP, TEXT)])

        self._section(f"3. Context window (last {self.p.seq_len} tokens → ids)")
        chips = []
        for word, idx, unknown in r.window:
            if word == "<pad>":
                chips.append((f"<pad> · {idx}", CHIP, MUTED))
            elif unknown:
                chips.append((f"{word} → <unk> · {idx}", WARN_BG, WARN_FG))
            else:
                chips.append((f"{word} · {idx}", CHIP, TEXT))
        self._chips(chips)

        self._section(f"4. Model output · softmax over {self.p.vocab_size:,} words · masked: <pad> <unk> <num>")
        if r.mode == "complete":
            tk.Label(self.debug, text=f'{r.candidates:,} candidates start with "{r.prefix}" · '
                                      f"together {r.prefix_mass * 100:.1f}% of probability",
                     font=self.f_small, bg=PANEL, fg=SECONDARY, anchor="w").pack(fill="x", pady=(0, 4))
        table = tk.Frame(self.debug, bg=PANEL)
        table.pack(fill="x")
        heads = ["#", "word", "id", "prob"] + (["within prefix"] if r.mode == "complete" else []) + [""]
        for c, h in enumerate(heads):
            tk.Label(table, text=h, font=self.f_mono, bg=PANEL, fg=MUTED, anchor="w").grid(row=0, column=c, sticky="w", padx=(0, 14))
        bar_col = len(heads) - 1
        table.grid_columnconfigure(bar_col, weight=1)
        values = [(share if r.mode == "complete" else prob) for _, _, prob, share in r.ranking]
        scale = max(values, default=1.0) or 1.0   # bars are drawn relative to the top word
        for row, (word, idx, prob, share) in enumerate(r.ranking, start=1):
            shown = row <= self.k
            fg = TEXT if shown else MUTED
            cells = [str(row), word, str(idx), f"{prob * 100:.1f}%"]
            if r.mode == "complete":
                cells.append(f"{share * 100:.1f}%")
            for c, v in enumerate(cells):
                tk.Label(table, text=v, font=self.f_mono, bg=PANEL, fg=fg, anchor="w").grid(row=row, column=c, sticky="w", padx=(0, 14))
            value = (share if r.mode == "complete" else prob) / scale
            canvas = tk.Canvas(table, height=8, bg=PANEL, highlightthickness=0)
            canvas.grid(row=row, column=bar_col, sticky="ew")
            canvas.bind("<Configure>", lambda e, cv=canvas, v=value, s=shown: self._draw_bar(cv, e.width, v, s))
        if not r.ranking:
            tk.Label(table, text="(no candidates)", font=self.f_mono, bg=PANEL, fg=MUTED).grid(row=1, column=0, columnspan=4, sticky="w")

        self._section("5. Summary")
        top_total = sum(p for _, p in r.suggestions)
        top1 = r.suggestions[0][1] if r.suggestions else 0.0
        self._chips([(f"top-{self.k} total: {top_total * 100:.1f}%", CHIP, TEXT),
                     (f"top-1: {top1 * 100:.1f}%", CHIP, TEXT),
                     (f"inference: {r.ms:.1f} ms (CPU)", CHIP, TEXT)])
        tk.Frame(self.debug, bg=PANEL, height=8).pack()

    @staticmethod
    def _draw_bar(canvas, width, value, shown):
        canvas.delete("all")
        canvas.create_rectangle(0, 1, width, 7, fill=BAR_EMPTY, outline="")
        canvas.create_rectangle(0, 1, max(2, width * min(value, 1.0)), 7, fill=ACCENT if shown else "#B8C2D1", outline="")


def main():
    ap = argparse.ArgumentParser(description="Next word prediction demo")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="path to model.pt")
    args = ap.parse_args()
    predictor = Predictor(args.model)
    root = tk.Tk()
    App(root, predictor)
    root.geometry("760x420")
    root.mainloop()


if __name__ == "__main__":
    main()
