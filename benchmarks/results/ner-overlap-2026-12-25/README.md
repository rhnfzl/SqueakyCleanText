# NER window overlap: 0 against 32 and 64 tokens

Why `ner_chunk_overlap=None` means 32 tokens per side for the ONNX and Torch models. Run on 2026-12-25 with the
default ONNX ensemble on CPU, every other setting at its default. Rows with † used commit `abd4734`, the rest `a4be387`.

Only PERSON, LOCATION and ORGANISATION gold spans count. **Leak** is the share of them still visible in the output, in
full or as a word of 4+ characters (`benchmarks/score.py`); lower is better. **Recall** needs the right type and any
overlap. Brackets are 95% paired bootstrap intervals over documents (2,000 draws), not adjusted for the many
comparisons here.

## 32 against 0

| Documents | Docs | Leak at 0 | Leak at 32 | Change in leak (points) | Change in recall (points) |
|---|---|---|---|---|---|
| English court cases (TAB dev) † | 127 | 14.24 | 12.87 | -1.37 [-2.80, -0.14] | +0.03 [-0.50, +0.58] |
| English court cases, repeat (TAB train) † | 250 | 13.12 | 11.34 | -1.78 [-2.98, -0.57] | +0.08 [-0.22, +0.37] |
| Finance, 7 languages (Gretel train) † | 700 | 19.06 | 18.74 | -0.32 [-1.01, +0.29] | +0.05 [-0.17, +0.31] |
| Joined finance, de nl sv es it fr (Gretel train) | 360 | 29.18 | 28.52 | -0.66 [-1.43, +0.03] | +0.26 [-0.35, +0.85] |
| German court sentences (LER train) | 60 | 17.07 | 17.07 | +0.00 [-1.59, +1.69] | +0.24 [-1.66, +2.07] |
| Portuguese legal texts (LeNER-Br train) | 60 | 11.68 | 12.26 | +0.58 [-0.98, +2.25] | -0.07 [-0.66, +0.50] |
| All non-English long texts (the three rows above) | 480 | 25.55 | 25.14 | -0.41 [-1.03, +0.20] | +0.20 [-0.30, +0.67] |

The gain is clear on long English court cases and was confirmed on new documents. Elsewhere there is no clear change.

Two languages looked worse in the first run, so both ran again on new documents. Neither drop repeated:

| | First run | Repeat |
|---|---|---|
| Dutch recall (60, then 150 docs) | -1.35 [-2.71, -0.11] | -0.25 [-1.23, +0.85] |
| Portuguese precision (60, then 145 docs) | -2.02 [-4.51, -0.01] | +0.09 [-1.34, +1.94] |
| Portuguese strict F1 | -2.28 [-4.29, -0.29] | +0.28 [-0.74, +1.35] |

`evaluation/release_benchmark.jsonl` and `evaluation/multilingual_pii.jsonl` give identical outputs at 0 and 32. Only
2 of their 250 documents are longer than one window, so they say little about overlap.

## 64

On the court cases 64 leaked no less than 32 (11.81 against 11.74 over both runs) for more compute. On the 700 finance
documents recall fell by 0.48 points [-0.93, -0.06].

## Cost

At 32 the models read 14 to 20% more tokens in documents of several windows, and CPU time rose by about 10 to 20%.
Documents that fit one window do not change.

## Data and limits

- TAB dev and train files, and Gretel, LER and LeNER-Br train files: none had been scored in this repo before.
- About half of the 700 finance documents fit one window after cleaning, which dilutes that row.
- Joined finance: 5 random documents of one language put together. LER: the published file is not in document order,
  so each text is a run of unrelated sentences.
- Not measured: GLiNER-only mode, Torch models, and models with windows shorter than about 460 tokens. GLiNER-only
  stays at 0. A window too small for 32 keeps 0.

Credits: [TAB](https://github.com/NorskRegnesentral/text-anonymization-benchmark) (MIT);
[Gretel synthetic PII finance multilingual](https://huggingface.co/datasets/gretelai/synthetic_pii_finance_multilingual)
(Apache-2.0); [German LER](https://huggingface.co/datasets/elenanereiss/german-ler), Leitner, Rehm and
Moreno-Schneider (CC-BY-4.0, sentences joined into longer texts);
[LeNER-Br](https://huggingface.co/datasets/peluz/lener_br), Luz de Araujo et al. (no licence stated, aggregate scores
only).
