# Fact-checking Polish claims with RAG

Does a language model make better fact-checking decisions when it has to cite evidence? This master's thesis at AGH compares Bielik and GPT on the same **77 Polish claims** from the Demagog fact-checking archive. Each model ran twice, once using its own knowledge and once using only five retrieved passages.

**Both models returned fewer correct verdicts under the evidence and citation rules.** Bielik went from 57 to 35 correct answers (−28.6 percentage points). GPT went from 48 to 13 (−45.5 points).

**Class balance matters.** Demagog refuted 59 claims and supported 18. Always predicting “refuted” scores **59/77 (76.6%)** and misses every supported claim. All four runs fell below this baseline on overall accuracy. The test set is small and 41 claims concern public health. The results describe this sample of alarmist claims.

The [RAG prompt](prompts/verdict_rag_v1.md) restricts answers to the supplied evidence and requires citations. The [direct prompt](prompts/verdict_no_retrieval_v1.md) allows prior knowledge. The experiment measures the combined effect of those choices.

![Overall accuracy on 77 claims. The four runs scored between 16.9% and 74.0%, below the 76.6% majority baseline.](assets/rys_4_1_poprawnosc_ogolna.png)

*Figure 4.1 from the thesis. B and G denote Bielik and GPT. LLM denotes a direct answer, RAG an answer based on retrieved evidence. The dashed line marks the majority baseline. [Figure source](src/figures/rys_4_1_poprawnosc.py)*

### What happened to the remaining claims?

| Run | Correct | Wrong | Abstained | Missing citation |
|---|---:|---:|---:|---:|
| Bielik · direct | 57 | 14 | 6 | 0 |
| Bielik · RAG | 35 | 12 | 11 | 19 |
| GPT · direct | 48 | 3 | 26 | 0 |
| GPT · RAG | 13 | 4 | 60 | 0 |

- **Bielik** made 19 decisions without a required citation. The [response validator](src/generation/responses.py#L141-L143) rejected all 19. On 18 of those claims, Bielik had answered correctly without retrieval.
- **GPT** abstained on 60 claims with RAG, up from 26 without it. It gave only four wrong verdicts with RAG, but made just 17 decisions in total.

## Check the results offline

From the repository root, run the following with Python 3.12 or newer. The [script](scripts/check_results.py) uses only the standard library. It reads the published files without calling a model or starting a database.

```sh
python3 scripts/check_results.py
python3 scripts/check_results.py --claim dmg-93d2fbe56000
```

The second command shows a case where retrieval helped. Both models abstained without retrieval. With the same five passages, both cited passage 1 and returned `obalone` (refuted), matching the reference label.

The script checks file hashes against the [verdict report](data/reports/werdykty-koncowe-20260913/report.json), matches each [test claim](data/eval/twierdzenia_testowe.jsonl) to one completed record per run and recalculates the counts behind the table.

## Accuracy and coverage

**Overall accuracy** counts correct verdicts across all 77 claims. **Selective accuracy** counts only valid decisions to support or refute a claim. Abstentions and invalid responses stay in the overall denominator and drop out of the selective denominator.

| Published run | Overall accuracy | 95% bootstrap CI | Selective accuracy |
|---|---:|---:|---:|
| [Bielik · direct](data/runs/testowy-b-llm-001.jsonl) | 57/77 · **74.0%** | 63.6–83.1% | 57/71 · 80.3% |
| [Bielik · RAG](data/runs/testowy-b-rag-001.jsonl) | 35/77 · **45.5%** | 33.8–57.1% | 35/47 · 74.5% |
| [GPT · direct](data/runs/testowy-g-llm-001.jsonl) | 48/77 · **62.3%** | 51.9–72.7% | 48/51 · 94.1% |
| [GPT · RAG](data/runs/testowy-g-rag-001.jsonl) | 13/77 · **16.9%** | 9.1–26.0% | 13/17 · 76.5% |

<details>
<summary>Paired comparisons and the separate reference set</summary>

The primary comparison was Bielik with and without RAG. Of the 77 paired outcomes, 28 were correct in both runs, 29 only in the direct run, 7 only with RAG and 13 in neither. The difference was **−28.6 percentage points** for RAG (paired 95% bootstrap CI −42.9 to −14.3 points, two-sided exact McNemar p = 0.00031).

The other five comparisons were exploratory. GPT's difference was −45.5 points (95% CI −57.1 to −33.8). The [statistical analysis](src/evaluation/statystyka.py) used 10,000 bootstrap resamples with seed 42. The intervals in the table are for overall accuracy. The paired intervals use the same claims in both runs.

A separate [reference set](data/eval/grupa_odniesienia.jsonl) contains 52 supported claims. Bielik falsely refuted 13 without retrieval and 15 with RAG. GPT falsely refuted 7 without retrieval and 4 with RAG. GPT also abstained on 46 of these 52 claims with RAG. These 52 claims are excluded from the main table.

</details>

## How the system works

1. **Build the corpus.** [Ingestion and chunking](src/corpus/) process Polish Wikipedia, public institutions' websites and Statistics Poland (GUS) PDFs. The [historical index](data/index/eksport/manifest.json) contains 122,754 passages represented by 1,024-dimensional BGE-M3 vectors.
2. **Select evidence.** [Dense search](src/retrieval/wyszukiwanie.py) retrieves 20 candidates from Qdrant. A BGE reranker scores each claim–passage pair. The [selection rules](config/wyszukiwanie.yaml) limit the final five passages to two per document. Both RAG runs used the same evidence for each claim.
3. **Generate and validate.** [Bielik](config/generation_b_rag.yaml) and [GPT](config/generation_g_rag.yaml) return a verdict, a justification and citation numbers. The run logs identify the models as `Bielik-11B-v3.0-Instruct` and `gpt-5.6-terra`. The [pipeline](src/pipeline/) records attempts, validation failures and timings so interrupted runs can resume.
4. **Evaluate.** The [verdict analysis](src/evaluation/werdykty_koncowe.py) compares decisions with the mapped Demagog labels. A separate [evidence analysis](src/evaluation/sedzia_koncowe.py) evaluates retrieved passages and the grounding of generated answers.

### Did reranking help?

The automated judge found at least one relevant passage among the top five for 24 of 77 claims before reranking and 31 of 77 afterward. The full pool of 20 contained a judged hit for 40 claims.

Treat these counts as **exploratory**. On 600 claim–passage pairs from 30 claims, agreement between the human reviewer and the automated judge was low after accounting for chance (Cohen’s κ = 0.43, below the [required 0.70](config/walidacja_sedziego.yaml)). The [judge report](data/reports/sedzia-koncowe-20260914/report.json) records this failed check. The verdict accuracies above use the reference labels independently of the judge.

## Reproducing the study

The repository includes [selection criteria](docs/kodeks_kwalifikacji.md), [evaluation sets](data/eval/), [frozen configurations](data/runs/freezes/konfiguracja-testowa-v2/manifest.json), [prompts](prompts/), [run logs](data/runs/) and [reports](data/reports/). The claims and prompts are in Polish.

<details>
<summary>Set up the Python environment and run the test suite</summary>

Use Python 3.12+ and uv. The optional dependencies include the tokenizer and statistical libraries imported by the tests.

```sh
uv sync --frozen --all-extras --group dev
uv run --frozen --all-extras --group dev python -m pytest -q -rs
```

The public snapshot passed 712 tests with 10 skips on Python 3.14.2. The skips cover omitted research files, checks specific to other pipeline stages and the optional FastAPI server. The tests and the offline results check do not require provider credentials.

For live model calls, create a local `.env` from `.env.example` and supply only the credentials for the providers you use. The [Colab notebook](notebooks/colab_pipeline.ipynb) and [companion scripts](notebooks/) document the execution environment.

</details>

<details>
<summary>Rebuild the corpus and compare the index with the archived manifest</summary>

Raw downloads, the processed corpus and the full vector index are omitted because of size and source licensing, including Wikipedia's CC BY-SA terms. The original Demagog records, prepared evidence files, pilot data and decision log are also absent. The full historical run cannot be reconstructed from this checkout alone.

Run these commands in a fresh checkout after setting up the environment. They require network access, disk space and a CUDA device. The initial index build replaces the local collection. Append the GUS PDFs only once.

```sh
. .venv/bin/activate
for etap in enumerate fetch parse dokumenty; do
    python -m src.corpus.gov "$etap" --config config/gov.yaml
done
python -m src.corpus.gus_pdf
python -m src.corpus.wikipedia_dump
for etap in index select extract; do
    python -m src.corpus.wikipedia "$etap"
done
python -m src.corpus.fragmenty
python -m src.index.buduj --urzadzenie cuda
python -m src.corpus.fragmenty --pliki data/corpus/gus_pdf_documents.jsonl --wyjscie data/corpus/fragmenty_gus_pdf.jsonl
python -m src.index.buduj --urzadzenie cuda --plik data/corpus/fragmenty_gus_pdf.jsonl --dolacz
python -m src.index.eksport --katalog data/index/odtworzony
```

The [Demagog collector](src/corpus/demagog.py) uses the `enumerate`, `fetch` and `parse` stages with [its own configuration](config/demagog.yaml). The resulting fact checks supply reference labels. They are separate from the retrieval corpus.

Compare the exported payloads and raw vector bytes with the historical checksums. Writing the new export to `odtworzony/` keeps the archived manifest intact.

```sh
python - <<'PY'
import json
from pathlib import Path
a, b = [json.loads(Path(f'data/index/{p}/manifest.json').read_text()) for p in ('eksport', 'odtworzony')]
keys = ('kolekcja', 'punktow', 'wymiar', 'typ', 'id_min', 'id_max', 'id_ciagle', 'suma_ladunkow_sha256', 'wektory_sha256')
assert all(a[k] == b[k] for k in keys), 'Index differs from the archived export'
print('Index parameters and both SHA-256 checksums match')
PY
```

The historical run used the 2026-09-01 Wikipedia dump. A fresh download selects the latest dump, web pages change and numerical differences can affect vector checksums. The [figure scripts](src/figures/) also use plotting libraries outside the experiment lockfile. Figure 3.2 requires the thesis document.

</details>

## Thesis

*Od werdyktów Demagoga do automatycznej weryfikacji: system weryfikacji alarmistycznych twierdzeń w mediach społecznościowych* — master's thesis, Faculty of Humanities, AGH University of Krakow, 2026.
