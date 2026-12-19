# NLP Project III | Long-document summarization with local Gemma 3

[Technical report (4 pages)](output/pdf/Project_III.pdf) · [Full results](results/revised/full/comparison.csv) · [Live demo results](results/revised/demo/comparison.csv) · [Claim and position analysis](results/revised/analysis.md)

This Python project summarizes chapters 20–26 of Machiavelli’s *The Prince* using a local Ollama model. The excerpt contains 8,785 tokens. A 4,096-token working window forces the pipeline to process it in parts. The primary 1,024-token setting made ten Map calls and one Reduce call.

## Reproduce the experiments

Run the following commands from the directory containing this README. Use a working copy because running the experiments again replaces the corresponding outputs. The recorded setup used Windows, Python 3.14.10, Ollama 0.40.22 and an NVIDIA RTX 3050 Ti Laptop GPU with 4 GB of VRAM.

### 1. Set up the environment

Install Python and Ollama, then start the local Ollama service. In Windows PowerShell, run the following commands.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
ollama pull gemma3:4b-it-qat
.\.venv\Scripts\python.exe -X utf8 prepare.py
```

The first setup requires internet access for packages, model weights, the tokenizer and two static BookSum samples. The input texts are included for inspection. Run `prepare.py` even when the texts are present because it also caches the tokenizer in `.venv/tokenizer.json` and checks its SHA-256 digest. Keep the environment at this location. All inference uses Ollama at `127.0.0.1:11434`. No hosted inference service is used.

### 2. Check the code and run the pipeline

```powershell
.\.venv\Scripts\python.exe -X utf8 -m unittest -v
.\.venv\Scripts\python.exe -X utf8 main.py
.\.venv\Scripts\python.exe -X utf8 main.py --demo
```

The five offline tests include a simulated Ollama response to check control flow. Both commands using `main.py` perform real local inference. The full run evaluates a truncated prefix and three chunk sizes. The demo runs chapter 25 twice with the same chapter-specific reference. It uses 1,381 source tokens and produces six chunks at 384 tokens and three at 512.

### 3. Reproduce the supporting experiments

Run these after the full experiment or use the included full-run records. The position test requires the same model digest, generation settings and Ollama version as its input record.

```powershell
.\.venv\Scripts\python.exe -X utf8 position_test.py
.\.venv\Scripts\python.exe -X utf8 selection_test.py
.\.venv\Scripts\python.exe -X utf8 defense_a1.py
.\.venv\Scripts\python.exe -X utf8 figures.py
```

- `position_test.py` moves Map notes 5 and 6 together. It reuses the original middle run and generates the first and last orders locally. [Order comparison](results/revised/position/comparison.csv)
- `selection_test.py` compares the primary sentence selection rule with an alternative based on vocabulary coverage in the Map notes. [Selection comparison](results/revised/selection/comparison.csv)
- `defense_a1.py` removes one line from an in-memory copy of the chunking function. The caught assertion demonstrates the loss of source text. The original code stays intact.
- `figures.py` exports PNG and SVG charts to [figures](figures/). The ROUGE and timing plots use measured results. Claim retention labels in the other plots come from manual review of the submitted runs. Recheck those labels before interpreting newly generated summaries. [Claim audit](results/revised/fact_coverage.csv)

### VS Code demonstration

Open this folder as the workspace in VS Code with the Python and Python Debugger extensions installed. After setup, select a profile in **Run and Debug**. The profiles in [.vscode/launch.json](.vscode/launch.json) use the project environment and print to the Debug Console.

| Profile | Behavior |
|---|---|
| 01 · Live demo | Runs both chapter tests through Ollama in a temporary folder and recalculates final ROUGE scores. |
| 02 · A1 | Demonstrates the missing line and the coverage assertion. |
| 03 · F1 | Displays saved input orders and recalculates ROUGE from the three saved summaries. No new model calls. |

## Reading the results

| Source limit | Pieces | Seconds | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|---:|---:|---:|---:|---:|
| Baseline, first 3,330 tokens | 1 | 97.16 | 0.1632 | 0.0224 | 0.0928 |
| 512 | 22 | 252.72 | 0.1689 | 0.0447 | 0.0924 |
| **1,024** | **10** | **162.64** | **0.1500** | **0.0320** | **0.0958** |
| 2,048 | 5 | 190.63 | 0.1740 | 0.0352 | 0.0926 |

These are F1 scores for 180-word outputs. The primary setting had the highest ROUGE-L and the shortest full-document runtime. Each setting ran once. Loading, caching, hardware and output length can affect timing. The demo uses a different reference, so compare scores within each experiment.

1. [pipeline.py](pipeline.py) counts content tokens without special tokens, packs paragraphs and splits oversized units by sentence or character boundary. It checks exact reconstruction, reserves prompt and output space and groups summaries recursively if required.
2. [main.py](main.py) saves raw drafts, prompts, measurements and inference settings in JSON. The JSON metrics describe the raw drafts for the full and demo runs.
3. [compare.py](compare.py) removes common preambles and numbering. It selects complete sentences in order at the common word count nearest 180, favoring the endpoints and central sentences. It does not consult the reference during selection. The TXT files contain these selected summaries. Each comparison CSV reports their scores.
4. [metrics.py](metrics.py) computes ROUGE-1, ROUGE-2 and ROUGE-L F1 with lowercase English alphanumeric tokens and no stemming. Manual review found eight of nine source claims in the primary draft and five in the selected output.

The [initial records](results/initial/) preserve earlier prompts and raw results for comparison. The report uses [revised results](results/revised/). The two sets differ in prompts, output budgets and length handling.

## Data and inference settings

[BookSum](https://huggingface.co/datasets/kmfoda/booksum) test row 10 pairs chapters 20–26 with a GradeSaver summary. Row 35 pairs chapter 25 with a Shmoop summary. [Source metadata](data/sources.json) identifies both references. [prepare.py](prepare.py) joins single line wraps and preserves paragraph breaks. The [Gemma tokenizer](https://huggingface.co/unsloth/gemma-3-4b-it) is used for counting. Human summaries are used only for evaluation.

| Setting | Recorded value |
|---|---|
| Model and quantization | `gemma3:4b-it-qat`, Q4_0 |
| Model digest | `d01ad0579247579135cd4d4b156cab36613d1936ccfd9b81e4be6f4ef05416fe` |
| Model maximum / configured num_ctx | 131,072 / 4,096 |
| Sampling | temperature 0, seed 42, top_k 64, top_p 0.95, repeat_penalty 1.0 |
| num_predict | Map 224, Reduce and baseline 640 |
| Stop sequence | `<end_of_turn>` |

The model tag may resolve to a different digest in the future. Compare the printed metadata against the saved JSON when reproducing the experiment.
