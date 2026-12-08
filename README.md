# News Classification Pipeline

End-to-end pipeline that **scrapes news articles, cleans them, summarises them with an LLM, groups them into topics without labels, names the topics with an LLM, and trains a transformer classifier** that puts any new article into one of 11 categories.

Built for the **LimeoX Capital AI/ML Pre-Internship Program** by **Abdul Rafay** ([@arafay4348](https://github.com/arafay4348)).

| | |
|---|---|
| Articles scraped | **65,006** from 24 news websites |
| Articles after cleaning | **58,079** |
| Categories | **11** (Politics, Gadgets & Deals, Technology & AI, Economy, Health, Business & Markets, Entertainment, Science, World Affairs, Crime & Violence, Sports) |
| Classifier | **RoBERTa-base**, fine-tuned |
| Test accuracy | **88.8%** (macro-F1 **0.887**) on 5,808 unseen articles |

The full write-up is in [`docs/Project_Report.pdf`](docs/Project_Report.pdf) and the workflow diagram in [`docs/pipeline_flowchart.html`](docs/pipeline_flowchart.html).

---

## Pipeline

```
 1. Scraping          65,006 articles   (RSS + crawling, static + Selenium)
 2. Cleaning          58,079 articles   (junk pages, duplicates, encoding, boilerplate)
 3. Summarisation     <= 5 sentences    (Mistral Nemo, open-source LLM)
 5. Features          384-D embeddings  (all-MiniLM-L6-v2)
 6. Clustering        15 clusters       (KMeans on full embeddings, HDBSCAN compared)
 7. Labelling         11 categories     (Llama 3.3 70B + manual review)
 7b. Relabelling      12,464 articles   (per-article LLM labels for unsure / country-based clusters)
 8. Split + training  80 / 10 / 10      (RoBERTa-base on a Colab T4 GPU)
 9. Evaluation        88.8% test accuracy
```

Every stage reads a `config.json`, writes its output to its own data folder and records what it did in a `summary.json` (counts, settings, timings, decisions and the reasons for them).

---

## Folder structure

```
News-Classification/
├── Scraping/            Step 1   main.py, feeds.py, request_scraper.py, selenium_scraper.py, utils.py, config.json
├── Scraper_Data/        scrapped_data.csv, url_queue.csv, summary.json
├── Data_Clean/          Step 2   main.py, utils.py, fix_encoding.py, config.json
├── Clean_Data/          clean_data.csv, removed_records.csv, summary.json
├── Preprocessing/       Steps 3-5, 8a   main.py, summarizer.py, features.py, split.py, config.json
├── Processed_Data/      summarized_data.csv, processed_data.csv, embeddings.npy, summary.json
├── Clustering/          Steps 6-7b   main.py, cluster.py, eval_cluster.py, label_cluster.py, relabel.py, utils.py, config.json
├── Cluster_Data/        cluster_data.csv, cluster_info.json, cluster_labels.json, categories.json, plots/, summary.json
├── Train-Test_Data/     train.csv, val.csv, test.csv, label_map.json, summary.json
├── Model/               Steps 8b-9   main.py, model.py, dataset.py, train.py, eval.py, test.py, config.json, colab_train.ipynb
├── Model_Result/        best_model.pt, checkpoint/, history.json, classification_report.txt, plots/, summary.json
├── docs/                pipeline_flowchart.html, Project_Report.pdf
├── requirements.txt
├── .env.example
└── run_scraper.bat
```

**Data on GitHub:** the full CSV files, embeddings and model weights are too large for GitHub and are excluded by `.gitignore`. Every data folder contains small **`*_sample.csv`** files (6–7 rows) that show the exact columns of each file. The same six articles appear in every sample from scraping to clustering, so you can follow one article through the whole pipeline.

---

## Setup

**Requirements:** Python 3.12 (tested), Google Chrome (only for dynamic scraping), an [OpenRouter](https://openrouter.ai) API key (summarisation and labelling), a Google account for Colab (training).

```powershell
git clone https://github.com/arafay4348/News-Classification.git
cd News-Classification
python -m venv venv
venv\Scripts\activate            # Linux / macOS: source venv/bin/activate
pip install -r requirements.txt
```

**API key:** copy `.env.example` to `.env` and put your key in it. `.env` is ignored by Git and must never be committed.

```
OPENROUTER_API_KEY=your_openrouter_key_here
```

Run every command below from the `News-Classification` folder with the virtual environment active.

---

## How to run each step

### 1. Scraping
```powershell
python Scraping/main.py --test                 # small test run
python Scraping/main.py                        # full run (or double-click run_scraper.bat)
python Scraping/main.py --sites BBC,Dawn       # only some websites
```
Options: `--max-per-site N`, `--no-selenium`, `--skip-rss`. A stopped run continues where it stopped.

### 2. Cleaning
```powershell
python Data_Clean/main.py
python Data_Clean/fix_encoding.py              # repairs broken characters left after cleaning
```

### 3–4. Summarisation
```powershell
python Preprocessing/main.py summarize --limit 20     # test
python Preprocessing/main.py summarize                # all articles (resumes automatically)
python Preprocessing/main.py merge                    # join summaries with the clean data
```

### 5. Feature engineering
```powershell
python Preprocessing/main.py features
```

### 6. Clustering
```powershell
python Clustering/main.py cluster              # KMeans k = 8..30 + HDBSCAN comparison, picks k
python Clustering/main.py cluster --k 15       # force a k
```

### 7. Cluster labelling
```powershell
python Clustering/main.py label                # LLM names clusters and drafts categories
#  -> review / edit Cluster_Data/category_mapping.json by hand
python Clustering/main.py apply                # every article gets its category
```

### 7b. Per-article relabelling
```powershell
python Clustering/relabel.py --limit 50        # test
python Clustering/relabel.py                   # all selected articles (resumes automatically)
python Clustering/relabel.py --apply
```

### 8a. Train / validation / test split
```powershell
python Preprocessing/split.py
```

### 8b–9. Training and evaluation (Google Colab, T4 GPU)
1. Upload `Model/` and `Train-Test_Data/` to `MyDrive/News-Classification/` on Google Drive.
2. Open `Model/colab_train.ipynb` in Colab, choose **Runtime → T4 GPU**, run the cells.

The same commands work on any machine (a GPU is used automatically when present):
```bash
python Model/main.py train                     # fine-tune RoBERTa (Model/config.json)
python Model/main.py train --resume            # continue after a stop or disconnect
python Model/main.py test                      # scores on the test set
python Model/main.py test --split train        # scores on the training set
python Model/main.py predict "Pakistan beat Australia in the second Test at Lahore"
```

---

## Results

| Set | Articles | Accuracy | Macro-F1 |
|---|---|---|---|
| Train | 46,463 | 99.6% | 0.996 |
| Validation | 5,808 | 88.4% | 0.885 |
| **Test** | **5,808** | **88.8%** | **0.887** |

| Category | Precision | Recall | F1 |
|---|---|---|---|
| Sports | 0.937 | 0.934 | 0.935 |
| Gadgets & Deals | 0.925 | 0.913 | 0.919 |
| Science | 0.913 | 0.925 | 0.919 |
| Politics | 0.914 | 0.912 | 0.913 |
| World Affairs | 0.921 | 0.874 | 0.897 |
| Technology & AI | 0.875 | 0.883 | 0.879 |
| Health | 0.863 | 0.891 | 0.877 |
| Business & Markets | 0.849 | 0.871 | 0.860 |
| Economy | 0.858 | 0.858 | 0.858 |
| Entertainment | 0.850 | 0.848 | 0.849 |
| Crime & Violence | 0.850 | 0.839 | 0.845 |

- On test articles that sat clearly inside one cluster the model is **97.6%** correct; on articles between two clusters it is 80.0%. Most errors come from uncertain labels, not from the model.
- On 55 hand-written headlines (5 per category) the model was right on **51**.
- The labels were produced by clustering and an LLM, not by human annotators, so the scores measure agreement with these labels. See the report for the limitations and future work.

---

## Tech stack

`requests`, `feedparser`, `trafilatura`, `BeautifulSoup`, `Selenium` · `pandas`, `ftfy` · OpenRouter API (Mistral Nemo, Llama 3.3 70B) · `sentence-transformers`, `umap-learn`, `scikit-learn` · `PyTorch`, `transformers` (RoBERTa) · `matplotlib` · Google Colab (T4 GPU)
