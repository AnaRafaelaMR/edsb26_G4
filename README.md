# Diabetes hospital readmission

**EDSB 2026 · TP1 · Group 4:** Ana Beatriz Fialho (20251631), Ana Rafaela Ribeiro (20250298),
Joana Alves (20251641), Joana Silva (20251109)

A model that estimates, at discharge, the risk that a diabetic patient is
readmitted within 30 days, so the Director of Care Quality can prioritise limited
follow-up resources. The final model, a Histogram-based Gradient Boosting
classifier, is served in a Gradio app on Hugging Face:
https://huggingface.co/spaces/joanaalves2000/edsb26_G4

| File | What it does |
|---|---|
| `notebook.ipynb` | the whole project: data understanding, preparation, feature selection, model comparison, decision thresholds, final test and app preparation |
| `data/diabetic_data.csv` | 101,766 hospital encounters of 71,518 diabetic patients: the training and test data |
| `data/IDS_mapping.csv` | the meaning of the admission type, discharge disposition and admission source codes |
| `reports/data_profile.html` | an automatic profile of the raw data, made with `ydata-profiling` (section 2.2) |
| `reports/experiments-readmission.csv` | the scores of every model compared (section 4.7): our experiment log |
| `models/model.joblib` | the final model: the whole pipeline, preparation included, saved in section 6.1 |
| `space/app.py` | the Gradio app: one input per feature; returns the risk and the follow-up priority |
| `space/requirements.txt` | the libraries the app needs on Hugging Face, at the versions used to save the model |
| `space/model.joblib` | a copy of `models/model.joblib`, deployed with the app |
| `requirements.txt` | the libraries the notebook needs, at fixed versions |

## Results on the test set

The test set holds 20% of the patients and was used once, at the end (section 5.2).

| Measure | Value |
|---|---|
| PR-AUC (main metric) | 0.230, about twice the baseline (0.113) |
| ROC-AUC | 0.675 |
| Follow up the 10% riskiest (risk ≥ 0.19, **HIGH** in the app) | catches 26% of early readmissions; 27% of these patients return, against 11% at random |
| Follow up the 30% riskiest (risk ≥ 0.12, **MEDIUM** in the app) | catches 52% of early readmissions |

## Run it on your computer

Use Python 3.13, the version used to build the project. First create a virtual
environment (venv): a folder, `.venv`, with its own copy of Python and its own
libraries, so that the versions in `requirements.txt` do not mix with anything
else installed on your computer. `.gitignore` keeps `.venv` out of the repository.

Windows (PowerShell or Command Prompt):

```
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

macOS or Linux:

```
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

**The notebook:** open `notebook.ipynb` in VS Code, choose the `.venv` kernel and
click **Run All**. The hyperparameter tuning (section 4.6) is the slow part: about
one hour in total. Keep the computer awake while it runs.

**The app:** install Gradio, then run the app from the `space` folder and open
http://127.0.0.1:7860 in your browser.

Windows:

```
.venv\Scripts\python -m pip install gradio spaces
cd space
..\.venv\Scripts\python app.py
```

macOS or Linux:

```
.venv/bin/python -m pip install gradio spaces
cd space
../.venv/bin/python app.py
```

Each command calls the Python inside `.venv` directly, so there is nothing to
activate. On Hugging Face, the Space installs `space/requirements.txt` by itself.

## Intended use and limitations

- **Intended use:** rank diabetic patients at discharge by their risk of early
  readmission, so that follow-up goes first to those most likely to return. The
  decision stays with the care team.
- **Not for:** diagnosis, or deciding on its own who receives care.
- **Limitations:**
  - the data come from US hospitals between 1999 and 2008;
  - patients readmitted after 30 days count as not readmitted;
  - the model predicts readmission, but does not show that follow-up prevents it
    (a pilot would be needed);
  - the thresholds should be reviewed if the patient mix or the follow-up
    capacity changes.

The data is public: [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008),
UCI Machine Learning Repository.
