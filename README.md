<p align="center">
  <img src="assets/logo.png" width="96" alt="EduChampion logo"/>
</p>

<h1 align="center">🎓 EduChampion v2</h1>
<p align="center"><b>Explainable, fair and green student-success analytics</b><br/>
by <a href="https://ibtidaatech.com">Ibtidaa Tech</a> — <i>From Beginning to Impact</i></p>

<p align="center">
  <img alt="SDG 4" src="https://img.shields.io/badge/SDG%204-Quality%20Education-C5192D"/>
  <img alt="SDG 10" src="https://img.shields.io/badge/SDG%2010-Reduced%20Inequalities-DD1367"/>
  <img alt="SDG 13" src="https://img.shields.io/badge/SDG%2013-Climate%20Action-3F7E44"/>
  <img alt="SDG 9" src="https://img.shields.io/badge/SDG%209-Innovation-FD6925"/>
  <img alt="Streamlit" src="https://img.shields.io/badge/Streamlit-app-FF4B4B"/>
</p>

**Live app:** <https://educhamp.streamlit.app>

EduChampion estimates which students may **fail or withdraw**, explains **why**, checks that its
predictions are **fair** across student groups, and reports the **carbon cost** of its own models. It is
built on 32,593 real enrolments from the Open University Learning Analytics Dataset (OULAD).

![Student predictor](assets/screenshots/predict.png)

## ✨ What it does

| Page | What you get |
|---|---|
| **Student Predictor** | Risk of Fail/Withdrawn (gauge), most likely result, chance of each result, what every model says, the factors raising or lowering the risk, *what-if* sliders (clicks, score, credits, attempts), PDF/HTML student report. |
| **Class Early-Warning** | Try a 40-student sample class or upload a CSV (template provided, forgiving text matching, row-level error messages). Ranked risk list with the main factor per student, risk-level filter, charts, PDF/HTML/CSV class report. |
| **Model Performance** | Accuracy, balanced accuracy, macro F1 and at-risk recall/precision for 4 models on held-out students, confusion matrix, per-result scores, how testing was done, and the v1 numbers for comparison. |
| **Explainability** | Real permutation importance on held-out students, average-risk curves for clicks and scores, risk by course module. |
| **Fairness (SDG 10)** | At-risk caught, false alarms and accuracy by IMD deprivation band, disability, gender, age, region, education or module, with gap warnings, and a side-by-side with a model trained **without** sensitive attributes. |
| **Green AI (SDG 13)** | Training time, estimated energy and CO₂ per model (adjustable power and grid intensity), accuracy per mg CO₂, and the measured CodeCarbon logs from v1. |
| **Everywhere** | English, हिन्दी and اردو (right-to-left); live date, time and weather (browser GPS or city search, Open-Meteo); Ibtidaa Tech design; works on mobile. |

![Class early-warning](assets/screenshots/class.png)

## 🛠️ Fixed from v1

1. **Scrambled result labels.** The models were trained with Distinction=0, Fail=1, Pass=2, Withdrawn=3 (alphabetical), but the app showed 0→Fail, 1→Pass, 2→Withdrawn, 3→Distinction — so a predicted *Pass* appeared as *Withdrawn*.
2. **Six of twelve inputs ignored.** The preprocessor was trained on numeric codes, but the form sent text ("M", "London"…), which the encoder silently dropped. v2 decodes the dataset to readable labels (checked against published OULAD counts) and trains on those.
3. **Hard-coded explainability chart** → real permutation importance and per-student explanations.
4. **Random "student dashboard"** that changed on every reload → a real class early-warning page.
5. **Misleading LSTM metric.** "96.7% accuracy" was 1 − MSE on scaled clicks (R² 0.09). The LSTM and TensorFlow were removed, which also makes deploys much lighter.

## 🧪 How the models are tested

* 80/20 split, **stratified by result and grouped by student** (no student appears in both sets).
* Models: Gradient Boosting, Random Forest, Logistic Regression, Decision Tree (scikit-learn pipelines).
* The app trains them itself on first load (~10 s) and shares them between visitors — no pickled model files that break when scikit-learn updates.
* Typical results: **~64% accuracy** on the 4-way result (Fail vs Withdrawn is hard with these 12 columns), **~82% accuracy and ~79% recall** for the at-risk flag (Fail or Withdrawn, risk ≥ 50%).
* Data note: students with no submitted assessments carry the dataset mean score (72.8) from the original preprocessing.

![Fairness](assets/screenshots/fairness.png)

## 🗂️ Project structure

```
app.py                   entry point: page config, navigation, sidebar, header/footer
views/                   one file per page
core/
  data.py                OULAD decoding, options, template, upload validation
  models.py              pipelines, grouped split, metrics, risk, explanations, importance
  fairness.py  green.py  group metrics, energy/CO₂ estimates, v1 logs
  report.py  viz.py      PDF/HTML/CSV reports, charts
  i18n.py  ui.py         English/Hindi/Urdu strings, Streamlit helpers, weather card
  weather.py  branding.py
data/processed_oulad.csv the dataset (label-coded, 32,593 rows)
data/legacy/             v1 metrics and CodeCarbon logs (shown for comparison)
tests/                   51 tests: core logic + every page in every language (AppTest)
```

## 🏃 Run locally (Windows, VS Code terminal)

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
python -m pytest -q
streamlit run app.py
```

## ✅ Tested versions

All 51 tests pass on Python 3.12 and 3.13 with the newest versions allowed by `requirements.txt`
(Streamlit 1.68, scikit-learn 1.9, pandas 3.1) and the oldest (Streamlit 1.44, scikit-learn 1.5, pandas 2.2.2).

## 🤝 Responsible use

Estimates come from past UK Open University students. Use them to start a supportive conversation,
never to grade, exclude or label anyone, and retrain on local data before using them elsewhere.
Uploaded files are processed in memory for the session only and are not stored.

## 📚 Data

Kuzilek, J., Hlosta, M. & Zdrahal, Z. *Open University Learning Analytics dataset.* Scientific Data 4, 170171 (2017).
Licensed CC BY 4.0. <https://analyse.kmi.open.ac.uk/open_dataset>

## 👨‍💻 Author

**Khurram Rashid** — B.Tech CSE, Amity University Mumbai · **Ibtidaa Tech** (MSME/Udyam registered) ·
[ibtidaatech@gmail.com](mailto:ibtidaatech@gmail.com) · [ibtidaatech.com](https://ibtidaatech.com)

## Licence

© 2026 Ibtidaa Tech. All rights reserved. The code is here to read. To use, copy or change it, ask ibtidaatech@gmail.com
first. Parts made by others keep their own licences. See [LICENSE](LICENSE).
