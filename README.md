# MindCheck: Cognitive Behavioral Report  

### A Flask web app that turns a short questionnaire about daily life and demographics into a mental health screening report.
---
Latest: https://cognitive-behavior-therapy-mental-h.vercel.app/  (**Live app on Vercel**)
---
Other Platforms: https://cognitive-behavior-therapy-mental-health.onrender.com/   (**Live app on Render**)

> **Disclaimer:** MindCheck is a screening demo, not a medical diagnosis. If you are concerned about your mental health, speak to a qualified professional. In Pakistan, in immediate danger, call 15, 1122 or 115.

## Features

- Overall risk level: Normal, Mild, Moderate or Severe
- Scores for emotional health, social wellbeing, stress resilience and future outlook
- Recommendations and country-specific resources
- Optional accounts with saved reports and a score trend
- Emergency and helpline numbers for users in Pakistan

## Working Mechanism

A Random Forest classifier (100 trees) uses 20 features: 16 from the answers and demographics, plus 4 interaction terms.

| Dataset | Rows used |
| --- | --- |
| OSMI Mental Health in Tech Survey (2014) | 1,259, repeated 8 times for balance |
| Mental Health Dataset (Kaggle) | 30,000 sampled from 292,364 |

### Limitations

- Risk labels are calculated by a formula from survey answers, not assigned by clinicians. Test accuracy shows how well the model reproduces that formula, not how well it assesses real mental health.
- The OSMI rows are repeated before the train/test split, so copies can appear in both, which inflates accuracy.
- The app's questions are mapped approximately onto the dataset features.

## Running the Application Locally

```bash
git clone https://github.com/notjustavibe/Cognitive-Behavior-Therapy---Mental-Health-Prediction-System.git
cd Cognitive-Behavior-Therapy---Mental-Health-Prediction-System
pip install -r requirements.txt
python train_model.py
python app.py
```

Open http://localhost:5000. The dataset is read directly from the ZIP file, so there is no need to extract it.

## Deploy on Render

| Setting | Value |
| --- | --- |
| Build command | `pip install -r requirements.txt && python train_model.py` |
| Start command | `gunicorn app:app --workers 1` |
| Environment variable | `SECRET_KEY` set to a long random string |

Accounts and reports are stored in a local database file. On Render, local files are lost on redeploy or restart unless you use a persistent disk or an external database.

## Project structure

| File | Purpose |
| --- | --- |
| `app.py` | Routes, prediction and report logic |
| `train_model.py` | Data preparation and model training |
| `db.py` | User and report storage |
| `templates/` | HTML pages |
| `survey.csv` | OSMI dataset |
| `Mental Health Dataset-compressed.zip` | Kaggle dataset |

## Help

Email mq.faq1@gmail.com.
