# Team 8 — Bank Term Deposit Prediction App

**Ready for Streamlit Community Cloud — model already trained.**

## Run the app locally

Install Python 3.11 or 3.12, then run these commands in this folder:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

## Deploy Sreamlit

1. Create a public GitHub repository, e.g. `team8-bank-predictor`.
2. Extract this ZIP. In the GitHub repository choose **Add file → Upload files** and upload the **five individual files** from the extracted folder. Commit the changes.
3. At https://share.streamlit.io sign in with GitHub, choose **Create app → Yup, I have an app**.
4. Select your repository, branch `main`, main file `app.py`, and click Deploy. Choose Python 3.11 or 3.12 if offered.
5. Open the public link without signing in. Click Predict for both examples below and check the result. Repeat on a phone.

## Verified example inputs

All fields default to: Age=40; Job=management; Marital=married; Education=secondary; Balance=1500; Credit default=no; Housing loan=yes; Personal loan=no.

- **Example 1:** Choose **Previously contacted = No** (no earlier campaign history). Result verified locally: **No**.
- **Example 2:** Keep the other fields the same, choose **Previously contacted = Yes**; days since previous contact=90; previous contacts=2; previous campaign outcome=success. Result verified locally: **Yes**.

Results come from the saved `model.joblib`.

## Files

- `app.py` — Streamlit web app with customer input form and Predict button.
- `model.joblib` — fitted 12-feature Decision Tree + fitted encoder/scaler pipeline.
- `model_metrics.json` — actual held-out evaluation from the uploaded `bank-full(3).csv`.
- `requirements.txt` — pinned package versions (scikit-learn 1.8.0).
- `README.md` — these instructions.

## Verified modelling details

Original UCI Bank Marketing dataset (45,211 rows, 17 original columns). The app collects all 16 features used by the notebook. `duration` is intentionally omitted because it describes the current call and is not available before its outcome. The displayed score is an uncalibrated model score, not a real-world probability or a guarantee. Stratified split: 36,168 training and 9,043 test rows (`random_state=42`). Decision Tree - `max_depth=10`, `min_samples_leaf=20`, `class_weight="balanced"`, `random_state=42`. The test results are accuracy 0.8148, precision 0.3362, recall 0.5983, F1 0.4305. CV mean F1 is 0.4133 (std 0.0183).

`app.py` loads the saved model from disk. **No training occurs when a visitor clicks Predict.**
