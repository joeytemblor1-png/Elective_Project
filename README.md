# Underemployment Analytics App

Files: app.py (interface) | analysis.py (Colab logic) | raw_dataset_cleaned.csv (descriptive) | ml_dataset.csv (predictive)

Windows / VS Code:
    py -m venv .venv
    .venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python -m streamlit run app.py

## Uploading updated datasets

Use the **Features** menu in the left sidebar to switch between Dashboard, Descriptive Analytics, Predictive Analytics, and Supervised Model. The **Upload datasets** section below it has a separate uploader and button for each CSV:

- **Raw / descriptive dataset** replaces `raw_dataset_cleaned.csv`. Required columns: `Year`, `Month`, `Labor Force Participation Rate Both sexes`, `Employment Rate Both sexes`, `Unemployment Rate Both sexes`, and the both-sexes, male, and female underemployment-rate columns.
- **Structured / modeling dataset** replaces `ml_dataset.csv`. It must include `Year`, `Month`, the labor-force participation rate columns for both sexes, male, and female, and `Underemployment Rate Both sexes`. The app checks that enough complete records are available to train the models.

Uploads are validated before saving. A successful upload replaces the matching CSV beside `app.py`, clears cached analytics, and refreshes the dashboard. This change persists across app restarts and affects all users of that app instance. Keep a backup of the current CSV if you may need to restore it.
