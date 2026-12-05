# **Diabetes Hospital Readmission**
 
**Enterprise Data Science Bootcamp 2026**
 
**TP1**
 
**Group 4**
 
**Ana Beatriz Fialho (20251631); Ana Rafaela Ribeiro (20250298); Joana Alves (20251641); Joana Silva (20251109)**
 
## **1. Project Overview**
 
This project develops a Machine Learning solution to estimate the risk of hospital readmission within 30 days among patients with diabetes at the time of discharge.
 
The main objective is to support the Director of Care Quality in prioritising post-discharge follow-up and allocating limited hospital resources according to predicted readmission risk.
 
The selected model, HistGradientBoosting, is integrated into a Gradio-based clinical decision-support application hosted on Hugging Face Spaces.
 
[Access the Clinical Decision Support Tool](https://huggingface.co/spaces/joanaalves2000/edsb26_G4)
 
[Access GitHub EDSB26_G4] (https://github.com/AnaRafaelaMR/edsb26_G4)
 
## **2. Project Methodology**
 
The methodology covers the entire predictive modelling process, from data exploration to application deployment, and includes the following stages:
 
1. Business Context & Approach
2. Data Understanding
3. Data Preparation
4. Modelling
5. Evaluation
6. Deployment
7. Conclusions & Limitations
 
The modelling strategy includes patient-level data partitioning, 5-fold Stratified Group Cross-Validation and an independent test set to evaluate performance on previously unseen patients.
 
## **3. Repository Structure**
 
| File | Description |
|---|---|
| EDSB26_4.ipynb | Complete Data Science workflow, including data preparation, exploratory analysis, feature selection, model development, evaluation and deployment preparation. |
| data/diabetic_data.csv | Original dataset containing 101,766 hospital encounters from 71,518 unique patients with diabetes. |
| data/IDS_mapping.csv | Reference mappings for admission type, discharge disposition and admission source codes. |
| reports/data_profile.html | Automated exploratory data profiling report generated using ydata-profiling (Section 2.2). |
| reports/experiments-readmission.csv | Experiment log containing the performance results of the evaluated models (Section 4.7). |
| models/model.joblib | Serialised final pipeline, including preprocessing transformations and the selected predictive model (Section 6.1). |
| space/app.py | Gradio application responsible for risk prediction and follow-up priority classification. |
| space/requirements.txt | Dependencies and package versions required for application deployment on Hugging Face Spaces. |
| space/model.joblib | Copy of the final serialised pipeline used by the deployed application. |
| requirements.txt | The libraries the notebook and the app need, at fixed versions. | 
| .gitignore | Configuration file excluding unnecessary local files and environments from version control. |
 
## **4. Model Performance**
 
The final model was evaluated on an independent test set containing 20,024 hospital encounters from patients not included in the training set.
 
| Evaluation Metric | Result |
|---|---:|
| Baseline PR-AUC | 0.113 |
| Validation PR-AUC | 0.235 |
| Test PR-AUC | 0.230 |
| Test ROC-AUC | 0.675 |
 
HistGradientBoosting achieved the highest validation PR-AUC among the evaluated models, providing approximately twice the baseline PR-AUC.
 
The consistent validation and test performance indicates that the model retains its predictive capability on previously unseen patients within the historical dataset.
 
## **5. Business Impact and Risk-Based Prioritisation**
 
Risk thresholds were established using validation data according to predefined follow-up capacity scenarios and subsequently evaluated on the independent test set.
 
| Target Follow-up Capacity | Risk Threshold | Test Coverage | Test Recall | Test Precision |
|---|---:|---:|---:|---:|
| 10% | ≥ 0.19 | 11% | 26% | 27% |
| 30% | ≥ 0.12 | 30% | 52% | 19% |
 
The application classifies hospital encounters into three follow-up priority groups:
 
| Priority | Risk Score | Recommended Action |
|---|---|---|
| HIGH | Score ≥ 0.19 | Prioritise additional post-discharge follow-up. |
| MEDIUM | 0.12 ≤ Score < 0.19 | Provide additional follow-up according to available capacity and clinical needs. |
| LOW | Score < 0.12 | Maintain standard follow-up, subject to clinical judgement. |
 
At approximately 11% follow-up coverage, model-based prioritisation identifies 2.4 times as many future readmissions as random selection, without increasing the number of follow-up contacts.
 
These results demonstrate the potential value of predictive analytics in supporting more targeted hospital resource allocation. However, identifying future readmissions does not establish that they can be prevented through additional follow-up.
 
## **6. Installation and Setup**
 
### **6.1. Prerequisites**
 
- Python 3.13
- Visual Studio Code
- Python and Jupyter extensions for Visual Studio Code
- Git
 
Python 3.13 was used during project development.
 
A virtual environment is recommended to ensure reproducibility and avoid dependency conflicts.
 
### **6.2. Create the Virtual Environment and Install Dependencies**
 
Windows:
 
```bash
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
 
macOS or Linux:
 
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```
 
The virtual environment is excluded from version control through the .gitignore configuration file.
 
### **6.3. Run the Notebook**
 
1. Open EDSB26_4.ipynb in Visual Studio Code.
2. Select the Python kernel associated with the .venv environment.
3. Execute all notebook cells sequentially using Run All.
 
The hyperparameter optimisation stage is the most computationally intensive part of the workflow.
 
The complete execution takes approximately one hour, depending on the available computational resources.
 
### **6.4. Run the Application Locally**
 
The Gradio application can also be executed locally using the serialised model pipeline.
 
Windows:
 
**The app:** run the app from the `space` folder and open
http://127.0.0.1:7860 in your browser.

Windows:

```
cd space
..\.venv\Scripts\python app.py
```

macOS or Linux:

```
cd space
../.venv/bin/python app.py
```
 
Once the application is running, access it through:
 
[Local Gradio Application](http://127.0.0.1:7860)
 
The commands use the Python interpreter within the virtual environment directly, without requiring manual activation.
 
## **7. Deployment**
 
The final predictive pipeline is deployed through a Gradio-based application hosted on Hugging Face Spaces.
 
The application allows users to:
 
- Enter patient information available at hospital discharge.
- Obtain a predicted early readmission risk score.
- Identify the corresponding follow-up priority level.
- Support clinical decision-making and resource prioritisation.
 
Hugging Face Spaces manages dependency installation and application execution using the files provided in the space directory.
 
[Launch the Clinical Decision Support Tool](https://huggingface.co/spaces/joanaalves2000/edsb26_G4)
 
## **8. Intended Use**
 
The application is intended as a clinical decision-support prototype to assist healthcare professionals in prioritising post-discharge follow-up among patients with diabetes.
 
It is not intended to provide medical diagnoses, replace clinical judgement or independently determine access to healthcare services.
 
Final clinical decisions remain the responsibility of healthcare professionals.
 
## **9. Limitations and Future Work**
 
The main limitations of the project include:
 
- Historical data collected from US hospitals between 1999 and 2008.
- Moderate predictive performance.
- Absence of encounter dates, preventing temporal validation.
- Lack of external validation using recent local hospital data.
- Probability calibration not yet assessed.
- Fairness across demographic groups not yet evaluated.
- No demonstrated causal relationship between additional follow-up and reduced readmission rates.
 
Future work should focus on external validation, probability calibration, fairness assessment and continuous performance monitoring.
 
A controlled three-month pilot is recommended following successful local validation to evaluate clinical outcomes, follow-up coverage, staff workload and operational impact before wider implementation.
 
## **10. Data Source**
 
The dataset is publicly available through the UCI Machine Learning Repository.
 
[Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)
Edsb26 G4 - a Hugging Face Space by joanaalves2000
This app lets you enter a diabetic patient’s hospital stay details and recent medical history. It returns the chance the patient will be readmitted within 30 days and suggests a follow‑up priority ...
 