import inspect
from pathlib import Path
import gradio as gr
import joblib
import pandas as pd
import spaces

# The pipeline saved from the notebook: data preparation + HistGradientBoosting.
model = joblib.load(Path(__file__).parent / "model.joblib")

# Thresholds chosen in the notebook from the follow-up capacity:
# about the top 10% of patients are HIGH and the next 20% are MEDIUM.
HIGH = 0.19
MEDIUM = 0.12

# Colours of the project charts (teal), from light to dark.
TEAL = gr.themes.Color(
    c50="#EEF7F5",
    c100="#D5EDE8",
    c200="#B5DFD6",
    c300="#8FCFC1",
    c400="#6CC0AE",
    c500="#52AE9B",
    c600="#45978A",
    c700="#3A7F73",
    c800="#2F675E",
    c900="#24504A",
    c950="#1A3A35",
)
THEME = gr.themes.Soft(
    primary_hue=TEAL,
    secondary_hue=TEAL,
    neutral_hue="slate",
    font=[
        gr.themes.Font(name)
        for name in ["Segoe UI", "Helvetica", "Arial", "sans-serif"]
    ],
)

# Share of encounters readmitted within 30 days in the data.
AVERAGE_RISK = 0.113

# Options of the longer lists, taken from the training data (most common first).
PAYER_CODES = [
    "Unknown",
    "MC",
    "HM",
    "SP",
    "BC",
    "MD",
    "CP",
    "UN",
    "CM",
    "OG",
    "PO",
    "DM",
    "CH",
    "WC",
    "OT",
    "MP",
    "SI",
    "FR",
]
SPECIALTIES = [
    "Unknown",
    "InternalMedicine",
    "Emergency/Trauma",
    "Family/GeneralPractice",
    "Cardiology",
    "Surgery",
    "Orthopedics",
    "Nephrology",
    "Radiology",
    "Psychiatry",
    "Pulmonology",
    "Obstetrics/Gynecology",
    "Urology",
    "Gastroenterology",
    "Pediatrics",
    "PhysicalMedicineandRehabilitation",
    "Oncology",
    "Hematology/Oncology",
    "Neurology",
    "Endocrinology",
    "Otolaryngology",
    "Psychology",
    "Podiatry",
    "Hematology",
    "Hospitalist",
    "InfectiousDiseases",
    "Ophthalmology",
    "Osteopath",
    "Rheumatology",
    "Pathology",
    "Anesthesiology",
    "OutreachServices",
    "AllergyandImmunology",
    "Dentistry",
    "DCPTEAM",
    "Proctology",
    "Dermatology",
    "Speech",
    "SportsMedicine",
    "Perinatology",
    "Neurophysiology",
    "Resident",
]
DISCHARGES = [
    "Discharged to home",
    "Discharged/transferred to SNF",
    "Discharged/transferred to home with home health service",
    "Unknown",
    "Discharged/transferred to another short term hospital",
    "Discharged/transferred to another rehab fac including rehab units of a hospital .",
    "Discharged/transferred to another type of inpatient care institution",
    "Discharged/transferred to ICF",
    "Left AMA",
    "Discharged/transferred to a long term care hospital.",
    "Hospice / home",
    "Hospice / medical facility",
    "Discharged/transferred/referred to a psychiatric hospital of psychiatric distinct part unit of a hospital",
    "Discharged/transferred to home under care of Home IV provider",
    "Discharged/transferred within this institution to Medicare approved swing bed",
    "Discharged/transferred to a nursing facility certified under Medicaid but not certified under Medicare.",
    "Admitted as an inpatient to this hospital",
    "Discharged/transferred/referred to this institution for outpatient services",
    "Discharged/transferred/referred another institution for outpatient services",
    "Neonate discharged to another hospital for neonatal aftercare",
    "Discharged/transferred to a federal health care facility.",
    "Still patient or expected to return for outpatient services",
]
ADMISSION_SOURCES = [
    "Emergency Room",
    "Physician Referral",
    "Unknown",
    "Transfer from a hospital",
    "Transfer from another health care facility",
    "Clinic Referral",
    "Transfer from a Skilled Nursing Facility (SNF)",
    "HMO Referral",
    "Court/Law Enforcement",
    "Transfer from hospital inpt/same fac reslt in a sep claim",
    "Transfer from critial access hospital",
    "Extramural Birth",
    "Normal Delivery",
    "Transfer from Ambulatory Surgery Center",
]
DIAG_GROUPS = [
    "Circulatory",
    "Other",
    "Diabetes",
    "Respiratory",
    "Genitourinary",
    "Digestive",
    "Injury",
    "Musculoskeletal",
    "Neoplasms",
    "Unknown",
]


DESCRIPTION = """
<h1 style="color:#52AE9B; margin-bottom:0;">Diabetes Hospital Readmission</h1>
<h3 style="color:#5DD3BE; font-style:italic; font-weight:normal; margin-top:4px;">
Predicting 30-Day Readmission Risk to Support Clinical Decision-Making</h3>
 
**Academic prototype, not for clinical use.**
 
Estimates, at discharge, the risk that a diabetic patient is readmitted to hospital within 30 days,
so the care team can decide who to contact first.
 
**How to use**
1. Fill in the patient's information. All fields are filled in by default with the values of a typical
   patient (the median for numbers and the most common value for categories), so you only need to change
   what is different for your patient.
2. Click **Submit**.
3. Read the estimated risk and the follow-up priority on the right.
"""

ARTICLE = """
### How to read the results
 
**Estimated risk:** the probability that the patient is readmitted within 30 days.
On average, 11.3% of patients are readmitted within 30 days.
 
**Follow-up priority:** depends on how many patients the team can contact.
 
| Priority | Risk | Meaning |
|---|---|---|
| HIGH | 19% or more | Among the ~10% of patients with the highest risk. Contact first. |
| MEDIUM | 12% to 19% | Among the ~30% of patients with the highest risk. Contact if there is capacity. |
| LOW | Below 12% | Standard discharge. |
 
On new patients, the HIGH group captured about 26% of all early readmissions, and HIGH and MEDIUM
together about 52%. About 1 in 4 HIGH patients was readmitted within 30 days.
 
**Important:** this tool supports, but does not replace, clinical judgement. A LOW priority does not
mean that the patient will not be readmitted.
 
### About the model
 
- **Data:** public dataset of diabetic patient encounters from US hospitals, 1999 to 2008
  ([UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/296/diabetes+130-us+hospitals+for+years+1999-2008)).
- **Model:** Histogram-based Gradient Boosting, using the 24 features asked above.
- **Performance on new patients:** PR-AUC of 0.230 (a random guess gives about 0.113) and ROC-AUC of 0.675.
- **Full details:** data preparation, model choice and limitations are in the project repository: GITHUB_LINK
"""


# ZeroGPU Spaces must have at least one function marked @spaces.GPU.
@spaces.GPU
def predict(
    time_in_hospital,
    num_lab_procedures,
    num_procedures,
    num_medications,
    number_outpatient,
    number_emergency,
    number_inpatient,
    number_diagnoses,
    age,
    race,
    payer_code,
    medical_specialty,
    max_glu_serum,
    A1Cresult,
    metformin,
    insulin,
    diabetesMed,
    admission_type,
    discharge_disposition,
    admission_source,
    diag_1,
    diag_2,
    diag_3,
):
    patient = pd.DataFrame(
        [
            {
                "time_in_hospital": time_in_hospital,
                "num_lab_procedures": num_lab_procedures,
                "num_procedures": num_procedures,
                "num_medications": num_medications,
                "number_outpatient": number_outpatient,
                "number_emergency": number_emergency,
                "number_inpatient": number_inpatient,
                "number_diagnoses": number_diagnoses,
                "total_previous_visits": number_outpatient
                + number_emergency
                + number_inpatient,
                "age": age,
                "race": race,
                "payer_code": payer_code,
                "medical_specialty": medical_specialty,
                "max_glu_serum": max_glu_serum,
                "A1Cresult": A1Cresult,
                "metformin": metformin,
                "insulin": insulin,
                "diabetesMed": diabetesMed,
                "admission_type_description": admission_type,
                "discharge_disposition_description": discharge_disposition,
                "admission_source_description": admission_source,
                "diag_1_group": diag_1,
                "diag_2_group": diag_2,
                "diag_3_group": diag_3,
            }
        ]
    )
    p = model.predict_proba(patient)[0, 1]

    if p >= HIGH:
        priority = (
            "HIGH: contact first after discharge.\n"
            "This patient is among the ~10% of patients with the highest risk."
        )
    elif p >= MEDIUM:
        priority = (
            "MEDIUM: contact if there is capacity after the HIGH patients.\n"
            "This patient is among the ~30% of patients with the highest risk."
        )
    else:
        priority = (
            "LOW: standard discharge, no extra follow-up needed.\n"
            "This patient is outside the ~30% of patients with the highest risk."
        )

    comparison = "above" if p > AVERAGE_RISK else "below"
    priority += (
        f"\nEstimated risk of {p:.0%}, {comparison} the average of {AVERAGE_RISK:.1%}."
    )
    return {"Readmitted within 30 days": p, "Not readmitted": 1 - p}, priority


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Slider(
            1,
            14,
            value=4,
            step=1,
            label="Days in hospital",
            info="Days between admission and discharge",
        ),
        gr.Slider(
            1,
            132,
            value=44,
            step=1,
            label="Number of lab procedures",
            info="Lab tests done during this stay",
        ),
        gr.Slider(
            0,
            6,
            value=1,
            step=1,
            label="Number of procedures",
            info="Procedures other than lab tests during this stay",
        ),
        gr.Slider(
            1,
            81,
            value=15,
            step=1,
            label="Number of medications",
            info="Different medications given during this stay",
        ),
        gr.Slider(
            0,
            42,
            value=0,
            step=1,
            label="Outpatient visits (previous year)",
            info="Outpatient visits in the 12 months before this stay",
        ),
        gr.Slider(
            0,
            42,
            value=0,
            step=1,
            label="Emergency visits (previous year)",
            info="Emergency room visits in the 12 months before this stay",
        ),
        gr.Slider(
            0,
            21,
            value=0,
            step=1,
            label="Inpatient stays (previous year)",
            info="Hospital admissions in the 12 months before this stay",
        ),
        gr.Slider(
            1,
            16,
            value=8,
            step=1,
            label="Number of diagnoses",
            info="Diagnoses recorded for this stay",
        ),
        gr.Slider(
            5,
            95,
            value=65,
            step=10,
            label="Age (middle of the 10-year band)",
            info="For example, 65 means 60 to 70 years old",
        ),
        gr.Dropdown(
            ["Caucasian", "AfricanAmerican", "Unknown", "Hispanic", "Other", "Asian"],
            value="Caucasian",
            label="Race",
            info="As recorded in the patient file",
        ),
        gr.Dropdown(
            PAYER_CODES,
            value="Unknown",
            label="Payer code",
            info="Who pays for the stay, e.g. MC = Medicare, MD = Medicaid, SP = self-pay",
        ),
        gr.Dropdown(
            SPECIALTIES,
            value="Unknown",
            label="Medical specialty",
            info="Specialty of the admitting physician",
        ),
        gr.Dropdown(
            ["Not Measured", "Norm", ">200", ">300"],
            value="Not Measured",
            label="Max glucose serum",
            info="Highest blood glucose test result during the stay",
        ),
        gr.Dropdown(
            ["Not Measured", ">8", "Norm", ">7"],
            value="Not Measured",
            label="A1C result",
            info="HbA1c test: >8 means above 8%, >7 between 7% and 8%, Norm below 7%",
        ),
        gr.Dropdown(
            ["No", "Steady", "Up", "Down"],
            value="No",
            label="Metformin",
            info="Prescribed? If so, was the dose kept (Steady), increased (Up) or decreased (Down)",
        ),
        gr.Dropdown(
            ["No", "Steady", "Down", "Up"],
            value="No",
            label="Insulin",
            info="Prescribed? If so, was the dose kept (Steady), increased (Up) or decreased (Down)",
        ),
        gr.Dropdown(
            ["Yes", "No"],
            value="Yes",
            label="Diabetes medication",
            info="Was any diabetes medication prescribed",
        ),
        gr.Dropdown(
            ["Emergency", "Elective", "Urgent", "Unknown", "Trauma Center", "Newborn"],
            value="Emergency",
            label="Admission type",
            info="How the patient was admitted",
        ),
        gr.Dropdown(
            DISCHARGES,
            value="Discharged to home",
            label="Discharge disposition",
            info="Where the patient goes after discharge",
        ),
        gr.Dropdown(
            ADMISSION_SOURCES,
            value="Emergency Room",
            label="Admission source",
            info="Where the patient came from",
        ),
        gr.Dropdown(
            DIAG_GROUPS,
            value="Circulatory",
            label="Primary diagnosis",
            info="Group of the main diagnosis of this stay",
        ),
        gr.Dropdown(
            DIAG_GROUPS,
            value="Circulatory",
            label="Secondary diagnosis",
            info="Group of the second diagnosis",
        ),
        gr.Dropdown(
            DIAG_GROUPS,
            value="Circulatory",
            label="Additional diagnosis",
            info="Group of the third diagnosis",
        ),
    ],
    outputs=[
        # show_heading=False hides the big headline (the most likely class), keeping only the bars.
        gr.Label(label="Risk of readmission within 30 days", show_heading=False),
        gr.Textbox(label="Follow-up priority", lines=3),
    ],
    examples=[
        # A typical patient (the default values)
        [
            4,
            44,
            1,
            15,
            0,
            0,
            0,
            8,
            65,
            "Caucasian",
            "Unknown",
            "Unknown",
            "Not Measured",
            "Not Measured",
            "No",
            "No",
            "Yes",
            "Emergency",
            "Discharged to home",
            "Emergency Room",
            "Circulatory",
            "Circulatory",
            "Circulatory",
        ],
        # A patient with several visits in the previous year
        [
            7,
            60,
            1,
            25,
            1,
            2,
            3,
            9,
            75,
            "Caucasian",
            "MC",
            "InternalMedicine",
            "Not Measured",
            ">8",
            "Steady",
            "Up",
            "Yes",
            "Emergency",
            "Discharged/transferred to SNF",
            "Emergency Room",
            "Circulatory",
            "Diabetes",
            "Circulatory",
        ],
    ],
    description=DESCRIPTION,
    article=ARTICLE,
    flagging_mode="never",
    # Older Gradio versions take the theme here, newer ones in launch() below.
    **(
        {"theme": THEME}
        if "theme" in inspect.signature(gr.Interface).parameters
        else {}
    ),
)

if "theme" in inspect.signature(demo.launch).parameters:
    demo.launch(theme=THEME)
else:
    demo.launch()
