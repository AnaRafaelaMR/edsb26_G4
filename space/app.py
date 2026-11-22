import gradio as gr
import joblib
import pandas as pd
import spaces

# The pipeline saved from the notebook: data preparation + HistGradientBoosting.
model = joblib.load("model.joblib")

# Thresholds chosen in the notebook from the follow-up capacity:
# about the top 10% of patients are HIGH and the next 20% are MEDIUM.
HIGH = 0.19
MEDIUM = 0.12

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
        priority = "HIGH: follow up first (top 10% of risk)"
    elif p >= MEDIUM:
        priority = "MEDIUM: follow up if there is capacity (top 30% of risk)"
    else:
        priority = "LOW: standard discharge"
    return {"Readmitted within 30 days": p, "Not readmitted": 1 - p}, priority


demo = gr.Interface(
    fn=predict,
    inputs=[
        gr.Slider(1, 14, value=4, step=1, label="Days in hospital"),
        gr.Slider(1, 132, value=44, step=1, label="Number of lab procedures"),
        gr.Slider(0, 6, value=1, step=1, label="Number of procedures"),
        gr.Slider(1, 81, value=15, step=1, label="Number of medications"),
        gr.Slider(0, 42, value=0, step=1, label="Outpatient visits (previous year)"),
        gr.Slider(0, 42, value=0, step=1, label="Emergency visits (previous year)"),
        gr.Slider(0, 21, value=0, step=1, label="Inpatient stays (previous year)"),
        gr.Slider(1, 16, value=8, step=1, label="Number of diagnoses"),
        gr.Slider(5, 95, value=65, step=10, label="Age (middle of the 10-year band)"),
        gr.Dropdown(
            ["Caucasian", "AfricanAmerican", "Unknown", "Hispanic", "Other", "Asian"],
            value="Caucasian",
            label="Race",
        ),
        gr.Dropdown(PAYER_CODES, value="Unknown", label="Payer code"),
        gr.Dropdown(SPECIALTIES, value="Unknown", label="Medical specialty"),
        gr.Dropdown(
            ["Not Measured", "Norm", ">200", ">300"],
            value="Not Measured",
            label="Max glucose serum",
        ),
        gr.Dropdown(
            ["Not Measured", ">8", "Norm", ">7"],
            value="Not Measured",
            label="A1C result",
        ),
        gr.Dropdown(["No", "Steady", "Up", "Down"], value="No", label="Metformin"),
        gr.Dropdown(["No", "Steady", "Down", "Up"], value="No", label="Insulin"),
        gr.Dropdown(["Yes", "No"], value="Yes", label="Diabetes medication"),
        gr.Dropdown(
            ["Emergency", "Elective", "Urgent", "Unknown", "Trauma Center", "Newborn"],
            value="Emergency",
            label="Admission type",
        ),
        gr.Dropdown(
            DISCHARGES, value="Discharged to home", label="Discharge disposition"
        ),
        gr.Dropdown(
            ADMISSION_SOURCES, value="Emergency Room", label="Admission source"
        ),
        gr.Dropdown(DIAG_GROUPS, value="Circulatory", label="Primary diagnosis"),
        gr.Dropdown(DIAG_GROUPS, value="Circulatory", label="Secondary diagnosis"),
        gr.Dropdown(DIAG_GROUPS, value="Circulatory", label="Additional diagnosis"),
    ],
    outputs=[
        gr.Label(label="Risk of readmission within 30 days"),
        gr.Textbox(label="Follow-up priority"),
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
    title="Diabetes Readmission Risk",
    description="Estimates, at discharge, the risk that a diabetic patient is readmitted within "
    "30 days, to help prioritise follow-up. HIGH means risk of at least 19%, MEDIUM at least 12%. ",
    flagging_mode="never",
)
demo.launch()
