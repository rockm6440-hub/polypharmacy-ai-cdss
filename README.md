# 🩺 PolyPharmAI: Explainable Multimodal Polypharmacy Risk & Clinical Management System

[![Streamlit App](https://streamlit.io)](https://streamlit.io)
[![Python 3.9+](https://shields.io)](https://python.org)
[![PyTorch](https://shields.io)](https://pytorch.org)

**PolyPharmAI** is an end-to-end **Clinical Decision Support System (CDSS)** designed to predict, explain, and manage polypharmacy risks (≥ 5 concurrent medications) in patients with chronic comorbidities. 

By fusing **Molecular Graph Neural Networks (GNN)** with **Bio_ClinicalBERT** text embeddings and a deterministic **Clinical Safety & Regulatory Engine**, this system bridges the gap between pure machine-learning interaction predictors and real-world bedside medication management.

---

## 🌟 Key Clinical & Technical Features

* **Multimodal Deep Learning Core (GNN + Bio_ClinicalBERT):**
  * **Graph Convolutional Network (GCN):** Converts drug SMILES chemical structures into molecular atom-bond graphs via `RDKit` to capture structural drug-drug interaction (DDI) patterns.
  * **Clinical Text Encoder (`Bio_ClinicalBERT`):** Encodes patient age, weight, and chronic conditions (Diabetes, Hypertension, Kidney Disease, Heart Disease, GI Ulcer) for personalized risk scoring.
* **Explainable AI (XAI) Risk Attribution:** Visualizes pairwise drug interaction risk contributions so clinicians can immediately identify which specific drug combinations drive overall patient risk.
* **Comprehensive Clinical Safety Audit:**
  * **Drug–Drug Interactions (DDIs):** Pairwise deep learning risk scoring paired with live **OpenFDA Regulatory Monograph** verification.
  * **Drug–Disease Contraindications:** Flags nephrotoxic, hypotensive, and bleeding risks tailored to patient comorbidities.
  * **Duplicate Medication & Class Detection:** Detects identical generic active ingredients and therapeutic class duplications (e.g., dual NSAID therapy).
  * **Allergy & Geriatric Dosage Checks:** Screens prescriptions against documented patient allergies (e.g., Penicillin, NSAIDs) and flags daily overdose or Beers Criteria geriatric risks.
* **Patient Adherence & Report Generation:** Automatically organizes safe medications into a simplified **Morning / Afternoon / Night** schedule with food instructions and generates a downloadable clinical summary report.

---

## 🏗️ System Architecture

```text
┌────────────────────────────────┐     ┌──────────────────────────────────┐
│  5+ Prescribed Medications     │     │  Patient Clinical Profile        │
│  (SMILES Molecular Structures) │     │  (Age, Weight, Chronic Diseases) │
└───────────────┬────────────────┘     └────────────────┬─────────────────┘
                │ RDKit Graph Builder                   │ Bio_ClinicalBERT
                ▼                                       ▼
┌────────────────────────────────┐     ┌──────────────────────────────────┐
│  2-Layer Graph Convolutional   │     │  768-dim Contextual Clinical     │
│  Network (GNN Embeddings)      │     │  Text Embeddings                 │
└───────────────┬────────────────┘     └────────────────┬─────────────────┘
                └───────────────────┬───────────────────┘
                                    ▼
                 ┌─────────────────────────────────────┐
                 │  Multimodal Fusion Classifier Head  │
                 │  (Low / Moderate / High Risk + XAI) │
                 └──────────────────┬──────────────────┘
                                    │
                                    ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  Deterministic Clinical Safety & Adherence Engine (OpenFDA + Rules)     │
│  • Duplicate Ingredients  • Allergy Triggers  • Drug-Disease Conflicts  │
│  • Dosage / Overdose Check • Daily Pill Schedule • Downloadable Report  │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📂 Repository Structure

```text
polypharmacy-ai-cdss/
├── app.py                        # Main Streamlit Clinical Decision Support Dashboard
├── polypharmacy_multimodal.pt    # Pre-trained lightweight GNN + Fusion weights
├── requirements.txt              # Python dependencies for cloud deployment
└── README.md                     # Project documentation & architecture overview
```

---

## 🚀 Quick Start & Deployment

### Run Locally
1. Clone this repository:
   ```bash
   git clone https://github.com
   cd polypharmacy-ai-cdss
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Launch the Streamlit dashboard:
   ```bash
   streamlit run app.py
   ```

### Cloud Deployment (Streamlit Community Cloud)
1. Push `app.py`, `requirements.txt`, and `polypharmacy_multimodal.pt` to a public GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://streamlit.io) and click **Create app**.
3. Select this repository, set the main file path to `app.py`, and click **Deploy**.

---

## 📊 Literature Comparison & Novelty

| Capability | GNN DDI Models (2025) | Multimodal GNN + BERT (2026) | **PolyPharmAI (Ours)** |
| :--- | :---: | :---: | :---: |
| Molecular Graph Representation (GNN) | ✅ | ✅ | ✅ |
| Clinical Text Context (`Bio_ClinicalBERT`) | ❌ | ✅ | ✅ |
| Explainable Risk Attribution (XAI) | Partial | Partial | ✅ |
| Duplicate, Allergy & Dosage Safety Engine | ❌ | ❌ | ✅ |
| Patient Pill Schedule & Clinical Report | ❌ | ❌ | ✅ |

---

## ⚠️ Disclaimer
This software is developed for **academic research and educational demonstration purposes only**. It is not a certified medical device and should not replace professional clinical judgment, diagnosis, or prescription review by a licensed physician or pharmacist.
