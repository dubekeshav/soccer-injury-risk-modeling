
# ⚽ Soccer Player Injury Risk Modeling

A data science project that combines **Bayesian hierarchical modeling** and **survival analysis** to predict soccer player injury risk and power a substitution recommendation system — built using real Transfermarkt data from the 2022/23 season.

---

## 📌 Project Overview

Injuries are one of the biggest uncertainties in professional soccer. This project tackles that by:

1. **Estimating player performance** using a Bayesian hierarchical model that accounts for team and position effects.
2. **Modeling time-to-injury** using survival analysis techniques (Cox Proportional Hazards & Weibull AFT).
3. **Building a substitution recommendation system** that identifies injury-prone players and suggests safer alternatives.

The analysis covers **25,999 players** across multiple leagues, with injury, performance, and profile data sourced from Transfermarkt.

---

## 🛠️ Tech Stack

| Category | Tools |
|---|---|
| Language | Python 3.x |
| Bayesian Modeling | PyMC, ArviZ |
| Survival Analysis | Lifelines |
| Data Processing | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |

---

## 📂 Project Structure

```
soccer-injury-risk-modeling/
│
├── data/                        # Raw CSV data files (not included — see Data section)
│   ├── player_profiles.csv
│   ├── player_performances.csv
│   └── player_injuries.csv
│
├── environment.yml              # Contains the environment  and package details
├── kaplan_meier.png   
├── model_comparison.png
├── position_effects.png         # Position effects on goals per 90  
├── requirements.txt             # Python dependencies
├── research.ipynb
├── soccer_analytics.py          # Main pipeline script
├── squad_risk_performance.png
├── team_effects.png             # Team attack strength forest plot
└── README.md
```

---

## 🔬 Methodology

### 1. Data Preparation
- Loaded and cleaned three Transfermarkt datasets (profiles, performances, injuries).
- Filtered to the **2022/23 season** and players with **>90 minutes** played.
- Engineered features: `goals_per_90`, `assists_per_90`, `position_group`, `previous_injuries`, and `age`.

### 2. Bayesian Hierarchical Performance Model
- Built a hierarchical model using **PyMC** to estimate player goal-scoring rates.
- Modeled **team-level** and **position-level** random effects with age and minutes as fixed covariates.
- Extracted posterior performance estimates (`bayesian_performance`) for each player.

### 3. Survival Analysis — Data Preparation
- Transformed injury records into survival format with:
  - **Duration**: estimated days until first injury (or full 303-day season for uninjured players).
  - **Event indicator**: 1 = injured, 0 = right-censored (completed season injury-free).
- Validation results: **20% injured, 80% censored**, zero negative durations.

### 4. Kaplan-Meier Curves & Logrank Tests
- Plotted **Kaplan-Meier survival curves** stratified by position group.
- Ran **logrank tests** to assess whether injury survival differs significantly across positions.

### 5. Cox PH & Weibull AFT Models
- Fitted a **Cox Proportional Hazards** model to identify covariates that increase injury hazard.
- Fitted a **Weibull Accelerated Failure Time (AFT)** model for parametric survival estimation.
- Evaluated model performance using the **concordance index (C-index)**.

### 6. Substitution Recommendation System
- Combined survival model outputs with performance posteriors.
- Built a system that flags high-risk players and recommends substitutes based on predicted injury risk and performance similarity.

---

## 🚀 Getting Started

### Prerequisites

- Python 3.9+
- pip

### Installation

```bash
# Clone the repository
git clone https://github.com/dubekeshav/soccer-injury-risk-modeling.git
cd soccer-injury-risk-modeling

# Install dependencies
pip install -r requirements.txt
```

### Running the Pipeline

```bash
python soccer_analytics.py
```

> **Note:** The Bayesian sampling step may take several minutes depending on your hardware.

---

## 📊 Key Results

| Metric | Value |
|---|---|
| Total Players Analyzed | 25,999 |
| Injury Events | 5,201 (20.0%) |
| Censored (No Injury) | 20,798 (80.0%) |
| Duration Range | 3.1 – 303.0 days |
| Negative Durations | 0 |

---

## 📁 Data

The raw data is sourced from [Transfermarkt](https://www.transfermarkt.com/) and is **not included** in this repository due to size and licensing.

To reproduce this project, you will need three CSV files placed in the `data/` directory:
- `player_profiles.csv` — player biographical data
- `player_performances.csv` — season-level performance statistics
- `player_injury_histories.csv` — historical injury records

---

## 📎 Dependencies

```
pandas
numpy
pymc
arviz
lifelines
matplotlib
seaborn
```

You can install all dependencies with:

```bash
pip install pandas numpy pymc arviz lifelines matplotlib seaborn
```

---

## 🙏 Acknowledgments

- Data sourced from [Transfermarkt](https://www.transfermarkt.com/)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).











# Initialize git in your project folder
git init

# Add the remote repository (replace with YOUR repo URL)
git remote add origin https://github.com/YOUR_USERNAME/soccer-injury-risk-modeling.git

# Pull the README first (since you created it on GitHub)
git pull origin main

# Add all your project files
git add .

# Commit
git commit -m "Add soccer player injury risk modeling project"

# Push to GitHub
git push -u origin main
