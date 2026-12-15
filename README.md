# Drug Solubility Prediction using Machine Learning 🧪

This project predicts the aqueous solubility of chemical compounds using molecular descriptors and a Random Forest Regressor.

### 🛠️ Tools Used
- **Language:** Python
- **Libraries:** RDKit, Pandas, Scikit-learn, Matplotlib
- **Dataset:** Delaney ESOL Solubility Dataset

### ⚙️ Pipeline
1. Loaded SMILES strings from the ESOL dataset.
2. Converted SMILES to RDKit molecule objects.
3. Calculated molecular descriptors: MolWt, LogP, NumRotatableBonds, NumHDonors, NumHAcceptors, AromaticProportion.
4. Scaled features and split data into training and testing sets.
5. Trained a Random Forest Regressor and evaluated performance.

### 📊 Results
- **Mean Absolute Error:** 0.477
- **R² Score:** 0.898

![True vs Predicted](true_vs_predicted.png)

### 🔍 Feature Importance
LogP was the most important descriptor for predicting solubility, followed by molecular weight.

![Feature Importance](feature_importance.png)

### 🧠 What I Learned
- How to convert chemical structures into numerical descriptors using RDKit.
- How to apply regression models to predict chemical properties.
- How to evaluate model performance using MAE and R².
