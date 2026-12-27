# Drug Solubility Prediction using Machine Learning 🧪

This project predicts the aqueous solubility of chemical compounds from their molecular structure, using RDKit descriptors and a Random Forest Regressor.

## 📊 Dataset
Delaney ESOL Solubility Dataset: about 1,100 small molecules with measured solubility (log mol/L), given as SMILES strings. Put the CSV file in the same folder as the script.
Dataset link: https://github.com/Rajnishphe/AIDD-2022

## 🛠️ Tools Used
- Python
- RDKit
- Pandas, NumPy
- Scikit-learn
- Matplotlib

## ⚙️ Pipeline
1. Loaded SMILES strings from the ESOL dataset.
2. Converted SMILES to RDKit molecule objects.
3. Calculated 6 molecular descriptors: MolWt, LogP, NumRotatableBonds, NumHDonors, NumHAcceptors, AromaticProportion.
4. Scaled the features and split the data into an 80/20 training and test set.
5. Trained a Random Forest Regressor with 100 trees and evaluated it on the test set.

## 📈 Results (on the test set)
| Metric | Score |
|---|---|
| Mean Absolute Error | 0.477 |
| R² | 0.898 |

- Solubility is measured in log mol/L, so an MAE of 0.477 means predictions are off by about half a log unit on average.
- An R² of 0.898 means the model explains about 90% of the variation in solubility on unseen molecules.

![True vs Predicted](true_vs_predicted.png)

*Note: The plot title says "Best Model" because Random Forest was the final model used for this project.*

## 🔍 Feature Importance
LogP was the most important descriptor, followed by molecular weight. This makes chemical sense: LogP measures how much a molecule prefers fat over water, which strongly affects how well it dissolves. Feature importance shows what the model relies on, not proof of cause and effect.

![Feature Importance](feature_importance.png)

## ⚠️ Limitations
- Small dataset (about 1,100 molecules) of mostly simple organic compounds
- Only 6 descriptors were used
- Results may not hold for very different or larger drug molecules
- Features were scaled before the train/test split, which can slightly leak test information
- Learning project, not for real drug design decisions

## 🔜 Next Steps
- Compare with other models (linear regression, gradient boosting)
- Add more RDKit descriptors or molecular fingerprints
- Use cross-validation for a more reliable score
- Fit the scaler on training data only (or note that Random Forest does not require scaling)
- Test on a different solubility dataset

## ▶️ How to Run
```
pip install -r requirements.txt
python solubility_model.py
```

## 🧠 What I Learned
- How to convert chemical structures into numerical descriptors using RDKit
- How to apply regression models to predict chemical properties
- How to evaluate model performance using MAE and R²

