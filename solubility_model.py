# Drug Solubility Prediction using QSAR & Random Forest
# Uses RDKit molecular descriptors to predict aqueous solubility

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. Load dataset (Delaney ESOL solubility dataset)
url = "https://raw.githubusercontent.com/Rajnishphe/AIDD-2022/main/ML%20Based%20QSAR/delaney.csv"
sol = pd.read_csv(url)

# 2. Convert SMILES strings to RDKit molecule objects
mol_list = []
for smiles in sol['SMILES']:
    mol = Chem.MolFromSmiles(smiles)
    mol_list.append(mol)

# 3. Calculate molecular descriptors using RDKit
def get_aromatic_proportion(mol):
    aromatic_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())
    heavy_atoms = Descriptors.HeavyAtomCount(mol)
    return aromatic_atoms / heavy_atoms if heavy_atoms > 0 else 0

mol_wt, logp, num_rot_bonds = [], [], []
num_h_donors, num_h_acceptors = [], []
aromatic_proportion, tpsa = [], []

for mol in mol_list:
    if mol is not None:
        mol_wt.append(Descriptors.MolWt(mol))
        logp.append(Descriptors.MolLogP(mol))
        num_rot_bonds.append(Descriptors.NumRotatableBonds(mol))
        num_h_donors.append(Descriptors.NumHDonors(mol))
        num_h_acceptors.append(Descriptors.NumHAcceptors(mol))
        aromatic_proportion.append(get_aromatic_proportion(mol))
        tpsa.append(Descriptors.TPSA(mol))
    else:
        mol_wt.append(None)
        logp.append(None)
        num_rot_bonds.append(None)
        num_h_donors.append(None)
        num_h_acceptors.append(None)
        aromatic_proportion.append(None)
        tpsa.append(None)

sol['MolWt'] = mol_wt
sol['LogP'] = logp
sol['NumRotatableBonds'] = num_rot_bonds
sol['NumHDonors'] = num_h_donors
sol['NumHAcceptors'] = num_h_acceptors
sol['AromaticProportion'] = aromatic_proportion
sol['TPSA'] = tpsa

# 4. Select features and target
X = sol[['MolWt', 'LogP', 'NumRotatableBonds', 'NumHDonors', 'NumHAcceptors', 'AromaticProportion']]
y = sol['measured log(solubility:mol/L)']

# 5. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 6. Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# 7. Train Random Forest Regressor
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 8. Predict and evaluate
y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae}")
print(f"R2 Score: {r2}")

# 9. Plot True vs Predicted Solubility
plt.scatter(y_test, y_pred)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'k--', lw=2)
plt.xlabel('True Solubility')
plt.ylabel('Predicted Solubility')
plt.title('True vs Predicted Solubility')
plt.show()

# 10. Feature importance
importances = model.feature_importances_
plt.barh(X.columns, importances)
plt.xlabel('Feature Importance')
plt.title('Feature Importance for Predicting Solubility')
plt.show()
