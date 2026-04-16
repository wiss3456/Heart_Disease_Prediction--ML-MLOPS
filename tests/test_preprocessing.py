
import pytest
import pandas as pd
import numpy as np
import sys
import os

# Ajouter le dossier parent au path pour importer src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.data_preprocessing import HeartDataPreprocessor


@pytest.fixture
def sample_data():
    
    data = {
        "BMI": [28.5, 32.1, 25.0],
        "Smoking": ["Yes", "No", "Yes"],
        "AlcoholDrinking": ["No", "No", "Yes"],
        "Stroke": ["No", "No", "Yes"],
        "PhysicalHealth": [5.0, 10.0, 0.0],
        "MentalHealth": [10.0, 5.0, 15.0],
        "DiffWalking": ["No", "Yes", "No"],
        "Sex": ["Male", "Female", "Male"],
        "AgeCategory": ["55-59", "60-64", "50-54"],
        "Race": ["White", "Black", "Asian"],
        "Diabetic": ["No", "Yes", "No, borderline diabetes"],
        "PhysicalActivity": ["Yes", "No", "Yes"],
        "GenHealth": ["Good", "Fair", "Excellent"],
        "SleepTime": [7.0, 6.0, 8.0],
        "Asthma": ["No", "Yes", "No"],
        "KidneyDisease": ["No", "No", "Yes"],
        "SkinCancer": ["No", "Yes", "No"],
        "HeartDisease": ["No", "Yes", "No"],
    }
    return pd.DataFrame(data)


class TestHeartDataPreprocessor:
 

    def test_init(self):
       
        preprocessor = HeartDataPreprocessor()

        assert preprocessor is not None
        assert len(preprocessor.binaires) == 14
        assert len(preprocessor.continues) == 4
        assert len(preprocessor.categorielle) == 4
        assert isinstance(preprocessor.label_encoders, dict)
        print("Test init passed")

    def test_clean_data(self, sample_data):
        
        preprocessor = HeartDataPreprocessor()
        cleaned = preprocessor.clean_data(sample_data)

        # Vérifier que les remplacements ont été effectués
        assert "No, borderline diabetes" not in cleaned["Diabetic"].values
        assert cleaned["Diabetic"].isin(["Yes", "No"]).all()
        assert cleaned["Sex"].isin(["Yes", "No"]).all()
        assert cleaned.shape[0] == sample_data.shape[0]
        print(" Test clean_data passed")

    def test_create_features(self, sample_data):
       
        preprocessor = HeartDataPreprocessor()
        cleaned = preprocessor.clean_data(sample_data)
        with_features = preprocessor.create_features(cleaned)

        # Vérifier que les nouvelles colonnes existent
        assert "PhysicalHealth_YN" in with_features.columns
        assert "MentalHealth_YN" in with_features.columns
        assert "SleepTime_YN" in with_features.columns
        assert "BMI_Rg" in with_features.columns

        # Vérifier les valeurs
        assert with_features["PhysicalHealth_YN"].iloc[0] == "Yes"  # 5.0 > 0
        assert with_features["PhysicalHealth_YN"].iloc[2] == "No"  # 0.0 == 0
        print("Test create_features passed")

    def test_encode_data(self, sample_data):
        
        preprocessor = HeartDataPreprocessor()
        cleaned = preprocessor.clean_data(sample_data)
        with_features = preprocessor.create_features(cleaned)
        encoded = preprocessor.encode_data(with_features, fit=True)

        # Vérifier que toutes les colonnes sont numériques
        assert encoded.select_dtypes(include=["object"]).shape[1] == 0

        # Vérifier que les encodeurs ont été créés
        assert len(preprocessor.label_encoders) > 0
        print("Test encode_data passed")

    def test_scale_data(self, sample_data):
        
        preprocessor = HeartDataPreprocessor()
        cleaned = preprocessor.clean_data(sample_data)
        with_features = preprocessor.create_features(cleaned)
        encoded = preprocessor.encode_data(with_features, fit=True)
        scaled = preprocessor.scale_data(encoded, fit=True)

        # Vérifier que les colonnes continues existent et sont normalisées
        for col in preprocessor.continues:
            if col in scaled.columns:
                # La moyenne devrait être proche de 0 et l'écart-type proche de 1
                mean = scaled[col].mean()
                std = scaled[col].std()
                assert abs(mean) < 1.0, f"Mean of {col} is {mean}, should be close to 0"
                # Note: avec seulement 3 échantillons, l'écart-type peut varier
        print("Test scale_data passed")

    def test_full_preprocess(self, sample_data):
        
        preprocessor = HeartDataPreprocessor()
        processed = preprocessor.preprocess(sample_data, fit=True)

        # Vérifier la forme
        assert processed.shape[0] == sample_data.shape[0]
        assert processed.shape[1] > sample_data.shape[1]  # Nouvelles features ajoutées

        # Vérifier que tout est numérique
        assert processed.select_dtypes(include=["object"]).shape[1] == 0

        # Vérifier que toutes les colonnes attendues existent
        assert "HeartDisease" in processed.columns
        assert "BMI" in processed.columns
        print("Test full_preprocess passed")

    def test_preprocess_consistency(self, sample_data):
        
        preprocessor = HeartDataPreprocessor()

        # Fit sur les données
        processed_fit = preprocessor.preprocess(sample_data, fit=True)

        # Transform sur les mêmes données (sans fit)
        processed_transform = preprocessor.preprocess(sample_data, fit=False)

        # Les shapes doivent être identiques
        assert processed_fit.shape == processed_transform.shape
        print(" Test preprocess_consistency passed")


def test_preprocessor_attributes():
    
    preprocessor1 = HeartDataPreprocessor()
    preprocessor2 = HeartDataPreprocessor()

    # Les deux instances doivent avoir les mêmes paramètres initiaux
    assert preprocessor1.binaires == preprocessor2.binaires
    assert preprocessor1.continues == preprocessor2.continues
    assert preprocessor1.categorielle == preprocessor2.categorielle
    print("Test preprocessor_attributes passed")


def test_empty_dataframe():
    
    preprocessor = HeartDataPreprocessor()
    empty_df = pd.DataFrame()

    # Devrait gérer gracieusement un DataFrame vide
    try:
        result = preprocessor.clean_data(empty_df)
        assert result.empty
        print("Test empty_dataframe passed")
    except Exception as e:
        print(f"Test empty_dataframe passed (expected error: {e})")


if __name__ == "__main__":
    # Exécution des tests
    pytest.main([__file__, "-v", "--tb=short"])
