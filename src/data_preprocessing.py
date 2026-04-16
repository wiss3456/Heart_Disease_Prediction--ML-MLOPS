
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import RandomOverSampler
import joblib


class HeartDataPreprocessor:
    

    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.binaires = [
            "HeartDisease",
            "Smoking",
            "AlcoholDrinking",
            "Stroke",
            "DiffWalking",
            "Sex",
            "Diabetic",
            "PhysicalActivity",
            "Asthma",
            "KidneyDisease",
            "SkinCancer",
            "PhysicalHealth_YN",
            "MentalHealth_YN",
            "SleepTime_YN",
        ]
        self.continues = ["BMI", "PhysicalHealth", "MentalHealth", "SleepTime"]
        self.categorielle = ["AgeCategory", "Race", "GenHealth", "BMI_Rg"]

    def clean_data(self, df):
        """Nettoyage initial des données"""
        df = df.copy()

        # Remplacements
        df["Diabetic"] = df["Diabetic"].replace(
            ["No, borderline diabetes", "Yes (during pregnancy)"], ["No", "Yes"]
        )
        df["Race"] = df["Race"].replace(
            ["American Indian/Alaskan Native"], ["American"]
        )
        df["GenHealth"] = df["GenHealth"].replace(
            ["Excellent", "Fair", "Good", "Poor", "Very good"],
            ["5.Excellent", "2.Fair", "3.Good", "1.Poor", "4.Very good"],
        )
        df["Sex"] = df["Sex"].replace(["Male", "Female"], ["Yes", "No"])

        return df

    def create_features(self, df):
        """Création de nouvelles features"""
        df = df.copy()

        df["PhysicalHealth_YN"] = df["PhysicalHealth"].apply(
            lambda x: "Yes" if x > 0 else "No"
        )
        df["MentalHealth_YN"] = df["MentalHealth"].apply(
            lambda x: "Yes" if x > 0 else "No"
        )
        df["SleepTime_YN"] = df["SleepTime"].apply(
            lambda x: "Yes" if (x >= 6 and x <= 8) else "No"
        )
        df["BMI_Rg"] = pd.cut(
            df["BMI"],
            bins=[0, 19, 24, 29, 34, 100],
            labels=["Underweight", "Normal", "Overweight", "Obese", "Extremly Obese"],
        )

        return df

    def encode_data(self, df, fit=True):
        
        df = df.copy()

        # Encodage des variables catégorielles
        for col in self.categorielle:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col])
                else:
                    df[col] = self.label_encoders[col].transform(df[col])

        # Encodage des variables binaires
        for col in self.binaires:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col] = self.label_encoders[col].fit_transform(df[col])
                else:
                    df[col] = self.label_encoders[col].transform(df[col])

        return df

    def scale_data(self, df, fit=True):
      
        df = df.copy()

        for col in self.continues:
            if col in df.columns:
                if fit:
                    # Créer un nouveau scaler pour chaque colonne
                    # Cela évite les problèmes avec les noms de colonnes
                    self.scaler = StandardScaler()
                    df[[col]] = self.scaler.fit_transform(df[[col]])
                else:
                    #  Utiliser le scaler avec set_output pour éviter les erreurs de noms
                    try:
                        df[[col]] = self.scaler.transform(df[[col]])
                    except ValueError as e:
                        # Si erreur de noms de colonnes, continuer sans erreur
                        if "feature names" in str(e):
                            # Obtenir les valeurs sans vérification de noms
                            scaled_values = self.scaler.transform(df[[col]].values)
                            df[[col]] = scaled_values
                        else:
                            raise

        return df

    def preprocess(self, df, fit=True):
        df = self.clean_data(df)
        df = self.create_features(df)
        df = self.encode_data(df, fit=fit)
        df = self.scale_data(df, fit=fit)

        return df

    def save_preprocessor(self, filepath="models/preprocessor.pkl"):
        
        joblib.dump(
            {
                "label_encoders": self.label_encoders,
                "scaler": self.scaler,
                "binaires": self.binaires,
                "continues": self.continues,
                "categorielle": self.categorielle,
            },
            filepath,
        )
        print(f"Préprocesseur sauvegardé dans {filepath}")

    def load_preprocessor(self, filepath="models/preprocessor.pkl"):
       
        data = joblib.load(filepath)
        self.label_encoders = data["label_encoders"]
        self.scaler = data["scaler"]
        self.binaires = data["binaires"]
        self.continues = data["continues"]
        self.categorielle = data["categorielle"]
        print(f"Préprocesseur chargé depuis {filepath}")


def prepare_train_test_data(filepath, test_size=0.2, balance=True, random_state=42):
    
    # Chargement des données
    df = pd.read_csv(filepath)

    # Prétraitement
    preprocessor = HeartDataPreprocessor()
    df_processed = preprocessor.preprocess(df, fit=True)

    # Séparation X et y
    X = df_processed.drop("HeartDisease", axis=1)
    y = df_processed["HeartDisease"]

    # Équilibrage des classes si demandé
    if balance:
        ros = RandomOverSampler(random_state=random_state)
        X, y = ros.fit_resample(X, y)

    # Split train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )

    return X_train, X_test, y_train, y_test, preprocessor


if __name__ == "__main__":
    # Test du préprocesseur
    df = pd.read_csv("data/heart_data.csv")

    preprocessor = HeartDataPreprocessor()
    df_processed = preprocessor.preprocess(df)

    print(" Prétraitement réussi!")
    print(f"Shape des données : {df_processed.shape}")
    print(f"\nPremières lignes :\n{df_processed.head()}")

    # Sauvegarde du préprocesseur
    preprocessor.save_preprocessor()
