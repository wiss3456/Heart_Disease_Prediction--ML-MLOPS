
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import pandas as pd
import numpy as np
from typing import Optional
import uvicorn
from pathlib import Path
import sys

# Ajouter src au path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data_preprocessing import HeartDataPreprocessor

# Initialisation de l'application
app = FastAPI(
    title="Heart Disease Prediction API",
    description="API pour prédire le risque de maladie cardiaque",
    version="1.0.0",
)

# Variables globales pour le modèle et le préprocesseur
model = None
preprocessor = None
feature_names = None


class PatientData(BaseModel):
    

    BMI: float = Field(..., description="Body Mass Index", ge=10, le=100)
    Smoking: str = Field(..., description="Fumeur (Yes/No)")
    AlcoholDrinking: str = Field(..., description="Consommation d'alcool (Yes/No)")
    Stroke: str = Field(..., description="Antécédents d'AVC (Yes/No)")
    PhysicalHealth: float = Field(
        ..., description="Jours de mauvaise santé physique", ge=0, le=30
    )
    MentalHealth: float = Field(
        ..., description="Jours de mauvaise santé mentale", ge=0, le=30
    )
    DiffWalking: str = Field(..., description="Difficulté à marcher (Yes/No)")
    Sex: str = Field(..., description="Sexe (Male/Female)")
    AgeCategory: str = Field(..., description="Catégorie d'âge")
    Race: str = Field(..., description="Race")
    Diabetic: str = Field(
        ...,
        description="Diabétique (Yes/No/No, borderline diabetes/Yes (during pregnancy))",
    )
    PhysicalActivity: str = Field(..., description="Activité physique (Yes/No)")
    GenHealth: str = Field(
        ..., description="Santé générale (Poor/Fair/Good/Very good/Excellent)"
    )
    SleepTime: float = Field(..., description="Heures de sommeil", ge=0, le=24)
    Asthma: str = Field(..., description="Asthme (Yes/No)")
    KidneyDisease: str = Field(..., description="Maladie rénale (Yes/No)")
    SkinCancer: str = Field(..., description="Cancer de la peau (Yes/No)")

    class Config:
        json_schema_extra = {
            "example": {
                "BMI": 28.5,
                "Smoking": "Yes",
                "AlcoholDrinking": "No",
                "Stroke": "No",
                "PhysicalHealth": 5.0,
                "MentalHealth": 10.0,
                "DiffWalking": "No",
                "Sex": "Male",
                "AgeCategory": "55-59",
                "Race": "White",
                "Diabetic": "No",
                "PhysicalActivity": "Yes",
                "GenHealth": "Good",
                "SleepTime": 7.0,
                "Asthma": "No",
                "KidneyDisease": "No",
                "SkinCancer": "No",
            }
        }


class PredictionResponse(BaseModel):
    

    prediction: str
    probability: float
    risk_level: str


@app.on_event("startup")
async def load_model_and_preprocessor():
    
    global model, preprocessor, feature_names

    try:
        #CHARGER LE MODÈLE
        model_path = Path("models/heart_disease_model.pkl")

        if not model_path.exists():
            print(f"Modèle non trouvé à {model_path}")
            return

        # train.py sauvegarde un dict avec 'model'
        model_data = joblib.load(model_path)
        if isinstance(model_data, dict) and "model" in model_data:
            model = model_data["model"]
        else:
            model = model_data

        print("Modèle chargé")

        # Récupérer les feature_names du modèle
        if hasattr(model, "feature_names_in_"):
            feature_names = list(model.feature_names_in_)
            print(
                f"Features du modèle ({len(feature_names)}): {feature_names[:3]}..."
            )

        #CHARGER LE PRÉPROCESSEUR
        # data_preprocessing.py sauvegarde un dict avec les encoders et scaler
        preprocessor_path = Path("models/preprocessor.pkl")

        if preprocessor_path.exists():
            preprocessor_data = joblib.load(preprocessor_path)

            # Créer une nouvelle instance du préprocesseur
            preprocessor = HeartDataPreprocessor()

            # Charger les attributs sauvegardés
            if isinstance(preprocessor_data, dict):
                if "label_encoders" in preprocessor_data:
                    preprocessor.label_encoders = preprocessor_data["label_encoders"]
                if "scaler" in preprocessor_data:
                    preprocessor.scaler = preprocessor_data["scaler"]
                if "binaires" in preprocessor_data:
                    preprocessor.binaires = preprocessor_data["binaires"]
                if "continues" in preprocessor_data:
                    preprocessor.continues = preprocessor_data["continues"]
                if "categorielle" in preprocessor_data:
                    preprocessor.categorielle = preprocessor_data["categorielle"]

            print("Préprocesseur chargé avec encoders sauvegardés")
        else:
            print("Préprocesseur non trouvé - création d'un nouveau")
            preprocessor = HeartDataPreprocessor()

    except Exception as e:
        print(f"Erreur lors du chargement: {e}")
        import traceback

        traceback.print_exc()


@app.get("/")
async def root():
    
    return {
        "message": "API de prédiction des maladies cardiaques",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
            "model_info": "/model/info",
        },
    }


@app.get("/health")
async def health_check():
    
    model_loaded = model is not None
    preprocessor_loaded = preprocessor is not None

    return {
        "status": "healthy" if (model_loaded and preprocessor_loaded) else "unhealthy",
        "model_loaded": model_loaded,
        "preprocessor_loaded": preprocessor_loaded,
    }


@app.post("/predict")
def predict(data: PatientData):
    
    try:
        if model is None or preprocessor is None:
            raise HTTPException(
                status_code=503, detail="Modèle ou préprocesseur non chargé"
            )

        # ÉTAPE 1 : Convertir les données en DataFrame
        patient_dict = data.dict()
        df_input = pd.DataFrame([patient_dict])

        print(f"\nPRÉDICTION REÇUE")
        print(f"   Input shape: {df_input.shape}")
        print(f"   Colonnes input: {df_input.columns.tolist()}")

        
        try:
            df_processed = df_input.copy()

            # 1. Nettoyage
            df_processed = preprocessor.clean_data(df_processed)
            print(f"Nettoyage OK")

            # 2. Création des features
            df_processed = preprocessor.create_features(df_processed)
            print(f"Features créées")
            print(f"   Colonnes après features: {df_processed.columns.tolist()}")

            # 3. Encodage
            df_processed = preprocessor.encode_data(df_processed, fit=False)
            print(f"Encodage OK")
            print(f"   Colonnes après encodage: {df_processed.columns.tolist()}")

            # 4. Scaling
            df_processed = preprocessor.scale_data(df_processed, fit=False)
            print(f"Scaling OK")
            print(f"   Output shape: {df_processed.shape}")
            print(f"   Colonnes après scaling: {df_processed.columns.tolist()}")

        except Exception as e:
            print(f"Erreur prétraitement: {e}")
            import traceback

            traceback.print_exc()
            raise HTTPException(
                status_code=400, detail=f"Erreur prétraitement: {str(e)}"
            )

        # ÉTAPE 3 : Réordonner les colonnes selon le modèle
        if feature_names:
            missing = set(feature_names) - set(df_processed.columns)
            extra = set(df_processed.columns) - set(feature_names)

            if missing:
                print(f"Colonnes manquantes: {missing}")
                raise HTTPException(
                    status_code=400, detail=f"Colonnes manquantes: {missing}"
                )

            if extra:
                print(f"Colonnes extra supprimées: {extra}")

            df_processed = df_processed[feature_names]
            print(f"Colonnes réordonnées")

        print(f"   Shape final: {df_processed.shape}")

        # ÉTAPE 4 : Prédiction
        try:
            proba = model.predict_proba(df_processed)[0][1]
            pred = model.predict(df_processed)[0]
            print(f"Prédiction: {pred}, Probabilité: {proba:.4f}\n")

        except Exception as e:
            print(f"Erreur prédiction: {e}")
            import traceback

            traceback.print_exc()
            raise HTTPException(status_code=500, detail=f"Erreur prédiction: {str(e)}")

        # ÉTAPE 5 : Formater la réponse
        return {
            "prediction": "Maladie cardiaque" if pred == 1 else "Pas de maladie",
            "probability": round(float(proba), 3),
            "risk_level": (
                "Élevé" if proba > 0.7 else "Modéré" if proba > 0.4 else "Faible"
            ),
        }

    except HTTPException:
        raise
    except Exception as e:
        print(f"Erreur générale: {e}")
        import traceback

        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Erreur: {str(e)}")


@app.get("/model/info")
async def model_info():
  
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non chargé")

    try:
        model_path = Path("models/heart_disease_model.pkl")

        if model_path.exists():
            model_data = joblib.load(model_path)

            if isinstance(model_data, dict):
                metrics = model_data.get("metrics", {})
                params = model_data.get("params", {})
                trained_at = model_data.get("trained_at", "Inconnu")
            else:
                metrics = {}
                params = {}
                trained_at = "Inconnu"

            return {
                "model_type": "Random Forest Classifier",
                "parameters": params,
                "trained_at": trained_at,
                "features_count": len(feature_names) if feature_names else "Unknown",
                "features": feature_names if feature_names else [],
                "metrics": {
                    "train_accuracy": metrics.get("train", {}).get("accuracy"),
                    "train_f1_score": metrics.get("train", {}).get("f1_score"),
                    "test_accuracy": metrics.get("test", {}).get("accuracy"),
                    "test_f1_score": metrics.get("test", {}).get("f1_score"),
                    "test_precision": metrics.get("test", {}).get("precision"),
                    "test_recall": metrics.get("test", {}).get("recall"),
                    "overfitting_gap": metrics.get("overfitting_gap"),
                },
            }
        else:
            raise FileNotFoundError("Fichier modèle non trouvé")

    except Exception as e:
        print(f"Erreur model/info: {e}")
        raise HTTPException(status_code=500, detail=f"Erreur: {str(e)}")


if __name__ == "__main__":
    uvicorn.run("src.app:app", host="0.0.0.0", port=8000, reload=True)
