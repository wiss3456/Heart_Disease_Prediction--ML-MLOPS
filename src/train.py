
import argparse
import joblib
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from src.data_preprocessing import prepare_train_test_data


class HeartDiseaseModel:
   

    def __init__(self, **model_params):
       
        # Paramètres optimisés par défaut
        default_params = {
            "n_estimators": 250,
            "max_depth": 15,
            "min_samples_split": 30,
            "min_samples_leaf": 15,
            "max_features": "sqrt",
            "random_state": 42,
            "n_jobs": -1,
        }

        # Fusion avec les paramètres fournis
        default_params.update(model_params)

        self.model = RandomForestClassifier(**default_params)
        self.model_params = default_params
        self.metrics = {}

    def train(self, X_train, y_train):
        
        print("Entraînement du modèle en cours...")
        self.model.fit(X_train, y_train)
        print("Entraînement terminé!")

    def evaluate(self, X_train, y_train, X_test, y_test):
        
        # Prédictions
        y_train_pred = self.model.predict(X_train)
        y_test_pred = self.model.predict(X_test)

        # Métriques TRAIN
        train_metrics = {
            "accuracy": accuracy_score(y_train, y_train_pred),
            "precision": precision_score(y_train, y_train_pred),
            "recall": recall_score(y_train, y_train_pred),
            "f1_score": f1_score(y_train, y_train_pred),
        }

        # Métriques TEST
        test_metrics = {
            "accuracy": accuracy_score(y_test, y_test_pred),
            "precision": precision_score(y_test, y_test_pred),
            "recall": recall_score(y_test, y_test_pred),
            "f1_score": f1_score(y_test, y_test_pred),
        }

        # Classification report
        class_report = classification_report(
            y_test,
            y_test_pred,
            target_names=["Pas de maladie", "Maladie"],
            output_dict=True,
        )

        # Matrice de confusion
        conf_matrix = confusion_matrix(y_test, y_test_pred)

        self.metrics = {
            "train": train_metrics,
            "test": test_metrics,
            "classification_report": class_report,
            "confusion_matrix": conf_matrix.tolist(),
            "overfitting_gap": train_metrics["f1_score"] - test_metrics["f1_score"],
        }

        return self.metrics

    def print_metrics(self):
       
        if not self.metrics:
            print("Aucune métrique disponible. Exécutez evaluate() d'abord.")
            return

        print("\n" + "=" * 60)
        print("RÉSULTATS D'ENTRAÎNEMENT")
        print("=" * 60)

        print("\nMÉTRIQUES TRAIN:")
        for metric, value in self.metrics["train"].items():
            print(f"  {metric.capitalize():12} : {value:.4f}")

        print("\nMÉTRIQUES TEST:")
        for metric, value in self.metrics["test"].items():
            print(f"  {metric.capitalize():12} : {value:.4f}")

        print("\nANALYSE DU SURAPPRENTISSAGE:")
        gap = self.metrics["overfitting_gap"]
        print(f"  Différence F1 (Train - Test) : {gap:.4f}")

        if gap < 0.05:
            print("  EXCELLENT : Pas de surapprentissage!")
        elif gap < 0.10:
            print("  BON : Léger surapprentissage acceptable")
        else:
            print("  ATTENTION : Surapprentissage détecté")

        print("\nMATRICE DE CONFUSION:")
        print(f"  {self.metrics['confusion_matrix']}")
        print("=" * 60)

    def save_model(self, filepath="models/heart_disease_model.pkl"):
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            "model": self.model,
            "params": self.model_params,
            "metrics": self.metrics,
            "trained_at": datetime.now().isoformat(),
        }

        joblib.dump(model_data, filepath)
        print(f"Modèle sauvegardé dans {filepath}")

    def save_metrics(self, filepath="models/metrics.json"):
        
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)

        with open(filepath, "w") as f:
            json.dump(self.metrics, f, indent=2)

        print(f"Métriques sauvegardées dans {filepath}")

    @staticmethod
    def load_model(filepath="models/heart_disease_model.pkl"):
        
        model_data = joblib.load(filepath)

        instance = HeartDiseaseModel()
        instance.model = model_data["model"]
        instance.model_params = model_data["params"]
        instance.metrics = model_data.get("metrics", {})

        print(f"Modèle chargé depuis {filepath}")
        print(f"  Entraîné le : {model_data.get('trained_at', 'Inconnu')}")

        return instance


def main():
    
    parser = argparse.ArgumentParser(
        description="Entraînement du modèle de prédiction des maladies cardiaques"
    )
    parser.add_argument(
        "--data",
        type=str,
        default="data/heart_data.csv",
        help="Chemin vers le fichier de données",
    )
    parser.add_argument(
        "--model-output",
        type=str,
        default="models/heart_disease_model.pkl",
        help="Chemin de sauvegarde du modèle",
    )
    parser.add_argument(
        "--test-size", type=float, default=0.2, help="Proportion des données de test"
    )

    args = parser.parse_args()

    # Préparation des données
    print("Chargement et prétraitement des données...")
    X_train, X_test, y_train, y_test, preprocessor = prepare_train_test_data(
        args.data, test_size=args.test_size, balance=True
    )

    print(f"Données préparées:")
    print(f"  - Train: {X_train.shape}")
    print(f"  - Test:  {X_test.shape}")

    # Sauvegarde du préprocesseur
    preprocessor.save_preprocessor("models/preprocessor.pkl")

    # Création et entraînement du modèle
    model = HeartDiseaseModel()
    model.train(X_train, y_train)

    # Évaluation
    model.evaluate(X_train, y_train, X_test, y_test)
    model.print_metrics()

    # Sauvegarde
    model.save_model(args.model_output)
    model.save_metrics("models/metrics.json")

    print("\nPipeline d'entraînement terminé avec succès!")


if __name__ == "__main__":
    main()
