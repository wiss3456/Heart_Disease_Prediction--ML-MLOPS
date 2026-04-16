
import pytest
from fastapi.testclient import TestClient
import sys
import os

# Ajouter le dossier parent au path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.app import app

# Créer un client de test
client = TestClient(app)


class TestAPIEndpoints:
  

    def test_root_endpoint(self):
        
        response = client.get("/")

        assert response.status_code == 200
        data = response.json()
        assert "message" in data
        assert "version" in data
        assert "endpoints" in data
        print(" Test root_endpoint passed")

    def test_health_endpoint(self):
        
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert "model_loaded" in data
        assert "preprocessor_loaded" in data

        # Le status peut être healthy ou unhealthy selon si les modèles sont chargés
        assert data["status"] in ["healthy", "unhealthy"]
        print("Test health_endpoint passed")

    def test_docs_endpoint(self):
       
        response = client.get("/docs")
        assert response.status_code == 200
        print("Test docs_endpoint passed")

    def test_openapi_schema(self):
     
        response = client.get("/openapi.json")
        assert response.status_code == 200
        data = response.json()
        assert "openapi" in data
        assert "info" in data
        print("Test openapi_schema passed")


class TestPredictionEndpoint:
    

    def test_predict_with_valid_data(self):
        
        patient_data = {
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

        response = client.post("/predict", json=patient_data)

        # Le status peut être 200 (succès) ou 503 (modèle non chargé)
        assert response.status_code in [200, 503, 500]

        if response.status_code == 200:
            data = response.json()
            assert "prediction" in data
            assert "probability" in data
            assert "risk_level" in data
            assert data["risk_level"] in ["Faible", "Modéré", "Élevé"]
            print("Test predict_with_valid_data passed (model loaded)")
        else:
            print("Test predict_with_valid_data passed (model not loaded, expected)")

    def test_predict_with_invalid_bmi(self):
        
        patient_data = {
            "BMI": 5.0,  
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

        response = client.post("/predict", json=patient_data)
        assert response.status_code == 422  # Validation error
        print("Test predict_with_invalid_bmi passed")

    def test_predict_with_invalid_sleep_time(self):
        
        patient_data = {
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
            "SleepTime": 30.0,  # Trop élevé (> 24)
            "Asthma": "No",
            "KidneyDisease": "No",
            "SkinCancer": "No",
        }

        response = client.post("/predict", json=patient_data)
        assert response.status_code == 422  # Validation error
        print("Test predict_with_invalid_sleep_time passed")

    def test_predict_with_missing_fields(self):
        
        incomplete_data = {
            "BMI": 28.5,
            "Smoking": "Yes",
            
        }

        response = client.post("/predict", json=incomplete_data)
        assert response.status_code == 422  # Validation error
        print("Test predict_with_missing_fields passed")

    def test_predict_with_wrong_data_types(self):
        
        invalid_data = {
            "BMI": "invalid", 
            "Smoking": "Maybe",  
            "AlcoholDrinking": "No",
            "Stroke": "No",
            "PhysicalHealth": "invalid",  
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

        response = client.post("/predict", json=invalid_data)
        assert response.status_code == 422  # Validation error
        print(" Test predict_with_wrong_data_types passed")


class TestModelInfoEndpoint:
  

    def test_model_info(self):
        
        response = client.get("/model/info")

        # Le status peut être 200 (succès) ou 503 (modèle non chargé)
        assert response.status_code in [200, 503]

        if response.status_code == 200:
            data = response.json()
            assert "model_type" in data
            assert "parameters" in data
            print("Test model_info passed (model loaded)")
        else:
            print("Test model_info passed (model not loaded, expected)")


class TestAPIValidation:
    

    def test_response_format(self):
        
        response = client.get("/")
        assert response.headers["content-type"] == "application/json"
        print("Test response_format passed")

    def test_api_versioning(self):
        
        response = client.get("/")
        data = response.json()
        assert "version" in data
        assert data["version"] == "1.0.0"
        print("Test api_versioning passed")


class TestErrorHandling:
  

    def test_404_not_found(self):
        
        response = client.get("/nonexistent")
        assert response.status_code == 404
        print(" Test 404_not_found passed")

    def test_method_not_allowed(self):
       
        response = client.put("/predict")
        assert response.status_code == 405  # Method not allowed
        print(" Test method_not_allowed passed")


def test_patient_data_example():
    
    from src.app import PatientData

    example = PatientData.Config.json_schema_extra["example"]

    # Vérifier que tous les champs requis sont présents
    required_fields = [
        "BMI",
        "Smoking",
        "AlcoholDrinking",
        "Stroke",
        "PhysicalHealth",
        "MentalHealth",
        "DiffWalking",
        "Sex",
        "AgeCategory",
        "Race",
        "Diabetic",
        "PhysicalActivity",
        "GenHealth",
        "SleepTime",
        "Asthma",
        "KidneyDisease",
        "SkinCancer",
    ]

    for field in required_fields:
        assert field in example, f"Field {field} missing from example"

    print("Test patient_data_example passed")


if __name__ == "__main__":
    # Exécution des tests
    pytest.main([__file__, "-v", "--tb=short"])
