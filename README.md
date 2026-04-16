# 🫀 Heart Disease Prediction – MLOps Project


![CI/CD Pipeline](https://github.com/Hi203-prog/xops-heartdiseasepredic/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10-blue.svg)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)


Projet de prédiction du risque de maladies cardiaques basé sur le machine learning, avec une approche **MLOps** incluant :
- entraînement du modèle
- API FastAPI
- conteneurisation avec Docker
- orchestration avec Docker Compose

---




---

##  Objectif du projet
Développer une API capable de prédire le risque de maladie cardiaque à partir de données médicales d’un patient, et la rendre **facilement déployable et reproductible** grâce à Docker.

---

##  Structure du projet

```text
xops-heartdiseasepredic/
├── Dockerfile
├── docker-compose.yml
├── .dockerignore
├── requirements.txt
├── README.md
├── .gitignore
├── src/
│   ├── app.py
│   ├── train.py
│   ├── data_preprocessing.py
│   └── __init__.py
├── models/
│   ├── heart_disease_model.pkl
│   ├── preprocessor.pkl
│   └── metrics.json
├── data/
│   └── heart_data.csv
├── tests/
└── .github/
```

## – Exécution locale (sans Docker)

1️⃣ Créer et activer l’environnement virtuel

python -m venv venv
source venv/Scripts/activate
2️⃣ Installer les dépendances

pip install -r requirements.txt
3️⃣ Entraîner le modèle

python src/train.py --data data/heart_data.csv
➡️ Cette étape génère :

le modèle (models/heart_disease_model.pkl)

le préprocesseur (models/preprocessor.pkl)

les métriques (models/metrics.json)

4️⃣ Lancer l’API FastAPI

uvicorn src.app:app --reload
5️⃣ Tester l’API
Health check :
http://127.0.0.1:8000/health

## Phase 2 – Dockerisation du projet
Objectif de cette phase
Conteneuriser l’API

Assurer la portabilité du projet

Permettre à n’importe qui de lancer l’API sans configuration complexe

📦 Prérequis
Docker Desktop installé
https://www.docker.com/products/docker-desktop

Vérification :

docker --version
docker compose version
▶Étape 1 – Dockerfile
Le Dockerfile permet de construire une image Docker optimisée de l’API FastAPI.

✔ Image légère (python:3.10-slim)
✔ Bonnes pratiques Docker
✔ Utilisateur non-root
✔ Healthcheck intégré

▶Étape 2 – .dockerignore
Le fichier .dockerignore permet :

d’ignorer les fichiers inutiles

de réduire la taille de l’image

d’accélérer le build Docker

▶Étape 3 – Docker Compose
docker-compose.yml permet de :

lancer l’API en une seule commande

exposer le port 8000

monter les volumes data/ et models/

vérifier automatiquement l’état de l’API

▶Étape 4 – Lancer le projet avec Docker
Construire et lancer

docker compose up -d --build
Vérifier que le conteneur tourne

docker ps
▶Étape 5 – Tester l’API dans Docker

curl http://localhost:8000/health
Réponse attendue :


{
  "status": "healthy",
  "model_loaded": true,
  "preprocessor_loaded": true
}
Swagger UI
Ouvrir dans le navigateur :

http://localhost:8000/docs
🧪 Exemple de requête de prédiction

curl -X POST http://localhost:8000/predict \
-H "Content-Type: application/json" \
-d '{
  "BMI": 28.5,
  "Smoking": "Yes",
  "AlcoholDrinking": "No",
  "Stroke": "No",
  "PhysicalHealth": 5,
  "MentalHealth": 10,
  "DiffWalking": "No",
  "Sex": "Male",
  "AgeCategory": "55-59",
  "Race": "White",
  "Diabetic": "No",
  "PhysicalActivity": "Yes",
  "GenHealth": "Good",
  "SleepTime": 7,
  "Asthma": "No",
  "KidneyDisease": "No",
  "SkinCancer": "No"
}'
Réponse attendue

{
  "prediction": "Pas de maladie",
  "probability": 0.34,
  "risk_level": "Faible"
}
 Arrêter le projet

docker compose down


## – Déploiement Kubernetes avec Minikube

### Prérequis
- Docker hub
- Minikube
- kubectl

### Lancer Minikube
minikube start

### Déployer l’application
kubectl apply -f k8s/

### Vérifier
kubectl get pods
kubectl get svc

### Accéder à l’API
minikube service heart-disease-service --url


## 👥 Équipe
- **Hamdouni Hiba**
- **Mahboub Wissal**


## Status du projet
En cours de développement 
