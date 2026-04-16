# Image Python légère
FROM python:3.10-slim

#  Dossier de travail dans le container
WORKDIR /app

#  Copier les dépendances
COPY requirements.txt .

#  Installer les dépendances
RUN pip install --no-cache-dir -r requirements.txt

# Copier le code + modèles
COPY src/ src/
COPY models/ models/

# Port exposé par l’API
EXPOSE 8000

# Commande de lancement
CMD ["uvicorn", "src.app:app", "--host", "0.0.0.0", "--port", "8000"]


