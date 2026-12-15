# Prédiction ERP — API

API de prédiction pour un ERP (modèles de Machine Learning servis via API).

## Stack technique

- Python
- FastAPI
- scikit-learn
- pandas
- Docker

## Structure du projet

```text
Prédiction ERP — API/
├── Dockerfile
├── ProjetBI_V2.ipynb.zip
├── README.md
├── app.py
├── model.py
├── models/
│   ├── encoder_category.pkl
│   ├── encoder_customer.pkl
│   ├── encoder_favorite_category.pkl
│   ├── encoder_product.pkl
│   └── product_model.pkl
├── models.zip
├── request.py
├── requirements.txt
└── utils.py
```

## Installation et lancement

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Auteur

Ouattara Kiboyou Mohamed — [@kiboyou](https://github.com/kiboyou)
