# MedoraAI

Privacy-preserving medical image inference and federated learning platform built with FastAPI, PyTorch, and HuggingFace Transformers. Supports multi-modality image classification, radiologist-in-the-loop review, PACS (DICOM/HL7/FHIR) integration, hospital onboarding, and differentially private federated aggregation.

## Overview

- **Medical Image Inference:** Routes uploaded JPEG, PNG, and DICOM images to specialized HuggingFace/PyTorch models with async request queuing.
- **Radiologist Review:** Web review queue (`static/radiologist_review.html`) for confirming, correcting, or skipping predictions and feeding verified labels back into training.
- **Federated Learning:** Multi-hospital training via FedAvg / async FedAvg, split learning, and differential privacy (`federated/`) so raw patient images stay local.
- **Hospital Onboarding & Admin:** Web dashboards for onboarding hospital nodes, monitoring federated rounds, and tracking Prometheus metrics (`/metrics`).
- **Security & Storage:** RS256 JWT authentication, AES-256-GCM model/data encryption, Redis-backed rate limiting, audit logging, and PostgreSQL / SQLAlchemy storage.

## Supported Models

| Model | Modality | Task | Backbone |
|---|---|---|---|
| Fracture Detector | X-Ray | Bone fracture detection | SigLIP |
| Pneumonia Detector | Chest X-Ray | Pneumonia detection | Vision Transformer |
| Skin Cancer Detector | Dermoscopy | 7-class skin lesion classification | Swin Transformer |
| Diabetic Retinopathy | Fundus | DR severity grading | DINOv2 |
| Brain Tumor Detector | MRI | Glioma, meningioma, pituitary | Swin Transformer |
| Lung Nodule / Cancer Detector | CT Scan | Lung nodule and cancer classification | ResNet-50 / DETR |
| Breast Cancer Detector | Mammogram | Benign vs. malignant | Vision Transformer |
| COVID-19 CT Detector | CT Scan | COVID vs. non-COVID | ViT |
| Ultrasound Classifier | Breast Ultrasound | Benign, malignant, normal | ViT |
| GI Disease Detector | Endoscopy | Tumor vs. normal | ViT |

## Project Structure

```
MedoraAI/
├── main.py                     # FastAPI entry point
├── config.py                   # Application and model configuration
├── config_production.py        # Production settings
├── api/                        # Inference, auth, federated, radiologist, and PACS routes
├── federated/                  # FedAvg, async FedAvg, split learning, differential privacy
├── models/                     # Model loader, preprocessing, validation, and weight utilities
├── database/                   # Schema migrations
├── utils/                      # Database utilities
├── middleware/                 # Rate limiting middleware
├── security/                   # JWT (RS256), AES-256-GCM crypto, TLS, rate limiter
├── monitoring/                 # Prometheus metrics and audit logger
├── static/                     # Web dashboards (inference, radiologist review, federated, onboarding, admin)
├── deploy/                     # Install script, systemd unit, and Nginx config
├── docker/                     # Docker Compose and Prometheus config
├── tests/                      # API, model, federated learning, and load tests
├── Dockerfile
└── requirements.txt
```

## Quick Start

### Local Setup

```bash
git clone https://github.com/ArshCipher/MedoraAI.git
cd MedoraAI

python3 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
cp .env.example .env
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```

### Web Interfaces & Docs

- Inference UI: `http://localhost:8000/`
- Radiologist Review: `http://localhost:8000/radiologist_review.html`
- Federated Learning Dashboard: `http://localhost:8000/federated.html`
- Hospital Onboarding: `http://localhost:8000/hospital_onboarding.html`
- Admin Dashboard: `http://localhost:8000/admin_dashboard.html`
- API Docs (Swagger / ReDoc): `http://localhost:8000/docs`, `http://localhost:8000/redoc`
- Prometheus Metrics: `http://localhost:8000/metrics`

### Docker

```bash
docker build -t medora-ai .
docker run -p 8000:8000 --env-file .env medora-ai
```

Or with Docker Compose:

```bash
cd docker
docker-compose up -d
```

## Testing

```bash
pytest
```

## Contributors

Team AlgoRhythm: Arshdeep Singh, Tushar Chopra, Dhairya Jain.

## License

MIT License.
