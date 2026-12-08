# MedoraAI - Medical Inference Server

FastAPI-based medical image classification backend with multi-hospital federated learning, a radiologist review queue, and PACS (DICOM/HL7/FHIR) integration.

## Overview

MedoraAI combines an asynchronous FastAPI frontend with a `ProcessPoolExecutor` worker pool to serve 15 medical image classification models alongside federated training and clinical review workflows:

- **Supervised Inference:** Routes incoming images by modality/disease type to pre-loaded PyTorch models with async request queuing and circuit breaker protection.
- **Federated Learning:** Supports multi-hospital training rounds using FedAvg, async FedAvg, split learning, and differential privacy (`federated/`).
- **Radiologist Review Dashboard:** Web interface (`static/radiologist_review.html`) for inspecting model predictions, assigning ground-truth labels, and tracking agreement metrics.
- **PACS Integration:** Handles DICOM parsing (`pydicom`), HL7 v2.5 order/result messages (`ORM^O01`, `ORU^R01`), and FHIR `ImagingStudy` / `DiagnosticReport` resources.
- **Monitoring:** Exposes Prometheus metrics at `/metrics` and serves live status dashboards.

## Architecture

```
Clients / PACS (DICOM, HL7, FHIR) / Web Dashboards
                        |
                        v
            FastAPI Application Server
   (API key auth, routing, asyncio.Queue, metrics)
            |                           |
            v                           v
   Supervised Inference        Federated Learning
   - Modality router           - Local hospital clients
   - ProcessPoolExecutor       - FedAvg / Async FedAvg
   - 15 PyTorch models         - Differential privacy
            |                           |
            v                           v
      Radiologist Review & Prometheus Monitoring
```

## Project Structure

```
MedoraAI/
├── main.py                     # FastAPI entry point
├── config.py                   # Development configuration
├── config_production.py        # Production configuration
├── api/                        # Route handlers (inference, federated, radiologist, PACS, auth)
├── federated/                  # FedAvg, async FedAvg, split learning, differential privacy
├── models/                     # Model wrappers and weight loaders
├── database/                   # Storage layer
├── middleware/                 # Request middleware
├── security/                   # Auth and security helpers
├── monitoring/                 # Metrics and health reporting
├── static/                     # HTML/CSS/JS dashboards (federated, radiologist review, admin)
├── docker/                     # Dockerfile, docker-compose.yml, prometheus.yml
├── tests/                      # Unit and integration tests
└── requirements.txt
```

## Supported Models & Modalities

| Disease Type | Task | Backbone | Training Mode |
|---|---|---|---|
| `chest_xray` | Pneumonia / TB detection | ResNet-50 | Supervised + Federated |
| `dermoscopy` | Skin lesion classification (7 classes) | DenseNet-121 | Supervised + Federated |
| `fundus` | Diabetic retinopathy grading (5 classes) | EfficientNet-B0 | Supervised + Federated |
| `mammogram` | Breast cancer grading (4 classes) | MobileNet-V2 | Supervised + Federated |
| `brain_mri` | Brain tumor classification (4 classes) | VGG-19 | Supervised + Federated |
| `ct_scan` | Lung nodule detection | ResNet-34 | Supervised |
| `colonoscopy` | Polyp detection | Inception-v3 | Supervised |
| `cardiac_mri` | Cardiac condition classification | ResNet-50 | Supervised |
| `pathology` | Cancer grading (grades 1-4) | DenseNet-121 | Supervised |
| `orthopedic` | Fracture detection | Inception-v3 | Supervised |
| `kidney_ct` | Kidney stone detection | ResNet-34 | Supervised |
| `liver_mri` | Liver disease classification | ResNet-50 | Supervised |
| `retinal` | Retinal disease classification | EfficientNet-B0 | Supervised |
| `endoscopy` | GI abnormality detection | ResNet-34 | Supervised |
| `ultrasound` | Ultrasound classification | MobileNet-V2 | Supervised |

## Quick Start

### Prerequisites
- Python 3.11+
- 16 GB RAM recommended (NVIDIA GPU optional for faster inference)

### Local Setup
```bash
git clone https://github.com/ArshCipher/MedoraAI.git
cd MedoraAI

python -m venv venv
source venv/bin/activate  # Windows: .\venv\Scripts\activate

pip install -r requirements.txt
cp .env.example .env
python main.py
```

By default the server listens on `https://localhost:8000` using a self-signed certificate in `certs/`.

### Web Interfaces & Docs
- Swagger UI: `https://localhost:8000/docs`
- ReDoc: `https://localhost:8000/redoc`
- Federated Learning Dashboard: `https://localhost:8000/federated.html`
- Radiologist Review Dashboard: `https://localhost:8000/radiologist_review.html`
- Admin Dashboard: `https://localhost:8000/admin_dashboard.html`
- Prometheus Metrics: `https://localhost:8000/metrics`

### Docker
```bash
cd docker
docker-compose up -d
```

## API Examples

### Supervised Inference
```bash
# Submit an image for prediction
curl -k -X POST "https://localhost:8000/api/v1/predict" \
  -H "X-API-Key: dev-key-12345" \
  -F "image=@chest_xray.jpg" \
  -F "disease_type=chest_xray"

# Fetch result by request ID
curl -k -X GET "https://localhost:8000/api/v1/result/{request_id}" \
  -H "X-API-Key: dev-key-12345"
```

### Federated Learning
```bash
# List registered hospitals
curl -k https://localhost:8000/api/v1/federated/hospitals

# Trigger local training round
curl -k -X POST "https://localhost:8000/api/v1/federated/train" \
  -H "Content-Type: application/json" \
  -d '{"hospital_id": "hospital_1"}'

# Inspect global model status
curl -k https://localhost:8000/api/v1/federated/global_model
```

### Radiologist Review
```bash
curl -k https://localhost:8000/api/v1/radiologist/stats
curl -k https://localhost:8000/api/v1/radiologist/next_case
curl -k -X POST "https://localhost:8000/api/v1/radiologist/submit_review" \
  -H "Content-Type: application/json" \
  -d '{"case_id": "case_123", "radiologist_label": "positive"}'
```

### PACS Integration
```bash
# DICOM upload
curl -k -X POST "https://localhost:8000/api/v1/pacs/dicom" \
  -F "dicom_file=@image.dcm" \
  -F "disease_type=chest_xray"

# HL7 message
curl -k -X POST "https://localhost:8000/api/v1/pacs/hl7" \
  -H "Content-Type: text/plain" \
  -d "MSH|^~\&|HIS|HOSPITAL|RADIOLOGY|PACS|20231120120000||ORM^O01|MSG001|P|2.5"

# FHIR ImagingStudy lookup
curl -k https://localhost:8000/api/v1/pacs/fhir/study_123
```

## Testing

```bash
pytest
python test_api.py
python test_federated.py
python test_radiologist_system.py
```

## License

MIT License.
