# MedoraAI Frontend

Static HTML, CSS, and JavaScript web interface served by the MedoraAI FastAPI backend.

## Pages

- `index.html` - Medical image upload and inference UI (JPEG, PNG, DICOM)
- `radiologist_review.html` - Radiologist review queue with keyboard shortcuts
- `federated.html` - Federated learning rounds, split learning, and privacy budget dashboard
- `hospital_onboarding.html` - Hospital node onboarding workflow
- `admin_dashboard.html` - Administration view
- `dashboard.html` - System overview dashboard
- `login.html` - User login page

## Running Locally

Served directly by FastAPI from the repository root:

```bash
python -m uvicorn main:app --host 0.0.0.0 --port 8000
```
