# MedoraAI Frontend

Static HTML, CSS, and JavaScript web interface for the MedoraAI inference server.

## Pages

- `index.html` - Medical image upload and inference UI (supports PNG, JPG, and DICOM files)
- `federated.html` - Federated learning status, split learning, and privacy budget view
- `radiologist_review.html` - Radiologist review queue with keyboard shortcuts (`1` Positive, `2` Negative, `Enter` Submit, `Esc` Skip)
- `admin_dashboard.html` - System administration view
- `login.html` - Authentication page

## Structure

```
static/
├── index.html
├── federated.html
├── radiologist_review.html
├── admin_dashboard.html
├── dashboard.html
├── login.html
├── css/
│   └── styles.css
└── js/
    └── app.js
```

## API Usage

The main upload view submits images via `multipart/form-data` to `POST /api/inference`:

```javascript
// FormData fields
// file: File (PNG, JPG, or DICOM)
// disease_type: string
// patient_id: string (optional)
```

Example response:
```json
{
  "request_id": "REQ-ABC123",
  "predictions": [
    { "class": "Pneumonia", "confidence": 0.92 },
    { "class": "Normal", "confidence": 0.05 }
  ],
  "model_used": "chest_xray_model",
  "processing_time": 1.45,
  "patient_id": "PT-2025-001"
}
```

## Running Locally

Static files are served directly by the FastAPI server from the repository root:

```bash
python main.py
# Open https://localhost:8000
```

## Customization

- Update theme variables in `:root` inside `css/styles.css`.
- Add or remove disease categories in the `<select>` options in `index.html` and matching backend routes.
