# Modelo B: MEL vs NV con TCAV por imagen

## Ejecutar
```bash
python -m venv .venv
source .venv/bin/activate        # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```
> En Windows, usa `python -m uvicorn` para evitar errores si la carpeta `Scripts` de Python no está en el `PATH`.
Abre http://127.0.0.1:8000 y sube una foto. `GET /health` confirma que cargó el modelo y los 7 CAV.

## Contenido
- `app.py`: API (FastAPI). Carga el modelo y los CAV, y responde en `POST /predict`.
- `static/index.html`: la página.
- `models/model_b_simclr_finetuned_full.pth`: pesos del Modelo B (ResNet50 + clasificador, NV=0, MEL=1).
- `models/trained_cavs.pkl`: 7 CAV de `layer3` (1024 dimensiones) con su accuracy.

## Qué calcula
- Preprocesado igual que en entrenamiento: resize 224x224 y normalización ImageNet.
- Probabilidad NV/MEL con softmax.
- Por cada concepto: derivada direccional del logit MEL respecto a `layer3` (gradiente promediado en el espacio, producto punto con el CAV). Se muestra normalizada por la norma del gradiente (rango -1 a 1). Positivo empuja a melanoma, negativo a nevus.
- Los CAV con accuracy menor a 0.70 se marcan como poco fiables (mismo umbral que el notebook).
