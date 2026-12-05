# Chest X-ray Research Demo

Upload a frontal chest X-ray and get scores for 14 findings with a Grad-CAM heatmap. Research prototype, not a medical device.

## Run on a laptop
    pip install -r requirements.txt
    python app.py
Open http://127.0.0.1:5000

## Deploy with Docker
    docker build -t xray-demo .
    docker run -p 7860:7860 xray-demo
Open http://localhost:7860. On a host (Render, Railway, Hugging Face Spaces with SDK "Docker"), point it at this repo and use port 7860.

## Files
- app.py: Flask server, model, Grad-CAM, degradation
- model.pth: trained weights (16 MB, must stay next to app.py)
- templates/index.html and static/fig_effects.png: the page
- requirements.txt, Dockerfile: install and deploy
