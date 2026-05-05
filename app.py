# Face Mask Detection

# not building model from scratch, instead using pretrained model (transfer learning) and fine-tuning them as per need

from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
import torchvision.transforms as transforms
import io

from model import get_model

app = FastAPI()

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'

# Load Model
model = get_model(num_classes = 2) # change if more classes
model.load_state_dict(torch.load('model.pth', map_location = device))
model.to(device)
model.eval()

# Transform (same as training)
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5]*3, [0.5]*3)
])

# Class names (IMPORTANT: must match dataset)
class_names = ['with_mask', 'without_mask']

@app.get('/')
def home():
    return {'message':  'Face Mask Detection API is running'}

@app.post('/predict')
async def predict(file: UploadFile = File(...)):

    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')

    image = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(image)
        _, predicted = torch.max(outputs, 1)

    return {
        'prediction': class_names[predicted.item()]
    }