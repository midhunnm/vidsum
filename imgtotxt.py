from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
import requests
import torch

# 1. Set the device (use GPU if available, otherwise CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"

# 2. Load the Processor and Model explicitly
model_id = "Salesforce/blip-image-captioning-base"
processor = BlipProcessor.from_pretrained(model_id)
model = BlipForConditionalGeneration.from_pretrained(model_id).to(device)

# 3. Load your image
url = "C:\\Users\\97155\\OneDrive\\Desktop\\11\\a.jpg"
image = Image.open(url).convert('RGB')

# 4. Process the image into tensors 
# (This handles resizing, normalizing, and converting to the format the model expects)
inputs = processor(images=image, return_tensors="pt").to(device)

# 5. Generate output tokens
# You can add parameters here like max_new_tokens=50, num_beams=5, etc.
outputs = model.generate(**inputs)

# 6. Decode the raw tokens back into a human-readable string
caption = processor.decode(outputs[0], skip_special_tokens=True)

print(f"Generated Caption: {caption}")