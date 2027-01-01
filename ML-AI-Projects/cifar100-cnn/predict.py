# import all the necessary modules
import streamlit as st
import torch
import torch.nn as nn
from pathlib import Path
import torchvision.transforms as transforms
from PIL import Image

# 1. Define the exact model architecture used during training

torch.manual_seed(42)
class CIFAR100_model(nn.Module):
    def __init__(self, input_shape: int, output_shape: int, hidden_layers: int):
        super().__init__()
        self.Block_1 = nn.Sequential(
            nn.Conv2d(in_channels=input_shape, out_channels=hidden_layers, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(hidden_layers),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_layers, out_channels=hidden_layers, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(hidden_layers),
            nn.ReLU(),
            nn.MaxPool2d(2)
            )
        self.Block_2 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_layers, out_channels=hidden_layers, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(hidden_layers),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_layers, out_channels=hidden_layers, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(hidden_layers),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.Block_3 = nn.Sequential(
            nn.Conv2d(in_channels=hidden_layers, out_channels=hidden_layers, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(hidden_layers),
            nn.ReLU(),
            nn.Conv2d(in_channels=hidden_layers, out_channels=hidden_layers, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(hidden_layers),
            nn.ReLU(),
            nn.MaxPool2d(2))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(in_features=hidden_layers*4*4, out_features=hidden_layers),
            nn.ReLU(),
            nn.Linear(in_features=hidden_layers, out_features=hidden_layers),
            nn.ReLU(),
            nn.Linear(in_features=hidden_layers,out_features=output_shape),
            )

    def forward(self, x):
        return self.classifier(self.Block_3(self.Block_2(self.Block_1(x))))

# 2. CIFAR-100 Class Labels (Alphabetical order, matching torchvision)
CIFAR100_CLASSES = [
    'apple', 'aquarium_fish', 'baby', 'bear', 'beaver', 'bed', 'bee', 'beetle', 'bicycle', 'bottle',
    'bowl', 'boy', 'bridge', 'bus', 'butterfly', 'camel', 'can', 'castle', 'caterpillar', 'cattle',
    'chair', 'chimpanzee', 'clock', 'cloud', 'cockroach', 'couch', 'crab', 'crocodile', 'cup', 'dinosaur',
    'dolphin', 'elephant', 'flatfish', 'forest', 'fox', 'girl', 'hamster', 'house', 'kangaroo', 'keyboard',
    'lamp', 'lawn_mower', 'leopard', 'lion', 'lizard', 'lobster', 'man', 'maple_tree', 'motorcycle', 'mountain',
    'mouse', 'mushroom', 'oak_tree', 'orange', 'orchid', 'otter', 'palm_tree', 'pear', 'pickup_truck', 'pine_tree',
    'plain', 'plate', 'poppy', 'porcupine', 'possum', 'rabbit', 'raccoon', 'ray', 'road', 'rocket',
    'rose', 'sea', 'seal', 'shark', 'shrew', 'skunk', 'skyscraper', 'snail', 'snake', 'spider',
    'squirrel', 'streetcar', 'sunflower', 'sweet_pepper', 'table', 'tank', 'telephone', 'television', 'tiger', 'tractor',
    'train', 'trout', 'tulip', 'turtle', 'wardrobe', 'whale', 'willow_tree', 'wolf', 'woman', 'worm'
]



@st.cache_resource
def load_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Resolves the exact path relative to predict.py regardless of terminal folder
    base_dir = Path(__file__).resolve().parent
    weights_path = base_dir / "data" / "model_1_weights.pth"
    model = CIFAR100_model(input_shape=3,
                         output_shape=len(CIFAR100_CLASSES),
                         hidden_layers=128).to(device)
    
    model.load_state_dict(
        torch.load(weights_path, map_location=device, weights_only=True)
    )
    model.eval()
    return model, device

model, device = load_model()

# 4. Image preprocessing (Resize to 32x32 + Normalize)
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5071, 0.4867, 0.4408], std=[0.2675, 0.2565, 0.2761])
])

# 5. streamlit UI
st.title("CIFAR-100 Image Classifier")
st.write("Upload an image to classify it into of the 100 CIFAR-100 object categories.")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded Image", width=250)
    
    transformed = transform(image)
    input_tensor = torch.unsqueeze(transformed, 0).to(device)  # type: ignore
    
    with torch.no_grad():
        outputs = model(input_tensor)
        probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        top5_prob, top5_idx = torch.topk(probabilities, 5)
    
    
    # display the top predictions
    top_class = CIFAR100_CLASSES[top5_idx[0]].replace("_", " ").title()
    top_conf = top5_prob[0].item() * 100
    st.success(f"prediction: {top_class} ({top_conf:.2f}% confidence)")
    
    
    # display Top 5 probabilities 
    st.subheader("Top 5 Predictions")
    for i in range(5):
        label = CIFAR100_CLASSES[top5_idx[i]].replace("_", " ").title()
        score = top5_prob[i].item() * 100
        st.write(f"{i+1}. **{label}** - {score:.2f}%")

print(model.state_dict())