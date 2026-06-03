#!/usr/bin/env python3
"""
AI Image Classifier with AMD ROCm GPU Support
"""

import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import json
import os


class ImageClassifier:
    """Image classifier optimized for AMD ROCm GPUs."""
    
    def __init__(self, model='resnet50', device=None):
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)
        self.model = self._load_model(model)
        self.model.eval()
        
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    
    def _load_model(self, model_name):
        models_dict = {
            'resnet50': models.resnet50,
            'resnet101': models.resnet101,
            'vgg16': models.vgg16,
            'efficientnet_b0': models.efficientnet_b0,
        }
        model = models_dict[model_name](pretrained=True)
        return model.to(self.device)
    
    def classify(self, image_path, top_k=5):
        image = Image.open(image_path).convert('RGB')
        input_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
        
        top_probs, top_indices = torch.topk(probabilities, top_k)
        
        results = []
        for prob, idx in zip(top_probs, top_indices):
            results.append({
                'label': idx.item(),
                'confidence': prob.item()
            })
        return results


if __name__ == '__main__':
    import sys
    if len(sys.argv) < 2:
        print("Usage: python classifier.py <image_path>")
        sys.exit(1)
    
    classifier = ImageClassifier()
    results = classifier.classify(sys.argv[1])
    
    print(f"\nClassification Results for {sys.argv[1]}:")
    for r in results:
        print(f"  Class {r['label']}: {r['confidence']:.2%}")
