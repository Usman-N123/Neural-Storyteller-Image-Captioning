# 🧠 Neural Storyteller: Seq2Seq Image Captioning

This repository contains a complete, multimodal deep learning pipeline that generates natural language descriptions for images. Built from scratch using **PyTorch**, this project bridges Computer Vision (CV) and Natural Language Processing (NLP) using an Encoder-Decoder architecture.

## 🚀 Key Features

* **Feature Extraction (Encoder):** Utilizes a pre-trained **ResNet50** model to compress images into 2048-dimensional dense feature vectors.
* **Text Generation (Decoder):** A custom **2-layer LSTM** network that takes image features as its initial hidden state and generates text sequentially.
* **Optimized Data Pipeline:** Custom PyTorch `Dataset` and `DataLoader` classes that map 30,000 images to over 150,000 text captions from the Flickr30k dataset.
* **High-Performance Training:** Features **Dual-GPU training** using PyTorch's `nn.DataParallel`, gradient clipping to prevent exploding gradients, and dynamic padding for sequences.
* **Advanced Inference:** Implements both **Greedy Search** and **Beam Search** algorithms for high-quality, grammatically correct text generation.
* **Live Web App:** Includes a deployment script using **Gradio** for a drag-and-drop web interface.

## 🛠️ Tech Stack
* **Language:** Python
* **Deep Learning Framework:** PyTorch, Torchvision
* **Data Processing:** Pandas, PIL, NLTK
* **Deployment:** Gradio
* **Environment:** Kaggle Notebooks (Dual T4 GPUs)

## 📊 Dataset
This project uses the **Flickr30k** dataset. The dataset features over 30,000 images, each paired with 5 different descriptive captions. 
*Note: The images must be cached into a `.pkl` file using the feature extraction script before training the text model.*

## ⚙️ How to Run

1. **Clone the repository:**
   ```bash
   git clone https://github.com/Usman-N123/Neural-Storyteller-Image-Captioning.git

2. **Install Dependencies:**
    ```bash
    pip install torch torchvision pandas pillow tqdm nltk gradio

3. **Run the Jupyter Notebook:**
Open the AI_ASS01_XXF_YYYY.ipynb file in Jupyter or Kaggle.

- Part 1: Extracts and caches ResNet50 features.
- Part 2 & 3: Builds the Vocabulary and Seq2Seq Architecture.
- Part 4: Trains the model and evaluates BLEU scores.
-Deliverable 4: Launches the Gradio Web UI.
   
📝 Read More
Read the full breakdown of how I built this model, handled data bottlenecks, and optimized training on Medium: [Building a “Neural Storyteller”: Image Captioning from Scratch with PyTorch by Muhammad Usman](https://medium.com/@usmannaeem350/building-a-neural-storyteller-image-captioning-from-scratch-with-pytorch-0ba037edec32)]
