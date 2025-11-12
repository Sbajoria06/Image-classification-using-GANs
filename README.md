# Hyper-Kvasir Image Generation using GAN

A **PyTorch-based Generative Adversarial Network (GAN)** trained on the **Hyper-Kvasir medical imaging dataset** to generate realistic synthetic endoscopic images for data augmentation and medical AI research.

---

## Overview
This project implements a **Deep Convolutional GAN (DCGAN)** capable of synthesizing high-quality gastrointestinal images.  
It uses the **Hyper-Kvasir** dataset to learn realistic texture and structural patterns from labeled endoscopic images.

---

## Architecture
- **Generator:** Upsampling convolutional network that converts random noise into images.  
- **Discriminator:** CNN classifier that distinguishes real vs. generated images.  
- **Loss Function:** Binary Cross-Entropy (BCE).  
- **Optimizers:** Adam (lr_g = 0.0001, lr_d = 0.00001).  
- **Image Size:** 288 × 352 px RGB.  

---

## Setup
```bash
# Clone this repository
git clone https://github.com/yourusername/hyperkvasir-gan.git
cd hyperkvasir-gan

# Install dependencies
pip install torch torchvision numpy pillow
```

---

## Training
```python
generator, discriminator = train_gan(
    data_root="path/to/hyper-kvasir/labeled-images",
    num_epochs=1000,
    batch_size=16,
    latent_dim=100
)
```

---

## Generate Images
```python
generate_fake_images(generator, latent_dim=100, num_images=10, output_dir="generated_images")
```

---

## Results
- Generates visually realistic endoscopic images.  
- Useful for **data augmentation**, **GAN experimentation**, and **medical imaging research**.  

---

## Dataset Reference
**Hyper-Kvasir Dataset** — [Simula Research Laboratory](https://datasets.simula.no/hyper-kvasir/)
