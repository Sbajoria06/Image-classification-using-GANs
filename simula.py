import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import os
import numpy as np

# Set the data root to the Simula dataset location
data_root = "C:/Users/hp/Downloads/hyper-kvasir-labeled-images/labeled-images"  # Update the path accordingly

# Check if CUDA (GPU) is available and set the device to either GPU or CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Custom Dataset class for Simula dataset
class SimulaDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.root_dir = root_dir
        self.transform = transform
        # Assuming the Simula dataset consists of image files (could be jpg, png, etc.)
        self.image_files = [f for f in os.listdir(root_dir) if f.endswith('.jpg') or f.endswith('.png')]

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.root_dir, self.image_files[idx])
        image = Image.open(img_path)

        if self.transform:
            image = self.transform(image)

        return image


# Define the Generator model
class Generator(nn.Module):
    def __init__(self, latent_dim, channels=3):
        super(Generator, self).__init__()

        self.init_height = 18  # 288/16
        self.init_width = 22   # 352/16

        self.l1 = nn.Sequential(
            nn.Linear(latent_dim, 64 * self.init_height * self.init_width)
        )

        self.conv_blocks = nn.Sequential(
            nn.BatchNorm2d(64),
            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 64, 3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Upsample(scale_factor=2),
            nn.Conv2d(64, 32, 3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Upsample(scale_factor=2),
            nn.Conv2d(32, 16, 3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.LeakyReLU(0.2, inplace=True),

            nn.Upsample(scale_factor=2),
            nn.Conv2d(16, channels, 3, stride=1, padding=1),
            nn.Tanh()
        )

    def forward(self, z):
        out = self.l1(z)
        out = out.view(out.shape[0], 64, self.init_height, self.init_width)
        img = self.conv_blocks(out)
        return img


# Define the Discriminator model
class Discriminator(nn.Module):
    def __init__(self, channels=3):
        super(Discriminator, self).__init__()

        def discriminator_block(in_filters, out_filters, bn=True):
            block = [
                nn.Conv2d(in_filters, out_filters, 3, stride=2, padding=1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Dropout2d(0.25)
            ]
            if bn:
                block.append(nn.BatchNorm2d(out_filters))
            return block

        self.model = nn.Sequential(
            *discriminator_block(channels, 16, bn=False),
            *discriminator_block(16, 32),
            *discriminator_block(32, 64),
            *discriminator_block(64, 64)
        )

        ds_height, ds_width = 18, 22
        self.adv_layer = nn.Sequential(
            nn.Linear(64 * ds_height * ds_width, 1),
            nn.Sigmoid()
        )

    def forward(self, img):
        out = self.model(img)
        out = out.view(out.shape[0], -1)
        validity = self.adv_layer(out)
        return validity


# Training the GAN
def train_gan(data_root, num_epochs=1000, batch_size=16, latent_dim=100, 
              lr_g=0.0001, lr_d=0.00001, beta1=0.5):
    
    transform = transforms.Compose([
        transforms.Resize((288, 352)),  # Resize images to match the expected input size
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])  # Normalize images to [-1, 1]
    ])
    
    # Use the Simula dataset class to load the data
    dataset = SimulaDataset(data_root, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0)
    
    # Move models to the selected device (CUDA or CPU)
    generator = Generator(latent_dim).to(device)
    discriminator = Discriminator().to(device)
    
    optimizer_G = optim.Adam(generator.parameters(), lr=lr_g, betas=(beta1, 0.999))
    optimizer_D = optim.Adam(discriminator.parameters(), lr=lr_d, betas=(beta1, 0.999))
    criterion = nn.BCELoss()
    
    print("Starting training...")
    for epoch in range(num_epochs):
        for i, real_imgs in enumerate(dataloader):
            batch_size = real_imgs.size(0)
            
            # Move data to selected device
            real_imgs = real_imgs.to(device)
            valid = torch.ones(batch_size, 1).to(device) * 0.9
            fake = torch.zeros(batch_size, 1).to(device) * 0.1
            
            # Train Generator
            optimizer_G.zero_grad()
            z = torch.randn(batch_size, latent_dim).to(device)
            gen_imgs = generator(z)
            g_loss = criterion(discriminator(gen_imgs), valid)
            g_loss.backward()
            optimizer_G.step()
            
            # Train Discriminator
            optimizer_D.zero_grad()
            real_loss = criterion(discriminator(real_imgs), valid)
            fake_loss = criterion(discriminator(gen_imgs.detach()), fake)
            d_loss = (real_loss + fake_loss) / 2
            d_loss.backward()
            optimizer_D.step()
        
        # Print loss every 5 epochs
        if epoch % 5 == 0:
            print(f"[Epoch {epoch}/{num_epochs}] [D loss: {d_loss.item():.6f}] [G loss: {g_loss.item():.6f}]")
            
    return generator, discriminator


# Generate fake images from the trained Generator
def generate_fake_images(generator, latent_dim, num_images, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    generator.eval()
    
    batch_size = 4
    num_batches = (num_images + batch_size - 1) // batch_size
    
    with torch.no_grad():
        for batch in range(num_batches):
            current_batch_size = min(batch_size, num_images - batch * batch_size)
            z = torch.randn(current_batch_size, latent_dim).to(device)
            fake_imgs = generator(z)
            fake_imgs = (fake_imgs + 1) / 2
            
            # Move to CPU for saving
            fake_imgs = fake_imgs.cpu()
            
            for i in range(current_batch_size):
                img_num = batch * batch_size + i
                torchvision.utils.save_image(fake_imgs[i], f"{output_dir}/fake_image_{img_num}.bmp")


# Verify CUDA (GPU) availability
print(f"CUDA available: {torch.cuda.is_available()}")
print(f"Using device: {device}")

# Set your parameters
latent_dim = 100

# Train the GAN
generator, discriminator = train_gan(
    data_root,
    num_epochs=1000,
    batch_size=16,
    latent_dim=100,
    lr_g=0.0001,
    lr_d=0.00001
)
