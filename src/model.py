import torch
import torch.nn as nn
import torch.nn.functional as F

class DoubleConv3D(nn.Module):
    """A standard block: Conv3D -> BatchNorm -> ReLU -> Conv3D -> BatchNorm -> ReLU"""
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class HybridFetalNet(nn.Module):
    def __init__(self, in_channels=1, num_classes=8):
        super().__init__()
        
        # --- THE SHARED ENCODER ---
        self.enc1 = DoubleConv3D(in_channels, 32)
        self.pool1 = nn.MaxPool3d(2)
        self.enc2 = DoubleConv3D(32, 64)
        self.pool2 = nn.MaxPool3d(2)
        self.enc3 = DoubleConv3D(64, 128)
        self.pool3 = nn.MaxPool3d(2)
        
        # --- THE BOTTLENECK ---
        self.bottleneck = DoubleConv3D(128, 256)
        
        # --- HEAD 1: GESTATIONAL AGE (Regression) ---
        self.global_pool = nn.AdaptiveAvgPool3d(1) 
        self.ga_head = nn.Sequential(
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1)
        )
        
        # --- HEAD 2: SEGMENTATION (Decoder) ---
        self.upconv3 = nn.ConvTranspose3d(256, 128, kernel_size=2, stride=2)
        self.dec3 = DoubleConv3D(256, 128)
        self.upconv2 = nn.ConvTranspose3d(128, 64, kernel_size=2, stride=2)
        self.dec2 = DoubleConv3D(128, 64)
        self.upconv1 = nn.ConvTranspose3d(64, 32, kernel_size=2, stride=2)
        self.dec1 = DoubleConv3D(64, 32)
        
        self.out_conv = nn.Conv3d(32, num_classes, kernel_size=1)

    def forward(self, x):
        # 1. Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        
        # 2. Bottleneck
        b = self.bottleneck(self.pool3(e3))
        
        # 3. Head 1: GA Prediction
        ga_features = self.global_pool(b).view(b.size(0), -1) 
        ga_prediction = self.ga_head(ga_features)
        
        # 4. Head 2: Segmentation with Dynamic Resizing (The Glue)
        # --- LEVEL 3 ---
        d3 = self.upconv3(b)
        if d3.shape[2:] != e3.shape[2:]:
            d3 = F.interpolate(d3, size=e3.shape[2:], mode='trilinear', align_corners=False)
        d3 = torch.cat([d3, e3], dim=1) 
        d3 = self.dec3(d3)
        
        # --- LEVEL 2 ---
        d2 = self.upconv2(d3)
        if d2.shape[2:] != e2.shape[2:]:
            d2 = F.interpolate(d2, size=e2.shape[2:], mode='trilinear', align_corners=False)
        d2 = torch.cat([d2, e2], dim=1)
        d2 = self.dec2(d2)
        
        # --- LEVEL 1 ---
        d1 = self.upconv1(d2)
        if d1.shape[2:] != e1.shape[2:]:
            d1 = F.interpolate(d1, size=e1.shape[2:], mode='trilinear', align_corners=False)
        d1 = torch.cat([d1, e1], dim=1)
        d1 = self.dec1(d1)
        
        return self.out_conv(d1), ga_prediction

if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = HybridFetalNet(num_classes=8).to(device)
    
    # Dummy data
    dummy_mri = torch.randn(2, 1, 64, 64, 64).to(device)
    mask_out, ga_out = model(dummy_mri)
    
    print(f"Using device: {device}")
    print(f"Output Mask Shape: {mask_out.shape}") # [2, 8, 64, 64, 64]
    print(f"Output GA Shape: {ga_out.shape}")     # [2, 1]