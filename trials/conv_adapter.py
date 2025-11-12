"""
ConvAdapter implementation based on the paper:
"ImLPR: Image-based LiDAR Place Recognition using Vision Foundation Models"

The ConvAdapter module allows adapting pre-trained vision models to work with 
LiDAR data represented as images while preserving the spatial structure.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvAdapter(nn.Module):
    """
    ConvAdapter module for adapting vision foundation models to LiDAR data.
    
    This module implements a lightweight adapter that can be inserted into 
    pre-trained vision models to enable processing of LiDAR point cloud data
    represented as range/depth images.
    
    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels 
        kernel_size (int): Size of the convolutional kernel (default: 3)
        stride (int): Stride of the convolution (default: 1)
        padding (int): Padding for the convolution (default: 1)
        reduction_ratio (int): Channel reduction ratio for bottleneck (default: 4)
        dropout_rate (float): Dropout rate for regularization (default: 0.1)
        use_residual (bool): Whether to use residual connection (default: True)
        use_batch_norm (bool): Whether to use batch normalization (default: True)
    """
    
    def __init__(self, 
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 stride=1,
                 padding=1,
                 reduction_ratio=4,
                 dropout_rate=0.1,
                 use_residual=True,
                 use_batch_norm=True):
        super(ConvAdapter, self).__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.use_residual = use_residual and (in_channels == out_channels) and (stride == 1)
        self.use_batch_norm = use_batch_norm
        
        # Calculate intermediate channels for bottleneck design
        intermediate_channels = max(in_channels // reduction_ratio, 8)
        
        # First convolution: channel reduction
        self.conv1 = nn.Conv2d(
            in_channels, 
            intermediate_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=not use_batch_norm
        )
        
        # Batch normalization for first conv
        if use_batch_norm:
            self.bn1 = nn.BatchNorm2d(intermediate_channels)
        
        # Depthwise separable convolution for spatial adaptation
        self.depthwise_conv = nn.Conv2d(
            intermediate_channels,
            intermediate_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=intermediate_channels,
            bias=not use_batch_norm
        )
        
        # Pointwise convolution after depthwise
        self.pointwise_conv = nn.Conv2d(
            intermediate_channels,
            intermediate_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=not use_batch_norm
        )
        
        # Batch normalization for depthwise-pointwise block
        if use_batch_norm:
            self.bn2 = nn.BatchNorm2d(intermediate_channels)
        
        # Final convolution: channel expansion
        self.conv3 = nn.Conv2d(
            intermediate_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=not use_batch_norm
        )
        
        # Final batch normalization
        if use_batch_norm:
            self.bn3 = nn.BatchNorm2d(out_channels)
        
        # Dropout for regularization
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        
        # Activation function
        self.activation = nn.ReLU(inplace=True)
        
        # Projection layer for residual connection if needed
        if self.use_residual and in_channels != out_channels:
            self.residual_proj = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                padding=0,
                bias=not use_batch_norm
            )
            if use_batch_norm:
                self.residual_bn = nn.BatchNorm2d(out_channels)
        else:
            self.residual_proj = None
        
        # Initialize weights
        self._initialize_weights()
    
    def _initialize_weights(self):
        """Initialize model weights using proper initialization schemes."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        """
        Forward pass of the ConvAdapter.
        
        Args:
            x (torch.Tensor): Input tensor of shape (B, C, H, W)
            
        Returns:
            torch.Tensor: Adapted features of shape (B, out_channels, H', W')
        """
        # Store input for potential residual connection
        residual = x
        
        # First convolution (channel reduction)
        out = self.conv1(x)
        if self.use_batch_norm:
            out = self.bn1(out)
        out = self.activation(out)
        
        # Depthwise separable convolution block
        out = self.depthwise_conv(out)
        out = self.pointwise_conv(out)
        if self.use_batch_norm:
            out = self.bn2(out)
        out = self.activation(out)
        
        # Apply dropout
        out = self.dropout(out)
        
        # Final convolution (channel expansion)
        out = self.conv3(out)
        if self.use_batch_norm:
            out = self.bn3(out)
        
        # Residual connection
        if self.use_residual:
            if self.residual_proj is not None:
                residual = self.residual_proj(residual)
                if self.use_batch_norm:
                    residual = self.residual_bn(residual)
            out = out + residual
        
        # Final activation
        out = self.activation(out)
        
        return out
    
    def get_output_shape(self, input_shape):
        """
        Calculate output shape given input shape.
        
        Args:
            input_shape (tuple): Input shape (C, H, W)
            
        Returns:
            tuple: Output shape (out_channels, H', W')
        """
        _, H, W = input_shape
        
        # Calculate spatial dimensions after convolution
        H_out = (H + 2 * self.depthwise_conv.padding[0] - self.depthwise_conv.kernel_size[0]) // self.depthwise_conv.stride[0] + 1
        W_out = (W + 2 * self.depthwise_conv.padding[1] - self.depthwise_conv.kernel_size[1]) // self.depthwise_conv.stride[1] + 1
        
        return (self.out_channels, H_out, W_out)


class MultiScaleConvAdapter(nn.Module):
    """
    Multi-scale ConvAdapter that processes features at different scales.
    
    This module applies ConvAdapter at multiple scales and fuses the results,
    which can be beneficial for capturing both fine-grained and coarse features
    from LiDAR data.
    
    Args:
        in_channels (int): Number of input channels
        out_channels (int): Number of output channels
        scales (list): List of kernel sizes for different scales (default: [3, 5, 7])
        reduction_ratio (int): Channel reduction ratio (default: 4)
        dropout_rate (float): Dropout rate (default: 0.1)
        fusion_method (str): Method to fuse multi-scale features ('concat', 'add', 'attention')
    """
    
    def __init__(self,
                 in_channels,
                 out_channels,
                 scales=[3, 5, 7],
                 reduction_ratio=4,
                 dropout_rate=0.1,
                 fusion_method='concat'):
        super(MultiScaleConvAdapter, self).__init__()
        
        self.scales = scales
        self.fusion_method = fusion_method
        
        # Calculate output channels per scale
        if fusion_method == 'concat':
            channels_per_scale = out_channels // len(scales)
            remaining_channels = out_channels % len(scales)
        else:
            channels_per_scale = out_channels
            remaining_channels = 0
        
        # Create ConvAdapter for each scale
        self.adapters = nn.ModuleList()
        for i, kernel_size in enumerate(scales):
            scale_out_channels = channels_per_scale + (1 if i < remaining_channels else 0)
            if fusion_method != 'concat':
                scale_out_channels = out_channels
                
            adapter = ConvAdapter(
                in_channels=in_channels,
                out_channels=scale_out_channels,
                kernel_size=kernel_size,
                padding=kernel_size//2,
                reduction_ratio=reduction_ratio,
                dropout_rate=dropout_rate
            )
            self.adapters.append(adapter)
        
        # Attention mechanism for fusion if needed
        if fusion_method == 'attention':
            self.attention_weights = nn.Parameter(torch.ones(len(scales)))
            self.softmax = nn.Softmax(dim=0)
    
    def forward(self, x):
        """Forward pass of MultiScaleConvAdapter."""
        # Process input through each scale
        scale_outputs = []
        for adapter in self.adapters:
            scale_out = adapter(x)
            scale_outputs.append(scale_out)
        
        # Fuse multi-scale features
        if self.fusion_method == 'concat':
            output = torch.cat(scale_outputs, dim=1)
        elif self.fusion_method == 'add':
            output = torch.stack(scale_outputs, dim=0).sum(dim=0)
        elif self.fusion_method == 'attention':
            weights = self.softmax(self.attention_weights)
            weighted_outputs = [w * out for w, out in zip(weights, scale_outputs)]
            output = torch.stack(weighted_outputs, dim=0).sum(dim=0)
        else:
            raise ValueError(f"Unknown fusion method: {self.fusion_method}")
        
        return output


# Example usage and testing functions
if __name__ == "__main__":
    # Test basic ConvAdapter
    print("Testing ConvAdapter...")
    adapter = ConvAdapter(in_channels=64, out_channels=128, kernel_size=3)
    
    # Create dummy input
    x = torch.randn(2, 64, 32, 32)  # (batch, channels, height, width)
    
    print(f"Input shape: {x.shape}")
    
    # Forward pass
    with torch.no_grad():
        output = adapter(x)
    
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: {adapter.get_output_shape((64, 32, 32))}")
    
    # Test MultiScaleConvAdapter
    print("\nTesting MultiScaleConvAdapter...")
    multi_adapter = MultiScaleConvAdapter(
        in_channels=64, 
        out_channels=128, 
        scales=[3, 5, 7],
        fusion_method='concat'
    )
    
    with torch.no_grad():
        multi_output = multi_adapter(x)
    
    print(f"Multi-scale output shape: {multi_output.shape}")
    
    # Count parameters
    total_params = sum(p.numel() for p in adapter.parameters())
    multi_params = sum(p.numel() for p in multi_adapter.parameters())
    
    print(f"\nConvAdapter parameters: {total_params:,}")
    print(f"MultiScaleConvAdapter parameters: {multi_params:,}")
