"""
RWKV Architecture for Battery Management
=========================================

Model 2: Battery SOC/SOH/Thermal Prediction
Architecture: RWKV (Receptance Weighted Key Value)

RWKV combines the best of RNNs and Transformers:
- Linear complexity like RNNs (efficient for long sequences)
- Parallel training like Transformers
- No quadratic attention overhead

Reference: "RWKV: Reinventing RNNs for the Transformer Era" (2023)

Author: NOK KO
Date: 2026-01-28
Version: 1.0
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import math


class RWKVTimeMixing(nn.Module):
    """
    RWKV Time-Mixing Block
    
    Replaces attention mechanism with receptance-weighted key-value mixing
    Time complexity: O(N) vs O(N²) for standard attention
    """
    
    def __init__(self, dim: int, n_layer: int, layer_id: int):
        super().__init__()
        self.dim = dim
        self.layer_id = layer_id
        
        # Time-mixing weights (learnable interpolation)
        self.time_mix_k = nn.Parameter(torch.ones(1, 1, dim))
        self.time_mix_v = nn.Parameter(torch.ones(1, 1, dim))
        self.time_mix_r = nn.Parameter(torch.ones(1, 1, dim))
        
        # Projection layers
        self.key = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(dim, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        
        # Time decay and bonus (learnable)
        self.time_decay = nn.Parameter(torch.ones(dim))
        self.time_first = nn.Parameter(torch.ones(dim))
        
    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, dim)
            state: (batch, dim, 3) - previous state [num, den, prev_x]
            
        Returns:
            output: (batch, seq_len, dim)
            new_state: (batch, dim, 3)
        """
        B, T, C = x.shape
        
        if state is None:
            state = torch.zeros(B, C, 3, device=x.device, dtype=x.dtype)
        
        # Time-shift mixing with previous token
        xx = torch.cat([state[:, :, 2:3].transpose(1, 2), x[:, :-1, :]], dim=1)
        
        # Interpolate between current and previous
        xk = x * self.time_mix_k + xx * (1 - self.time_mix_k)
        xv = x * self.time_mix_v + xx * (1 - self.time_mix_v)
        xr = x * self.time_mix_r + xx * (1 - self.time_mix_r)
        
        # Compute key, value, receptance
        k = self.key(xk)
        v = self.value(xv)
        r = self.receptance(xr)
        
        # RWKV mechanism (WKV - Weighted Key-Value)
        # This is the core innovation: linear-time attention alternative
        sr = torch.sigmoid(r)
        
        # WKV computation (efficient recurrent form)
        out = torch.zeros_like(v)
        num = state[:, :, 0]  # numerator state
        den = state[:, :, 1]  # denominator state
        
        for t in range(T):
            kt = k[:, t, :]
            vt = v[:, t, :]
            
            # Time decay
            w = torch.exp(self.time_decay + (self.time_first if t == 0 else 0))
            
            # Update states
            num = num * w + torch.exp(kt) * vt
            den = den * w + torch.exp(kt)
            
            # Output
            out[:, t, :] = sr[:, t, :] * (num / (den + 1e-8))
        
        # Update state for next call
        new_state = torch.stack([num, den, x[:, -1, :]], dim=2)
        
        return self.output(out), new_state


class RWKVChannelMixing(nn.Module):
    """
    RWKV Channel-Mixing Block
    
    Replaces FFN with time-shifted channel mixing
    """
    
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.dim = dim
        
        # Time-mixing weight
        self.time_mix_k = nn.Parameter(torch.ones(1, 1, dim))
        self.time_mix_r = nn.Parameter(torch.ones(1, 1, dim))
        
        # Feed-forward layers
        self.key = nn.Linear(dim, hidden_dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.value = nn.Linear(hidden_dim, dim, bias=False)
        
    def forward(self, x: torch.Tensor, state: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, dim)
            state: (batch, dim) - previous x
            
        Returns:
            output: (batch, seq_len, dim)
            new_state: (batch, dim)
        """
        B, T, C = x.shape
        
        if state is None:
            state = torch.zeros(B, C, device=x.device, dtype=x.dtype)
        
        # Time-shift mixing
        xx = torch.cat([state.unsqueeze(1), x[:, :-1, :]], dim=1)
        
        xk = x * self.time_mix_k + xx * (1 - self.time_mix_k)
        xr = x * self.time_mix_r + xx * (1 - self.time_mix_r)
        
        k = self.key(xk)
        k = torch.relu(k) ** 2  # Squared ReLU
        kv = self.value(k)
        
        r = self.receptance(xr)
        out = torch.sigmoid(r) * kv
        
        new_state = x[:, -1, :]
        
        return out, new_state


class RWKVBlock(nn.Module):
    """Single RWKV Block = Time-Mixing + Channel-Mixing"""
    
    def __init__(self, dim: int, n_layer: int, layer_id: int, hidden_dim: int):
        super().__init__()
        
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        
        self.time_mixing = RWKVTimeMixing(dim, n_layer, layer_id)
        self.channel_mixing = RWKVChannelMixing(dim, hidden_dim)
        
    def forward(self, x: torch.Tensor, state: Optional[Tuple] = None) -> Tuple[torch.Tensor, Tuple]:
        """
        Args:
            x: (batch, seq_len, dim)
            state: (time_state, channel_state)
            
        Returns:
            output: (batch, seq_len, dim)
            new_state: (time_state, channel_state)
        """
        if state is None:
            time_state, channel_state = None, None
        else:
            time_state, channel_state = state
        
        # Time-mixing with residual
        tm_out, new_time_state = self.time_mixing(self.ln1(x), time_state)
        x = x + tm_out
        
        # Channel-mixing with residual
        cm_out, new_channel_state = self.channel_mixing(self.ln2(x), channel_state)
        x = x + cm_out
        
        return x, (new_time_state, new_channel_state)


class BatteryRWKV(nn.Module):
    """
    RWKV Model for Battery Management
    
    Architecture:
    - Input embedding (11 features → dim)
    - Stack of RWKV blocks
    - Multi-task output heads (5 targets)
    
    Features (11):
      0: soc_current_percent
      1: battery_temp_current_celsius
      2: current_ampere
      3: voltage_volt
      4: ambient_temp_celsius
      5: cycle_count
      6: soh_current_percent
      7: power_kw
      8: time_step_seconds
      9: drive_mode (categorical)
     10: weather_condition (categorical)
    
    Targets (5):
      0: soc_next_percent
      1: battery_temp_next_celsius
      2: soh_next_percent
      3: remaining_capacity_kwh
      4: voltage_next_volt
    """
    
    def __init__(
        self,
        input_dim: int = 11,
        hidden_dim: int = 256,
        num_layers: int = 6,
        ffn_dim: int = 1024,
        output_dim: int = 5,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.output_dim = output_dim
        
        # Input embedding
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        
        # RWKV blocks
        self.blocks = nn.ModuleList([
            RWKVBlock(hidden_dim, num_layers, i, ffn_dim)
            for i in range(num_layers)
        ])
        
        self.ln_out = nn.LayerNorm(hidden_dim)
        
        # Multi-task output heads
        self.head_soc = nn.Linear(hidden_dim, 1)  # SOC next
        self.head_temp = nn.Linear(hidden_dim, 1)  # Temperature next
        self.head_soh = nn.Linear(hidden_dim, 1)  # SOH next
        self.head_capacity = nn.Linear(hidden_dim, 1)  # Remaining capacity
        self.head_voltage = nn.Linear(hidden_dim, 1)  # Voltage next
        
        self._init_weights()
        
    def _init_weights(self):
        """Initialize weights following RWKV paper recommendations"""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor, states: Optional[list] = None) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_dim) or (batch, input_dim)
            states: List of states for each block (optional, for recurrent mode)
            
        Returns:
            predictions: (batch, output_dim) - [soc, temp, soh, capacity, voltage]
        """
        # Handle single sample (batch, input_dim) → (batch, 1, input_dim)
        if x.dim() == 2:
            x = x.unsqueeze(1)
            squeeze_output = True
        else:
            squeeze_output = False
        
        # Input embedding
        x = self.input_proj(x)  # (batch, seq_len, hidden_dim)
        
        # Pass through RWKV blocks
        if states is None:
            states = [None] * self.num_layers
        
        new_states = []
        for block, state in zip(self.blocks, states):
            x, new_state = block(x, state)
            new_states.append(new_state)
        
        # Layer norm
        x = self.ln_out(x)
        
        # Take last timestep for prediction
        if x.size(1) > 1:
            x = x[:, -1, :]  # (batch, hidden_dim)
        else:
            x = x.squeeze(1)  # (batch, hidden_dim)
        
        # Multi-task prediction
        soc = self.head_soc(x)  # (batch, 1)
        temp = self.head_temp(x)
        soh = self.head_soh(x)
        capacity = self.head_capacity(x)
        voltage = self.head_voltage(x)
        
        # Concatenate predictions
        predictions = torch.cat([soc, temp, soh, capacity, voltage], dim=1)  # (batch, 5)
        
        return predictions
    
    def get_num_params(self) -> int:
        """Count total trainable parameters"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def test_model():
    """Test model forward pass"""
    print("=" * 60)
    print("Testing BatteryRWKV Model")
    print("=" * 60)
    
    # Create model
    model = BatteryRWKV(
        input_dim=11,
        hidden_dim=256,
        num_layers=6,
        ffn_dim=1024,
        output_dim=5,
        dropout=0.1
    )
    
    print(f"\n✓ Model created")
    print(f"  Total parameters: {model.get_num_params():,}")
    
    # Test single sample
    x_single = torch.randn(1, 11)  # (batch=1, features=11)
    out_single = model(x_single)
    print(f"\n✓ Single sample test:")
    print(f"  Input shape: {x_single.shape}")
    print(f"  Output shape: {out_single.shape}")
    print(f"  Output: {out_single[0].tolist()}")
    
    # Test batch
    x_batch = torch.randn(32, 11)  # (batch=32, features=11)
    out_batch = model(x_batch)
    print(f"\n✓ Batch test:")
    print(f"  Input shape: {x_batch.shape}")
    print(f"  Output shape: {out_batch.shape}")
    
    # Test sequence
    x_seq = torch.randn(16, 10, 11)  # (batch=16, seq_len=10, features=11)
    out_seq = model(x_seq)
    print(f"\n✓ Sequence test:")
    print(f"  Input shape: {x_seq.shape}")
    print(f"  Output shape: {out_seq.shape}")
    
    print("\n" + "=" * 60)
    print("✅ All tests passed!")
    print("=" * 60)


if __name__ == "__main__":
    test_model()
