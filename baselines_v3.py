import torch
from torch import nn
from Net_v3_Attention import ScalarTokenAttention


class ConcatMLP(nn.Module):
    """Direct feature concatenation MLP baseline with the same FC backbone."""

    def __init__(self, input_dim: int = 20, output_dim: int = 1,
                 z1_dim: int = 3, z2_dim: int = 2, n1: int = 24, n2: int = 6):
        super().__init__()
        total_in = input_dim + z1_dim + z2_dim
        self.net = nn.Sequential(
            nn.Linear(total_in, n1),
            nn.ReLU(),
            nn.Linear(n1, n2),
            nn.ReLU(),
            nn.Linear(n2, output_dim),
        )

    def forward(self, x: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor):
        feats = torch.cat([x, z1, z2], dim=-1)
        return self.net(feats)


class NoThermalAttnNet(nn.Module):
    """Ablation model: removes thermal-field cross-attention, keeps uncertainty branch."""

    def __init__(self, input_dim: int = 20, output_dim: int = 1,
                 z1_dim: int = 3, z2_dim: int = 2, n1: int = 24, n2: int = 6):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, n1)
        self.fc2 = nn.Linear(n1, n2)
        self.fc3 = nn.Linear(n2, output_dim)
        self.relu = nn.ReLU()
        self.uncertainty1 = ScalarTokenAttention(n1, z2_dim)
        self.uncertainty2 = ScalarTokenAttention(n2, z2_dim)

    def forward(self, x: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor):
        # z1 is intentionally ignored in this ablation
        h1 = self.relu(self.fc1(x))
        h1 = h1 + self.uncertainty1(h1, z2)
        h2 = self.relu(self.fc2(h1))
        h2 = h2 + self.uncertainty2(h2, z2)
        return self.fc3(h2)


class Load1DCNN(nn.Module):
    """Representative 1D-CNN sequence-to-sequence baseline for load identification."""

    def __init__(self, input_dim: int = 20, output_dim: int = 1,
                 z1_dim: int = 3, z2_dim: int = 2,
                 hidden_channels: int = 32, kernel_size: int = 5,
                 train_seq_len: int = 400):
        super().__init__()
        total_in = input_dim + z1_dim + z2_dim
        pad = kernel_size // 2
        self.train_seq_len = train_seq_len
        self.conv = nn.Sequential(
            nn.Conv1d(total_in, hidden_channels,
                      kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.Conv1d(hidden_channels, hidden_channels // 2,
                      kernel_size=kernel_size, padding=pad),
            nn.ReLU(),
            nn.Conv1d(hidden_channels // 2, output_dim, kernel_size=1),
        )

    def forward(self, x: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor):
        feats = torch.cat([x, z1, z2], dim=-1)  # (N, C)
        n_samples, c_dim = feats.shape
        if n_samples > self.train_seq_len and n_samples % self.train_seq_len == 0:
            batch_size = n_samples // self.train_seq_len
            seq = feats.view(batch_size, self.train_seq_len, c_dim)
        else:
            seq = feats.unsqueeze(0)  # (1, N, C)
        out = self.conv(seq.transpose(1, 2)).transpose(1, 2)
        return out.reshape(n_samples, -1)


class LoadBiLSTM(nn.Module):
    """Representative BiLSTM sequence-to-sequence baseline for load identification."""

    def __init__(self, input_dim: int = 20, output_dim: int = 1,
                 z1_dim: int = 3, z2_dim: int = 2,
                 hidden_size: int = 16, num_layers: int = 2,
                 train_seq_len: int = 400):
        super().__init__()
        total_in = input_dim + z1_dim + z2_dim
        self.train_seq_len = train_seq_len
        self.lstm = nn.LSTM(
            input_size=total_in,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
        )
        self.head = nn.Linear(hidden_size * 2, output_dim)

    def forward(self, x: torch.Tensor, z1: torch.Tensor, z2: torch.Tensor):
        feats = torch.cat([x, z1, z2], dim=-1)
        n_samples, c_dim = feats.shape
        if n_samples > self.train_seq_len and n_samples % self.train_seq_len == 0:
            batch_size = n_samples // self.train_seq_len
            seq = feats.view(batch_size, self.train_seq_len, c_dim)
        else:
            seq = feats.unsqueeze(0)
        h, _ = self.lstm(seq)
        out = self.head(h)
        return out.reshape(n_samples, -1)


def build_model(model_name: str, **kwargs) -> nn.Module:
    from Net_v3_Attention import BPPointNet
    registry = {
        "mhca": BPPointNet,
        "concat_mlp": ConcatMLP,
        "no_thermal_attn": NoThermalAttnNet,
        "cnn1d": Load1DCNN,
        "bilstm": LoadBiLSTM,
    }
    if model_name not in registry:
        raise ValueError(
            f"Unknown model_name: {model_name}. Choose from {list(registry)}")
    return registry[model_name](**kwargs)
