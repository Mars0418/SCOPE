from dataclasses import asdict, dataclass

@dataclass(frozen=True)
class ModelConfig:
    semantic_dim: int = 1152
    appearance_dim: int = 64
    dimension: int = 128
    heads: int = 4
    rounds: int = 2
    max_views: int = 6
    inout_gate_sharpness: float = 10.
    depth_margin_fraction: float = .03
    # Unknown depth does NOT provide appearance. It is recorded separately.
    unknown_depth_appearance: bool = False

    def __post_init__(self):
        if self.dimension % self.heads or min(self.rounds, self.max_views, self.appearance_dim) < 1:
            raise ValueError("Invalid dimensions/rounds/view count")
        if self.inout_gate_sharpness <= 0:
            raise ValueError("Nonpositive in/out gate sharpness")
        if self.depth_margin_fraction < 0:
            raise ValueError("Negative occlusion tolerance")

    def to_dict(self):
        return asdict(self)

@dataclass(frozen=True)
class LossConfig:
    inout_weight: float = 1.
    kl_weight: float = 10.
    final_point_angle_weight: float = 10.
    refined_direction_weight: float = 10.
    # Initial encoder has a separate direction-pretraining phase.
    initial_direction_weight: float = 0.
    target_sigma_fraction: float = .05

    def __post_init__(self):
        if self.target_sigma_fraction <= 0:
            raise ValueError("Nonpositive target sigma")
        if min(self.inout_weight, self.kl_weight, self.final_point_angle_weight,
               self.refined_direction_weight, self.initial_direction_weight) < 0:
            raise ValueError("Negative loss weight")
