"""A synthetic two-camera scene. Run on CPU with no downloads."""
import torch

from scope import SCOPE


def example_frame():
    views, candidates = 2, 12
    points = torch.stack((torch.linspace(-0.3, 0.3, candidates),
                          torch.zeros(candidates), torch.linspace(1.2, 2.0, candidates)), dim=-1)
    pose = torch.eye(4)[:3].repeat(views, 1, 1)
    pose[1, 0, 3] = -0.2
    intrinsic = torch.tensor([[12., 0., 8.], [0., 12., 8.], [0., 0., 1.]])
    return dict(query_xyz_m=points, query_mask=torch.ones(candidates, dtype=torch.bool),
                K=intrinsic.repeat(views, 1, 1), RT=pose, image_hw=torch.full((views, 2), 16.),
                semantic=torch.randn(views, 1152, 4, 4), depth_m=torch.full((views, 16, 16), 2.),
                depth_valid=torch.ones(views, 16, 16, dtype=torch.bool), eye_xyz=torch.zeros(3),
                scene_scale_m=torch.tensor(2.), local_frame=torch.eye(3),
                direction_world=torch.tensor([0., 0., 1.]), head_uv=torch.full((views, 9, 2), .5),
                head_point_valid=torch.ones(views, 9, dtype=torch.bool),
                head_valid=torch.ones(views, dtype=torch.bool), head_metadata=torch.zeros(views, 10))


if __name__ == "__main__":
    torch.manual_seed(42)
    batch = {k: v[None] for k, v in example_frame().items()}
    with torch.inference_mode():
        prediction = SCOPE().eval()(batch)
    print("3D point in scene coordinates:", prediction["gaze_xyz_m"][0].tolist())
    print("Total candidate probability:", prediction["probabilities"].sum().item())
