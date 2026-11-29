"""데이터·가중치·GPU 없이 실행하는 작은 Taylor 수치 검사."""

from .taylor import collect_pose_taylor_scores

def validate_pose_taylor():
    import copy

    import numpy as np
    import torch
    from torch import nn

    from nuwa.model.vit import forward_heatmaps, heatmap_task_loss

    torch.manual_seed(7)
    torch.set_num_threads(1)

    class TinyBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.fc1 = nn.Linear(3, 8)
            self.mlp.act = nn.GELU()
            self.mlp.fc2 = nn.Linear(8, 3)

        def forward(self, x):
            h = self.mlp.act(self.mlp.fc1(x))
            return x + self.mlp.fc2(h)

    class TinyBackbone(nn.Module):
        def __init__(self):
            super().__init__()
            self.blocks = nn.ModuleList([
                TinyBlock(),
                TinyBlock(),
            ])

        def forward(self, images):
            x = images.flatten(2).transpose(1, 2)

            for block in self.blocks:
                x = block(x)

            return x.transpose(1, 2).reshape(images.shape)

    class TinyHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.output = nn.Conv2d(3, 2, 1)

        def forward(self, features):
            return self.output(features)

        def get_loss(self, heatmaps, targets, weights):
            weights = weights.reshape(-1, 2, 1, 1)
            error = (heatmaps - targets) * weights
            return {"loss_pose": 0.5 * error.square().mean()}

    class TinyPose(nn.Module):
        with_neck = False

        def __init__(self):
            super().__init__()
            self.backbone = TinyBackbone()
            self.keypoint_head = TinyHead()

    model = TinyPose().double().eval()

    images = torch.randn(1, 3, 2, 2, dtype=torch.float64)
    weights = torch.tensor(
        [[[1.0], [0.3]]], dtype=torch.float64
    )

    with torch.no_grad():
        prediction = forward_heatmaps(model, images).clone()

    positive = {
        "img": images,
        "target": prediction + 0.2,
        "target_weight": weights,
    }
    negative = {
        "img": images,
        "target": prediction - 0.2,
        "target_weight": weights,
    }

    state_before = copy.deepcopy(model.state_dict())
    flags_before = [p.requires_grad for p in model.parameters()]
    modes_before = [module.training for module in model.modules()]

    # 독립적인 중앙차분 수치미분
    epsilon = 1e-5
    numerical_scores = []

    for block in model.backbone.blocks:
        channel_gradients = []

        for channel in range(block.mlp.fc1.out_features):
            losses = []

            for sign in (-1, 1):
                def perturb(module, inputs, output):
                    gate = torch.ones(
                        output.shape[-1], dtype=output.dtype
                    )
                    gate[channel] += sign * epsilon
                    return output * gate.view(1, 1, -1)

                handle = block.mlp.act.register_forward_hook(perturb)

                try:
                    with torch.no_grad():
                        output = forward_heatmaps(model, images)
                        loss = heatmap_task_loss(
                            model,
                            output,
                            positive["target"],
                            weights,
                        )
                        losses.append(loss.item())
                finally:
                    handle.remove()

            derivative = (losses[1] - losses[0]) / (2 * epsilon)
            channel_gradients.append(abs(derivative))

        numerical_scores.append(np.array(channel_gradients))

    # 두 crop의 gradient 부호는 반대.
    # 절댓값을 crop별로 취했다면 점수가 상쇄되지 않아야 함.
    with torch.no_grad():
        scores, metadata = collect_pose_taylor_scores(
            model,
            [positive, negative],
            expected_count=2,
        )

    for observed, expected in zip(scores, numerical_scores):
        np.testing.assert_allclose(
            observed,
            expected,
            rtol=2e-4,
            atol=1e-7,
        )

    if not any(np.any(score > 1e-7) for score in scores):
        raise AssertionError("crop 간 gradient 부호가 상쇄됐어.")

    # 가중치·gradient 설정·모드·출력이 유지됐는지 검사
    for name, value in model.state_dict().items():
        if not torch.equal(value, state_before[name]):
            raise AssertionError(f"모델 상태가 바뀌었어: {name}")

    assert flags_before == [
        p.requires_grad for p in model.parameters()
    ]
    assert modes_before == [
        module.training for module in model.modules()
    ]
    assert all(p.grad is None for p in model.parameters())
    assert all(
        not block.mlp.act._forward_hooks
        for block in model.backbone.blocks
    )

    with torch.no_grad():
        restored_prediction = forward_heatmaps(model, images)

    if not torch.equal(prediction, restored_prediction):
        raise AssertionError("게이트 제거 후 모델 출력이 달라졌어.")

    assert metadata["gate_updates"] == 0

    print(
        "CPU 검사 통과: 수치미분 일치 / 부호 상쇄 방지 / "
        "가중치·출력·모드 유지 / 게이트 제거"
    )


if __name__ == "__main__":
    validate_pose_taylor()
