"""Exercise actual CUDA kernels, including torchvision NMS used by YOLO."""
import json
import platform
from pathlib import Path

import torch
import torchvision
from torchvision.ops import nms


def main():
    if not torch.cuda.is_available():
        raise RuntimeError(f"CUDA unavailable in {torch.__version__}; run with src/m1_yolo/.venv/Scripts/python.exe")
    torch.manual_seed(16)
    torch.backends.cuda.matmul.allow_tf32 = False
    left, right = torch.randn(256, 256), torch.randn(256, 256)
    result = left.cuda() @ right.cuda()
    torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), left @ right, rtol=1e-4, atol=1e-3)
    convolution = torch.nn.Conv2d(3, 8, 3).cuda()
    prediction = convolution(torch.randn(1, 3, 64, 64, device="cuda"))
    assert prediction.is_cuda and tuple(prediction.shape) == (1, 8, 62, 62)
    boxes = torch.tensor([[0, 0, 10, 10], [1, 1, 11, 11], [30, 30, 40, 40]], dtype=torch.float32, device="cuda")
    scores = torch.tensor([.9, .8, .7], device="cuda")
    kept = nms(boxes, scores, .5)
    torch.cuda.synchronize()
    assert kept.is_cuda and kept.tolist() == [0, 2]
    properties = torch.cuda.get_device_properties(0)
    report = {
        "python": platform.python_version(), "torch": torch.__version__,
        "torchvision": torchvision.__version__, "cuda_available": True,
        "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
        "gpu": properties.name, "compute_capability": list(torch.cuda.get_device_capability(0)),
        "vram_gib": round(properties.total_memory / 1024**3, 2),
        "matmul_matches_cpu": True, "convolution_cuda": True,
        "torchvision_nms_cuda": True,
    }
    output = Path(__file__).resolve().parents[2] / "outputs/m1_yolo/gpu_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
