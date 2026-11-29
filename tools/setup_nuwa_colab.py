"""코랩 전용 Python 환경 설치. 서버에서는 SETUP.md의 기존 환경을 사용하세요."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def run(command):
    subprocess.run(list(map(str, command)), check=True)


def main(argv=None):
    os.environ["MPLBACKEND"] = "Agg"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", choices=("torch", "extras", "all", "check"), default="all")
    parser.add_argument("--env", default="/content/nuwa-env")
    args = parser.parse_args(argv)
    python = Path(args.env) / "bin/python"
    if args.part != "check" and not python.is_file():
        run([sys.executable, "-m", "pip", "install", "--timeout", "300", "--retries", "10", "uv"])
        run([sys.executable, "-m", "uv", "venv", "--python", "3.9", "--seed", args.env])
    if not python.is_file():
        raise FileNotFoundError("전용 Python이 없습니다. 설치 단계를 먼저 실행하세요.")

    def install(*packages):
        run([python, "-m", "pip", "install", "--timeout", "300", "--retries", "10", *packages])

    if args.part in ("torch", "all"):
        install("pip==24.0", "setuptools==65.5.1", "wheel==0.43.0",
                "numpy==1.23.5", "opencv-python==4.8.1.78")
        install("torch==1.11.0+cu113", "torchvision==0.12.0+cu113", "--extra-index-url",
                "https://download.pytorch.org/whl/cu113")
    if args.part in ("extras", "all"):
        install("mmcv-full==1.4.8", "--only-binary=mmcv-full", "--find-links",
                "https://download.openmmlab.com/mmcv/dist/cu113/torch1.11.0/index.html")
        install("scipy==1.10.1", "Pillow==11.3.0", "matplotlib==3.9.4", "timm==0.4.9",
                "einops==0.6.1", "xtcocotools==1.14.3", "json-tricks==3.17.3", "munkres==1.1.4",
                "addict==2.4.0", "PyYAML==6.0.3", "yapf==0.43.0")
        run([python, "-m", "pip", "check"])
    if args.part == "check":
        run([python, "-c", "import sys,torch,mmcv; "
             "print('Python:',sys.version);print('PyTorch:',torch.__version__);"
             "print('MMCV:',mmcv.__version__);print('CUDA:',torch.cuda.is_available());"
             "print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else '없음')"])


if __name__ == "__main__":
    main()
