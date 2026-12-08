"""학습 입력 사전검사. 실습별 검증은 train.py의 preflight에서 수행한다."""
import argparse
from pathlib import Path

from train import preflight


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", type=Path, required=True)
    args = parser.parse_args()
    preflight(args.assets)


if __name__ == "__main__":
    main()
