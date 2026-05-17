import argparse
from med3d.utils.config import load_config
from med3d.inference.predictor import predict_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    predict_image(cfg, args.checkpoint, args.image, args.output)
    print(f"Saved prediction to {args.output}")


if __name__ == "__main__":
    main()
