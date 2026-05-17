import argparse
from pathlib import Path
from med3d.utils.config import load_config, ensure_dir
from med3d.inference.predictor import predict_image
from med3d.mesh.mesh_utils import mesh_and_measure_from_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = ensure_dir(args.output_dir)
    pred_path = out_dir / "prediction_mask.nii.gz"
    mesh_path = out_dir / "surface_mesh.obj"
    json_path = out_dir / "measurements.json"

    predict_image(cfg, args.checkpoint, args.image, pred_path)
    measurements = mesh_and_measure_from_mask(pred_path, mesh_path, json_path, cfg.get("mesh", {}).get("level", 0.5))
    print("Prediction:", pred_path)
    print("Mesh:", mesh_path)
    print("Measurements:", json_path)
    print(measurements)


if __name__ == "__main__":
    main()
