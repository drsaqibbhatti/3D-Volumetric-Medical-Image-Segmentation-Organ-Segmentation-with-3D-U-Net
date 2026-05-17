import argparse
from med3d.mesh.mesh_utils import mesh_and_measure_from_mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask", required=True)
    parser.add_argument("--mesh-output", required=True)
    parser.add_argument("--json-output", required=True)
    parser.add_argument("--level", type=float, default=0.5)
    args = parser.parse_args()
    measurements = mesh_and_measure_from_mask(args.mask, args.mesh_output, args.json_output, args.level)
    print(measurements)


if __name__ == "__main__":
    main()
