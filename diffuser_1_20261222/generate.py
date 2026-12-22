import argparse
from pipeline import MODELS, TURBO, Studio


def main():
    parser = argparse.ArgumentParser(description="G140A002 文字生成圖片")
    parser.add_argument("prompt", nargs="?")
    parser.add_argument("--list-models", action="store_true")
    parser.add_argument("--model", choices=MODELS, default=TURBO)
    parser.add_argument("--negative-prompt", default="")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--guidance-scale", type=float)
    parser.add_argument("--seed", type=int, default=-1)
    for side in ("width", "height"):
        parser.add_argument("--" + side, type=int, default=512)
    options = vars(parser.parse_args())
    if options.pop("list_models"):
        for name, (steps, cfg) in MODELS.items():
            print(f"{name}  steps={steps}  CFG={cfg}")
        return
    if not options["prompt"]:
        parser.error("請提供提示詞")
    try:
        path, summary = Studio().generate(**options)
    except Exception as error:
        parser.exit(1, f"生成失敗，{error}\n")
    print(summary, path, sep="\n")


if __name__ == "__main__":
    main()
