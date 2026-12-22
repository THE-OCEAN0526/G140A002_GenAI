"""G140A002 共用推論流程，課程來源見 README。"""
import gc
import secrets
import threading
from pathlib import Path
from time import perf_counter
from uuid import uuid4

TURBO = "stabilityai/sd-turbo"
MODELS = {
    TURBO: (2, 0.0),
    "segmind/tiny-sd": (15, 7.5),
    "stable-diffusion-v1-5/stable-diffusion-v1-5": (25, 7.5),
}
OUTPUT = Path(__file__).resolve().parent / "outputs"


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def load(model, target):
    import torch
    from diffusers import AutoPipelineForText2Image

    options = {"torch_dtype": torch.float32}
    if target == "cuda":
        options["torch_dtype"] = torch.float16
        if model == TURBO:
            options["variant"] = "fp16"
    return AutoPipelineForText2Image.from_pretrained(model, **options).to(target)


class Studio:
    def __init__(self, output=OUTPUT):
        self.output = Path(output)
        self.lock = threading.Lock()
        self.active = None
        self.pipe = None

    def generate(self, prompt, model=TURBO, negative_prompt="", steps=None,
                 guidance_scale=None, width=512, height=512, seed=-1):
        if not prompt.strip() or model not in MODELS:
            raise ValueError("請輸入提示詞並選擇支援的模型")
        defaults = MODELS[model]
        steps = defaults[0] if steps is None else steps
        cfg = defaults[1] if guidance_scale is None else guidance_scale
        if not (1 <= steps <= 50 and 0 <= cfg <= 15):
            raise ValueError("步數須為 1–50，CFG 須為 0–15")
        if any(n % 8 or not 256 <= n <= 1024 for n in (width, height)):
            raise ValueError("寬高須為 256–1024 之間的 8 倍數")
        if not -1 <= seed < 2**32:
            raise ValueError("Seed 須為 -1 或 0–4294967295")
        if seed == -1:
            seed = secrets.randbits(32)

        import torch
        target = device()
        with self.lock:
            if self.active != (model, target):
                self.active = self.pipe = None
                gc.collect()
                if target == "cuda":
                    torch.cuda.empty_cache()
                self.pipe = load(model, target)
                self.active = (model, target)
            generator = torch.Generator(device=target).manual_seed(seed)
            start = perf_counter()
            result = self.pipe(
                prompt=prompt.strip(), width=width, height=height,
                negative_prompt=negative_prompt.strip() if cfg > 1 else None,
                num_inference_steps=steps, guidance_scale=cfg, generator=generator,
            )
            seconds = perf_counter() - start
        self.output.mkdir(parents=True, exist_ok=True)
        path = self.output / f"{model.split('/')[-1]}_seed{seed}_{uuid4().hex[:12]}.png"
        result.images[0].save(path)
        return path, (f"{model} | {target} | {width}×{height} | steps={steps} | "
                      f"CFG={cfg} | seed={seed} | 推論 {seconds:.3f} 秒")
