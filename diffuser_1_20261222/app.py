import argparse
from pipeline import MODELS, TURBO, Studio, device


def build_ui():
    import gradio as gr
    studio = Studio()

    def draw(prompt, model, negative, steps, cfg, width, height, seed):
        try:
            path, info = studio.generate(prompt, model, negative, int(steps), cfg,
                                         int(width), int(height), int(seed))
            return str(path), f"{info}\noutputs/{path.name}"
        except Exception as error:
            raise gr.Error(str(error)) from error

    with gr.Blocks(title="G140A002 文生圖") as demo:
        gr.Markdown(f"# 光影練習簿 · 文生圖\n裝置 {device()} ｜ 首次使用會下載模型")
        with gr.Row():
            with gr.Column():
                model = gr.Dropdown(list(MODELS), value=TURBO, label="模型")
                prompt = gr.Textbox(label="畫面描述", lines=3)
                negative = gr.Textbox(label="負向提示詞（CFG 大於 1 時有效）")
                steps = gr.Slider(1, 50, value=2, step=1, label="步數")
                cfg = gr.Slider(0, 15, value=0, step=0.5, label="導引強度 CFG")
                with gr.Row():
                    width = gr.Slider(256, 1024, value=512, step=64, label="寬")
                    height = gr.Slider(256, 1024, value=512, step=64, label="高")
                seed = gr.Number(value=-1, precision=0, label="Seed（-1 隨機）")
                submit = gr.Button("生成並儲存", variant="primary")
            with gr.Column():
                image = gr.Image(label="作品", format="png", interactive=False)
                info = gr.Textbox(label="生成紀錄", interactive=False)
        gr.Examples([["a red lighthouse on a misty coast, watercolor"],
                     ["a blue train crossing rice fields at sunset, film photo"]], [prompt])
        model.change(lambda name: MODELS[name], model, [steps, cfg])
        submit.click(draw, [prompt, model, negative, steps, cfg, width, height, seed],
                     [image, info], concurrency_limit=1)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--inbrowser", action="store_true")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    build_ui().launch(server_name=args.host, server_port=args.port,
                      inbrowser=args.inbrowser, share=args.share)
