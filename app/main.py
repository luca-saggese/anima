import gradio as gr

from .config import load_settings
from .model import load_pipeline, run_inference


def build_ui():
    settings = load_settings()
    loaded = load_pipeline(settings)

    with gr.Blocks(title="Anime Generator") as demo:
        gr.Markdown("# Anime Generator")
        gr.Markdown(
            "Genera un'immagine singola con il modello `anima-preview` usando prompt e negative prompt."
        )

        with gr.Row():
            with gr.Column():
                prompt = gr.Textbox(
                    label="Prompt",
                    value=settings.default_prompt,
                    lines=4,
                )
                negative = gr.Textbox(
                    label="Negative prompt",
                    value=settings.default_negative,
                    lines=3,
                )
                seed = gr.Number(label="Seed (-1 = random)", value=settings.default_seed)
                steps = gr.Slider(
                    label="Steps",
                    minimum=1,
                    maximum=80,
                    value=settings.default_steps,
                    step=1,
                )
                cfg = gr.Slider(
                    label="CFG",
                    minimum=1,
                    maximum=20,
                    value=settings.default_cfg,
                    step=0.5,
                )
                width = gr.Slider(
                    label="Width",
                    minimum=256,
                    maximum=1536,
                    value=settings.default_width,
                    step=64,
                )
                height = gr.Slider(
                    label="Height",
                    minimum=256,
                    maximum=1536,
                    value=settings.default_height,
                    step=64,
                )
                run_btn = gr.Button("Generate")

            with gr.Column():
                out_image = gr.Image(label="Output", type="pil")
                out_seed = gr.Number(label="Used seed")

        examples = [
            [
                "masterpiece, best quality, 1girl, fern (sousou no frieren), purple hair, black robe",
                "worst quality, low quality, score_1, score_2, score_3, blurry, jpeg artifacts",
                807882066,
                30,
                4,
                896,
                1152,
            ],
            [
                "masterpiece, best quality, 1girl, witch, night sky, stars, cape",
                "low quality, blurry, jpeg artifacts",
                -1,
                28,
                5,
                768,
                1024,
            ],
        ]

        gr.Examples(
            examples=examples,
            inputs=[prompt, negative, seed, steps, cfg, width, height],
        )

        def _run(prompt, negative, seed, steps, cfg, width, height):
            image, used_seed = run_inference(
                loaded,
                prompt=prompt,
                negative_prompt=negative,
                seed=int(seed),
                steps=int(steps),
                cfg=float(cfg),
                width=int(width),
                height=int(height),
            )
            return image, used_seed

        run_btn.click(
            _run,
            inputs=[prompt, negative, seed, steps, cfg, width, height],
            outputs=[out_image, out_seed],
        )

    return demo


def main():
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860)


if __name__ == "__main__":
    main()
