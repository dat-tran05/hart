"""Optional Gradio and Hugging Face Spaces interface."""
import os
import random

import gradio as gr

if os.getenv("SPACE_ID"):
    import spaces


DESCRIPTION = (
    """# HART: Efficient Visual Generation with Hybrid Autoregressive Transformer"""
    + """\n[\\[Paper\\]](https://arxiv.org/abs/2410.10812) [\\[Project\\]](https://hanlab.mit.edu/projects/hart) [\\[GitHub\\]](https://github.com/mit-han-lab/hart)"""
    + """\n<p>Note: We will replace unsafe prompts with a default prompt: \"A red heart.\"</p>"""
)


def launch(args, device, generate_image):
    def generate(prompt, seed=None, guidance_scale=None, randomize_seed=False):
        seed = args.seed if seed is None else int(seed)
        if randomize_seed:
            seed = random.randint(0, 2**31 - 1)
        image, _ = generate_image(prompt, seed, args.cfg if guidance_scale is None else guidance_scale)
        return [image], seed

    if os.getenv("SPACE_ID") and device.type == "cuda":
        generate = spaces.GPU(enable_queue=True)(generate)

    examples = [
        "melting apple",
        "neon holography crystal cat",
        "A dog that has been meditating all the time",
        "An astronaut riding a horse on the moon, oil painting by Van Gogh.",
        "8k uhd A man looks up at the starry sky, lonely and ethereal, Minimalism, Chaotic composition Op Art",
        "Full body shot, a French woman, Photography, French Streets background, backlighting, rim light, Fujifilm.",
        "Steampunk makeup, in the style of vray tracing, colorful impasto, uhd image, indonesian art, fine feather details with bright red and yellow and green and pink and orange colours, intricate patterns and details, dark cyan and amber makeup. Rich colourful plumes. Victorian style.",
    ]

    css = """
    .gradio-container{max-width: 560px !important}
    h1{text-align:center}
    """
    with gr.Blocks(css=css) as demo:
        gr.Markdown(DESCRIPTION + f"\nRunning on {device.type.upper()}.")
        gr.DuplicateButton(
            value="Duplicate Space for private use",
            elem_id="duplicate-button",
            visible=os.getenv("SHOW_DUPLICATE_BUTTON") == "1",
        )
        with gr.Group():
            with gr.Row():
                prompt = gr.Text(
                    label="Prompt",
                    show_label=False,
                    max_lines=1,
                    placeholder="Enter your prompt",
                    container=False,
                )
                run_button = gr.Button("Run", scale=0)

            result = gr.Gallery(
                label="Result",
                columns=1,
                show_label=False,
            )
            with gr.Accordion("Advanced options", open=False):
                seed = gr.Slider(
                    label="Seed",
                    minimum=0,
                    maximum=2**31 - 1,
                    step=1,
                    value=args.seed,
                )
                randomize_seed = gr.Checkbox(label="Randomize seed", value=True)
                with gr.Row():
                    guidance_scale = gr.Slider(
                        label="Guidance Scale",
                        minimum=0.1,
                        maximum=20,
                        step=0.1,
                        value=args.cfg,
                    )

        gr.Examples(
            examples=examples,
            inputs=prompt,
            outputs=[result, seed],
            fn=generate,
            cache_examples=device.type == "cuda" and os.getenv("CACHE_EXAMPLES") == "1",
        )

        gr.on(
            triggers=[
                prompt.submit,
                run_button.click,
            ],
            fn=generate,
            inputs=[
                prompt,
                seed,
                guidance_scale,
                randomize_seed,
            ],
            outputs=[result, seed],
            api_name="run",
        )

    demo.queue(max_size=20).launch(share=True, server_port=args.port)
