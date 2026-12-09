"""Compatibility launcher for the original Apple Silicon sampler."""
from hart.sampling import add_model_arguments, configure_mps_model, generate_batch, load_models, save_images
from sample import main as sample_main

if __name__ == "__main__":
    sample_main(mac_defaults=True)
