#!/usr/bin/env python3
"""
PhotoFramer Gradio Demo
==================

A Gradio interface for PhotoFramer image editing pipeline.
Supports repositioning and zoom-in instructions with BAGEL models.
"""

import os
import sys
import torch
import gradio as gr
import random
import numpy as np
from PIL import Image
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent.absolute()
sys.path.insert(0, str(project_root))

# Import YAML for configuration
import yaml
from pathlib import Path

# Load YAML configuration
def load_config():
    config_path = Path(__file__).parent / "demo_config.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

# Load configuration
config = load_config()

# Import PhotoFramer components
from data.composition_datasets.utils import get_resolution

# Import the proven generation and setup functions
from eval.composition.gen_images_gedit import editing_with_text_img_cfg, setup_models, load_model


class PhotoFramerDemo:
    def __init__(self):
        self.model = None
        self.vae_model = None
        self.tokenizer = None
        self.new_token_ids = None
        self.vae_transform = None
        self.vit_transform = None
        
        self.current_model_path = None
        self.current_checkpoint_path = None
        
        # Set device
        self.device = f"cuda:{config['performance']['cuda_device']}"
        torch.cuda.set_device(config['performance']['cuda_device'])
    
    def set_seeds(self, seed):
        """Set random seeds for reproducibility."""
        if seed <= 0:
            seed = random.randint(1, 100000)
        
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return seed
    
    def detect_ratio(self, width, height):
        """Detect the aspect ratio category: first determine base ratio, then orientation"""
        aspect_ratio = width / height
        
        # Handle extreme ratios by clamping to supported range
        if aspect_ratio < 0.5:
            # Too tall, use 2:1 portrait
            return "2x1_h>w", f"⚠️ Aspect ratio {aspect_ratio:.3f} too tall, using 2:1 portrait"
        elif aspect_ratio > 2.0:
            # Too wide, use 2:1 landscape  
            return "2x1_h<w", f"⚠️ Aspect ratio {aspect_ratio:.3f} too wide, using 2:1 landscape"
        
        # Normalize to >1 for easier comparison
        normalized_ratio = max(aspect_ratio, 1/aspect_ratio)
        
        # Determine base ratio type
        if 0.95 <= normalized_ratio <= 1.05:  # ~1.0
            base_ratio = "1x1"
        elif 1.12 <= normalized_ratio <= 1.22:  # ~1.167 (7:6)
            base_ratio = "7x6"
        elif 1.28 <= normalized_ratio <= 1.38:  # ~1.333 (4:3)
            base_ratio = "4x3"
        elif 1.45 <= normalized_ratio <= 1.55:  # ~1.5 (3:2)
            base_ratio = "3x2"
        elif 1.72 <= normalized_ratio <= 1.82:  # ~1.778 (16:9)
            base_ratio = "16x9"
        elif 1.90 <= normalized_ratio <= 2.10:  # ~2.0 (2:1)
            base_ratio = "2x1"
        else:
            # Fallback to closest ratio
            ratios = {"1x1": 1.0, "7x6": 7/6, "4x3": 4/3, "3x2": 3/2, "16x9": 16/9, "2x1": 2/1}
            base_ratio = min(ratios.keys(), key=lambda k: abs(normalized_ratio - ratios[k]))
        
        # Handle special case for square
        if base_ratio == "1x1":
            return "1x1", None
        
        # Determine orientation suffix
        if width > height:  # 宽 > 高
            suffix = "_h<w"
        else:  # 高 > 宽
            suffix = "_h>w"
        
        return f"{base_ratio}{suffix}", None

    def preprocess_image(self, image, resolution):
        """Preprocess input image: detect ratio, get target resolution, and resize."""
        if image is None:
            return None, None
        
        # Convert to PIL if needed
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        
        # Ensure RGB format
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        w, h = image.size
        
        # Detect aspect ratio (now handles all cases including extreme ratios)
        detected_ratio, warning_msg = self.detect_ratio(w, h)
        
        # If resolution is 'free', keep original size without resizing
        if isinstance(resolution, str) and resolution.lower() == 'free':
            info_msg = f"Kept original size: {w}×{h}"
            if warning_msg:
                info_msg = f"{warning_msg}\n{info_msg}"
            return image, info_msg

        # Get target resolution using get_resolution
        target_h, target_w = get_resolution(resolution, detected_ratio)
        
        # Resize image to target resolution
        processed_image = image.resize((target_w, target_h), resample=Image.Resampling.LANCZOS)
        
        # Create info message
        info_msg = f"Resized to: {target_w}×{target_h} (ratio: {detected_ratio})"
        if warning_msg:
            info_msg = f"{warning_msg}\n{info_msg}"
        
        return processed_image, info_msg

    def ensure_model_loaded(self, model_name, checkpoint_name):
        """Ensure model and checkpoint are loaded with smart caching."""
        
        # Get paths
        # base_model and checkpoint are direct strings now
        model_path = config["models"]["base_model"]
        checkpoint_path = config["models"].get("checkpoint") if config["models"].get("checkpoint") else None
        
        # Check if we need to reload
        need_reload = (
            self.model is None or 
            self.current_model_path != model_path or
            self.current_checkpoint_path != checkpoint_path
        )
        
        # If nothing needs reloading, return early
        if not need_reload:
            return f"✅ Model '{model_name}' with checkpoint '{checkpoint_name}' already loaded (cached)"

        try:
            print(f"🔄 Setting up model: {model_path}")

            # Use proven setup function
            self.model, self.vae_model, self.tokenizer, self.new_token_ids, self.vae_transform, self.vit_transform = setup_models(model_path, device=self.device)

            # Apply dtype conversion
            self.model = self.model.to(torch.bfloat16)
            self.vae_model = self.vae_model.to(torch.bfloat16)

            # Load additional checkpoint if provided
            if checkpoint_path and os.path.exists(checkpoint_path):
                print(f"🔄 Loading checkpoint: {checkpoint_path}")
                self.model = load_model(self.model, checkpoint_path, resume_from_ema=True, device=self.device)

            # Update cache info
            self.current_model_path = model_path
            self.current_checkpoint_path = checkpoint_path
            
            return f"✅ Model ready: {model_path}" + (f" + {checkpoint_path}" if checkpoint_path else "")
            
        except Exception as e:
            return f"❌ Error loading model {model_path}: {str(e)}"
    

    def generate_image(self, input_image, prompt_type, custom_prompt, model_name, checkpoint_name,
                      resolution, num_timesteps, cfg_text_scale, cfg_img_scale, 
                      cfg_type, temperature, timestep_shift, use_vit, seed):
        """Generate edited image using PhotoFramer model."""
        
        # Check if model needs loading/reloading (smart caching handles the decision)
        load_result = self.ensure_model_loaded(model_name, checkpoint_name)
        if "❌" in load_result:
            return None, load_result, ""
        
        # Validate inputs
        if input_image is None:
            return None, "❌ Please upload an image", ""
        
        try:
            # Set seeds
            actual_seed = self.set_seeds(seed)
            
            # Determine the instruction
            if prompt_type == "Custom" and custom_prompt.strip():
                instruction = custom_prompt.strip()
            else:
                instruction = config["prompts"]["templates"].get(prompt_type, "")
            
            if not instruction:
                return None, "❌ Please provide an instruction", ""
            
            # Record original size for status
            original_size = input_image.size
            
            # Preprocess image: detect ratio, get resolution, and resize
            processed_image, size_info = self.preprocess_image(input_image, resolution)
            if processed_image is None:
                return None, "❌ Failed to preprocess image", ""
            
            # Use the proven editing function with preprocessed image
            # Apply the same autocast context as in gen_images_gedit.py
            with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                edited_image, think_output = editing_with_text_img_cfg(
                    model=self.model,
                    vae_model=self.vae_model,
                    tokenizer=self.tokenizer,
                    new_token_ids=self.new_token_ids,
                    vae_transform=self.vae_transform,
                    vit_transform=self.vit_transform,
                    image=processed_image,
                    prompt=instruction,
                    num_timesteps=num_timesteps,
                    cfg_text_scale=cfg_text_scale,
                    cfg_img_scale=cfg_img_scale,
                    cfg_type=cfg_type,
                    temperature=temperature,
                    timestep_shift=timestep_shift,
                    max_image_size=self.vae_transform.resize_transform.max_size,
                    min_image_size=self.vae_transform.resize_transform.min_size,
                    seed=actual_seed,
                    use_vit=use_vit,
                    device=self.model.device
                )
            
            status = f"✅ Image generated successfully!\n" \
                    f"Model: {model_name}\n" \
                    f"Checkpoint: {checkpoint_name}\n" \
                    f"Instruction: {instruction}\n" \
                    f"Original size: {original_size[0]}×{original_size[1]}\n" \
                    f"{size_info}\n" \
                    f"Steps: {num_timesteps}, Seed: {actual_seed}\n" \
                    f"CFG Text: {cfg_text_scale}, CFG Image: {cfg_img_scale}"
            
            return edited_image, status, think_output
                
        except Exception as e:
            error_msg = f"❌ Generation failed: {str(e)}"
            print(f"Generation error: {e}")
            import traceback
            traceback.print_exc()
            return None, error_msg, ""
    
    def create_interface(self):
        """Create the Gradio interface."""
        
        with gr.Blocks(
            title="PhotoFramer Demo", 
            theme=getattr(gr.themes, config["ui"]["theme"].capitalize())(),
            css=f"""
            .gradio-container {{
                margin: 0 auto !important;
                max-width: {config["ui"]["max_width"]}px !important;
                width: 90% !important;
            }}
            /* 确保编辑推理文本框有合适的滚动条 */
            textarea[data-testid*="textbox"] {{
                overflow-y: auto !important;
                resize: vertical !important;
            }}
            /* 特别为编辑推理文本框设置样式 */
            .edit-reasoning textarea {{
                max-height: 400px !important;
                min-height: 200px !important;
                overflow-y: scroll !important;
                white-space: pre-wrap !important;
            }}
            """
        ) as demo:
            
            gr.Markdown("""
            # 🥯 PhotoFramer: Compositional Image Editing Demo
            
            Upload an image and provide editing instructions to enhance its visual composition.
            PhotoFramer can reposition objects, adjust framing, and improve overall composition.
            """)
            
            with gr.Row():
                # Left column - Input
                with gr.Column(scale=1):
                    gr.Markdown("### 📤 Input")
                    
                    input_image = gr.Image(
                        label="Upload Image",
                        type="pil",
                        height=config["ui"]["image_height"]
                    )
                    
                    # Fixed Model and Checkpoint paths (non-interactive)
                    with gr.Row():
                        model_path_box = gr.Textbox(
                            value=config["models"]["base_model"],
                            label="🤖 Base Model Path",
                            interactive=False
                        )
                        
                        checkpoint_path_value = config["models"].get("checkpoint") or ""
                        checkpoint_path_box = gr.Textbox(
                            value=checkpoint_path_value,
                            label="🔄 Checkpoint Path",
                            interactive=False
                        )
                    
                    # Instruction type
                    prompt_dropdown = gr.Dropdown(
                        choices=list(config["prompts"]["templates"].keys()) + ["Custom"],
                        value=config["prompts"]["default"],
                        label="🎯 Instruction Type",
                        info="Select the type of editing instruction"
                    )
                    
                    # Custom prompt input
                    custom_prompt = gr.Textbox(
                        label="✏️ Custom Instruction",
                        placeholder="Enter your custom editing instruction here...",
                        lines=2,
                        info="Only used when 'Custom' is selected above"
                    )
                
                # Right column - Output
                with gr.Column(scale=1):
                    gr.Markdown("### 📥 Output")
                    
                    output_image = gr.Image(
                        label="Enhanced Image",
                        type="pil",
                        height=config["ui"]["image_height"]
                    )
                    
                    # Edit reason display
                    edit_reason = gr.Textbox(
                        label="🤔 Edit Reasoning",
                        lines=10,
                        max_lines=20,
                        interactive=False,
                        show_copy_button=True,
                        info="The model's reasoning for the editing process",
                        autoscroll=False,
                        show_label=True,
                        elem_classes=["edit-reasoning"]
                    )
                    
                    status_text = gr.Textbox(
                        label="📊 Generation Status",
                        lines=6,
                        max_lines=15,
                        interactive=False,
                        show_copy_button=True
                    )
            
            # Advanced Parameters
            with gr.Accordion("⚙️ Advanced Parameters", open=config["ui"]["show_advanced_by_default"]):
                with gr.Row():
                    with gr.Column():
                        gr.Markdown("#### Image Processing")
                        resolution = gr.Radio(
                            choices=config["inference"]["ranges"]["resolution"]["options"], 
                            value=config["inference"]["defaults"]["resolution"],
                            label="Base Resolution",
                            info="Exact size will be determined by aspect ratio"
                        )
                        
                        num_timesteps = gr.Slider(
                            minimum=config["inference"]["ranges"]["num_timesteps"]["min"], 
                            maximum=config["inference"]["ranges"]["num_timesteps"]["max"], 
                            step=config["inference"]["ranges"]["num_timesteps"]["step"], 
                            value=config["inference"]["defaults"]["num_timesteps"],
                            label="Diffusion Steps"
                        )
                        
                        use_vit = gr.Checkbox(
                            value=config["inference"]["defaults"]["use_vit"],
                            label="Use Vision Transformer",
                            info="Enable VIT processing for better understanding"
                        )
                    
                    with gr.Column():
                        gr.Markdown("#### Generation Control")
                        cfg_text_scale = gr.Slider(
                            minimum=config["inference"]["ranges"]["cfg_text_scale"]["min"], 
                            maximum=config["inference"]["ranges"]["cfg_text_scale"]["max"], 
                            step=config["inference"]["ranges"]["cfg_text_scale"]["step"], 
                            value=config["inference"]["defaults"]["cfg_text_scale"],
                            label="Text CFG Scale"
                        )
                        
                        cfg_img_scale = gr.Slider(
                            minimum=config["inference"]["ranges"]["cfg_img_scale"]["min"], 
                            maximum=config["inference"]["ranges"]["cfg_img_scale"]["max"], 
                            step=config["inference"]["ranges"]["cfg_img_scale"]["step"], 
                            value=config["inference"]["defaults"]["cfg_img_scale"],
                            label="Image CFG Scale"
                        )
                        
                        cfg_type = gr.Dropdown(
                            choices=config["inference"]["cfg_types"],
                            value=config["inference"]["defaults"]["cfg_type"],
                            label="CFG Type"
                        )
                    
                    with gr.Column():
                        gr.Markdown("#### Fine-tuning")
                        temperature = gr.Slider(
                            minimum=config["inference"]["ranges"]["temperature"]["min"], 
                            maximum=config["inference"]["ranges"]["temperature"]["max"], 
                            step=config["inference"]["ranges"]["temperature"]["step"], 
                            value=config["inference"]["defaults"]["temperature"],
                            label="Temperature"
                        )
                        
                        timestep_shift = gr.Slider(
                            minimum=config["inference"]["ranges"]["timestep_shift"]["min"], 
                            maximum=config["inference"]["ranges"]["timestep_shift"]["max"], 
                            step=config["inference"]["ranges"]["timestep_shift"]["step"], 
                            value=config["inference"]["defaults"]["timestep_shift"],
                            label="Timestep Shift"
                        )
                        
                        seed = gr.Number(
                            value=config["inference"]["defaults"]["seed"], precision=0,
                            label="Seed (0 for random)"
                        )
            
            # Control buttons
            with gr.Row():
                generate_btn = gr.Button("🚀 Generate Enhanced Image", variant="primary", size="lg")
                clear_btn = gr.Button("🗑️ Clear All", size="lg")
            
            # Examples (if any)
            if config["ui"]["examples"]:
                gr.Markdown("### 📸 Example Images")
                gr.Examples(
                    examples=config["ui"]["examples"],
                    inputs=[input_image, prompt_dropdown, custom_prompt],
                    label="Click an example to load it"
                )
            
            # Event handlers
            generate_btn.click(
                fn=self.generate_image,
                inputs=[
                    input_image, prompt_dropdown, custom_prompt, model_path_box, checkpoint_path_box,
                    resolution, num_timesteps, cfg_text_scale, cfg_img_scale, 
                    cfg_type, temperature, timestep_shift, use_vit, seed
                ],
                outputs=[output_image, status_text, edit_reason]
            )
            
            clear_btn.click(
                fn=lambda: (None, None, "🤖 Ready! Upload an image to start editing.", ""),
                inputs=[],
                outputs=[input_image, output_image, status_text, edit_reason]
            )
            
            # Initial status
            demo.load(
                lambda: ("🤖 Ready! Upload an image to start editing.", ""),
                outputs=[status_text, edit_reason]
            )
        
        return demo


def print_config_info():
    """Print detailed configuration information"""
    import os
    
    print("📋 Configuration Information:")
    print("=" * 50)
    
    # Server configuration
    host = os.getenv("GRADIO_SERVER_HOST", config["server"]["host"])
    port = int(os.getenv("GRADIO_SERVER_PORT", config["server"]["port"]))
    host_source = "command line" if "GRADIO_SERVER_HOST" in os.environ else "YAML config"
    port_source = "command line" if "GRADIO_SERVER_PORT" in os.environ else "YAML config"
    
    print("🌐 Server Settings:")
    print(f"   Host: {host} (from {host_source})")
    print(f"   Port: {port} (from {port_source})")
    print(f"   Share: {config['server']['share']}")
    print(f"   Debug: {config['server']['debug']}")
    
    # Model configuration
    print("\n🤖 Model Configuration:")
    base_model_path = config['models'].get('base_model', '')
    print(f"   Base model path: {base_model_path or '<none>'}")
    ckpt_path = config['models'].get('checkpoint', '')
    print(f"   Checkpoint path: {ckpt_path or '<none>'}")
    
    # Inference settings
    print("\n⚙️ Inference Settings:")
    defaults = config['inference']['defaults']
    print(f"   Base resolution: {defaults['resolution']}px")
    print(f"   Timesteps: {defaults['num_timesteps']}")
    print(f"   CFG scales: Text={defaults['cfg_text_scale']}, Image={defaults['cfg_img_scale']}")
    print(f"   Temperature: {defaults['temperature']}")
    print(f"   Use VIT: {defaults['use_vit']}")

    # Performance settings
    print("\n🚀 Performance Settings:")
    perf = config['performance']
    print(f"   CUDA device: {perf['cuda_device']}")
    print(f"   Mixed precision: {perf['enable_amp']}")
    print(f"   Model caching: {perf['cache_models']}")

    # Available prompts
    print("\n💬 Available Prompts:")
    for name in config['prompts']['templates'].keys():
        print(f"   • {name}")

    print("=" * 50)


def main():
    """Main function to launch the demo"""
    
    # Check CUDA availability
    if not torch.cuda.is_available():
        print("❌ CUDA is not available. This demo requires GPU support.")
        return
    
    print("🥯 Starting PhotoFramer Demo...")
    print(f"📂 Project root: {project_root}")
    print(f"🔥 CUDA available: {torch.cuda.is_available()}")
    print(f"💾 GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print("")
    
    # Print detailed configuration
    print_config_info()
    
    # Create demo instance
    demo_app = PhotoFramerDemo()
    
    # Create interface
    demo = demo_app.create_interface()
    
    # Get server settings from environment variables or config
    import os
    host = os.getenv("GRADIO_SERVER_HOST", config["server"]["host"])
    port = int(os.getenv("GRADIO_SERVER_PORT", config["server"]["port"]))
    
    # Launch parameters
    launch_kwargs = {
        "server_name": host,
        "server_port": port,
        "share": config["server"]["share"],
        "debug": config["server"]["debug"],
        "show_error": config["server"]["show_error"],
        "show_api": False,
        "auth": config["server"]["auth"]
    }
    
    print(f"\n🌐 Launching demo on http://{host}:{port}")
    print(f"📝 Access from local machine: http://localhost:{port}")
    if host == '0.0.0.0':
        print(f"📝 Access from other machines: http://[SERVER_IP]:{port}")
    print("⚠️  Press Ctrl+C to stop the server")
    print("")
    
    # Launch the demo
    demo.launch(**launch_kwargs)


if __name__ == "__main__":
    main()
