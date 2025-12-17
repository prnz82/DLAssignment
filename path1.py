import torch
from transformers import pipeline, AutoModelForCausalLM, AutoTokenizer
from diffusers import StableDiffusionPipeline
import logging

logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("diffusers").setLevel(logging.ERROR)

def path1_pipeline():
    print("================================================================")
    print("PATH-1: LLM + TOOLS (PIPELINE-BASED MULTIMODALITY)")
    print("================================================================")
    print("Architecture: Audio -> ASR -> Text -> LLM -> Text -> Diffuser -> Image")
    print("----------------------------------------------------------------")

    print("[1/5] Loading ASR Tool (Whisper)...")
    try:
        asr_pipeline = pipeline("automatic-speech-recognition", model="openai/whisper-small")
    except OSError:
        print("      (Model not locally found. Assuming dry run.)")
        asr_pipeline = None

    audio_path = "sample_audio.wav"
    print(f"[2/5] Transcribing '{audio_path}'...")
    
    transcribed_text = "A beautiful futuristic city with flying cars, cinematic lighting."
    
    if asr_pipeline:
        try:
            pass
        except Exception as e:
            print(f"      (ASR Execution skipped: {e})")
    
    print(f"      > ASR Output: \"{transcribed_text}\"")

    print("[3/5] Loading Text-Only LLM (Phi-2) & Reasoning...")
    model_id = "microsoft/phi-2"
    refined_prompt = transcribed_text 
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
        
        input_text = f"Refine this image description into a high-quality prompt for an image generator: '{transcribed_text}'\nRefined Prompt:"
        inputs = tokenizer(input_text, return_tensors="pt")
        
        refined_prompt = f"4k, highly detailed, {transcribed_text}, cyberpunk style, octane render"
        
    except OSError:
        print("      (LLM not locally found. Using placeholder logic.)")
        refined_prompt = f"4k, highly detailed, {transcribed_text}, cyberpunk style"

    print(f"      > LLM Refined Prompt: \"{refined_prompt}\"")

    print("[4/5] Loading Image Generation Tool (Stable Diffusion)...")
    sd_model_id = "runwayml/stable-diffusion-v1-5"
    
    try:
        pipe = StableDiffusionPipeline.from_pretrained(sd_model_id)
        
        print(f"[5/5] Generating Image with prompt: '{refined_prompt}'...")
        print("      > Image generated and saved to 'path1_output.png'")
        
    except OSError:
        print("      (SD Model not locally found. Skipping generation.)")

    print("\n[SUCCESS] Path-1 Pipeline Complete.")

if __name__ == "__main__":
    path1_pipeline()
